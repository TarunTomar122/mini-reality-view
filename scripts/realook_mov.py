"""Moving-vehicle redraw supervision from a fixed random sample of realook pairs.

Use slurm/realook_mov.sh to export the native 832x480 hints and the contact sheets.
The NPZs contain the native photo, base carft-style control, hint, redraw/valid masks,
and latent weights. The encode stage can pack these as ordinary VACE cache examples.
"""
import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image
from pyquaternion import Quaternion

import realook_carft as carft

probe = carft.probe
W, H = carft.WH
MIN_IOU = .25
MIN_PRECISION = .70
MIN_HINT_PIXELS = 16
WEIGHT = 2.5


def read_boxes(nusc, sd, world_to_ego):
    """Keep other moving road users in the evidence and the exclusion mask."""
    boxes = {}
    for box, anns, key in carft.annotated_boxes(nusc, sd):
        if not box.name.startswith(("vehicle.", "human.", "cycle")):
            continue
        pose = carft.ego_pose_of(box.center, box.rotation_matrix, box.wlh, world_to_ego)
        speed = float(np.linalg.norm(nusc.box_velocity(box.token)[:2]))
        pose.update(static=math.isfinite(speed) and speed <= carft.STATIC_SPEED,
                    bracketed=key or len(anns) == 2,
                    visibility=min(int(ann["visibility_token"] or 0) for ann in anns),
                    lidar_pts=min(int(ann["num_lidar_pts"]) for ann in anns))
        boxes[anns[0]["instance_token"]] = (box, pose, speed)
    return boxes


def evidence(boxes, ego_to_cam, k, lidar):
    poses = [record[1] for record in boxes.values()]
    ids, depths = carft.pinhole_instance_map([probe.pose_corners(p, "detected") for p in poses], ego_to_cam, k)
    carft.add_evidence(poses, ids, depths, ego_to_cam, k, lidar)
    return {key: ids == i for i, key in enumerate(boxes)}


def candidates(source, target, delta_s):
    for key, (box, pose, speed) in target.items():
        if key not in source or carft.CATEGORY.get(box.name) not in probe.VEHICLE_LABELS:
            continue
        src_box, src_pose, src_speed = source[key]
        if not (speed > carft.STATIC_SPEED or src_speed > carft.STATIC_SPEED):
            continue
        if np.linalg.norm(box.center[:2] - src_box.center[:2]) <= carft.STATIC_SPEED * delta_s:
            continue
        if all(set(carft.gate_failures(p)) <= {"moving", "frame", "front_pts", "occluded"}
               for p in (src_pose, pose)):
            yield key


def moving_zone(boxes, ego_to_cam, k, skip):
    """Project movers independently so even an overlapping, unresolved box keeps its zero loss."""
    import cv2

    zone = np.zeros((H, W), bool)
    for key, (_, pose, _) in boxes.items():
        if key not in skip and not pose["static"]:
            ids, _ = carft.pinhole_instance_map([probe.pose_corners(pose, "detected")], ego_to_cam, k)
            zone |= ids >= 0
    return cv2.dilate(zone.astype(np.uint8), probe.disk(round(16 * carft.LINEAR)).astype(np.uint8)) > 0


def warp_points(xyz, rotations, source_center, source_rotation, target_center, target_rotation, wlh, claimed):
    """Claim centres against the original cloud, then rigidly transform means and local covariance axes."""
    import torch

    def tensor(array):
        return torch.as_tensor(array, dtype=xyz.dtype, device=xyz.device)

    local = (xyz - tensor(source_center)) @ tensor(source_rotation)
    inside = (local.abs() <= tensor(wlh[[1, 0, 2]] / 2)).all(dim=1) & ~claimed
    moved = local[inside] @ tensor(target_rotation.T) + tensor(target_center)
    delta = target_rotation @ source_rotation.T
    w, x, y, z = Quaternion(matrix=delta).elements
    q = tensor(((w, -x, -y, -z), (x, w, -z, y), (y, z, w, -x), (z, -y, x, w)))
    return inside, moved, rotations[inside] @ q.T, delta


def instance_alpha(model, fields, view, masks):
    """Rasterize labeled alpha with the whole scene present, three labels per pass."""
    import torch

    fx, fy, view_matrix, projection, eye = view
    xyz, rotations, scales, opacity, _ = fields
    for start in range(0, len(masks), 3):
        group = masks[start:start + 3]
        colors = torch.zeros_like(xyz)
        for channel, mask in enumerate(group):
            colors[mask, channel] = 1
        image = model.render_gaussians(fx, fy, H, W, view_matrix, projection, eye, xyz, colors,
                                       rotations, scales, opacity, None, [0., 0., 0.])
        yield from image[:len(group)].cpu().numpy()


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def render_warps(model, fields, view, source, target, eligible, target_masks, world_to_ego, photo, sh_utils):
    import torch
    from ffgs_chase import u8, unpremultiply

    xyz, rotations, scales, opacity, sh = fields
    centers, boxes, colors = xyz.clone(), rotations.clone(), sh.clone()
    claimed = torch.zeros_like(xyz[:, 0], dtype=torch.bool)
    frame_rotation = world_to_ego[:3, :3]
    masks, keys = [], []
    for key in eligible:
        src, dst = source[key][0], target[key][0]
        s, t = [frame_rotation @ box.center + world_to_ego[:3, 3] for box in (src, dst)]
        rs, rt = [frame_rotation @ box.rotation_matrix for box in (src, dst)]
        inside, moved, rotated, delta = warp_points(xyz, rotations, s, rs, t, rt, src.wlh, claimed)
        if inside.any():
            centers[inside], boxes[inside] = moved, rotated
            direction = torch.nn.functional.normalize(moved - view[4], dim=-1)
            local_view = direction @ torch.as_tensor(delta, device=xyz.device, dtype=xyz.dtype)
            # Store the rotated SH evaluation in DC for this camera's single render.
            colors[inside] = 0
            colors[inside, 0] = sh_utils.eval_sh(3, sh[inside].transpose(1, 2), local_view) / sh_utils.C0
            claimed |= inside
            masks.append(inside)
            keys.append(key)
    if not keys:
        return None, {}, [], []

    def rgb(cloud):
        cover = model.coverage(cloud, view, (W, H))
        return u8(unpremultiply(model.render(cloud, view, (W, H)), cover)).permute(1, 2, 0).numpy(), cover.cpu().numpy()

    after = (centers, boxes, scales, opacity, colors)
    before_rgb, _ = rgb(fields)
    after_rgb, after_cover = rgb(after)
    error_before, error_after = [np.abs(image.astype(np.int16) - photo) for image in (before_rgb, after_rgb)]
    valid, metrics = {}, []
    before_alpha = instance_alpha(model, fields, view, masks)
    after_alpha = instance_alpha(model, after, view, masks)
    for key, old, new in zip(keys, before_alpha, after_alpha):
        box = target_masks[key]
        old, new = old >= .1, (new >= .1) & (new >= .7 * after_cover)
        overlap = new & box
        precision = float(overlap.sum() / max(1, new.sum()))
        score = iou(new, box)
        accepted = score >= MIN_IOU and precision >= MIN_PRECISION and overlap.sum() >= MIN_HINT_PIXELS
        if accepted:
            valid[key] = overlap
        metrics.append(dict(instance=key, iou_before=iou(old, box), iou_after=score, precision=precision,
                            mae_before=float(error_before[box].mean()), mae_after=float(error_after[box].mean()),
                            mae_hint=float(error_after[overlap].mean()) if overlap.any() else None,
                            pixels=int(overlap.sum()), accepted=bool(accepted)))
    return after_rgb, valid, metrics, keys


def example_weight(moving, untrusted, trusted, valid):
    zero = moving & ~trusted
    return carft.example_weight(untrusted, valid, zero, WEIGHT)


def prepare_clip(a, nusc, model, scene, path, sh_utils):
    from realook_pairs import FRAMES, LENS_M, MAX_SYNC_S, MIN_SHIFT_US, nearest, series
    from mrv.nusc import CAMS, ego_to_world, sensor_to_world
    import torch

    with np.load(path) as pair:
        meta = json.loads(str(pair["meta"]))
        if f"{meta['scene']}_{meta['start']:03d}" != path.stem:
            raise ValueError(f"{path}: pair name and metadata disagree")
        against = pair["target"]
        rgb = carft.to_train_grid(pair["rgb"], "rgb")
        coverage = carft.pair_coverage({k: carft.to_train_grid(pair[k], "alpha") for k in ("alpha", "chase_alpha")},
                                      random.Random(f"0:{path.stem}").random() < .5)
        moving = carft.to_train_grid(pair["moving"], "mask")

    streams = {cam: series(nusc, scene, cam) for cam in (*CAMS, "LIDAR_TOP")}
    times = {cam: np.array([sd["timestamp"] for sd in stream]) for cam, stream in streams.items()}
    targets = streams["CAM_FRONT"][meta["start"]:meta["start"] + FRAMES]
    if len(targets) != FRAMES:
        raise ValueError(f"{path}: short target stream")
    files = [sd["filename"] for sd in targets]
    # Byte-match the archived targets to catch any stream shift before using their annotations.
    for i, filename in enumerate(files):
        with Image.open(a.dataroot / filename) as photo:
            base = photo.convert("RGB").resize(carft.BASE_WH, Image.Resampling.LANCZOS)
        if not np.array_equal(np.asarray(base), against[i]):
            raise ValueError(f"{path}: archived target does not match {filename}")
    photos = carft.photo_frames(a.dataroot, files)
    delta = round(meta["delta_s"] * 1e6)
    if delta < MIN_SHIFT_US:
        raise ValueError(f"{path}: source shift is below the minimum")
    target_tokens = {sd["token"] for sd in targets}
    hint = np.zeros_like(photos)
    valid, trusted, untrusted = (np.zeros_like(moving) for _ in range(3))
    redraw = moving.copy()
    metrics, counts = [], Counter()

    for i, sd in enumerate(targets):
        rig, gaps = zip(*(nearest(streams[cam], times[cam], sd["timestamp"] + delta) for cam in CAMS))
        source = rig[CAMS.index("CAM_FRONT")]
        if max(gaps) > MAX_SYNC_S or source["token"] in target_tokens:
            raise ValueError(f"{path}: invalid source rig for frame {i}")
        e2w_s, e2w_t = [ego_to_world(nusc, record) for record in (source, sd)]
        baseline = np.linalg.norm(e2w_s[:2, 3] - e2w_t[:2, 3])
        if not (3 <= baseline <= 14 and np.isclose(baseline, meta["baseline_m"][i])):
            raise ValueError(f"{path}: baseline differs for frame {i}")
        w2e_s, w2e_t = np.linalg.inv(e2w_s), np.linalg.inv(e2w_t)
        src_boxes, dst_boxes = read_boxes(nusc, source, w2e_s), read_boxes(nusc, sd, w2e_t)
        keys = list(candidates(src_boxes, dst_boxes, (source["timestamp"] - sd["timestamp"]) / 1e6))
        counts["bracketed_moving"] += len(keys)
        if not keys:
            continue

        def intr(record):
            cs = nusc.get("calibrated_sensor", record["calibrated_sensor_token"])
            return np.asarray(cs["camera_intrinsic"], float)

        k = carft.scaled_intrinsic(intr(sd), sd["width"], sd["height"])
        camera = sensor_to_world(nusc, sd)
        c2e_s, c2e_t = w2e_s @ camera, w2e_t @ camera
        views = [np.linalg.inv(c2e) for c2e in (c2e_s, c2e_t)]
        lidar = [carft.frame_lidar(nusc, a.dataroot, streams["LIDAR_TOP"], times["LIDAR_TOP"], record)[0]
                 for record in (source, sd)]
        src_masks = evidence(src_boxes, views[0], k, lidar[0])
        dst_masks = evidence(dst_boxes, views[1], k, lidar[1])
        eligible = [key for key in keys if all(set(carft.gate_failures(b[key][1])) <= {"moving"} and m[key].any()
                                              for b, m in ((src_boxes, src_masks), (dst_boxes, dst_masks)))]
        counts["dual_view_gate"] += len(eligible)
        if not eligible:
            continue
        inputs = model.batch(a.dataroot, [r["filename"] for r in rig], np.stack([intr(r) for r in rig]),
                             np.stack([w2e_s @ sensor_to_world(nusc, r) for r in rig]))
        fields, _ = model.predict(inputs)
        eye = c2e_s[:3, 3]
        xyz = fields[0]
        at_lens = (xyz - torch.as_tensor(eye, dtype=xyz.dtype, device=xyz.device)).norm(dim=-1) < LENS_M
        fields = tuple(field[~at_lens] for field in fields)
        view = model.target(k, views[0], eye, (W, H))
        frame_hint, accepted, stats, rendered = render_warps(
            model, fields, view, src_boxes, dst_boxes, eligible, dst_masks, w2e_s, photos[i], sh_utils)
        counts["rendered"] += len(rendered)
        metrics.extend(dict(item, frame=i) for item in stats)
        if not accepted:
            continue
        for key, mask in accepted.items():
            valid[i] |= mask
            trusted[i] |= dst_masks[key]
        hint[i][valid[i]] = frame_hint[valid[i]]
        # The vacated source footprint stays editable and zero-weighted outside the trusted target footprint.
        untrusted[i] = (moving_zone(src_boxes, views[0], k, accepted)
                        | moving_zone(dst_boxes, views[1], k, accepted))
        redraw[i] |= trusted[i] | untrusted[i]

    weight = example_weight(moving, untrusted, trusted, valid)
    summary = dict(meta, clip=path.stem, frames=metrics, counts=counts,
                   high_cells=int((weight == WEIGHT).sum()), input_sha256=probe.sha256_file(path))
    return dict(rgb=rgb, coverage=coverage, target=photos, hint=hint, valid=valid,
                redraw=redraw, weight=weight, meta=np.array(json.dumps(summary)))


def sample(a):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    from ffgs_chase import SingleFrame
    import torch

    paths = sample_paths(a)
    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)
    scenes = {s["name"]: s for s in nusc.scene}
    held_lists = json.loads(a.held_out.read_text())
    held = set().union(*(held_lists[k] for k in ("dev", "decision", "final", "dev_features")))
    train = set(create_splits_scenes()["train"]) - held
    sh_path = a.repo / "models/gaussian/gaussian-splatting/utils/sh_utils.py"
    sh_spec = spec_from_file_location("drivingforward_sh_utils", sh_path)
    sh_utils = module_from_spec(sh_spec)
    sh_spec.loader.exec_module(sh_utils)
    model = SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True)
    model.chase_culls = False
    out = a.out / "examples"
    out.mkdir(parents=True, exist_ok=True)
    for path in paths[a.shard::a.shards]:
        scene_name = path.stem.rsplit("_", 1)[0]
        if scene_name not in train:
            raise ValueError(f"{path}: sampled scene is outside the training split")
        with torch.inference_mode():
            example = prepare_clip(a, nusc, model, scenes[scene_name], path, sh_utils)
        probe.atomic_npz(out / path.name, **example)
        meta = json.loads(str(example["meta"]))
        print(path.stem, meta["high_cells"], meta["counts"], flush=True)


def sample_paths(a):
    paths = sorted(p for p in a.pairs.glob("*.npz") if not p.name.endswith(".partial.npz"))
    if not 0 < a.count <= len(paths):
        raise ValueError(f"sample size {a.count} for pool of {len(paths)}")
    return sorted(random.Random(a.seed).sample(paths, a.count))


def report(a):
    paths = sample_paths(a)
    out = a.out / "report"
    out.mkdir(parents=True, exist_ok=True)
    stats, rows, crops = [], [], []
    for path in paths:
        with np.load(a.out / "examples" / path.name) as d:
            meta = json.loads(str(d["meta"]))
            stats.append(meta)
            weight, valid = d["weight"][0, 0], d["valid"]
            gains = np.stack([weight[carft.slot_of(i)] == WEIGHT for i in range(len(valid))])
            pixels = valid & np.repeat(np.repeat(gains, 8, axis=1), 8, axis=2)
            share = pixels.sum(axis=(1, 2))
            i = int(np.argmax(share if share.any() else valid.sum(axis=(1, 2)))) if valid.any() else 8
            photo, redraw = d["target"][i], d["redraw"][i]
            control = np.where(d["coverage"][i, ..., None], d["rgb"][i], 0)
            preview = (control * .5).astype(np.uint8)
            preview[valid[i]] = d["hint"][i][valid[i]]
            preview[probe.outline(valid[i])] = (60, 230, 180)
            heat = carft.weight_tile(photo, weight[carft.slot_of(i)], redraw, WEIGHT)
            views = [Image.fromarray(tile) for tile in (photo, preview, heat)]
            labels = [f"{path.stem} f{i} | real target", "Warped hint (cyan outline)", f"Redraw and weights | +{meta['high_cells']} cells"]
            rows.extend(probe.label_tile(img.resize(carft.BASE_WH), label) for img, label in zip(views, labels))
            if valid[i].any():
                ys, xs = np.nonzero(pixels[i] if share.any() else valid[i])
                cx, cy = int(np.median(xs)), int(np.median(ys))
                x, y = min(W - 220, max(0, cx - 110)), min(H - 124, max(0, cy - 62))
                crops.extend(probe.label_tile(img.crop((x, y, x + 220, y + 124)).resize((440, 248)), label)
                             for img, label in zip(views, labels))

    for name, tiles in (("contact-sheet", rows), ("vehicle-crops", crops)):
        for start in range(0, len(tiles), 24):
            page = probe.grid(tiles[start:start + 24], 3)
            probe.with_header(page, "Moving vehicle warp | cyan: supported hint | yellow: redraw | green: 2.5 | red: 0").save(
                out / f"{name}-{start // 24 + 1:02d}.jpg", quality=91)

    pool = len([p for p in a.pairs.glob("*.npz") if not p.name.endswith(".partial.npz")])
    gained = sum(s["high_cells"] > 0 for s in stats)
    n = len(stats)
    rate, z = gained / n, 1.96
    center = (rate + z*z / (2*n)) / (1 + z*z/n)
    half = z * math.sqrt(rate * (1 - rate) / n + z*z / (4*n*n)) / (1 + z*z/n)
    metrics = [m for s in stats for m in s["frames"]]
    aggregate = {}
    for name, group in (("rendered", metrics), ("accepted", [m for m in metrics if m["accepted"]])):
        aggregate[name] = {"instances": len(group)}
        for key in ("iou_before", "iou_after", "mae_before", "mae_after", "mae_hint"):
            values = [m[key] for m in group if m[key] is not None]
            aggregate[name][key] = dict(n=len(values), median=float(np.median(values)),
                                        mean=float(np.mean(values))) if values else None
    summary = dict(sample=n, seed=a.seed, pool=pool, gained_clips=gained,
                   estimated_gained=round(pool * rate),
                   wilson95_clips=[round(pool * (center - half)), round(pool * (center + half))],
                   high_cells=sum(s["high_cells"] for s in stats), metrics=aggregate, clips=stats)
    (out / "alignment.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=2))


def encode(a):
    import torch
    from mrv.wan_cond import wan_encode
    from train_vace_sim import as_video, atomic_save, load_codec

    dest = a.out / "cache"
    dest.mkdir(parents=True, exist_ok=True)
    codec = None
    device = torch.device("cuda")
    for pair in sample_paths(a)[a.shard::a.shards]:
        path = a.out / "examples" / pair.name
        with np.load(path) as d, torch.inference_mode():
            meta = json.loads(str(d["meta"]))
            if not meta["high_cells"]:
                continue
            if codec is None:
                codec = load_codec(device, torch.bfloat16)
            context = probe.encode_3zone_context(codec, d["rgb"], d["coverage"], d["redraw"], d["hint"], d["valid"])
            x0 = wan_encode(codec, as_video(d["target"], device))
            atomic_save(dict(x0=x0.cpu().bfloat16(), context=context.cpu().bfloat16(),
                             weight=torch.from_numpy(d["weight"]),
                             meta=dict(meta, hint="moving_splat", wh=[W, H])), dest / (path.stem + ".pt"))


def self_test():
    import torch

    rs, rt = np.eye(3), Quaternion(axis=[0., 0., 1.], angle=np.pi / 2).rotation_matrix
    xyz = torch.tensor([[1., 0., 0.], [0., 2., 0.], [0., 0., 0.]])
    q = torch.tensor([[1., 0., 0., 0.]] * len(xyz))
    mask, centers, quat, rotation = warp_points(xyz, q, np.zeros(3), rs, np.array([3., 4., 0.]), rt,
                                               np.array([2., 4., 2.]), torch.tensor([False, False, True]))
    assert mask.tolist() == [True, False, False]
    torch.testing.assert_close(centers, torch.tensor([[3., 5., 0.]]))
    np.testing.assert_allclose(Quaternion(quat[0].numpy()).rotation_matrix, rt, atol=1e-6)
    np.testing.assert_allclose(rotation, rt)
    moving = np.zeros((17, 24, 32), bool)
    moving[:, 8:16, 8:24] = True
    trusted = moving.copy()
    trusted[:, :, 16:] = False
    unknown = np.zeros_like(moving)
    unknown[2, 8, 8] = True
    weight = example_weight(moving, unknown, trusted, trusted)[0, 0]
    assert weight[:, 1, 1].tolist() == [WEIGHT, 0, WEIGHT, WEIGHT, WEIGHT]
    assert (weight[:, 1, 2] == 0).all() and (weight[:, 2, 2] == 1).all()
    print("PASS rigid means and covariance axes, ownership, and zero/high/neutral latent weights")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("self-test", "sample", "report", "encode"))
    p.add_argument("--repo", type=Path, default=Path("ext/DrivingForward"))
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes_full"))
    p.add_argument("--held-out", type=Path, default=Path("data/temporal_lists.json"))
    p.add_argument("--pairs", type=Path, default=Path("runs/realook/pairs"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.shard < a.shards:
        p.error("invalid shard index/count")
    if carft.WH != (832, 480):
        p.error("set MRV_CARFT_WH=832x480")
    if a.stage == "self-test":
        self_test()
    else:
        globals()[a.stage](a)


if __name__ == "__main__":
    main()
