"""Real-look car-redraw fine-tune ("carft"): teach the real-look VACE LoRA to redraw parked cars and people.

Why: the training-free car probe (realook_car_probe.py) showed that our LoRA (runs/realook/fit-warm3e5/checkpoint-03000)
treats a redraw zone as a hole: with the splat smudge as hint it erases cars, with the tinted mesh as hint it copies the
generic mesh look. It never saw a redraw zone with a real car as the answer (realook_pairs.py gives moving road users
loss weight 0 and has no redraw zones at all). This builds exactly those examples from the existing real-photo pairs.

Per pair clip (realook_pairs.py: splats from the rig at s_i = t_i + delta, rendered at CAM_FRONT(t_i), real photo as
target), with nuScenes devkit boxes at the TARGET time t_i projected into the target camera:
  redraw zone  = projected cars / trucks / buses / trailers / construction vehicles / pedestrians (the probe's labels),
                 depth-tested box faces dilated by 5 px (the probe's box_dilate_px)   -> VACE mask 1, hint in reactive
  high weight  = redraw zones of static boxes (speed <= 0.2 m/s; unknown speed counts as moving, as realook_pairs) seen
                 at visibility >= 40 % with >= 5 lidar points                            -> loss weight 2.5 (default)
  weight 0     = redraw zones of moving or barely visible boxes, and the pair's own moving mask (as before)
  elsewhere    = the unchanged keep / hole rule (opacity >= 0.10, plus the same chase-hole augmentation the old cache
                 drew for that clip), loss weight 1
The hint is the probe's arm-B splat (splat RGB on covered car pixels, others black/hole) or the probe's arm-C tinted
3D mesh (MetaDrive meshes at the GT boxes, rendered by the TARGET camera, tinted from the splat colour), chosen 50/50
per clip, so both eval arms (b1 splat, c2 mesh) are trained. About half the training cache is the old pairs unchanged
(symlinked), so the model keeps the street.
The context is packed by realook_car_probe.encode_3zone_context (the probe's inference packer), which with an empty car
mask is bit-identical to vace_aligned.encode_context (the realook inference/training packer); self-test asserts both.

Stages (slurm/realook_carft.sh chains them; outputs under --root, default runs/realook/carft):
  zones     (.venv, CPU, devkit)  zones/<clip>.npz + zones/summary.json; checks each clip's target photos
  select    (.venv, CPU)          selection.json: car clips (+ hint kind) and the old-pair mix; links old cache files
  sheet     (.venv, CPU)          report/pairs_contact_sheet.jpg: target photo + boxes | hint | zones
  mesh      (envs/sim, 2080 Ti)   mesh/<clip>.npz: meshes at the GT boxes seen by the target camera (lens-checked)
  encode    (.venv, GPU)          <cache>/car_<clip>.pt (x0 reused from the old cache, new context, float weight)
  report    (.venv, CPU)          eval side-by-side MP4s (6 panels) + metrics for one fine-tune step
  self-test (CPU)                 packing equivalence, projections, weights, selection, hints
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))  # appended: scripts_carft/ (set by the launcher) keeps priority

import realook_car_probe as probe  # noqa: E402  (numpy/PIL only at import time)

W, H = probe.W, probe.H
FRAMES = probe.FRAMES
KEEP = 26                      # == realook_encode.KEEP (opacity >= 0.10 in uint8); self-test checks the source
STATIC_SPEED = 0.2             # == realook_pairs.moving_mask threshold; NaN (unknown) counts as moving
MIN_VISIBILITY = 2             # nuScenes visibility token: 1 = 0-40 %, 2 = 40-60 %, 3 = 60-80 %, 4 = 80-100 %
MIN_LIDAR_PTS = 5              # and >= 5 lidar points in the box (drops people behind hedges, empty night boxes)
NEAR = 0.2                     # box faces clipped at 0.2 m, as mrv.carmap.paint_box
MAX_RANGE_M = probe.MAX_RANGE_M
PAD = 32                       # mesh render margin (px at 512x288) for the off-centre principal point
SCALE = 2                      # mesh supersampling, as the probe
U3000 = probe.U3000
PROBE_ROOT = Path("runs/realook/car_probe")
CATEGORY = {  # nuScenes category -> detection label (nuscenes.eval.detection.utils, plus emergency vehicles)
    "vehicle.car": "car", "vehicle.emergency.police": "car", "vehicle.truck": "truck",
    "vehicle.emergency.ambulance": "truck", "vehicle.bus.bendy": "bus", "vehicle.bus.rigid": "bus",
    "vehicle.construction": "construction_vehicle", "vehicle.trailer": "trailer", "vehicle.bicycle": "bicycle",
    "vehicle.motorcycle": "motorcycle", "human.pedestrian.adult": "pedestrian", "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian", "human.pedestrian.police_officer": "pedestrian",
}
LABELS = tuple(sorted(set(probe.VEHICLE_LABELS) | set(probe.PEDESTRIAN_LABELS)))  # the probe's default redraw set


# ---------------------------------------------------------------------------------------------------- nuScenes helpers
def series(nusc, scene_record, channel):
    """== realook_pairs.series (the full 12 Hz CAM_FRONT stream the pair clips index into); self-test checks source."""
    sample = nusc.get("sample", scene_record["first_sample_token"])
    sd = nusc.get("sample_data", sample["data"][channel])
    while sd["prev"]:
        sd = nusc.get("sample_data", sd["prev"])
    out = []
    while True:
        out.append(sd)
        if not sd["next"]:
            return out
        sd = nusc.get("sample_data", sd["next"])


def transform(rotation, translation):
    from pyquaternion import Quaternion

    out = np.eye(4)
    out[:3, :3] = Quaternion(rotation).rotation_matrix
    out[:3, 3] = translation
    return out


def ego_pose_of(center, rotation_matrix, wlh, world_to_ego):
    """A global devkit box -> the probe's pose dict in the target ego frame (x fwd, y left, z up; zb = box bottom)."""
    centre = world_to_ego[:3, :3] @ np.asarray(center, float) + world_to_ego[:3, 3]
    heading = world_to_ego[:3, :3] @ np.asarray(rotation_matrix, float)[:, 0]
    w, l, h = (float(v) for v in wlh)
    return dict(x=float(centre[0]), y=float(centre[1]), yaw=float(math.atan2(heading[1], heading[0])),
                w=w, l=l, h=h, zb=float(centre[2] - h / 2))


def scaled_intrinsic(k, width):
    """Camera matrix for the 512 px wide pair frames (realook_pairs: k[:2] *= W / photo.width)."""
    k = np.asarray(k, float).copy()
    k[:2] *= W / width
    return k


def to_camera(points, ego_to_cam):
    return points @ ego_to_cam[:3, :3].T + ego_to_cam[:3, 3]


def pinhole_uv(cam, k):
    return np.stack([k[0, 0] * cam[:, 0] / cam[:, 2] + k[0, 2], k[1, 1] * cam[:, 1] / cam[:, 2] + k[1, 2]], 1)


def pinhole_instance_map(corner_sets, ego_to_cam, k, wh=(W, H)):
    """Depth-tested box faces (mrv.carmap.paint_box, with the pinhole camera k instead of the chase camera): faces are
    clipped at NEAR, split into triangles and z-buffered, so the nearest surface owns each pixel. -> ids [-1 = none]."""
    from mrv import carmap

    zbuf = np.full((wh[1], wh[0]), np.inf, np.float32)
    ids = np.full((wh[1], wh[0]), -1, np.int32)
    for index, corners in enumerate(corner_sets):
        cam = to_camera(np.asarray(corners, float), ego_to_cam)
        if (cam[:, 2] < NEAR).all():
            continue
        whole = (cam[:, 2] >= NEAR).all()
        for indices in carmap.FACES:
            face = cam[list(indices)]
            if not whole:
                face = carmap._clip_face(face, NEAR)
            if len(face) < 3:
                continue
            uv = pinhole_uv(face, k)
            if ((uv.max(0) < 0) | (uv.min(0) >= wh)).any():
                continue
            for j in range(1, len(face) - 1):
                carmap._raster_tri(zbuf, ids, uv, face[:, 2], (0, j, j + 1), index)
    return ids, zbuf


def latent_cells(mask):
    """[17,H,W] bool -> [5,H/8,W/8] bool: latent cells touched by the mask (Wan VAE: frame 0, then 4 frames per latent;
    the realook_encode.latent_weight grouping)."""
    groups = [mask[:1]] + [mask[1 + 4 * j:5 + 4 * j] for j in range(4)]
    out = np.stack([g.any(0) for g in groups])
    return out.reshape(5, mask.shape[1] // 8, 8, mask.shape[2] // 8, 8).any(axis=(2, 4))


def example_weight(moving, high, zero, static_weight):
    """Loss weight [1,1,5,36,64] float32: 0 on cells touched by moving road users (the old rule) or by weight-0 redraw
    zones, static_weight on cells touched by static redraw zones, 1 elsewhere. Without zones = latent_weight(moving)."""
    weight = np.where(latent_cells(high), np.float32(static_weight), np.float32(1.0))
    weight[latent_cells(moving) | latent_cells(zero)] = 0.0
    return weight[None, None].astype(np.float32)


# ---------------------------------------------------------------------------------------------------- stage: zones
def is_target(pose):
    """A box whose real photo pixels are a trustworthy answer: static, visible, seen by the lidar."""
    return pose["static"] and pose["visibility"] >= MIN_VISIBILITY and pose["lidar_pts"] >= MIN_LIDAR_PTS


def clip_frame_zones(poses, ego_to_cam, k, dilate_px):
    """One frame: ids, redraw zone, high-weight zone (static, visible) and weight-0 zone (moving / barely visible)."""
    ids, _ = pinhole_instance_map([probe.pose_corners(p, "detected") for p in poses], ego_to_cam, k)
    good = [i for i, p in enumerate(poses) if is_target(p)]
    rest = [i for i in range(len(poses)) if i not in good]
    car = probe.dilate(ids >= 0, dilate_px)
    high = probe.dilate(np.isin(ids, good), dilate_px) if good else np.zeros_like(car)
    zero = probe.dilate(np.isin(ids, rest), dilate_px) if rest else np.zeros_like(car)
    return ids, car, high & car, zero & car


def photo_error(path, frame):
    with Image.open(path) as photo:
        resized = np.asarray(photo.convert("RGB").resize((W, H), Image.Resampling.LANCZOS))
    return float(np.abs(resized.astype(np.int16) - frame.astype(np.int16)).mean())


ZONE_STATE = {}


def zone_settings(a):
    return {"labels": list(LABELS), "static_speed": STATIC_SPEED, "min_visibility": MIN_VISIBILITY,
            "min_lidar_pts": MIN_LIDAR_PTS,
            "box_dilate_px": a.box_dilate_px, "min_frame_share": a.min_frame_share, "near": NEAR, "max_range_m": MAX_RANGE_M, "ground": "gt box bottom",
            "code": probe.code_digest([clip_zones, clip_frame_zones, is_target, pinhole_instance_map, ego_pose_of, pinhole_uv,
                                       scaled_intrinsic, series, frame_boxes], ["mrv.carmap"])}


def frame_boxes(nusc, sd, cam_to_ego):
    """Redraw-label devkit boxes at this sample_data's time, as probe pose dicts in its ego frame."""
    from path3_mesh_control import ASSET, VEHICLES, vehicle_size

    world_to_ego = np.linalg.inv(transform(**{k: nusc.get("ego_pose", sd["ego_pose_token"])[k]
                                              for k in ("rotation", "translation")}))
    poses = []
    for box in nusc.get_boxes(sd["token"]):
        label = CATEGORY.get(box.name)
        if label not in LABELS:
            continue
        ann = nusc.get("sample_annotation", box.token)
        speed = float(np.linalg.norm(nusc.box_velocity(box.token)[:2]))
        pose = ego_pose_of(box.center, box.orientation.rotation_matrix, box.wlh, world_to_ego)
        if math.hypot(pose["x"] - cam_to_ego[0, 3], pose["y"] - cam_to_ego[1, 3]) > MAX_RANGE_M:
            continue
        asset = ASSET[label]
        pose.update(instance=ann["instance_token"], label=label, asset=asset,
                    model=vehicle_size(pose["l"]) if asset in VEHICLES else asset,
                    speed=None if not math.isfinite(speed) else round(speed, 3),
                    static=bool(math.isfinite(speed) and speed <= STATIC_SPEED),
                    visibility=int(ann["visibility_token"] or 0), lidar_pts=int(ann["num_lidar_pts"]))
        poses.append(pose)
    return poses


def clip_zones(path):
    nusc, by_name, a, settings = ZONE_STATE["nusc"], ZONE_STATE["by_name"], ZONE_STATE["a"], ZONE_STATE["settings"]
    out = a.root / "zones" / f"{path.stem}.npz"
    if out.exists() and not a.force:
        with np.load(out) as old:
            meta = json.loads(str(old["meta"]))
        if meta.get("settings") == settings:
            return meta["stats"]
    with np.load(path) as clip:
        meta = json.loads(str(clip["meta"]))
        target = clip["target"]
    if f"{meta['scene']}_{meta['start']:03d}" != path.stem:
        return {"clip": path.stem, "error": "clip name and meta disagree"}
    sds = series(nusc, by_name[meta["scene"]], "CAM_FRONT")[meta["start"]:meta["start"] + FRAMES]
    if len(sds) != FRAMES:
        return {"clip": path.stem, "error": "short CAM_FRONT stream"}
    errors = [photo_error(a.dataroot / sds[i]["filename"], target[i]) for i in (0, FRAMES // 2, FRAMES - 1)]
    if max(errors) > a.max_photo_error:
        return {"clip": path.stem, "error": f"target photos do not match the devkit stream ({errors})"}
    ids = np.full((FRAMES, H, W), -1, np.int16)
    car, high, zero = (np.zeros((FRAMES, H, W), bool) for _ in range(3))
    cam_to_ego = np.zeros((FRAMES, 4, 4))
    ks = np.zeros((FRAMES, 3, 3))
    frames = []
    for i, sd in enumerate(sds):
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        cam_to_ego[i] = transform(cs["rotation"], cs["translation"])
        ks[i] = scaled_intrinsic(cs["camera_intrinsic"], sd["width"])
        poses = frame_boxes(nusc, sd, cam_to_ego[i])
        frame_ids, car[i], high[i], zero[i] = clip_frame_zones(poses, np.linalg.inv(cam_to_ego[i]), ks[i],
                                                               a.box_dilate_px)
        if frame_ids.max() >= np.iinfo(np.int16).max:
            raise ValueError(f"{path.stem}: too many boxes")
        ids[i] = frame_ids
        seen = set(np.unique(frame_ids[frame_ids >= 0]).tolist())
        for k_, pose in enumerate(poses):
            pose["seen_px"] = int((frame_ids == k_).sum()) if k_ in seen else 0
        frames.append(poses)
    static_seen = [sum(is_target(p) and p["seen_px"] > 0 for p in poses)
                   for poses in frames]
    stats = {"clip": path.stem, "scene": meta["scene"], "photo_error": max(errors),
             "car_share": float(car.mean()), "high_share": float(high.mean()), "zero_share": float(zero.mean()),
             "frames_high": int((high.mean(axis=(1, 2)) >= a.min_frame_share).sum()),
             "static_boxes_per_frame": float(np.mean(static_seen)),
             "moving_boxes_per_frame": float(np.mean([sum((not p["static"]) and p["seen_px"] > 0 for p in poses)
                                                      for poses in frames]))}
    record = dict(clip=path.stem, scene=meta["scene"], start=meta["start"], tokens=[sd["token"] for sd in sds],
                  settings=settings, stats=stats)
    probe.atomic_npz(out, ids=ids, car=car, high=high, zero=zero, cam_to_ego=cam_to_ego, k=ks,
                     poses=np.array(json.dumps(frames)), meta=np.array(json.dumps(record)))
    return stats


def stage_zones(a):
    import multiprocessing
    from nuscenes.nuscenes import NuScenes

    files = pair_files(a)
    if a.sample:
        files = sorted(random.Random(f"{a.seed}:sample").sample(files, min(a.sample, len(files))))
    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)
    ZONE_STATE.update(nusc=nusc, by_name={s["name"]: s for s in nusc.scene}, a=a, settings=zone_settings(a))
    (a.root / "zones").mkdir(parents=True, exist_ok=True)
    stats = []
    if a.workers > 1:
        with multiprocessing.get_context("fork").Pool(a.workers) as pool:
            for n, item in enumerate(pool.imap(clip_zones, files, chunksize=2), 1):
                stats.append(item)
                if n % 25 == 0:
                    print(f"ZONES {n}/{len(files)} last={item['clip']}", flush=True)
    else:
        for n, path in enumerate(files, 1):
            stats.append(clip_zones(path))
            if n % 25 == 0:
                print(f"ZONES {n}/{len(files)} last={path.stem}", flush=True)
    bad = [s for s in stats if "error" in s]
    probe.atomic_json(a.root / "zones" / "summary.json", {"settings": ZONE_STATE["settings"], "clips": stats})
    good = [s for s in stats if "error" not in s]
    print(f"ZONES_DONE {len(good)} clips, {len(bad)} refused {[(s['clip'], s['error']) for s in bad[:5]]}", flush=True)
    if good:
        print(describe(good, a), flush=True)
    if len(bad) > a.max_refused:
        raise SystemExit(f"{len(bad)} clips refused (> {a.max_refused})")


def describe(stats, a):
    chosen = [s for s in stats if s["frames_high"] >= a.min_frames_high]
    pick = lambda key, items: np.round(np.percentile([s[key] for s in items], [10, 50, 90]), 4).tolist() if items else []
    return (f"clips={len(stats)} car_clips(frames_high>={a.min_frames_high})={len(chosen)} | static boxes/frame p10/50/90 "
            f"all={pick('static_boxes_per_frame', stats)} chosen={pick('static_boxes_per_frame', chosen)} | high-weight "
            f"pixel share all={pick('high_share', stats)} chosen={pick('high_share', chosen)} | weight-0 zone share "
            f"chosen={pick('zero_share', chosen)} | redraw share chosen={pick('car_share', chosen)}")


def pair_files(a):
    return sorted(p for p in a.pairs.glob("*.npz") if not p.name.endswith(".partial.npz"))


# ---------------------------------------------------------------------------------------------------- stage: select
def choose(stats, old_names, a):
    """-> (car clips [(clip, hint)], old clips [clip]); deterministic in a.seed."""
    car = sorted(s["clip"] for s in stats if "error" not in s and s["frames_high"] >= a.min_frames_high)
    hints = [(clip, "mesh" if random.Random(f"{a.seed}:{clip}:hint").random() < a.mesh_share else "splat")
             for clip in car]
    count = min(len(old_names), round(len(car) * a.old_share / max(1e-9, 1 - a.old_share)))
    old = sorted(random.Random(f"{a.seed}:old").sample(sorted(old_names), count))
    return hints, old


def stage_select(a):
    summary = json.loads((a.root / "zones" / "summary.json").read_text())
    if summary["settings"] != zone_settings(a):
        raise SystemExit("zones/summary.json was built with other zone settings or code: rerun zones")
    old_names = [p.stem for p in sorted(a.old_cache.glob("*.pt"))]
    if len(old_names) < 50:
        raise SystemExit(f"only {len(old_names)} old cache files in {a.old_cache}")
    hints, old = choose(summary["clips"], old_names, a)
    if len(hints) < 50:
        raise SystemExit(f"only {len(hints)} clips with static redraw zones; loosen --min-frames-high")
    missing = [clip for clip, _ in hints if clip not in old_names]
    if missing:
        raise SystemExit(f"{len(missing)} car clips have no old cache entry (x0 + hole choice), e.g. {missing[:3]}")
    a.cache.mkdir(parents=True, exist_ok=True)
    wanted = {f"car_{clip}.pt" for clip, _ in hints} | {f"old_{clip}.pt" for clip in old}
    stray = sorted(p.name for p in a.cache.iterdir() if p.name not in wanted and not p.name.startswith("."))
    if stray:
        raise SystemExit(f"{a.cache} holds files outside this selection ({stray[:3]}...): use a fresh --cache")
    for clip in old:
        link = a.cache / f"old_{clip}.pt"
        source = Path(os.path.relpath((a.old_cache / f"{clip}.pt").resolve(), a.cache.resolve()))
        if link.is_symlink() and Path(os.readlink(link)) == source:
            continue
        link.unlink(missing_ok=True)
        link.symlink_to(source)
    record = {"settings": summary["settings"], "seed": a.seed, "min_frames_high": a.min_frames_high,
              "min_frame_share": a.min_frame_share, "mesh_share": a.mesh_share, "old_share": a.old_share,
              "static_weight": a.static_weight, "old_cache": str(a.old_cache), "cache": str(a.cache),
              "car": [{"clip": clip, "hint": hint} for clip, hint in hints], "old": old}
    probe.atomic_json(a.root / "selection.json", record)
    counts = {kind: sum(h == kind for _, h in hints) for kind in ("mesh", "splat")}
    print(f"SELECTED car={len(hints)} {counts} old={len(old)} -> {a.cache} "
          f"(car share {len(hints) / (len(hints) + len(old)):.2f})", flush=True)
    print(describe([s for s in summary["clips"] if "error" not in s], a), flush=True)


def load_selection(a):
    record = json.loads((a.root / "selection.json").read_text())
    if record["settings"] != zone_settings(a):
        raise SystemExit("selection.json was made from other zone settings or code: rerun zones + select")
    return record


# ---------------------------------------------------------------------------------------------------- stage: sheet
GREEN, RED, YELLOW, HOLE = (40, 230, 90), (255, 60, 60), (255, 220, 0), (40, 40, 110)


def draw_box_wires(image, poses, cam_to_ego, k):
    draw = ImageDraw.Draw(image)
    ego_to_cam = np.linalg.inv(cam_to_ego)
    for pose in poses:
        cam = to_camera(probe.pose_corners(pose, "detected"), ego_to_cam)
        colour = GREEN if is_target(pose) else RED
        for i, j in probe.EDGES:
            if cam[i, 2] > NEAR and cam[j, 2] > NEAR:
                (u0, v0), (u1, v1) = pinhole_uv(cam[[i, j]], k)
                if max(abs(u0), abs(u1), abs(v0), abs(v1)) < 4 * W:
                    draw.line([(u0, v0), (u1, v1)], fill=colour, width=1)
    return image


def zone_tiles(pair, zones, i, coverage, hint, valid):
    """(target photo + boxes + zone outlines, hint over dimmed control, zones) tiles for frame i."""
    poses = json.loads(str(zones["poses"]))[i]
    photo = pair["target"][i].copy()
    photo[probe.outline(zones["high"][i])] = GREEN
    photo[probe.outline(zones["zero"][i])] = RED
    boxed = draw_box_wires(Image.fromarray(photo), poses, zones["cam_to_ego"][i], zones["k"][i])
    control = np.where(coverage[i][..., None], pair["rgb"][i], 0).astype(np.uint8)
    hinted = (control * .35).astype(np.uint8)
    hinted[valid[i]] = hint[i][valid[i]]
    hinted[probe.outline(zones["car"][i])] = YELLOW
    zoned = control.copy()
    zoned[~coverage[i] & ~zones["car"][i]] = HOLE
    zoned[zones["high"][i]] = (.45 * zoned[zones["high"][i]] + [0, 120, 30]).astype(np.uint8)
    zoned[zones["zero"][i]] = (.45 * zoned[zones["zero"][i]] + [130, 0, 0]).astype(np.uint8)
    return Image.fromarray(np.asarray(boxed)), Image.fromarray(hinted), Image.fromarray(zoned)


def pair_coverage(pair, augmented):
    coverage = pair["alpha"] >= KEEP
    if augmented:
        coverage &= pair["chase_alpha"] >= KEEP
    return coverage


def stage_sheet(a):
    summary = {s["clip"]: s for s in json.loads((a.root / "zones" / "summary.json").read_text())["clips"]
               if "error" not in s}
    selection = json.loads((a.root / "selection.json").read_text()) if (a.root / "selection.json").exists() else None
    hints = {c["clip"]: c["hint"] for c in selection["car"]} if selection else {}
    pool = sorted(hints) if hints else sorted(c for c, s in summary.items() if s["frames_high"] >= a.min_frames_high)
    if not pool:
        raise SystemExit("no clip with static redraw zones to show")
    order = sorted(pool, key=lambda c: (summary[c]["scene"], c))
    picks = [order[int(j)] for j in np.linspace(0, len(order) - 1, min(a.sheet_rows, len(order)))]
    rows = []
    for clip in picks:
        with np.load(a.pairs / f"{clip}.npz") as pair_file:
            pair = {key: pair_file[key] for key in ("rgb", "alpha", "target", "chase_alpha")}
        with np.load(a.root / "zones" / f"{clip}.npz") as zone_file:
            zones = {key: zone_file[key] for key in zone_file.files}
        coverage = pair_coverage(pair, False)
        i = int(np.argmax(zones["high"].mean(axis=(1, 2))))
        kind = hints.get(clip, "splat")
        mesh_path = a.root / "mesh" / f"{clip}.npz"
        if kind == "mesh" and mesh_path.exists():
            with np.load(mesh_path) as mesh_file:
                mesh = {key: mesh_file[key] for key in ("fg", "cov")}
            hint, valid = mesh_hint(pair["rgb"], coverage, zones, mesh, a.min_colour_px)
        else:
            kind = "splat" if kind == "splat" else "mesh (not rendered yet) -> splat shown"
            hint, valid = pair["rgb"], zones["car"] & coverage
        s = summary[clip]
        tiles = zone_tiles(pair, zones, i, coverage, hint, valid)
        rows += [probe.label_tile(tiles[0], f"{clip} f{i} · target photo · boxes: green static / red moving or hidden"),
                 probe.label_tile(tiles[1], f"hint: {kind} (yellow = redraw zone)"),
                 probe.label_tile(tiles[2], f"zones: keep / hole (blue) / redraw w={a.static_weight} (green) / "
                                            f"w=0 (red) · {s['static_boxes_per_frame']:.1f} static/frame")]
    out = a.root / "report" / "pairs_contact_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    probe.with_header(probe.grid(rows, 3), f"carft pairs · {len(picks)} clips · GT boxes at the target time in the "
                                           f"target camera").save(out, quality=90)
    print(f"SHEET {out}", flush=True)


# ---------------------------------------------------------------------------------------------------- hints
def mesh_hint(rgb, coverage, zones, mesh, min_colour_px):
    """The probe's arm-C hint (realook_car_probe.scene_hints) on one clip: per box, the colour sampled from covered
    splat pixels inside its visible mesh (causal EMA per instance), and the mesh recoloured by its own shading."""
    frames = json.loads(str(zones["poses"]))
    state = probe.ColourState()
    out = np.zeros((FRAMES, H, W, 3), np.uint8)
    valid = np.zeros((FRAMES, H, W), bool)
    for i in range(FRAMES):
        ids = zones["ids"][i].astype(np.int32)
        car = zones["car"][i]
        near = probe.nearest_ids(ids)
        visible = (mesh["cov"][i] >= 128) & car
        colours = {}
        for k_, pose in enumerate(frames[i]):
            region = visible & (near == k_)
            if not region.any():
                continue
            colours[k_], _ = state.update(pose["instance"],
                                          probe.sample_colour(rgb[i], coverage[i], region, min_colour_px))
        out[i], valid[i] = probe.tint_mesh(mesh["fg"][i], mesh["cov"][i], near, colours, car)
    return out, valid


def example_inputs(pair, zones, mesh, hint_kind, augmented, min_colour_px):
    """-> (splat rgb, coverage, redraw zone, hint rgb, hint validity) for encode_3zone_context."""
    coverage = pair_coverage(pair, augmented)
    car = zones["car"]
    if hint_kind == "mesh":
        hint, valid = mesh_hint(pair["rgb"], coverage, zones, mesh, min_colour_px)
    elif hint_kind == "splat":  # the probe's arm B with --splat-fill zero: splat RGB on covered car pixels
        hint, valid = pair["rgb"], car & coverage
    else:
        raise ValueError(hint_kind)
    return pair["rgb"], coverage, car, hint, valid


# ---------------------------------------------------------------------------------------------------- stage: mesh (envs/sim)
def render_window(k):
    """Symmetric mesh-render frustum (W + 2 PAD) x (H + 2 PAD) around the principal ray and the supersampled crop
    offset that puts the principal point at k's (cx, cy). Rounding error <= 1 / (2 SCALE) px."""
    wr, hr = W + 2 * PAD, H + 2 * PAD
    ox, oy = (int(round(SCALE * (wr / 2 - k[0, 2]))), int(round(SCALE * (hr / 2 - k[1, 2]))))
    if not (0 <= ox <= SCALE * 2 * PAD and 0 <= oy <= SCALE * 2 * PAD):
        raise ValueError(f"principal point {k[0, 2]:.1f},{k[1, 2]:.1f} is more than {PAD} px off centre")
    hfov = 2 * math.degrees(math.atan(wr / 2 / k[0, 0]))
    vfov = 2 * math.degrees(math.atan(hr / 2 / k[1, 1]))
    return (wr, hr), (ox, oy), (hfov, vfov)


def panda_camera_rows(cam_to_ego):
    """Target camera (OpenCV: x right, y down, z forward) -> Panda row basis (local x right, y forward, z up, as rows in
    the Panda world under the mesh frame: x = -y_ego, y = x_ego, z = z_ego) and position."""
    to_panda = lambda v: np.array([-v[1], v[0], v[2]])
    r, t = cam_to_ego[:3, :3], cam_to_ego[:3, 3]
    return np.stack([to_panda(r[:, 0]), to_panda(r[:, 2]), to_panda(-r[:, 1])]), to_panda(t)


def emulate_mesh_camera(points, cam_to_ego, k):
    """Pixels the mesh pass gives ego points: Panda camera basis, symmetric lens, crop. For the self-test."""
    rows, position = panda_camera_rows(cam_to_ego)
    (wr, hr), (ox, oy), _ = render_window(k)
    local = (np.stack([-points[:, 1], points[:, 0], points[:, 2]], 1) - position) @ rows.T
    u = wr / 2 + k[0, 0] * local[:, 0] / local[:, 1] - ox / SCALE
    v = hr / 2 - k[1, 1] * local[:, 2] / local[:, 1] - oy / SCALE
    return np.stack([u, v], 1), local[:, 1]


LENS_PROBE = np.array([(x, y, z) for x in (8., 14., 30.) for y in (-4., 0., 4.) for z in (0., 1.5)])


def mesh_renderer_digest():
    return probe.code_digest([stage_mesh, render_window, panda_camera_rows, probe.place_mesh, probe.resolve_coverage],
                             ["path3_mesh_control"], dict(pad=PAD, scale=SCALE, wh=(W, H)))


def stage_mesh(a):
    """MetaDrive meshes (path3_mesh_control.load_models, as the probe) at the GT boxes of every frame, seen by the
    clip's TARGET camera (calibrated CAM_FRONT, pinhole k), 2x supersampled with path3's foreground matte. The lens
    is checked per clip against the pinhole projection the zones use (max error <= --max-lens-error px)."""
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.engine.engine_utils import close_engine, get_engine, initialize_engine
    from metadrive.envs.scenario_env import ScenarioEnv
    from panda3d.core import BitMask32, LMatrix4f, NodePath, Point2, Point3, loadPrcFileData
    import path3_mesh_control as p3

    selection = load_selection(a)
    clips = [c["clip"] for c in selection["car"] if c["hint"] == "mesh"][a.shard::a.shards]
    renderer = mesh_renderer_digest()
    todo = []
    for clip in clips:
        out = a.root / "mesh" / f"{clip}.npz"
        identity = {"zones_sha256": probe.sha256_file(a.root / "zones" / f"{clip}.npz"), "renderer": renderer}
        if out.exists() and not a.force:
            with np.load(out) as old:
                if probe.read_identity(old) == identity:
                    continue
        todo.append((clip, identity, out))
    print(f"MESH {len(todo)} of {len(clips)} clips to render", flush=True)
    if not todo:
        return
    loadPrcFileData("", "load-display p3headlessgl")
    (wr, hr), _, _ = render_window(np.array([[1000.0, 0, W / 2], [0, 1000.0, H / 2], [0, 0, 1]]))
    env = ScenarioEnv(dict(use_render=False, image_observation=True, norm_pixel=False,
                           sensors={"rgb": (RGBCamera, wr * SCALE, hr * SCALE)}, vehicle_config=dict(image_source="rgb"),
                           use_mesh_terrain=False, log_level=50))
    initialize_engine(env.config)
    engine = get_engine()
    worst = 0.0
    try:
        camera = engine.get_sensor("rgb")
        camera.lens.setNear(.2)
        chassis = engine.render.attachNewNode("carft chassis")
        terrain = engine.terrain  # as the probe, then lowered 10 m: GT boxes sit on the real (non-flat) road
        axis = np.arange(terrain._heightmap_size) - terrain._heightmap_size // 2
        flat = np.hypot(axis[:, None], axis[None, :]) <= 100
        terrain.get_drivable_region = lambda _: flat[..., None]
        terrain.get_terrain_semantics = lambda _: bytes(terrain.semantic_tex.getExpectedRamImageSize())
        terrain.reset((0, 0))
        terrain.origin.setZ(terrain.origin.getZ() - 10.0)
        models, ego = p3.load_models(engine, chassis)
        ego.removeNode()
        no_ego = chassis.attachNewNode("no ego")
        ego_mask = BitMask32.bit(20)
        for node in engine.render.getChildren():
            if node != chassis:
                node.hide(ego_mask)
        matte, tag = p3.matte_pass(engine, camera, no_ego, ego_mask, SCALE, wh=(wr, hr))
        bounds = {}
        for asset, model in models.items():
            low, high = model.getTightBounds()
            bounds[asset] = (np.array(low), np.array(high))
            model.detachNode()
        frame = engine.origin  # meshes hang here; ego points map to Panda (-y, x, z) under it
        pose_node = NodePath("carft camera pose")
        instances = {asset: [] for asset in models}
        first = True

        def pixels(points, offset):
            uv = []
            for x, y, z in points:
                film = Point2()
                local = camera.cam.getRelativePoint(frame, Point3(-y, x, z))
                ok = camera.lens.project(local, film)
                uv.append(((film.x + 1) / 2 * wr - offset[0] / SCALE, (1 - film.y) / 2 * hr - offset[1] / SCALE)
                          if ok else (np.nan, np.nan))
            return np.array(uv)

        for clip, identity, out in todo:
            with np.load(a.root / "zones" / f"{clip}.npz") as zone_file:
                cam_to_ego, ks = zone_file["cam_to_ego"], zone_file["k"]
                frames = json.loads(str(zone_file["poses"]))
            fg = np.zeros((FRAMES, H, W, 3), np.uint8)
            cov = np.zeros((FRAMES, H, W), np.uint8)
            clip_error = 0.0
            for i in range(FRAMES):
                (_, _), offset, (hfov, vfov) = render_window(ks[i])
                camera.lens.setFov(hfov, vfov)
                rows, position = panda_camera_rows(cam_to_ego[i])
                pose_node.setMat(LMatrix4f(*rows[0], 0, *rows[1], 0, *rows[2], 0, *position, 1))
                pos, hpr = tuple(pose_node.getPos()), tuple(pose_node.getHpr())
                camera.cam.reparentTo(frame)
                camera.cam.setPos(*pos)
                camera.cam.setHpr(*hpr)
                cam = to_camera(LENS_PROBE, np.linalg.inv(cam_to_ego[i]))
                expected = pinhole_uv(cam, ks[i])
                inside = (cam[:, 2] > .5) & (expected >= 1).all(1) & (expected < [W - 1, H - 1]).all(1)
                got = pixels(LENS_PROBE, offset)
                if inside.sum() < 4 or not np.isfinite(got[inside]).all():
                    raise SystemExit(f"{clip} f{i}: lens check needs >= 4 projected in-frame probe points")
                error = float(np.abs(got[inside] - expected[inside]).max())
                clip_error = max(clip_error, error)
                if not error < a.max_lens_error:
                    raise SystemExit(f"{clip} f{i}: mesh camera is {error:.2f} px off the pinhole projection")
                for pool in instances.values():
                    for node in pool:
                        node.hide()
                counts = dict.fromkeys(models, 0)
                for pose in frames[i]:
                    asset = pose["model"] if pose["asset"] in p3.VEHICLES else pose["asset"]
                    if asset not in models:
                        continue
                    index = counts[asset]
                    counts[asset] += 1
                    pool = instances[asset]
                    if index == len(pool):
                        pool.append(models[asset].copyTo(frame))
                        pool[-1].setTag(tag, p3.FOREGROUND)
                    probe.place_mesh(pool[index], pose, bounds[asset], "detected")
                    pool[index].show()
                if first:
                    engine.graphicsEngine.renderFrame()  # as the probe: settle buffers first
                    first = False
                image = camera.perceive(to_float=False, new_parent_node=frame, position=pos, hpr=hpr)
                rgb = np.ascontiguousarray(image[..., ::-1])
                samples = np.frombuffer(matte.getRamImageAs("R"), dtype=np.uint8).reshape(hr * SCALE, wr * SCALE)[::-1]
                crop = (slice(offset[1], offset[1] + H * SCALE), slice(offset[0], offset[0] + W * SCALE))
                fg[i], cov[i] = probe.resolve_coverage(rgb[crop], samples[crop] > 127, SCALE)
            worst = max(worst, clip_error)
            probe.atomic_npz(out, fg=fg, cov=cov, lens_error_px=np.float32(clip_error),
                             identity=np.array(json.dumps(identity, sort_keys=True)))
            print(f"MESH_OK {clip} lens_error_px={clip_error:.3f}", flush=True)
    finally:
        close_engine()
    print(f"MESH_DONE {len(todo)} clips, worst lens error {worst:.3f} px", flush=True)


def stage_mesh_sheet(a):
    """Mesh renders over the target photos (alignment check) for a spread of mesh-hint clips."""
    selection = load_selection(a)
    clips = [c["clip"] for c in selection["car"] if c["hint"] == "mesh" and (a.root / "mesh" / f"{c['clip']}.npz").exists()]
    if not clips:
        raise SystemExit("no mesh renders yet")
    picks = [clips[int(j)] for j in np.linspace(0, len(clips) - 1, min(a.sheet_rows, len(clips)))]
    tiles = []
    for clip in picks:
        with np.load(a.pairs / f"{clip}.npz") as pair_file:
            pair = {key: pair_file[key] for key in ("rgb", "alpha", "target", "chase_alpha")}
        with np.load(a.root / "zones" / f"{clip}.npz") as zone_file:
            zones = {key: zone_file[key] for key in zone_file.files}
        with np.load(a.root / "mesh" / f"{clip}.npz") as mesh_file:
            mesh = {key: mesh_file[key] for key in ("fg", "cov")}
        i = int(np.argmax(zones["high"].mean(axis=(1, 2))))
        photo = pair["target"][i].copy()
        on = mesh["cov"][i] >= 128
        photo[on] = (.6 * mesh["fg"][i][on] + .4 * photo[on]).astype(np.uint8)
        photo[probe.outline(zones["car"][i])] = YELLOW
        hint, valid = mesh_hint(pair["rgb"], pair_coverage(pair, False), zones, mesh, a.min_colour_px)
        tinted = (pair["target"][i] * .35).astype(np.uint8)
        tinted[valid[i]] = hint[i][valid[i]]
        tiles += [probe.label_tile(Image.fromarray(photo), f"{clip} f{i} · mesh (60%) over the target photo"),
                  probe.label_tile(Image.fromarray(tinted), "tinted mesh hint (colour from the splat)")]
    out = a.root / "report" / "mesh_alignment_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    probe.with_header(probe.grid(tiles, 2), "carft mesh hints at GT boxes, target camera").save(out, quality=90)
    print(f"MESH_SHEET {out}", flush=True)


# ---------------------------------------------------------------------------------------------------- stage: encode
def encode_check(vae, encode_context, rgb, coverage, cached_context):
    """First clip of a shard: the 3-zone packer with no car == vace_aligned.encode_context exactly (same VAE call
    inputs), and our recomputed old-style context matches the cached one up to bf16 / GPU noise."""
    import torch

    video_a, mask_a = probe.three_zone_video_mask(rgb, coverage, np.zeros_like(coverage), np.zeros_like(rgb))
    video_b = torch.from_numpy(rgb).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)
    mask_b = torch.from_numpy(~coverage)[None, None].float()
    video_b.masked_fill_(mask_b.bool(), 0)
    if not (torch.equal(video_a, video_b) and torch.equal(mask_a, mask_b)):
        raise SystemExit("3-zone packer inputs differ from vace_aligned.encode_context with no car zone")
    fresh = encode_context(vae, rgb, coverage).float().cpu()
    no_car = probe.encode_3zone_context(vae, rgb, coverage, np.zeros_like(coverage), np.zeros_like(rgb)).float().cpu()
    same = float((fresh - no_car).abs().max())  # identical VAE inputs; only GPU kernel nondeterminism may remain
    if same > 1e-2:
        raise SystemExit(f"no-car 3-zone context differs from encode_context by {same}")
    diff = (fresh.to(torch.bfloat16).float() - cached_context.float()).abs()
    print(f"ENCODE_CHECK packer inputs identical; no-car 3-zone vs encode_context max {same:.2e}; vs cached old "
          f"context mean {diff.mean():.5f} max {diff.max():.4f}", flush=True)
    if diff.mean() > .05:
        raise SystemExit("recomputed old-style context is far from the cached one: wrong pair / cache pairing")


def stage_encode(a):
    import torch
    from train_vace_sim import atomic_save, load_codec
    from vace_aligned import encode_context

    probe.check_env()
    selection = load_selection(a)
    if Path(selection["cache"]).resolve() != a.cache.resolve():
        raise SystemExit(f"selection.json targets {selection['cache']}, not {a.cache}")
    car = selection["car"][a.shard::a.shards]
    device = torch.device(os.environ.get("MRV_CARFT_DEVICE", "cuda"))
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16) \
        if device.type == "cuda" else torch.float32
    vae = load_codec(device, dtype)
    checked = False
    done = 0
    for item in car:
        clip, kind = item["clip"], item["hint"]
        out = a.cache / f"car_{clip}.pt"
        if out.exists() and checked:
            continue
        old = torch.load(a.old_cache / f"{clip}.pt", map_location="cpu", weights_only=True)
        with np.load(a.pairs / f"{clip}.npz") as pair_file:
            pair = {key: pair_file[key] for key in ("rgb", "alpha", "target", "chase_alpha", "moving")}
            meta = json.loads(str(pair_file["meta"]))
        if (old["meta"]["scene"], old["meta"]["start"]) != (meta["scene"], meta["start"]):
            raise SystemExit(f"{clip}: old cache entry belongs to {old['meta']['scene']} {old['meta']['start']}")
        augmented = bool(old["meta"]["hole_augmented"])
        with np.load(a.root / "zones" / f"{clip}.npz") as zone_file:
            zones = {key: zone_file[key] for key in zone_file.files}
        mesh = None
        if kind == "mesh":
            mesh_path = a.root / "mesh" / f"{clip}.npz"
            with np.load(mesh_path) as mesh_file:
                identity = {"zones_sha256": probe.sha256_file(a.root / "zones" / f"{clip}.npz"),
                            "renderer": mesh_renderer_digest()}
                if probe.read_identity(mesh_file) != identity:
                    raise SystemExit(f"{mesh_path} is not bound to the current zones / mesh renderer: rerun mesh")
                mesh = {key: mesh_file[key] for key in ("fg", "cov")}
        rgb, coverage, car_zone, hint, valid = example_inputs(pair, zones, mesh, kind, augmented, a.min_colour_px)
        if not checked:
            encode_check(vae, encode_context, rgb, coverage, old["context"])
            checked = True
            if out.exists():
                continue
        context = probe.encode_3zone_context(vae, rgb, coverage, car_zone, hint, valid).cpu().to(torch.bfloat16)
        weight = torch.from_numpy(example_weight(pair["moving"], zones["high"], zones["zero"], a.static_weight))
        if old["x0"].shape != (1, 16, 5, 36, 64) or context.shape != (1, 96, 5, 36, 64):
            raise SystemExit(f"{clip}: unexpected latent shapes")
        atomic_save({"x0": old["x0"], "context": context, "weight": weight,
                     "meta": dict(meta, hole_augmented=augmented, hint=kind, carft=True,
                                  coverage=float(coverage.mean()), moving=float(pair["moving"].mean()),
                                  redraw=float(car_zone.mean()), high=float(zones["high"].mean()),
                                  zero=float(zones["zero"].mean()), hint_valid=float(valid.sum() / max(car_zone.sum(), 1)),
                                  static_weight=a.static_weight)}, out)
        done += 1
        if done % 25 == 0:
            print(f"ENCODED {done} last={clip} hint={kind} redraw={car_zone.mean():.3f}", flush=True)
    print(f"ENCODE_DONE shard {a.shard}/{a.shards} encoded {done} of {len(car)}", flush=True)


def stage_cache_check(a):
    """Before training: every selected file is present, loadable and well formed; nothing else is in the cache."""
    import torch

    selection = load_selection(a)
    wanted = {f"car_{c['clip']}.pt" for c in selection["car"]} | {f"old_{c}.pt" for c in selection["old"]}
    names = {p.name for p in a.cache.glob("*.pt")}
    if names != wanted:
        raise SystemExit(f"cache differs from selection: missing {sorted(wanted - names)[:3]}, extra "
                         f"{sorted(names - wanted)[:3]}")
    shares = []
    for name in sorted(wanted):
        item = torch.load(a.cache / name, map_location="cpu", weights_only=True)
        if item["x0"].shape != (1, 16, 5, 36, 64) or item["context"].shape != (1, 96, 5, 36, 64) or \
                item["weight"].shape != (1, 1, 5, 36, 64):
            raise SystemExit(f"{name}: bad shapes")
        if name.startswith("car_"):
            shares.append(float((item["weight"] > 1).float().mean()))
    print(f"CACHE_OK {len(wanted)} files ({len(selection['car'])} car, {len(selection['old'])} old); "
          f"high-weight latent cells per car clip mean {np.mean(shares):.3f}", flush=True)


# ---------------------------------------------------------------------------------------------------- stage: report
PANELS = (("u3000", "baseline", "u3000 · baseline (keep everywhere)"),
          ("step", "baseline", "STEP · baseline (keep everywhere)"),
          ("u3000", "c2_u3000_mesh3d", "u3000 · car zone, tinted mesh (C2, before)"),
          ("step", "b1_u3000_splat", "STEP · car zone, splat hint (B1)"),
          ("step", "c2_u3000_mesh3d", "STEP · car zone, tinted mesh (C2)"))
SAME = ("noise_sha256", "seed", "sample_steps", "revision", "control_sha256", "hints_sha256", "redraw_labels",
        "cull_rule", "blend_windows", "hint", "arm")


def load_arm(path, ticks):
    import torch

    if not path.is_file():
        raise SystemExit(f"missing arm render {path}")
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item["ticks"].tolist() != list(ticks) or tuple(item["rgb"].shape[1:]) != (3, H, W):
        raise SystemExit(f"{path}: timeline or shape differs from the probe hints")
    return item["rgb"].permute(0, 2, 3, 1).numpy(), item["identity"]


def stage_report(a):
    from realook_composite import paste

    step_root = a.eval_root / f"step-{a.step:05d}"
    checkpoint = a.fit / f"checkpoint-{a.step:05d}.pt"
    checkpoint_sha = probe.sha256_file(checkpoint)
    sprite = dict(np.load(a.sprite))
    out_dir = step_root / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"step": a.step, "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_sha, "scenes": {}}
    for scene in a.scenes:
        _, ticks, _, rgb, coverage = probe.ffgs_inputs(a.ffgs, scene)
        with np.load(a.probe_root / "hints" / f"{scene}.npz") as hint_file:
            compare, car = hint_file["compare"], hint_file["car"]
            if hint_file["ticks"].tolist() != ticks:
                raise SystemExit(f"{scene}: probe hints are off the FF-GS timeline")
        arms, identities = {}, {}
        for source, arm, _ in PANELS:
            root = a.probe_root if source == "u3000" else step_root
            arms[source, arm], identities[source, arm] = load_arm(root / "arms" / arm / f"{scene}_s0.pt", ticks)
        for (source, arm), identity in identities.items():
            want = probe.sha256_file(U3000) if source == "u3000" else checkpoint_sha
            if identity.get("checkpoint_sha256") != want:
                raise SystemExit(f"{scene} {source} {arm}: rendered with another checkpoint")
            _, reference = load_arm(a.probe_root / "arms" / arm / f"{scene}_s0.pt", ticks)  # the probe's u3000 render
            bad = [key for key in SAME if identity.get(key) != reference.get(key)]
            if bad:
                raise SystemExit(f"{scene} {source} {arm}: not like-for-like with the u3000 render ({bad})")
        used = np.flatnonzero(compare)
        first, last = used[0], used[-1]

        def mean_abs(x, y, region):
            total = count = 0
            for i in used:
                m = region[i]
                if m.any():
                    total += float(np.abs(x[i].astype(np.int16) - y[i].astype(np.int16))[m].sum())
                    count += int(m.sum()) * 3
            return round(total / max(count, 1), 3)

        outside = ~car
        new, old = arms["step", "baseline"], arms["u3000", "baseline"]
        metrics["scenes"][scene] = {
            "compared_ticks": int(len(used)),
            "baseline_drift_outside_car": mean_abs(new, old, outside),
            "baseline_drift_inside_car": mean_abs(new, old, car),
            "c2_change_inside_car": mean_abs(arms["step", "c2_u3000_mesh3d"], arms["u3000", "c2_u3000_mesh3d"], car),
            "c2_vs_baseline_outside_car": mean_abs(arms["step", "c2_u3000_mesh3d"], new, outside),
            "b1_vs_baseline_outside_car": mean_abs(arms["step", "b1_u3000_splat"], new, outside)}

        def control(i):
            tile = np.where(coverage[i][..., None], rgb[i], 0).astype(np.uint8)
            tile[probe.outline(car[i])] = (255, 230, 0)
            return tile

        def frame(i):
            tiles = [probe.label_tile(Image.fromarray(control(i)), "FF-GS control + car_mask")]
            tiles += [probe.label_tile(Image.fromarray(paste(arms[source, arm][i], sprite)),
                                       label.replace("STEP", f"step {a.step}")) for source, arm, label in PANELS]
            return np.asarray(probe.with_header(probe.grid(tiles, 3), f"{scene} · t{ticks[i]:04d} · car-redraw "
                                                                       f"fine-tune step {a.step} · {probe.LABEL}"))

        held = frame(first)

        def frames():
            nonlocal held
            for i in range(first, last + 1):
                if compare[i]:
                    held = frame(i)
                yield held

        video = out_dir / f"carft_step{a.step:05d}_{scene}.mp4"
        probe.write_video(frames(), (held.shape[1], held.shape[0]), video)
        stills = [Image.fromarray(frame(i)) for i in probe.busiest(car, compare, 3)]
        sheet = Image.new("RGB", (stills[0].width, sum(s.height for s in stills)))
        for n, still in enumerate(stills):
            sheet.paste(still, (0, n * still.height))
        sheet.save(out_dir / f"carft_step{a.step:05d}_{scene}_frames.jpg", quality=90)
        print(f"VIDEO {video} {metrics['scenes'][scene]}", flush=True)
    probe.atomic_json(out_dir / "metrics.json", metrics)
    print(f"REPORT_OK step {a.step} -> {out_dir}", flush=True)


# ---------------------------------------------------------------------------------------------------- self-test
def self_test():
    import ast
    import inspect

    rng = np.random.default_rng(0)
    notes = []

    # Constants and copied helpers equal their sources.
    def source_of(path, name):
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return ast.get_source_segment(path.read_text(), node)
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
                return ast.literal_eval(node.value)
        raise AssertionError(f"{name} not in {path}")

    scripts = Path(probe.module_file("realook_car_probe")).parent
    pairs_src = scripts / "realook_pairs.py" if (scripts / "realook_pairs.py").exists() else ROOT / "scripts" / "realook_pairs.py"
    encode_src = scripts / "realook_encode.py" if (scripts / "realook_encode.py").exists() else ROOT / "scripts" / "realook_encode.py"
    def body(code):
        node = ast.parse(code).body[0]
        if isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant):
            node.body = node.body[1:]  # docstring
        return ast.dump(node)

    assert body(inspect.getsource(series)) == body(source_of(pairs_src, "series")), "series differs from realook_pairs"
    assert source_of(encode_src, "KEEP") == KEEP
    assert "> .2 or np.isnan(speed)" in pairs_src.read_text() and STATIC_SPEED == .2
    assert set(LABELS) == {"car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian"}
    assert all(CATEGORY[c] in LABELS for c in CATEGORY if c.startswith(("vehicle.car", "vehicle.bus", "human.")))

    # A nuScenes-like front camera: 1266 px focal at 1600 px, principal point off centre.
    k = scaled_intrinsic([[1266.4, 0, 816.3], [0, 1266.4, 491.5], [0, 0, 1]], 1600)
    cam_to_ego = np.eye(4)
    cam_to_ego[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # cam z = ego x, cam x = -ego y
    yaw_tilt = math.radians(1.5)
    tilt = np.array([[math.cos(yaw_tilt), -math.sin(yaw_tilt), 0], [math.sin(yaw_tilt), math.cos(yaw_tilt), 0], [0, 0, 1]])
    cam_to_ego[:3, :3] = tilt @ cam_to_ego[:3, :3]
    cam_to_ego[:3, 3] = (1.70, 0.02, 1.51)
    ego_to_cam = np.linalg.inv(cam_to_ego)

    # Pose from a global box: corners equal the devkit's (no roll / pitch), any ego pose.
    world_to_ego = np.linalg.inv(transform([math.cos(.35), 0, 0, math.sin(.35)], [400.0, 1200.0, 0.0]))
    yaw_world = 1.1
    rot = np.array([[math.cos(yaw_world), -math.sin(yaw_world), 0], [math.sin(yaw_world), math.cos(yaw_world), 0], [0, 0, 1]])
    center, wlh = np.array([410.0, 1212.0, .8]), (1.9, 4.6, 1.6)
    pose = ego_pose_of(center, rot, wlh, world_to_ego)
    corners_world = center + (rot @ (np.array([[sx * wlh[1] / 2, sy * wlh[0] / 2, sz * wlh[2] / 2]
                                               for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]).T)).T
    corners_ego = corners_world @ world_to_ego[:3, :3].T + world_to_ego[:3, 3]
    ours = probe.pose_corners(pose, "detected")
    assert all(np.abs(corners_ego - p).sum(1).min() < 1e-6 for p in ours), "pose corners differ from the box"
    try:
        from nuscenes.utils.data_classes import Box
        from pyquaternion import Quaternion
    except ImportError as error:
        notes.append(f"devkit Box check skipped ({error})")
    else:
        box = Box(center, wlh, Quaternion(axis=[0, 0, 1], angle=yaw_world))
        devkit = box.corners().T @ world_to_ego[:3, :3].T + world_to_ego[:3, 3]
        assert all(np.abs(devkit - p).sum(1).min() < 1e-6 for p in ours), "pose corners differ from Box.corners()"
        assert np.abs(ego_pose_of(box.center, box.orientation.rotation_matrix, box.wlh, world_to_ego)["yaw"]
                      - pose["yaw"]) < 1e-9

    # Pinhole box raster: depth-tested, near-clipped, equal to the convex hull of a fully visible box.
    try:
        from mrv import carmap  # noqa: F401  (needs torch)
    except ImportError as error:
        notes.append(f"pinhole raster checks skipped ({error})")
    else:
        import cv2

        lead = dict(x=12.0, y=0.5, yaw=.2, w=1.9, l=4.5, h=1.5, zb=0.0)
        truck = dict(x=22.0, y=0.0, yaw=0.0, w=2.5, l=10.0, h=3.4, zb=0.0)
        ids, _ = pinhole_instance_map([probe.pose_corners(p, "detected") for p in (truck, lead)], ego_to_cam, k)
        cam = to_camera(probe.pose_corners(lead, "detected"), ego_to_cam)
        hull = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.rint(pinhole_uv(cam, k) - .5).astype(np.int32)), 1)
        iou = ((ids == 1) & (hull > 0)).sum() / ((ids == 1) | (hull > 0)).sum()
        assert iou > .95, f"lead-car raster vs convex hull IoU {iou:.3f}"
        centre_uv = np.rint(pinhole_uv(to_camera(np.array([[lead["x"] - 2.25, lead["y"], .75]]), ego_to_cam), k)[0]).astype(int)
        assert ids[centre_uv[1], centre_uv[0]] == 1, "the nearer car must own its pixels"
        assert (ids == 0).any(), "the truck must stay visible around the car"
        behind, _ = pinhole_instance_map([probe.pose_corners(dict(lead, x=-8.0), "detected")], ego_to_cam, k)
        assert not (behind >= 0).any(), "a box behind the camera must not be drawn"
        beside, _ = pinhole_instance_map([probe.pose_corners(dict(lead, x=2.5, y=-2.2), "detected")], ego_to_cam, k)
        assert (beside >= 0).any() and (beside >= 0).mean() < .9, "a box across the near plane is clipped, not exploded"
        poses = [dict(lead, static=True, visibility=4, lidar_pts=80), dict(truck, static=False, visibility=4, lidar_pts=90),
                 dict(lead, x=30.0, y=-3.0, static=True, visibility=1, lidar_pts=40),
                 dict(lead, x=25.0, y=-7.0, static=True, visibility=4, lidar_pts=2)]
        frame_ids, car, high, zero = clip_frame_zones(poses, ego_to_cam, k, 5.0)
        assert high.sum() > (frame_ids == 0).sum() and not (high & ~probe.dilate(frame_ids == 0, 5)).any()
        assert zero.any() and (car >= (high | zero)).all() and car.sum() > (frame_ids >= 0).sum()
        assert (frame_ids == 3).any() and not (high & (frame_ids == 3)).any(), "a box without lidar points is not a target"

    # Mesh camera: Panda basis + symmetric lens + crop == the pinhole projection the zones use.
    points = np.stack([rng.uniform(5, 50, 400), rng.uniform(-10, 10, 400), rng.uniform(-.5, 3, 400)], 1)
    uv_mesh, depth = emulate_mesh_camera(points, cam_to_ego, k)
    cam = to_camera(points, ego_to_cam)
    assert np.abs(depth - cam[:, 2]).max() < 1e-9
    assert np.abs(uv_mesh - pinhole_uv(cam, k)).max() <= .5 / SCALE + 1e-9, "mesh camera crop is off the pinhole"
    rows, _ = panda_camera_rows(cam_to_ego)
    assert np.allclose(rows @ rows.T, np.eye(3)) and np.linalg.det(rows) > 0, "Panda camera basis must be a rotation"
    try:
        render_window(scaled_intrinsic([[1266.4, 0, 1000.0], [0, 1266.4, 491.5], [0, 0, 1]], 1600))
        raise AssertionError("a principal point far off centre must be refused")
    except ValueError:
        pass

    # Weights: no zones == the old latent_weight; static cells up-weighted; moving and weight-0 zones win.
    moving = np.zeros((FRAMES, H, W), bool)
    moving[3, 100:140, 300:360] = True
    high = np.zeros_like(moving)
    high[:, 40:80, 40:120] = True
    high[3, 100:120, 320:340] = True                                       # overlaps the moving road user (slot 1)
    zero = np.zeros_like(moving)
    zero[16, 200:216, 400:420] = True
    empty = np.zeros_like(moving)
    w0 = example_weight(moving, empty, empty, 2.5)
    try:
        from realook_encode import latent_weight
    except ImportError as error:
        notes.append(f"latent_weight equivalence skipped ({error})")
    else:
        assert np.array_equal(w0, latent_weight(moving).float().numpy()), "no zones must equal realook_encode weights"
    w = example_weight(moving, high, zero, 2.5)
    assert w.shape == (1, 1, 5, 36, 64) and w.dtype == np.float32
    # latent slots: 0 = frame 0, 1 = frames 1-4, 2 = frames 5-8, 3 = frames 9-12, 4 = frames 13-16
    assert (w[0, 0, :, 5:10, 5:15] == 2.5).all(), "static zone cells are up-weighted in every slot"
    assert (w[0, 0, 1, 12:18, 37:45] == 0).all(), "moving road users win over a static zone in the same cell"
    assert (w[0, 0, 2, 12:18, 37:45] == 1).all() and (w[0, 0, 4, 25:27, 50:53] == 0).all()
    assert (w[0, 0, 3, 25:27, 50:53] == 1).all() and (w[0, 0, :, 30:, :30] == 1).all()
    assert (w0 == np.where(latent_cells(moving), 0, 1)[None, None]).all()

    # 3-zone packing == inference packing (probe.encode_3zone_context) and == vace_aligned.encode_context without cars.
    try:
        import torch
        import torch.nn.functional as F
        from types import SimpleNamespace
        from diffusers import WanVACEPipeline  # noqa: F401
    except ImportError as error:
        notes.append(f"packing equivalence skipped ({error})")
    else:
        class PoolVAE:
            """Linear stand-in for the Wan VAE (as the probe's self-test): latent cell = mean of its pixels."""
            device = torch.device("cpu")
            dtype = torch.float32
            config = SimpleNamespace(z_dim=16, latents_mean=[0.0] * 16, latents_std=[1.0] * 16)

            def encode(self, video):
                frames = torch.cat([video[:, :, :1], video[:, :, 1:].reshape(1, 3, 4, 4, H, W).mean(3)], 2)
                latent = F.avg_pool3d(frames, (1, 8, 8)).repeat(1, 6, 1, 1, 1)[:, :16]
                return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

        from vace_aligned import encode_context
        pair = {"rgb": rng.integers(170, 256, (FRAMES, H, W, 3), dtype=np.uint8),
                "alpha": np.where(rng.random((FRAMES, H, W)) < .7, 200, 3).astype(np.uint8),
                "chase_alpha": np.where(rng.random((FRAMES, H, W)) < .8, 255, 0).astype(np.uint8)}
        pair["alpha"][:, :, 256:] = 0
        zones = {"car": np.zeros((FRAMES, H, W), bool)}
        for augmented in (False, True):
            rgb, coverage, car, hint, valid = example_inputs(pair, zones, None, "splat", augmented, 30)
            assert np.array_equal(coverage, (pair["alpha"] >= KEEP) & ((pair["chase_alpha"] >= KEEP) | (not augmented)))
            base = encode_context(PoolVAE(), rgb, coverage)
            ours = probe.encode_3zone_context(PoolVAE(), rgb, coverage, car, hint, valid)
            assert torch.equal(base, ours), "no redraw zone must reproduce the old training/inference context exactly"
        zones["car"][:, 64:128, 128:192] = True                            # a car over splat
        zones["car"][:, 64:128, 320:384] = True                            # a car over a hole
        rgb, coverage, car, hint, valid = example_inputs(pair, zones, None, "splat", False, 30)
        assert np.array_equal(valid, car & coverage)
        context = probe.encode_3zone_context(PoolVAE(), rgb, coverage, car, hint, valid)
        cell = lambda z: torch.from_numpy(z[0].reshape(36, 8, 64, 8).all(axis=(1, 3)))
        keep, hole, redraw = cell(coverage & ~car), cell(~coverage & ~car), cell(car & coverage)
        assert (context[0, 32:][:, :, cell(car)] == 1).all() and (context[0, 32:][:, :, keep] == 0).all()
        assert (context[0, 16:32][:, :, redraw] > 0).all() and (context[0, 16:32][:, :, keep | hole] == 0).all()
        assert (context[0, :16][:, :, cell(car)] == 0).all() and (context[0, :16][:, :, keep] > 0).all()
        # Mesh hint: tinted from the splat colour of the car, only on mesh pixels inside the redraw zone.
        zones = {"car": np.zeros((FRAMES, H, W), bool), "ids": np.full((FRAMES, H, W), -1, np.int16),
                 "poses": np.array(json.dumps([[{"instance": "a"}]] * FRAMES))}
        zones["ids"][:, 60:120, 100:220] = 0
        zones["car"][:, 55:125, 95:225] = True
        dark = dict(pair, rgb=np.full((FRAMES, H, W, 3), 200, np.uint8), alpha=np.full((FRAMES, H, W), 255, np.uint8))
        dark["rgb"][:, 60:120, 100:220] = (25, 25, 30)
        mesh = {"fg": np.full((FRAMES, H, W, 3), 150, np.uint8), "cov": np.zeros((FRAMES, H, W), np.uint8)}
        mesh["cov"][:, 62:118, 105:215] = 255
        rgb, coverage, car, hint, valid = example_inputs(dark, zones, mesh, "mesh", False, 30)
        assert valid.any() and not (valid & ~car).any() and not valid[:, :62].any()
        assert probe.luma(hint[valid]).max() < 40, "a dark car must give a dark mesh hint"
        context = probe.encode_3zone_context(PoolVAE(), rgb, coverage, car, hint, valid)
        assert torch.isfinite(context).all()

    # Selection: deterministic, about half mesh, old share as asked.
    class Args:
        seed, min_frames_high, mesh_share, old_share = 0, 9, .5, .5
    stats = [{"clip": f"scene-{n:04d}_000", "frames_high": n % 17} for n in range(400)]
    car, old = choose(stats, [s["clip"] for s in stats], Args)
    assert choose(stats, [s["clip"] for s in stats], Args) == (car, old)
    assert len(old) == len(car) == sum(s["frames_high"] >= 9 for s in stats)
    assert .4 < sum(h == "mesh" for _, h in car) / len(car) < .6
    print("SELF_TEST_OK carft: copied helpers == realook_pairs / realook_encode, GT box pose == devkit corners, "
          "pinhole raster (hull IoU, occlusion, near clip), zones, mesh camera == pinhole within "
          f"{.5 / SCALE} px, weights (== latent_weight without zones), 3-zone packing == encode_context without cars and "
          f"== the probe packer with cars, mesh tint, selection{' | notes: ' + '; '.join(notes) if notes else ''}",
          flush=True)


# ---------------------------------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("self-test", "zones", "select", "sheet", "mesh", "mesh-sheet", "encode",
                                     "cache-check", "report"))
    p.add_argument("--root", type=Path, default=Path("runs/realook/carft"))
    p.add_argument("--pairs", type=Path, default=Path("runs/realook/pairs"))
    p.add_argument("--old-cache", type=Path, default=Path("runs/realook/cache"))
    p.add_argument("--cache", type=Path, default=Path("runs/realook/cache-carft"))
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes_full"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sample", type=int, default=0, help="zones: only a deterministic sample of N clips")
    p.add_argument("--force", action="store_true")
    p.add_argument("--box-dilate-px", type=float, default=5.0, help="== the probe default")
    p.add_argument("--max-photo-error", type=float, default=2.0, help="mean |resized devkit photo - pair target| /255")
    p.add_argument("--max-refused", type=int, default=20)
    p.add_argument("--min-frame-share", type=float, default=.004, help="a frame counts when >= this share is static zone")
    p.add_argument("--min-frames-high", type=int, default=9, help="car clip: frames (of 17) with static zones")
    p.add_argument("--mesh-share", type=float, default=.5, help="share of car clips with the mesh hint (else splat)")
    p.add_argument("--old-share", type=float, default=.5, help="share of old unchanged pairs in the training cache")
    p.add_argument("--static-weight", type=float, default=2.5)
    p.add_argument("--min-colour-px", type=int, default=30, help="== the probe default")
    p.add_argument("--max-lens-error", type=float, default=1.0)
    p.add_argument("--sheet-rows", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--step", type=int, help="report: fine-tune step")
    p.add_argument("--fit", type=Path, default=Path("runs/realook/fit-carft"))
    p.add_argument("--eval-root", type=Path, default=Path("runs/realook/carft/eval"))
    p.add_argument("--probe-root", type=Path, default=PROBE_ROOT)
    p.add_argument("--ffgs", type=Path, default=probe.FFGS)
    p.add_argument("--sprite", type=Path, default=probe.SPRITE)
    p.add_argument("--scenes", nargs="+", default=list(probe.SCENES))
    a = p.parse_args()
    if a.stage == "self-test":
        self_test()
        return
    {"zones": stage_zones, "select": stage_select, "sheet": stage_sheet, "mesh": stage_mesh,
     "mesh-sheet": stage_mesh_sheet, "encode": stage_encode, "cache-check": stage_cache_check,
     "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    main()
