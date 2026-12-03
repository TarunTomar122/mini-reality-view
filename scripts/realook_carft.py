"""Real-look car-redraw fine-tune ("carft"): teach the real-look VACE LoRA to redraw parked cars and people.

Why: the training-free car probe (realook_car_probe.py) showed that our LoRA (runs/realook/fit-warm3e5/checkpoint-03000)
treats a redraw zone as a hole: with the splat smudge as hint it erases cars, with the tinted mesh as hint it copies the
generic mesh look. It never saw a redraw zone with a real car as the answer (realook_pairs.py gives moving road users
loss weight 0 and has no redraw zones at all). This builds exactly those examples from the existing real-photo pairs.

Per pair clip (realook_pairs.py: splats from the rig at s_i = t_i + delta, rendered at CAM_FRONT(t_i), real photo as
target), with nuScenes devkit boxes at the TARGET time t_i projected into the target camera:
  redraw zone  = projected cars / trucks / buses / trailers / construction vehicles / pedestrians (the probe's labels),
                 depth-tested box faces dilated by 5 px (the probe's box_dilate_px)   -> VACE mask 1, hint in reactive
  high weight  = redraw zones of boxes passing EVERY gate (gate_failures): static (speed <= 0.2 m/s; unknown = moving),
                 annotated on both bracketing keyframes (off keyframes the devkit interpolates but returns the later
                 annotation), visibility >= 40 % and >= 5 lidar points on both, AND evidence in CAM_FRONT at this frame:
                 >= 60 % of the projected box inside the image, >= 5 points of the nearest LIDAR_TOP sweep inside the
                 box and seen by the camera, <= 30 % of the points on its pixels 1 m+ in front of it  -> weight 2.5
  weight 0     = redraw zones of every other box (still redrawn), and the pair's own moving mask; on latent cells
                 touched by both, weight 0 wins. Clips are selected on the FINAL weight: >= --min-high-cells
                 weight-2.5 latent cells in >= --min-high-slots latent slots, before the 1:1 old-pair mix is drawn
  elsewhere    = the unchanged keep / hole rule (opacity >= 0.10, plus the same chase-hole augmentation the old cache
                 drew for that clip), loss weight 1
The hint is the probe's arm-B splat (splat RGB on covered car pixels, others black/hole) or the probe's arm-C tinted
3D mesh (MetaDrive meshes at the GT boxes, rendered by the TARGET camera, tinted from the splat colour), chosen 50/50
per clip, so both eval arms (b1 splat, c2 mesh) are trained. About half the training cache is the old pairs unchanged
(symlinked), so the model keeps the street.
The context is packed by realook_car_probe.encode_3zone_context (the probe's inference packer), which with an empty car
mask gives vace_aligned.encode_context's VAE inputs (the realook inference/training packer) bit-exactly on the CPU; on a
GPU encode_context's pixels can sit 1 float32 ULP away (CUDA divides by a scalar as a * (1 / b)), so encode_check proves
identical packing ops bit-exactly and bounds the context gap (self-test asserts both).

Stages (slurm/realook_carft.sh chains them; outputs under --root, default runs/realook/carft2):
  zones     (.venv, CPU, devkit)  zones/<clip>.npz + zones/summary.json; checks each clip's target photos
  select    (.venv, CPU)          selection.json: car clips (+ hint kind) and the old-pair mix; links old cache files
  sheet     (.venv, CPU)          report/weights_contact_sheet.jpg: photo + gated boxes | hint | final loss weight
  mesh      (envs/sim, 2080 Ti)   mesh/<clip>.npz: meshes at the GT boxes seen by the target camera (lens-checked)
  encode    (.venv, GPU)          <cache>/car_<clip>.pt (x0 reused from the old cache, new context, float weight),
                                  bound to pair / old entry / zones / mesh / settings / code (example_identity)
  cache-check (.venv, CPU)        every entry bound to its current inputs; cache_manifest.json
  eval-preflight (probe_env)      eval imports the probe's vace_aligned + train_vace_sim; render digest == probe's
  report    (.venv, CPU)          eval side-by-side MP4s (6 panels) + metrics for one fine-tune step
  self-test (CPU)                 packing equivalence, projections, weights, selection, hints
"""
import argparse
import hashlib
import io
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
# The two above are ALL-camera annotation fields (Astra 3 Dec). A weight-2.5 box must also show evidence in the target
# CAM_FRONT view at this exact frame; anything uncertain stays a redraw zone with loss weight 0:
MIN_IN_IMAGE = .6              # share of the projected box rectangle inside the 512x288 frame (box fully ahead of NEAR)
MIN_FRONT_PTS = 5              # nearest LIDAR_TOP sweep points inside the box (0.25 m above its bottom) seen by CAM_FRONT
MAX_OCCLUDED = .3              # lidar points on the box's own pixels >= 1 m nearer than its face, over (those + inside)
OCCLUDER_MARGIN_M = 1.0
BOX_MARGIN_M = .2              # box grown by this for the inside-point count (box / sweep timing, annotation slack)
GROUND_CUT_M = .25             # inside points must sit this far above the box bottom (no road points in empty boxes)
LIDAR_MAX_DT_S = .06           # nearest sweep must be within 60 ms of the camera frame (LIDAR_TOP runs at 20 Hz)
EGO_HITS = dict(x=[-3.1, 4.4], y=1.7, z=2.5)  # probe.EGO_BOX grown 0.5 m: our own car's lidar returns are dropped
# (a list, not a tuple: zone_settings is compared with its own JSON reload; zone_settings also normalises via JSON)
SLOT_MIN_CELLS = 4             # a latent slot counts as supported with >= 4 surviving weight-2.5 cells
NEAR = 0.2                     # box faces clipped at 0.2 m, as mrv.carmap.paint_box
MAX_RANGE_M = probe.MAX_RANGE_M
PAD = 32                       # mesh render margin (px at 512x288) for the off-centre principal point
SCALE = 2                      # mesh supersampling, as the probe
U3000 = probe.U3000
PROBE_ROOT = Path("runs/realook/car_probe")
TAG = "carft2"                 # fresh roots: nothing from the cancelled carft prep (3771156-59) is reused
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
def gate_failures(pose):
    """Why a box is not a weight-2.5 target ([] = target). Annotation gates (static, both bracketing keyframes
    annotated, all-camera visibility, lidar points) plus target-view evidence from add_evidence (in frame, lidar points
    inside the box seen by CAM_FRONT, not hidden behind something the boxes do not know about)."""
    fails = []
    if not pose["static"]:
        fails.append("moving")
    if not pose.get("bracketed", False):
        fails.append("bracket")
    if pose["visibility"] < MIN_VISIBILITY:
        fails.append("vis")
    if pose["lidar_pts"] < MIN_LIDAR_PTS:
        fails.append("pts")
    if pose.get("in_image", 0.0) < MIN_IN_IMAGE:
        fails.append("frame")
    if pose.get("front_pts", 0) < MIN_FRONT_PTS:
        fails.append("front_pts")
    if pose.get("occluded", 1.0) > MAX_OCCLUDED:
        fails.append("occluded")
    return fails


def is_target(pose):
    """A box whose real photo pixels are a trustworthy answer: every gate passes."""
    return not gate_failures(pose)


def legacy_target(pose):
    """The cancelled carft rule (later annotation only, no target-view evidence): for the before/after report."""
    return pose["static"] and pose["visibility_next"] >= MIN_VISIBILITY and pose["lidar_pts_next"] >= MIN_LIDAR_PTS


def in_image_share(cam, k):
    """Share of the projected box rectangle inside the frame; 0 when any corner is at or behind the near plane."""
    if (cam[:, 2] <= NEAR).any():
        return 0.0
    uv = pinhole_uv(cam, k)
    lo, hi = uv.min(0), uv.max(0)
    inter = np.clip(np.minimum(hi, (W, H)) - np.maximum(lo, 0), 0, None)
    return float(np.prod(inter) / np.prod(np.maximum(hi - lo, 1e-6)))


def view_points(points, ego_to_cam, k):
    """Ego points -> (camera depth, pixel column, pixel row, inside the target view)."""
    cam = to_camera(points, ego_to_cam)
    front = cam[:, 2] > NEAR
    uv = np.full((len(cam), 2), -1.0)
    uv[front] = pinhole_uv(cam[front], k)
    u, v = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
    return cam[:, 2], u, v, front & (u >= 0) & (u < W) & (v >= 0) & (v < H)


def add_evidence(poses, ids, zbuf, ego_to_cam, k, lidar):
    """Target-view evidence per box, in place: in_image, front_pts (sweep points inside the grown box, above its bottom,
    seen by the target camera), occluders (points on the box's own z-buffered pixels >= OCCLUDER_MARGIN_M nearer than
    its face and not inside it) and occluded = occluders / (occluders + front_pts). No sweep -> no evidence."""
    if lidar is not None:
        depth, u, v, view = view_points(lidar, ego_to_cam, k)
        uu, vv = np.where(view, u, 0), np.where(view, v, 0)
        owner = np.where(view, ids[vv, uu], -1)
        face = np.where(view, zbuf[vv, uu], np.inf)
    for index, pose in enumerate(poses):
        pose["in_image"] = round(in_image_share(to_camera(probe.pose_corners(pose, "detected"), ego_to_cam), k), 3)
        if lidar is None or pose["in_image"] <= 0:
            pose.update(front_pts=0, occluders=0, occluded=1.0)
            continue
        c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
        dx, dy = lidar[:, 0] - pose["x"], lidar[:, 1] - pose["y"]
        along, across, up = c * dx + s * dy, -s * dx + c * dy, lidar[:, 2] - pose["zb"]
        inside = ((np.abs(along) <= pose["l"] / 2 + BOX_MARGIN_M) & (np.abs(across) <= pose["w"] / 2 + BOX_MARGIN_M)
                  & (up >= GROUND_CUT_M) & (up <= pose["h"] + BOX_MARGIN_M))
        support = int((inside & view).sum())
        blockers = int((view & ~inside & (owner == index) & (depth < face - OCCLUDER_MARGIN_M)).sum())
        pose.update(front_pts=support, occluders=blockers,
                    occluded=round(blockers / (blockers + support), 3) if blockers + support else 1.0)


def clip_frame_zones(poses, ego_to_cam, k, dilate_px, lidar=None):
    """One frame: ids, redraw zone, weight-2.5 zones (vehicles, pedestrians) and the weight-0 zone. Every box is a
    redraw zone; boxes passing every gate are weight 2.5, all others weight 0 (they still get redrawn)."""
    ids, zbuf = pinhole_instance_map([probe.pose_corners(p, "detected") for p in poses], ego_to_cam, k)
    add_evidence(poses, ids, zbuf, ego_to_cam, k, lidar)
    good = [i for i, p in enumerate(poses) if is_target(p)]
    peds = [i for i in good if poses[i]["label"] in probe.PEDESTRIAN_LABELS]
    vehicles = [i for i in good if i not in peds]
    rest = [i for i in range(len(poses)) if i not in good]
    car = probe.dilate(ids >= 0, dilate_px)
    zone = lambda chosen: probe.dilate(np.isin(ids, chosen), dilate_px) & car if chosen else np.zeros_like(car)
    return ids, car, zone(vehicles), zone(peds), zone(rest)


def photo_error(path, frame):
    with Image.open(path) as photo:
        resized = np.asarray(photo.convert("RGB").resize((W, H), Image.Resampling.LANCZOS))
    return float(np.abs(resized.astype(np.int16) - frame.astype(np.int16)).mean())


ZONE_STATE = {}


def zone_settings(a):
    """JSON round-tripped, so it compares equal to the copy stored in zones/*.npz, summary.json and selection.json
    (a tuple would come back as a list and every comparison would fail)."""
    return json.loads(json.dumps(_zone_settings(a)))


def _zone_settings(a):
    return {"labels": list(LABELS), "static_speed": STATIC_SPEED, "min_visibility": MIN_VISIBILITY,
            "min_lidar_pts": MIN_LIDAR_PTS, "min_in_image": MIN_IN_IMAGE, "min_front_pts": MIN_FRONT_PTS,
            "max_occluded": MAX_OCCLUDED, "occluder_margin_m": OCCLUDER_MARGIN_M, "box_margin_m": BOX_MARGIN_M,
            "ground_cut_m": GROUND_CUT_M, "lidar_max_dt_s": LIDAR_MAX_DT_S, "ego_hits": EGO_HITS,
            "bracketing": "keyframe, or annotated on both bracketing keyframes; visibility / lidar_pts = min",
            "static_weight": a.static_weight, "precedence": "moving and weight-0 cells win (example_weight)",
            "box_dilate_px": a.box_dilate_px, "near": NEAR, "max_range_m": MAX_RANGE_M, "ground": "gt box bottom",
            "code": probe.code_digest([clip_zones, clip_frame_zones, gate_failures, is_target, add_evidence,
                                       in_image_share, view_points, frame_lidar, world_to_ego_of, pinhole_instance_map,
                                       ego_pose_of, pinhole_uv, scaled_intrinsic, series, frame_boxes, example_weight,
                                       latent_cells], ["mrv.carmap"])}


def world_to_ego_of(nusc, sd):
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return np.linalg.inv(transform(pose["rotation"], pose["translation"]))


def frame_boxes(nusc, sd, cam_to_ego):
    """Redraw-label devkit boxes at this sample_data's time, as probe pose dicts in its ego frame. Off keyframes the
    devkit interpolates between the previous and the next keyframe but hands back the NEXT annotation, and a track
    that only appears at the next keyframe comes back unmoved. 'bracketed' = the frame is a keyframe, or the instance
    is annotated on both bracketing keyframes; visibility / lidar_pts are then the minimum over both annotations
    (visibility_next / lidar_pts_next keep the later one, the cancelled rule)."""
    from path3_mesh_control import ASSET, VEHICLES, vehicle_size

    world_to_ego = world_to_ego_of(nusc, sd)
    sample = nusc.get("sample", sd["sample_token"])
    if sd["is_key_frame"]:
        before = None
    else:
        prev = nusc.get("sample", sample["prev"]) if sample["prev"] else None
        before = {} if prev is None or not prev["timestamp"] <= sd["timestamp"] <= sample["timestamp"] else \
            {ann["instance_token"]: ann for ann in (nusc.get("sample_annotation", t) for t in prev["anns"])}
    poses = []
    for box in nusc.get_boxes(sd["token"]):
        label = CATEGORY.get(box.name)
        if label not in LABELS:
            continue
        ann = nusc.get("sample_annotation", box.token)
        if ann["sample_token"] != sample["token"]:
            raise ValueError(f"{sd['token']}: devkit box from sample {ann['sample_token']}, not {sample['token']}")
        anns = [ann] if before is None else [ann] + ([before[ann["instance_token"]]]
                                                      if ann["instance_token"] in before else [])
        speed = float(np.linalg.norm(nusc.box_velocity(box.token)[:2]))
        pose = ego_pose_of(box.center, box.orientation.rotation_matrix, box.wlh, world_to_ego)
        if math.hypot(pose["x"] - cam_to_ego[0, 3], pose["y"] - cam_to_ego[1, 3]) > MAX_RANGE_M:
            continue
        asset = ASSET[label]
        pose.update(instance=ann["instance_token"], label=label, asset=asset,
                    model=vehicle_size(pose["l"]) if asset in VEHICLES else asset,
                    speed=None if not math.isfinite(speed) else round(speed, 3),
                    static=bool(math.isfinite(speed) and speed <= STATIC_SPEED),
                    key=before is None, bracketed=before is None or len(anns) == 2,
                    visibility=min(int(x["visibility_token"] or 0) for x in anns),
                    lidar_pts=min(int(x["num_lidar_pts"]) for x in anns),
                    visibility_next=int(ann["visibility_token"] or 0), lidar_pts_next=int(ann["num_lidar_pts"]))
        poses.append(pose)
    return poses


def frame_lidar(nusc, dataroot, stream, times, sd):
    """The LIDAR_TOP sweep nearest the camera frame (<= LIDAR_MAX_DT_S), in the camera frame's ego frame, without our
    own car's returns. -> (points [N,3], sweep token) or (None, None)."""
    from nuscenes.utils.data_classes import LidarPointCloud

    j = int(np.argmin(np.abs(times - sd["timestamp"])))
    if abs(int(times[j]) - sd["timestamp"]) > LIDAR_MAX_DT_S * 1e6:
        return None, None
    lsd = stream[j]
    points = LidarPointCloud.from_file(str(dataroot / lsd["filename"])).points[:3].T.astype(np.float64)
    cs = nusc.get("calibrated_sensor", lsd["calibrated_sensor_token"])
    ep = nusc.get("ego_pose", lsd["ego_pose_token"])
    to_ego = world_to_ego_of(nusc, sd) @ transform(ep["rotation"], ep["translation"]) @ \
        transform(cs["rotation"], cs["translation"])
    points = points @ to_ego[:3, :3].T + to_ego[:3, 3]
    own = ((points[:, 0] > EGO_HITS["x"][0]) & (points[:, 0] < EGO_HITS["x"][1])
           & (np.abs(points[:, 1]) < EGO_HITS["y"]) & (points[:, 2] < EGO_HITS["z"]))
    return points[~own], lsd["token"]


def clip_zones(path):
    nusc, by_name, a, settings = ZONE_STATE["nusc"], ZONE_STATE["by_name"], ZONE_STATE["a"], ZONE_STATE["settings"]
    out = a.root / "zones" / f"{path.stem}.npz"
    pair_sha = probe.sha256_file(path)
    if out.exists() and not a.force:
        with np.load(out) as old:
            meta = json.loads(str(old["meta"]))
        if meta.get("settings") == settings and meta.get("pair_sha256") == pair_sha:
            return meta["stats"]
    with np.load(path) as clip:
        meta = json.loads(str(clip["meta"]))
        target, moving = clip["target"], clip["moving"]
    if f"{meta['scene']}_{meta['start']:03d}" != path.stem:
        return {"clip": path.stem, "error": "clip name and meta disagree"}
    scene = by_name[meta["scene"]]
    sds = series(nusc, scene, "CAM_FRONT")[meta["start"]:meta["start"] + FRAMES]
    if len(sds) != FRAMES:
        return {"clip": path.stem, "error": "short CAM_FRONT stream"}
    errors = [photo_error(a.dataroot / sds[i]["filename"], target[i]) for i in (0, FRAMES // 2, FRAMES - 1)]
    if max(errors) > a.max_photo_error:
        return {"clip": path.stem, "error": f"target photos do not match the devkit stream ({errors})"}
    stream = series(nusc, scene, "LIDAR_TOP")
    times = np.array([sd["timestamp"] for sd in stream], np.int64)
    ids = np.full((FRAMES, H, W), -1, np.int16)
    car, high_veh, high_ped, zero, legacy_veh, legacy_ped, legacy_zero = (np.zeros((FRAMES, H, W), bool) for _ in range(7))
    cam_to_ego = np.zeros((FRAMES, 4, 4))
    ks = np.zeros((FRAMES, 3, 3))
    frames, sweeps = [], []
    is_ped = lambda p: p["label"] in probe.PEDESTRIAN_LABELS
    for i, sd in enumerate(sds):
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        cam_to_ego[i] = transform(cs["rotation"], cs["translation"])
        ks[i] = scaled_intrinsic(cs["camera_intrinsic"], sd["width"])
        poses = frame_boxes(nusc, sd, cam_to_ego[i])
        lidar, sweep = frame_lidar(nusc, a.dataroot, stream, times, sd)
        sweeps.append(sweep)
        frame_ids, car[i], high_veh[i], high_ped[i], zero[i] = clip_frame_zones(
            poses, np.linalg.inv(cam_to_ego[i]), ks[i], a.box_dilate_px, lidar)
        if frame_ids.max() >= np.iinfo(np.int16).max:
            raise ValueError(f"{path.stem}: too many boxes")
        ids[i] = frame_ids
        seen = set(np.unique(frame_ids[frame_ids >= 0]).tolist())
        for k_, pose in enumerate(poses):
            pose["seen_px"] = int((frame_ids == k_).sum()) if k_ in seen else 0
        for chosen, into in (([k_ for k_, p in enumerate(poses) if legacy_target(p) and not is_ped(p)], legacy_veh),
                             ([k_ for k_, p in enumerate(poses) if legacy_target(p) and is_ped(p)], legacy_ped),
                             ([k_ for k_, p in enumerate(poses) if not legacy_target(p)], legacy_zero)):
            if chosen:
                into[i] = probe.dilate(np.isin(frame_ids, chosen), a.box_dilate_px) & car[i]
        frames.append(poses)
    high = high_veh | high_ped
    weight = example_weight(moving, high, zero, a.static_weight)[0, 0]
    strong = weight == np.float32(a.static_weight)
    legacy_high = legacy_veh | legacy_ped
    legacy_strong = example_weight(moving, legacy_high, legacy_zero, a.static_weight)[0, 0] == np.float32(a.static_weight)
    seen_boxes = [p for poses in frames for p in poses if p["seen_px"] > 0]
    failures = {}
    for pose in seen_boxes:
        for reason in gate_failures(pose):
            failures[reason] = failures.get(reason, 0) + 1
    per_frame = lambda test: float(np.mean([sum(test(p) and p["seen_px"] > 0 for p in poses) for poses in frames]))
    stats = {"clip": path.stem, "scene": meta["scene"], "photo_error": max(errors),
             "lidar_frames": int(sum(s is not None for s in sweeps)),
             "car_share": float(car.mean()), "high_share": float(high.mean()), "zero_share": float(zero.mean()),
             "high_cells_raw": int(latent_cells(high).sum()), "high_cells": int(strong.sum()),
             "high_cells_vehicle": int((strong & latent_cells(high_veh)).sum()),
             "high_cells_pedestrian": int((strong & latent_cells(high_ped)).sum()),
             "high_slots": int((strong.sum(axis=(1, 2)) >= SLOT_MIN_CELLS).sum()),
             "targets_per_frame_vehicle": per_frame(lambda p: is_target(p) and not is_ped(p)),
             "targets_per_frame_pedestrian": per_frame(lambda p: is_target(p) and is_ped(p)),
             "seen_boxes_per_frame": per_frame(lambda p: True), "gate_failures": failures,
             "legacy_frames_high": int((legacy_high.mean(axis=(1, 2)) >= a.min_frame_share).sum()),
             "legacy_high_cells_raw": int(latent_cells(legacy_high).sum()), "legacy_high_cells": int(legacy_strong.sum()),
             "legacy_high_cells_vehicle": int((legacy_strong & latent_cells(legacy_veh)).sum()),
             "legacy_high_cells_pedestrian": int((legacy_strong & latent_cells(legacy_ped)).sum()),
             "legacy_targets_per_frame": per_frame(legacy_target)}
    record = dict(clip=path.stem, scene=meta["scene"], start=meta["start"], tokens=[sd["token"] for sd in sds],
                  lidar_tokens=sweeps, pair_sha256=pair_sha, settings=settings, stats=stats)
    probe.atomic_npz(out, ids=ids, car=car, high=high, high_ped=high_ped, zero=zero, weight=weight,
                     cam_to_ego=cam_to_ego, k=ks, poses=np.array(json.dumps(frames)), meta=np.array(json.dumps(record)))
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
    no_lidar = [s["clip"] for s in good if s["lidar_frames"] < FRAMES]
    if no_lidar:
        print(f"ZONES_LIDAR_GAPS {len(no_lidar)} clips have frames without a sweep within {LIDAR_MAX_DT_S}s "
              f"(their boxes are weight 0 there): {no_lidar[:5]}", flush=True)
    if good:
        print(describe(good, a), flush=True)
    if len(bad) > a.max_refused:
        raise SystemExit(f"{len(bad)} clips refused (> {a.max_refused})")
    if good and not any(s["lidar_frames"] for s in good):
        raise SystemExit("no clip found a LIDAR_TOP sweep: check data/nuscenes_full/sweeps")


def eligible(s, a):
    """A car clip: enough weight-2.5 latent cells survive the moving / weight-0 precedence, spread over time."""
    return "error" not in s and s["high_cells"] >= a.min_high_cells and s["high_slots"] >= a.min_high_slots


def describe(stats, a):
    stats = [s for s in stats if "error" not in s]
    chosen = [s for s in stats if eligible(s, a)]
    legacy = [s for s in stats if s["legacy_frames_high"] >= 9]
    pick = lambda key, items: np.round(np.percentile([s[key] for s in items], [10, 50, 90]), 1).tolist() if items else []
    total = lambda key, items: int(sum(s[key] for s in items))
    share = lambda num, den, items: round(total(num, items) / max(total(den, items), 1), 3)
    failures = {}
    for s in stats:
        for reason, n in s["gate_failures"].items():
            failures[reason] = failures.get(reason, 0) + n
    return "\n".join([
        f"BEFORE (cancelled rule, frames_high>=9): {len(legacy)}/{len(stats)} clips qualified; "
        f"{sum(s['legacy_high_cells'] == 0 for s in legacy)} of them have 0 surviving weight-2.5 cells; "
        f"{sum(s['legacy_high_cells'] < a.min_high_cells for s in legacy)} have < {a.min_high_cells}; surviving share of "
        f"their high-weight cells {share('legacy_high_cells', 'legacy_high_cells_raw', legacy)}; cells vehicle/pedestrian "
        f"{total('legacy_high_cells_vehicle', legacy)}/{total('legacy_high_cells_pedestrian', legacy)} "
        f"(total {total('legacy_high_cells', legacy)}); "
        f"targets/frame p10/50/90 {pick('legacy_targets_per_frame', legacy)}",
        f"AFTER (all gates, eligibility on final weights: >= {a.min_high_cells} cells, >= {a.min_high_slots} slots): "
        f"{len(chosen)}/{len(stats)} clips; surviving weight-2.5 cells per clip p10/50/90 {pick('high_cells', chosen)}; "
        f"surviving share {share('high_cells', 'high_cells_raw', chosen)} (all clips "
        f"{share('high_cells', 'high_cells_raw', stats)}); cells vehicle {total('high_cells_vehicle', chosen)} / "
        f"pedestrian {total('high_cells_pedestrian', chosen)} (a cell can hold both); targets/frame vehicle "
        f"{pick('targets_per_frame_vehicle', chosen)} pedestrian {pick('targets_per_frame_pedestrian', chosen)}",
        f"GATE_FAILURES over seen box-frames (a box can fail several): {dict(sorted(failures.items()))}; seen boxes "
        f"{round(sum(s['seen_boxes_per_frame'] for s in stats) * FRAMES)}; lidar frames "
        f"{total('lidar_frames', stats)}/{len(stats) * FRAMES}"])


def pair_files(a):
    return sorted(p for p in a.pairs.glob("*.npz") if not p.name.endswith(".partial.npz"))


# ---------------------------------------------------------------------------------------------------- stage: select
def choose(stats, old_names, a):
    """-> (car clips [(clip, hint)], old clips [clip]); deterministic in a.seed. Ineligible clips (too few surviving
    weight-2.5 cells) are dropped BEFORE the old-pair mix is drawn, so the mix stays 1:1 with what trains."""
    car = sorted(s["clip"] for s in stats if eligible(s, a))
    hints = [(clip, "mesh" if random.Random(f"{a.seed}:{clip}:hint").random() < a.mesh_share else "splat")
             for clip in car]
    count = min(len(old_names), round(len(car) * a.old_share / max(1e-9, 1 - a.old_share)))
    old = sorted(random.Random(f"{a.seed}:old").sample(sorted(old_names), count))
    return hints, old


def support_by_hint(stats, hints):
    by_clip = {s["clip"]: s for s in stats}
    out = {}
    for kind in ("splat", "mesh"):
        chosen = [by_clip[clip] for clip, hint in hints if hint == kind]
        out[kind] = {"clips": len(chosen), "cells": sum(s["high_cells"] for s in chosen),
                     "vehicle_cells": sum(s["high_cells_vehicle"] for s in chosen),
                     "pedestrian_cells": sum(s["high_cells_pedestrian"] for s in chosen),
                     "pedestrian_clips": sum(s["high_cells_pedestrian"] > 0 for s in chosen)}
    return out


def stage_select(a):
    summary = json.loads((a.root / "zones" / "summary.json").read_text())
    if summary["settings"] != zone_settings(a):
        raise SystemExit("zones/summary.json was built with other zone settings or code: rerun zones")
    old_names = [p.stem for p in sorted(a.old_cache.glob("*.pt"))]
    if len(old_names) < 50:
        raise SystemExit(f"only {len(old_names)} old cache files in {a.old_cache}")
    hints, old = choose(summary["clips"], old_names, a)
    if len(hints) < 50:
        raise SystemExit(f"only {len(hints)} clips with enough surviving weight-2.5 cells; loosen --min-high-cells")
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
    support = support_by_hint(summary["clips"], hints)
    record = {"settings": summary["settings"], "seed": a.seed, "min_high_cells": a.min_high_cells,
              "min_high_slots": a.min_high_slots, "mesh_share": a.mesh_share, "old_share": a.old_share,
              "static_weight": a.static_weight, "old_cache": str(a.old_cache), "cache": str(a.cache),
              "support": support, "car": [{"clip": clip, "hint": hint} for clip, hint in hints], "old": old}
    probe.atomic_json(a.root / "selection.json", record)
    print(f"SELECTED car={len(hints)} old={len(old)} -> {a.cache} (car share {len(hints) / (len(hints) + len(old)):.2f})"
          f" | weight-2.5 support by hint {support}", flush=True)
    print(describe(summary["clips"], a), flush=True)


def load_selection(a):
    record = json.loads((a.root / "selection.json").read_text())
    if record["settings"] != zone_settings(a):
        raise SystemExit("selection.json was made from other zone settings or code: rerun zones + select")
    return record


# ---------------------------------------------------------------------------------------------------- stage: sheet
GREEN, RED, YELLOW, HOLE = (40, 230, 90), (255, 60, 60), (255, 220, 0), (40, 40, 110)
SHORT = {"moving": "mov", "bracket": "brk", "vis": "vis", "pts": "pts", "frame": "edge", "front_pts": "lidar",
         "occluded": "occ"}


def draw_box_wires(image, poses, cam_to_ego, k):
    """Box wires: green = weight-2.5 target, red = weight 0 (with the failed gates written at the box)."""
    draw = ImageDraw.Draw(image)
    ego_to_cam = np.linalg.inv(cam_to_ego)
    for pose in poses:
        if not pose.get("seen_px"):
            continue
        cam = to_camera(probe.pose_corners(pose, "detected"), ego_to_cam)
        fails = gate_failures(pose)
        colour = RED if fails else GREEN
        for i, j in probe.EDGES:
            if cam[i, 2] > NEAR and cam[j, 2] > NEAR:
                (u0, v0), (u1, v1) = pinhole_uv(cam[[i, j]], k)
                if max(abs(u0), abs(u1), abs(v0), abs(v1)) < 4 * W:
                    draw.line([(u0, v0), (u1, v1)], fill=colour, width=1)
        front = cam[:, 2] > NEAR
        if fails and front.any():
            u, v = pinhole_uv(cam[front], k).min(0)
            draw.text((min(max(u, 0), W - 40), min(max(v - 10, 0), H - 10)),
                      ",".join(SHORT[f] for f in fails if f != "moving") or "mov", fill=RED, font=probe.font(9))
    return image


def slot_of(i):
    return 0 if i == 0 else 1 + (i - 1) // 4


def weight_tile(photo, weight, car, static_weight):
    """The final loss weight of frame i's latent slot over the photo: green = weight 2.5, red = weight 0, yellow
    outline = the pixel redraw zone (every box, whatever its weight)."""
    big = np.kron(weight, np.ones((8, 8), np.float32))
    out = photo.astype(np.float32)
    strong, none = big == np.float32(static_weight), big == 0
    out[strong] = .45 * out[strong] + (0, 140, 40)
    out[none] = .45 * out[none] + (140, 0, 0)
    out = out.clip(0, 255).astype(np.uint8)
    out[probe.outline(car)] = YELLOW
    return out


def zone_tiles(pair, zones, i, coverage, hint, valid, static_weight):
    """(target photo + gated boxes, hint over dimmed control, final weight over the photo) tiles for frame i."""
    poses = json.loads(str(zones["poses"]))[i]
    boxed = draw_box_wires(Image.fromarray(pair["target"][i].copy()), poses, zones["cam_to_ego"][i], zones["k"][i])
    control = np.where(coverage[i][..., None], pair["rgb"][i], 0).astype(np.uint8)
    hinted = (control * .35).astype(np.uint8)
    hinted[valid[i]] = hint[i][valid[i]]
    hinted[probe.outline(zones["car"][i])] = YELLOW
    weighted = weight_tile(pair["target"][i], zones["weight"][slot_of(i)], zones["car"][i], static_weight)
    return Image.fromarray(np.asarray(boxed)), Image.fromarray(hinted), Image.fromarray(weighted)


def pair_coverage(pair, augmented):
    coverage = pair["alpha"] >= KEEP
    if augmented:
        coverage &= pair["chase_alpha"] >= KEEP
    return coverage


def stage_sheet(a):
    clips = [s for s in json.loads((a.root / "zones" / "summary.json").read_text())["clips"] if "error" not in s]
    summary = {s["clip"]: s for s in clips}
    selection = json.loads((a.root / "selection.json").read_text()) if (a.root / "selection.json").exists() else None
    hints = {c["clip"]: c["hint"] for c in selection["car"]} if selection else {}
    pool = sorted(hints) if hints else sorted(c for c, s in summary.items() if eligible(s, a))
    if not pool:
        raise SystemExit("no eligible clip to show")
    order = sorted(pool, key=lambda c: (summary[c]["scene"], c))
    picks = [order[int(j)] for j in np.linspace(0, len(order) - 1, min(a.sheet_rows, len(order)))]
    rows = []
    for clip in picks:
        with np.load(a.pairs / f"{clip}.npz") as pair_file:
            pair = {key: pair_file[key] for key in ("rgb", "alpha", "target", "chase_alpha")}
        with np.load(a.root / "zones" / f"{clip}.npz") as zone_file:
            zones = {key: zone_file[key] for key in zone_file.files}
        coverage = pair_coverage(pair, False)
        slot = int(np.argmax((zones["weight"] == np.float32(a.static_weight)).sum(axis=(1, 2))))
        i = 0 if slot == 0 else 4 * slot - 1  # a middle frame of the strongest latent slot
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
        tiles = zone_tiles(pair, zones, i, coverage, hint, valid, a.static_weight)
        rows += [probe.label_tile(tiles[0], f"{clip} f{i} · photo · green = w{a.static_weight} box, red = w0 (failed gates)"),
                 probe.label_tile(tiles[1], f"hint: {kind} (yellow = redraw zone)"),
                 probe.label_tile(tiles[2], f"final loss weight, slot {slot}: green {a.static_weight} / red 0 · clip "
                                            f"cells {s['high_cells']} (veh {s['high_cells_vehicle']}, ped "
                                            f"{s['high_cells_pedestrian']})")]
    out = a.root / "report" / "weights_contact_sheet.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    probe.with_header(probe.grid(rows, 3), f"carft2 · {len(picks)} of {len(pool)} eligible clips · weight-{a.static_weight}"
                                           f" vs weight-0 after every gate and the moving / weight-0 precedence").save(
        out, quality=90)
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
    """First clip of a shard: the 3-zone packer with no car == vace_aligned.encode_context, and our recomputed old-style
    context matches the cached one up to bf16 / GPU noise.

    The two differ in ONE place only: where the pixels are scaled. The probe packer (the eval / inference packer, which
    the probe's render digest pins, so it stays as it is) builds video = rgb / 127.5 - 1 on the CPU (true float32
    division); encode_context builds it on vae.device, and CUDA divides a tensor by a scalar as a * (1 / b), which can
    land one float32 ULP away. After the bf16 cast in prepare_video_latents that is still visible for uint8 127
    (-0.0039368 vs -0.0039063), so a splat with 127s gives a context one bf16 step off in a few cells. Hence:
      1. CPU pixel rule: packer video / mask == encode_context's rule, bit-exact (true division on both).
      2. Same VAE inputs -> same context: the (video, mask) encode_context hands prepare_video_latents, re-packed with
         probe.pack_context, gives encode_context's context bit-exactly (identical packing ops, device and dtype).
      3. Device inputs: packer mask == encode_context's mask; packer video within 2 float32 ULPs (2**-22) of it.
      4. The packer's own context (what training stores and eval computes) vs encode_context: bit-exact when the VAE
         inputs are identical; otherwise mean |diff| <= 1e-3 and max |diff| <= 4 VAE-dtype ULPs at the context scale."""
    import torch
    from diffusers import WanVACEPipeline

    video_a, mask_a = probe.three_zone_video_mask(rgb, coverage, np.zeros_like(coverage), np.zeros_like(rgb))
    video_b = torch.from_numpy(rgb).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)
    mask_b = torch.from_numpy(~coverage)[None, None].float()
    video_b.masked_fill_(mask_b.bool(), 0)
    if not (torch.equal(video_a, video_b) and torch.equal(mask_a, mask_b)):
        raise SystemExit("3-zone packer inputs differ from vace_aligned.encode_context with no car zone")
    seen = []
    native = WanVACEPipeline.prepare_video_latents

    def capture(codec, video, mask, *args, **kwargs):
        seen.append((video.detach().clone(), mask.detach().clone()))
        return native(codec, video, mask, *args, **kwargs)

    with torch.no_grad():
        WanVACEPipeline.prepare_video_latents = capture
        try:
            fresh = encode_context(vae, rgb, coverage)
        finally:
            WanVACEPipeline.prepare_video_latents = native
        if len(seen) != 1:
            raise SystemExit(f"encode_context called prepare_video_latents {len(seen)} times, expected once")
        video_dev, mask_dev = seen[0]
        if not torch.equal(probe.pack_context(vae, video_dev, mask_dev), fresh):
            raise SystemExit("probe.pack_context differs from encode_context on identical VAE inputs")
        ours_video, ours_mask = video_a.to(video_dev.device), mask_a.to(mask_dev.device)
        if not torch.equal(ours_mask, mask_dev):
            raise SystemExit("3-zone packer mask differs from encode_context's mask on the device")
        pixel = float((ours_video - video_dev).abs().max())
        if pixel > 2 ** -22:
            raise SystemExit(f"3-zone packer pixels differ from encode_context's by {pixel:.3g} (> 2 float32 ULPs)")
        flipped = int((ours_video.to(vae.dtype) != video_dev.to(vae.dtype)).sum())
        no_car = probe.encode_3zone_context(vae, rgb, coverage, np.zeros_like(coverage), np.zeros_like(rgb))
    if flipped == 0 and not torch.equal(no_car, fresh):
        raise SystemExit("no-car 3-zone context differs from encode_context although the VAE inputs are identical")
    gap = (fresh.float() - no_car.float()).abs()
    scale = float(fresh.float().abs().max())
    ulp = torch.finfo(fresh.dtype).eps * 2.0 ** math.floor(math.log2(scale)) if scale > 0 else 0.0
    if gap.max() > 4 * ulp or gap.mean() > 1e-3:
        raise SystemExit(f"no-car 3-zone context differs from encode_context by max {float(gap.max()):.3g} "
                         f"(> 4 x {ulp:.3g}, the {fresh.dtype} ULP at |context| {scale:.3g}) or mean "
                         f"{float(gap.mean()):.3g} (> 1e-3); {flipped} VAE input values differ")
    diff = (fresh.cpu().to(torch.bfloat16).float() - cached_context.float()).abs()
    print(f"ENCODE_CHECK packer inputs identical on CPU; pack_context == encode_context on identical inputs; device "
          f"pixels within {pixel:.2g} ({flipped} {vae.dtype} input values differ: CUDA scalar division); no-car 3-zone "
          f"vs encode_context max {float(gap.max()):.3g} ({float(gap.max()) / ulp if ulp else 0:.0f} ULP at |context| "
          f"{scale:.3g}) mean {float(gap.mean()):.2e}, {int((gap > 0).sum())} of {gap.numel()} values; vs cached old "
          f"context mean {diff.mean():.5f} max {diff.max():.4f}", flush=True)
    if diff.mean() > .05:
        raise SystemExit("recomputed old-style context is far from the cached one: wrong pair / cache pairing")
    return flipped


def encode_code_digest():
    """Everything besides the inputs that decides a car_<clip>.pt: packer, hints, weights, codec loader, constants."""
    import train_vace_sim

    return probe.code_digest([stage_encode, encode_check, example_inputs, mesh_hint, example_weight, latent_cells,
                              pair_coverage, train_vace_sim.load_codec, train_vace_sim.atomic_save],
                             ["realook_car_probe", "vace_aligned"], dict(keep=KEEP, frames=FRAMES, wh=(W, H)))


def example_identity(a, clip, kind, code):
    """What one car_<clip>.pt is bound to: its source pair, old cache entry (x0 + hole choice), zones, mesh hint,
    zone / weight settings and the encode code. A cached entry is reused only when this matches exactly."""
    zones = a.root / "zones" / f"{clip}.npz"
    with np.load(zones) as zone_file:
        record = json.loads(str(zone_file["meta"]))
    identity = {"clip": clip, "hint": kind, "pair_sha256": probe.sha256_file(a.pairs / f"{clip}.npz"),
                "old_sha256": probe.sha256_file(a.old_cache / f"{clip}.pt"), "zones_sha256": probe.sha256_file(zones),
                "mesh_sha256": probe.sha256_file(a.root / "mesh" / f"{clip}.npz") if kind == "mesh" else None,
                "settings_sha256": probe.digest(zone_settings(a), a.min_colour_px), "code_sha256": code}
    if record.get("pair_sha256") != identity["pair_sha256"] or record.get("settings") != zone_settings(a):
        raise SystemExit(f"{zones} was built from another pair file or zone settings: rerun zones")
    return identity


def cached_identity(path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)["meta"].get("identity")
    except Exception as error:  # a torn or foreign file is rebuilt, never trusted
        print(f"ENCODE_UNREADABLE {path}: {error}", flush=True)
        return None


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
    code = encode_code_digest()
    renderer = mesh_renderer_digest()
    checked = False
    done = kept = 0
    for item in car:
        clip, kind = item["clip"], item["hint"]
        out = a.cache / f"car_{clip}.pt"
        identity = example_identity(a, clip, kind, code)
        current = out.exists() and not a.force and cached_identity(out) == identity
        if current and checked:
            kept += 1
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
                if probe.read_identity(mesh_file) != {"zones_sha256": identity["zones_sha256"], "renderer": renderer}:
                    raise SystemExit(f"{mesh_path} is not bound to the current zones / mesh renderer: rerun mesh")
                mesh = {key: mesh_file[key] for key in ("fg", "cov")}
        rgb, coverage, car_zone, hint, valid = example_inputs(pair, zones, mesh, kind, augmented, a.min_colour_px)
        if not checked:
            encode_check(vae, encode_context, rgb, coverage, old["context"])
            checked = True
            if current:
                kept += 1
                continue
        weight = example_weight(pair["moving"], zones["high"], zones["zero"], a.static_weight)
        if not np.array_equal(weight[0, 0], zones["weight"]):
            raise SystemExit(f"{clip}: loss weight differs from the zones stage's final weight (selection basis)")
        if not (weight == np.float32(a.static_weight)).sum() >= a.min_high_cells:
            raise SystemExit(f"{clip}: fewer than {a.min_high_cells} weight-{a.static_weight} cells; not eligible")
        context = probe.encode_3zone_context(vae, rgb, coverage, car_zone, hint, valid).cpu().to(torch.bfloat16)
        if old["x0"].shape != (1, 16, 5, 36, 64) or context.shape != (1, 96, 5, 36, 64):
            raise SystemExit(f"{clip}: unexpected latent shapes")
        atomic_save({"x0": old["x0"], "context": context, "weight": torch.from_numpy(weight),
                     "meta": dict(meta, hole_augmented=augmented, hint=kind, carft=True, identity=identity,
                                  coverage=float(coverage.mean()), moving=float(pair["moving"].mean()),
                                  redraw=float(car_zone.mean()), high=float(zones["high"].mean()),
                                  zero=float(zones["zero"].mean()), hint_valid=float(valid.sum() / max(car_zone.sum(), 1)),
                                  static_weight=a.static_weight)}, out)
        done += 1
        if done % 25 == 0:
            print(f"ENCODED {done} last={clip} hint={kind} redraw={car_zone.mean():.3f}", flush=True)
    print(f"ENCODE_DONE shard {a.shard}/{a.shards} encoded {done}, kept {kept} identity-matched, of {len(car)}"
          f"{' (--force: nothing kept)' if a.force else ''}", flush=True)


def stage_cache_check(a):
    """Before training: every selected file is present, loadable, well formed and bound to its current inputs (car
    entries: example_identity; old entries: a symlink to the old cache file); nothing else is in the cache. Writes
    cache_manifest.json (content SHA-256 per file); the trainer binds resume to the same content (--bind-cache-content)."""
    import torch
    from concurrent.futures import ThreadPoolExecutor

    selection = load_selection(a)
    if Path(selection["cache"]).resolve() != a.cache.resolve():
        raise SystemExit(f"selection.json targets {selection['cache']}, not {a.cache}")
    wanted = {f"car_{c['clip']}.pt" for c in selection["car"]} | {f"old_{c}.pt" for c in selection["old"]}
    names = {p.name for p in a.cache.glob("*.pt")}
    if names != wanted:
        raise SystemExit(f"cache differs from selection: missing {sorted(wanted - names)[:3]}, extra "
                         f"{sorted(names - wanted)[:3]}")
    code = encode_code_digest()
    hints = {c["clip"]: c["hint"] for c in selection["car"]}

    def check(name):
        path = a.cache / name
        if name.startswith("old_"):
            clip = name[4:-3]
            source = Path(os.path.relpath((a.old_cache / f"{clip}.pt").resolve(), a.cache.resolve()))
            if not path.is_symlink() or Path(os.readlink(path)) != source:
                return name, "old entry is not a link to its old cache file", None, None
        payload = path.read_bytes()
        item = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        if item["x0"].shape != (1, 16, 5, 36, 64) or item["context"].shape != (1, 96, 5, 36, 64) or \
                item["weight"].shape != (1, 1, 5, 36, 64):
            return name, "bad shapes", None, None
        strong = None
        if name.startswith("car_"):
            clip = name[4:-3]
            if item["meta"].get("identity") != example_identity(a, clip, hints[clip], code):
                return name, "stale: identity differs from the current pair / zones / mesh / settings / code", None, None
            strong = int((item["weight"] == a.static_weight).sum())
        return name, None, hashlib.sha256(payload).hexdigest(), strong

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(check, sorted(wanted)))
    bad = [(name, why) for name, why, _, _ in results if why]
    if bad:
        raise SystemExit(f"{len(bad)} cache entries refused (rerun encode for stale car entries): {bad[:5]}")
    manifest = {name: sha for name, _, sha, _ in results}
    probe.atomic_json(a.root / "cache_manifest.json", {"cache": str(a.cache), "files": manifest,
                                                         "sha256": probe.digest(sorted(manifest.items()))})
    cells = [n for _, _, _, n in results if n is not None]
    print(f"CACHE_OK {len(wanted)} files ({len(selection['car'])} car, {len(selection['old'])} old), every car entry "
          f"bound to its inputs; weight-{a.static_weight} cells per car clip p10/50/90 "
          f"{np.percentile(cells, [10, 50, 90]).round(1).tolist()}; manifest {probe.digest(sorted(manifest.items()))[:16]}",
          flush=True)


def stage_eval_preflight(a):
    """Before an eval render: the probe's exact code. vace_aligned and train_vace_sim must resolve to probe_env/
    (python -P and the eval PYTHONPATH; real_inputs there returns 4 values), and render_digest() must equal the
    render_sha256 of every u3000 arm the report compares against."""
    import torch

    found = {name: probe.module_file(name) for name in ("vace_aligned", "train_vace_sim")}
    wrong = {name: str(path) for name, path in found.items() if path.parent.name != "probe_env"}
    if wrong:
        raise SystemExit(f"eval imports {wrong}, not probe_env/: run with python -P and the eval PYTHONPATH")
    for scene in a.scenes:
        probe.ffgs_inputs(a.ffgs, scene)  # unpacks real_inputs into 4 values
    ours = probe.render_digest()
    for _, arm, _ in PANELS:
        for scene in a.scenes:
            item = torch.load(a.probe_root / "arms" / arm / f"{scene}_s0.pt", map_location="cpu", weights_only=True)
            theirs = item["identity"].get("render_sha256")
            if theirs != ours:
                raise SystemExit(f"render digest {ours[:16]} differs from the probe's {arm} {scene} ({str(theirs)[:16]})")
    print(f"EVAL_PREFLIGHT_OK {', '.join(f'{k}={v}' for k, v in found.items())}; render_sha256 {ours} == the probe's "
          f"u3000 renders", flush=True)


# ---------------------------------------------------------------------------------------------------- stage: report
PANELS = (("u3000", "baseline", "u3000 · baseline (keep everywhere)"),
          ("step", "baseline", "STEP · baseline (keep everywhere)"),
          ("u3000", "c2_u3000_mesh3d", "u3000 · car zone, tinted mesh (C2, before)"),
          ("step", "b1_u3000_splat", "STEP · car zone, splat hint (B1)"),
          ("step", "c2_u3000_mesh3d", "STEP · car zone, tinted mesh (C2)"))
SAME = ("noise_sha256", "seed", "sample_steps", "revision", "control_sha256", "hints_sha256", "redraw_labels",
        "cull_rule", "blend_windows", "hint", "arm", "render_sha256")  # render_sha256: same encoders / sampler code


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
        good = dict(static=True, bracketed=True, visibility=4, lidar_pts=60)
        ped = dict(w=.6, l=.7, h=1.75, zb=0.0, yaw=0.0)
        poses = [dict(lead, label="car", **good),                                                    # 0 target
                 dict(truck, label="truck", **dict(good, static=False)),                              # 1 moving
                 dict(lead, x=30.0, y=-3.0, label="car", **dict(good, visibility=1)),                 # 2 hidden (all cams)
                 dict(lead, x=25.0, y=-7.0, label="car", **dict(good, lidar_pts=2)),                  # 3 no lidar
                 dict(ped, x=14.0, y=5.0, label="pedestrian", **dict(good, bracketed=False)),         # 4 new track
                 dict(lead, x=20.0, y=-4.0, label="car", **good),                                     # 5 behind a wall
                 dict(ped, x=16.0, y=3.0, label="pedestrian", **good),                                # 6 target
                 dict(lead, x=12.0, y=-6.5, yaw=0.0, label="car", **good)]                            # 7 at the edge

        def fill(pose, n):  # sweep points inside a box, above the ground cut
            along = rng.uniform(-pose["l"] / 2, pose["l"] / 2, n)
            across = rng.uniform(-pose["w"] / 2, pose["w"] / 2, n)
            c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
            return np.stack([pose["x"] + c * along - s * across, pose["y"] + s * along + c * across,
                             pose["zb"] + rng.uniform(.4, pose["h"], n)], 1)

        wall = np.stack([np.full(300, 15.0), rng.uniform(-5.5, -2.6, 300), rng.uniform(.2, 1.8, 300)], 1)
        lidar = np.concatenate([fill(p, 40) for p in poses] + [wall])
        frame_ids, car, high_veh, high_ped, zero = clip_frame_zones(poses, ego_to_cam, k, 5.0, lidar)
        why = {i: gate_failures(p) for i, p in enumerate(poses)}
        assert why[0] == [] and why[6] == [], why
        assert why[1][0] == "moving" and "vis" in why[2] and "pts" in why[3] and why[4] == ["bracket"], why
        assert why[5] == ["occluded"] and poses[5]["occluders"] > 50 and poses[5]["front_pts"] >= MIN_FRONT_PTS, why
        assert "frame" in why[7] and 0 < poses[7]["in_image"] < MIN_IN_IMAGE, poses[7]
        assert high_veh.sum() > (frame_ids == 0).sum() and not (high_veh & ~probe.dilate(frame_ids == 0, 5)).any()
        assert high_ped.any() and not (high_ped & ~probe.dilate(frame_ids == 6, 5)).any()
        assert zero.any() and (car >= (high_veh | high_ped | zero)).all() and car.sum() > (frame_ids >= 0).sum()
        assert (frame_ids == 3).any() and not ((high_veh | high_ped) & (frame_ids == 3)).any()
        assert (frame_ids == 5).any() and not ((high_veh | high_ped) & (frame_ids == 5)).any(), "walled-off car"
        no_sweep = [dict(p) for p in poses]
        _, _, v_none, p_none, z_none = clip_frame_zones(no_sweep, ego_to_cam, k, 5.0, None)
        assert not v_none.any() and not p_none.any() and z_none.any(), "no sweep -> no evidence -> weight 0 only"
        empty = [dict(lead, label="car", **good)]
        clip_frame_zones(empty, ego_to_cam, k, 5.0, wall[:0])
        assert gate_failures(empty[0]) == ["front_pts", "occluded"], "an empty box (no returns) is not a target"

        # Bracketing (devkit get_boxes off keyframes): a fake devkit with keyframes S0 (t=0) and S1 (t=0.5 s).
        try:
            from nuscenes.utils.data_classes import Box
            from pyquaternion import Quaternion
            import path3_mesh_control  # noqa: F401
        except ImportError as error:
            notes.append(f"bracketing check skipped ({error})")
        else:
            class FakeNusc:
                def __init__(self):
                    ann = lambda token, sample, inst, vis, pts, x: dict(
                        token=token, sample_token=sample, instance_token=inst, visibility_token=str(vis),
                        num_lidar_pts=pts, translation=[x, 0.0, .8], size=[1.9, 4.5, 1.5], rotation=[1, 0, 0, 0],
                        category_name="vehicle.car")
                    self.t = {"sample": {"S0": dict(token="S0", timestamp=0, prev="", anns=["a0"]),
                                         "S1": dict(token="S1", timestamp=500000, prev="S0", anns=["a1", "b1"])},
                              "sample_annotation": {"a0": ann("a0", "S0", "A", 2, 9, 10.0),
                                                    "a1": ann("a1", "S1", "A", 4, 30, 10.0),
                                                    "b1": ann("b1", "S1", "B", 4, 30, 15.0)},
                              "ego_pose": {"e": dict(rotation=[1, 0, 0, 0], translation=[0, 0, 0])}}

                def get(self, table, token):
                    return self.t[table][token]

                def get_boxes(self, token):
                    sample = self.t["sample"][self.sd[token]["sample_token"]]
                    return [Box(a["translation"], a["size"], Quaternion(a["rotation"]), name=a["category_name"],
                                token=a["token"]) for a in (self.t["sample_annotation"][t] for t in sample["anns"])]

                def box_velocity(self, token):
                    return np.zeros(3)

            fake = FakeNusc()
            fake.sd = {"key": dict(token="key", sample_token="S1", is_key_frame=True, timestamp=500000, ego_pose_token="e"),
                       "mid": dict(token="mid", sample_token="S1", is_key_frame=False, timestamp=250000, ego_pose_token="e"),
                       "late": dict(token="late", sample_token="S1", is_key_frame=False, timestamp=580000,
                                    ego_pose_token="e")}
            got = {name: {p["instance"]: p for p in frame_boxes(fake, sd, cam_to_ego)} for name, sd in fake.sd.items()}
            assert got["key"]["A"]["bracketed"] and got["key"]["B"]["bracketed"] and got["key"]["A"]["visibility"] == 4
            assert got["mid"]["A"]["bracketed"] and not got["mid"]["B"]["bracketed"], "a new track is not bracketed"
            assert (got["mid"]["A"]["visibility"], got["mid"]["A"]["lidar_pts"]) == (2, 9), "min over both keyframes"
            assert (got["mid"]["A"]["visibility_next"], got["mid"]["A"]["lidar_pts_next"]) == (4, 30)
            assert not any(p["bracketed"] for p in got["late"].values()), "a frame after the last keyframe is frozen"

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
        from diffusers import WanVACEPipeline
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
            # encode_check (the encode stage's first-clip gate): exact on CPU; with CUDA's scalar division a * (1 / b)
            # the inputs move by <= 1 float32 ULP and pass the tolerance; a real pixel change is refused.
            assert encode_check(PoolVAE(), encode_context, rgb, coverage, base.to(torch.bfloat16)) == 0

            def cuda_like(vae, rgb, coverage, offset=0.0):  # encode_context's body with CUDA's division by a scalar
                video = torch.from_numpy(rgb).permute(3, 0, 1, 2)[None].float().mul_(torch.tensor(1 / 127.5)).sub_(1)
                mask = torch.from_numpy(~coverage)[None, None].float()
                video.masked_fill_(mask.bool(), 0).add_(offset)
                codec = SimpleNamespace(vae=vae, vae_scale_factor_temporal=4, vae_scale_factor_spatial=8,
                                        transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))))
                latents = WanVACEPipeline.prepare_video_latents(codec, video, mask, reference_images=[[]], device=vae.device)
                packed = WanVACEPipeline.prepare_masks(codec, mask, reference_images=[[]]).to(latents)
                return torch.cat((latents, packed), dim=1)

            assert encode_check(PoolVAE(), cuda_like, rgb, coverage, base.to(torch.bfloat16)) > 0
            try:
                encode_check(PoolVAE(), lambda v, r, c: cuda_like(v, r, c, 1e-3), rgb, coverage, base.to(torch.bfloat16))
            except SystemExit as refusal:
                assert "pixels differ" in str(refusal), refusal
            else:
                raise AssertionError("encode_check accepted pixels moved by 1e-3")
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
        seed, min_high_cells, min_high_slots, mesh_share, old_share = 0, 48, 3, .5, .5
    stats = [{"clip": f"scene-{n:04d}_000", "high_cells": (n * 7) % 120, "high_slots": n % 6} for n in range(400)]
    stats[5]["error"] = "refused"
    car, old = choose(stats, [s["clip"] for s in stats], Args)
    assert choose(stats, [s["clip"] for s in stats], Args) == (car, old)
    assert len(old) == len(car) == sum(s["high_cells"] >= 48 and s["high_slots"] >= 3 and "error" not in s for s in stats)
    assert not {c for c, _ in car} & {s["clip"] for s in stats if s["high_cells"] < 48}, "zero-support clips dropped"
    assert .4 < sum(h == "mesh" for _, h in car) / len(car) < .6
    print("SELF_TEST_OK carft: copied helpers == realook_pairs / realook_encode, GT box pose == devkit corners, "
          "pinhole raster (hull IoU, occlusion, near clip), zones + gates (bracketing, target-view lidar, occluder wall, edge), mesh camera == pinhole within "
          f"{.5 / SCALE} px, weights (== latent_weight without zones), 3-zone packing == encode_context without cars (encode_check: exact on CPU, CUDA scalar division "
          f"within tolerance, moved pixels refused) and "
          f"== the probe packer with cars, mesh tint, selection{' | notes: ' + '; '.join(notes) if notes else ''}",
          flush=True)


# ---------------------------------------------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("self-test", "zones", "select", "sheet", "mesh", "mesh-sheet", "encode",
                                     "cache-check", "eval-preflight", "report"))
    p.add_argument("--root", type=Path, default=Path(f"runs/realook/{TAG}"))
    p.add_argument("--pairs", type=Path, default=Path("runs/realook/pairs"))
    p.add_argument("--old-cache", type=Path, default=Path("runs/realook/cache"))
    p.add_argument("--cache", type=Path, default=Path(f"runs/realook/cache-{TAG}"))
    p.add_argument("--dataroot", type=Path, default=Path("data/nuscenes_full"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sample", type=int, default=0, help="zones: only a deterministic sample of N clips")
    p.add_argument("--force", action="store_true")
    p.add_argument("--box-dilate-px", type=float, default=5.0, help="== the probe default")
    p.add_argument("--max-photo-error", type=float, default=2.0, help="mean |resized devkit photo - pair target| /255")
    p.add_argument("--max-refused", type=int, default=20)
    p.add_argument("--min-frame-share", type=float, default=.004, help="legacy stat only (the cancelled rule's frame test)")
    p.add_argument("--min-high-cells", type=int, default=48,
                   help="car clip: weight-2.5 latent cells (of 5x36x64) surviving the moving / weight-0 precedence")
    p.add_argument("--min-high-slots", type=int, default=3, help=f"car clip: latent slots (of 5) with >= {SLOT_MIN_CELLS} of them")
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
    p.add_argument("--fit", type=Path, default=Path(f"runs/realook/fit-{TAG}"))
    p.add_argument("--eval-root", type=Path, default=Path(f"runs/realook/{TAG}/eval"))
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
     "eval-preflight": stage_eval_preflight, "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    main()
