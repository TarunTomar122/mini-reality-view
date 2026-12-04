"""Build camera-only native chase controls on the audited training sequences."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

import ffgs_chase as FF
import realook_pairs2 as P

RUN = Path("runs/realook/live_distill/832x480")
AUDIT = Path("runs/realook/live_roll/832x480/data_audit.json")
WH, FRAMES = (832, 480), 97
DATA = Path("data/nuscenes_full")
REPO = Path("ext/DrivingForward").resolve()


def plan():
    audit = json.loads(AUDIT.read_text())
    if audit["status"] != "pass" or len(audit["inspected"]) != 20:
        raise ValueError("expected twenty audited training sequences")
    held = P.held_out()
    rows = sorted(audit["inspected"], key=lambda row: (-row["dense"], row["scene"]))
    if any(row["scene"] in held for row in rows) or len({r["scene"] for r in rows}) != len(rows):
        raise ValueError("teacher plan contains held-out or repeated drives")
    return rows


def target_tokens(row):
    tokens = []
    for clip in row["clips"]:
        with np.load(Path("runs/realook/pairs2/clips") / f"{clip}.npz", allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
        if meta["scene"] != row["scene"] or meta["cam"] != "CAM_BACK":
            raise ValueError(f"audited scene/camera changed on {clip}")
        tokens.extend(meta["targets"])
    tokens = tokens[:FRAMES]
    if len(set(tokens)) != FRAMES:
        raise ValueError(f"{row['scene']}: expected a contiguous target timeline")
    return tokens


def causal_rigs(tables, scene, tokens):
    by_cam = {cam: P.series(tables, scene, cam) for cam in FF.CAMS}
    starts = {cam: [sd["timestamp"] for sd in series] for cam, series in by_cam.items()}
    rear = {sd["token"] for sd in by_cam["CAM_BACK"]}
    if not set(tokens) <= rear:
        raise ValueError("target exposures lie outside the rear camera stream")
    times = [tables.get("sample_data", token)["timestamp"] for token in tokens]
    if not all(0 < b - a <= 180000 for a, b in zip(times, times[1:])):
        raise ValueError("audited target timestamps are discontinuous")
    rigs = []
    for t in times:
        offsets = {cam: bisect_right(starts[cam], t) - 1 for cam in FF.CAMS}
        if any(i < 0 or not 0 <= t - starts[cam][i] <= 190000 for cam, i in offsets.items()):
            raise ValueError("no sufficiently recent camera-only rig for an audited tick")
        rigs.append([by_cam[cam][offsets[cam]] for cam in FF.CAMS])
    return rigs, times


@torch.inference_mode()
def render(limit):
    if subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip() != FF.PIN:
        raise ValueError("DrivingForward revision changed")
    root = RUN / "chase"
    root.mkdir(parents=True, exist_ok=True)
    rows = plan()
    tables = FF.CameraTables(DATA)
    scenes = {scene["name"]: scene for scene in tables.scene}
    model = FF.SingleFrame(REPO, REPO / "weights_SF", "tpv", clean=True, wh=WH)
    done = sum((root / f"{row['scene']}.npz").is_file() for row in rows)
    for row in rows:
        if done >= limit:
            break
        dst = root / f"{row['scene']}.npz"
        if dst.is_file():
            continue
        start = perf_counter()
        try:
            rigs, times = causal_rigs(tables, scenes[row["scene"]], target_tokens(row))
        except ValueError as exc:
            print(f"CHASE_SKIP {row['scene']} {exc}", flush=True)
            continue
        rgb, coverage = [], []
        rig_hashes = set()
        for rig in rigs:
            geometry = FF.rig_geometry(tables, rig)
            rig_hashes.add(FF.rig_sha256(geometry))
            inputs = model.batch(DATA, *geometry)
            image, _, alpha = model.chase_frame(inputs, coverage=True, crop_top=0)
            rgb.append(image.permute(1, 2, 0).numpy())
            coverage.append((alpha >= .10).numpy())
        if len(rig_hashes) != 1 or np.stack(coverage).mean() < .10:
            raise RuntimeError(f"{row['scene']}: unexpected chase controls")
        ident = dict(row=row["clips"], rig_sha256=rig_hashes.pop(), scene=row["scene"], source=FF.GEOMETRY_MODE,
                     revision=FF.PIN, wh=list(WH), frames=FRAMES)
        staged = dst.with_suffix(".partial.npz")
        np.savez_compressed(staged, rgb=np.stack(rgb), coverage=np.stack(coverage), timestamps=np.asarray(times),
                            meta=json.dumps(ident))
        staged.replace(dst)
        print(f"CHASE_READY {row['scene']} dense={row['dense']} seconds={perf_counter()-start:.1f}", flush=True)
        done += 1
    if done < min(limit, 8):
        raise RuntimeError(f"only {done} usable chase sequences")
    receipt = RUN / "chase_done.json"
    staged = receipt.with_suffix(".partial")
    staged.write_text(json.dumps({"sequences": done}) + "\n")
    staged.replace(receipt)
    print(f"CHASE_DONE {done}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    render(args.limit)


if __name__ == "__main__":
    main()
