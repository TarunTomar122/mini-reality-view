"""Native chase controls for the scale run: audited training drives plus fresh held-out eval drives.

Work-stealing: any number of workers may run; each claims one drive at a time. Training drives use the pilot's
exact timeline and rig rules (live_distill_chase.target_tokens / causal_rigs). A held-out drive has no pairs2
clips, so its 97-tick timeline is the first run of 97 consecutive rear-camera frames (start on a 17-frame grid)
whose six-camera rigs all pass the same 190 ms recency rule."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

import ffgs_chase as FF
import live_distill_chase as C
import live_distill2_common as C2
import realook_pairs2 as P


def render_rigs(model, tables, rigs):
    rgb, coverage, hashes = [], [], set()
    for rig in rigs:
        geometry = FF.rig_geometry(tables, rig)
        hashes.add(FF.rig_sha256(geometry))
        inputs = model.batch(C.DATA, *geometry)
        image, _, alpha = model.chase_frame(inputs, coverage=True, crop_top=0)
        rgb.append(image.permute(1, 2, 0).numpy())
        coverage.append((alpha >= .10).numpy())
    return np.stack(rgb), np.stack(coverage), hashes


def save(dst, rgb, coverage, times, ident):
    staged = dst.with_suffix(".partial.npz")
    np.savez_compressed(staged, rgb=rgb, coverage=coverage, timestamps=np.asarray(times), meta=json.dumps(ident))
    staged.replace(dst)


def heldout_timeline(tables, scene):
    stream = [sd["token"] for sd in P.series(tables, scene, "CAM_BACK")]
    last = ValueError("rear stream shorter than 97 frames")
    for start in range(0, len(stream) - C.FRAMES + 1, 17):
        tokens = stream[start:start + C.FRAMES]
        try:
            rigs, times = C.causal_rigs(tables, scene, tokens)
        except ValueError as exc:
            last = exc
            continue
        return start, rigs, times
    raise last


def export_heldout(model, tables, scenes):
    done = lambda: sorted(p.stem for p in C2.HELD_CHASE.glob("scene-*.npz") if not p.name.endswith(".partial.npz"))
    for order, name in enumerate(C2.heldout_candidates()):
        if len(done()) >= C2.HELD_TARGET:
            break
        dst, skip = C2.HELD_CHASE / f"{name}.npz", C2.HELD_CHASE / f"{name}.skip"
        if dst.is_file() or skip.is_file():
            continue
        marker = C2.claim(dst)
        if marker is None:
            continue
        try:
            started = perf_counter()
            try:
                start, rigs, times = heldout_timeline(tables, scenes[name])
            except ValueError as exc:
                C2.atomic_json({"scene": name, "reason": str(exc)}, skip)
                print(f"HELDOUT_SKIP {name} {exc}", flush=True)
                continue
            rgb, coverage, hashes = render_rigs(model, tables, rigs)
            if len(hashes) != 1 or coverage.mean() < .10:
                C2.atomic_json({"scene": name, "reason": "rig changed or coverage < 10%"}, skip)
                print(f"HELDOUT_SKIP {name} rig/coverage", flush=True)
                continue
            ident = dict(row=None, heldout=True, order=order, start=start, rig_sha256=hashes.pop(), scene=name,
                         source=FF.GEOMETRY_MODE, revision=FF.PIN, wh=list(C.WH), frames=C.FRAMES)
            save(dst, rgb, coverage, times, ident)
            print(f"HELDOUT_READY {name} start={start} seconds={perf_counter()-started:.1f}", flush=True)
        finally:
            C2.release(marker)
    exported = done()
    if len(exported) >= C2.HELD_TARGET or all(
            (C2.HELD_CHASE / f"{n}.npz").is_file() or (C2.HELD_CHASE / f"{n}.skip").is_file()
            for n in C2.heldout_candidates()):
        C2.atomic_json({"drives": exported}, C2.HELD / "chase_done.json")
        if len(exported) < C2.HELD_MIN:
            raise RuntimeError(f"only {len(exported)} held-out drives")


def export_training(model, tables, scenes, rows):
    for row in rows:
        dst, skip = C2.CHASE / f"{row['scene']}.npz", C2.CHASE / f"{row['scene']}.skip"
        if dst.is_file() or skip.is_file():
            continue
        marker = C2.claim(dst)
        if marker is None:
            continue
        try:
            started = perf_counter()
            try:
                rigs, times = C.causal_rigs(tables, scenes[row["scene"]], C.target_tokens(row))
            except ValueError as exc:
                C2.atomic_json({"scene": row["scene"], "reason": str(exc)}, skip)
                print(f"CHASE_SKIP {row['scene']} {exc}", flush=True)
                continue
            rgb, coverage, hashes = render_rigs(model, tables, rigs)
            if len(hashes) != 1 or coverage.mean() < .10:
                raise RuntimeError(f"{row['scene']}: unexpected chase controls")
            ident = dict(row=row["clips"], rig_sha256=hashes.pop(), scene=row["scene"], source=FF.GEOMETRY_MODE,
                         revision=FF.PIN, wh=list(C.WH), frames=C.FRAMES)
            save(dst, rgb, coverage, times, ident)
            print(f"CHASE_READY {row['scene']} dense={row['dense']:.2f} seconds={perf_counter()-started:.1f}",
                  flush=True)
        finally:
            C2.release(marker)
    done, skipped, complete = C2.chase_status(rows)
    if complete:
        C2.atomic_json({"sequences": len(done), "skipped": skipped}, C2.RUN / "chase_done.json")
    print(f"CHASE_STATUS ready={len(done)} skipped={len(skipped)} complete={complete}", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout-first", action="store_true", help="export the held-out drives before training")
    a = parser.parse_args()
    import subprocess
    if subprocess.check_output(["git", "-C", str(C.REPO), "rev-parse", "HEAD"], text=True).strip() != FF.PIN:
        raise ValueError("DrivingForward revision changed")
    rows, _ = C2.audit_rows()
    tables = FF.CameraTables(C.DATA)
    scenes = {scene["name"]: scene for scene in tables.scene}
    model = FF.SingleFrame(C.REPO, C.REPO / "weights_SF", "tpv", clean=True, wh=C.WH)
    if a.heldout_first:
        export_heldout(model, tables, scenes)
    export_training(model, tables, scenes, rows)
    if not (C2.HELD / "chase_done.json").is_file():
        export_heldout(model, tables, scenes)


if __name__ == "__main__":
    main()
