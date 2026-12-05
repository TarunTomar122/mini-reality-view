"""Render one drive of a live-distill checkpoint at native 832x480 for a showcase video.

Saves the student frames (our car pasted, as deployed) and the splat-only control (no sprite) for one seed, plus
the accepted-tick timeline, to an .npz. Same build, checkpoint check and rollout as live_roll.evaluate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import live_roll as R

D, CF, CFT = R.D, R.CF, R.CFT


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-root", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--scene", default="scene-0234")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    path = a.ckpt_root / f"checkpoint-{a.step:05d}.pt"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    live = D.build_live(a.out.parent)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["step"] != a.step or saved["identity"] != json.loads((a.ckpt_root / "training_identity.json").read_text()):
        raise ValueError(f"{path}: checkpoint identity differs")
    CFT.restore_lora(live.model, saved["lora"])
    del saved
    sprite = D.E.load_sprite()
    drive = D.E.drive_inputs(a.scene, sprite)
    rgb, coverage = drive["variants"][True]
    splat, splat_cov = drive["variants"][False]
    frames = D.rollout(live, rgb, coverage, a.seed)[0]
    control = np.where(splat_cov[..., None], splat, 0).astype(np.uint8)
    print("SHAPES", frames.shape, frames.dtype, control.shape, int(drive["selected"].sum()), flush=True)
    np.savez(a.out, student=np.asarray(frames, np.uint8), splat=control, selected=drive["selected"],
             step=a.step, seed=a.seed)
    print("SAVED", a.out, flush=True)


if __name__ == "__main__":
    main()
