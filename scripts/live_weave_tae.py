"""Does the differentiable tiny decoder (taew2_1 streamed plane by plane with its decoder history, as the corrected
texture loss uses it) show the same weave as the Wan decode? For a checkpoint: the student's late planes on scene-0234 and on held-out
scene-0014, and the teacher latent of scene-0014, each decoded both ways; weave scores (live_sharp_eval) of each.

    live_weave_tae.py OUT CKPT_ROOT STEP
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("ckpt_root", type=Path)
    p.add_argument("step", type=int)
    a = p.parse_args()
    import live_distill as LD
    import live_distill2_eval as HE
    import taehv
    from live_sharp_eval import weave_scores

    D, CF, CFT, L, E = LD.D, LD.CF, LD.CFT, LD.L, LD.E
    a.out.mkdir(parents=True, exist_ok=True)
    live = D.build_live(a.out)
    saved = torch.load(a.ckpt_root / f"checkpoint-{a.step:05d}.pt", map_location="cpu", weights_only=True)
    CFT.restore_lora(live.model, saved["lora"])
    del saved
    tae = taehv.TAEHV(checkpoint_path=LD.TAE[0], arch_name=LD.TAE[1]).to(live.device, torch.bfloat16).eval()

    def tae_frames(latents):
        """Every plane from the stream start with its decoder history (LD.tae_step), as deployed; all planes."""
        out, memory = [], {}
        with torch.no_grad():
            for k, z in enumerate(latents):
                rgb, memory = LD.tae_step(tae, z.to(live.device, torch.float32), memory, k == 0)
                out.append(rgb.mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(out)

    sprite = E.load_sprite()
    report = {}
    held = HE.load_drives(sprite, E)
    teacher = HE.teacher_latents(held)
    wan_teacher = HE.teacher_rgb(held, teacher, L)
    cases = [("scene-0234", E.drive_inputs("scene-0234", sprite)), ("scene-0014", held["scene-0014"])]
    for scene, drive in cases:
        rgb, cov = drive["variants"][True]
        frames, _, latents = D.rollout(live, rgb, cov, 0, need_latents=True)
        n = len(latents)
        late = list(range(n * 2 // 3, n))
        ticks = np.concatenate([CF.chunk_ticks(k) for k in late])
        ticks = ticks[ticks < len(frames)]
        tae_student = tae_frames(latents)[ticks]
        report[scene] = {"student_wan": weave_scores(frames[ticks]), "student_tae": weave_scores(tae_student)}
        if scene in teacher:
            z = teacher[scene]
            report[scene]["teacher_wan"] = weave_scores(wan_teacher[scene][ticks])
            report[scene]["teacher_tae"] = weave_scores(tae_frames([z[:, :, k:k + 1] for k in range(z.shape[2])])[ticks])
        print("WEAVE_TAE", scene, json.dumps({k: round(v["max"], 1) for k, v in report[scene].items()}), flush=True)
    L.atomic_json(report, a.out / "weave-tae.json")


if __name__ == "__main__":
    main()
