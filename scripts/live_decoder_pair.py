"""Paired two-decoder check (inference only): does the tiny decoder rank the texture arm the same way as the real Wan
decoder? For each held-out drive, the same late frames of cont@200, texhist005@200 and the joined-CausVid teacher
latent are decoded twice, each sequence with its own decoder history from plane 0: by the deployed streaming Wan
decoder and by the tiny taew2_1 decoder (live_distill.tae_step). On identical tiles (the same control coverage and our
car for every source) it reports, per decoder:
  (a) the training texture loss itself (live_distill.texture_energy features vs the teacher's, gap and covered tiles
      averaged separately, as in texture_loss),
  (b) the reviewed weave search (live_sharp_eval.region_peaks: gap and covered tiles; location, direction, absolute
      power) and the fixed-bin weave on the side strips where the owner sees the grain (weave_scores),
  (c) latent alternation (power at the latent 2-cell repeat: rows / cols / checker) on the latent tiles under the same
      gap and side-strip pixels.
Interpretation: tiny says texhist005 beats cont but Wan says worse on the same measure -> the proxy decoder misleads;
tiny itself shows texhist005 worse despite a lower training loss -> the objective is the problem.

    live_decoder_pair.py OUT --ckpt LABEL=CKPT_ROOT:STEP ... --drives scene-0014 scene-0104
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def side_strip(h, w, rows=(160, 416), width=256):
    m = np.zeros((h, w), bool)
    m[rows[0]:rows[1], :width] = m[rows[0]:rows[1], w - width:] = True
    return m


def latent_alternation(latents, pixel_mask):
    """Share of DC-free latent power at the 2-cell repeat (Nyquist rows, cols, checker) on 16x16-cell latent tiles
    (128 px) whose pixels are mostly inside pixel_mask [H, W]; mean over tiles and planes, per mille."""
    rows = []
    for z in latents:
        x = z[0, :, 0].float()
        h, w = x.shape[-2:]
        for r in range(0, h - 15, 16):
            for c in range(0, w - 15, 16):
                if pixel_mask[8 * r:8 * r + 128, 8 * c:8 * c + 128].mean() < .5:
                    continue
                t = x[:, r:r + 16, c:c + 16]
                t = t - t.mean((-2, -1), keepdim=True)
                p = torch.fft.fft2(t).abs().square().mean(0)
                total = p.sum().item() + 1e-9
                rows.append([p[8, 0].item() / total, p[0, 8].item() / total, p[8, 8].item() / total])
    if not rows:
        return None
    r = np.mean(rows, 0) * 1e3
    return dict(rows_permille=float(r[0]), cols_permille=float(r[1]), checker_permille=float(r[2]), tiles=len(rows))


def texture_term(LD, student, teacher, covered, excluded):
    """The training texture loss on whole decoded sequences: texture_energy feature error per tile vs the teacher,
    gap and covered tile groups averaged separately (as texture_loss), plus the two group means."""
    with torch.no_grad():
        s = LD.texture_energy(torch.from_numpy(student).permute(0, 3, 1, 2).float() / 255)
        t = LD.texture_energy(torch.from_numpy(teacher).permute(0, 3, 1, 2).float() / 255)
        groups = LD.texture_groups(torch.from_numpy(excluded).float(), torch.from_numpy(covered).float())
        err = (s - t).square().mean(-1)
        parts = {name: float(err[g].mean()) if g.any() else None for name, g in zip(("covered", "gap"), groups)}
    return dict(loss=sum(v for v in parts.values() if v is not None), **parts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ckpt", nargs="+", required=True, help="LABEL=CKPT_ROOT:STEP")
    p.add_argument("--drives", nargs="+", default=["scene-0014", "scene-0104"])
    a = p.parse_args()
    import signal

    import live_distill as LD
    import live_distill2_eval as HE
    import taehv
    from live_sharp_eval import region_peaks, weave_scores

    D, CF, CFT, L, E = LD.D, LD.CF, LD.CFT, LD.L, LD.E
    signal.signal(signal.SIGUSR1, L.request_stop)
    a.out.mkdir(parents=True, exist_ok=True)
    live = D.build_live(a.out)
    if L.sha256_file(Path(LD.TAE[0])) != LD.TAE[2]:
        raise ValueError("taew2_1 sha256 mismatch")
    tae = taehv.TAEHV(checkpoint_path=LD.TAE[0], arch_name=LD.TAE[1]).to(live.device, torch.bfloat16).eval()
    sprite = E.load_sprite()
    ego = sprite["alpha"] > 0
    held = HE.load_drives(sprite, E)
    teacher_z = HE.teacher_latents(held)
    teacher_wan = HE.teacher_rgb(held, teacher_z, L)

    def tiny(latents):
        out, memory = [], {}
        with torch.no_grad():
            for k, z in enumerate(latents):
                rgb, memory = LD.tae_step(tae, z.to(live.device, torch.float32), memory, k == 0)
                out.append(rgb.mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(out)

    report = json.loads((a.out / "decoder_pair.json").read_text()) if (a.out / "decoder_pair.json").is_file() else {}
    for scene in a.drives:
        drive = held[scene]
        rgb, cov_ctrl = drive["variants"][True]
        cover = drive["variants"][False][1]
        n = len(rgb)
        late = np.arange(n)[n * 2 // 3:]
        z_t = teacher_z[scene]
        sources = {"teacher": dict(wan=teacher_wan[scene][:n], tiny=tiny([z_t[:, :, k:k + 1] for k in range(z_t.shape[2])])[:n],
                                   latents=[z_t[:, :, k:k + 1] for k in range(z_t.shape[2])])}
        for item in a.ckpt:
            label, spec = item.split("=", 1)
            if f"{scene}/{label}" in report:
                continue
            root, step = spec.rsplit(":", 1)
            saved = torch.load(Path(root) / f"checkpoint-{int(step):05d}.pt", map_location="cpu", weights_only=True)
            CFT.restore_lora(live.model, saved["lora"])
            del saved
            frames, _, latents = D.rollout(live, rgb, cov_ctrl, 0, need_latents=True)
            sources[label] = dict(wan=frames[:n], tiny=tiny(latents)[:n], latents=latents)
        late_planes = sorted({int(t) // 4 for t in late})
        gap_px = (~cover[late] & ~ego[None]).mean(0) > .5
        strip = side_strip(*ego.shape)
        excluded = np.broadcast_to(ego[None], cover[late].shape).astype(np.float32)
        for label, src in sources.items():
            row = {}
            for dec in ("wan", "tiny"):
                f = src[dec][late]
                rp = region_peaks(f, cover[late], ego)
                row[dec] = dict(
                    gap=rp["hole"], covered=rp["covered"], side_strip_weave=weave_scores(f),
                    texture=None if label == "teacher" else texture_term(LD, f, sources["teacher"][dec][late],
                                                                          cover[late].astype(np.float32), excluded))
            row["latent_alternation"] = dict(gap=latent_alternation([src["latents"][k] for k in late_planes], gap_px),
                                             side_strip=latent_alternation([src["latents"][k] for k in late_planes], strip))
            report[f"{scene}/{label}"] = row
            g = lambda dec: row[dec]["gap"]
            print("PAIR", scene, label, json.dumps({dec: dict(gap=round(g(dec).get("max_ratio", 0), 1),
                                                              strip=round(row[dec]["side_strip_weave"]["max"], 1),
                                                              texture=None if row[dec]["texture"] is None else round(row[dec]["texture"]["loss"], 3))
                                                    for dec in ("wan", "tiny")}), flush=True)
            L.atomic_json(report, a.out / "decoder_pair.json")
    print("PAIR_DONE", flush=True)


if __name__ == "__main__":
    main()
