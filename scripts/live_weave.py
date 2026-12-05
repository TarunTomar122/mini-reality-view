"""Inference-only tests of the live model's weave / lattice (no training), on scene-0234 seed 0.

For each checkpoint (update 0 = the cft2 warm start, and the given distill checkpoints):
  1 decoder   the SAME saved student latent sequence decoded by the streaming Wan decoder (as deployed) and by the
              full Wan decode from plane 0.
  2 hint      the final denoising step's VACE scale 1.3 (deployed) / 1.0 / 0 on every plane after the first (the
              early step keeps 1.3); and the same as a fork at a late plane from identical KV + decoder history
              (prefix replayed from the saved latents), noise, control and checkpoint fixed.
  3 steps     2 (deployed, 1000/500) vs 4 (1000/750/500/250) causal steps, whole drive and fork.
  4 eviction  weave before the first cache eviction (ticks 16-35) vs after it (40-59) and late (last third).
Reports weave scores (4/8/16 px, H/V/diagonal; live_sharp_eval.weave_scores) of the late third, latent alternation
(power at the latent Nyquist rows / cols / checker, i.e. a 16 px repeat) of the late planes, covered MAE, and crop
sheets of the side cars and trees.

    live_weave.py OUT --ckpt LABEL=CKPT_ROOT:STEP ...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

SCENE, SEED = "scene-0234", 0
FORK = 37                       # plane of ticks 145-148 (late, parked cars both sides)
FORK_PLANES = 3
CROPS = [(150, "left", (0, 120, 260, 360)), (150, "right", (572, 120, 832, 360)), (170, "right", (572, 120, 832, 360)),
         (121, "trees", (420, 40, 832, 240))]


def latent_alternation(latents):
    """Fraction of each late latent's power (DC removed, channels pooled) at the Nyquist bins: alternating rows,
    alternating columns, and the 2x2 checker. A decoded 16 px repeat lives here."""
    rows = []
    for z in latents:
        x = z[0, :, 0].float()
        x = x - x.mean((-2, -1), keepdim=True)
        p = torch.fft.fft2(x).abs().square().mean(0)
        h, w = p.shape
        total = p.sum().item()
        rows.append([p[h // 2, 0].item() / total, p[0, w // 2].item() / total, p[h // 2, w // 2].item() / total])
    r = np.mean(rows, 0) * 1e3
    return dict(rows_permille=float(r[0]), cols_permille=float(r[1]), checker_permille=float(r[2]))


def make_sampler(D, CF, final_scale=None, later=None):
    """live_drift.sample_plane with the final step's VACE scale and/or the later-plane schedule changed."""
    @torch.no_grad()
    def sample_plane(live, k, ctx, seed):
        shape = (1, 16, 1, ctx.shape[-2], ctx.shape[-1])
        x = D.noise(shape, CF.noise_seed(seed, k), live)
        schedule = live.first if k == 0 else (later or live.later)
        for i, t in enumerate(schedule):
            saved = live.scales
            if k and final_scale is not None and i + 1 == len(schedule):
                live.scales = torch.full_like(saved, final_scale)
            try:
                v = live._forward(x, t, ctx)
            finally:
                live.scales = saved
            clean = (x.double() - CF.sigma_of(t) * v.double()).to(v.dtype)
            if i + 1 < len(schedule):
                sigma = CF.sigma_of(schedule[i + 1])
                eps = D.noise(shape, CF.renoise_seed(seed, k, i), live)
                x = ((1 - sigma) * clean.float() + sigma * eps.float()).to(v.dtype)
        return clean
    return sample_plane


def crop_sheet(path, panels, title):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    tiles = []
    for t, side, box in CROPS:
        row = []
        for label, frames in panels:
            if t >= len(frames):
                continue
            im = Image.fromarray(np.ascontiguousarray(frames[t])).crop(box)
            im = im.resize((im.width * 2, im.height * 2), Image.Resampling.LANCZOS)
            ImageDraw.Draw(im).text((6, 4), f"t{t} {side} | {label}", fill="white", font=font, stroke_width=2,
                                    stroke_fill="black")
            row.append(im)
        tiles.append(row)
    w = max(sum(im.width for im in r) for r in tiles)
    sheet = Image.new("RGB", (w, sum(r[0].height for r in tiles) + 30))
    ImageDraw.Draw(sheet).text((6, 4), title, fill="white", font=font)
    y = 30
    for r in tiles:
        x = 0
        for im in r:
            sheet.paste(im, (x, y))
            x += im.width
        y += r[0].height
    sheet.save(path, quality=88)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ckpt", nargs="*", default=[], help="LABEL=CKPT_ROOT:STEP (update 0 is always run first)")
    a = p.parse_args()
    import signal

    import live_distill as LD
    from live_sharp_eval import weave_scores
    from train_vace_sim import load_codec

    D, CF, CFT, L, E = LD.D, LD.CF, LD.CFT, LD.L, LD.E
    signal.signal(signal.SIGUSR1, L.request_stop)
    a.out.mkdir(parents=True, exist_ok=True)
    sprite = E.load_sprite()
    ego = E.sprite_keep(sprite)
    drive = E.drive_inputs(SCENE, sprite)
    rgb, cov = drive["variants"][True]
    control, raw_cov = drive["variants"][False]
    sel = drive["selected"]
    idx = np.flatnonzero(sel)
    late = idx[len(idx) * 2 // 3:]
    _, causvid = D.baselines(SCENE, SEED, drive)
    seen = np.where(cov[..., None], rgb, 0)
    live = D.build_live(a.out)
    vae = load_codec(live.device, live.dtype, disable_mmap=True)
    original = D.sample_plane
    runs = [("update0", None)] + [tuple(x.split("=", 1)) for x in a.ckpt]
    for label, spec in runs:
        target = a.out / f"weave-{label}.json"
        if target.is_file():
            continue
        if spec is not None:
            root, step = spec.rsplit(":", 1)
            saved = torch.load(Path(root) / f"checkpoint-{int(step):05d}.pt", map_location="cpu", weights_only=True)
            CFT.restore_lora(live.model, saved["lora"])
            del saved
        report = {}

        def score(name, frames, latents=None, ticks=late):
            cover = raw_cov[:len(frames)] & ~ego & sel[:len(frames), None, None]
            row = dict(weave=weave_scores(frames[ticks]),
                       late_covered_mae=float(np.abs(frames[ticks].astype(np.float32) - control[ticks])[cover[ticks]].mean()))
            if latents is not None:
                row["latent_alternation"] = latent_alternation(latents)
            report[name] = row
            print("WEAVE", label, name, json.dumps({k: round(v, 2) for k, v in row["weave"].items() if k in ("max", "mean")}
                                                  | {"mae": round(row["late_covered_mae"], 2)}), flush=True)

        # 1. decoder: the deployed streaming decode vs the full Wan decode of the same latents.
        D.sample_plane = original
        frames, _, latents = D.rollout(live, rgb, cov, SEED, need_latents=True)
        late_planes = sorted({t // 4 for t in late})
        score("deployed (stream decode)", frames, [latents[k] for k in late_planes if k < len(latents)])
        with torch.no_grad():
            full = L.decode_rgb(vae, torch.cat(latents, 2).to(live.device, live.dtype))[:len(frames)]
        score("same latents, full Wan decode", full)
        report["stream_vs_full_mae"] = float(np.abs(full.astype(np.float32) - frames).mean())
        # 4. eviction: before the first eviction (plane 9) vs after it.
        report["eviction"] = {name: weave_scores(frames[lo:hi])["max"]
                              for name, (lo, hi) in (("before_t16_35", (16, 36)), ("after_t40_59", (40, 60)))}
        panels = [("control", seen), ("CausVid", causvid), ("deployed", frames), ("full decode", full)]
        # 2 / 3. whole-drive variants.
        variants = {"final-step VACE 1.0": dict(final_scale=1.0), "final-step VACE 0": dict(final_scale=0.0),
                    "4 steps": dict(later=CF.warp((1000, 750, 500, 250)))}
        for name, kw in variants.items():
            D.sample_plane = make_sampler(D, CF, **kw)
            out, _, lat = D.rollout(live, rgb, cov, SEED, need_latents=True)
            score(name, out, [lat[k] for k in late_planes if k < len(lat)])
            panels.append((name, out))
        # Forks at a late plane from identical history (prefix replayed from the deployed latents).
        t0, t1 = CF.chunk_ticks(FORK)[0], CF.chunk_ticks(FORK + FORK_PLANES - 1)[-1] + 1
        fork = {}
        for name, kw in [("deployed", {})] + list(variants.items()):
            D.sample_plane = make_sampler(D, CF, **kw) if kw else original
            out, _, lat = D.rollout(live, rgb[:t1], cov[:t1], SEED, cut=FORK, free_prefix=latents, need_latents=True)
            if not np.array_equal(out[:t0], frames[:t0]):
                raise RuntimeError("fork prefix differs from the deployed rollout")
            fork[name] = dict(weave=weave_scores(out[t0:t1]), latent_alternation=latent_alternation(lat[FORK:]))
        report["fork"] = dict(planes=[FORK, FORK + FORK_PLANES - 1], ticks=[t0, t1 - 1], rows=fork)
        D.sample_plane = original
        crop_sheet(a.out / f"weave-crops-{label}.jpg", panels, f"{SCENE} seed {SEED} | {label}")
        L.atomic_json(report, target)
    print("WEAVE_DONE", flush=True)


if __name__ == "__main__":
    main()
