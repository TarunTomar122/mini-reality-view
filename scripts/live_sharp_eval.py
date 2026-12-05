"""Sharpness and colour metrics of a live (causal) checkpoint next to the offline CausVid renderer.

For one checkpoint it renders scene-0234 / scene-0043 (seeds 0 and 1) and the 10 held-out drives (seed 0), and
measures in the late third of each drive, on covered splat pixels and on hole pixels apart (our car excluded):
  * hf        mean |Laplacian| of luminance (high-frequency energy; grain also raises it, so read it with the edges)
  * edges     at the teacher's strongest edges: contrast kept (student step / teacher step across the edge),
              edge width (step / peak gradient along the edge normal, px) and sign agreement (double contours or a
              displaced edge lower it)
  * colour    saturation ((max-min)/max), chroma magnitude (YCbCr), colourfulness (Hasler-Suesstrunk), luminance
  * stability mean frame-to-frame change of the frame's mean chroma (colour flicker)
Plus two checks: t000 (the plane-0 wash) for the student and for the teacher latent through the streaming decoder
next to the full decode. Saves the student frames of the drives in --save for videos and stills.

    live_sharp_eval.py run --ckpt-root ARM --step N --out OUT [--save scene-0234:0 ...]
    live_sharp_eval.py self-test
"""
import argparse
import json
from pathlib import Path

import numpy as np

LUMA = np.array([.2126, .7152, .0722], np.float32)
EDGE_TOP = .03          # strongest 3% of teacher gradients inside a region are its edges
EDGE_REACH = 5          # px either side of the edge for the step
EDGE_SAMPLES = 6000     # per frame, fixed random subset


def erode(mask, px):
    import torch
    import torch.nn.functional as F

    m = torch.from_numpy(~mask).float()[:, None]
    return ~(F.max_pool2d(m, 2 * px + 1, stride=1, padding=px)[:, 0].numpy() > 0)


def lum(frames):
    return frames.astype(np.float32) @ LUMA


def laplacian(y):
    out = np.zeros_like(y)
    out[:, 1:-1, 1:-1] = (4 * y[:, 1:-1, 1:-1] - y[:, :-2, 1:-1] - y[:, 2:, 1:-1] - y[:, 1:-1, :-2] - y[:, 1:-1, 2:])
    return out


def sobel(y):
    p = np.pad(y, ((0, 0), (1, 1), (1, 1)), mode="edge")
    gx = (p[:, :-2, 2:] + 2 * p[:, 1:-1, 2:] + p[:, 2:, 2:] - p[:, :-2, :-2] - 2 * p[:, 1:-1, :-2] - p[:, 2:, :-2]) / 8
    gy = (p[:, 2:, :-2] + 2 * p[:, 2:, 1:-1] + p[:, 2:, 2:] - p[:, :-2, :-2] - 2 * p[:, :-2, 1:-1] - p[:, :-2, 2:]) / 8
    return gx, gy


def chroma(frames):
    f = frames.astype(np.float32)
    y = f @ np.array([.299, .587, .114], np.float32)
    return (f[..., 2] - y) * .564, (f[..., 0] - y) * .713


def colour_stats(frames, mask):
    """Region colour and texture statistics over frames [T, H, W, 3] uint8 and mask [T, H, W]."""
    if not mask.any():
        return None
    f = frames.astype(np.float32)
    mx, mn = f.max(-1), f.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    y = f @ LUMA
    cb, cr = chroma(frames)
    rg, yb = f[..., 0] - f[..., 1], .5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    m = mask
    return dict(
        hf=float(np.abs(laplacian(y))[m].mean()),
        saturation=float(sat[m].mean()),
        chroma=float(np.sqrt(cb ** 2 + cr ** 2)[m].mean()),
        colourfulness=float(np.sqrt(rg[m].std() ** 2 + yb[m].std() ** 2) + .3 * np.sqrt(rg[m].mean() ** 2 + yb[m].mean() ** 2)),
        luminance=float(y[m].mean()),
        luminance_std=float(np.mean([y[i][m[i]].std() for i in range(len(y)) if m[i].any()])),
    )


def edge_stats(student, teacher, mask, seed=0):
    """At the teacher's strongest edges inside mask: contrast kept, edge width (student and teacher), sign agreement."""
    rng = np.random.default_rng(seed)
    ys, yt = lum(student), lum(teacher)
    gx, gy = sobel(yt)
    mag = np.hypot(gx, gy)
    n, h, w = yt.shape
    border = np.zeros((h, w), bool)
    border[EDGE_REACH + 2:h - EDGE_REACH - 2, EDGE_REACH + 2:w - EDGE_REACH - 2] = True
    offsets = np.arange(-EDGE_REACH - 1, EDGE_REACH + 2)
    rows = dict(contrast=[], width_student=[], width_teacher=[], agree=[])
    for i in range(n):
        m = mask[i] & border
        if m.sum() < 200:
            continue
        cut = np.quantile(mag[i][m], 1 - EDGE_TOP)
        yy, xx = np.nonzero(m & (mag[i] >= max(cut, 4.0)))
        if len(yy) > EDGE_SAMPLES:
            pick = rng.choice(len(yy), EDGE_SAMPLES, replace=False)
            yy, xx = yy[pick], xx[pick]
        if not len(yy):
            continue
        nx, ny = gx[i][yy, xx] / mag[i][yy, xx], gy[i][yy, xx] / mag[i][yy, xx]
        py = np.clip(np.rint(yy[:, None] + offsets[None] * ny[:, None]).astype(int), 0, h - 1)
        px = np.clip(np.rint(xx[:, None] + offsets[None] * nx[:, None]).astype(int), 0, w - 1)
        prof = {"s": ys[i][py, px], "t": yt[i][py, px]}
        out = {}
        for key, pr in prof.items():
            step = pr[:, -3:].mean(1) - pr[:, :3].mean(1)               # across the edge, along the teacher normal
            centre = len(offsets) // 2
            grad = np.abs(pr[:, centre - 1:centre + 4] - pr[:, centre - 3:centre + 2]) / 2   # offsets -2..+2
            out[key] = step, np.abs(step) / np.maximum(grad.max(1), 1e-3)
        (ss, ws), (st, wt) = out["s"], out["t"]
        keep = np.abs(st) >= 8          # a real step in the teacher
        if not keep.any():
            continue
        rows["contrast"].append(np.clip(ss[keep] * np.sign(st[keep]) / np.abs(st[keep]), -1, 2))
        rows["agree"].append(np.sign(ss[keep]) == np.sign(st[keep]))
        rows["width_student"].append(ws[keep][np.abs(ss[keep]) >= 4])
        rows["width_teacher"].append(wt[keep])
    if not rows["contrast"]:
        return None
    cat = {k: np.concatenate(v) for k, v in rows.items()}
    return dict(edge_contrast=float(cat["contrast"].mean()), edge_agree=float(cat["agree"].mean()),
                edge_width_student=float(np.median(cat["width_student"])) if len(cat["width_student"]) else None,
                edge_width_teacher=float(np.median(cat["width_teacher"])), edge_samples=int(len(cat["contrast"])))


WEAVE_PERIODS = (4, 8, 16)                      # px; 8 = one latent cell, 16 = two cells
WEAVE_DIRS = {"H": (0, 1), "V": (1, 0), "D1": (1, 1), "D2": (1, -1)}


def weave_scores(frames, rows=(160, 416), width=256):
    """Regular weave / lattice in the luminance: spectral power at the 4, 8 and 16 px repeats, horizontal, vertical and
    both diagonals, over the power 3 bins around each peak. Measured on the side regions (where parked cars and trees
    are; left and right `width` px, rows `rows`). About 1-2 for the offline CausVid render. Returns per period and
    direction, plus `max` (the worst peak) and `mean`."""
    y = frames.astype(np.float32) @ LUMA
    n = rows[1] - rows[0]
    win = np.hanning(n)[:, None] * np.hanning(width)[None]
    power = 0
    for x0 in (0, y.shape[2] - width):
        c = y[:, rows[0]:rows[1], x0:x0 + width]
        c = c - c.mean((1, 2), keepdims=True)
        power = power + (np.abs(np.fft.fft2(c * win)) ** 2).mean(0)
    out = {}
    for period in WEAVE_PERIODS:
        fy, fx = n // period, width // period
        for name, (dy, dx) in WEAVE_DIRS.items():
            a, b = dy * fy, dx * fx
            around = np.mean([power[(a + i) % n, (b + j) % width] for i in (-3, 3) for j in (-3, 3)])
            out[f"{period}px_{name}"] = float((power[a % n, b % width] + 1e-6) / (around + 1e-6))
    vals = list(out.values())
    return out | {"max": float(max(vals)), "mean": float(np.mean(vals))}


def spectrum_peaks(power, periods=(3, 32), top=3):
    """Peaks of an averaged tile power spectrum [tile, tile] (per pixel): every bin with a period of 3-32 px in any
    direction against its surroundings (wrapped 7x7 minus the 3x3 centre) -> top peaks (ratio, period, direction,
    log10 absolute power) and the absolute power of the 3-8 px band."""
    from scipy.ndimage import uniform_filter

    tile = power.shape[0]
    around = (uniform_filter(power, 7, mode="wrap") * 49 - uniform_filter(power, 3, mode="wrap") * 9) / 40
    ratio = (power + 1e-9) / (around + 1e-9)
    f = np.fft.fftfreq(tile)
    fy, fx = np.meshgrid(f, f, indexing="ij")
    radius = np.hypot(fy, fx)
    period = 1 / np.maximum(radius, 1e-9)
    half = (fy > 0) | ((fy == 0) & (fx > 0))
    valid = half & (radius > 0) & (period >= periods[0]) & (period <= periods[1])
    order = np.argsort(np.where(valid, ratio, -1).ravel())[::-1][:top]
    peaks = [dict(ratio=float(ratio.flat[i]), period_px=float(period.flat[i]),
                  direction_deg=float(np.degrees(np.arctan2(fy.flat[i], fx.flat[i]))),
                  log10_power=float(np.log10(power.flat[i] + 1e-9))) for i in order]
    band = valid & (period <= 8)
    return dict(peaks=peaks, max_ratio=peaks[0]["ratio"], log10_power_3_8px=float(np.log10(power[band].mean() + 1e-9)))


def tile_origins(size, tile):
    starts = list(range(0, size - tile + 1, tile))
    return starts if starts[-1] + tile == size else starts + [size - tile]


def tile_power(y, tile):
    """Hann-windowed, DC-free power spectra of all tiles covering [F, H, W] -> ([F, ty, tx, tile, tile], rows, cols)."""
    rows, cols = tile_origins(y.shape[1], tile), tile_origins(y.shape[2], tile)
    win = np.hanning(tile)[:, None] * np.hanning(tile)[None]
    t = np.stack([np.stack([y[:, r:r + tile, c:c + tile] for c in cols], 1) for r in rows], 1)
    t = t - t.mean((-2, -1), keepdims=True)
    return np.abs(np.fft.fft2(t * win)) ** 2 / tile ** 2, rows, cols


def peak_search(frames, tile=128, periods=(3, 32), top=3):
    """Whole-frame diagnostic: tiles covering the frame (every second frame), spectra averaged, spectrum_peaks."""
    y = frames[::2].astype(np.float32) @ LUMA
    power, _, _ = tile_power(y, tile)
    return spectrum_peaks(power.mean((0, 1, 2)), periods, top)


def region_peaks(frames, cover, ego, tile=128, periods=(3, 32), top=3):
    """The weave search with the region rule (the same rule as the texture loss): tiles touching our car (`ego`
    [H, W]) are not eligible; the others are split per frame into covered (covered fraction >= 0.5) and hole tiles,
    and each group's spectra are averaged and searched (spectrum_peaks). Every second frame. Returns per group the
    peaks and the eligible tile count."""
    y = frames[::2].astype(np.float32) @ LUMA
    c = cover[::2]
    power, rows, cols = tile_power(y, tile)
    ok = np.array([[not ego[r:r + tile, q:q + tile].any() for q in cols] for r in rows])
    frac = np.stack([np.stack([c[:, r:r + tile, q:q + tile].mean((1, 2)) for q in cols], 1) for r in rows], 1)
    out = {}
    for name, group in (("covered", ok[None] & (frac >= .5)), ("hole", ok[None] & (frac < .5))):
        n = int(group.sum())
        out[name] = (spectrum_peaks(power[group].mean(0), periods, top) | {"tiles": n}) if n else {"tiles": 0}
    return out


def grid_score(frames):
    """Back-compatible single number: the worst weave peak (see weave_scores)."""
    return weave_scores(frames)["max"]


def colour_flicker(frames, mask):
    cb, cr = chroma(frames)
    means = np.array([(cb[i][mask[i]].mean(), cr[i][mask[i]].mean()) for i in range(len(frames)) if mask[i].any()])
    return float(np.abs(np.diff(means, axis=0)).sum(1).mean()) if len(means) > 1 else None


def regions(cover, ego):
    """covered / hole pixel masks [T, H, W], 3 px away from their boundary and from our car."""
    free = ~ego[None]
    return {"covered": erode(cover & free, 3), "hole": erode(~cover & free, 3), "all": np.broadcast_to(free, cover.shape)}


def measure(frames, teacher, cover, ego, ticks):
    """Metrics of frames (and of the teacher on its own) on the given ticks."""
    f, t, c = frames[ticks], teacher[ticks], cover[ticks]
    out = {}
    for name, m in regions(c, ego).items():
        out[name] = dict(student=colour_stats(f, m), teacher=colour_stats(t, m))
        if name != "all":
            out[name]["edges"] = edge_stats(f, t, m)
    allm = regions(c, ego)["all"]
    out["colour_flicker"] = dict(student=colour_flicker(f, allm), teacher=colour_flicker(t, allm))
    out["grid"] = dict(student=grid_score(f), teacher=grid_score(t))
    out["weave"] = dict(student=weave_scores(f), teacher=weave_scores(t))
    out["peaks"] = dict(student=peak_search(f), teacher=peak_search(t))              # whole frame: diagnostic only
    out["region_peaks"] = dict(student=region_peaks(f, c, ego), teacher=region_peaks(t, c, ego))
    return out


def summarise(cases):
    """Mean over drives of student / teacher ratios and the edge numbers, per region."""
    out = {}
    for region in ("covered", "hole", "all"):
        rows = [c[region] for c in cases if c[region]["student"] and c[region]["teacher"]]
        if not rows:
            continue
        stats = {}
        for key in ("hf", "saturation", "chroma", "colourfulness", "luminance", "luminance_std"):
            stats[key] = dict(student=float(np.mean([r["student"][key] for r in rows])),
                              teacher=float(np.mean([r["teacher"][key] for r in rows])))
            stats[key]["ratio"] = stats[key]["student"] / max(stats[key]["teacher"], 1e-6)
        edges = [r["edges"] for r in rows if r.get("edges")]
        for key in ("edge_contrast", "edge_agree", "edge_width_student", "edge_width_teacher"):
            vals = [e[key] for e in edges if e[key] is not None]
            if vals:
                stats[key] = float(np.mean(vals))
        out[region] = stats
    for region in ("covered", "hole"):
        rows = [c["region_peaks"] for c in cases if "region_peaks" in c
                and c["region_peaks"]["student"][region].get("tiles") and c["region_peaks"]["teacher"][region].get("tiles")]
        if rows:
            out[f"region_peaks_{region}"] = {
                who: dict(max_ratio=float(np.mean([r[who][region]["max_ratio"] for r in rows])),
                          log10_power_3_8px=float(np.mean([r[who][region]["log10_power_3_8px"] for r in rows])),
                          tiles=int(sum(r[who][region]["tiles"] for r in rows)))
                for who in ("student", "teacher")} | {"drives": len(rows)}
    for key in ("weave", "peaks"):
        rows = [c[key] for c in cases if key in c]
        if rows and key == "weave":
            out["weave"] = {who: {k: float(np.mean([r[who][k] for r in rows])) for k in rows[0][who]}
                            for who in ("student", "teacher")}
        elif rows:
            out["peaks"] = {who: dict(max_ratio=float(np.mean([r[who]["max_ratio"] for r in rows])),
                                      log10_power_3_8px=float(np.mean([r[who]["log10_power_3_8px"] for r in rows])))
                            for who in ("student", "teacher")}
    grid = [c["grid"] for c in cases if "grid" in c]
    if grid:
        out["grid"] = {k: float(np.mean([g[k] for g in grid])) for k in ("student", "teacher")}
    flick = [c["colour_flicker"] for c in cases if c["colour_flicker"]["student"] is not None]
    if flick:
        out["colour_flicker"] = dict(student=float(np.mean([f["student"] for f in flick])),
                                     teacher=float(np.mean([f["teacher"] for f in flick])))
    return out


def run(a):
    import signal

    import torch

    import live_distill as LD
    import live_distill2_eval as HE
    import live_distill2_common as C2

    D, CF, CFT, L, E = LD.D, LD.CF, LD.CFT, LD.L, LD.E
    signal.signal(signal.SIGUSR1, L.request_stop)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    partial = out / "partial.json"
    report = json.loads(partial.read_text()) if partial.is_file() else dict(cases={}, t000={})
    path = a.ckpt_root / f"checkpoint-{a.step:05d}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["step"] != a.step or saved["identity"] != json.loads((a.ckpt_root / "training_identity.json").read_text()):
        raise ValueError(f"{path}: checkpoint identity differs")
    report |= dict(checkpoint=str(path), checkpoint_sha256=L.sha256_file(path), step=a.step)
    live = D.build_live(out)
    CFT.restore_lora(live.model, saved["lora"])
    if a.later:
        # Inference-only schedule change for planes after the first (deployed default: steps 1000, 500).
        live.later = CF.warp(a.later)
        report["later_steps"], report["later_timesteps"] = list(a.later), live.later
    del saved
    sprite = E.load_sprite()
    ego = sprite["alpha"] > 0
    save = set(a.save)

    def done(key, value):
        report["cases"][key] = value
        L.atomic_json(report, partial)
        print("SHARP", key, json.dumps({r: value[r]["edges"] for r in ("covered", "hole")}), flush=True)

    # Held-out drives, seed 0 (teacher = joined CausVid decoded with the full Wan VAE).
    held = HE.load_drives(sprite, E)
    latents = HE.teacher_latents(held)
    causvid = HE.teacher_rgb(held, latents, L)
    for scene, drive in held.items():
        key = f"heldout/{scene}:0"
        if key in report["cases"] and not (f"{scene}:0" in save and not (out / f"frames-{scene}-s0.npz").is_file()):
            continue
        rgb, cov = drive["variants"][True]
        frames = D.rollout(live, rgb, cov, 0)[0]
        late = np.arange(len(frames))[len(frames) * 2 // 3:]
        raw_cov = drive["variants"][False][1]
        done(key, measure(frames, causvid[scene], raw_cov, ego, late) | dict(
            t000=dict(mae=float(np.abs(frames[0].astype(np.float32) - causvid[scene][0]).mean()),
                      hf_student=float(np.abs(laplacian(lum(frames[:1]))).mean()),
                      hf_teacher=float(np.abs(laplacian(lum(causvid[scene][:1]))).mean()))))
        if f"{scene}:0" in save:
            np.savez_compressed(out / f"frames-{scene}-s0.npz", rgb=frames)
    # scene-0234 / scene-0043, both seeds (teacher = the published CausVid render of that seed).
    for scene in CF.SCENES:
        drive = E.drive_inputs(scene, sprite)
        rgb, cov = drive["variants"][True]
        sel = drive["selected"]
        idx = np.flatnonzero(sel)
        late = idx[len(idx) * 2 // 3:]
        for seed in CF.BIDIR_ARMS:
            key = f"{scene}:{seed}"
            if key in report["cases"] and not (key in save and not (out / f"frames-{scene}-s{seed}.npz").is_file()):
                continue
            base, ref = D.baselines(scene, seed, drive)
            frames = D.rollout(live, rgb, cov, seed)[0]
            raw_cov = drive["variants"][False][1]
            done(key, measure(frames, ref, raw_cov, ego, late) | dict(update0=measure(base, ref, raw_cov, ego, late)))
            if key in save:
                np.savez_compressed(out / f"frames-{scene}-s{seed}.npz", rgb=frames)
                if not (out / f"causvid-{scene}-s{seed}.npz").is_file():
                    np.savez_compressed(out / f"causvid-{scene}-s{seed}.npz", rgb=ref)
    # t000 check: the same teacher latent through the streaming decoder vs the full decode (first held-out drives).
    for scene in list(held)[:3]:
        if scene in report["t000"]:
            continue
        live.reset()
        stream = []
        with torch.no_grad():
            for k in range(latents[scene].shape[2]):
                stream.append(CF.to_uint8(live.vs.decode(latents[scene][:, :, k:k + 1].to(live.device, live.dtype))))
        live.reset()
        stream = np.concatenate(stream)[:len(causvid[scene])]
        per_tick = np.abs(stream.astype(np.float32) - causvid[scene]).mean((1, 2, 3))
        report["t000"][scene] = dict(stream_vs_full_mae_first9=per_tick[:9].round(2).tolist(),
                                     stream_vs_full_mae_rest=float(per_tick[9:].mean()),
                                     hf_stream_t0=float(np.abs(laplacian(lum(stream[:1]))).mean()),
                                     hf_full_t0=float(np.abs(laplacian(lum(causvid[scene][:1]))).mean()))
        if scene == list(held)[0]:
            np.savez_compressed(out / f"t000-{scene}.npz", stream=stream[:9], full=causvid[scene][:9])
        L.atomic_json(report, partial)
        print("T000", scene, json.dumps(report["t000"][scene]), flush=True)
    cases = report["cases"]
    report["summary"] = dict(
        heldout=summarise([v for k, v in cases.items() if k.startswith("heldout/")]),
        std=summarise([v for k, v in cases.items() if not k.startswith("heldout/")]),
        std_update0=summarise([v["update0"] for k, v in cases.items() if not k.startswith("heldout/")]),
        heldout_t000=dict(mae=float(np.mean([v["t000"]["mae"] for k, v in cases.items() if k.startswith("heldout/")])),
                          hf_student=float(np.mean([v["t000"]["hf_student"] for k, v in cases.items() if k.startswith("heldout/")])),
                          hf_teacher=float(np.mean([v["t000"]["hf_teacher"] for k, v in cases.items() if k.startswith("heldout/")]))))
    L.atomic_json(report, out / "sharp.json")
    partial.unlink(missing_ok=True)
    print("SHARP_SUMMARY", json.dumps(report["summary"]), flush=True)


def self_test():
    rng = np.random.default_rng(0)
    h, w = 64, 96
    x = np.arange(w)[None, None, :, None]
    step = np.where(x >= 48, 200, 40).astype(np.float32)
    sharp = np.broadcast_to(step, (2, h, w, 3)).copy()
    k = np.exp(-.5 * (np.arange(-6, 7) / 2.5) ** 2)
    k /= k.sum()
    blur = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 6, mode="edge"), k, "valid"), 2, sharp)
    sharp, blur = sharp.astype(np.uint8), blur.round().astype(np.uint8)
    mask = np.ones((2, h, w), bool)
    e_same, e_blur = edge_stats(sharp, sharp, mask), edge_stats(blur, sharp, mask)
    assert abs(e_same["edge_contrast"] - 1) < 1e-6 and e_same["edge_agree"] == 1
    assert e_blur["edge_width_student"] > 2 * e_same["edge_width_student"], (e_blur, e_same)
    flipped = sharp[:, :, ::-1].copy()
    assert edge_stats(flipped, sharp, mask)["edge_agree"] == 0
    noisy = np.clip(sharp + rng.normal(0, 20, sharp.shape), 0, 255).astype(np.uint8)
    assert colour_stats(noisy, mask)["hf"] > 3 * colour_stats(sharp, mask)["hf"]
    grey = np.full((2, h, w, 3), 120, np.uint8)
    red = grey.copy()
    red[..., 0] = 200
    assert colour_stats(grey, mask)["saturation"] == 0 and colour_stats(red, mask)["saturation"] > .3
    assert colour_stats(red, mask)["chroma"] > colour_stats(grey, mask)["chroma"]
    cover = np.zeros((2, h, w), bool)
    cover[:, :, :40] = True
    r = regions(cover, np.zeros((h, w), bool))
    assert r["covered"][:, :, :37].all() and not r["covered"][:, :, 37:].any() and not r["hole"][:, :, :43].any()
    stripes = np.full((2, 480, 832, 3), 100, np.uint8)
    stripes[:, :, ::8] = 140
    assert grid_score(stripes) > 10 * max(grid_score(noisy.repeat(8, 1).repeat(9, 2)[:, :480, :832]), 1e-3) or \
        grid_score(stripes) > 50
    yy, xx = np.mgrid[:480, :832]
    rng2 = np.random.default_rng(1)
    base = np.clip(100 + rng2.normal(0, 12, (2, 480, 832)), 0, 255)
    diag = np.clip(base + 15 * np.cos(2 * np.pi * (yy + xx) / 16)[None], 0, 255).astype(np.uint8)[..., None].repeat(3, -1)
    plain = base.astype(np.uint8)[..., None].repeat(3, -1)
    w_d, w_p = weave_scores(diag), weave_scores(plain)
    assert w_d["16px_D1"] > 20 and w_d["16px_D1"] == w_d["max"] and w_p["max"] < 5, (w_d, w_p)
    diag10 = np.clip(base + 15 * np.cos(2 * np.pi * (yy + xx) / 10)[None], 0, 255).astype(np.uint8)[..., None].repeat(3, -1)
    p10, pp = peak_search(diag10), peak_search(plain)
    assert p10["max_ratio"] > 20 and abs(p10["peaks"][0]["period_px"] - 10 / np.sqrt(2)) < 1 and pp["max_ratio"] < 4, \
        (p10["peaks"][0], pp["peaks"][0])
    # Region rule: a strong repeat confined to tiles touching our car must not win the covered or hole search.
    ego_mask = np.zeros((480, 832), bool)
    ego_mask[380:480, 300:520] = True
    confined = plain.astype(np.float32).copy()
    region = np.zeros((480, 832), bool)
    region[352:480, 256:640] = True                      # exactly the tiles that touch ego_mask
    confined[:, region] += (40 * np.cos(2 * np.pi * (yy + xx) / 10))[region][None, :, None]
    confined = np.clip(confined, 0, 255).astype(np.uint8)
    cover_all = np.ones((2, 480, 832), bool)
    rp = region_peaks(confined, cover_all, ego_mask)
    assert rp["covered"]["max_ratio"] < 4 and rp["hole"] == {"tiles": 0}, rp["covered"]["peaks"][0]
    assert peak_search(confined)["max_ratio"] > 4                       # the whole-frame diagnostic sees it
    rp10 = region_peaks(diag10, cover_all, ego_mask)
    assert rp10["covered"]["max_ratio"] > 20 and rp10["covered"]["tiles"] == len(diag10[::2]) * (4 * 7 - 6)
    half_cover = cover_all.copy()
    half_cover[:, :, 416:] = False
    rp_h = region_peaks(diag10, half_cover, ego_mask)
    assert rp_h["covered"]["tiles"] + rp_h["hole"]["tiles"] == rp10["covered"]["tiles"] and rp_h["hole"]["tiles"] > 0
    flat = np.full((2, 480, 832, 3), 90, np.uint8)
    assert np.isfinite(weave_scores(flat)["max"]) and np.isfinite(peak_search(flat)["max_ratio"])
    print("SELFTEST PASS edges (contrast, width, sign), hf, colour, regions", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "self-test"))
    p.add_argument("--ckpt-root", type=Path)
    p.add_argument("--step", type=int)
    p.add_argument("--out", type=Path)
    p.add_argument("--save", nargs="*", default=["scene-0234:0", "scene-0043:0", "scene-0016:0", "scene-0104:0"],
                   help="scene:seed whose student frames are saved")
    p.add_argument("--later", nargs="+", type=int, help="denoising steps for planes after the first (default: as trained)")
    a = p.parse_args()
    if a.action == "self-test":
        self_test()
    else:
        run(a)


if __name__ == "__main__":
    main()
