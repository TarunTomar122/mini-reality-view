"""Distill current-control layout from CausVid into the causal CF++ VACE adapter."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
from time import perf_counter, sleep

import numpy as np
import torch
import torch.nn.functional as F

import live_roll as R

D, CF, CFT, CFT2, L = R.D, R.CF, R.CFT, R.CFT2, R.L
E = D.E
ROOT = CF.RUN / "live_distill/832x480"
BANK = ROOT / "bank"
CHASE = ROOT / "chase"
AUDIT = R.ROOT / "data_audit.json"
POOL = 4
MISMATCH_FRACTION = .25
PHOTO_FRACTION = .20
# Next-run options (all off = the pilot's exact recipe). Set from the command line in main().
DEFAULTS = dict(shadow_weight=0.0, shadow_px=16, shadow_down=48, fine_pool=0, fine_weight=0.0, fine_edge_gain=0.0, onpolicy=False,
                max_chase=0, min_chase=4, min_photo=2, init="", full_weight=0.0, chroma_weight=0.0, rough_weight=0.0, spec_weight=0.0, texture_weight=0.0,
                wan_viewer_probe="")
OPTS = dict(DEFAULTS)
# Sharpness arms (live-sharp): terms graded only on the deployed final denoising step. Filled in train().
SHARP = dict(tae=None, ego=None)
TAE = ("hf/tae/taew2_1_github.pth", "taew2_1", "d26151e76cdc2c9424bef988de874b33d9a53f30ef3060cd556c429c469c797e")
CHROMA_GRID = (6, 8)        # blocks per axis for the decoded chroma statistics (80 x 104 px at 832 x 480)
SHADOW_THRESHOLD = .02
SHADOW_GATE = 15.0          # the strip under our car must be this many levels darker than the road below it
SHADOW_STRIP, SHADOW_ROAD = (0, 24), (40, 80)   # px below the sprite's lowest pixel (road clipped to the frame)


def active_options():
    """Options that differ from the pilot; recorded in the training identity only when non-empty."""
    return {k: v for k, v in OPTS.items() if v != DEFAULTS[k]}


def audited():
    audit = json.loads(AUDIT.read_text())
    if audit["status"] != "pass":
        raise ValueError("continuous training data did not pass its audit")
    return {r["scene"]: r for r in audit["inspected"]}, {r["scene"] for r in audit["training_sequences"]}


def controls(domain, row, photos=False):
    if domain == "photo":
        rgb, cov, photo, trust = R.source_arrays(row["clips"], include_photo=photos)
        return rgb, cov, photo, trust
    path = CHASE / f"{row['scene']}.npz"
    with np.load(path, allow_pickle=False) as clip:
        meta = json.loads(str(clip["meta"]))
        if meta["scene"] != row["scene"] or meta["row"] != row["clips"] or meta["wh"] != list(CF.WH):
            raise ValueError(f"chase controls differ from the audit: {path}")
        rgb, cov = E.ego_control(clip["rgb"], clip["coverage"], E.load_sprite())
    return rgb, cov, None, None


@torch.no_grad()
def bank():
    from train_vace_sim import load_codec
    from vace_aligned import encode_context

    rows, photo_scenes = audited()
    BANK.mkdir(parents=True, exist_ok=True)
    device, dtype = CFT.DEVICE, CFT.DTYPE
    L.check_env()
    model, warm_sha = L.load_vace_with_lora(device, dtype, step=3000)
    vae = load_codec(device, dtype, disable_mmap=True)
    state, _ = L.load_causvid(L.causvid_path(), CF.BIDIR.parent)
    converted = L.convert_wan_state(state)
    before = L.vace_fingerprint(model)
    L.check_swap_names(L.base_parameters(model), converted)
    L.swap_backbone(model, converted)
    del state, converted
    if L.vace_fingerprint(model) != before:
        raise RuntimeError("CausVid swap changed the teacher VACE branch")
    text = torch.zeros((1, 1, model.config.text_dim), device=device, dtype=dtype)
    noises, nsha = E.load_noises()
    ident = dict(warm_sha=warm_sha, causvid_sha=L.CAUSVID_SHA256, noise_sha=nsha[0], teacher_steps=list(L.CAUSVID_TIMESTEPS),
                 dtype=str(dtype), scale=E.SCALE, audit=L.sha256_file(AUDIT), sprite=L.sha256_file(E.SPRITE),
                 code=E.code_hashes())
    ordered = sorted(rows, key=lambda scene: (-rows[scene]["dense"], scene))
    idle_since = perf_counter()
    while not L.STOP:
        waiting = []
        for scene in ordered:
            if (ROOT / "chase" / f"{scene}.npz").is_file():
                waiting.append(("chase", scene))
            if scene in photo_scenes:
                waiting.append(("photo", scene))
        work = [(domain, scene) for domain, scene in waiting if not (BANK / f"{domain}-{scene}.pt").is_file()]
        if not work:
            if (ROOT / "chase_done.json").is_file():
                L.atomic_json(dict(identity=ident, count=len(waiting)), ROOT / "bank_done.json")
                return
            if perf_counter() - idle_since > 20 * 60:
                raise RuntimeError("teacher bank has waited 20 minutes for new chase controls")
            sleep(15)
            continue
        domain, scene = work[0]
        started = perf_counter()
        rgb, cov, _, _ = controls(domain, rows[scene])
        ctx = [encode_context(vae, *clip) for clip in E.joined_inputs(rgb, cov)]
        z = E.causvid_joined(model, ctx, text, noises[0], E.SCALE, 0)
        if z is None:
            break
        if z.shape != (1, 16, R.PLANES, CF.WH[1] // 8, CF.WH[0] // 8) or not torch.isfinite(z).all():
            raise RuntimeError(f"{scene}: invalid stitched teacher latent")
        path = BANK / f"{domain}-{scene}.pt"
        L.atomic_torch_save(dict(domain=domain, scene=scene, clips=rows[scene]["clips"], z=z.cpu(), identity=ident), path)
        print(f"TEACHER_READY {domain} {scene} {perf_counter()-started:.1f}s", flush=True)
        idle_since = perf_counter()
    raise SystemExit(75)


def pooled_layout_loss(x0, teacher, covered):
    """Compare low spatial frequencies over visible content at the teacher's own latent stride."""
    wt = covered[:, :, 0].float()
    errors = (x0 - teacher.float())[:, :, 0]
    counts = F.avg_pool2d(wt, POOL, stride=POOL)
    residual = F.avg_pool2d(errors * wt, POOL, stride=POOL) / counts.clamp_min(1e-6)
    return (residual.square() * counts).sum() / (counts.sum().clamp_min(1e-6) * errors.shape[1])


def shadow_regions(sprite):
    """Pixel masks (strip, road) for the contact-shadow check: rows 0-24 px under the sprite's lowest pixel and the
    road 40-80 px under it (clipped to the frame, at least 8 rows), both over the sprite's column span."""
    alpha = sprite["alpha"] > 0
    rows, cols = np.flatnonzero(alpha.any(1)), np.flatnonzero(alpha.any(0))
    h, w = alpha.shape
    bottom, left, right = rows[-1], cols[0], cols[-1] + 1
    strip, road = np.zeros((h, w), bool), np.zeros((h, w), bool)
    strip[bottom + 1 + SHADOW_STRIP[0]:bottom + 1 + SHADOW_STRIP[1], left:right] = True
    top = min(bottom + 1 + SHADOW_ROAD[0], h - 8)
    road[top:bottom + 1 + SHADOW_ROAD[1], left:right] = True
    road &= ~alpha
    strip &= ~alpha & ~road
    return strip, road


def shadow_contrast(frames, sprite, ticks=None):
    """Mean luminance of the road below minus the strip under the car, per frame -> (mean, per-frame list)."""
    strip, road = shadow_regions(sprite)
    frames = frames if ticks is None else frames[ticks]
    lum = frames.astype(np.float32) @ np.array([.2126, .7152, .0722], np.float32)
    values = lum[:, road].mean(1) - lum[:, strip].mean(1)
    return float(values.mean()), values.tolist()


def shadow_crops(path, sprite, panels, ticks, title, names=None):
    """Crop sheet of the area around and under our car: one row per tick, one column per panel. `names` labels the
    rows (default: the tick)."""
    alpha = sprite["alpha"] > 0
    rows, cols = np.flatnonzero(alpha.any(1)), np.flatnonzero(alpha.any(0))
    h, w = alpha.shape
    y0, x0, x1 = max(rows[0] - 16, 0), max(cols[0] - 48, 0), min(cols[-1] + 49, w)
    names = names or [f"t{t:03d}" for t in ticks]
    tiles = [L.tile(np.ascontiguousarray(frames[t, y0:, x0:x1]), f"{name} | {label}") for t, name in zip(ticks, names)
             for label, frames in panels]
    L.grid(tiles, len(panels), title).save(path)


def shadow_hook(root, scene, seed, selected, layers):
    """live_roll.evaluate hook: contact-shadow contrast for every layer and a crop sheet at four late ticks."""
    sprite = E.load_sprite()
    ix = np.flatnonzero(selected)
    late = ix[len(ix) * 2 // 3:]
    out = {label: shadow_contrast(frames, sprite, late)[0] for label, frames in layers}
    shadow_crops(root / f"shadow-{scene}-seed{seed}.png", sprite, layers, late[np.linspace(0, len(late) - 1, 4, dtype=int)],
                 f"{scene} seed {seed} | contact shadow (road below minus strip under car): "
                 + ", ".join(f"{k} {v:.1f}" for k, v in out.items()))
    return {"shadow_contrast": out, "shadow_gate": SHADOW_GATE}


def weighted_layout_loss(x0, teacher, covered, pool, edge_gain=0.0):
    """pooled_layout_loss at a finer pool, optionally weighting cells by the teacher latent's edge strength.

    pool=1 is a per-latent-cell error, so small objects and displaced edges can no longer cancel inside a 4x4 pool."""
    wt = covered[:, :, 0].float()
    target = teacher.float()[:, :, 0]
    if edge_gain:
        gx = (target[..., :, 1:] - target[..., :, :-1]).abs().mean(1, keepdim=True)
        gy = (target[..., 1:, :] - target[..., :-1, :]).abs().mean(1, keepdim=True)
        edge = F.pad(gx, (0, 1)) + F.pad(gy, (0, 0, 0, 1))
        edge = edge / edge.mean().clamp_min(1e-6)
        wt = wt * (1 + edge_gain * edge.clamp(max=4))
    errors = x0[:, :, 0] - target
    counts = F.avg_pool2d(wt, pool, stride=pool)
    residual = F.avg_pool2d(errors * wt, pool, stride=pool) / counts.clamp_min(1e-6)
    return (residual.square() * counts).sum() / (counts.sum().clamp_min(1e-6) * errors.shape[1])


def band_loss(x0, teacher, band):
    """Per-latent-cell match to the teacher inside the ego-shadow band (holes included: CausVid draws the shadow)."""
    wt = band[:, :, 0].float()
    err = (x0[:, :, 0] - teacher.float()[:, :, 0]).square().mean(1, keepdim=True)
    return (err * wt).sum() / wt.sum().clamp_min(1e-6)


def tae_decode(tae, z):
    """Differentiable taew2_1 decode of one normalised Wan latent frame [1, 16, 1, h, w] -> RGB [4, 3, H, W] in [0, 1].
    The decoder's frame memories start at zero (as at a stream start); student and teacher are decoded the same way."""
    import taehv

    x = z[0, :, 0][None].to(next(tae.parameters()).dtype)
    for block in tae.decoder:
        x = block(x, torch.zeros_like(x)) if isinstance(block, (taehv.MemBlock, taehv.SuperMemBlock)) else block(x)
    return x.float().clamp(0, 1)


def tae_step(tae, z, memory, first):
    """One plane of the taew2_1 decoder as the deployed stream decodes it (live_fast.ChunkTAE / taehv sequential):
    every MemBlock sees the preceding subframe of the same plane and, for the plane's first subframe, the last
    subframe of the previous plane (`memory`, detached); the first `frames_to_trim` frames are trimmed only at the
    stream start. z [1, 16, 1, h, w] -> (RGB [F, 3, H, W] in [0, 1], new memory). Gradient flows only through z."""
    import taehv

    x = z[0, :, 0][None].to(next(tae.parameters()).dtype)
    new = {}
    for i, block in enumerate(tae.decoder):
        if isinstance(block, (taehv.MemBlock, taehv.SuperMemBlock)):
            prev = memory.get(i)
            past = torch.cat([torch.zeros_like(x[:1]) if prev is None else prev.to(x), x[:-1]], 0)
            new[i] = x[-1:].detach().clone()      # a clone: a view would keep the whole plane's activations alive
            x = block(x, past)
        else:
            x = block(x)
    if first:
        x = x[tae.frames_to_trim:]
    return x.float().clamp(0, 1), new


def chroma_stats(rgb, weight, grid=CHROMA_GRID):
    """Per block of a grid: weighted mean Cb, mean Cr and mean chroma magnitude of RGB [F, 3, H, W] in [0, 1];
    weight [F or 1, 1, H, W]. Returns (stats [3, gh, gw], block weight [gh, gw])."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = .299 * r + .587 * g + .114 * b
    cb, cr = (b - y) * .564, (r - y) * .713
    mag = (cb.square() + cr.square() + 1e-6).sqrt()
    h, w = rgb.shape[-2:]
    kh, kw = h // grid[0], w // grid[1]
    wt = weight.expand(rgb.shape[0], 1, h, w)
    pool = lambda x: F.avg_pool2d(x, (kh, kw), stride=(kh, kw)).mean(0)[0]
    mass = pool(wt)
    stats = torch.stack([pool(x * wt) / mass.clamp_min(1e-6) for x in (cb, cr, mag)])
    return stats, mass


def chroma_loss(tae, x0, teacher, covered, photo_mask, ego):
    """Weak colour term: block chroma statistics of the decoded student vs the decoded teacher, separately on covered
    pixels and on holes (latent-cell coverage fraction upsampled), excluding our car and trusted-photo cells.
    Statistics only, so no pixel alignment is asked for; neutral (grey) teacher blocks stay neutral."""
    with torch.no_grad():
        target = tae_decode(tae, teacher.float())
    student = tae_decode(tae, x0)
    up = lambda m: F.interpolate(m[:, :, 0].float(), scale_factor=8, mode="nearest")
    keep = 1 - up(photo_mask)
    if ego is not None:
        keep = keep * (1 - ego)
    cov = up(covered)
    total, parts = 0, {}
    for name, region in (("covered", cov * keep), ("hole", (1 - cov) * keep)):
        s, mass = chroma_stats(student, region)
        with torch.no_grad():
            t, _ = chroma_stats(target, region)
        valid = (mass > .05).float()
        err = ((s - t).abs() * valid).sum() / (3 * valid.sum()).clamp_min(1)
        parts[name] = err.detach().item()
        total = total + err
    return total, parts


def rough_loss(x0, teacher, wt, pool=4):
    """Latent-grid grain: per 4x4 block of latent cells, the RMS of cell-to-cell differences (both axes, all channels)
    of the student vs the teacher. The decoder turns excess per-cell variation into a regular 8 px / 4 px dither; this
    asks only for the teacher's roughness level per block (no pixel alignment, so no pull to the mean) and penalises
    too little roughness as much as too much, so blur does not pay. wt [1, 1, 1, h, w] weights the cells."""
    def energy(x):
        x = x[:, :, 0].float()
        dx = F.pad((x[..., :, 1:] - x[..., :, :-1]).square().mean(1, keepdim=True), (0, 1))
        dy = F.pad((x[..., 1:, :] - x[..., :-1, :]).square().mean(1, keepdim=True), (0, 0, 0, 1))
        return dx + dy
    w = wt[:, :, 0].float()
    mass = F.avg_pool2d(w, pool, stride=pool)
    blk = lambda e: (F.avg_pool2d(e * w, pool, stride=pool) / mass.clamp_min(1e-6) + 1e-6).sqrt()
    with torch.no_grad():
        target = blk(energy(teacher))
    err = (blk(energy(x0)) - target).abs()
    return (err * mass).sum() / mass.sum().clamp_min(1e-6)


def spec_loss(x0, teacher, wt, block=8, eps=.05):
    """Latent texture spectrum: per block of 8x8 latent cells (64 px), the log magnitude of the block's 2-D spectrum
    (DC removed, averaged over channels) vs the teacher's, at every frequency. Shift-tolerant inside a block (no
    pixel alignment), and unlike a single roughness number it cannot be met with a regular lattice: a 16 px or 8 px
    pattern raises one frequency far above the teacher's. wt [1, 1, 1, h, w] weights the cells."""
    h, w = x0.shape[-2] // block * block, x0.shape[-1] // block * block

    def spectrum(x):
        x = x[:, :, 0, :h, :w].float()
        x = x.reshape(x.shape[0], x.shape[1], h // block, block, w // block, block).permute(0, 1, 2, 4, 3, 5)
        x = x - x.mean((-2, -1), keepdim=True)
        return (torch.fft.rfft2(x).abs().mean(1) + eps).log()          # [1, by, bx, block, block // 2 + 1]
    with torch.no_grad():
        target = spectrum(teacher)
    err = (spectrum(x0) - target).square().mean((-2, -1))     # squared: a few lattice peaks are not averaged away
    mass = wt[:, 0, 0, :h, :w].float().reshape(-1, h // block, block, w // block, block).mean((2, 4))
    return (err * mass).sum() / mass.sum().clamp_min(1e-6)


TEXTURE_BLOCK = 64
TEXTURE_PERIODS = (4, 8, 16)     # px: the repeats of the live model's weave (8 = one latent cell)
TEXTURE_BANDS = ((1 / 16, 1 / 8), (1 / 8, 1 / 4), (1 / 4, .75))   # cycles/px: absolute high-frequency guards


def texture_starts(size, block=TEXTURE_BLOCK):
    """Tile origins covering the whole axis (the last tile is moved in to end at the border: 480 rows -> 8 tiles)."""
    starts = list(range(0, size - block + 1, block))
    return starts if starts[-1] + block == size else starts + [size - block]


def texture_bins(block=TEXTURE_BLOCK):
    """Full-fft2 indices (row, col) of the 4/8/16 px repeats: horizontal, vertical and both diagonals."""
    bins = []
    for period in TEXTURE_PERIODS:
        f = block // period
        bins += [(0, f), (f, 0), (f, f), (f, block - f)]             # H, V, D1, D2
    return bins


def texture_tiles(x, block=TEXTURE_BLOCK):
    """[F, H, W] -> [F, ty, tx, block, block] tiles covering the whole frame (see texture_starts)."""
    rows, cols = texture_starts(x.shape[-2], block), texture_starts(x.shape[-1], block)
    return torch.stack([torch.stack([x[..., r:r + block, c:c + block] for c in cols], -3) for r in rows], -4)


def texture_energy(rgb, block=TEXTURE_BLOCK, eps=1e-3):
    """Decoded texture features per 64 px tile of each frame (tiles cover the whole frame), from the Hann-windowed,
    DC-free luminance (0-255) with a full fft2 -> [F, ty, tx, 28]:
      12 narrow shares: power in the wrapped 3x3 bins around each weave bin / all non-DC power
      12 broad shares:  the same in a wrapped 7x7 neighbourhood (a nearby off-bin repeat, e.g. 10 px, counts)
      3 absolute band powers (log) at 1/16-1/8, 1/8-1/4, 1/4+ cycles/px, and 1 edge energy (log mean |gradient|):
        adding off-bin or broadband energy to match the shares changes these.
    Shares are returned as log(share + 1e-4); everything is finite on a flat tile."""
    y = (.2126 * rgb[:, 0] + .7152 * rgb[:, 1] + .0722 * rgb[:, 2]) * 255
    t = texture_tiles(y, block)
    edge = (t[..., :, 1:] - t[..., :, :-1]).abs().mean((-2, -1)) + (t[..., 1:, :] - t[..., :-1, :]).abs().mean((-2, -1))
    t = t - t.mean((-2, -1), keepdim=True)
    win = torch.hann_window(block, periodic=False, device=y.device)
    power = torch.fft.fft2(t * (win[:, None] * win[None])).abs().square()
    total = power.sum((-2, -1)) - power[..., 0, 0] + eps
    feats = []
    for half in (1, 3):
        for r, c in texture_bins(block):
            rows = [(r + i) % block for i in range(-half, half + 1)]
            cols = [(c + j) % block for j in range(-half, half + 1)]
            feats.append(((power[..., rows, :][..., cols].sum((-2, -1)) / total) + 1e-4).log())
    f = torch.fft.fftfreq(block, device=y.device)
    radius = (f[:, None].square() + f[None].square()).sqrt()
    for lo, hi in TEXTURE_BANDS:
        band = (radius >= lo) & (radius < hi)
        feats.append((power[..., band].mean(-1) / block ** 2 + eps).log())
    feats.append((edge + eps).log())
    return torch.stack(feats, -1)


def texture_groups(excluded, covered):
    """Tile groups (covered, hole) as boolean [F, ty, tx]: a tile touching any excluded pixel is in neither."""
    bad = texture_tiles(excluded.float()).amax((-2, -1)) > 0
    cov = texture_tiles(covered.float()).mean((-2, -1))
    return ~bad & (cov >= .5), ~bad & (cov < .5)


def texture_loss(tae, x0, teacher, memory, first, excluded, covered):
    """Teacher-matched decoded texture. The student's deployed-step estimate and the teacher latent are decoded by
    tae_step with their own detached decoder histories (memory = (student, teacher)); per 64 px tile and frame, the
    squared error of texture_energy features. Tiles touching an excluded pixel (our car, trusted-photo cells) are
    dropped entirely (no masking after the FFT); the rest are split by covered fraction (>= 0.5 covered, else hole)
    and the two groups are averaged separately, then summed. excluded / covered: [F, H, W] in {0, 1}."""
    student_rgb, _ = tae_step(tae, x0, memory[0], first)
    with torch.no_grad():
        teacher_rgb, _ = tae_step(tae, teacher.float(), memory[1], first)
        target = texture_energy(teacher_rgb)
        groups = texture_groups(excluded, covered)
    err = (texture_energy(student_rgb) - target).square().mean(-1)
    total = 0
    for group in groups:
        if group.any():
            total = total + err[group].mean()
    stats = dict(covered_tiles=int(groups[0].sum()), hole_tiles=int(groups[1].sum()), all_tiles=int(err.numel()))
    return (total if torch.is_tensor(total) else err.sum() * 0), stats


def shadow_band(sprite, px, down=0):
    """Latent-cell weights [h/8, w/8] in [0, 1]: the sprite's ground shadow, a px-wide ring around the KEEP car and
    the ground up to `down` px below it (where joined CausVid draws the contact shadow), excluding KEEP pixels
    (those are pasted, not generated)."""
    keep = E.sprite_keep(sprite)
    below = sprite["alpha"] > 0       # the whole sprite: body, tyres, lower bumper, exhaust
    for d in range(1, down + 1):
        below[d:] |= (sprite["alpha"] > 0)[:-d]
    grown = F.max_pool2d(torch.from_numpy(below).float()[None, None], 2 * px + 1, stride=1, padding=px)[0, 0].numpy() > 0
    band = ((sprite["shadow"] > SHADOW_THRESHOLD) | grown) & ~keep
    h, w = band.shape
    return band.reshape(h // 8, 8, w // 8, 8).mean(axis=(1, 3)).astype(np.float32)


@torch.no_grad()
def sample_plane_trace(live, k, ctx, seed):
    """live_drift.sample_plane, also returning the input of every denoising step (the deployed noisy latents)."""
    shape = (1, 16, 1, ctx.shape[-2], ctx.shape[-1])
    x = D.noise(shape, CF.noise_seed(seed, k), live)
    schedule = live.first if k == 0 else live.later
    inputs = []
    for i, t in enumerate(schedule):
        inputs.append(x)
        v = live._forward(x, t, ctx)
        clean = (x.double() - CF.sigma_of(t) * v.double()).to(v.dtype)
        if i + 1 < len(schedule):
            sigma = CF.sigma_of(schedule[i + 1])
            eps = D.noise(shape, CF.renoise_seed(seed, k, i), live)
            x = ((1 - sigma) * clean.float() + sigma * eps.float()).to(v.dtype)
    return clean, inputs


def backward(student, clean, ctx, teacher, covered, photo_mask, t, generator, band=None, deployed=None, final=False,
             ego=None, decoder=None, wan=None):
    if band is None and deployed is None and not OPTS["fine_weight"] and not final:
        return pilot_backward(student, clean, ctx, teacher, covered, photo_mask, t, generator)
    epsilon = torch.randn(teacher.shape, generator=generator).to(student.device)   # keeps the noise stream aligned
    sigma = CF.sigma_of(t)
    if deployed is None:
        noisy = torch.lerp(clean.float(), epsilon, sigma).to(student.dtype)
    else:
        # On-policy: the exact latent deployment feeds this step (the student's own re-noised first estimate).
        noisy = deployed.to(student.device, student.dtype)
    with student.cv.differentiable_step(**student.forward_kwargs(noisy, t, ctx)) as pred:
        x0 = noisy.float() - sigma * pred.float()
        visible = covered * ~photo_mask
        layout = pooled_layout_loss(x0, teacher, visible)
        fraction = photo_mask.float().mean().item()
        photo = None
        if fraction:
            # The velocity that lands this step on the trusted photo; equals epsilon - clean off-policy.
            target = epsilon - clean.float() if deployed is None else (noisy.float() - clean.float()) / sigma
            photo = (pred.float() - target).square().masked_select(photo_mask.expand_as(pred)).mean()
        loss = layout if photo is None else layout + .20 * photo
        fine = shadow = None
        if OPTS["fine_weight"]:
            fine = weighted_layout_loss(x0, teacher, visible, OPTS["fine_pool"], OPTS["fine_edge_gain"])
            loss = loss + OPTS["fine_weight"] * fine
        if band is not None:
            shadow = band_loss(x0, teacher, band)
            loss = loss + OPTS["shadow_weight"] * shadow
        extra = {}
        if final and OPTS["full_weight"]:
            # Unpooled per-latent-cell teacher match on covered non-photo cells, on the deployed last step only.
            full = weighted_layout_loss(x0, teacher, visible, 1)
            loss = loss + OPTS["full_weight"] * full
            extra["full"] = full.detach().item()
        if final and OPTS["rough_weight"]:
            # Every cell outside trusted-photo cells, holes included: grain shows on trees and edge cars too.
            rough = rough_loss(x0, teacher, (~photo_mask).float())
            loss = loss + OPTS["rough_weight"] * rough
            extra["rough"] = rough.detach().item()
        if final and OPTS["spec_weight"]:
            spec = spec_loss(x0, teacher, (~photo_mask).float())
            loss = loss + OPTS["spec_weight"] * spec
            extra["spec"] = spec.detach().item()
        if final and OPTS["texture_weight"]:
            memory, first, cov_pix = decoder
            excluded = F.interpolate(photo_mask[:, :, 0].float(), scale_factor=8, mode="nearest")[0].expand_as(cov_pix)
            if ego is not None:
                excluded = torch.maximum(excluded, ego[0].expand_as(cov_pix))
            texture, tiles = texture_loss(SHARP["tae"], x0, teacher, memory, first, excluded, cov_pix)
            loss = loss + OPTS["texture_weight"] * texture
            extra |= {"texture": texture.detach().item(), "texture_tiles": tiles}
        if final and wan is not None:
            import live_wan_viewer as WV
            term, vehicle_part, wlogs = WV.wan_term(sys.modules[__name__], x0, wan)
            calib = SHARP["wan"].get("calibrate")
            if calib is not None:
                # Probe only: current-plane LoRA gradient norms of the combined Wan term, of its vehicle-only part
                # (without the 64 px guard) and of the reference (corrected tiny texture loss x 0.05), before the
                # update's own backward.
                memory, first, cov_pix = decoder
                tiny, _ = texture_loss(SHARP["tae"], x0, teacher, memory, first, wan["excluded"], cov_pix)
                params = SHARP["wan"]["params"]
                norm = lambda gs: float(torch.sqrt(sum(g.float().square().sum() for g in gs if g is not None)))
                grad = lambda y: norm(torch.autograd.grad(y, params, retain_graph=True, allow_unused=True))
                row = dict(plane=wan["plane"], item=wan["item"], wan=grad(term),
                           tiny=grad(WV.CALIBRATION_REF * tiny),
                           vehicle=None if vehicle_part is None else grad(vehicle_part),
                           eligible=wlogs["eligible"], vehicle_tiles=wlogs["vehicle_tiles"],
                           vehicle_locations=wlogs["vehicle_locations"], foliage_tiles=wlogs["foliage_tiles"],
                           guard=wlogs["guard"], term=term.detach().item())
                row["ratio"] = row["tiny"] / row["wan"] if row["eligible"] and row["wan"] > 0 else None
                calib.append(row)
            loss = loss + SHARP["wan"]["coef"] * term
            extra["wan"] = wlogs | dict(term=term.detach().item())
        if final and OPTS["chroma_weight"]:
            chroma, parts = chroma_loss(SHARP["tae"], x0, teacher, covered, photo_mask, ego)
            loss = loss + OPTS["chroma_weight"] * chroma
            extra |= {"chroma": chroma.detach().item(), "chroma_parts": parts}
        (loss / len(R.BANDS)).backward()
    return dict(layout=layout.detach().item(), photo_flow=None if photo is None else photo.detach().item(),
                photo_fraction=fraction, fine=None if fine is None else fine.detach().item(),
                shadow=None if shadow is None else shadow.detach().item(), onpolicy=deployed is not None,
                final=final, **extra)


def pilot_backward(student, clean, ctx, teacher, covered, photo_mask, t, generator):
    epsilon = torch.randn(teacher.shape, generator=generator).to(student.device)
    sigma = CF.sigma_of(t)
    noisy = torch.lerp(clean.float(), epsilon, sigma).to(student.dtype)
    with student.cv.differentiable_step(**student.forward_kwargs(noisy, t, ctx)) as pred:
        x0 = noisy.float() - sigma * pred.float()
        layout = pooled_layout_loss(x0, teacher, covered * ~photo_mask)
        fraction = photo_mask.float().mean().item()
        photo = None if not fraction else (pred.float() - (epsilon - clean.float())).square().masked_select(
            photo_mask.expand_as(pred)).mean()
        loss = layout if photo is None else layout + .20 * photo
        (loss / len(R.BANDS)).backward()
    return dict(layout=layout.detach().item(), photo_flow=None if photo is None else photo.detach().item(),
                photo_fraction=fraction)


def case_data(path, audit_rows, expected_bank):
    data = torch.load(path, weights_only=True, map_location="cpu")
    domain, scene = data["domain"], data["scene"]
    row = audit_rows[scene]
    if data["identity"] != expected_bank or data["clips"] != row["clips"] or path.stem != f"{domain}-{scene}":
        raise ValueError(f"{path}: teacher bank row has different provenance")
    return data["z"], controls(domain, row, photos=domain == "photo")


def trajectory(student, case, prefix, switch, scoring, rollout_seed, rng, generator, band=None, names=None):
    """names: (target bank item, donor bank item or None), for the frozen Wan viewer tiles of the graded drive."""
    student.reset()
    logs = []
    histories = ({}, {})     # tiny-decoder memories of the student's own planes and of the teacher's (texture term)
    wan_on = SHARP.get("wan") is not None
    tiny_hist = OPTS["texture_weight"] or (wan_on and SHARP["wan"].get("calibrate") is not None)
    if wan_on:
        import live_wan_viewer as WV
        if names is None:
            raise ValueError("the Wan viewer term needs the bank item names")
        # Streaming Wan decoder histories: the student's own planes and the graded teacher latents, each advanced
        # exactly once per plane; scored planes decode from a private snapshot of the student history.
        # The teacher is decoded from each graded item's OWN history (the target from plane 0; the donor, before the
        # switch, from plane 0), i.e. exactly as its tiles were labelled at the freeze.
        streams = (WV.WanStream(student.vs), WV.WanStream(student.vs))      # student, target teacher
        donor_stream = WV.WanStream(student.vs) if prefix is not None else None
        evidence = SHARP["wan"].setdefault("evidence", []) if SHARP["wan"].get("calibrate") is not None else None
    for k in range(R.PLANES):
        if L.STOP:
            return None
        teacher, (rgb, cov, photo, trust) = prefix if prefix is not None and k < switch else case
        ticks = CF.chunk_ticks(k)
        with torch.no_grad():
            ctx = student.packer.pack(k, rgb[ticks], cov[ticks])
            if OPTS["onpolicy"]:
                generated, step_inputs = sample_plane_trace(student, k, ctx, rollout_seed)
            else:
                generated = D.sample_plane(student, k, ctx, rollout_seed)
            photo_z = None
            if photo is not None:
                target_photo = D.encode_pixels(student, "photo_target", case[1][2][ticks])
                if prefix is not None and k < switch:
                    photo_z = D.encode_pixels(student, "photo_donor", prefix[1][2][ticks])
                else:
                    photo_z = target_photo
            if wan_on:
                target_frames = streams[1].advance(case[0][:, :, k:k + 1].to(student.device, student.dtype))
                tframes, tsource = target_frames, names[0]
                if donor_stream is not None and k < switch:
                    tframes = donor_stream.advance(prefix[0][:, :, k:k + 1].to(student.device, student.dtype))
                    tsource = names[1]
                snap = streams[0].snapshot()
        if k in scoring:
            z = teacher[:, :, k:k + 1].to(student.device, student.dtype)
            pixel_cov = cov[ticks]
            f, h, w = pixel_cov.shape
            cov_cells = torch.from_numpy(pixel_cov.reshape(f, h // 8, 8, w // 8, 8).mean((0, 2, 4)))
            cov_cells = cov_cells[None, None, None].to(student.device, torch.float32)
            mask = (np.zeros((h // 8, w // 8), bool) if trust is None else R.trusted_cells(trust[ticks]))
            mask = torch.from_numpy(mask)[None, None, None].to(student.device)
            clean = z if photo_z is None else torch.where(mask, photo_z, z)
            t = rng.choice(student.later)
            extra = {}
            if band is not None and photo is None:   # chase controls carry the ego sprite; photo controls do not
                extra["band"] = band
            index = student.later.index(t) if k else 0
            if OPTS["onpolicy"] and index > 0:
                extra["deployed"] = step_inputs[index]
            if (OPTS["full_weight"] or OPTS["chroma_weight"] or OPTS["rough_weight"] or OPTS["spec_weight"]
                    or OPTS["texture_weight"] or wan_on) and k \
                    and index == len(student.later) - 1:
                extra["final"] = True   # the step whose estimate is shown (t=833 for later planes)
                if photo is None and SHARP["ego"] is not None:
                    extra["ego"] = SHARP["ego"]
                if tiny_hist:
                    extra["decoder"] = (histories, k == 0, torch.from_numpy(np.ascontiguousarray(pixel_cov)).to(
                        student.device))
                if wan_on:
                    # Per-tick PIXEL trust: a tile touching any trusted photo pixel of its own tick is left out.
                    photo_px = None if trust is None else np.ascontiguousarray(trust[ticks]).astype(bool)
                    excluded = torch.zeros(len(ticks), h, w, device=student.device)
                    if photo is None:
                        excluded = torch.maximum(excluded, SHARP["ego"][0].expand_as(excluded))
                    if photo_px is not None:
                        excluded = torch.maximum(excluded, torch.from_numpy(photo_px).to(excluded))
                    graded = WV.graded_item(names, prefix is not None, k, switch)
                    if graded != tsource:
                        raise RuntimeError(f"plane {k}: graded against {graded} but teacher frames from {tsource}")
                    extra["wan"] = dict(stream=streams[0], snap=snap, tframes=tframes, item=graded, ticks=list(ticks),
                                        index=SHARP["wan"]["index"], excluded=excluded, photo_pixels=photo_px,
                                        dtype=student.dtype, plane=k,
                                        covered=torch.from_numpy(np.ascontiguousarray(pixel_cov)).float().to(student.device))
                    if evidence is not None:
                        # Real-decoder replay from the private snapshot, twice, before the backward; the persistent
                        # cache contents are cloned so they can be compared after the backward.
                        with torch.no_grad():
                            replay = (streams[0].decode_grad(generated, snap), streams[0].decode_grad(generated, snap))
                        cache_before = [c.clone() if torch.is_tensor(c) else c for c in streams[0].cache]
            logs.append(backward(student, clean, ctx, z, cov_cells, mask, t, generator, **extra) | {"plane": k, "t": t})
            if wan_on and evidence is not None and "wan" in extra:
                same = all((torch.equal(a, b) if torch.is_tensor(a) else a is b)
                           for a, b in zip(cache_before, streams[0].cache))
                evidence.append(dict(plane=k, graded=extra["wan"]["item"], teacher_source=tsource,
                                     replay_identical=bool(torch.equal(replay[0], replay[1])),
                                     cache_unchanged_through_backward=bool(same), replay=replay[0],
                                     trained=extra["wan"]["frames_out"]))
        with torch.no_grad():
            student._forward(generated, 0, ctx, commit=True)
            if wan_on:
                deployed = streams[0].advance(generated)
                if evidence is not None and evidence and evidence[-1]["plane"] == k and "deployed" not in evidence[-1]:
                    e = evidence[-1]
                    e["replay_equals_deployed"] = bool(torch.equal(e.pop("replay"), deployed))
                    e["trained_vs_deployed_mean_levels"] = float((e.pop("trained") - deployed).abs().mean() * 127.5)
                    e["deployed"] = True
            if tiny_hist:
                # Advance both decoder histories exactly as the deployed stream: the student's own plane, and the
                # teacher latent of the drive whose teacher this plane is graded against.
                histories = (tae_step(SHARP["tae"], generated.float(), histories[0], k == 0)[1],
                             tae_step(SHARP["tae"], teacher[:, :, k:k + 1].to(student.device).float(), histories[1],
                                      k == 0)[1])
    assert len(logs) == len(R.BANDS) and student.cv.state.next_pos == R.PLANES
    if wan_on:
        SHARP["wan"]["last_streams"] = dict(student=streams[0].advances, teacher=streams[1].advances,
                                            donor=0 if donor_stream is None else donor_stream.advances,
                                            student_frames=streams[0].frames, teacher_frames=streams[1].frames)
        if streams[0].advances != R.PLANES or streams[1].advances != R.PLANES:
            raise RuntimeError(f"decoder histories advanced {SHARP['wan']['last_streams']} times for {R.PLANES} planes")
    return logs


def bank_paths():
    paths = {domain: sorted(BANK.glob(f"{domain}-scene-*.pt")) for domain in ("chase", "photo")}
    if OPTS["max_chase"]:
        # The first max_chase chase drives in the audit's priority order (densest first), fixed once the bank is full.
        rows, _ = audited()
        order = {scene: i for i, scene in enumerate(sorted(rows, key=lambda s: (-rows[s]["dense"], s)))}
        ranked = sorted(paths["chase"], key=lambda p: order[p.stem.removeprefix("chase-")])
        paths["chase"] = sorted(ranked[:OPTS["max_chase"]])
    return paths


def setup_sharp(device):
    """The tiny decoder (chroma / texture terms) and our car's pixel mask (all final-step terms) on `device`."""
    if OPTS["chroma_weight"] or OPTS["texture_weight"]:
        import taehv
        if L.sha256_file(Path(TAE[0])) != TAE[2]:
            raise ValueError(f"{TAE[0]}: sha256 mismatch")
        SHARP["tae"] = taehv.TAEHV(checkpoint_path=TAE[0], arch_name=TAE[1]).to(device, torch.bfloat16).eval()
        SHARP["tae"].requires_grad_(False)
    if OPTS["full_weight"] or OPTS["chroma_weight"] or OPTS["rough_weight"] or OPTS["spec_weight"] \
            or OPTS["texture_weight"] or OPTS["wan_viewer_probe"]:
        sprite = E.load_sprite()
        grown = F.max_pool2d(torch.from_numpy((sprite["alpha"] > 0).astype(np.float32))[None, None], 9, stride=1, padding=4)
        SHARP["ego"] = grown.to(device)   # [1, 1, H, W]: our car (all sprite pixels) + 4 px


def run_update(student, params, rows, reference, band, step, path, donor, switch, scoring, rollout_seed, rng,
               generator, optimizer):
    """One training update (the arm's own; also what the Wan viewer probe times): load the case and donor, roll out
    and grade the trajectory, clip, Adam step, reset."""
    start = perf_counter()
    optimizer.zero_grad(set_to_none=True)
    target = case_data(path, rows, reference)
    prefix = None if donor is None else case_data(donor, rows, reference)
    losses = trajectory(student, target, prefix, switch, scoring, rollout_seed, rng, generator, band=band,
                        names=(path.stem, None if donor is None else donor.stem))
    if losses is None:
        return None
    norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True).item()
    if norm <= 0:
        raise RuntimeError("zero VACE LoRA gradient")
    optimizer.param_groups[0]["lr"] = CFT.LR * min(step / CFT.WARMUP, 1.0)
    optimizer.step()
    student.reset()
    return dict(step=step, target=path.stem, donor=None if donor is None else donor.stem, switch=switch,
                scoring=scoring, grad=norm, losses=losses, seconds=perf_counter() - start, **CFT.memory())


def log_update(entry, history, log, cohorts):
    """The per-update record every arm writes (also inside the Wan viewer probe's timed window): bank counts, the flushed
    DISTILL_UPDATE line and the atomic rewrite of the whole updates log."""
    entry["bank_counts"] = {key: len(value) for key, value in cohorts.items()}
    history.append(entry)
    print("DISTILL_UPDATE", json.dumps(entry), flush=True)
    L.atomic_json(history, log)


def train(until):
    from train_vace_sim import save_checkpoint

    paths = bank_paths()
    if len(paths["chase"]) < OPTS["min_chase"] or len(paths["photo"]) < OPTS["min_photo"]:
        raise RuntimeError(f"need at least {OPTS['min_chase']} chase and {OPTS['min_photo']} photo-bank latents to start")
    rows, _ = audited()
    reference = torch.load(paths["chase"][0], map_location="cpu", weights_only=True)["identity"]
    if reference["audit"] != L.sha256_file(AUDIT):
        raise ValueError("the teacher bank's data audit differs")
    build = ROOT / "student"
    build.mkdir(exist_ok=True)
    student, sha = CFT.build(build, CF.WH, trainable=True)
    expected = CFT.provenance(student, sha)
    source = Path(OPTS["init"]) if OPTS["init"] else CFT2.PILOT / "checkpoint-00000.pt"
    warm = torch.load(source, map_location="cpu", weights_only=True)
    if (warm["step"] != 0 and not OPTS["init"]) or any(warm["identity"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"{source}: warm-start provenance differs")
    weights0 = warm["lora"]
    # --init continues another run exactly: its LoRA, optimizer, random streams and update count (identical draws).
    cont = {k: warm[k] for k in ("optimizer", "rng", "generator", "step")} if OPTS["init"] else None
    del warm
    CFT.restore_lora(student.model, weights0)
    student.model.train()
    student.model.enable_gradient_checkpointing()
    student.packer.precompute_zero(R.PLANES)
    params = {name: p for name, p in student.model.named_parameters() if p.requires_grad}
    assert params and all(name.startswith("vace_blocks.") and ".lora_" in name for name in params)
    ident = expected | {"distillation": {
        "audit": L.sha256_file(AUDIT), "bank": reference, "initial": L.sha256_file(source),
        "code": L.sha256_file(Path(__file__)), "rollout": L.sha256_file(Path(R.__file__)),
        "sampler": L.sha256_file(Path(D.__file__)), "bands": [list(b) for b in R.BANDS],
        "pool": POOL, "mismatch_fraction": MISMATCH_FRACTION, "photo_fraction": PHOTO_FRACTION,
        "timesteps": student.later, "lr": CFT.LR, "warmup": CFT.WARMUP,
    } | ({"next": active_options()} if active_options() else {})}
    band = None
    if OPTS["shadow_weight"]:
        cells = shadow_band(E.load_sprite(), OPTS["shadow_px"], OPTS["shadow_down"])
        band = torch.from_numpy(cells)[None, None, None].to(student.device)
    setup_sharp(student.device)
    if OPTS["wan_viewer_probe"]:
        # The arm may start only after a passing probe on the same code and tile manifest; its frozen coefficient,
        # the manifest and the probe record are part of the run identity.
        import live_wan_viewer as WV
        info = WV.load_pass(OPTS["wan_viewer_probe"], dict(
            code=WV.code_hashes(sys.modules[__name__]), init_sha256=L.sha256_file(source),
            cohort_sha256=WV.cohort_sha(paths), tae_sha256=TAE[2]))
        manifest, index = WV.load_index(info["manifest"])
        if L.sha256_file(Path(info["manifest"])) != info["manifest_sha256"]:
            raise SystemExit("the tile manifest changed since the probe")
        missing = sorted({p.stem for v in paths.values() for p in v} - set(manifest["items"]))
        if missing:
            raise SystemExit(f"training bank items without frozen tiles: {missing[:5]} ...")
        changed = [p.stem for v in paths.values() for p in v if manifest["bank"][p.stem] != L.sha256_file(p)]
        if changed:
            raise SystemExit(f"teacher bank items changed since the tiles were frozen: {changed[:5]} ...")
        for p in student.vs.vae.parameters():
            p.requires_grad_(False)
        SHARP["wan"] = dict(coef=info["coefficient"], index=index)
        pinned = {key: list(value) for key, value in paths.items()}     # the ordered cohort, fixed for the whole run
        ident["distillation"]["wan_viewer"] = dict(probe_sha256=L.sha256_file(Path(OPTS["wan_viewer_probe"])),
                                                   coefficient=info["coefficient"], manifest_sha256=info["manifest_sha256"],
                                                   code=info["code"], init_sha256=info["init_sha256"],
                                                   cohort_sha256=info["cohort_sha256"], tae_sha256=info["tae_sha256"])
    L.atomic_json(ident, ROOT / "training_identity.json")
    rng, generator = random.Random(0), torch.Generator().manual_seed(0)

    def one_update(step, path, donor, switch, scoring, rollout_seed, rng, generator, optimizer):
        return run_update(student, params, rows, reference, band, step, path, donor, switch, scoring, rollout_seed,
                          rng, generator, optimizer)

    memory = ROOT / "memory.json"
    if not memory.is_file():
        torch.cuda.reset_peak_memory_stats()
        probe_optim = torch.optim.AdamW(params.values(), lr=CFT.LR)
        # Exercise the additional photo encoder and the longest, mismatched-history backward.
        probe = one_update(1, paths["photo"][0], paths["photo"][1], 18, [4, 12, 18, 24], 0,
                           random.Random(0), torch.Generator().manual_seed(0), probe_optim)
        if probe is None:
            raise SystemExit(75)
        if probe["reserved_gib"] >= torch.cuda.get_device_properties(0).total_memory / 2**30 - 1:
            raise RuntimeError("rollout does not fit with at least 1 GiB of headroom")
        CFT.restore_lora(student.model, weights0)
        del probe_optim
        L.atomic_json(probe | {"identity": ident, "pass": True}, memory)
        print("DISTILL_MEMORY", json.dumps(probe), flush=True)
    del weights0
    gate = json.loads(memory.read_text())
    if not gate["pass"] or gate["identity"] != ident or gate["gpu"] != L.gpu_label(CFT.DEVICE):
        raise RuntimeError("memory gate does not match this run")

    optimizer = torch.optim.AdamW(params.values(), lr=CFT.LR)
    latest, log = ROOT / "resume.pt", ROOT / "updates.json"
    history = json.loads(log.read_text()) if log.is_file() else []
    complete = base = 0
    if cont is not None:
        optimizer.load_state_dict(cont["optimizer"])
        rng.setstate(cont["rng"])
        generator.set_state(cont["generator"])
        complete = base = cont["step"]

    def save(step, path):
        save_checkpoint(path, params, optimizer, step, ident, rng, generator)

    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["identity"] != ident:
            raise ValueError("resumed pilot identity differs")
        CFT.restore_lora(student.model, saved["lora"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.setstate(saved["rng"])
        generator.set_state(saved["generator"])
        complete = saved["step"]
        del saved
    history = history[:complete - base]
    if len(history) != complete - base:
        raise ValueError("missing update logs before resume")
    if complete in R.MILESTONES and not (ROOT / f"checkpoint-{complete:05d}.pt").exists():
        save(complete, ROOT / f"checkpoint-{complete:05d}.pt")
    for step in range(complete + 1, until + 1):
        rng_state, noise_state = rng.getstate(), generator.get_state()
        cohorts = pinned if SHARP.get("wan") is not None else bank_paths()
        group = cohorts["photo" if rng.random() < PHOTO_FRACTION else "chase"]
        path = rng.choice(group)
        wrong = [candidate for candidate in group if candidate != path]
        donor = rng.choice(wrong) if wrong and rng.random() < MISMATCH_FRACTION else None
        scored = [rng.randint(lo, hi) for lo, hi in R.BANDS]
        switch = rng.choice(scored[2:]) if donor is not None else None
        entry = one_update(step, path, donor, switch, scored, rng.randrange(2**20), rng, generator, optimizer)
        if entry is None:
            rng.setstate(rng_state)
            generator.set_state(noise_state)
            break
        complete = step
        log_update(entry, history, log, cohorts)
        if step % 5 == 0 or L.STOP:
            save(step, latest)
        if step in R.MILESTONES or step == until:
            save(step, ROOT / f"checkpoint-{step:05d}.pt")
        if L.STOP:
            break
    if L.STOP:
        save(complete, latest)
        raise SystemExit(75)
    L.atomic_json(dict(completed=complete, first_ten_seconds=[r["seconds"] for r in history[:10]], **CFT.memory()),
                  ROOT / "training.json")


def swap_eval(live, drives, ego, root):
    a, b = drives[D.SCREEN_SCENE], drives["scene-0234"]
    n = D.SCREEN_TICKS
    rgb, cov = (x[:n] for x in a["variants"][True])
    swap = b["variants"][True]
    refa, ca = a["variants"][False]
    refb, cb = b["variants"][False]
    common = ca[:n] & cb[:n] & ~ego & (a["selected"][:n] & b["selected"][:n])[:, None, None]
    free, _, prefix = D.rollout(live, rgb, cov, 0, need_latents=True)
    saved = torch.load(D.ROOT / "causvid-scene-0043-s0.pt", weights_only=True, map_location="cpu")
    if saved["source"] != a["source"]:
        raise ValueError("wrong-drive test oracle has a different source")
    oracle = saved["z"]
    thresholds = {14: 44.47, 23: 47.27}
    report = {}
    for k in D.CUTS:
        t0, t1 = CF.chunk_ticks(k)[0], CF.chunk_ticks(k)[-1] + 1
        args = dict(cut=k, free_prefix=prefix)
        results = {
            "free": free[:t1],
            "free_swap": D.rollout(live, rgb[:t1], cov[:t1], 0, swap=swap, **args)[0],
            "oracle": D.rollout(live, rgb[:t1], cov[:t1], 0, oracle=oracle, **args)[0],
            "oracle_swap": D.rollout(live, rgb[:t1], cov[:t1], 0, oracle=oracle, swap=swap, **args)[0],
        }
        if not all(np.array_equal(x[:t0], free[:t0]) for x in results.values()):
            raise RuntimeError(f"future control changed the decoded prefix at plane {k}")
        tick_slice = slice(t0, t1)
        scores = {name: dict(vs_original=D.error(x, refa, common, tick_slice),
                             vs_swapped=D.error(x, refb, common, tick_slice)) for name, x in results.items()}
        visible_original = np.where(cov[..., None], rgb, 0)
        visible_swap = np.where(swap[1][:n, ..., None], swap[0][:n], 0)
        panels = [("0043 control", visible_original), ("0234 control", visible_swap), *results.items()]
        D.grid(root / f"swap-plane{k}.png", panels, [t0, t1 - 1], f"Matched history and current control swap, plane {k}")
        D.video(root / f"swap-plane{k}.mp4", D.SCREEN_SCENE, "Current control swap", a["selected"][t0-4:t1],
                [(label, x[t0-4:t1]) for label, x in panels], tick_offset=t0 - 4)
        chosen = scores["oracle_swap"]
        report[k] = {"scores": scores, "threshold": thresholds[k],
                     "pass": chosen["vs_swapped"] <= thresholds[k],
                     "prefers_swapped": chosen["vs_swapped"] < chosen["vs_original"]}
        print("DISTILL_SWAP", k, json.dumps(report[k]), flush=True)
    L.atomic_json(report, root / "swap.json")
    return dict(control_swap=report, swap_numeric_pass=all(item["pass"] for item in report.values()))


def self_test():
    z = torch.zeros(1, 16, 1, 8, 8)
    wt = torch.ones(1, 1, 1, 8, 8)
    pattern = (torch.arange(8) % 2 * 2 - 1)[None, None, None, None, :].expand_as(z)
    assert pooled_layout_loss(z + 1, z, wt) == 1
    assert pooled_layout_loss(pattern, z, wt) == 0
    wt[:, :, :, :4] = 0
    z[:, :, :, :4] = 100
    assert pooled_layout_loss(z, torch.zeros_like(z), wt) == 0
    print("SELFTEST PASS low-pass layout preserves visible weighting and ignores uncoupled high frequencies", flush=True)
    next_run_test()


class _TinyCV:
    def __init__(self, net):
        self.net = net

    @__import__("contextlib").contextmanager
    def differentiable_step(self, hidden_states, timestep, ctx):
        yield self.net(torch.cat((hidden_states, ctx), 1)) * (1 + timestep / 1000)


class _TinyStudent:
    """A 1x1x1 conv 'VACE' with the student's interface, on CPU in float32."""

    def __init__(self):
        torch.manual_seed(0)
        self.net = torch.nn.Conv3d(32, 16, 1)
        self.cv = _TinyCV(self.net)
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.first, self.later = CF.warp(CF.FIRST_STEPS), CF.warp(CF.STEPS)

    def forward_kwargs(self, x, t, ctx):
        return dict(hidden_states=x, timestep=float(t), ctx=ctx)

    @torch.no_grad()
    def _forward(self, x, t, ctx, commit=False):
        return self.net(torch.cat((x, ctx), 1)) * (1 + float(t) / 1000)


def next_run_test():
    """CPU checks of the next-run options on a tiny model (no GPU, no checkpoints)."""
    global BANK
    saved = dict(OPTS)
    h, w = 8, 12
    student = _TinyStudent()
    ctx = torch.randn(1, 16, 1, h, w, generator=torch.Generator().manual_seed(1))
    teacher = .8 * ctx + .2 * torch.randn(1, 16, 1, h, w, generator=torch.Generator().manual_seed(2))
    covered = torch.ones(1, 1, 1, h, w)
    covered[..., :, :3] = .25
    photo_mask = torch.zeros(1, 1, 1, h, w, dtype=torch.bool)
    photo_mask[..., 2:4, 4:8] = True
    clean = torch.where(photo_mask, torch.randn(teacher.shape, generator=torch.Generator().manual_seed(3)), teacher)
    t = student.later[1]

    def grads(**kw):
        student.net.zero_grad(set_to_none=True)
        out = backward(student, clean, ctx, teacher, covered, photo_mask, t, torch.Generator().manual_seed(4), **kw)
        return out, [p.grad.clone() for p in student.net.parameters()]

    # 1. Flags off: exactly the pilot function.
    OPTS.update(DEFAULTS)
    off, g_off = grads()
    student.net.zero_grad(set_to_none=True)
    ref = pilot_backward(student, clean, ctx, teacher, covered, photo_mask, t, torch.Generator().manual_seed(4))
    assert off == ref and all(torch.equal(a, p.grad) for a, p in zip(g_off, student.net.parameters()))
    # 2. On-policy plumbing: feeding the off-policy noisy latent as the 'deployed' input reproduces the pilot step.
    eps = torch.randn(teacher.shape, generator=torch.Generator().manual_seed(4))
    same_input = torch.lerp(clean.float(), eps, CF.sigma_of(t))
    on, g_on = grads(deployed=same_input)
    assert abs(on["layout"] - off["layout"]) < 1e-6 and abs(on["photo_flow"] - off["photo_flow"]) < 1e-4, (on, off)
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-6) for a, b in zip(g_on, g_off)) and on["onpolicy"]
    # 3. sample_plane_trace equals live_drift.sample_plane and exposes the re-noised first estimate.
    for k in (0, 5):
        trace, inputs = sample_plane_trace(student, k, ctx, 7)
        assert torch.equal(trace, D.sample_plane(student, k, ctx, 7))
        assert len(inputs) == len(student.first if k == 0 else student.later)
    trace, inputs = sample_plane_trace(student, 5, ctx, 7)
    v = student._forward(inputs[0], student.later[0], ctx)
    first = (inputs[0].double() - CF.sigma_of(student.later[0]) * v.double()).to(v.dtype)
    sigma = CF.sigma_of(student.later[1])
    renoise = D.noise(first.shape, CF.renoise_seed(7, 5, 0), student)
    assert torch.equal(inputs[1], ((1 - sigma) * first.float() + sigma * renoise.float()).to(v.dtype))
    on, _ = grads(deployed=inputs[1])
    assert on["onpolicy"] and on["layout"] != off["layout"]
    # 4. Finer layout: a 2x2 checkerboard error cancels in the 4x4 pool but not at pool 1 or 2; pool 4 equals the pilot term.
    z = torch.zeros(1, 16, 1, h, w)
    checker = ((torch.arange(h)[:, None] + torch.arange(w)[None]) % 2 * 2 - 1).float().expand_as(z)
    full = torch.ones(1, 1, 1, h, w)
    assert pooled_layout_loss(checker, z, full) == 0 and weighted_layout_loss(checker, z, full, 4) == 0
    assert weighted_layout_loss(checker, z, full, 1) == 1 and weighted_layout_loss(checker, z, full, 2) == 0
    narrow = z.clone()
    narrow[..., 1, :] = 1       # a one-cell-wide marking displaced by one row cancels at 4x4 but not per cell
    narrow[..., 2, :] = -1
    assert pooled_layout_loss(narrow, z, full) < 1e-12 < weighted_layout_loss(narrow, z, full, 1)
    torch.manual_seed(5)
    x0 = torch.randn(1, 16, 1, h, w)
    assert torch.allclose(weighted_layout_loss(x0, teacher, covered, 4), pooled_layout_loss(x0, teacher, covered))
    edge_teacher = z.clone()
    edge_teacher[..., :, 6:] = 2   # a vertical edge between columns 5 and 6
    at_edge = edge_teacher.clone()
    at_edge[..., :, 5:7] += .5
    away = edge_teacher.clone()
    away[..., :, 0:2] += .5
    gain0 = [weighted_layout_loss(x, edge_teacher, full, 1) for x in (at_edge, away)]
    gain2 = [weighted_layout_loss(x, edge_teacher, full, 1, edge_gain=2) for x in (at_edge, away)]
    assert torch.isclose(gain0[0], gain0[1]) and gain2[0] > gain0[0] and gain2[1] < gain0[1]
    # 5. Shadow band: built from the sprite's shadow and a ring around KEEP, never inside KEEP; graded per cell.
    H, W = 8 * h, 8 * w
    alpha = np.zeros((H, W), np.float32)
    alpha[16:40, 32:64] = 1
    shadow = np.zeros((H, W), np.float32)
    shadow[36:52, 28:68] = .4
    cells = shadow_band(dict(alpha=alpha, shadow=shadow, rgb=np.zeros((H, W, 3), np.float32)), 4)
    assert cells.shape == (h, w) and cells[3:4, 4:8].max() == 0          # inside KEEP
    assert cells[5, 4:8].min() > .9 and cells[1, 4:8].min() >= .5      # shadow below, ring above
    assert cells[:, 10:].max() == 0 and cells[7:].max() == 0             # far away
    lower = shadow_band(dict(alpha=alpha, shadow=shadow, rgb=np.zeros((H, W, 3), np.float32)), 4, down=20)
    assert lower[7, 4:8].min() == 1 and lower[3, 4:8].max() == 0 and (lower >= cells).all()   # ground below the car
    sprite_t = dict(alpha=alpha, shadow=shadow, rgb=np.zeros((H, W, 3), np.float32))
    strip, road = shadow_regions(sprite_t)
    assert strip[40:64].any() and not strip[:40].any() and not road[:H - 8].any() and road[H - 8:, 32:64].all()
    frames = np.full((2, H, W, 3), 120, np.uint8)
    frames[0][strip] = 90                    # a 30-level contact shadow
    contrast, per_frame = shadow_contrast(frames, sprite_t)
    assert abs(per_frame[0] - 30) < 1e-3 and abs(per_frame[1]) < 1e-3 and abs(contrast - 15) < 1e-3
    band = torch.from_numpy(cells)[None, None, None]
    off_band = teacher.clone()
    off_band[..., band[0, 0, 0] == 0] += 3
    assert band_loss(off_band, teacher, band) == 0 < band_loss(teacher + 1, teacher, band)
    OPTS.update(shadow_weight=.5)
    with_band, g_band = grads(band=band)
    assert with_band["shadow"] > 0 and not all(torch.equal(a, b) for a, b in zip(g_band, g_off))
    # 6. All options together train: 60 Adam steps on one plane lower every term.
    OPTS.update(shadow_weight=.5, fine_pool=2, fine_weight=.5, fine_edge_gain=1.0, onpolicy=True)
    optimizer = torch.optim.Adam(student.net.parameters(), lr=1e-2)
    history = []
    for i in range(60):
        optimizer.zero_grad(set_to_none=True)
        _, inputs = sample_plane_trace(student, 5, ctx, 7)
        history.append(backward(student, clean, ctx, teacher, covered, photo_mask, t, torch.Generator().manual_seed(4),
                                band=band, deployed=inputs[1]))
        optimizer.step()
    for key in ("layout", "fine", "shadow"):
        assert history[-1][key] < .7 * history[0][key], (key, history[0][key], history[-1][key])
    # 7. max_chase keeps the first drives in the audit's density order, independent of file names.
    import tempfile
    audited_real, bank_real = globals()["audited"], BANK
    with tempfile.TemporaryDirectory() as tmp:
        BANK = Path(tmp)
        for scene in ("scene-0001", "scene-0002", "scene-0003"):
            (BANK / f"chase-{scene}.pt").touch()
        (BANK / "photo-scene-0002.pt").touch()
        dense = {"scene-0001": 1.0, "scene-0002": 9.0, "scene-0003": 5.0}
        globals()["audited"] = lambda: ({s: {"dense": d} for s, d in dense.items()}, set(dense))
        try:
            OPTS.update(max_chase=2)
            assert [p.stem for p in bank_paths()["chase"]] == ["chase-scene-0002", "chase-scene-0003"]
            OPTS.update(max_chase=0)
            assert len(bank_paths()["chase"]) == 3 and len(bank_paths()["photo"]) == 1
        finally:
            globals()["audited"], BANK = audited_real, bank_real
    sharp_test(student, ctx, teacher, covered, photo_mask, clean, band)
    # 8. The per-update log (shared by the arm and the Wan viewer probe's timed window) appends and rewrites the file.
    import io
    from contextlib import redirect_stdout
    with tempfile.TemporaryDirectory() as tmp:
        log, history, buf = Path(tmp) / "updates.json", [], io.StringIO()
        with redirect_stdout(buf):
            log_update(dict(step=1, grad=1.0), history, log, {"chase": [1, 2], "photo": [3]})
            log_update(dict(step=2, grad=2.0), history, log, {"chase": [1, 2], "photo": [3]})
        assert json.loads(log.read_text()) == history and [h["step"] for h in history] == [1, 2]
        assert history[0]["bank_counts"] == {"chase": 2, "photo": 1} and buf.getvalue().count("DISTILL_UPDATE") == 2
    OPTS.clear()
    OPTS.update(saved)
    print("SELFTEST PASS next-run options: pilot path unchanged, on-policy input equals deployment, fine/edge layout "
          "sees cancelled detail, shadow band outside KEEP, all terms train, max_chase order, shared per-update log",
          flush=True)


def texture_test(tae, student, clean, ctx, teacher, covered, photo_mask, band):
    """Texture term: decoder history parity, gradient only through the current plane, tiling, features, masking."""
    import taehv

    # (a) tae_step over two planes == the full sequential taehv decode (both trim rules), CPU float32.
    tae32 = taehv.TAEHV(checkpoint_path=None, arch_name="taew2_1").eval().requires_grad_(False)
    for q in tae32.parameters():
        q.data.normal_(0, .05)
    z = torch.randn(1, 2, 16, 6, 8, generator=torch.Generator().manual_seed(13))
    ref = tae32.decode_video(z, parallel=False, show_progress_bar=False)[0]          # [1 + 4, 3, 48, 64]
    a, mem = tae_step(tae32, z[:, 0].permute(1, 0, 2, 3)[None], {}, True)
    b, _ = tae_step(tae32, z[:, 1].permute(1, 0, 2, 3)[None], mem, False)
    got = torch.cat([a, b])
    assert got.shape == ref.shape and (got - ref.clamp(0, 1)).abs().max() < 1e-5, (got.shape, ref.shape)
    zero_hist, _ = tae_step(tae32, z[:, 1].permute(1, 0, 2, 3)[None], {}, False)
    assert (zero_hist - b).abs().max() > 1e-4          # the history matters (the old zero-memory decode differed)
    # (b) gradient flows into the current plane only; the history is detached.
    z8 = torch.randn(1, 2, 16, 8, 8, generator=torch.Generator().manual_seed(16))      # 64 x 64 px: one tile
    zc = z8[:, 1].permute(1, 0, 2, 3)[None].clone().requires_grad_(True)
    zp = z8[:, 0].permute(1, 0, 2, 3)[None].clone().requires_grad_(True)
    _, mem2 = tae_step(tae32, zp, {}, True)
    assert all(not m.requires_grad for m in mem2.values())
    cov = torch.ones(4, 64, 64)
    none = torch.zeros(4, 64, 64)
    hist = (mem2, {k: v.clone() for k, v in mem2.items()})
    loss, tiles = texture_loss(tae32, zc, (zc + .3 * torch.randn(zc.shape, generator=torch.Generator().manual_seed(14))).detach(),
                               hist, False, none, cov)
    assert tiles == dict(covered_tiles=4, hole_tiles=0, all_tiles=4), tiles
    assert all(m._base is None for m in mem2.values())   # stored memories are clones, not views of the plane
    loss.backward()
    assert loss.item() > 0 and zc.grad.abs().sum() > 0 and zp.grad is None
    # (c) tiling covers all 480 rows; features: 4 px and 10 px diagonals and broadband noise cost, a shift barely.
    assert texture_starts(480) == [0, 64, 128, 192, 256, 320, 384, 416] and texture_starts(832)[-1] == 768
    yy, xx = torch.meshgrid(torch.arange(128.), torch.arange(192.), indexing="ij")
    g = torch.Generator().manual_seed(12)
    scene = F.avg_pool2d(torch.rand(1, 3, 128, 192, generator=g), 5, stride=1, padding=2)[0]
    scene = (scene + .15 * torch.rand(3, 128, 192, generator=g)).clamp(0, 1)[None].expand(2, -1, -1, -1)
    e0 = texture_energy(scene)
    cost = lambda x: (texture_energy(x) - e0).square().mean().item()
    shift = cost(torch.roll(scene, 3, -1))
    for name, x in (("4px diagonal", scene + .03 * torch.cos(2 * math.pi * (yy + xx) / 4)),
                    ("10px diagonal", scene + .03 * torch.cos(2 * math.pi * (yy + xx) / 10)),
                    ("broadband", scene + .05 * torch.randn(scene.shape, generator=g)),
                    ("blur", F.avg_pool2d(scene, 3, stride=1, padding=1))):
        assert cost(x.clamp(0, 1)) > 2 * shift, (name, cost(x.clamp(0, 1)), shift)
    flat = torch.full((2, 3, 128, 192), .5)
    assert torch.isfinite(texture_energy(flat)).all()
    # (d) a tile touching an excluded pixel is dropped whole (no masking after the FFT); covered vs hole by fraction.
    excl = torch.zeros(1, 128, 192)
    excl[:, 70, 70] = 1
    cover = torch.zeros(1, 128, 192)
    cover[:, :, :64] = 1
    cover[:, :, 64:96] = 1
    c_group, h_group = texture_groups(excl, cover)
    assert c_group.shape == (1, 2, 3) and not c_group[0, 1, 1] and not h_group[0, 1, 1]
    assert c_group[0, :, 0].all() and c_group[0, 0, 1] and not c_group[0, :, 2].any() and h_group[0, :, 2].all()
    h, w = 8 * teacher.shape[-2], 8 * teacher.shape[-1]
    OPTS.update(texture_weight=.1)
    no_photo = torch.zeros_like(photo_mask)
    for mask, expect_zero in ((no_photo, False), (photo_mask, True)):   # this photo mask touches both 64 px tiles
        student.net.zero_grad(set_to_none=True)
        on_t = backward(student, clean, ctx, teacher, covered, mask, student.later[1], torch.Generator().manual_seed(4),
                        band=band, final=True, ego=torch.zeros(1, 1, h, w),
                        decoder=(({}, {}), False, torch.ones(4, h, w)))
        kept = on_t["texture_tiles"]["covered_tiles"] + on_t["texture_tiles"]["hole_tiles"]
        assert (on_t["texture"] == 0 and kept == 0) if expect_zero else (on_t["texture"] > 0 and kept == 8), on_t
    OPTS.update(texture_weight=0.0)


def sharp_test(student, ctx, teacher, covered, photo_mask, clean, band):
    """live-sharp terms: only on the final step, chroma statistics are zero for the teacher itself, differentiable,
    blind to a one-pixel shift, and exclude our car and photo cells."""
    import taehv

    torch.manual_seed(6)
    tae = taehv.TAEHV(checkpoint_path=None, arch_name="taew2_1").eval().requires_grad_(False)
    for q in tae.parameters():
        q.data.normal_(0, .05)
    SHARP["tae"] = tae
    h, w = teacher.shape[-2:]
    ego = torch.zeros(1, 1, 8 * h, 8 * w)
    ego[..., 16:40, 32:64] = 1
    zero, _ = chroma_loss(tae, teacher.clone(), teacher, covered, photo_mask, ego)
    assert zero.item() < 1e-6
    x0 = (teacher + .5 * torch.randn(teacher.shape, generator=torch.Generator().manual_seed(7))).requires_grad_(True)
    loss, parts = chroma_loss(tae, x0, teacher, covered, photo_mask, ego)
    loss.backward()
    assert loss.item() > 0 and x0.grad.abs().sum() > 0 and set(parts) == {"covered", "hole"}
    rgb = torch.rand(4, 3, 8 * h, 8 * w, generator=torch.Generator().manual_seed(8))
    ones = torch.ones(1, 1, 8 * h, 8 * w)
    a, _ = chroma_stats(rgb, ones)
    b, _ = chroma_stats(torch.roll(rgb, 1, -1), ones)
    assert (a - b).abs().max() < .02                     # statistics, not pixel alignment
    masked = ones.clone()
    masked[..., :, :8] = 0
    changed = rgb.clone()
    changed[..., :, :8] = 1 - changed[..., :, :8]
    assert torch.allclose(chroma_stats(rgb, masked)[0], chroma_stats(changed, masked)[0])   # excluded pixels ignored
    OPTS.update(full_weight=.25, chroma_weight=.5)
    student.net.zero_grad(set_to_none=True)
    off = backward(student, clean, ctx, teacher, covered, photo_mask, student.later[1], torch.Generator().manual_seed(4),
                   band=band, final=False)
    student.net.zero_grad(set_to_none=True)
    on = backward(student, clean, ctx, teacher, covered, photo_mask, student.later[1], torch.Generator().manual_seed(4),
                  band=band, final=True, ego=ego)
    assert "full" not in off and "chroma" not in off and on["full"] > 0 and on["chroma"] > 0 and on["final"]
    assert abs(on["layout"] - off["layout"]) < 1e-6
    narrow = torch.zeros(1, 16, 1, h, w)
    narrow[..., 0, :] = 1       # an edge displaced inside one 2x2 pool: opposite signs cancel before squaring
    narrow[..., 1, :] = -1
    assert weighted_layout_loss(narrow, torch.zeros_like(narrow), torch.ones(1, 1, 1, h, w), 2) < 1e-12 < \
        weighted_layout_loss(narrow, torch.zeros_like(narrow), torch.ones(1, 1, 1, h, w), 1)
    # Grain term: zero at the teacher, sees added per-cell noise, nearly blind to a one-cell shift, punishes blur too.
    z = torch.randn(1, 16, 1, 16, 24, generator=torch.Generator().manual_seed(9))
    zt = F.avg_pool2d(z[:, :, 0], 3, stride=1, padding=1)[:, :, None]           # a smooth-ish teacher latent
    ones = torch.ones(1, 1, 1, 16, 24)
    noisy = zt + .3 * torch.randn(zt.shape, generator=torch.Generator().manual_seed(10))
    smooth = F.avg_pool2d(zt[:, :, 0], 3, stride=1, padding=1)[:, :, None]
    assert rough_loss(zt, zt, ones) < 1e-4
    shifted = rough_loss(torch.roll(zt, 1, -1), zt, ones)
    assert rough_loss(noisy, zt, ones) > 5 * shifted and rough_loss(smooth, zt, ones) > 5 * shifted
    xr = noisy.clone().requires_grad_(True)
    rough_loss(xr, zt, ones).backward()
    assert xr.grad.abs().sum() > 0
    # Spectrum term: zero at the teacher, small for a one-cell shift, large for a 2-cell lattice of the same roughness.
    g = torch.Generator().manual_seed(11)
    zz = torch.randn(1, 16, 32, 48, generator=g)
    smooth_t = (F.avg_pool2d(F.avg_pool2d(zz, 5, stride=1, padding=2), 3, stride=1, padding=1) * 3
                + .1 * F.avg_pool2d(zz.roll(3, -1), 3, stride=1, padding=1))[:, :, None]    # natural-ish latent
    big = torch.ones(1, 1, 1, 32, 48)
    lattice = smooth_t.clone()
    lattice[..., ::2, :] += .15
    lattice[..., :, ::2] += .15
    shift = spec_loss(torch.roll(smooth_t, 1, -1), smooth_t, big)
    assert spec_loss(smooth_t, smooth_t, big) < 1e-5
    assert spec_loss(lattice, smooth_t, big) > 2 * shift
    assert spec_loss(smooth_t + .2 * torch.randn(smooth_t.shape, generator=g), smooth_t, big) > 10 * shift
    assert spec_loss(F.avg_pool2d(smooth_t[:, :, 0], 3, stride=1, padding=1)[:, :, None], smooth_t, big) > 1.5 * shift
    xs = lattice.clone().requires_grad_(True)
    spec_loss(xs, smooth_t, big).backward()
    assert xs.grad.abs().sum() > 0
    texture_test(tae, student, clean, ctx, teacher, covered, photo_mask, band)
    OPTS.update(rough_weight=1.0, spec_weight=.25, texture_weight=0.0)
    student.net.zero_grad(set_to_none=True)
    on = backward(student, clean, ctx, teacher, covered, photo_mask, student.later[1], torch.Generator().manual_seed(4),
                  band=band, final=True, ego=ego)
    assert on["rough"] > 0 and on["spec"] > 0
    SHARP.update(tae=None, ego=None)
    print("SELFTEST PASS live-sharp terms: final step only, chroma statistics zero at the teacher, differentiable, "
          "shift-tolerant, masks respected; unpooled term sees edges the 2x2 pool cancels", flush=True)


def main():
    global ROOT, BANK, AUDIT, CHASE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("bank", "train", "eval", "self-test"))
    p.add_argument("--step", type=int, help="train until / evaluate this update (a saved checkpoint)")
    p.add_argument("--root", type=Path, help="run folder (default: the pilot's)")
    p.add_argument("--audit", type=Path, help="data audit (default: the pilot's live_roll audit)")
    p.add_argument("--data-root", type=Path, help="folder holding chase/ and bank/ (default: --root)")
    p.add_argument("--shadow-weight", type=float, default=DEFAULTS["shadow_weight"],
                   help="weight of the per-cell teacher match in the ego-shadow band (0 = off)")
    p.add_argument("--shadow-px", type=int, default=DEFAULTS["shadow_px"], help="ring width around KEEP, pixels")
    p.add_argument("--shadow-down", type=int, default=DEFAULTS["shadow_down"],
                   help="band reaches this many pixels below the car (contact shadow)")
    p.add_argument("--fine-pool", type=int, choices=(1, 2), default=None, help="finer layout pool (latent cells)")
    p.add_argument("--fine-weight", type=float, default=DEFAULTS["fine_weight"], help="weight of the finer layout term")
    p.add_argument("--fine-edge-gain", type=float, default=DEFAULTS["fine_edge_gain"],
                   help="extra fine-term weight on teacher-latent edges (0 = uniform)")
    p.add_argument("--onpolicy", action="store_true",
                   help="grade the second step on the student's own re-noised first estimate, as deployed")
    p.add_argument("--max-chase", type=int, default=DEFAULTS["max_chase"], help="use the first N chase drives (0 = all)")
    p.add_argument("--min-chase", type=int, default=DEFAULTS["min_chase"])
    p.add_argument("--min-photo", type=int, default=DEFAULTS["min_photo"])
    p.add_argument("--init", default="", help="continue this checkpoint exactly (LoRA, optimizer, random streams, step)")
    p.add_argument("--full-weight", type=float, default=0.0,
                   help="unpooled per-cell teacher term on covered non-photo cells, deployed last step only (0 = off)")
    p.add_argument("--rough-weight", type=float, default=0.0,
                   help="latent-grid grain: per-block cell-to-cell roughness vs the teacher, all cells, last step only")
    p.add_argument("--spec-weight", type=float, default=0.0,
                   help="latent texture spectrum per 8x8-cell block vs the teacher, all cells, last step only")
    p.add_argument("--texture-weight", type=float, default=0.0,
                   help="decoded (taew2_1) weave energy at 4/8/16 px H/V/diagonal per 64 px block vs the teacher")
    p.add_argument("--wan-viewer-probe", default="",
                   help="pass.json of a passing live_wan_viewer probe: train with the full-Wan viewer term at its frozen "
                        "coefficient on its frozen training tiles")
    p.add_argument("--chroma-weight", type=float, default=0.0,
                   help="decoded block chroma statistics vs the teacher, covered and holes apart, last step only")
    a = p.parse_args()
    if a.fine_weight and a.fine_pool is None:
        p.error("--fine-weight needs --fine-pool")
    OPTS.update(shadow_weight=a.shadow_weight, shadow_px=a.shadow_px, shadow_down=a.shadow_down, fine_pool=a.fine_pool or 0,
                fine_weight=a.fine_weight, fine_edge_gain=a.fine_edge_gain, onpolicy=a.onpolicy,
                max_chase=a.max_chase, min_chase=a.min_chase, min_photo=a.min_photo, init=a.init,
                full_weight=a.full_weight, chroma_weight=a.chroma_weight, rough_weight=a.rough_weight,
                spec_weight=a.spec_weight, texture_weight=a.texture_weight, wan_viewer_probe=a.wan_viewer_probe)
    if not a.shadow_weight:
        OPTS["shadow_px"], OPTS["shadow_down"] = DEFAULTS["shadow_px"], DEFAULTS["shadow_down"]
    if a.root is not None:
        ROOT, BANK, CHASE = a.root, a.root / "bank", a.root / "chase"
    if a.data_root is not None:
        BANK, CHASE = a.data_root / "bank", a.data_root / "chase"
    if a.audit is not None:
        AUDIT = a.audit
    ROOT.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGUSR1, L.request_stop)
    if a.action in ("train", "eval") and a.step is None:
        p.error("train and eval require --step")
    if a.action == "train":
        train(a.step)
    elif a.action == "eval":
        R.evaluate(a.step, output_root=ROOT, after_render=swap_eval, after_drive=shadow_hook)
    elif a.action == "bank":
        bank()
    else:
        self_test()


if __name__ == "__main__":
    main()
