"""Paired 832x480 CF++ cache and control interventions on the update-0 checkpoint."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import live_cft as CFT
import live_cft2 as CFT2

CF, L, E = CFT.CF, CFT.L, CFT.CF.E
ROOT = CF.RUN / "live_drift"
BASE = CFT2.PILOT / "eval/00000"
SCREEN_SCENE, SCREEN_TICKS = "scene-0043", 97
CUTS = (14, 23)
ARMS = {
    "sink1-window2": {"sink": 1, "window": 2},
    "sink0-window2": {"sink": 0, "window": 2},
    "sink0-window8": {"sink": 0, "window": 8},
    "commit005": {"commit_sigma": 0.05},
    "commit010": {"commit_sigma": 0.10},
    "scale10": {"later_scale": 1.0},
    "anchor8-trusted": {"anchor": 8},
}
DEFAULT_ARMS = [name for name in ARMS if name != "sink0-window8"]


def noise(shape, seed, live):
    eps = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    return eps.to(live.device, live.dtype)


@torch.no_grad()
def sample_plane(live, k, ctx, seed):
    shape = (1, 16, 1, ctx.shape[-2], ctx.shape[-1])
    x = noise(shape, CF.noise_seed(seed, k), live)
    schedule = live.first if k == 0 else live.later
    for i, t in enumerate(schedule):
        v = live._forward(x, t, ctx)
        clean = (x.double() - CF.sigma_of(t) * v.double()).to(v.dtype)
        if i + 1 < len(schedule):
            sigma = CF.sigma_of(schedule[i + 1])
            eps = noise(shape, CF.renoise_seed(seed, k, i), live)
            x = ((1 - sigma) * clean.float() + sigma * eps.float()).to(v.dtype)
    return clean


def encode_pixels(live, stream, rgb):
    pixels = torch.from_numpy(np.ascontiguousarray(rgb)).to(live.device).permute(3, 0, 1, 2)[None]
    return live.vs.encode(stream, pixels.float().div_(127.5).sub_(1))


@torch.no_grad()
def rollout(live, rgb, cov, seed, *, sink=1, window=8, commit_sigma=0.0, later_scale=None,
            anchor=0, anchor_coverage=None, oracle=None, cut=None, free_prefix=None, swap=None, timing=False,
            need_latents=False):
    """Keep oracle and swap interventions out of noise, positions, and the decoder prefix."""
    live.reset()
    st = live.cv.state
    original = st.sink, st.window, live.scales
    st.sink, st.window = sink, window
    timer = CF.gpu_timer() if timing else None
    rows, frames, latents = [], [], []
    try:
        for k in range(CF.n_chunks(len(rgb))):
            if L.STOP:
                raise SystemExit(75)
            ticks = np.minimum(CF.chunk_ticks(k), len(rgb) - 1)
            start = timer() if timing else 0
            src, keep = (swap[0][ticks], swap[1][ticks]) if swap is not None and k == cut else (rgb[ticks], cov[ticks])
            ctx = live.packer.pack(k, src, keep)
            if later_scale is not None and k == 1:
                live.scales = torch.full_like(live.scales, later_scale)
            if cut is not None and k < cut:
                clean = free_prefix[k].to(live.device, live.dtype)
                commit = oracle[:, :, k:k + 1].to(live.device, live.dtype) if oracle is not None else clean
            else:
                clean = sample_plane(live, k, ctx, seed)
                commit = clean
            if need_latents:
                latents.append(clean.cpu())
            if commit_sigma:
                eps = noise(commit.shape, 2**47 + CF.noise_seed(seed, k), live)
                commit = ((1 - commit_sigma) * commit.float() + commit_sigma * eps.float()).to(live.dtype)
            reanchor = bool(anchor and k and k % anchor == 0)
            if reanchor:
                # The decoder needs its peak workspace before the composite is ready to commit.
                st.krot = [None] * st.n_layers
            else:
                # Commit releases the rotated keys layer by layer before the decoder's peak allocation.
                live._forward(commit, 1000 * commit_sigma, ctx, commit=True)
            rendered = CF.to_uint8(live.vs.decode(clean))
            frames.append(rendered)
            if anchor:
                # Advance the composite encoder continuously, including planes whose slots stay generated.
                trusted = keep & anchor_coverage[ticks]
                composite = np.where(trusted[..., None], src, rendered)
                z = encode_pixels(live, "anchor", composite)
                if reanchor:
                    live._forward(z, 0, ctx, commit=True)
            if timing:
                rows.append((timer() - start) * 1000)
        return np.concatenate(frames)[:len(rgb)], rows, latents
    finally:
        st.sink, st.window, live.scales = original
        live.reset()


@torch.no_grad()
def offline_latents(drive, ref):
    """Recreate the exact stitched CausVid latent, before the original renderer's RGB decode."""
    from train_vace_sim import load_codec
    from vace_aligned import encode_context

    path = ROOT / "causvid-scene-0043-s0.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["source"] != drive["source"]:
            raise ValueError("cached offline latent has a different control")
        return saved["z"]
    device, dtype = CFT.DEVICE, CFT.DTYPE
    model, ckpt_sha = L.load_vace_with_lora(device, dtype)
    vae = load_codec(device, dtype, disable_mmap=True)
    state, _ = L.load_causvid(L.causvid_path(), CF.BIDIR.parent)
    converted = L.convert_wan_state(state)
    before = L.vace_fingerprint(model)
    L.check_swap_names(L.base_parameters(model), converted)
    L.swap_backbone(model, converted)
    if L.vace_fingerprint(model) != before:
        raise RuntimeError("offline backbone swap changed VACE")
    del state, converted
    noises, _ = E.load_noises()
    text = torch.zeros((1, 1, model.config.text_dim), device=device, dtype=dtype)
    ctx = [encode_context(vae, *clip) for clip in E.joined_inputs(*drive["variants"][True])]
    z = E.causvid_joined(model, ctx, text, noises[0], E.SCALE, 0)
    del model, ctx
    decoded = L.decode_rgb(vae, z)[:len(ref)]
    idx = drive["selected"]
    mae = float(np.abs(decoded[idx].astype(np.float32) - ref[idx]).mean())
    if mae > 2.0 or not np.isfinite(mae):
        raise RuntimeError(f"offline latent reproduction diverged from saved CausVid RGB: MAE {mae:.3f}")
    print(f"CAUSVID_LATENT_PARITY rgb_mae={mae:.4f}", flush=True)
    # Only the prefix is needed on subsequent attempts.
    z = z[:, :, :max(CUTS)].cpu().contiguous()
    L.atomic_torch_save(dict(z=z, source=drive["source"], rgb_mae=mae, warm_sha256=ckpt_sha), path)
    return z


def baselines(scene, seed, drive):
    checkpoint = CFT2.PILOT / "checkpoint-00000.pt"
    expected = dict(checkpoint=L.sha256_file(checkpoint), seed=seed, source=drive["source"], wh=list(CF.WH))
    base = CFT.read_render(BASE / f"{scene}-seed{seed}.pt", drive, CF.WH, expected)
    ref = CFT.read_render(CF.BIDIR / CF.BIDIR_ARMS[seed] / f"{scene}.pt", drive, CF.WH)
    return base, ref


def summarize(frames, drive, ego, rows=(), eviction=9):
    n = len(frames)
    control, cover = drive["variants"][False]
    sel, cover = drive["selected"][:n], cover[:n] & ~ego
    metrics = CFT.measured(frames, sel, control[:n], cover)
    cover &= sel[:, None, None]
    # The first new chunk with a full prior cache is still before the first eviction.
    i = 4 * (eviction + 1) - 3
    metrics["post_eviction_covered_mae"] = error(frames, control[:n], cover, slice(i, None))
    if len(rows) > eviction + 1:
        metrics["post_eviction_chunk_p95_ms"] = float(np.percentile(rows[eviction + 1:], 95))
    return metrics


def error(frames, control, cover, ticks):
    mask = cover[ticks]
    return float(np.abs(frames[ticks].astype(np.float32)[mask] - control[ticks][mask]).mean()) if mask.any() else None


def grid(path, panels, ticks, title):
    tiles = [L.tile(frame[tick], f"t{tick:03d} | {label}") for tick in ticks for label, frame in panels]
    L.grid(tiles, len(panels), title).save(path)


def video(path, scene, title, selected, panels, tick_offset=0):
    from PIL import Image

    def frames():
        for i, shown in L.held_indices(selected):
            tiles = []
            for label, rgb in panels:
                thumb = Image.fromarray(rgb[shown]).resize((416, 240), Image.Resampling.LANCZOS)
                tiles.append(L.tile(np.asarray(thumb), label))
            yield L.grid(tiles, min(4, len(tiles)), f"{scene} | {title} | tick {i + tick_offset}")

    L.write_mp4(frames(), path)


def build_live(root):
    live, sha = CFT.build(root, CF.WH)
    expected = CFT.provenance(live, sha)
    path = CFT2.PILOT / "checkpoint-00000.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["step"] != 0 or any(checkpoint["identity"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"{path}: update-0 checkpoint identity differs")
    CFT.restore_lora(live.model, checkpoint["lora"])
    live.packer.precompute_zero(CF.ZERO_TABLE)
    return live


def oracle_screen(live, a, b, base, z, ego):
    n = SCREEN_TICKS
    rgb, cov = (v[:n] for v in a["variants"][True])
    target, ac = a["variants"][False]
    wrong, bc = b["variants"][False]
    target, wrong = target[:n], wrong[:n]
    common = ac[:n] & bc[:n] & ~ego & (a["selected"][:n] & b["selected"][:n])[:, None, None]
    free, rows, prefix = rollout(live, rgb, cov, 0, timing=True, need_latents=True)
    sel = a["selected"][:n]
    parity = float(np.abs(free[sel].astype(np.float32) - base[:n][sel]).mean())
    # Compare the deployed sampler within the slice. The published A6000 replay may diverge after many updates.
    verify_ticks = 17
    deployed, deployed_latents, _ = live.run(rgb[:verify_ticks], cov[:verify_ticks], verify_ticks, "buffered", 0)
    local_parity = float(np.abs(free[:verify_ticks].astype(np.float32) - deployed).mean())
    if local_parity > .5 or not all(torch.equal(x, y.float()) for x, y in zip(deployed_latents, prefix)):
        raise RuntimeError(f"oracle replay differs from deployed sampler on the same GPU: MAE {local_parity:.3f}")
    print(f"BASELINE_PARITY same_device_rgb_mae={local_parity:.4f} published_rgb_mae={parity:.4f}", flush=True)
    L.atomic_json(summarize(free, a, ego, rows) | {"baseline_replay_rgb_mae": parity,
                  "same_device_deployed_rgb_mae": local_parity, "same_device_parity_ticks": verify_ticks},
                  ROOT / "baseline.json")
    shown_a = np.where(cov[..., None], rgb, 0)
    shown_b = np.where(b["variants"][True][1][:n, ..., None], b["variants"][True][0][:n], 0)
    swap = b["variants"][True]
    report = {}
    for k in CUTS:
        stop = min(n, 4 * (k + 3) + 1)
        renders = {"free": free[:stop]}
        for label, kw in (("oracle", {"oracle": z}), ("free-swap", {"swap": swap}),
                          ("oracle-swap", {"oracle": z, "swap": swap})):
            renders[label] = rollout(live, rgb[:stop], cov[:stop], 0, cut=k, free_prefix=prefix, **kw)[0]
        start = CF.chunk_ticks(k)[0]
        assert np.array_equal(renders["free-swap"][:start], renders["free"][:start])
        assert np.array_equal(renders["oracle"][:start], renders["free"][:start])
        assert np.array_equal(renders["oracle-swap"][:start], renders["oracle"][:start])
        per_arm = {}
        for label, f in renders.items():
            per_arm[label] = [
                dict(plane=j, tick_range=list(CF.chunk_ticks(j)), pixels=int(common[CF.chunk_ticks(j)].sum()),
                     vs_original=error(f, target, common, CF.chunk_ticks(j)),
                     vs_swapped=error(f, wrong, common, CF.chunk_ticks(j)),
                     vs_current_control=error(f, wrong if label.endswith("swap") and j == k else target,
                                              common, CF.chunk_ticks(j)))
                for j in range(k, CF.n_chunks(stop))
            ]
        report[k] = per_arm
        panels = [("Original control", shown_a), ("Swap control", shown_b), *renders.items()]
        grid(ROOT / f"oracle-plane{k}.png", panels, [start, 4 * k], f"{SCREEN_SCENE} | history and control swap")
        video(ROOT / f"oracle-plane{k}.mp4", SCREEN_SCENE, f"plane {k} intervention",
              a["selected"][start - 4:stop], [(label, f[start - 4:stop]) for label, f in panels], tick_offset=start - 4)
        print(f"ORACLE plane={k} {json.dumps({label: data[0] for label, data in per_arm.items()})}", flush=True)
    L.atomic_json(report, ROOT / "oracle.json")


def render_arm(live, scene, seed, drive, ego, name, n, out):
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{scene}-seed{seed}-{name}.json"
    if path.is_file():
        return json.loads(path.read_text())
    rgb, cov = (v[:n] for v in drive["variants"][True])
    base, ref = (f[:n] for f in baselines(scene, seed, drive))
    start = perf_counter()
    spec = ARMS[name].copy()
    if spec.get("anchor"):
        path_to_control = E.CONTROL / "rgb" / f"{scene}_s0.pt"
        raw = torch.load(path_to_control, map_location="cpu", weights_only=True, mmap=True)
        # The held-out chase export has opacity and tick validity. Use these for re-anchoring.
        trusted = (raw["alpha"][:n].float().numpy() >= .5) & drive["selected"][:n, None, None]
        spec["anchor_coverage"] = trusted | ego
    frames, rows, _ = rollout(live, rgb, cov, seed, timing=True, **spec)
    eviction = spec.get("sink", 1) + spec.get("window", 8)
    stats = summarize(frames, drive, ego, rows, eviction)
    selected = drive["selected"][:n]
    panels = [("Control", np.where(cov[..., None], rgb, 0)), ("CausVid", ref), ("Update 0", base), (name, frames)]
    visits = np.flatnonzero(selected)
    picks = sorted(set(np.linspace(0, len(visits) - 1, 7, dtype=int)))
    grid(path.with_suffix(".png"), panels, visits[picks], f"{scene} | seed {seed}")
    video(path.with_suffix(".mp4"), scene, f"seed {seed} | {name}", selected, panels)
    result = dict(scene=scene, seed=seed, n=n, arm=name,
                  baseline=summarize(base, drive, ego, eviction=eviction),
                  causvid=summarize(ref, drive, ego, eviction=eviction), candidate=stats)
    L.atomic_json(result, path)
    print(f"ARM {scene} seed={seed} {name} late_mae={stats['late_covered_mae']:.3f} "
          f"chunk_p95={stats['post_eviction_chunk_p95_ms']:.1f}ms time={perf_counter() - start:.1f}s", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("screen", "oracle", "full"))
    p.add_argument("--winner", choices=ARMS)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=DEFAULT_ARMS)
    args = p.parse_args()
    if args.stage == "full" and args.winner is None:
        p.error("full requires --winner")
    ROOT.mkdir(parents=True, exist_ok=True)
    sprite = E.load_sprite()
    ego = E.sprite_keep(sprite)
    drives = {scene: E.drive_inputs(scene, sprite) for scene in CF.SCENES}
    a = drives[SCREEN_SCENE]
    if args.stage == "oracle":
        base, ref = baselines(SCREEN_SCENE, 0, a)
        z = offline_latents(a, ref)
        gc.collect()
        torch.cuda.empty_cache()
    model_root = ROOT / args.stage / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    live = build_live(model_root)
    if args.stage == "oracle":
        b = next(d for scene, d in drives.items() if scene != SCREEN_SCENE)
        oracle_screen(live, a, b, base, z, ego)
    elif args.stage == "screen":
        for name in args.arms:
            render_arm(live, SCREEN_SCENE, 0, a, ego, name, SCREEN_TICKS, ROOT / "screen")
    else:
        for scene, drive in drives.items():
            for seed in CF.BIDIR_ARMS:
                render_arm(live, scene, seed, drive, ego, args.winner, len(drive["selected"]), ROOT / "full")


if __name__ == "__main__":
    main()
