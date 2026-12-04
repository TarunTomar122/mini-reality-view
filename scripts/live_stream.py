"""Streaming version of the offline CausVid renderer (live backup route that keeps today's look).

Offline renderer (scripts/live_egoctl.py, arm c_cv3_zeros_s13_egoctl): CausVid bidirectional checkpoint 2 backbone, OUR VACE
branch + LoRA runs/realook/fit-warm3e5/checkpoint-03000.pt, 3 steps [1000, 757, 522], zero text, VACE x1.3, our car
composited into the control as KEEP, 832x480, 17-frame windows every 8 frames. It denoises ALL windows together and
averages the shared slots (window k slots 3:5 == window k+1 slots 1:3) at every step, so it needs the whole drive.

Streaming (this file): the same windows, the same noises (window 0 = noise 0, window k = seed noise_id * 100003 + k, the
same re-noise draws), but one window per ADVANCE, in order, with bounded lookahead:
  * window 0 (frames 0..16) is denoised alone and all 17 frames are shown;
  * window k >= 1 (frames 8k..8k+16) needs only 8 new frames; its slots 1:3 (frames 8k+1..8k+8) are what window k-1
    already showed: they are FROZEN (their x0 is replaced by window k-1's final x0 at every step, never averaged), and
    only slots 3:5 (frames 8k+9..8k+16) are new and shown;
  * the decode is the Wan VAE run one latent at a time with its causal cache kept between advances, which equals the
    offline whole-drive decode of the same latents.
Variants (how the frozen slots enter window k; all freeze x0 slots 1:3):
  renoise   x_t of slots 1:3 = the FINAL frozen x0 re-noised with the shared draw (falls out of the x0 replacement)
  replay    x_t of slots 1:3 = exactly window k-1's own x_t at slots 3:5 at that step (the offline initial condition)
  keepout   renoise + the shown frames 8k..8k+8 replace the splat control of window k's first 9 frames as KEEP pixels
Lookahead: window k needs frames up to 8k+16, i.e. it shows frames 8k+9..8k+16 once frame 8k+16 exists. At 10 Hz an
advance has 800 ms of compute; the first window needs 1.7 s of input (frames 0..16).

Speed levers (bench; the streaming loop, scene-0234; exact unless marked):
  zr       the VACE "reactive" stream (video * hole mask) is all zeros by construction (encode_context zero-fills the
           holes first), so its VAE encode is one constant: computed once (checked bit-equal to encode_context)
  bench    cudnn.benchmark for the VAE 3D convs
  graphs   the 5-latent DiT forward captured as one CUDA graph (static shapes; output checked vs eager)
  cdit     torch.compile of the 30 DiT + 15 VACE blocks (rounding-level change)
  cvae     torch.compile of the Wan VAE encoder / decoder (rounding-level change)
  merge    LoRA merged into the base weights (rounding-level change)
  tae      LABELLED, CHANGES THE LOOK SLIGHTLY: tiny decoder taew2_1 (madebyollin/taehv, MIT; ~32 dB vs Wan decode)

  python scripts/live_stream.py render|bench|report|self-test [--root ROOT] [--scenes a,b] [--arms x,y]
(slurm/realook_stream.sh; outputs ROOT/frames/*.pt, ROOT/timing.json, ROOT/compare/)
"""
import argparse
import json
from pathlib import Path
import signal
import sys
from time import perf_counter

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
for entry in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))

import live_egoctl as E  # noqa: E402
import live_step1 as L  # noqa: E402

RUN = Path("runs/realook")
DEFAULT_ROOT = RUN / "live_stream"
SCENES = ("scene-0234", "scene-0043")
ARM = "c_cv3_zeros_s13_egoctl"          # ego KEEP, noise 0 (seed 0), checkpoint 03000
OFFLINE_STORED = RUN / "live_egoctl_carft/arms" / ARM / "{scene}.pt"   # the 03 Dec offline render (other GPU)
FRAMES, STRIDE, FPS = E.FRAMES, E.STRIDE, 10
VARIANTS = ("renoise", "replay", "keepout")
TAE = ("hf/tae/taew2_1_github.pth", "taew2_1", "d26151e76cdc2c9424bef988de874b33d9a53f30ef3060cd556c429c469c797e")
BENCH_SCENE = "scene-0234"
WARM_ADVANCES = 4


def lever(**kw):
    spec = dict(zr=False, bench=False, graphs=False, cdit=False, cvae=False, merge=False, dec="wan")
    assert set(kw) <= set(spec), kw
    return spec | kw


LEVERS = {   # order matters: merge changes the weights in place, so merged arms run last
    "exact": lever(),
    "zr": lever(zr=True),
    "zr_bench": lever(zr=True, bench=True),
    "graphs": lever(zr=True, bench=True, graphs=True),
    "cdit": lever(zr=True, bench=True, cdit=True),
    "graphs_cdit": lever(zr=True, bench=True, graphs=True, cdit=True),
    "graphs_cdit_cvae": lever(zr=True, bench=True, graphs=True, cdit=True, cvae=True),
    "tae": lever(zr=True, bench=True, graphs=True, cdit=True, dec="tae"),
    "merge": lever(zr=True, bench=True, graphs=True, cdit=True, cvae=True, merge=True),
    "merge_tae": lever(zr=True, bench=True, graphs=True, cdit=True, merge=True, dec="tae"),
}


def describe(spec):
    parts = [name for name in ("zr", "bench", "graphs", "cdit", "cvae", "merge") if spec[name]]
    return " + ".join(parts + (["tiny decoder"] if spec["dec"] == "tae" else [])) or "plain eager"


# ------------------------------------------------------------------------------------------------------------ codec
class Encoder:
    """vace_aligned.encode_context for one 17-frame window, optionally with the constant reactive stream cached."""

    def __init__(s, vae):
        s.vae, s.react, s.cache_react = vae, None, False

    @torch.no_grad()
    def __call__(s, rgb, coverage):
        from diffusers import WanVACEPipeline
        from mrv.wan_cond import vae_stats
        from vace_aligned import encode_context

        if not s.cache_react:
            return encode_context(s.vae, rgb, coverage)
        vae = s.vae
        h, w = rgb.shape[1:3]
        video = torch.from_numpy(np.ascontiguousarray(rgb)).to(vae.device).permute(3, 0, 1, 2)[None].float()
        video = video.div_(127.5).sub_(1)
        mask = torch.from_numpy(~coverage).to(vae.device)[None, None].float()
        video.masked_fill_(mask.bool(), 0)
        dtype = vae.dtype
        mean, std = vae_stats(vae, vae.device)
        inv = 1.0 / std
        m = torch.where(mask > 0.5, 1.0, 0.0).to(dtype)
        video = video.to(dtype)
        inactive = vae.encode(video * (1 - m)).latent_dist.mode()
        inactive = ((inactive.float() - mean) * inv).to(dtype)
        if s.react is None:
            react = vae.encode(video * m).latent_dist.mode()   # all zeros: the same for every window
            s.react = ((react.float() - mean) * inv).to(dtype)
        codec = argparse.Namespace(vae=vae, vae_scale_factor_temporal=4, vae_scale_factor_spatial=8,
                                   transformer=argparse.Namespace(config=argparse.Namespace(patch_size=(1, 2, 2))))
        latents = torch.cat([inactive, s.react], dim=1)
        packed = WanVACEPipeline.prepare_masks(codec, mask, reference_images=[[]]).to(latents)
        context = torch.cat((latents, packed), dim=1)
        if context.shape != (1, 96, 5, h // 8, w // 8):
            raise ValueError(f"bad context {tuple(context.shape)}")
        return context


class WanStreamDecoder:
    """AutoencoderKLWan._decode split per latent with the causal cache kept (mrv.wan_cond.wan_decode's dtype path)."""

    def __init__(s, vae):
        from mrv.wan_cond import vae_stats

        s.vae = vae
        s.mean, s.std = vae_stats(vae, vae.device)
        s.reset()

    def reset(s):
        s.cache, s.n = [None] * s.vae._cached_conv_counts["decoder"], 0

    @torch.no_grad()
    def __call__(s, z):
        """normalised latents [1, 16, L, h, w] -> uint8 [F, H, W, 3] on the GPU"""
        p = next(s.vae.parameters())
        x = s.vae.post_quant_conv((z.float() * s.std + s.mean).to(p.dtype))
        out = []
        for i in range(x.shape[2]):
            out.append(s.vae.decoder(x[:, :, i:i + 1], feat_cache=s.cache, feat_idx=[0], first_chunk=s.n == 0))
            s.n += 1
        rgb = torch.cat(out, 2).clamp(-1, 1).float().clamp(-1, 1)
        return rgb[0].permute(1, 2, 3, 0).add(1).mul(127.5).round().byte()


class TaeStreamDecoder:
    """taehv run one latent at a time, MemBlock memories carried (scripts/live_fast.ChunkTAE.decode, non-raw)."""

    def __init__(s, device):
        import taehv

        s.taehv = taehv
        path, arch, sha = TAE
        if L.sha256_file(Path(path)) != sha:
            raise ValueError(f"{path}: sha256 mismatch")
        s.tae = taehv.TAEHV(checkpoint_path=path, arch_name=arch).to(device, torch.float16).eval().requires_grad_(False)
        s.reset()

    def reset(s):
        s.mem, s.n = {}, 0

    def _apply(s, x):
        for i, b in enumerate(s.tae.decoder):
            if isinstance(b, (s.taehv.MemBlock, s.taehv.SuperMemBlock)):
                prev = s.mem.get(i)
                past = torch.cat([torch.zeros_like(x[:1]) if prev is None else prev, x[:-1]], 0)
                s.mem[i] = x[-1:].clone()
                x = b(x, past)
            else:
                x = b(x)
        return x

    @torch.no_grad()
    def __call__(s, z):
        out = []
        for i in range(z.shape[2]):
            x = s._apply(z[0, :, i][None].to(torch.float16))
            if s.n == 0:
                x = x[s.tae.frames_to_trim:]
            s.n += 1
            out.append(s.tae.postprocess_output_frames(x))
        x = torch.cat(out, 0)
        return x.mul(255).round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1)


# ------------------------------------------------------------------------------------------------------------ DiT
class Forward:
    """v = model(x, t, ctx) with switchable levers (eager / CUDA graph / compiled blocks / merged LoRA)."""

    def __init__(s, model, text, scale):
        s.model, s.text = model, text
        dev, dtype = text.device, text.dtype
        s.scales = torch.full((len(model.config.vace_layers),), float(scale), dtype=dtype, device=dev)
        s.graphs, s.graph_on, s.compiled, s.merged = {}, False, {}, False
        s.tt = {int(t): torch.tensor([int(t)], dtype=torch.long, device=dev) for t in L.CAUSVID_TIMESTEPS}
        s.graph_check = {}

    def eager(s, x, t, ctx):
        return s.model(hidden_states=x, timestep=s.tt[int(t)], encoder_hidden_states=s.text, control_hidden_states=ctx,
                       control_hidden_states_scale=s.scales, return_dict=False)[0]

    def set_compile(s, on):
        for b in list(s.model.blocks) + list(s.model.vace_blocks):
            if on:
                if id(b) not in s.compiled:
                    s.compiled[id(b)] = torch.compile(b._call_impl, dynamic=False)
                b._compiled_call_impl = s.compiled[id(b)]
            else:
                b._compiled_call_impl = None

    @torch.no_grad()
    def set_merge(s, on=True):
        """merge the LoRA into the base weights, or undo it EXACTLY (the base weights saved on the CPU are restored:
        peft's unmerge is not bit-exact in bf16), so a merged arm never leaks into a later unmerged one"""
        if on == s.merged:
            return
        from peft.tuners.tuners_utils import BaseTunerLayer
        layers = [m for m in s.model.modules() if isinstance(m, BaseTunerLayer)]
        if on:
            s.saved_base = [m.get_base_layer().weight.detach().to("cpu", copy=True) for m in layers]
            for m in layers:
                m.merge()
        else:
            for m in layers:
                m.unmerge()
            for m, w in zip(layers, s.saved_base):
                m.get_base_layer().weight.copy_(w)
            s.saved_base = None
        s.merged = on

    def configure(s, spec):
        s.set_compile(spec["cdit"])
        s.set_merge(spec["merge"])
        key = (spec["cdit"], s.merged)
        for k in list(s.graphs):
            if k != key:
                del s.graphs[k]
        torch.cuda.empty_cache()
        s.graph_on, s.key = spec["graphs"], key

    @torch.no_grad()
    def capture(s, x, ctx):
        sx, sc, st = x.clone(), ctx.clone(), s.tt[1000].clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                s.model(hidden_states=sx, timestep=st, encoder_hidden_states=s.text, control_hidden_states=sc,
                        control_hidden_states_scale=s.scales, return_dict=False)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = s.model(hidden_states=sx, timestep=st, encoder_hidden_states=s.text, control_hidden_states=sc,
                          control_hidden_states_scale=s.scales, return_dict=False)[0]
        s.graphs[s.key] = (graph, sx, sc, st, out)
        # check: graph replay == eager on these inputs
        sx.copy_(x), sc.copy_(ctx), st.copy_(s.tt[757])
        graph.replay()
        ref = s.eager(x, 757, ctx)
        s.graph_check[str(s.key)] = float((out.float() - ref.float()).abs().max())

    @torch.no_grad()
    def __call__(s, x, t, ctx):
        if not s.graph_on:
            return s.eager(x, t, ctx)
        if s.key not in s.graphs:
            s.capture(x, ctx)
        graph, sx, sc, st, out = s.graphs[s.key]
        sx.copy_(x)
        sc.copy_(ctx)
        st.copy_(s.tt[int(t)])
        graph.replay()
        return out


# ------------------------------------------------------------------------------------------------------------ stream
def window_noise(noise, noise_id, k, device, dtype):
    """window k's starting noise and its two re-noise draws, exactly as live_egoctl.causvid_joined draws them"""
    shape = tuple(noise.shape)
    z = noise if k == 0 else torch.randn(shape, generator=torch.Generator().manual_seed(noise_id * E.WINDOW_SEED + k))
    eps = [torch.randn(shape, generator=torch.Generator().manual_seed(E.renoise_seed(noise_id, step, k)))
           for step in range(len(L.CAUSVID_TIMESTEPS) - 1)]
    return z.to(device, dtype).clone(), [e.to(device, dtype) for e in eps]


@torch.no_grad()
def denoise_window(fwd, ctx, z, eps, k, prev, variant, timesteps=L.CAUSVID_TIMESTEPS):
    """One window. prev (k >= 1): window k-1's record {x: its x_t at slots 3:5 per step, eps: its draws at slots 3:5,
    x0: its final x0 at slots 3:5}. Returns (final x0 [1, 16, 5, h, w], this window's record)."""
    x = z
    if k:
        x[:, :, 1:3] = prev["x"][0]
    rec = {"x": [], "eps": []}
    x0 = None
    for step, t in enumerate(timesteps):
        if L.STOP:
            return None, None
        if k and variant == "replay":
            x[:, :, 1:3] = prev["x"][step]
        rec["x"].append(x[:, :, 3:5].clone())
        sigma = L.causvid_sigma(t)
        v = fwd(x, t, ctx)
        x0 = (x.double() - sigma * v.double()).to(v.dtype)
        if k:
            x0[:, :, 1:3] = prev["x0"]
        if step + 1 < len(timesteps):
            nxt = L.causvid_sigma(timesteps[step + 1])
            e = eps[step].clone()
            if k:
                e[:, :, 1:3] = prev["eps"][step]
            rec["eps"].append(e[:, :, 3:5].clone())
            x = ((1 - nxt) * x0.float() + nxt * e.float()).to(e.dtype)
    rec["x0"] = x0[:, :, 3:5].clone()
    return x0, rec


def keepout_window(rgb, coverage, shown, k):
    """window k's control with frames 8k..8k+8 replaced by the frames already shown, all KEEP"""
    rgb, coverage = rgb.copy(), coverage.copy()
    rgb[:STRIDE + 1] = np.stack(shown[STRIDE * k:STRIDE * k + STRIDE + 1])
    coverage[:STRIDE + 1] = True
    return rgb, coverage


@torch.no_grad()
def stream_drive(fwd, encoder, decoder, windows, noise, noise_id, variant, limit=None, cpu_frames=True):
    """Run the windows one advance at a time. -> (frames list of uint8 [H, W, 3] (numpy, or GPU tensors), per-advance
    stage times in ms, latents list). Stages are synced, so the times add up to the advance's compute."""
    decoder.reset()
    device, dtype = fwd.text.device, fwd.text.dtype
    shown, rows, prev, latents = [], [], None, []
    for k, (rgb, coverage) in enumerate(windows[:limit]):
        if L.STOP:
            break
        L.sync()
        t0 = perf_counter()
        if variant == "keepout" and k:
            rgb, coverage = keepout_window(rgb, coverage, shown, k)
        ctx = encoder(rgb, coverage)
        L.sync()
        t1 = perf_counter()
        z, eps = window_noise(noise, noise_id, k, device, dtype)
        L.sync()
        t2 = perf_counter()
        x0, prev = denoise_window(fwd, ctx, z, eps, k, prev, variant)
        if x0 is None:
            break
        L.sync()
        t3 = perf_counter()
        new = x0 if k == 0 else x0[:, :, 3:5]
        latents.append(new)
        frames = decoder(new)
        if cpu_frames:
            frames = frames.cpu().numpy()
        L.sync()
        t4 = perf_counter()
        shown.extend(list(frames))
        rows.append({"k": k, "encode": 1e3 * (t1 - t0), "noise": 1e3 * (t2 - t1), "denoise": 1e3 * (t3 - t2),
                     "decode": 1e3 * (t4 - t3), "total": 1e3 * (t4 - t0), "frames": len(frames)})
    return shown, rows, latents


def schedule(totals_ms, fps=FPS):
    """10 Hz replay of one GPU working the advances in order: window k can start once frame 8k+16 is captured
    (t = (8k+16)/fps) and the previous advance is done. Delay = when a frame is ready minus when it was captured."""
    done, rows = 0.0, []
    for k, c in enumerate(totals_ms):
        last = STRIDE * k + FRAMES - 1
        first = 0 if k == 0 else last - STRIDE + 1
        arrive = last / fps
        start = max(arrive, done)
        done = start + c / 1e3
        rows.append({"k": k, "ready_s": done, "queue_s": start - arrive, "oldest_frame_delay_s": done - first / fps,
                     "newest_frame_delay_s": done - last / fps})
    steady = rows[1:] or rows
    return {"first_window_input_s": (FRAMES - 1) / fps, "first_frames_ready_s": rows[0]["ready_s"],
            "display_delay_s": max(r["oldest_frame_delay_s"] for r in steady),
            "display_delay_start_s": steady[0]["oldest_frame_delay_s"],
            "display_delay_end_s": steady[-1]["oldest_frame_delay_s"],
            "queue_start_s": steady[0]["queue_s"], "queue_end_s": steady[-1]["queue_s"], "advances": len(rows),
            # keeps up = the backlog left by the first window does not grow (it shrinks when an advance < 800 ms)
            "keeps_up": steady[-1]["queue_s"] <= steady[0]["queue_s"] + 1e-9}


def summary(rows, key):
    vals = [r[key] for r in rows if r["k"] >= 1]
    if not vals:
        return None
    return {"p50": float(np.percentile(vals, 50)), "p95": float(np.percentile(vals, 95)),
            "mean": float(np.mean(vals)), "n": len(vals)}


def timing_block(rows):
    out = {key: summary(rows, key) for key in ("encode", "noise", "denoise", "decode", "total")}
    out["first_window_ms"] = rows[0]["total"] if rows else None
    out["schedule"] = schedule([r["total"] for r in rows])
    p50 = out["total"]["p50"] if out["total"] else None
    out["new_frames_per_s_p50"] = STRIDE / (p50 / 1e3) if p50 else None
    return out


# ------------------------------------------------------------------------------------------------------------ setup
def build(device, root):
    """live_egoctl.render's model setup: VAE, VACE + LoRA 03000, CausVid backbone swap, zero text."""
    import train_vace_sim
    from realook_composite import verify_stamp

    L.check_env()
    dtype = torch.bfloat16 if L.on_gpu() else torch.float32
    verify_stamp(E.SPRITE_STAMP)
    sprite = E.load_sprite()
    noises, noise_sha = E.load_noises()
    ck = E.CHECKPOINTS["warm3e5-03000"]
    vae = train_vace_sim.load_codec(device, dtype, disable_mmap=True)
    model, ck_sha = L.load_vace_with_lora(device, dtype, path=ck["path"], size=ck["size"], step=ck["step"])
    text = torch.zeros((1, 1, model.config.text_dim), dtype=dtype, device=device)
    state, _ = L.load_causvid(L.causvid_path(), root)
    converted = L.convert_wan_state(state)
    L.check_swap_names(L.base_parameters(model), converted)
    before = L.vace_fingerprint(model)
    L.swap_backbone(model, converted)
    del state, converted
    if L.vace_fingerprint(model) != before:
        raise RuntimeError("the backbone swap changed the VACE branch")
    return dict(vae=vae, model=model, text=text, sprite=sprite, noise=noises[0], noise_sha=noise_sha[0],
                checkpoint_sha=ck_sha, dtype=dtype)


def drive(scene, sprite):
    d = E.drive_inputs(scene, sprite)
    rgb, coverage = d["variants"][True]   # our car in the control as KEEP
    n = len(d["selected"])
    return dict(n=n, selected=d["selected"], windows=E.joined_inputs(rgb, coverage), ticks=d["raw"]["ticks"].tolist())


def control_digest(dv):
    """the control frames + coverage the windows hold (so a re-rendered control never reuses old timings)"""
    import hashlib

    h = hashlib.sha256(json.dumps(dv["ticks"]).encode())
    for rgb, cov in dv["windows"]:
        h.update(rgb.tobytes())
        h.update(np.packbits(cov).tobytes())
    return h.hexdigest()


def identity(scene, variant, m):
    return {"scene": scene, "variant": variant, "arm": ARM, "noise_sha256": m["noise_sha"],
            "checkpoint_sha256": m["checkpoint_sha"], "causvid_sha256": L.CAUSVID_SHA256, "dtype": str(m["dtype"]),
            "code": L.sha256_file(Path(__file__)), "egoctl_code": L.sha256_file(Path(E.__file__))}


def save_frames(path, frames, n, selected, ident, extra=None):
    out = np.stack(frames[:n]).copy()
    out[~selected] = 0
    L.atomic_torch_save({"rgb": torch.from_numpy(out), "rendered": torch.from_numpy(selected.copy()),
                         "identity": ident} | (extra or {}), path)


def load_frames(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    rgb = d["rgb"]
    if rgb.shape[-1] != 3:
        rgb = rgb.permute(0, 2, 3, 1)
    return rgb.numpy(), d["rendered"].numpy().astype(bool)


# ------------------------------------------------------------------------------------------------------------ render
@torch.no_grad()
def render(a):
    from vace_aligned import encode_context

    device = torch.device(L.DEVICE)
    root = a.root
    m = build(device, root)
    timing_path = root / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    timing.update(gpu=L.gpu_label(device), torch=torch.__version__, render_wh=list(E.WH))
    timing.setdefault("render", {})
    checks = timing.setdefault("checks", {})
    fwd = Forward(m["model"], m["text"], E.SCALE)
    encoder = Encoder(m["vae"])
    decoder = WanStreamDecoder(m["vae"])
    for scene in a.scenes:
        dv = drive(scene, m["sprite"])
        n, windows = dv["n"], dv["windows"]
        # exactness checks on this drive's window 0
        encoder.cache_react, encoder.react = True, None
        fast = encoder(*windows[0])
        ref = encode_context(m["vae"], *windows[0])
        checks[f"zr_encode_equal_{scene}"] = bool(torch.equal(fast, ref))
        print(f"CHECK zr encode equal ({scene}): {checks[f'zr_encode_equal_{scene}']}", flush=True)
        encoder.cache_react = checks[f"zr_encode_equal_{scene}"]
        # offline joined (the reference look), on this GPU
        path = root / "frames" / f"offline_{scene}.pt"
        ident = identity(scene, "offline", m)
        if not L.reusable(path, ident):
            L.sync()
            t0 = perf_counter()
            contexts = [encode_context(m["vae"], *w) for w in windows]
            L.sync()
            t1 = perf_counter()
            latent = E.causvid_joined(m["model"], contexts, m["text"], m["noise"], E.SCALE, 0)
            L.sync()
            t2 = perf_counter()
            frames = L.decode_rgb(m["vae"], latent)
            L.sync()
            t3 = perf_counter()
            # streaming decode of the same latent == offline decode?
            decoder.reset()
            parts = [decoder(latent[:, :, :5])] + [decoder(latent[:, :, i:i + 2]) for i in range(5, latent.shape[2], 2)]
            sd = torch.cat(parts).cpu().numpy()
            checks[f"stream_decode_max_abs_{scene}"] = int(np.abs(sd.astype(int) - frames.astype(int)).max())
            print(f"CHECK stream decode vs offline decode ({scene}): max |diff| {checks[f'stream_decode_max_abs_{scene}']}",
                  flush=True)
            del contexts, parts, sd
            save_frames(path, list(frames), n, dv["selected"], ident)
            timing["render"][f"offline_{scene}"] = {"encode_s": t1 - t0, "denoise_s": t2 - t1, "decode_s": t3 - t2,
                                                    "windows": len(windows)}
            L.atomic_json(timing, timing_path)
        for variant in a.variants:
            path = root / "frames" / f"{variant}_{scene}.pt"
            ident = identity(scene, variant, m)
            if L.reusable(path, ident):
                continue
            if scene == a.scenes[0] and variant == a.variants[0]:
                stream_drive(fwd, encoder, decoder, windows, m["noise"], 0, variant, limit=2)   # warm-up
            shown, rows, _ = stream_drive(fwd, encoder, decoder, windows, m["noise"], 0, variant)
            if L.STOP:
                break
            save_frames(path, shown, n, dv["selected"], ident)
            timing["render"][f"{variant}_{scene}"] = {"rows": rows} | timing_block(rows)
            t = timing["render"][f"{variant}_{scene}"]
            print(f"STREAM {variant} {scene}: advance p50 {t['total']['p50']:.0f} ms p95 {t['total']['p95']:.0f} ms "
                  f"(encode {t['encode']['p50']:.0f}, denoise {t['denoise']['p50']:.0f}, decode {t['decode']['p50']:.0f})",
                  flush=True)
            L.atomic_json(timing, timing_path)
        if L.STOP:
            break
    timing["peak_reserved_gib_render"] = torch.cuda.max_memory_reserved(device) / 2**30 if L.on_gpu() else None
    L.atomic_json(timing, timing_path)
    if L.STOP:
        raise SystemExit("STOPPED: rerun to resume")
    print("RENDER_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ bench
@torch.no_grad()
def bench(a):
    device = torch.device(L.DEVICE)
    root = a.root
    m = build(device, root)
    timing_path = root / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    gpu = L.gpu_label(device)
    timing.update(gpu=gpu, torch=torch.__version__, render_wh=list(E.WH))
    arms = timing.setdefault("bench", {})
    dv = drive(BENCH_SCENE, m["sprite"])
    windows = dv["windows"]
    fwd = Forward(m["model"], m["text"], E.SCALE)
    encoder = Encoder(m["vae"])
    wan_dec = WanStreamDecoder(m["vae"])
    tae_dec = None
    base_frames = None
    vae = m["vae"]
    plain = {"enc": vae.encoder._call_impl, "dec": vae.decoder._call_impl}
    compiled_vae = {}
    for name in a.arms:
        spec = LEVERS[name]
        key = {"spec": spec, "variant": a.variant, "scene": BENCH_SCENE, "advances": a.advances, "gpu": gpu,
               "code": L.sha256_file(Path(__file__)), "egoctl_code": L.sha256_file(Path(E.__file__)),
               "control": control_digest(dv)}
        if name in arms and arms[name].get("key") == key and "error" not in arms[name]:
            print(f"REUSED {name}", flush=True)   # only when every setting, the code, GPU and variant match
            continue
        try:
            torch.backends.cudnn.benchmark = spec["bench"]
            encoder.cache_react, encoder.react = spec["zr"], None
            if spec["cvae"]:
                if not compiled_vae:
                    compiled_vae["enc"] = torch.compile(plain["enc"], dynamic=False)
                    compiled_vae["dec"] = torch.compile(plain["dec"], dynamic=False)
                vae.encoder._compiled_call_impl, vae.decoder._compiled_call_impl = compiled_vae["enc"], compiled_vae["dec"]
            else:
                vae.encoder._compiled_call_impl = vae.decoder._compiled_call_impl = None
            fwd.configure(spec)
            if spec["dec"] == "tae" and tae_dec is None:
                tae_dec = TaeStreamDecoder(device)
            decoder = tae_dec if spec["dec"] == "tae" else wan_dec
            torch.cuda.reset_peak_memory_stats(device)
            t0 = perf_counter()
            stream_drive(fwd, encoder, decoder, windows, m["noise"], 0, a.variant, limit=WARM_ADVANCES)
            warm = perf_counter() - t0
            shown, rows, _ = stream_drive(fwd, encoder, decoder, windows, m["noise"], 0, a.variant, limit=a.advances)
            if L.STOP:
                break
            frames = np.stack(shown)
            if name == "exact":
                base_frames = frames
                L.atomic_torch_save({"rgb": torch.from_numpy(frames)}, root / "bench_exact_frames.pt")
            elif base_frames is None and (root / "bench_exact_frames.pt").exists():
                base_frames = torch.load(root / "bench_exact_frames.pt", weights_only=True)["rgb"].numpy()
            vs = None
            if base_frames is not None:
                nn = min(len(frames), len(base_frames))
                diff = frames[:nn].astype(np.float32) - base_frames[:nn].astype(np.float32)
                mse = float((diff ** 2).mean())
                vs = {"identical": bool(mse == 0), "mae": float(np.abs(diff).mean()),
                      "psnr_db": float(10 * np.log10(255 ** 2 / mse)) if mse else None}
            arms[name] = {"spec": spec, "key": key, "variant": a.variant, "what": describe(spec), "warmup_s": warm,
                          "rows": rows,
                          "vs_exact": vs, "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                          "graph_check_max_abs": dict(fwd.graph_check)} | timing_block(rows)
            t = arms[name]
            print(f"BENCH {name} [{describe(spec)}]: advance p50 {t['total']['p50']:.0f} p95 {t['total']['p95']:.0f} ms "
                  f"(enc {t['encode']['p50']:.0f} noise {t['noise']['p50']:.0f} denoise {t['denoise']['p50']:.0f} "
                  f"dec {t['decode']['p50']:.0f}) peak {t['peak_gib']:.1f} GiB vs exact {vs}", flush=True)
        except Exception as exc:  # noqa: BLE001  (a lever that fails on this GPU is recorded, not fatal)
            import traceback
            traceback.print_exc()
            arms[name] = {"spec": spec, "what": describe(spec), "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            fwd.graphs.clear()
            torch.cuda.empty_cache()
        L.atomic_json(timing, timing_path)
    torch.backends.cudnn.benchmark = False
    print("BENCH_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def frame_change(frames, selected):
    """[(i, mean |frame i+1 - frame i|)] over consecutive accepted ticks"""
    return [(i, float(np.abs(frames[i + 1].astype(np.float32) - frames[i]).mean()))
            for i in range(len(frames) - 1) if selected[i] and selected[i + 1]]


def is_seam(i):
    """transition i -> i+1 crosses a real advance boundary: frame 8k+8 (last frozen) -> 8k+9 (first new), k >= 1. The
    transitions 0->1 and 8->9 sit inside the startup window and are not seams."""
    return i >= FRAMES - 1 and (i - (FRAMES - 1)) % STRIDE == 0


def sharpness(frames, selected):
    f = frames[selected].astype(np.float32).mean(-1)
    lap = np.abs(4 * f[:, 1:-1, 1:-1] - f[:, :-2, 1:-1] - f[:, 2:, 1:-1] - f[:, 1:-1, :-2] - f[:, 1:-1, 2:])
    return float(lap.mean())


def video_metrics(frames, selected, ref=None):
    rows = frame_change(frames, selected)
    seam = [c for i, c in rows if is_seam(i)]
    other = [c for i, c in rows if not is_seam(i)]
    by_phase = {}
    for i, c in rows:
        by_phase.setdefault(i % STRIDE, []).append(c)
    out = {"flicker": float(np.mean([c for _, c in rows])),
           "change_by_phase": {p: float(np.mean(v)) for p, v in sorted(by_phase.items())},
           "seam_change": float(np.mean(seam)) if seam else None, "other_change": float(np.mean(other)),
           "seams": len(seam), "seam_over_other": float(np.mean(seam) / max(np.mean(other), 1e-9)) if seam else None,
           "sharpness": sharpness(frames, selected)}
    if ref is not None:
        d = frames[selected].astype(np.float32) - ref[selected].astype(np.float32)
        mse = float((d ** 2).mean())
        out |= {"mae_vs_offline": float(np.abs(d).mean()), "psnr_vs_offline_db": float(10 * np.log10(255 ** 2 / mse))}
    return out


def label(image, text, size=40):
    from PIL import ImageDraw
    from stage1_preview import font

    d = ImageDraw.Draw(image, "RGBA")
    f = font(size)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
    d.rectangle((8, 8, 8 + (x1 - x0) + 24, 8 + (y1 - y0) + 22), fill=(0, 0, 0, 190))
    d.text((20 - x0, 18 - y0), text, fill=(255, 230, 90), font=f)
    return image


def pair(left, right, title, right_label="Streaming"):
    from PIL import Image, ImageDraw
    from stage1_preview import font

    h, w = left.shape[:2]
    bar = 36
    out = Image.new("RGB", (2 * w + 8, h + bar), (0, 0, 0))
    ImageDraw.Draw(out).text((10, 6), title, fill=(235, 235, 235), font=font(20))
    out.paste(label(Image.fromarray(left), "Offline"), (0, bar))
    out.paste(label(Image.fromarray(right), right_label), (w + 8, bar))
    return out


def report(a):
    from PIL import Image

    root = a.root
    compare = root / "compare"
    compare.mkdir(parents=True, exist_ok=True)
    timing_path = root / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    metrics = timing.setdefault("quality", {})
    for scene in a.scenes:
        off_path = root / "frames" / f"offline_{scene}.pt"
        if not off_path.exists():
            print(f"no offline render for {scene}", flush=True)
            continue
        off, selected = load_frames(off_path)
        metrics[f"offline_{scene}"] = video_metrics(off, selected)
        stored = Path(str(OFFLINE_STORED).format(scene=scene))
        if stored.exists():
            old, _ = load_frames(stored)
            if old.shape == off.shape:
                metrics[f"offline_{scene}"]["vs_stored_03dec_mae"] = float(
                    np.abs(old[selected].astype(np.float32) - off[selected]).mean())
        held = L.held_indices(selected)
        for variant in a.variants:
            path = root / "frames" / f"{variant}_{scene}.pt"
            if not path.exists():
                continue
            st, _ = load_frames(path)
            metrics[f"{variant}_{scene}"] = video_metrics(st, selected, off)
            q = metrics[f"{variant}_{scene}"]
            print(f"QUALITY {variant} {scene}: vs offline MAE {q['mae_vs_offline']:.2f} PSNR {q['psnr_vs_offline_db']:.1f}; "
                  f"flicker {q['flicker']:.2f} (offline {metrics[f'offline_{scene}']['flicker']:.2f}); seam/other "
                  f"{q['seam_over_other']:.2f} (offline {metrics[f'offline_{scene}']['seam_over_other']:.2f});"
                  f" sharpness {q['sharpness']:.2f} (offline {metrics[f'offline_{scene}']['sharpness']:.2f})", flush=True)
            name = f"{scene}_offline_vs_streaming_{variant}"
            rl = "Streaming" if variant == a.variants[0] else f"Streaming ({variant})"

            def title(i, j):
                adv = "" if i < FRAMES else f" | advance {(i - FRAMES) // STRIDE + 1}" + (
                    " (first new frame)" if (i - FRAMES) % STRIDE == 0 else "")
                return f"{scene}  832x480  seed 0  t{i:03d}{adv}  | right: 8-frame advances, past frames frozen"

            L.write_mp4((pair(off[j], st[j], title(i, j), rl) for i, j in held), compare / f"{name}.mp4", fps=FPS)
            n = len(selected)
            for q_ in (0.25, 0.5, 0.75):   # stills on the first new frame of an advance (where a seam would show)
                i = FRAMES + STRIDE * max(0, round((q_ * n - FRAMES) / STRIDE))
                i = min(i, n - 1)
                if not selected[i]:
                    continue
                pair(off[i], st[i], title(i, i), rl).save(compare / f"{name}_t{i:03d}.jpg", quality=92)
            # seam strip: frames 8k+7..8k+10 around one advance boundary in the middle, offline (top) / streaming
            i = FRAMES + STRIDE * max(0, round((0.5 * n - FRAMES) / STRIDE))
            idx = [j for j in range(i - 2, i + 2) if 0 <= j < n]
            w, h = off.shape[2] // 2, off.shape[1] // 2
            strip = Image.new("RGB", (w * len(idx), 2 * h), (0, 0, 0))
            for c, j in enumerate(idx):
                strip.paste(label(Image.fromarray(off[j]).resize((w, h)), f"Offline t{j}", 22), (c * w, 0))
                strip.paste(label(Image.fromarray(st[j]).resize((w, h)), f"Streaming t{j}", 22), (c * w, h))
            strip.save(compare / f"{name}_seam_t{idx[0]:03d}-{idx[-1]:03d}.jpg", quality=90)
    L.atomic_json(timing, timing_path)
    write_summary(root, timing)
    print("REPORT_DONE", flush=True)


def write_summary(root, timing):
    lines = [f"# Streaming CausVid renderer: {timing.get('gpu', '?')}", ""]
    if timing.get("checks"):
        lines += ["Checks: " + json.dumps(timing["checks"]), ""]
    for section in ("render", "bench"):
        rows = timing.get(section) or {}
        if not rows:
            continue
        lines += [f"## {section}", "", "| arm | what | encode p50 | denoise p50 | decode p50 | advance p50 | advance p95 | "
                  "new fps | delay start/end s | vs exact |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in rows.items():
            if "error" in r:
                lines.append(f"| {name} | {r.get('what', '')} | FAILED: {r['error'][:120]} |||||||")
                continue
            if "total" not in r:
                lines.append(f"| {name} | offline whole drive: encode {r['encode_s']:.1f} s, denoise {r['denoise_s']:.1f} s, "
                             f"decode {r['decode_s']:.1f} s ({r['windows']} windows) |||||||")
                continue
            s = r["schedule"]
            vs = r.get("vs_exact")
            vs = "" if vs is None else ("identical" if vs["identical"] else f"{vs['mae']:.2f} / {vs['psnr_db']:.1f} dB")
            lines.append(f"| {name} | {r.get('what', 'eager streaming')} | {r['encode']['p50']:.0f} | "
                         f"{r['denoise']['p50']:.0f} | {r['decode']['p50']:.0f} | {r['total']['p50']:.0f} | "
                         f"{r['total']['p95']:.0f} | {r['new_frames_per_s_p50']:.1f} | "
                         f"{s['display_delay_start_s']:.1f} / {s['display_delay_end_s']:.1f} | {vs} |")
        lines.append("")
    if timing.get("quality"):
        lines += ["## look (vs offline on the same GPU)", "", "| video | MAE | PSNR | flicker | seam/other | sharpness |",
                  "|---|---|---|---|---|---|"]
        for name, q in timing["quality"].items():
            lines.append(f"| {name} | {q.get('mae_vs_offline', 0):.2f} | {q.get('psnr_vs_offline_db', 0):.1f} | "
                         f"{q['flicker']:.2f} | {q['seam_over_other']:.2f} | {q['sharpness']:.2f} |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------------------------------------------ self-test
def self_test():
    """CPU: the streaming sampler's bookkeeping, causality, exact codecs (tiny Wan VAE), the 10 Hz schedule."""
    torch.set_num_threads(2)

    class Tiny(torch.nn.Module):
        config = argparse.Namespace(vace_layers=[0, 1], text_dim=4096)

        def forward(self, hidden_states, timestep, encoder_hidden_states, control_hidden_states,
                    control_hidden_states_scale, return_dict):
            mixed = hidden_states.mean(2, keepdim=True)   # bidirectional: every slot sees every slot
            return (hidden_states * 0.3 + mixed * 0.2 + control_hidden_states[:, :16] * 0.1 - 0.05,)

    text = torch.zeros(1, 1, 4096)
    fwd = Forward.__new__(Forward)
    fwd.model, fwd.text, fwd.graph_on = Tiny(), text, False
    fwd.scales = torch.full((2,), 1.3)
    fwd.tt = {int(t): torch.tensor([int(t)]) for t in L.CAUSVID_TIMESTEPS}
    g = torch.Generator().manual_seed(4)
    noise = torch.randn(1, 16, 5, 4, 4, generator=g)
    ctxs = [torch.randn(1, 96, 5, 4, 4, generator=g) for _ in range(4)]

    def run(ctx_list, variant):
        prev, outs = None, []
        for k, c in enumerate(ctx_list):
            z, eps = window_noise(noise, 1, k, "cpu", torch.float32)
            x0, prev = denoise_window(fwd, c, z, eps, k, prev, variant)
            outs.append(x0)
        return outs

    # 1. one window == live_step1.causvid_latent (and == the offline joined sampler)
    one = run(ctxs[:1], "renoise")[0]
    assert torch.equal(one, L.causvid_latent(Tiny(), ctxs[0], text, noise, 1.3, 1))
    assert torch.equal(one, E.causvid_joined(Tiny(), ctxs[:1], text, noise, 1.3, 1))
    for variant in VARIANTS[:2]:
        outs = run(ctxs, variant)
        # 2. frozen: window k's slots 1:3 are exactly window k-1's shown slots 3:5
        for k in range(1, len(outs)):
            assert torch.equal(outs[k][:, :, 1:3], outs[k - 1][:, :, 3:5]), variant
        # 3. causal: changing window 3's control leaves windows 0..2 untouched; changing window 1's changes window 2
        later = run(ctxs[:3] + [ctxs[3] + 1], variant)
        assert all(torch.equal(outs[k], later[k]) for k in range(3)) and not torch.equal(outs[3], later[3])
        early = run(ctxs[:1] + [ctxs[1] + 1] + ctxs[2:], variant)
        assert torch.equal(early[0], outs[0]) and not torch.equal(early[2], outs[2])
    r, p = run(ctxs, "renoise"), run(ctxs, "replay")
    assert torch.equal(r[0], p[0])   # the variants differ only from window 1 on
    # 4. oracle: a model that knows the truth recovers it through frozen windows
    truth = torch.randn(1, 16, 11, 4, 4, generator=g)

    class Oracle(Tiny):
        def forward(self, hidden_states, timestep, encoder_hidden_states, control_hidden_states,
                    control_hidden_states_scale, return_dict):
            k = int(control_hidden_states[0, 0, 0, 0, 0])
            return ((hidden_states.float() - truth[:, :, 2 * k:2 * k + 5]) / L.causvid_sigma(int(timestep)),)

    fwd.model = Oracle()
    marked = [torch.full((1, 96, 5, 4, 4), float(k)) for k in range(4)]
    outs = run(marked, "renoise")
    stitched = torch.cat([outs[0]] + [o[:, :, 3:5] for o in outs[1:]], 2)
    assert torch.allclose(stitched, truth, atol=1e-5)
    fwd.model = Tiny()
    print("SELFTEST sampler: one window == offline, frozen overlap, causal, oracle", flush=True)

    # 5. tiny Wan VAE: cached reactive encode == encode_context; streamed decode == whole decode; keepout control
    from diffusers import AutoencoderKLWan
    from mrv.wan_cond import wan_decode
    from vace_aligned import encode_context

    torch.manual_seed(0)
    vae = AutoencoderKLWan(base_dim=8, z_dim=16).eval()
    rgb = (np.random.default_rng(0).random((FRAMES, 32, 48, 3)) * 255).astype(np.uint8)
    cov = np.random.default_rng(1).random((FRAMES, 32, 48)) > 0.3
    enc = Encoder(vae)
    ref = encode_context(vae, rgb, cov)
    enc.cache_react = True
    assert torch.equal(enc(rgb, cov), ref) and torch.equal(enc(rgb[::-1].copy(), cov), encode_context(vae, rgb[::-1].copy(), cov))
    z = torch.randn(1, 16, 9, 4, 6)
    whole = wan_decode(vae, z)[0].permute(1, 2, 3, 0).add(1).mul(127.5).round().byte()
    dec = WanStreamDecoder(vae)
    parts = torch.cat([dec(z[:, :, :5]), dec(z[:, :, 5:7]), dec(z[:, :, 7:9])])
    assert parts.shape == whole.shape and int((parts.int() - whole.int()).abs().max()) <= 1, (parts.int() - whole.int()).abs().max()
    shown = [np.full((32, 48, 3), i, np.uint8) for i in range(25)]
    kr, kc = keepout_window(rgb, cov, shown, 2)
    assert kr[0, 0, 0, 0] == 16 and kr[8, 0, 0, 0] == 24 and kc[:9].all() and np.array_equal(kr[9:], rgb[9:])
    print("SELFTEST codecs: zr encode exact, streamed decode == whole decode, keepout control", flush=True)

    # 6. schedule
    s = schedule([2000] + [700] * 30)
    assert s["keeps_up"] and abs(s["display_delay_end_s"] - 1.4) < 1e-6, s   # 0.7 s of waiting + 0.7 s of compute
    s = schedule([2000] + [1600] * 5)
    assert not s["keeps_up"] and s["display_delay_end_s"] > s["display_delay_start_s"]
    rows = [{"k": k, "encode": 1, "noise": 1, "denoise": 1, "decode": 1, "total": 4 if k else 9} for k in range(4)]
    assert timing_block(rows)["total"]["p50"] == 4
    # 7. the side-by-side frame
    img = pair(rgb[0], rgb[1], "title")
    assert img.size == (2 * 48 + 8, 32 + 36)
    print("SELFTEST schedule + layout", flush=True)
    print("SELFTEST_OK", flush=True)


# ------------------------------------------------------------------------------------------------------------ main
def csv(choices):
    def parse(text):
        items = [t for t in text.split(",") if t]
        bad = [t for t in items if choices is not None and t not in choices]
        if bad:
            raise argparse.ArgumentTypeError(f"unknown {bad}")
        return items
    return parse


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("render", "bench", "report", "self-test"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--scenes", type=csv(None), default=list(SCENES))
    parser.add_argument("--variants", type=csv(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--arms", type=csv(LEVERS), default=list(LEVERS))
    parser.add_argument("--advances", type=int, default=None, help="bench: advances per arm (default: whole drive)")
    parser.add_argument("--variant", choices=VARIANTS, default="replay", help="bench: the streaming variant timed")
    a = parser.parse_args()
    if a.stage == "self-test":
        L.DEVICE = "cpu"
        self_test()
        return
    signal.signal(signal.SIGUSR1, L.request_stop)
    signal.signal(signal.SIGTERM, L.request_stop)
    a.root.mkdir(parents=True, exist_ok=True)
    {"render": render, "bench": bench, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
