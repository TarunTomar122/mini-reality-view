"""Live speed at 832x480 (council/live-speed-832.md): make the frame-by-frame CF++ + our VACE renderer of scripts/live_cf.py
fast enough for live use WITHOUT dropping the resolution. Same checkpoint (live_cf.build: the CF++ framewise-2step
backbone + our VACE branch / LoRA, zero text, VACE x1.3, ego KEEP), same ticks (scene-0234, buffered control), same
saved noise (live_cf.noise_seed / renoise_seed, pre-drawn on the CPU exactly as live_cf draws them).

Levers (each an arm alone on top of today's path, then stacked):
  decoder    wan | tae:<name> | lightvae      tiny / pruned decoders, streamed one latent per chunk
  encoder    wan | tae:<name> | lightvae      the same on the control (keep stream) side; the edit stream stays the
                                              precomputed exact Wan table (it never changes)
  bench      cudnn.benchmark for the Wan / LightVAE 3D convs (numerically equivalent)
  merge      LoRA merged into the base weights at load (exact base weights restored afterwards)
  static     steady-state K/V cache in static per-layer buffers in exactly CausalVACE's order (no torch.cat of the
             history per forward); bit-identical to the eager cache by construction (checked: frames == base)
  graphs     static + the denoise/commit forward and the cache eviction as CUDA graphs (no Python, no host syncs)
  compile    torch.compile on the 30 base + 15 VACE blocks (inside the graphs)
  commit     clean (today: one more forward of x0 at t=0 stores the K/V) | last (OUTPUT-CHANGING arm: the K/V of the
             last denoise step's forward are stored instead; one forward per chunk fewer)
  cevict     the cache eviction (shift + re-rotation of the history) as one compiled kernel per layer
  rot32      rotary tables in float32 instead of float64 (A6000 float64 runs at 1/64 rate); results are rounded to
             bf16 either way, so almost every element is identical
  enc/dec    wanc = today's Wan VAE encoder / decoder under torch.compile (same weights, fused norms; rounding only)
  ovl        1: the decode of chunk k runs on a side stream during chunk k's commit forward (same maths);
             2: also the control encode of chunk k+1 (needs chunk k+1's frames at commit time: +1 chunk latency)
  sage       OUTPUT-CHANGING: SageAttention 1.0.6 (int8 Q.K, BSD-3-Clause per its package metadata) for the cached self-attention
Tiny decoders: taew2_1 (madebyollin/taehv, MIT), lighttaew2_1 / lighttaew2_1_v2 / lightvaew2_1 (lightx2v/Autoencoders,
Apache-2.0), files in hf/tae/ (sha256 pinned below). taehv.py is vendored unchanged in scripts/taehv.py.

Stages (slurm/realook_livefast.sh):
  self-test  CPU: chunked TAE streaming == taehv's own parallel apply; static cache == CausalVACE eager cache
  run        GPU: calibrate (tiny decoders/encoders vs the Wan VAE on the base run's latents / control), then every arm:
             one warm-up run (graph capture / compile happen there), a stage-timed run (sync per stage) and an end-to-end
             run (sync per chunk only); frames compared with the base arm; side-by-side MP4 + stills for the stacks.
Outputs: --root (default runs/realook/live_fast/<gpu>): timing.json, calibrate.json, summary.md, compare/*.mp4|jpg|png
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import signal
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
for entry in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))

import live_cf as CF  # noqa: E402
import taehv  # noqa: E402

L, E, CV = CF.L, CF.E, CF.CV
apply_rotary, rotary_for = CV.apply_rotary, CV.rotary_for

OUT = CF.RUN / "live_fast"
TAE_DIR = Path("hf/tae")
TAE_FILES = {   # name -> (file, licence, sha256)
    "taew2_1": ("taew2_1_github.pth", "MIT (github.com/madebyollin/taehv @9055eee)",
                "d26151e76cdc2c9424bef988de874b33d9a53f30ef3060cd556c429c469c797e"),
    "lighttaew2_1": ("lighttaew2_1.safetensors", "Apache-2.0 (hf lightx2v/Autoencoders @043793f)",
                     "8666e769f449f2d955651564bcadb0c5e12461b50480e67b7241f32c15f11a19"),
    "lighttaew2_1_v2": ("lighttaew2_1_v2.safetensors", "Apache-2.0 (hf lightx2v/Autoencoders @043793f)",
                        "ec8ad469a40609953f1a31b15fd3ef716f66caf19332efb2befa03435a2c81e9"),
}
LIGHTVAE = ("lightvaew2_1.safetensors", "Apache-2.0 (hf lightx2v/Autoencoders @043793f)",
            "1821a86dacb322e33da0995e920818f11bac1655d38177586f3ebc35bc7a4ba8")
SCENE = "scene-0234"
TICKS = 97           # 25 chunks: 0..8 fill the cache, 9 = switch to the steady state, 10..24 timed
WARM_TICKS = 49      # 13 chunks: reaches the steady state, so graphs / compile are built in the warm-up
VIDEO_TICKS = 61     # the side-by-side clip: ~6 s at 10 fps
SINK, WINDOW = CF.SINK, CF.WINDOW


# ------------------------------------------------------------------------------------------------------------ arms
def arm(**kw):
    spec = dict(enc="wan", dec="wan", bench=False, merge=False, static=False, graphs=False, compile=False,
                cevict=False, commit="clean", rot32=False, ovl=0, sage=False,
                lowmem=False)
    unknown = set(kw) - set(spec)
    if unknown:
        raise ValueError(unknown)
    spec.update(kw)
    if spec["graphs"] or spec["compile"] or spec["cevict"] or spec["rot32"] or spec["sage"] or spec["lowmem"]:
        spec["static"] = True
    if spec["compile"]:
        spec["cevict"] = True
    return spec


def arm_table(best_dec, best_enc, lightvae=True):
    """separate levers first (each alone on today's path), then the stacks; best_* = the calibrate winners"""
    t = {"base": arm()}
    for name in TAE_FILES:
        t[f"dec_{name}"] = arm(dec=f"tae:{name}")
    if lightvae:
        t["dec_lightvae"] = arm(dec="lightvae")
        t["enc_lightvae"] = arm(enc="lightvae")
    t["enc_" + best_enc.replace("tae:", "")] = arm(enc=best_enc)
    t["vae_bench"] = arm(bench=True)
    t["merge"] = arm(merge=True)
    t["static"] = arm(static=True)
    t["graphs"] = arm(graphs=True)
    t["commit_last"] = arm(commit="last")
    t["stack_exact"] = arm(bench=True, merge=True, graphs=True)
    t["stack_dec"] = arm(bench=True, merge=True, graphs=True, dec=best_dec)
    if lightvae:
        t["stack_lightvae"] = arm(bench=True, merge=True, graphs=True, dec="lightvae", enc="lightvae")
    t["stack_fast"] = arm(merge=True, graphs=True, dec=best_dec, enc=best_enc)
    t["stack_fast_compile"] = arm(merge=True, graphs=True, compile=True, dec=best_dec, enc=best_enc)
    t["stack_fastest"] = arm(merge=True, graphs=True, compile=True, dec=best_dec, enc=best_enc, commit="last")
    # round 2 (04 Dec 12:50): the eviction's float64 rotary passes cost ~80 ms per commit -> compiled eviction
    t["graphs_cevict"] = arm(graphs=True, cevict=True)
    t["graphs_compile"] = arm(graphs=True, compile=True)
    t["stack_safe"] = arm(graphs=True, compile=True, dec=best_dec)                       # no merge, Wan encoder
    if lightvae:
        t["stack_safe_lvenc"] = arm(graphs=True, compile=True, dec=best_dec, enc="lightvae")
        t["stack_fast_lvenc"] = arm(merge=True, graphs=True, compile=True, dec=best_dec, enc="lightvae")
    # round 3 (04 Dec 13:40): quality-safe encode, cheaper commit, overlap, merge on top of the safe stack, int8 attention
    t["graphs_rot32"] = arm(graphs=True, rot32=True)
    t["enc_wanc"] = arm(enc="wanc")
    t["dec_wanc"] = arm(dec="wanc")
    t["graphs_ovl1"] = arm(graphs=True, ovl=1)
    t["graphs_ovl2"] = arm(graphs=True, ovl=2)
    safe = dict(graphs=True, compile=True, cevict=True, rot32=True, enc="wanc", dec=best_dec)
    t["safe2"] = arm(**safe)
    t["safe2_ovl1"] = arm(**safe, ovl=1)
    t["safe2_ovl2"] = arm(**safe, ovl=2)
    t["safe2_merge_ovl2"] = arm(**safe, ovl=2, merge=True)
    t["sage"] = arm(graphs=True, sage=True)
    t["safe2_sage_ovl2"] = arm(**safe, ovl=2, sage=True)
    t["safe2_merge_sage_ovl2"] = arm(**safe, ovl=2, merge=True, sage=True)
    t["graphs_lowmem"] = arm(graphs=True, lowmem=True)
    t["safe2_lowmem_ovl2"] = arm(**safe, ovl=2, lowmem=True)
    t["safe2_merge_lowmem_ovl2"] = arm(**safe, ovl=2, merge=True, lowmem=True)
    t["safe2_merge_sage_lowmem_ovl2"] = arm(**safe, ovl=2, merge=True, sage=True, lowmem=True)
    return t




# ------------------------------------------------------------------------------------------------------------ tiny VAE
def check_sha(path, expected):
    digest = L.sha256_file(path)
    if digest != expected:
        raise ValueError(f"{path}: sha256 {digest} != pinned {expected}")
    return digest


def load_tae(name, device, dtype=torch.float16):
    file, licence, sha = TAE_FILES[name]
    path = TAE_DIR / file
    check_sha(path, sha)
    model = taehv.TAEHV(checkpoint_path=str(path), arch_name=name).to(device, dtype).eval().requires_grad_(False)
    return model, {"file": str(path), "licence": licence, "sha256": sha}


class ChunkTAE:
    """TAEHV run one Wan chunk at a time, time-parallel inside the chunk; each MemBlock's memory (its last input frame)
    is carried across chunks, so the result equals taehv's sequential / parallel apply over the whole stream.
    decode: normalised Wan latent [1, 16, 1, h, w] (or `raw`: x * std + mean) -> uint8 [F, H, W, 3] (F = 1 first, 4 after)
    encode: keep video [1, 3, F, H, W] in [-1, 1] (F = 1 first chunk -> repeated x4 = front padding, then 4) -> latent"""

    def __init__(s, tae, device, mean=None, std=None, raw_dec=False, raw_enc=False):
        s.tae, s.device = tae, device
        s.dtype = next(tae.parameters()).dtype
        s.mean, s.std, s.raw_dec, s.raw_enc = mean, std, raw_dec, raw_enc
        s.reset()

    def reset(s):
        s.dmem, s.emem, s.dn = {}, {}, 0

    @staticmethod
    def apply(seq, x, mem):
        for i, b in enumerate(seq):
            if isinstance(b, (taehv.MemBlock, taehv.SuperMemBlock)):
                prev = mem.get(i)
                past = torch.cat([torch.zeros_like(x[:1]) if prev is None else prev, x[:-1]], 0)
                mem[i] = x[-1:].clone()
                x = b(x, past)
            else:
                if isinstance(b, taehv.TPool) and x.shape[0] % b.stride:
                    raise ValueError(f"TPool stride {b.stride} needs whole groups, got {x.shape[0]} frames")
                x = b(x)
        return x

    @torch.no_grad()
    def decode(s, z):
        z = z[0, :, 0][None].float()                                    # [1, 16, h, w]
        if s.raw_dec:
            z = z * s.std[0, :, 0] + s.mean[0, :, 0]
        x = s.apply(s.tae.decoder, z.to(s.dtype), s.dmem)               # [4, 3, H, W]
        if s.dn == 0:
            x = x[s.tae.frames_to_trim:]
        s.dn += 1
        x = s.tae.postprocess_output_frames(x)
        return x.mul(255).round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1)

    @torch.no_grad()
    def encode(s, video):
        x = video[0].permute(1, 0, 2, 3).float().add(1).mul(0.5)        # [F, 3, H, W] in [0, 1]
        if x.shape[0] == 1:
            x = x.expand(s.tae.t_downscale, -1, -1, -1).contiguous()
        z = s.apply(s.tae.encoder, s.tae.preprocess_input_frames(x.to(s.dtype)), s.emem).float()   # [1, 16, h, w]
        z = z[None].permute(0, 2, 1, 3, 4)                              # [1, 16, 1, h, w]
        if s.raw_enc:
            z = (z - s.mean) / s.std
        return z


def load_lightvae(ref_vae, device, dtype):
    """lightvaew2_1: the Wan 2.1 VAE architecture with 1/4 of the channels (base_dim 24), original key names"""
    from diffusers import AutoencoderKLWan
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
    from safetensors.torch import load_file

    file, licence, sha = LIGHTVAE
    path = TAE_DIR / file
    check_sha(path, sha)
    config = dict(ref_vae.config)
    config = {k: v for k, v in config.items() if not k.startswith("_")}
    config["base_dim"] = 24
    vae = AutoencoderKLWan.from_config(config)
    state = convert_wan_vae_to_diffusers(load_file(str(path)))
    missing, unexpected = vae.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"lightvae keys: missing {missing[:5]} unexpected {unexpected[:5]}")
    return vae.to(device, dtype).eval().requires_grad_(False), {"file": str(path), "licence": licence, "sha256": sha}


# ------------------------------------------------------------------------------------------------------------ static cache
class StaticAttn:
    """self-attention over static per-layer buffers (one processor shared by all 45 layers; the buffers live on each attn
    module). Slots [sink | window oldest..newest | current] in exactly the order of CausalVACE's torch.cat, so outputs
    are bit-identical. While the cache fills, the current plane sits at slot m (= planes cached) and attention reads
    slots 0..m; once full, the current plane is the last slot and every shape is static (CUDA-graph / compile safe)."""

    def __init__(s, tpp):
        s.tpp, s.cur, s.rot_cur, s.sage = tpp, 0, None, False
        s.lowmem, s.rot_all = False, None

    def __call__(s, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None, **kw):
        if getattr(attn, "fused_projections", False):
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        q, k = attn.norm_q(q), attn.norm_k(k)
        q, k, v = (t.unflatten(2, (attn.heads, -1)) for t in (q, k, v))
        cos, sin = s.rot_cur
        qr, kr = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        a, b = s.cur * s.tpp, (s.cur + 1) * s.tpp
        attn.fk_raw[:, a:b].copy_(k)
        attn.fv[:, a:b].copy_(v)
        if s.lowmem:    # no stored rotated keys: slot i always sits at cache position i, so rotate the slots on the fly
            ca, sa = s.rot_all          # (the same elementwise arithmetic on the same inputs: identical keys)
            keys = apply_rotary(attn.fk_raw[:, :b], ca[:, :b], sa[:, :b])
        else:
            attn.fk_rot[:, a:b].copy_(kr)
            keys = attn.fk_rot[:, :b]
        if s.sage:
            o = sage_attn(qr, keys, attn.fv[:, :b])
        else:
            o = F.scaled_dot_product_attention(qr.transpose(1, 2), keys.transpose(1, 2),
                                               attn.fv[:, :b].transpose(1, 2)).transpose(1, 2)
        o = o.flatten(2, 3).type_as(q)
        return attn.to_out[1](attn.to_out[0](o))


_SAGE = None


def sage_attn(q, k, v):
    """q, k, v [1, L, heads, dim] (NHD) -> [1, Lq, heads, dim]; sageattention 1.0.6 (BSD-3-Clause, Triton; scripts_livefast/pydeps)"""
    global _SAGE
    if _SAGE is None:
        from sageattention import sageattn
        _SAGE = sageattn
    return _SAGE(q.contiguous(), k, v, tensor_layout="NHD", is_causal=False)


class StaticCache:
    """replaces CausalVACE's eager cache (rope='cache') for a whole run: fill (planes 0..m-1, eager) then steady state
    (sink + window planes + current: static shapes, graph-capturable). No eager cache exists alongside it."""

    def __init__(s, cv):
        s.cv, s.model = cv, cv.model
        st = cv.state
        if st.rope != "cache":
            raise ValueError("the static cache implements rope='cache' only")
        s.sink, s.window = st.sink, st.window
        s.full_m = s.sink + s.window
        s.slots = s.full_m + 1
        s.attns = [blk.attn1 for blk in cv.layers]
        s.active = False
        s.proc, s.saved, s.rots = None, None, {}
        s.rot32 = s.sage = s.lowmem = False

    @property
    def full(s):
        return s.active and s.m == s.full_m

    def rot(s, positions):
        key = (tuple(positions), s.rot32)
        if key not in s.rots:
            r = rotary_for(s.model.rope, list(positions), s.pph, s.ppw)
            s.rots[key] = tuple(x.float().contiguous() for x in r) if s.rot32 else r
        return s.rots[key]

    def begin(s, x, device, dtype):
        """x: the first latent plane (geometry); buffers allocated once and kept (graphs hold their addresses)"""
        p = s.cv.patch
        s.pph, s.ppw = x.shape[3] // p[1], x.shape[4] // p[2]
        s.tpp = s.pph * s.ppw
        cfg = s.model.config
        shape = (1, s.slots * s.tpp, cfg.num_attention_heads, cfg.attention_head_dim)
        names = ("fk_raw", "fv") if s.lowmem else ("fk_raw", "fk_rot", "fv")
        for a in s.attns:
            if s.lowmem and "fk_rot" in a._buffers:
                del a._buffers["fk_rot"]
            for name in names:
                if getattr(a, name, None) is None or getattr(a, name).shape != shape:
                    a.register_buffer(name, torch.zeros(shape, dtype=dtype, device=device), persistent=False)
        if s.proc is None or s.proc.tpp != s.tpp:
            s.proc = StaticAttn(s.tpp)
        s.proc.sage, s.proc.lowmem = s.sage, s.lowmem
        s.proc.rot_all = s.rot(range(s.slots))
        s.saved = [a.processor for a in s.attns]
        for a in s.attns:
            a.processor = s.proc
        s.rot([s.full_m])                 # built eagerly here: rotary_for syncs, never inside a graph capture
        s.rot(range(s.slots - 1))
        s.m = 0
        s.set_slot()
        s.active = True

    def set_slot(s):
        s.proc.cur = s.m
        s.proc.rot_cur = s.rot([s.m])

    def free(s):
        """drop the buffers (non-static arms on a small GPU); graphs that use them must be dropped first"""
        for a in s.attns:
            for name in ("fk_raw", "fk_rot", "fv"):
                if name in a._buffers:
                    del a._buffers[name]

    def end(s):
        if s.active:
            for a, p in zip(s.attns, s.saved):
                a.processor = p
            s.active = False

    @torch.no_grad()
    def commit(s):
        """after a commit forward (its K/V already sit in slot m / the last slot)"""
        if s.m < s.full_m:
            s.m += 1
            s.set_slot()
        else:
            s.evict()

    @torch.no_grad()
    def evict(s):
        """steady state: drop the oldest window plane, re-rotate the history at cache positions 0..m-1"""
        rot_hist = s.rot(range(s.slots - 1))
        fn = s.evict_fn or evict_layer
        for a in s.attns:
            fn(a.fk_raw, a.fv, None if s.lowmem else a.fk_rot, rot_hist[0], rot_hist[1], s.tpp, s.sink, s.slots)

    evict_fn = compiled_evict = None

    def compile_evict(s):
        """torch.compile of the per-layer eviction (fuses the shift + rotary passes; rounding may differ), compiled on
        scratch copies so the real cache is not touched before the graph capture"""
        if s.compiled_evict is not None:
            s.evict_fn = s.compiled_evict
            return
        if s.evict_fn is None:
            s.evict_fn = s.compiled_evict = torch.compile(evict_layer, dynamic=False)
            a = s.attns[0]
            rot_hist = s.rot(range(s.slots - 1))
            scratch = [torch.zeros_like(a.fk_raw) for _ in range(3)]
            if s.lowmem:
                scratch[2] = None
            for _ in range(2):
                s.evict_fn(*scratch, rot_hist[0], rot_hist[1], s.tpp, s.sink, s.slots)
            del scratch


def evict_layer(kraw, v, krot, cos, sin, tpp, sink, n):
    for buf in (kraw, v):
        buf[:, sink * tpp:(n - 1) * tpp].copy_(buf[:, (sink + 1) * tpp:n * tpp].clone())
    if krot is not None:
        krot[:, :(n - 1) * tpp].copy_(apply_rotary(kraw[:, :(n - 1) * tpp], cos, sin))


class Graphed:
    """one CUDA graph around fn(); inputs are static buffers the caller fills before replay()"""

    def __init__(s, fn, warmup=0):
        if warmup:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(warmup):
                    fn()
            torch.cuda.current_stream().wait_stream(side)
        s.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(s.graph, pool=torch.cuda.graph_pool_handle()):
            s.out = fn()

    def replay(s):
        s.graph.replay()
        return s.out


# ------------------------------------------------------------------------------------------------------------ runner
class FastLive:
    """the live_cf.LiveCF.run loop with switchable levers (see the module doc)"""

    def __init__(s, live, extra):
        s.live, s.extra = live, extra          # extra: name -> ChunkTAE | StreamVAE (lightvae)
        s.static = StaticCache(live.cv)
        s.graphs = {}                          # (merge, compile) -> (forward graph, evict graph or None)
        s.lora = CF.lora_layers(live.model)
        s.lora_base = None
        s.merged = False
        s.compiled = {}
        s.spec = arm()
        s.tbufs = {}

    # ---- levers
    @torch.no_grad()
    def set_merge(s, on):
        if on == s.merged:
            return
        if on:
            s.lora_base = [m.get_base_layer().weight.detach().to("cpu", copy=True) for m in s.lora]   # CPU: fits 1g
            for m in s.lora:
                m.merge()
        else:
            for m in s.lora:
                m.unmerge()
            for m, w in zip(s.lora, s.lora_base):   # unmerge is not bit-exact in bf16: restore the saved weights
                m.get_base_layer().weight.copy_(w)
            s.lora_base = None
        s.merged = on

    def set_compile(s, on):
        if not on:
            s.static.evict_fn = None
        blocks = list(s.live.model.blocks) + list(s.live.model.vace_blocks)
        for b in blocks:
            if on:
                if id(b) not in s.compiled:
                    s.compiled[id(b)] = torch.compile(b._call_impl, dynamic=False)
                b._compiled_call_impl = s.compiled[id(b)]
            else:
                b._compiled_call_impl = None

    def configure(s, spec):
        s.spec = spec
        if not spec["static"] and getattr(s.static.attns[0], "fk_raw", None) is not None:
            s.drop_graphs()      # keeps small GPUs (h200_1g, 18 GB) from holding the eager and static caches at once
            s.static.free()
            torch.cuda.empty_cache()
        s.set_merge(spec["merge"])
        torch.backends.cudnn.benchmark = bool(spec["bench"])
        s.static.rot32 = bool(spec["rot32"])
        s.static.sage = bool(spec["sage"])
        if s.static.lowmem != bool(spec["lowmem"]):
            s.drop_graphs()
            s.static.compiled_evict = s.static.evict_fn = None    # the eviction's signature changes
        s.static.lowmem = bool(spec["lowmem"])

    # ---- control / decode
    def encoder(s, name):
        return s.extra[name]

    @torch.no_grad()
    def pack(s, k, rgb, cov):
        """live_cf.ControlPacker.pack with the control already on the GPU (the splat front end keeps it there)"""
        live = s.live
        video = rgb.permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)
        hole = (~cov)[None, None]
        video.masked_fill_(hole, 0)
        m = hole.to(live.vs.dtype)
        keep_in = video.to(live.vs.dtype) * (1 - m)
        enc = s.spec["enc"]
        keep = live.vs.encode("keep", keep_in) if enc == "wan" else s.extra[enc].encode(keep_in).to(live.vs.dtype) \
            if enc.startswith("tae:") else s.extra[enc].encode("keep", keep_in)
        edit = live.packer.zero_latent(k)
        mask = CF.fold_mask(hole[0, 0, -1].float()).to(keep)[None]
        return torch.cat((keep, edit, mask), dim=1)

    @torch.no_grad()
    def decode(s, z):
        dec = s.spec["dec"]
        if dec.startswith("tae:"):
            return s.extra[dec].decode(z)
        rgb = s.live.vs.decode(z) if dec == "wan" else s.extra[dec].decode(z)
        return rgb[0].permute(1, 2, 3, 0).add(1).mul(127.5).round().to(torch.uint8)

    def reset_streams(s):
        s.live.reset()
        for e in s.extra.values():
            e.reset()

    # ---- transformer
    def tensor_t(s, t):
        if t not in s.tbufs:
            s.tbufs[t] = torch.tensor([float(t)], dtype=torch.float32, device=s.live.device)
        return s.tbufs[t]

    def build_graphs(s, x, ctx):
        key = (s.merged, s.spec["compile"])
        if key in s.graphs:
            return s.graphs[key]
        live = s.live
        bufs = dict(x=x.clone(), t=s.tensor_t(1000.0).clone(), ctx=ctx.clone())

        def fwd():
            return live.model(hidden_states=bufs["x"], timestep=bufs["t"], encoder_hidden_states=live.text,
                              control_hidden_states=bufs["ctx"], control_hidden_states_scale=live.scales,
                              return_dict=False)[0]

        t0 = perf_counter()
        fg = Graphed(fwd, warmup=3)       # warm-up forwards only rewrite the current slot: harmless
        eg = Graphed(s.static.evict)      # captured, not run (capture does not execute kernels)
        L.sync()
        print(f"GRAPHS captured merge={key[0]} compile={key[1]} in {perf_counter() - t0:.1f}s", flush=True)
        s.graphs[key] = (bufs, fg, eg)
        return s.graphs[key]

    def drop_graphs(s):
        s.graphs.clear()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def forward(s, x, t, ctx, commit):
        live = s.live
        if not s.static.active:
            return live._forward(x, t, ctx, commit=commit)
        if s.spec["graphs"] and s.static.full:
            bufs, fg, eg = s.build_graphs(x, ctx)
            bufs["x"].copy_(x)
            bufs["t"].copy_(s.tensor_t(t))
            bufs["ctx"].copy_(ctx)
            v = fg.replay()
            if commit:
                v = v.clone()
                eg.replay()
            return v
        v = live.model(hidden_states=x, timestep=s.tensor_t(t), encoder_hidden_states=live.text,
                       control_hidden_states=ctx, control_hidden_states_scale=live.scales, return_dict=False)[0]
        if commit:
            s.static.commit()
        return v

    # ---- the loop
    @torch.no_grad()
    def run(s, rgb, cov, n_ticks, noise, timing=None, keep_latents=False, on_ctx=None):
        """rgb [N, H, W, 3] uint8 and cov [N, H, W] bool ON THE GPU; noise = pre-drawn device tensors.
        timing: None | "stages" (sync per stage) | "chunk" (sync once per chunk). -> frames (GPU uint8), rows, latents"""
        live = s.live
        spec = s.spec
        s.reset_streams()
        s.static.end()
        s.set_compile(False)
        if spec["static"]:
            s.static.begin(noise["x"][0], live.device, live.dtype)
        w, h = live.wh
        frames = torch.zeros((n_ticks, h, w, 3), dtype=torch.uint8, device=live.device)
        rows, latents = [], []
        sync = L.sync if timing else (lambda: None)
        ovl = spec["ovl"]
        main = torch.cuda.current_stream()
        if ovl and not hasattr(s, "sdec"):
            s.sdec, s.senc = torch.cuda.Stream(), torch.cuda.Stream()
        pending = None                       # ovl 2: (ctx of the next chunk, its ready event)
        nch = CF.n_chunks(n_ticks)

        def src_of(kk):
            return [min(t, n_ticks - 1) for t in CF.chunk_ticks(kk)]

        try:
            for k in range(nch):
                if L.STOP:
                    return None
                switched = False
                if spec["compile"] and s.static.full and s.live.model.blocks[0]._compiled_call_impl is None:
                    s.set_compile(True)      # steady state only: the fill phase has changing shapes
                    switched = True
                if spec["cevict"] and s.static.full and s.static.evict_fn is None:
                    s.static.compile_evict()
                ticks = CF.chunk_ticks(k)
                src = src_of(k)
                sync()
                t0 = perf_counter()
                if pending is not None:
                    ctx, ev = pending
                    main.wait_event(ev)
                    ctx.record_stream(main)
                    pending = None
                elif ovl >= 2:                      # every encoder call on the side stream (its caches live there)
                    s.senc.wait_stream(main)
                    with torch.cuda.stream(s.senc):
                        ctx = s.pack(k, rgb[src], cov[src])
                    main.wait_stream(s.senc)
                    ctx.record_stream(main)
                else:
                    ctx = s.pack(k, rgb[src], cov[src])
                if on_ctx:
                    on_ctx(k, ctx)
                if timing == "stages":
                    sync()
                t1 = perf_counter()
                x = noise["x"][k]
                schedule = live.first if k == 0 else live.later
                for i, t in enumerate(schedule):
                    last = i + 1 == len(schedule)
                    v = s.forward(x, t, ctx, commit=last and spec["commit"] == "last")
                    x0 = (x.double() - CF.sigma_of(t) * v.double()).to(v.dtype)
                    if not last:
                        nxt = CF.sigma_of(schedule[i + 1])
                        eps = noise["eps"][k][i]
                        x = ((1 - nxt) * x0.float() + nxt * eps.float()).to(eps.dtype)
                if timing == "stages":
                    sync()
                t2 = perf_counter()
                if ovl:
                    ready = torch.cuda.Event()
                    ready.record(main)
                    with torch.cuda.stream(s.sdec):
                        s.sdec.wait_event(ready)
                        x0.record_stream(s.sdec)
                        out = s.decode(x0)
                        out.record_stream(main)
                    if ovl >= 2 and k + 1 < nch:
                        with torch.cuda.stream(s.senc):
                            s.senc.wait_event(ready)
                            nsrc = src_of(k + 1)
                            nctx = s.pack(k + 1, rgb[nsrc], cov[nsrc])
                            ev = torch.cuda.Event()
                            ev.record(s.senc)
                        pending = (nctx, ev)
                else:
                    out = s.decode(x0)
                if timing == "stages":
                    sync()
                t3 = perf_counter()
                if spec["commit"] == "clean":
                    s.forward(x0, 0.0, ctx, commit=True)
                if ovl:
                    main.wait_stream(s.sdec)
                sync()
                t4 = perf_counter()
                keep = [i for i, t in enumerate(ticks) if t < n_ticks]
                frames[[ticks[i] for i in keep]] = out[keep]
                if keep_latents:
                    latents.append(x0.float().cpu())
                if timing:
                    row = dict(chunk=k, steps=len(schedule), static_full=s.static.full, switched=switched,
                               total_ms=1e3 * (t4 - t0))
                    if timing == "stages":
                        row.update(control_ms=1e3 * (t1 - t0), denoise_ms=1e3 * (t2 - t1), decode_ms=1e3 * (t3 - t2),
                                   commit_ms=1e3 * (t4 - t3))
                    rows.append(row)
        finally:
            s.static.end()
            s.set_compile(False)
            live.reset()
        return frames, rows, latents


def draw_noise(n_ticks, noise_id, device, dtype, h, w):
    """live_cf.LiveCF.run's draws, made ahead of time (they depend only on (noise id, chunk, step))"""
    xs, eps = [], []
    for k in range(CF.n_chunks(n_ticks)):
        g = torch.Generator().manual_seed(CF.noise_seed(noise_id, k))
        xs.append(torch.randn((1, 16, 1, h, w), generator=g).to(device, dtype))
        steps = len(CF.FIRST_STEPS if k == 0 else CF.STEPS)
        eps.append([torch.randn((1, 16, 1, h, w), generator=torch.Generator().manual_seed(
            CF.renoise_seed(noise_id, k, i))).to(device, dtype) for i in range(steps - 1)])
    return {"x": xs, "eps": eps}


# ------------------------------------------------------------------------------------------------------------ metrics
def steady(rows):
    return [r for r in rows if r["chunk"] > SINK + WINDOW]


def stage_summary(staged, e2e):
    st = steady(staged)
    out = {k: float(np.median([r[k] for r in st])) for k in ("control_ms", "denoise_ms", "decode_ms", "commit_ms")}
    out["staged_total_ms"] = float(np.median([r["total_ms"] for r in st]))
    tot = [r["total_ms"] for r in steady(e2e)]
    out["chunk_ms"] = float(np.median(tot))
    out["chunk_ms_p95"] = float(np.percentile(tot, 95))
    out["fps"] = 4000.0 / out["chunk_ms"]
    out["fps_p95"] = 4000.0 / out["chunk_ms_p95"]
    out["steady_chunks"] = len(tot)
    return out


def sharpness(frames):
    f = frames.astype(np.float32).mean(-1)
    return float(np.abs(np.diff(f, axis=1)).mean() + np.abs(np.diff(f, axis=2)).mean())


def compare_frames(a, b):
    d = a.astype(np.float32) - b.astype(np.float32)
    mse = float((d ** 2).mean())
    return {"identical": bool(np.array_equal(a, b)), "mae": float(np.abs(d).mean()),
            "psnr_db": float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else float("inf")}


def quality(frames, base, control=None, covered=None):
    out = compare_frames(frames, base)
    if control is not None:
        n = len(frames)
        m = covered[:n]
        out["control_mae"] = float(np.abs(frames.astype(np.float32) - control[:n])[m].mean())
        out["control_mae_base"] = float(np.abs(base.astype(np.float32) - control[:n])[m].mean())
    out["flicker"] = float(np.abs(np.diff(frames.astype(np.float32), axis=0)).mean())
    out["sharpness"] = sharpness(frames)
    out["sharpness_vs_base"] = out["sharpness"] / sharpness(base)
    return out


# ------------------------------------------------------------------------------------------------------------ calibrate
@torch.no_grad()
def calibrate(fast, rgb, cov, base_latents, base_frames, base_ctx, root):
    """tiny decoders on the base run's final latents vs the Wan decode (= base frames); tiny encoders on the same
    control vs the Wan keep latents; both latent conventions (normalised / raw) tried, the better one kept"""
    live = fast.live
    vs = live.vs
    res = {"decoders": {}, "encoders": {}}
    n = base_frames.shape[0]
    for name, e in fast.extra.items():
        for raw in ((False, True) if name.startswith("tae:") else (None,)):
            if raw is not None:
                e.raw_dec = raw
            e.reset()
            outs = []
            for z in base_latents:
                outs.append(fast.decode_with(name, z.to(live.device, live.dtype)).cpu().numpy())
            f = np.concatenate(outs)[:n]
            key = name if raw is None else f"{name}{'_raw' if raw else ''}"
            res["decoders"][key] = compare_frames(f, base_frames) | {"sharpness_vs_base": sharpness(f) / sharpness(
                base_frames)}
            print(f"CALIB decoder {key}: {res['decoders'][key]}", flush=True)
        for raw in ((False, True) if name.startswith("tae:") else (None,)):
            if raw is not None:
                e.raw_enc = raw
            e.reset()
            errs = []
            for k in range(len(base_ctx)):
                ticks = [min(t, n - 1) for t in CF.chunk_ticks(k)]
                video = rgb[ticks].permute(3, 0, 1, 2)[None].float().div(127.5).sub(1)
                hole = (~cov[ticks])[None, None]
                video.masked_fill_(hole, 0)
                keep_in = video.to(vs.dtype) * (1 - hole.to(vs.dtype))
                z = e.encode(keep_in) if name.startswith("tae:") else e.encode("keep", keep_in)
                ref = base_ctx[k][:, :16].float()
                errs.append(float(((z.float().cpu() - ref) ** 2).mean() / ref.var()))
            key = name if raw is None else f"{name}{'_raw' if raw else ''}"
            res["encoders"][key] = {"rel_mse": float(np.mean(errs)), "rel_mse_first": errs[0],
                                    "rel_mse_steady": float(np.mean(errs[1:]))}
            print(f"CALIB encoder {key}: {res['encoders'][key]}", flush=True)
    for name, e in fast.extra.items():   # keep the better convention
        if name.startswith("tae:"):
            e.raw_dec = res["decoders"][f"{name}_raw"]["psnr_db"] > res["decoders"][name]["psnr_db"]
            e.raw_enc = res["encoders"][f"{name}_raw"]["rel_mse"] < res["encoders"][name]["rel_mse"]
            res.setdefault("conventions", {})[name] = {"raw_dec": e.raw_dec, "raw_enc": e.raw_enc}
    tae = [k for k in fast.extra if k.startswith("tae:")]
    pick_dec = max(tae, key=lambda k: res["decoders"][k + ("_raw" if fast.extra[k].raw_dec else "")]["psnr_db"])
    pick_enc = min(tae, key=lambda k: res["encoders"][k + ("_raw" if fast.extra[k].raw_enc else "")]["rel_mse"])
    res["best_tae_decoder"], res["best_tae_encoder"] = pick_dec, pick_enc
    L.atomic_json(res, root / "calibrate.json")
    return res


# ------------------------------------------------------------------------------------------------------------ report
def big_label(width, text, sub=None):
    from PIL import Image, ImageDraw
    from stage1_preview import font

    h = 76 if sub else 52
    bar = Image.new("RGB", (width, h), (10, 12, 16))
    d = ImageDraw.Draw(bar)
    d.text((14, 8), text, fill=(255, 225, 120), font=font(30))
    if sub:
        d.text((14, 46), sub, fill=(200, 210, 220), font=font(20))
    return bar


def side_by_side(left, right, llabel, rlabel, lsub, rsub, title):
    from PIL import Image

    h, w = left.shape[:2]
    lb, rb = big_label(w, llabel, lsub), big_label(w, rlabel, rsub)
    head = big_label(2 * w + 8, title)
    out = Image.new("RGB", (2 * w + 8, head.height + lb.height + h), (0, 0, 0))
    out.paste(head, (0, 0))
    out.paste(lb, (0, head.height))
    out.paste(rb, (w + 8, head.height))
    out.paste(Image.fromarray(left), (0, head.height + lb.height))
    out.paste(Image.fromarray(right), (w + 8, head.height + lb.height))
    if out.height % 2:
        out = out.crop((0, 0, out.width, out.height - 1))
    return out


def write_compare(root, name, frames, base, results, n, ref_name="base", gpu=""):
    compare = root / "compare"
    compare.mkdir(parents=True, exist_ok=True)
    b, f = results[ref_name], results[name]
    gpu = gpu.replace("NVIDIA ", "").replace("MIG 1g.18gb MIG 1g.18gb (16 GiB)", "1g.18gb slice")
    lsub = f"{b['timing']['chunk_ms']:.0f} ms per 4 frames = {b['timing']['fps']:.1f} fps ({gpu})"
    rsub = f"{f['timing']['chunk_ms']:.0f} ms per 4 frames = {f['timing']['fps']:.1f} fps ({gpu})"
    title = f"{SCENE} live 832x480, same control + noise | right: {describe(results[name]['spec'])}"
    L.write_mp4((side_by_side(base[i], frames[i], "TODAY", f"FAST ({name})", lsub, rsub, f"{title} | t{i:03d}")
                 for i in range(n)), compare / f"{SCENE}_{name}_vs_today.mp4", fps=10)
    for i in (15, 35, 55):
        i = min(i, n - 1)
        side_by_side(base[i], frames[i], "TODAY", f"FAST ({name})", lsub, rsub, f"{title} | t{i:03d}") \
            .save(compare / f"{SCENE}_{name}_vs_today_t{i:03d}.jpg", quality=92)
        from PIL import Image
        Image.fromarray(frames[i]).save(compare / f"{SCENE}_{name}_t{i:03d}.png")
        Image.fromarray(base[i]).save(compare / f"{SCENE}_base_t{i:03d}.png")


def describe(spec):
    parts = []
    if spec["merge"]:
        parts.append("LoRA merged")
    if spec["graphs"]:
        parts.append("CUDA graphs")
    elif spec["static"]:
        parts.append("static cache")
    if spec["compile"]:
        parts.append("compiled")
    if spec["bench"]:
        parts.append("cudnn bench")
    if spec["dec"] != "wan":
        parts.append(f"decoder {spec['dec'].replace('tae:', '').replace('wanc', 'Wan compiled')}")
    if spec["enc"] != "wan":
        parts.append(f"encoder {spec['enc'].replace('tae:', '').replace('wanc', 'Wan compiled')}")
    if spec["commit"] == "last":
        parts.append("K/V from last step (no clean commit)")
    if spec.get("cevict") and not spec["compile"]:
        parts.append("compiled eviction")
    if spec.get("rot32"):
        parts.append("fp32 rotary")
    if spec.get("ovl"):
        parts.append("overlap decode" + (" + next encode" if spec["ovl"] >= 2 else ""))
    if spec.get("sage"):
        parts.append("SageAttention int8")
    if spec.get("lowmem"):
        parts.append("low-memory cache")
    return ", ".join(parts) or "today's path"


def summary_md(results, calib, gpu):
    lines = [f"# Live speed at 832x480 on {gpu}", "",
             "Steady state (K/V cache full), scene-0234, buffered control, noise 0, 4 fresh frames per chunk. "
             "Stage times from a run with a sync per stage; chunk ms / fps from a run with one sync per chunk.", "",
             "| arm | what | control | denoise | decode | commit | chunk ms | fps | peak GiB | frames vs today "
             "(MAE / PSNR) | sharpness vs today | flicker | control MAE (today) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        if "error" in r:
            lines.append(f"| {name} | {describe(r['spec'])} | FAILED: {r['error'][:80]} |||||||||| ")
            continue
        t, q = r["timing"], r["quality"]
        same = "identical" if q["identical"] else f"{q['mae']:.2f} / {q['psnr_db']:.1f} dB"
        lines.append(f"| {name} | {describe(r['spec'])} | {t['control_ms']:.0f} | {t['denoise_ms']:.0f} | "
                     f"{t['decode_ms']:.0f} | {t['commit_ms']:.0f} | {t['chunk_ms']:.0f} | {t['fps']:.1f} | "
                     f"{r['peak_gib']:.1f} | {same} | {q['sharpness_vs_base']:.3f} | {q['flicker']:.2f} | "
                     f"{q.get('control_mae', float('nan')):.1f} ({q.get('control_mae_base', float('nan')):.1f}) |")
    if calib:
        lines += ["", "Calibration (tiny decoders on today's latents vs the Wan decode; tiny encoders vs the Wan keep "
                  "latents):", "", "| decoder | MAE | PSNR | sharpness vs Wan |", "|---|---|---|---|"]
        for k, v in calib["decoders"].items():
            lines.append(f"| {k} | {v['mae']:.2f} | {v['psnr_db']:.1f} | {v['sharpness_vs_base']:.3f} |")
        lines += ["", "| encoder | rel. latent MSE | first chunk | steady |", "|---|---|---|---|"]
        for k, v in calib["encoders"].items():
            lines.append(f"| {k} | {v['rel_mse']:.4f} | {v['rel_mse_first']:.4f} | {v['rel_mse_steady']:.4f} |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------------ run
class VAEProxy:
    """the Wan VAE with its encoder / decoder swapped for compiled versions (same parameters, no copy)"""

    def __init__(s, vae, encoder, decoder):
        s._vae, s.encoder, s.decoder = vae, encoder, decoder

    def __getattr__(s, name):
        return getattr(s._vae, name)


def build_extra(live, names, device):
    extra, info = {}, {}
    vae = live.vs.vae
    for name in names:
        if name == "wanc":
            sv = CF.StreamVAE(vae, device)
            sv.vae = VAEProxy(vae, torch.compile(vae.encoder, dynamic=False), torch.compile(vae.decoder, dynamic=False))
            extra[name] = sv
            info[name] = {"file": "today's Wan 2.1 VAE", "licence": "Apache-2.0 (Wan 2.1)", "note": "torch.compile"}
            continue
        if name == "lightvae":
            try:
                lv, info[name] = load_lightvae(vae, device, live.vs.dtype)
            except Exception as exc:  # noqa: BLE001  (optional lever)
                print(f"LIGHTVAE skipped: {type(exc).__name__}: {exc}", flush=True)
                continue
            extra[name] = CF.StreamVAE(lv, device)
        else:
            tae, info[name] = load_tae(name.replace("tae:", ""), device)
            extra[name] = ChunkTAE(tae, device, live.vs.mean, live.vs.std)
    return extra, info


def decode_with(fast, name, z):
    saved = fast.spec
    fast.spec = dict(saved, dec=name)
    try:
        return fast.decode(z)
    finally:
        fast.spec = saved


FastLive.decode_with = decode_with


def run(a):
    from realook_composite import verify_stamp

    L.check_env()
    device = torch.device(L.DEVICE)
    dtype = torch.bfloat16
    torch._dynamo.config.cache_size_limit = 64
    root = a.root
    root.mkdir(parents=True, exist_ok=True)
    verify_stamp(E.SPRITE_STAMP)
    gpu = L.gpu_label(device)
    print(f"GPU {gpu} torch {torch.__version__}", flush=True)
    live, shared = CF.build(device, dtype, root)
    names = [f"tae:{n}" for n in TAE_FILES] + ([] if a.slice else ["lightvae"]) + ["wanc"]
    extra, licences = build_extra(live, names, device)
    fast = FastLive(live, extra)
    drive = E.drive_inputs(SCENE, E.load_sprite())
    rgb_np, cov_np = drive["variants"][True]
    n = min(TICKS, len(rgb_np))
    rgb = torch.from_numpy(np.ascontiguousarray(rgb_np[:n])).to(device)
    cov = torch.from_numpy(np.ascontiguousarray(cov_np[:n])).to(device)
    h, w = CF.WH[1] // 8, CF.WH[0] // 8
    noise = draw_noise(n, 0, device, dtype, h, w)
    plain_rgb, plain_cov = drive["variants"][False]          # adherence: splat-covered pixels outside our car sprite
    ctl_np = plain_rgb[:n].astype(np.float32)
    cov_ok = plain_cov[:n] & ~E.sprite_keep(E.load_sprite())[None]
    timing_path = root / "timing.json"
    results = json.loads(timing_path.read_text())["arms"] if (timing_path.exists() and a.resume) else {}
    frames_dir = root / "frames"
    frames_dir.mkdir(exist_ok=True)

    if a.slice:
        # h200_1g (16 GiB usable): today's full Wan VAE decode does not fit next to the model + cache (OOM), so the
        # slice run takes the A6000 calibration and uses the tiny-decoder path as its reference
        calib = json.loads((OUT / "a6000" / "calibrate.json").read_text())
        parity = "skipped on the slice (the full Wan decode runs out of memory)"
    else:
        # today's path once more for reference frames, latents and control latents (also warms cuDNN / cuBLAS)
        fast.configure(arm())
        ctxs = {}
        base_frames, _, base_lat = fast.run(rgb, cov, n, noise, keep_latents=True,
                                            on_ctx=lambda k, c: ctxs.__setitem__(k, c.float().cpu()))
        base_np = base_frames.cpu().numpy()
        ref = CF.LiveCF.run(live, rgb_np, cov_np, n, "buffered", 0)[0]   # the untouched live_cf loop
        parity = compare_frames(base_np, ref)
        print(f"PARITY fast loop (GPU control, pre-drawn noise) vs live_cf.run: {parity}", flush=True)
        calib = calibrate(fast, rgb, cov, base_lat, base_np, [ctxs[k] for k in sorted(ctxs)], root) \
            if "calibrate" in a.stages else json.loads((root / "calibrate.json").read_text())
    for name, e in extra.items():
        if name.startswith("tae:") and "conventions" in calib:
            e.raw_dec, e.raw_enc = (calib["conventions"][name][k] for k in ("raw_dec", "raw_enc"))
    best_dec, best_enc = a.dec or calib["best_tae_decoder"], a.enc or calib["best_tae_encoder"]
    table = arm_table(best_dec, best_enc, "lightvae" in extra)
    if a.slice:
        table = {"slice_taedec": arm(dec=best_dec), "slice_taedec_merge_graphs": arm(merge=True, graphs=True,
                                                                                         dec=best_dec)} | \
            {k: table[k] for k in ("stack_fast", "stack_fast_compile", "stack_fastest", "safe2", "safe2_ovl2",
                                   "safe2_merge_ovl2", "safe2_sage_ovl2", "safe2_merge_sage_ovl2", "graphs_lowmem",
                                   "safe2_lowmem_ovl2", "safe2_merge_lowmem_ovl2", "safe2_merge_sage_lowmem_ovl2")}
        # the slice levers, each alone on top of [CUDA graphs + low-memory cache + tiny decoder] (bit-identical to today
        # except the decoder); "slice_today" = graphs + low-memory cache + today's Wan decoder = today's exact frames
        lm = dict(graphs=True, lowmem=True)
        table["slice_today"] = arm(**lm)
        table["lm_tae"] = arm(**lm, dec=best_dec)
        for lever, kw in (("cevict", dict(cevict=True)), ("rot32", dict(rot32=True)), ("compile", dict(compile=True)),
                          ("encwanc", dict(enc="wanc")), ("ovl1", dict(ovl=1)), ("ovl2", dict(ovl=2)),
                          ("merge", dict(merge=True)), ("sage", dict(sage=True))):
            table[f"lm_tae_{lever}"] = arm(**lm, dec=best_dec, **kw)
        # the slice's safe stack keeps today's EAGER Wan encoder (compiled it is 3x slower on the slice: 1373 vs 475 ms)
        sl = dict(**lm, compile=True, cevict=True, rot32=True, dec=best_dec, merge=True)
        table["safe1g"] = arm(**sl)
        table["safe1g_ovl2"] = arm(**sl, ovl=2)
        fast.configure(table["slice_taedec"])
        base_np = fast.run(rgb, cov, n, noise)[0].cpu().numpy()
    if a.arms:
        missing = [k for k in a.arms if k not in table]
        if missing:
            raise ValueError(f"unknown arms {missing}")
        table = {k: table[k] for k in a.arms}           # the given order = priority (short jobs, resumable)
    frames = {}
    for name, spec in table.items():
        if name in results and "error" not in results[name] and (frames_dir / f"{name}.npy").exists():
            frames[name] = np.load(frames_dir / f"{name}.npy")
            results[name]["quality"] = quality(frames[name], base_np, ctl_np, cov_ok)
            continue
        if L.STOP:
            break
        print(f"ARM {name}: {describe(spec)}", flush=True)
        try:
            fast.configure(spec)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = perf_counter()
            fast.run(rgb, cov, min(WARM_TICKS, n), noise)                       # warm-up (graphs / compile built here)
            warm_s = perf_counter() - t0
            out, staged, _ = fast.run(rgb, cov, n, noise, timing="stages")
            _, e2e, _ = fast.run(rgb, cov, n, noise, timing="chunk")
            f = out.cpu().numpy()
            np.save(frames_dir / f"{name}.npy", f)
            frames[name] = f
            results[name] = {"spec": spec, "timing": stage_summary(staged, e2e), "quality": quality(f, base_np, ctl_np, cov_ok),
                             "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                             "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
                             "alloc_retries": torch.cuda.memory_stats(device).get("num_alloc_retries", 0),
                             "warmup_seconds": warm_s, "rows_staged": staged, "rows_e2e": e2e}
            t, q = results[name]["timing"], results[name]["quality"]
            print(f"RESULT {name}: control {t['control_ms']:.0f} denoise {t['denoise_ms']:.0f} decode "
                  f"{t['decode_ms']:.0f} commit {t['commit_ms']:.0f} | chunk {t['chunk_ms']:.0f} ms = {t['fps']:.2f} fps "
                  f"| vs today identical={q['identical']} MAE {q['mae']:.2f} PSNR {q['psnr_db']:.1f} sharp "
                  f"{q['sharpness_vs_base']:.3f} | peak {results[name]['peak_gib']:.1f} GiB", flush=True)
        except Exception as exc:  # noqa: BLE001  (one lever failing must not lose the others)
            import traceback

            traceback.print_exc()
            results[name] = {"spec": spec, "error": f"{type(exc).__name__}: {exc}"}
            L.sync()
        finally:
            fast.configure(arm())
            if spec["graphs"]:
                fast.drop_graphs()
        L.atomic_json({"gpu": gpu, "torch": torch.__version__, "scene": SCENE, "ticks": n, "parity_vs_live_cf": parity,
                       "licences": licences, "arms": results}, timing_path)
    ref_name = "base"
    if a.slice:
        ref_name = "slice_today"
        if ref_name not in frames and (frames_dir / f"{ref_name}.npy").exists() and ref_name in results:
            frames[ref_name] = np.load(frames_dir / f"{ref_name}.npy")
        if ref_name in frames:       # quality of every arm vs today's exact frames on this GPU
            base_np = frames[ref_name]
            for name, f in frames.items():
                results[name]["quality"] = quality(f, base_np, ctl_np, cov_ok)
    # seed spread reference: today's path with noise 1 (quality scale for the MAE column)
    if "base" in frames and not a.slice:
        n1 = fast.run(rgb, cov, n, draw_noise(n, 1, device, dtype, h, w))[0].cpu().numpy()
        spread = compare_frames(n1, base_np)
        print(f"SEED_SPREAD today n0 vs n1: {spread}", flush=True)
    else:
        spread = None
    L.atomic_json({"gpu": gpu, "torch": torch.__version__, "scene": SCENE, "ticks": n, "parity_vs_live_cf": parity,
                   "seed_spread_n0_vs_n1": spread, "licences": licences, "arms": results}, timing_path)
    md = summary_md(results, calib, gpu)
    if spread:
        md += f"\nSeed spread (today's path, noise 0 vs noise 1): MAE {spread['mae']:.2f}, PSNR {spread['psnr_db']:.1f} dB\n"
    md += f"\nParity of this loop vs live_cf.run (today): {parity}\n"
    (root / "summary.md").write_text(md)
    print(md, flush=True)
    if "video" in a.stages:
        for name in a.videos:
            if name in frames and "error" not in results.get(name, {"error": 1}):
                write_compare(root, name, frames[name], frames.get(ref_name, base_np), results,
                              min(VIDEO_TICKS, n), ref_name, gpu)
                print(f"VIDEO {name}", flush=True)
    print("RUN_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ self-test
def self_test():
    """CPU: (1) chunked TAE streaming == taehv parallel apply (decode and front-padded encode);
    (2) the static cache (eager, no graphs) == the CausalVACE cache through fill, switch and evictions"""
    torch.set_num_threads(4)
    torch.manual_seed(0)
    tae = taehv.TAEHV(checkpoint_path=None, arch_name="taew2_1").eval()
    for p in tae.parameters():
        p.data.normal_(0, 0.05)
    z = torch.randn(1, 5, 16, 6, 8)
    ref = tae.decode_video(z, parallel=True, show_progress_bar=False)            # [1, 17, 3, 48, 64]
    ct = ChunkTAE(tae, torch.device("cpu"))
    got = torch.cat([ct.decode(z[:, k:k + 1].permute(0, 2, 1, 3, 4)) for k in range(5)])
    ref8 = ref[0].mul(255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
    assert got.shape == ref8.shape, (got.shape, ref8.shape)
    diff = (got.int() - ref8.int()).abs().max().item()
    assert diff <= 1, diff
    video = torch.rand(1, 17, 3, 48, 64)
    padded = torch.cat([video[:, :1].expand(-1, 3, -1, -1, -1), video], 1)       # front padding: [f0 x4, f1..f4, ...]
    zref = tae.encode_video(padded, parallel=True, show_progress_bar=False)       # [1, 5, 16, 6, 8]
    ct.reset()
    zs = []
    for k in range(5):
        ticks = CF.chunk_ticks(k)
        clip = video[:, ticks].permute(0, 2, 1, 3, 4).mul(2).sub(1)              # [1, 3, F, H, W] in [-1, 1]
        zs.append(ct.encode(clip))
    zgot = torch.cat(zs, 2)
    err = (zgot - zref.permute(0, 2, 1, 3, 4)).abs().max().item()
    assert err < 1e-4, err
    print(f"SELFTEST chunked TAE == taehv parallel (decode max {diff}/255, front-padded encode max {err:.1e})", flush=True)

    # (2) static cache == eager cache, through the switch and several evictions
    from diffusers import WanVACETransformer3DModel

    torch.manual_seed(1)
    m = WanVACETransformer3DModel(num_layers=2, vace_layers=[0, 1], num_attention_heads=2, attention_head_dim=32,
                                  text_dim=4096, freq_dim=32, ffn_dim=96, vace_in_channels=96).eval()
    for p in m.parameters():
        p.data.add_(torch.randn_like(p) * 0.02)
    text = torch.zeros(1, 1, 4096)
    gen = torch.Generator().manual_seed(5)
    n = 9
    xs = torch.randn(1, 16, n, 4, 6, generator=gen)
    cs = torch.randn(1, 96, n, 4, 6, generator=gen)

    def kw(i, t):
        return dict(hidden_states=xs[:, :, i:i + 1], timestep=torch.tensor([float(t)]), encoder_hidden_states=text,
                    control_hidden_states=cs[:, :, i:i + 1])

    outs = {}
    for mode in ("eager", "static", "lowmem"):
        cv = CV.CausalVACE(m, 1, 3, "cache")
        sc = StaticCache(cv)
        sc.lowmem = mode == "lowmem"
        res = []
        with torch.no_grad():
            if mode != "eager":
                sc.begin(xs[:, :, :1], torch.device("cpu"), torch.float32)
            for i in range(n):
                if mode != "eager":
                    step = m(**kw(i, 700.0), return_dict=False)[0]
                    com = m(**kw(i, 0.0), return_dict=False)[0]
                    sc.commit()
                else:
                    step = cv.step(**kw(i, 700.0))
                    com = cv.commit(**kw(i, 0.0))
                res += [step, com]
            assert mode == "eager" or sc.full
        sc.end()
        cv.uninstall()
        outs[mode] = res
    for mode in ("static", "lowmem"):
        same = all(torch.equal(a, b) for a, b in zip(outs["eager"], outs[mode]))
        err = max((a - b).abs().max().item() for a, b in zip(outs["eager"], outs[mode]))
        assert err < 1e-5, (mode, err)
        print(f"SELFTEST {mode} cache == eager CausalVACE cache over {n} planes (sink 1, window 3, 5 evictions): "
              f"bit-identical {same}, max err {err:.1e}", flush=True)
    print("SELFTEST_OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("run", "self-test"))
    parser.add_argument("--root", type=Path, default=OUT / "a6000")
    parser.add_argument("--stages", default="calibrate,arms,video")
    parser.add_argument("--arms", default="")
    parser.add_argument("--videos", default="stack_safe,stack_safe_lvenc,stack_fast_compile,stack_fastest,merge,"
                        "commit_last", help="arms rendered side by side with today's path (from saved frames)")
    parser.add_argument("--slice", action="store_true", help="only the SLICE_ARMS subset (h200_1g timing)")
    parser.add_argument("--resume", action="store_true", help="reuse finished arms from timing.json + frames/")
    parser.add_argument("--dec", default="", help="tiny decoder for the stacks (default: the calibration winner)")
    parser.add_argument("--enc", default="", help="tiny encoder / lightvae for the stacks (default: calibration)")
    a = parser.parse_args()
    a.stages = tuple(x for x in a.stages.split(",") if x)
    a.arms = tuple(x for x in a.arms.split(",") if x)
    a.videos = tuple(x for x in a.videos.split(",") if x)
    signal.signal(signal.SIGUSR1, L.request_stop)
    signal.signal(signal.SIGTERM, L.request_stop)
    if a.stage == "self-test":
        L.DEVICE = "cpu"
        self_test()
    else:
        run(a)


if __name__ == "__main__":
    main()
