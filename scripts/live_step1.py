"""Live track, Step 1 (council/PLAN-realook-live.md): how much of the real look is lost by cutting 24 sampling steps to
a few, before anything causal is built.

Every arm uses the same model (Wan2.1-VACE-1.3B snapshot ec4d2cb + our r16 VACE LoRA runs/realook/fit-warm3e5/
checkpoint-03000.pt, keep conditioning), the same cleaned FF-GS controls (runs/realook/ffgs-clean), the same saved
starting noise (runs/realook/noise_seed0_a6000.pt, reused for every window as in today's eval), and the same 17-frame
windows of drives scene-0468 and scene-0043 (vace_aligned.window_assignment: a window every 8 ticks, each tick taken
from the window whose centre is nearest; not joined). That is exactly `slurm/realook.sh eval` without blending.

  a_unipc24        the teacher: UniPC, 24 steps (train_vace_sim.sample_rgb; checked bit for bit in the job)
  b_unipc4         the same UniPC sampler, 4 steps
  c_cv3_<text>_sNN the released CausVid bidirectional checkpoint 2 (tianweiy/CausVid bidirectional_checkpoint2/model.pt,
                   Wan2.1-T2V-1.3B fine-tuned by DMD) swapped in for every NON-VACE parameter of the VACE transformer,
                   keeping OUR VACE branch (vace_patch_embedding + vace_blocks with the LoRA). CausVid's own 3-step
                   sampler (configs/wan_bidirectional_dmd_from_scratch.yaml, warp_denoising_step false): timesteps
                   [1000, 757, 522] passed to the DiT as integers; at each step x0 = x_t - sigma_t * v (flow prediction),
                   then re-noise x0 to the next timestep with fresh Gaussian noise; the output is the last x0. sigma_t
                   comes from CausVid's FlowMatchScheduler(shift=8, sigma_min=0, extra_one_step=True).set_timesteps(1000)
                   table (nearest entry), as its add_noise / _convert_flow_pred_to_x0 do. No CFG (CausVid is CFG-distilled).
                   text: zeros (our baseline [1, 1, 4096] zeros) or pos2 (cached umT5 runs/realook/text2/pos2.pt,
                   [1, 512, 4096] zero-padded, CausVid's own padding convention); vace_context_scale NN/10 in
                   {0.7, 1.0, 1.3} (diffusers control_hidden_states_scale on all 15 VACE layers, in bf16).
  *_n1             opt-in (--arms): the same arm from a second starting noise (vace_aligned.fixed_noise(512x288, 1), CPU).

Re-noise draws for CausVid come from the CPU generator (seed = 1000 * noise_id + 1 + step), the same for every window, so
the arm is deterministic on any GPU, like the saved starting noise.

Licence: CausVid code and weights are CC BY-NC-SA 4.0 (GitHub LICENSE.md and the HF card text; the HF metadata field says
cc-by-nc-4.0). Research use only, non-commercial; outputs of arm (c) must not ship in anything commercial.

Stages (slurm/realook_live.sh chains them; outputs under --root, default runs/realook/live_step1):
  render     parity (base-block names/shapes/weights: T2V-1.3B vs VACE-1.3B base vs CausVid), forward timing (1 vs 5
             latent frames), every arm -> arms/<arm>/<scene>.pt (reused only with an identical identity), per-window
             sampler timing -> render_timing.json, parity.json
  report     per-arm per-drive MP4s of the output quadrant, one labelled side-by-side MP4 per drive, metrics vs the
             teacher -> compare/ (+ compare/timing.json merging render_timing.json and splat_profile.json)
  self-test  CPU: key conversion vs diffusers' converter, UniPC path == train_vace_sim.sample_rgb, CausVid sampler
             wiring, identity reuse rules, label bars and MP4 writing
"""
import argparse
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
for entry in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))  # appended: scripts_live/ and scripts_realook/ (set by the launcher) keep priority

SCENES = ("scene-0468", "scene-0043")
RUN = Path("runs/realook")
DEFAULT_ROOT = RUN / "live_step1"
CHECKPOINT = RUN / "fit-warm3e5/checkpoint-03000.pt"
CONTROL = RUN / "ffgs-clean"
NOISE = RUN / "noise_seed0_a6000.pt"
TEXT = RUN / "text2/pos2.pt"
REV = "ec4d2cb062b548996b179d493fdd05340de702a1"   # VACE snapshot of every realook eval (slurm/realook.sh)
TEACHER_EVAL = RUN / "eval-warm3e5-03000-{scene}/rgb/{scene}_s0.pt"   # today's 24-step renders (no identity recorded)
CAUSVID_REPO = "tianweiy/CausVid"
CAUSVID_FILE = "bidirectional_checkpoint2/model.pt"
CAUSVID_REV = "b545eb2728fc9d1515023a270b847f7b24b3aa89"
CAUSVID_SHA256 = "69e159caddf7f0b095f0dbd1553a38e4bfe5a7fc84278a81770d4ec5aea0e7bd"  # HF LFS etag = blob name
CAUSVID_LICENSE = ("CC BY-NC-SA 4.0 (tianweiy/CausVid GitHub LICENSE.md and HF model-card text; the HF metadata field "
                   "reads cc-by-nc-4.0): research only, non-commercial")
CAUSVID_TIMESTEPS = (1000, 757, 522)
CAUSVID_SHIFT = 8.0
RENDER_VERSION = 1  # bump when anything that changes rendered pixels changes
FRAMES = 17
VACE_PREFIXES = ("vace_blocks.", "vace_patch_embedding.")
# Inherited variables that would silently change the keep rule, the drive set or the text (slurm/realook.sh eval knobs).
FORBIDDEN_ENV = ("MRV_REPAINT", "MRV_ALPHA_THRESHOLD", "MRV_COVER_ERODE", "MRV_DRIVES", "MRV_TEXT", "MRV_NEG", "MRV_CFG",
                 "MRV_TEXT_REGION", "MRV_NOISE")
STOP = False
DEVICE = "cuda"  # the self-test runs the whole render on CPU


def on_gpu():
    return DEVICE == "cuda"


def sync():
    if on_gpu():
        torch.cuda.synchronize()


def request_stop(*_):
    global STOP
    STOP = True


# ---------------------------------------------------------------------------------------------------------------- arms
def arm_specs():
    arms = {
        "a_unipc24": dict(backbone="vace", sampler="unipc", steps=24, text="zeros", scale=1.0, noise=0,
                          label="(a) teacher: UniPC 24 steps"),
        "b_unipc4": dict(backbone="vace", sampler="unipc", steps=4, text="zeros", scale=1.0, noise=0,
                         label="(b) UniPC 4 steps"),
    }
    for text, tag in (("zeros", "text 0"), ("pos2", "umT5 pos2")):
        for scale in (0.7, 1.0, 1.3):
            arms[f"c_cv3_{text}_s{round(scale * 10):02d}"] = dict(
                backbone="causvid_bidir2", sampler="causvid", steps=3, text=text, scale=scale, noise=0,
                label=f"(c) CausVid 3-step, {tag}, VACE x{scale:.1f}")
    for name in ("a_unipc24", "b_unipc4", "c_cv3_zeros_s10", "c_cv3_pos2_s10"):
        arms[f"{name}_n1"] = dict(arms[name], noise=1, label=arms[name]["label"] + ", noise 1")
    return arms


ARMS = arm_specs()
DEFAULT_ARMS = tuple(name for name in ARMS if not name.endswith("_n1"))


def ordered(names):
    """VACE-backbone arms first, so the backbone is swapped exactly once."""
    return sorted(names, key=lambda name: (ARMS[name]["backbone"] != "vace", list(ARMS).index(name)))


# ------------------------------------------------------------------------------------------- CausVid -> diffusers keys
WRAPPER_INFIXES = ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.", "_orig_mod.")
_ATTN = {"self_attn": "attn1", "cross_attn": "attn2"}
KEY_RULES = (
    (r"patch_embedding\.(weight|bias)", r"patch_embedding.\1"),
    (r"text_embedding\.0\.(weight|bias)", r"condition_embedder.text_embedder.linear_1.\1"),
    (r"text_embedding\.2\.(weight|bias)", r"condition_embedder.text_embedder.linear_2.\1"),
    (r"time_embedding\.0\.(weight|bias)", r"condition_embedder.time_embedder.linear_1.\1"),
    (r"time_embedding\.2\.(weight|bias)", r"condition_embedder.time_embedder.linear_2.\1"),
    (r"time_projection\.1\.(weight|bias)", r"condition_embedder.time_proj.\1"),
    (r"head\.head\.(weight|bias)", r"proj_out.\1"),
    (r"head\.modulation", r"scale_shift_table"),
    (r"blocks\.(\d+)\.(self_attn|cross_attn)\.([qkv])\.(weight|bias)", None),
    (r"blocks\.(\d+)\.(self_attn|cross_attn)\.o\.(weight|bias)", None),
    (r"blocks\.(\d+)\.(self_attn|cross_attn)\.norm_([qk])\.weight", None),
    # Original Wan calls its affine cross-attention norm "norm3"; diffusers calls it norm2 (norm1/norm3 have no weights).
    (r"blocks\.(\d+)\.norm3\.(weight|bias)", r"blocks.\1.norm2.\2"),
    (r"blocks\.(\d+)\.ffn\.0\.(weight|bias)", r"blocks.\1.ffn.net.0.proj.\2"),
    (r"blocks\.(\d+)\.ffn\.2\.(weight|bias)", r"blocks.\1.ffn.net.2.\2"),
    (r"blocks\.(\d+)\.modulation", r"blocks.\1.scale_shift_table"),
)


def original_key(key):
    """CausVid generator key -> original Wan key: drop FSDP/compile wrappers and the wrapper's leading "model."."""
    for infix in WRAPPER_INFIXES:
        key = key.replace(infix, "")
    return key[len("model."):] if key.startswith("model.") else key


def diffusers_key(key):
    for pattern, target in KEY_RULES:
        match = re.fullmatch(pattern, key)
        if not match:
            continue
        if target is not None:
            return match.expand(target)
        block, attn = match.group(1), _ATTN[match.group(2)]
        if ".norm_" in key:
            return f"blocks.{block}.{attn}.norm_{match.group(3)}.weight"
        if re.search(r"\.o\.(weight|bias)$", key):
            return f"blocks.{block}.{attn}.to_out.0.{match.group(3)}"
        return f"blocks.{block}.{attn}.to_{match.group(3)}.{match.group(4)}"
    return None


IGNORED_KEYS = ("freqs",)  # original Wan's rotary table, if a checkpoint carries it; diffusers rebuilds its own


def convert_wan_state(state):
    """Original-format Wan DiT state dict (CausVid generator) -> diffusers WanTransformer names; refuses unknown keys."""
    converted, unknown = {}, []
    for key, tensor in state.items():
        if original_key(key) in IGNORED_KEYS:
            continue
        name = diffusers_key(original_key(key))
        if name is None:
            unknown.append(key)
        elif name in converted:
            raise ValueError(f"two CausVid keys map to {name}")
        else:
            converted[name] = tensor
    if unknown:
        raise ValueError(f"{len(unknown)} CausVid keys have no diffusers name, e.g. {unknown[:5]}")
    return converted


def base_parameters(model):
    """Every non-VACE parameter of the (LoRA-wrapped) VACE transformer: the part a T2V backbone can replace."""
    return {name: p for name, p in model.named_parameters()
            if not name.startswith(VACE_PREFIXES) and "lora_" not in name}


def check_swap_names(base, converted):
    """Strict base-block parity: same names, same shapes, or no CausVid arm runs."""
    missing, extra = sorted(set(base) - set(converted)), sorted(set(converted) - set(base))
    shapes = sorted(name for name in set(base) & set(converted)
                    if tuple(base[name].shape) != tuple(converted[name].shape))
    if missing or extra or shapes:
        raise ValueError(f"CausVid backbone does not fit the VACE base blocks: missing {missing[:5]} ({len(missing)}), "
                         f"extra {extra[:5]} ({len(extra)}), shape mismatches {shapes[:5]} ({len(shapes)})")


def file_stamp(path):
    real = Path(path).resolve()
    stat = real.stat()
    return {"realpath": str(real), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def verify_causvid(root, path=None):
    """Login node, once: hash the downloaded checkpoint against the HF LFS etag and record where it lives. (mlp's HF
    cache resolves blobs into a shared store with other names, so the blob name cannot stand in for the hash.)"""
    path = Path(path or causvid_path())
    digest = sha256_file(path)
    if digest != CAUSVID_SHA256:
        raise SystemExit(f"{path}: sha256 {digest} != {CAUSVID_SHA256}")
    record = {"repo": CAUSVID_REPO, "file": CAUSVID_FILE, "revision": CAUSVID_REV, "sha256": digest,
              "licence": CAUSVID_LICENSE, **file_stamp(path)}
    atomic_json(record, Path(root) / "causvid_verified.json")
    print(f"CAUSVID_VERIFIED {record}", flush=True)


def check_causvid_record(root, path):
    record_path = Path(root) / "causvid_verified.json"
    if not record_path.exists():
        raise ValueError(f"{record_path} missing: run `bash slurm/realook_live.sh download` on the login node")
    record = json.loads(record_path.read_text())
    if record.get("sha256") != CAUSVID_SHA256 or {k: record.get(k) for k in ("realpath", "size", "mtime_ns")} != \
            file_stamp(path):
        raise ValueError(f"{path} changed since it was hashed ({record_path}); re-run the download stage")


def load_causvid(path, root):
    """bidirectional_checkpoint2/model.pt -> {"generator": state}; weights_only (no arbitrary unpickling), mmap."""
    path = Path(path)
    check_causvid_record(root, path)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or "generator" not in payload:
        raise ValueError(f"{path}: expected a dict with a 'generator' state dict, got keys {list(payload)[:5]}")
    return payload["generator"], sorted(payload)


def causvid_path():
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(CAUSVID_REPO, CAUSVID_FILE, revision=CAUSVID_REV, local_files_only=True))


# ------------------------------------------------------------------------------------------------------------ samplers
def vace_scheduler(revision):
    from diffusers import UniPCMultistepScheduler
    from train_vace_sim import VACE

    return UniPCMultistepScheduler.from_pretrained(VACE, subfolder="scheduler", revision=revision,
                                                   local_files_only=True)


SCHEDULER = vace_scheduler  # self-test swaps this for an offline copy of the same config


def unipc_latent(model, context, text, steps, noise, revision):
    """train_vace_sim.sample_rgb minus the decode (zero text, no CFG, no text region, VACE scale 1)."""
    from train_vace_sim import predict

    scheduler = SCHEDULER(revision)
    scheduler.set_timesteps(steps, device=context.device)
    latent = noise.to(context.device)
    for t in scheduler.timesteps:
        if STOP:
            return None
        velocity = predict(model, latent, t[None], context, text)
        latent = scheduler.step(velocity, t, latent, return_dict=False)[0]
    return latent


def causvid_sigmas():
    """CausVid FlowMatchScheduler(shift=8, sigma_min=0, extra_one_step=True).set_timesteps(1000, training=True)."""
    sigmas = torch.linspace(1.0, 0.0, 1000 + 1)[:-1]
    sigmas = CAUSVID_SHIFT * sigmas / (1 + (CAUSVID_SHIFT - 1) * sigmas)
    return sigmas, sigmas * 1000


def causvid_sigma(t):
    sigmas, timesteps = causvid_sigmas()
    return float(sigmas[torch.argmin((timesteps - float(t)).abs())])


def renoise_seed(noise_id, step):
    return 1000 * noise_id + 1 + step


def causvid_latent(model, context, text, noise, scale, noise_id, timesteps=CAUSVID_TIMESTEPS):
    """CausVid BidirectionalInferencePipeline.inference on our VACE transformer (see the module docstring)."""
    device = context.device
    scales = torch.full((len(model.config.vace_layers),), float(scale), dtype=context.dtype, device=device)
    x = noise.to(device).float()
    x0 = None
    for k, t in enumerate(timesteps):
        if STOP:
            return None
        sigma = causvid_sigma(t)
        v = model(hidden_states=x.to(context.dtype), timestep=torch.tensor([int(t)], dtype=torch.long, device=device),
                  encoder_hidden_states=text, control_hidden_states=context, control_hidden_states_scale=scales,
                  return_dict=False)[0]
        x0 = (x.double() - sigma * v.double()).float()
        if k + 1 < len(timesteps):
            nxt = causvid_sigma(timesteps[k + 1])
            eps = torch.randn(x.shape, generator=torch.Generator().manual_seed(renoise_seed(noise_id, k))).to(device)
            x = (1 - nxt) * x0 + nxt * eps
    return x0


def decode_rgb(vae, latent):
    """Exactly the tail of train_vace_sim.sample_rgb: uint8 [F, H, W, 3]."""
    from mrv.wan_cond import wan_decode

    rgb = wan_decode(vae, latent)[0].permute(1, 2, 3, 0)
    return (rgb.add(1).mul(127.5)).round().byte().cpu().numpy()


def sample_latent(spec, model, context, texts, noises):
    noise = noises[spec["noise"]]
    if tuple(noise.shape) != (1, 16) + tuple(context.shape[2:]):
        raise ValueError(f"noise shape {tuple(noise.shape)} does not fit the context {tuple(context.shape)}")
    if spec["sampler"] == "unipc":
        if spec["scale"] != 1.0 or spec["text"] != "zeros":
            raise ValueError("the UniPC arms are the zero-text, scale-1 teacher path")
        return unipc_latent(model, context, texts["zeros"], spec["steps"], noise, REV)
    return causvid_latent(model, context, texts[spec["text"]], noise, spec["scale"], spec["noise"])


# -------------------------------------------------------------------------------------------------------- identities
def sha256_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arm_identity(name, shared, control):
    spec = {key: value for key, value in ARMS[name].items() if key != "label"}
    identity = {"render_version": RENDER_VERSION, "arm": name, "spec": spec, "control": control,
                "checkpoint_sha256": shared["checkpoint_sha256"], "revision": REV,
                "noise_sha256": shared["noise_sha256"][spec["noise"]], "baseline_code": shared["baseline_code"],
                "keep_rule": shared["keep_rule"], "dtype": shared["dtype"]}
    if spec["text"] != "zeros":
        identity["text_sha256"] = shared["text_sha256"]
    if spec["sampler"] == "causvid":
        identity["causvid"] = {"repo": CAUSVID_REPO, "file": CAUSVID_FILE, "revision": CAUSVID_REV,
                               "sha256": CAUSVID_SHA256, "timesteps": list(CAUSVID_TIMESTEPS), "shift": CAUSVID_SHIFT}
    return identity


def reusable(path, identity):
    """True if a finished output has exactly this identity; refuses (raises) a finished output made from other inputs."""
    if not path.exists():
        return False
    saved = torch.load(path, map_location="cpu", weights_only=True).get("identity")
    if saved != identity:
        changed = sorted(key for key in set(saved or {}) | set(identity)
                         if (saved or {}).get(key) != identity.get(key))
        raise ValueError(f"{path}: made from other inputs ({changed}); move it aside to re-render")
    return True


def atomic_torch_save(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".partial")
    torch.save(state, staged)
    staged.replace(path)


def atomic_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".partial")
    staged.write_text(json.dumps(data, indent=2) + "\n")
    staged.replace(path)


def check_env():
    bad = [name for name in FORBIDDEN_ENV if os.environ.get(name)]
    if bad:
        raise SystemExit(f"refusing: {bad} set; the probe uses the baseline keep rule, drives and zero text")


# ------------------------------------------------------------------------------------------------------------ timing
def summarize(values):
    values = np.asarray(values, float)
    if not len(values):
        return None
    return {"n": int(len(values)), "mean": float(values.mean()), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "min": float(values.min()), "max": float(values.max())}


def cuda_time(fn, warmup=3, repeat=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return summarize(times)  # milliseconds


@torch.no_grad()
def forward_timing(model, vae, context, texts):
    """One DiT forward (VACE branch + 30 base blocks, LoRA unmerged) over 1 vs 5 latent frames; VAE decode 1/2/5 latents."""
    device, dtype = context.device, context.dtype
    result = {"unit": "ms", "latent_hw": list(context.shape[-2:]), "forward": {}, "vae_decode": {}, "vae_encode": {}}
    for frames in (1, 5):
        x = torch.randn((1, 16, frames) + tuple(context.shape[-2:]), generator=torch.Generator().manual_seed(9)).to(device)
        c = context[:, :, :frames].contiguous()
        t = torch.tensor([500], device=device)
        for name, text in texts.items():
            ms = cuda_time(lambda: model(hidden_states=x.to(dtype), timestep=t, encoder_hidden_states=text,
                                         control_hidden_states=c, return_dict=False))
            result["forward"][f"{frames}_latent_text_{name}"] = ms
            print(f"FORWARD {frames} latent(s) text={name}: median {ms['median']:.1f} ms", flush=True)
    from mrv.wan_cond import wan_decode, wan_encode

    z = torch.randn((1, 16, 5) + tuple(context.shape[-2:]), generator=torch.Generator().manual_seed(10)).to(device)
    for latents in (1, 2, 5):
        ms = cuda_time(lambda: wan_decode(vae, z[:, :, :latents]), warmup=2, repeat=5)
        result["vae_decode"][f"{latents}_latent_{4 * latents - 3}_frames"] = ms
    video = torch.zeros((1, 3, FRAMES, 8 * context.shape[-2], 8 * context.shape[-1]), device=device)
    result["vae_encode"]["17_frames"] = cuda_time(lambda: wan_encode(vae, video), warmup=2, repeat=5)
    result["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
    return result


# ------------------------------------------------------------------------------------------------------------ parity
def t2v_index():
    """The cached Wan2.1-T2V-1.3B-Diffusers transformer index (pinned revision); raises if it is not cached."""
    from huggingface_hub import hf_hub_download
    from train_vace_sim import BASE, BASE_REVISION

    return Path(hf_hub_download(BASE, "transformer/diffusion_pytorch_model.safetensors.index.json",
                                revision=BASE_REVISION, local_files_only=True))


@torch.no_grad()
def parity_report(model, vace_base, converted, device):
    """T2V-1.3B vs VACE-1.3B base vs CausVid: names, shapes, configs and relative weight differences."""
    from safetensors import safe_open

    report = {"vace_base_parameters": len(vace_base), "causvid_parameters": len(converted),
              "names_and_shapes_vace_vs_causvid": "identical"}  # check_swap_names already enforced it
    t2v = None
    try:
        index = t2v_index()
        config = json.loads(index.with_name("config.json").read_text())
        t2v = {}
        for shard in sorted(set(json.loads(index.read_text())["weight_map"].values())):
            with safe_open(str(index.with_name(shard)), framework="pt") as handle:
                for key in handle.keys():
                    t2v[key] = handle.get_tensor(key)
        vace_config = dict(model.config)
        shared = ("num_layers", "num_attention_heads", "attention_head_dim", "ffn_dim", "text_dim", "freq_dim",
                  "in_channels", "out_channels", "patch_size", "qk_norm", "cross_attn_norm", "eps", "rope_max_seq_len")
        report["config_t2v_vs_vace"] = {key: {"t2v": config.get(key), "vace": vace_config.get(key)} for key in shared
                                        if json.dumps(config.get(key)) != json.dumps(vace_config.get(key))} or "identical"
        missing, extra = sorted(set(vace_base) - set(t2v)), sorted(set(t2v) - set(vace_base))
        shapes = sorted(k for k in set(vace_base) & set(t2v) if tuple(vace_base[k].shape) != tuple(t2v[k].shape))
        report["names_and_shapes_t2v_vs_vace_base"] = (
            "identical" if not (missing or extra or shapes) else
            {"only_vace": missing[:20], "only_t2v": extra[:20], "shape_mismatch": shapes[:20]})
    except Exception as error:  # noqa: BLE001 - T2V not cached: names/shapes vs CausVid only
        report["t2v"] = f"unavailable: {error}"
        t2v = None

    def rel(a, b):
        a, b = a.to(device, torch.float32), b.to(device, torch.float32)
        return float((a - b).norm() / b.norm().clamp(min=1e-12))

    def group(name):
        parts = name.split(".")
        return ".".join(parts[:2]) if parts[0] == "blocks" else parts[0]

    pairs = {"causvid_vs_vace_base": (converted, vace_base)}
    if t2v is not None:
        pairs |= {"vace_base_vs_t2v": (vace_base, t2v), "causvid_vs_t2v": (converted, t2v)}
    for label, (left, right) in pairs.items():
        groups = {}
        total_diff = total_norm = 0.0
        common = sorted(set(left) & set(right))
        comparable = [n for n in common if tuple(left[n].shape) == tuple(right[n].shape)]
        for name in comparable:
            a, b = left[name].to(device, torch.float32), right[name].to(device, torch.float32)
            diff, norm = float((a - b).norm()) ** 2, float(b.norm()) ** 2
            total_diff, total_norm = total_diff + diff, total_norm + norm
            g = groups.setdefault(group(name), [0.0, 0.0, 0])
            g[0], g[1], g[2] = g[0] + diff, g[1] + norm, g[2] + int((a == b).all())
        report[label] = {
            "tensors_compared": len(comparable), "skipped_shape_mismatch": len(common) - len(comparable),
            "relative_l2_all": math.sqrt(total_diff / max(total_norm, 1e-30)),
            "by_group": {g: {"relative_l2": math.sqrt(d / max(n, 1e-30)), "identical_tensors": same}
                         for g, (d, n, same) in groups.items()},
        }
        print(f"PARITY {label} relative L2 {report[label]['relative_l2_all']:.4g}", flush=True)
    return report


# ------------------------------------------------------------------------------------------------------------ render
def load_vace_with_lora(device, dtype):
    from peft import LoraConfig
    from train_vace_sim import BASE_REVISION, TARGET_MODULES, load_transformer
    from vace_aligned import FORMAT

    payload = CHECKPOINT.read_bytes()
    checkpoint_sha256 = hashlib.sha256(payload).hexdigest()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    del payload
    identity = {"revision": REV, "base": BASE_REVISION, "size": (512, 288), "frames": FRAMES, "conditioning": FORMAT}
    expected = checkpoint["identity"]
    if any(expected.get(key) != identity.get(key) for key in identity):  # as train_vace_sim.run_on_device
        raise ValueError("Checkpoint model identity changed")
    model = load_transformer(REV, dtype, None, stage=False, disable_mmap=True).to(device)
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=16, lora_alpha=16, target_modules=TARGET_MODULES))
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if set(checkpoint["lora"]) != set(parameters):
        raise ValueError("Checkpoint trainable parameters differ")
    with torch.no_grad():
        for name, p in parameters.items():
            p.copy_(checkpoint["lora"][name])
    model.requires_grad_(False)
    if model.config.vace_in_channels != 96:
        raise ValueError("Unexpected VACE context channel count")
    return model.eval(), checkpoint_sha256


def vace_fingerprint(model):
    """A checksum of the VACE branch (incl. LoRA), to prove the backbone swap never touches it."""
    return float(sum(p.detach().double().sum() for n, p in model.named_parameters() if n.startswith(VACE_PREFIXES)))


@torch.no_grad()
def swap_backbone(model, state):
    for name, p in base_parameters(model).items():
        p.copy_(state[name])


def drive_plan(n_ticks, selected):
    """render_real's (non-blended) windows: [(start, indices of accepted ticks it renders)]."""
    from vace_aligned import window_assignment

    plan = []
    for start, assigned in window_assignment(n_ticks).items():
        indices = [i for i in assigned if selected[i]]
        if indices:
            plan.append((start, indices))
    return plan


def window_inputs(rgb, coverage, start):
    clip_rgb, clip_coverage = rgb[start:start + FRAMES], coverage[start:start + FRAMES]
    if len(clip_rgb) < FRAMES:  # as render_real: zero-pad a short final clip
        pad = FRAMES - len(clip_rgb)
        clip_rgb = np.pad(clip_rgb, ((0, pad), (0, 0), (0, 0), (0, 0)))
        clip_coverage = np.pad(clip_coverage, ((0, pad), (0, 0), (0, 0)))
    return clip_rgb, clip_coverage


@torch.no_grad()
def render(a):
    from mrv.chase_wh import BASE_WH
    from mrv.guide import CROP
    import train_vace_sim
    from vace_aligned import coverage_settings, encode_context, fixed_noise, real_inputs

    check_env()
    arms = ordered(a.arms)
    device = torch.device(DEVICE)
    if on_gpu():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    else:
        dtype = torch.float32
    root = a.root
    (root / "arms").mkdir(parents=True, exist_ok=True)
    started = perf_counter()

    noise_payload = NOISE.read_bytes()
    noises = {0: torch.load(io.BytesIO(noise_payload), map_location="cpu", weights_only=True).float()}
    noise_sha = {0: hashlib.sha256(noise_payload).hexdigest()}
    if any(ARMS[name]["noise"] == 1 for name in arms):
        noises[1] = fixed_noise(BASE_WH, 1)
        noise_sha[1] = "fixed_noise(512x288, seed 1): " + hashlib.sha256(noises[1].numpy().tobytes()).hexdigest()
    for noise in noises.values():
        if tuple(noise.shape[:3]) != (1, 16, 5) or not torch.isfinite(noise).all():
            raise ValueError("bad starting noise")
    threshold, erode = coverage_settings()
    shared = {
        "noise_sha256": noise_sha, "text_sha256": sha256_file(TEXT), "dtype": str(dtype),
        "keep_rule": {"alpha_threshold": threshold, "cover_erode": erode, "repaint": False},
        "baseline_code": {name: sha256_file(Path(sys.modules[module].__file__)) for name, module in
                          (("train_vace_sim.py", "train_vace_sim"), ("vace_aligned.py", "vace_aligned"))},
    }

    print("LOADING VAE + VACE + LoRA", flush=True)
    vae = train_vace_sim.load_codec(device, dtype, disable_mmap=True)
    model, shared["checkpoint_sha256"] = load_vace_with_lora(device, dtype)
    texts = {"zeros": torch.zeros((1, 1, model.config.text_dim), dtype=dtype, device=device),
             "pos2": torch.load(TEXT, map_location="cpu", weights_only=True).to(device, dtype)}
    if tuple(texts["pos2"].shape) != (1, 512, 4096):
        raise ValueError(f"{TEXT}: expected [1, 512, 4096]")
    print(f"MODELS_LOADED {perf_counter() - started:.1f}s", flush=True)

    # Base-block parity first: CausVid must fit every non-VACE parameter by name and shape, or no (c) arm runs.
    converted, failure = None, None
    if any(ARMS[name]["backbone"] == "causvid_bidir2" for name in arms):
        base = base_parameters(model)
        vace_base = {k: p.detach().to("cpu", copy=True) for k, p in base.items()}
        try:
            print("LOADING CausVid bidirectional checkpoint 2", flush=True)
            t0 = perf_counter()
            state, payload_keys = load_causvid(causvid_path(), root)
            converted = convert_wan_state(state)
            check_swap_names(base, converted)
            causvid_seconds = perf_counter() - t0
            parity = parity_report(model, vace_base, converted, device)
            parity.update(causvid_payload_keys=payload_keys, causvid_load_seconds=causvid_seconds,
                          causvid_generator_dtypes=sorted({str(t.dtype) for t in converted.values()}))
        except Exception as error:  # noqa: BLE001 - recorded, (c) dropped, job fails at the end
            failure = f"{type(error).__name__}: {error}"
            parity, converted = {"error": failure}, None
            arms = [name for name in arms if ARMS[name]["backbone"] != "causvid_bidir2"]
            print(f"CAUSVID_UNUSABLE {failure}: dropping the (c) arms", flush=True)
        parity.update(causvid_licence=CAUSVID_LICENSE, causvid={
            "repo": CAUSVID_REPO, "file": CAUSVID_FILE, "revision": CAUSVID_REV, "sha256": CAUSVID_SHA256})
        atomic_json(parity, root / "parity.json")
        del vace_base

    # Controls and contexts: encoded once per window, shared by every arm.
    drives, encode_seconds = {}, []
    for scene in SCENES:
        raw, rgb, coverage, delta, source = real_inputs(CONTROL, scene, BASE_WH, "native", camera_only=False)
        selected = (raw["ok"] & ~raw["hard"]).numpy()
        plan = drive_plan(len(raw["ticks"]), selected)
        contexts = {}
        for start, _ in plan:
            sync()
            t0 = perf_counter()
            contexts[start] = encode_context(vae, *window_inputs(rgb, coverage, start))
            sync()
            encode_seconds.append(perf_counter() - t0)
        drives[scene] = dict(raw=raw, selected=selected, plan=plan, contexts=contexts, source=source,
                             shape=rgb.shape)
        print(f"CONTEXTS {scene} ticks={len(raw['ticks'])} accepted={int(selected.sum())} windows={len(plan)}",
              flush=True)

    timing_path = root / "render_timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    timing.update(device=torch.cuda.get_device_name(device) if on_gpu() else "cpu", torch=torch.__version__,
                  dtype=str(dtype),
                  context_encode_seconds_per_window=summarize(encode_seconds))
    timing.setdefault("arms", {})
    first = next(iter(drives.values()))
    example = first["contexts"][first["plan"][0][0]]
    if not a.skip_forward_timing and on_gpu():
        torch.cuda.reset_peak_memory_stats(device)
        timing["forward_timing"] = forward_timing(model, vae, example, texts)
        atomic_json(timing, timing_path)

    # The teacher path must be today's sampler bit for bit (one window).
    if "a_unipc24" in arms:
        args = argparse.Namespace(sample_steps=24, seed=0, noise=noises[0], noise_file=NOISE, sixview=False,
                                  text_neg=None, text_region=False, text_zero=None, revision=REV)
        reference = train_vace_sim.sample_rgb(model, vae, example, texts["zeros"], args)
        mine = decode_rgb(vae, unipc_latent(model, example, texts["zeros"], 24, noises[0], REV))
        timing["teacher_sampler_bitwise_equal_to_sample_rgb"] = bool(np.array_equal(reference, mine))
        if not timing["teacher_sampler_bitwise_equal_to_sample_rgb"]:
            raise RuntimeError("unipc_latent + decode_rgb differs from train_vace_sim.sample_rgb")
        print("TEACHER_PATH sample_rgb parity OK", flush=True)

    backbone = "vace"
    for name in arms:
        if STOP:
            break
        spec = ARMS[name]
        todo = []
        for scene in SCENES:
            identity = arm_identity(name, shared, drives[scene]["source"])
            if not reusable(root / "arms" / name / f"{scene}.pt", identity):
                todo.append((scene, identity))
        if not todo:
            print(f"REUSED {name}", flush=True)
            continue
        if spec["backbone"] != backbone:
            if spec["backbone"] != "causvid_bidir2":
                raise ValueError("arms are ordered VACE first; no swap back is needed")
            before = vace_fingerprint(model)
            swap_backbone(model, converted)
            converted = None
            if vace_fingerprint(model) != before:
                raise RuntimeError("the backbone swap changed the VACE branch")
            backbone = spec["backbone"]
            print(f"SWAPPED backbone -> {backbone}", flush=True)
        record = timing["arms"].setdefault(name, {"spec": {k: v for k, v in spec.items()}, "drives": {}})
        for scene, identity in todo:
            drive = drives[scene]
            raw, selected = drive["raw"], drive["selected"]
            output = np.zeros(drive["shape"], np.uint8)
            denoise, decode = [], []
            for start, indices in drive["plan"]:
                if STOP:
                    break
                context = drive["contexts"][start]
                sync()
                t0 = perf_counter()
                latent = sample_latent(spec, model, context, texts, noises)
                sync()
                t1 = perf_counter()
                if latent is None:
                    break
                rgb = decode_rgb(vae, latent)
                sync()
                denoise.append(t1 - t0)
                decode.append(perf_counter() - t1)
                output[indices] = rgb[np.array(indices) - start]
            if STOP:
                break
            atomic_torch_save(raw | {
                "rgb": torch.from_numpy(output[:, CROP:].copy()).permute(0, 3, 1, 2).contiguous(),
                "crop_top": CROP, "identity": identity, "label": spec["label"], "method": f"live-step1-{name}",
            }, root / "arms" / name / f"{scene}.pt")
            accepted = int(selected.sum())
            record["drives"][scene] = {
                "windows": len(drive["plan"]), "accepted": accepted, "denoise_s_per_window": summarize(denoise),
                "decode_s_per_window": summarize(decode),
                "forwards_per_window": spec["steps"],
                "s_per_window_incl_encode": float(np.mean(denoise) + np.mean(decode) + np.mean(encode_seconds)),
                "s_per_accepted_frame": float((sum(denoise) + sum(decode)) / accepted),
            }
            atomic_json(timing, timing_path)
            print(f"ARM {name} {scene} denoise median {np.median(denoise):.3f}s decode {np.median(decode):.3f}s "
                  f"per window ({len(denoise)} windows)", flush=True)
    timing["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30 if on_gpu() else None
    timing["job_seconds"] = perf_counter() - started
    atomic_json(timing, timing_path)
    if STOP:
        raise SystemExit("STOPPED before finishing: rerun to resume (finished arms are reused)")
    if failure:
        raise SystemExit(f"RENDER_PARTIAL: arms (a)/(b) done, CausVid unusable ({failure}); see parity.json")
    print("RENDER_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def label_bar(width, text, height=22, fill=(18, 24, 31), color=(255, 220, 120)):
    from PIL import Image, ImageDraw
    from stage1_preview import font

    bar = Image.new("RGB", (width, height), fill)
    ImageDraw.Draw(bar).text((6, 3), text, fill=color, font=font(14))
    return bar


def tile(frame, text):
    from PIL import Image

    image = Image.fromarray(frame)
    bar = label_bar(image.width, text)
    out = Image.new("RGB", (image.width, image.height + bar.height))
    out.paste(bar, (0, 0))
    out.paste(image, (0, bar.height))
    return out


def grid(tiles, columns, title):
    from PIL import Image

    w, h = tiles[0].size
    rows = -(-len(tiles) // columns)
    header = label_bar(w * columns, title, height=26, fill=(8, 10, 14), color=(255, 255, 255))
    height = header.height + rows * h
    sheet = Image.new("RGB", (w * columns, height + height % 2), (8, 10, 14))
    sheet.paste(header, (0, 0))
    for i, image in enumerate(tiles):
        sheet.paste(image, ((i % columns) * w, header.height + (i // columns) * h))
    return sheet


def write_mp4(frames, path, fps=10):
    """frames: iterable of PIL images (even sizes); libx264 yuv420p. No drawtext needed: labels are in the pixels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.stem + ".partial.mp4")
    with subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-vcodec", "ppm",
                           "-framerate", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                           str(staged)], stdin=subprocess.PIPE) as video:
        for frame in frames:
            frame.save(video.stdin, format="PPM")
        video.stdin.close()
        if video.wait():
            raise RuntimeError(f"ffmpeg failed for {path}")
    staged.replace(path)


def held_indices(selected):
    """Ticks first..last accepted; a rejected tick shows the last accepted frame (as vace_aligned.real_panels)."""
    accepted = np.flatnonzero(selected)
    out, last = [], accepted[0]
    for i in range(accepted[0], accepted[-1] + 1):
        last = i if selected[i] else last
        out.append((i, last))
    return out


def frame_metrics(frames, teacher, selected, control=None, covered=None):
    """Accepted ticks only, uint8 [N, 3, H, W] tensors."""
    idx = np.flatnonzero(selected)
    x = frames[idx].float()
    result = {}
    if teacher is not None:
        t = teacher[idx].float()
        mse = (x - t).square().mean().item()
        result["mae_vs_teacher"] = (x - t).abs().mean().item()
        result["psnr_vs_teacher_db"] = 10 * math.log10(255**2 / mse) if mse > 0 else float("inf")

        def edges(v):
            return ((v[..., 1:, :] - v[..., :-1, :]).abs().mean() + (v[..., :, 1:] - v[..., :, :-1]).abs().mean()).item()

        result["edge_energy_ratio_vs_teacher"] = edges(x) / max(edges(t), 1e-9)
    steps = [(a, b) for a, b in zip(idx[:-1], idx[1:]) if b == a + 1]
    if steps:
        change = torch.stack([(frames[b].float() - frames[a].float()).abs().mean() for a, b in steps])
        result["frame_change_mean"] = change.mean().item()
        result["frame_change_p95"] = torch.quantile(change, 0.95).item()
    if control is not None:
        c, m = control[idx].float(), covered[idx][:, None].expand(-1, 3, -1, -1)
        result["mae_vs_control_on_covered"] = ((x - c).abs() * m).sum().item() / max(m.sum().item(), 1)
    return result


def report(a):
    from mrv.chase_wh import BASE_WH
    from mrv.guide import CROP
    from vace_aligned import real_inputs

    check_env()
    root = a.root
    compare = root / "compare"
    compare.mkdir(parents=True, exist_ok=True)
    with open(root / "report.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = {"arms": {}, "notes": [
            "metrics on accepted ticks of the output quadrant (rows 32: of the 512x288 render, as saved by render_real)",
            "edge_energy_ratio_vs_teacher < 1 = softer than the 24-step teacher",
            "frame_change = mean |frame t+1 - frame t| (0-255): flicker / motion",
            f"CausVid licence: {CAUSVID_LICENSE}"]}
        names = [name for name in ARMS if all((root / "arms" / name / f"{s}.pt").exists() for s in SCENES)]
        missing = [name for name in a.arms if name not in names]
        if missing:
            print(f"REPORT_INCOMPLETE missing arms {missing}", flush=True)
        for scene in SCENES:
            raw, rgb, coverage, _, _ = real_inputs(CONTROL, scene, BASE_WH, "native", camera_only=False)
            selected = (raw["ok"] & ~raw["hard"]).numpy()
            control = torch.from_numpy(rgb[:, CROP:].copy()).permute(0, 3, 1, 2)
            covered = torch.from_numpy(coverage[:, CROP:].copy()).float()
            outputs = {name: torch.load(root / "arms" / name / f"{scene}.pt", map_location="cpu",
                                        weights_only=True) for name in names}
            teacher = outputs.get("a_unipc24", {}).get("rgb")
            reference = Path(str(TEACHER_EVAL).format(scene=scene))
            if teacher is not None and reference.exists():  # today's render, made before identities were recorded
                old = torch.load(reference, map_location="cpu", weights_only=True)["rgb"]
                if old.shape == teacher.shape:
                    idx = np.flatnonzero(selected)
                    summary.setdefault("teacher_vs_existing_eval", {})[scene] = {
                        "path": str(reference), "mae": (old[idx].float() - teacher[idx].float()).abs().mean().item(),
                        "identical": bool(torch.equal(old[idx], teacher[idx]))}
            for name, saved in outputs.items():
                if not torch.equal(saved["ticks"], raw["ticks"]):
                    raise ValueError(f"{name} {scene}: tick timeline differs from the control")
                row = summary["arms"].setdefault(name, {"label": ARMS[name]["label"], "drives": {}})
                row["drives"][scene] = frame_metrics(saved["rgb"], None if name == "a_unipc24" else teacher,
                                                     selected, control, covered)
                path = compare / f"{scene}_{name}.mp4"
                source = root / "arms" / name / f"{scene}.pt"
                if not path.exists() or path.stat().st_mtime < source.stat().st_mtime:
                    frames = saved["rgb"].permute(0, 2, 3, 1).numpy()
                    write_mp4((tile(frames[j], f"{scene} t{int(raw['ticks'][i]):04d} | {ARMS[name]['label']}")
                               for i, j in held_indices(selected)), path)
            if names:
                panels = [("FF-GS clean control (input)", control.permute(0, 2, 3, 1).numpy())] + [
                    (ARMS[name]["label"], outputs[name]["rgb"].permute(0, 2, 3, 1).numpy()) for name in names]
                columns = 3

                def sheet(i, j):
                    title = (f"{scene} | tick {int(raw['ticks'][i]):04d} | same checkpoint-03000 VACE LoRA, cleaned "
                             f"controls, saved noise, 17-frame windows")
                    return grid([tile(frames[j], label) for label, frames in panels], columns, title)

                video = compare / f"{scene}_side_by_side.mp4"
                newest = max((root / "arms" / name / f"{scene}.pt").stat().st_mtime for name in names)
                stamp = video.with_suffix(".arms.json")
                if (not video.exists() or video.stat().st_mtime < newest
                        or not stamp.exists() or json.loads(stamp.read_text()) != names):
                    write_mp4((sheet(i, j) for i, j in held_indices(selected)), video)
                    stamp.write_text(json.dumps(names))
                accepted = np.flatnonzero(selected)
                middle = int(accepted[len(accepted) // 2])
                sheet(middle, middle).save(compare / f"{scene}_mid.jpg", quality=92)
            print(f"REPORT {scene} arms={len(names)}", flush=True)
        for name, row in summary["arms"].items():
            values = [d for d in row["drives"].values()]
            row["mean"] = {key: float(np.mean([d[key] for d in values])) for key in values[0]
                           if all(key in d for d in values)}
        atomic_json(summary, compare / "summary.json")
        timing = {"note": "seconds unless a field says ms; A6000 unless 'device' says otherwise"}
        for key, path in (("render", root / "render_timing.json"), ("splat_profile", root / "splat_profile.json"),
                          ("parity", root / "parity.json")):
            if path.exists():
                timing[key] = json.loads(path.read_text())
        timing["derived"] = derived_estimates(timing)
        atomic_json(timing, compare / "timing.json")
        if (root / "parity.json").exists():
            atomic_json(json.loads((root / "parity.json").read_text()), compare / "parity.json")
        print(f"REPORT_DONE {compare} complete={not missing}", flush=True)


def derived_estimates(timing):
    """Back-of-envelope live numbers from measured pieces (labelled estimates, not measurements)."""
    out = {}
    forward = timing.get("render", {}).get("forward_timing")
    if forward:
        f = forward["forward"]
        one, five = f.get("1_latent_text_zeros"), f.get("5_latent_text_zeros")
        dec = forward["vae_decode"]
        if one and five:
            out["forward_ms_1_latent"] = one["median"]
            out["forward_ms_5_latent"] = five["median"]
            out["forward_ratio_5_over_1"] = five["median"] / one["median"]
        d2, d5 = dec.get("2_latent_5_frames"), dec.get("5_latent_17_frames")
        if one and d2 and d5:
            marginal = (d5["median"] - d2["median"]) / 3  # ms to decode one more latent (4 frames), causal VAE
            out["vae_decode_ms_per_extra_latent_estimate"] = marginal
            for steps in (2, 3, 4):
                chunk = steps * one["median"] + marginal
                out[f"chunk_ms_{steps}step_1latent_4frames_estimate"] = chunk
                out[f"fps_{steps}step_1latent_estimate"] = 4000 / chunk
        out["note"] = ("chunk = steps x one 1-latent forward (no KV cache: a causal model also attends to history, so "
                       "this is a lower bound) + one marginal latent decode; excludes the splat front end and encode")
    profile = timing.get("splat_profile")
    if profile and "total_ms" in profile:
        out["splat_front_end_ms_per_tick_median"] = profile["total_ms"]["median"]
    return out


# --------------------------------------------------------------------------------------------------------- self-test
SCHEDULER_CONFIG = {  # Wan2.1-VACE-1.3B-diffusers ec4d2cb scheduler/scheduler_config.json (read on mlp, 3 Dec)
    "beta_end": 0.02, "beta_schedule": "linear", "beta_start": 0.0001, "disable_corrector": [],
    "dynamic_thresholding_ratio": 0.995, "final_sigmas_type": "zero", "flow_shift": 3.0, "lower_order_final": True,
    "num_train_timesteps": 1000, "predict_x0": True, "prediction_type": "flow_prediction",
    "rescale_betas_zero_snr": False, "sample_max_value": 1.0, "solver_order": 2, "solver_p": None,
    "solver_type": "bh2", "steps_offset": 0, "thresholding": False, "timestep_spacing": "linspace",
    "trained_betas": None, "use_beta_sigmas": False, "use_exponential_sigmas": False, "use_flow_sigmas": True,
    "use_karras_sigmas": False,
}


def tiny_original_state(layers=2, dim=64, heads=2, ffn=96, text=4096, freq=32):
    """A random original-format Wan DiT state dict with CausVid's "model." wrapper prefix."""
    g = torch.Generator().manual_seed(0)

    def r(*shape):
        return torch.randn(shape, generator=g)

    state = {"patch_embedding.weight": r(dim, 16, 1, 2, 2), "patch_embedding.bias": r(dim),
             "text_embedding.0.weight": r(dim, text), "text_embedding.0.bias": r(dim),
             "text_embedding.2.weight": r(dim, dim), "text_embedding.2.bias": r(dim),
             "time_embedding.0.weight": r(dim, freq), "time_embedding.0.bias": r(dim),
             "time_embedding.2.weight": r(dim, dim), "time_embedding.2.bias": r(dim),
             "time_projection.1.weight": r(6 * dim, dim), "time_projection.1.bias": r(6 * dim),
             "head.head.weight": r(16 * 4, dim), "head.head.bias": r(16 * 4), "head.modulation": r(1, 2, dim)}
    for i in range(layers):
        for attn in ("self_attn", "cross_attn"):
            for p in "qkvo":
                state[f"blocks.{i}.{attn}.{p}.weight"] = r(dim, dim)
                state[f"blocks.{i}.{attn}.{p}.bias"] = r(dim)
            state[f"blocks.{i}.{attn}.norm_q.weight"] = r(dim)
            state[f"blocks.{i}.{attn}.norm_k.weight"] = r(dim)
        state |= {f"blocks.{i}.norm3.weight": r(dim), f"blocks.{i}.norm3.bias": r(dim),
                  f"blocks.{i}.ffn.0.weight": r(ffn, dim), f"blocks.{i}.ffn.0.bias": r(ffn),
                  f"blocks.{i}.ffn.2.weight": r(dim, ffn), f"blocks.{i}.ffn.2.bias": r(dim),
                  f"blocks.{i}.modulation": r(1, 6, dim)}
    return {f"model.{k}": v for k, v in state.items()}


def tiny_vace(layers=2, dim=64, heads=2, ffn=96, freq=32):
    from diffusers import WanVACETransformer3DModel

    torch.manual_seed(0)
    return WanVACETransformer3DModel(num_layers=layers, vace_layers=[0], num_attention_heads=heads,
                                     attention_head_dim=dim // heads, text_dim=4096, freq_dim=freq, ffn_dim=ffn,
                                     vace_in_channels=96).eval()


def self_test():
    global SCHEDULER, STOP, CAUSVID_SHA256
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
    from peft import LoraConfig
    import train_vace_sim
    from train_vace_sim import TARGET_MODULES

    torch.set_num_threads(2)
    # 1. key conversion == diffusers' own converter, and fits the VACE base blocks exactly
    original = tiny_original_state()
    mine = convert_wan_state(original)
    theirs = convert_wan_transformer_to_diffusers({k[len("model."):]: v for k, v in original.items()})
    assert set(mine) == set(theirs), sorted(set(mine) ^ set(theirs))[:5]
    assert all(torch.equal(mine[k], theirs[k]) for k in mine)
    fsdp = {k.replace("blocks.0.", "blocks.0._fsdp_wrapped_module."): v for k, v in original.items()}
    assert set(convert_wan_state(fsdp)) == set(mine)
    assert set(convert_wan_state(original | {"model.freqs": torch.zeros(3)})) == set(mine)
    try:
        convert_wan_state(original | {"model.blocks.0.mystery.weight": torch.zeros(1)})
        raise AssertionError("an unknown key must be refused")
    except ValueError:
        pass
    model = tiny_vace()
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=TARGET_MODULES))
    base = base_parameters(model)
    assert not any(k.startswith("vace") or "lora" in k for k in base) and "blocks.1.attn2.norm_k.weight" in base
    check_swap_names(base, mine)
    try:
        check_swap_names(base, {k: v for k, v in mine.items() if k != "proj_out.bias"})
        raise AssertionError("a missing key must be refused")
    except ValueError:
        pass
    with torch.no_grad():  # nonzero LoRA, so the fingerprint covers it
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_()
    before = vace_fingerprint(model)
    swap_backbone(model, mine)
    assert vace_fingerprint(model) == before
    assert all(torch.equal(p.detach(), mine[k].to(p.dtype)) for k, p in base_parameters(model).items())
    print("SELFTEST key conversion == diffusers converter; swap leaves the VACE branch + LoRA untouched", flush=True)

    # 2. the UniPC arm path is train_vace_sim.sample_rgb exactly (tiny VACE + tiny Wan VAE, CPU)
    model = tiny_vace()
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=TARGET_MODULES))
    class OfflineUniPC:
        @staticmethod
        def from_pretrained(*_, **__):
            return UniPCMultistepScheduler.from_config(SCHEDULER_CONFIG)

    vae = AutoencoderKLWan(base_dim=16, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                           temperal_downsample=[False, True, True]).eval()
    context = torch.randn(1, 96, 5, 4, 4)
    text = torch.zeros(1, 1, 4096)
    noise = torch.randn(1, 16, 5, 4, 4, generator=torch.Generator().manual_seed(3))
    saved, SCHEDULER = train_vace_sim.UniPCMultistepScheduler, (lambda revision: OfflineUniPC.from_pretrained())
    train_vace_sim.UniPCMultistepScheduler = OfflineUniPC
    try:
        with torch.no_grad():
            args = argparse.Namespace(sample_steps=4, seed=0, noise=noise, noise_file=None, sixview=False,
                                      text_neg=None, text_region=False, text_zero=None, revision=REV)
            reference = train_vace_sim.sample_rgb(model, vae, context, text, args)
            ours = decode_rgb(vae, unipc_latent(model, context, text, 4, noise, REV))
    finally:
        train_vace_sim.UniPCMultistepScheduler = saved
        SCHEDULER = vace_scheduler
    assert reference.shape == (17, 32, 32, 3) and np.array_equal(reference, ours)
    print("SELFTEST unipc_latent + decode_rgb == train_vace_sim.sample_rgb (bitwise, tiny CPU model)", flush=True)

    # 3. CausVid sampler: table, wiring and x0 / re-noise algebra with an oracle model
    sigmas, timesteps = causvid_sigmas()
    assert causvid_sigma(1000) == 1.0 and abs(causvid_sigma(757) - 0.757) < 2e-3 and abs(causvid_sigma(522) - .522) < 3e-3
    assert len(sigmas) == 1000 and abs(float(timesteps[-1]) - 7.95) < 0.05  # CausVid's table ends near t = 7.95
    truth = torch.randn(1, 16, 5, 4, 4, generator=torch.Generator().manual_seed(5))
    calls = []

    class Oracle(torch.nn.Module):
        config = argparse.Namespace(vace_layers=[0, 2, 4])

        def forward(self, hidden_states, timestep, encoder_hidden_states, control_hidden_states,
                    control_hidden_states_scale, return_dict):
            calls.append((timestep.dtype, int(timestep), control_hidden_states_scale.tolist()))
            s = causvid_sigma(int(timestep))
            return ((hidden_states.float() - truth) / s,)  # v = eps - x0 for x_t = (1 - s) x0 + s eps

    out = causvid_latent(Oracle(), context, text, noise, 1.3, 0)
    assert torch.allclose(out, truth, atol=1e-5), (out - truth).abs().max()
    assert [c[1] for c in calls] == list(CAUSVID_TIMESTEPS) and all(c[0] == torch.long for c in calls)
    assert all(abs(v - 1.3) < 1e-6 for v in calls[0][2]) and len(calls[0][2]) == 3
    assert renoise_seed(0, 0) != renoise_seed(1, 0)
    STOP = True
    assert causvid_latent(Oracle(), context, text, noise, 1.0, 0) is None
    STOP = False
    print("SELFTEST CausVid sampler: t = [1000, 757, 522] as ints, x0 = x_t - sigma v, re-noise to the next sigma", flush=True)

    # 4. identities: reuse only on an exact match, refuse otherwise; arms ordered VACE first
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "x.pt"
        shared = {"checkpoint_sha256": "c", "noise_sha256": {0: "n"}, "baseline_code": {}, "keep_rule": {},
                  "dtype": "bf16", "text_sha256": "t"}
        identity = arm_identity("c_cv3_pos2_s07", shared, {"control_sha256": "k"})
        assert identity["causvid"]["timesteps"] == [1000, 757, 522] and identity["text_sha256"] == "t"
        assert "text_sha256" not in arm_identity("b_unipc4", shared, {})
        assert not reusable(path, identity)
        atomic_torch_save({"identity": identity}, path)
        assert reusable(path, identity)
        try:
            reusable(path, arm_identity("c_cv3_pos2_s13", shared, {"control_sha256": "k"}))
            raise AssertionError("a different arm identity must be refused")
        except ValueError:
            pass
        # 5. report helpers: label bars, even grid sizes, an MP4 decodes to the right frame count
        frames = np.zeros((3, 256, 512, 3), np.uint8)
        sheet = grid([tile(frames[0], "a")] * 9, 3, "title")
        assert sheet.size[0] % 2 == 0 and sheet.size[1] % 2 == 0
        assert held_indices(np.array([False, True, False, True])) == [(1, 1), (2, 1), (3, 3)]
        video = Path(temporary) / "v.mp4"
        write_mp4([sheet] * 3, video)
        count = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
                               capture_output=True, text=True, check=True).stdout.strip()
        assert count == "3", count
        # 6. the CausVid hash record: verified file accepted, a changed file refused
        blob = Path(temporary) / "model.pt"
        blob.write_bytes(b"not a checkpoint")
        saved_sha, CAUSVID_SHA256 = CAUSVID_SHA256, sha256_file(blob)
        try:
            verify_causvid(temporary, blob)
            check_causvid_record(temporary, blob)
            blob.write_bytes(b"not a checkpoint either")
            try:
                check_causvid_record(temporary, blob)
                raise AssertionError("a changed CausVid file must be refused")
            except ValueError:
                pass
        finally:
            CAUSVID_SHA256 = saved_sha
    assert ordered(["c_cv3_zeros_s07", "a_unipc24_n1", "b_unipc4"]) == ["b_unipc4", "a_unipc24_n1", "c_cv3_zeros_s07"]
    m = frame_metrics(torch.full((4, 3, 8, 8), 10, dtype=torch.uint8), torch.full((4, 3, 8, 8), 12, dtype=torch.uint8),
                      np.array([True, True, False, True]))
    assert abs(m["mae_vs_teacher"] - 2) < 1e-6 and m["frame_change_mean"] == 0
    print("SELFTEST identities, arm order, label bars, MP4 writer, metrics OK", flush=True)
    fake_pipeline_test()
    print("SELFTEST_OK", flush=True)


def fake_pipeline_test():
    """render -> rerender (all reused) -> report, then the CausVid-failure path, on CPU with tiny models and two
    synthetic drives (20 and 9 ticks, one rejected tick). Exercises arm order, the backbone swap, identities, saving,
    timing records, MP4s and metrics; the real models only change sizes."""
    global DEVICE, SCHEDULER, NOISE, TEXT, CONTROL, TEACHER_EVAL
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler
    from peft import LoraConfig
    import train_vace_sim
    from train_vace_sim import TARGET_MODULES
    import vace_aligned

    class OfflineUniPC:
        @staticmethod
        def from_pretrained(*_, **__):
            return UniPCMultistepScheduler.from_config(SCHEDULER_CONFIG)

    def fake_inputs(directory, scene, render_wh=None, control_mode=None, camera_only=False):
        n = 20 if scene == SCENES[0] else 9
        g = np.random.default_rng(len(scene) + n)
        ok = torch.ones(n, dtype=torch.bool)
        ok[5] = False
        raw = {"ticks": torch.arange(100, 100 + n), "ok": ok, "hard": torch.zeros(n, dtype=torch.bool)}
        rgb = g.integers(0, 255, (n, 64, 64, 3), dtype=np.uint8)
        return raw, rgb, g.random((n, 64, 64)) > 0.3, None, {"control_sha256": f"fake-{scene}", "geometry_mode": "x"}

    def fake_model(device, dtype):
        model = tiny_vace()
        model.requires_grad_(False)
        model.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=TARGET_MODULES))
        return model.eval(), "fake-checkpoint"

    vae = AutoencoderKLWan(base_dim=16, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                           temperal_downsample=[False, True, True]).eval()
    saved_globals = {k: globals()[k] for k in ("DEVICE", "SCHEDULER", "NOISE", "TEXT", "CONTROL", "TEACHER_EVAL",
                                               "load_vace_with_lora", "load_causvid", "causvid_path", "t2v_index")}
    saved_modules = (train_vace_sim.load_codec, train_vace_sim.UniPCMultistepScheduler, vace_aligned.real_inputs)
    with TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        torch.save(torch.randn(1, 16, 5, 8, 8, generator=torch.Generator().manual_seed(1)), tmp / "noise.pt")
        torch.save(torch.randn(1, 512, 4096, generator=torch.Generator().manual_seed(2)).bfloat16(), tmp / "pos2.pt")
        DEVICE, NOISE, TEXT, CONTROL, TEACHER_EVAL = "cpu", tmp / "noise.pt", tmp / "pos2.pt", tmp, tmp / "none-{scene}"
        SCHEDULER = lambda revision: OfflineUniPC.from_pretrained()  # noqa: E731
        def no_t2v():  # never read the real HF cache (on mlp the 1536-wide T2V is there)
            raise FileNotFoundError("fake run: no T2V")

        globals().update(load_vace_with_lora=fake_model, causvid_path=lambda: tmp / "causvid", t2v_index=no_t2v,
                         load_causvid=lambda path, root: (tiny_original_state(), ["generator"]))
        train_vace_sim.load_codec = lambda *args, **kwargs: vae
        train_vace_sim.UniPCMultistepScheduler = OfflineUniPC
        vace_aligned.real_inputs = fake_inputs
        try:
            a = argparse.Namespace(root=tmp / "live", arms=list(DEFAULT_ARMS), skip_forward_timing=True)
            render(a)
            outputs = {(n, s): tmp / "live" / "arms" / n / f"{s}.pt" for n in DEFAULT_ARMS for s in SCENES}
            assert all(path.exists() for path in outputs.values())
            first = torch.load(outputs["c_cv3_pos2_s13", SCENES[0]], weights_only=True)
            assert first["rgb"].shape == (20, 3, 32, 64) and first["identity"]["spec"]["scale"] == 1.3
            assert not first["rgb"][5].any() and first["rgb"][4].any()  # rejected tick stays zero
            a_out = torch.load(outputs["a_unipc24", SCENES[0]], weights_only=True)["rgb"]
            c_out = torch.load(outputs["c_cv3_zeros_s10", SCENES[0]], weights_only=True)["rgb"]
            assert not torch.equal(a_out, c_out)
            timing = json.loads((tmp / "live" / "render_timing.json").read_text())
            assert timing["teacher_sampler_bitwise_equal_to_sample_rgb"] and set(timing["arms"]) == set(DEFAULT_ARMS)
            assert timing["arms"]["b_unipc4"]["drives"][SCENES[1]]["windows"] == 1
            assert timing["arms"]["a_unipc24"]["drives"][SCENES[0]]["windows"] == 2
            parity = json.loads((tmp / "live" / "parity.json").read_text())
            assert "error" not in parity and "unavailable" in parity["t2v"]
            stamps = {k: v.stat().st_mtime_ns for k, v in outputs.items()}
            render(a)  # every arm reused
            assert stamps == {k: v.stat().st_mtime_ns for k, v in outputs.items()}
            report(a)
            compare = tmp / "live" / "compare"
            for scene in SCENES:
                assert (compare / f"{scene}_side_by_side.mp4").stat().st_size > 0
                assert all((compare / f"{scene}_{name}.mp4").exists() for name in DEFAULT_ARMS)
            summary = json.loads((compare / "summary.json").read_text())
            assert set(summary["arms"]) == set(DEFAULT_ARMS)
            assert "mae_vs_teacher" in summary["arms"]["b_unipc4"]["mean"]
            assert json.loads((compare / "timing.json").read_text())["render"]["arms"]
            mtime = (compare / f"{SCENES[0]}_side_by_side.mp4").stat().st_mtime_ns
            report(a)  # nothing changed: the side-by-side is not re-encoded
            assert mtime == (compare / f"{SCENES[0]}_side_by_side.mp4").stat().st_mtime_ns

            def broken(path, root):
                raise ValueError("format mismatch")

            globals()["load_causvid"] = broken
            b = argparse.Namespace(root=tmp / "partial", arms=list(DEFAULT_ARMS), skip_forward_timing=True)
            try:
                render(b)
                raise AssertionError("a CausVid failure must fail the job")
            except SystemExit as error:
                assert "RENDER_PARTIAL" in str(error)
            assert (tmp / "partial" / "arms" / "b_unipc4" / f"{SCENES[1]}.pt").exists()
            assert not (tmp / "partial" / "arms" / "c_cv3_zeros_s10").exists()
            assert "format mismatch" in json.loads((tmp / "partial" / "parity.json").read_text())["error"]
        finally:
            globals().update(saved_globals)
            train_vace_sim.load_codec, train_vace_sim.UniPCMultistepScheduler, vace_aligned.real_inputs = saved_modules
    print("SELFTEST fake end-to-end: render, full reuse, report (MP4s, metrics), CausVid failure -> (a)/(b) only", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("render", "report", "self-test", "arms", "verify-causvid"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(DEFAULT_ARMS))
    parser.add_argument("--skip-forward-timing", action="store_true")
    a = parser.parse_args()
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    if a.stage == "self-test":
        self_test()
    elif a.stage == "arms":
        for name, spec in ARMS.items():
            print(f"{name:20s} {'default' if name in DEFAULT_ARMS else 'opt-in ':8s} {spec['label']}")
    elif a.stage == "verify-causvid":
        verify_causvid(a.root)
    elif a.stage == "render":
        render(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
