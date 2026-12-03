"""Stock VACE controls and matched sim/real output for the aligned-camera fit."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from diffusers import WanVACEPipeline
import numpy as np
from PIL import Image
import torch

from ffgs_chase import DRIVES, KEYS, manifest_rows, sheet
from mrv.guide import CROP, KH, KW
from stage1_preview import font, montage

FORMAT = "tpv-aligned-v1"
SCENES = ("scene-0468", "scene-0043")
FRAMES = 17
ALPHA_THRESHOLD = 0.10
RAW = Path("runs/ffgs/render-3762951")


def sim_inputs(root, scene, ticks):
    controls = []
    for tick in ticks:
        path = root / "control" / scene / f"t{tick:04d}.png"
        with Image.open(path) as image:
            if image.mode != "RGBA" or image.size != (KW, KH):
                raise ValueError(f"Invalid sim control: {path}")
            controls.append(np.asarray(image))
    rgba = np.stack(controls)
    return rgba[..., :3].copy(), rgba[..., 3] == 255


def train_real_inputs(root, scene, ticks):
    rgb, coverage = [], []
    for tick in ticks:
        path = root / "control" / scene / f"t{tick:04d}.npz"
        with np.load(path, allow_pickle=False) as frame:
            image, alpha = frame["rgb"], frame["alpha"]
        if (image.shape != (KH, KW, 3) or image.dtype != np.uint8 or
                alpha.shape != (KH, KW) or alpha.dtype != np.float32 or
                not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1.00001):
            raise ValueError(f"Invalid uncropped DrivingForward control: {path}")
        rgb.append(image)
        coverage.append(alpha >= ALPHA_THRESHOLD)
    return np.stack(rgb), np.stack(coverage)


@torch.no_grad()
def encode_context(vae, rgb, coverage):
    if rgb.shape != (FRAMES, KH, KW, 3) or coverage.shape != rgb.shape[:-1]:
        raise ValueError("Aligned conditioning requires seventeen full TPV frames")
    video = torch.from_numpy(rgb).to(vae.device).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)
    mask = torch.from_numpy(~coverage).to(vae.device)[None, None].float()
    video.masked_fill_(mask.bool(), 0)
    if os.environ.get("MRV_REPAINT") == "1":
        # Repaint conditioning (Neon): the whole splat render (holes black) is guidance the model may redraw
        # everywhere, instead of pixels to keep. Same switch at encode, train and eval time.
        mask = torch.ones_like(mask)
    # Use the native packer without instantiating the unused text encoder and tokenizer.
    codec = SimpleNamespace(
        vae=vae, vae_scale_factor_temporal=4, vae_scale_factor_spatial=8,
        transformer=SimpleNamespace(config=SimpleNamespace(patch_size=(1, 2, 2))),
    )
    latents = WanVACEPipeline.prepare_video_latents(codec, video, mask, reference_images=[[]], device=vae.device)
    packed = WanVACEPipeline.prepare_masks(codec, mask, reference_images=[[]]).to(latents)
    context = torch.cat((latents, packed), dim=1)
    if context.shape != (1, 96, 5, 36, 64) or not torch.isfinite(context).all():
        raise ValueError("Invalid VACE context")
    return context


def preview_context(args, vae, rgb, coverage, name):
    cache = getattr(args, "preview_cache", None)
    if cache is None:
        return encode_context(vae, rgb, coverage)
    from train_vace_sim import BASE_REVISION, atomic_save

    # Keep exact GPU arithmetic and invalidate when pixels, masks or the encoder change.
    encoder = getattr(args, "preview_encoder", None)
    if encoder is None:
        encoder = args.preview_encoder = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    device = torch.cuda.get_device_name(vae.device)
    digest = hashlib.sha256(repr((BASE_REVISION, encoder, device, vae.dtype, torch.__version__,
                                  torch.backends.cudnn.version())).encode())
    digest.update(np.ascontiguousarray(rgb))
    digest.update(np.ascontiguousarray(coverage))
    path = cache / name / f"{digest.hexdigest()}.pt"
    if path.is_file():
        return torch.load(path, map_location=vae.device, weights_only=True)
    context = encode_context(vae, rgb, coverage)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(context.cpu(), path)
    return context


def camera_grid(paths):
    views = []
    for path in paths:
        with Image.open(path) as image:
            image.draft("RGB", (448, 252))
            views.append(image.convert("RGB"))
    return montage(views, font(13))


def panel(cameras, control, coverage, key, output, labels, title):
    display = np.where(coverage[..., None], control, 0)
    return sheet((cameras, Image.fromarray(display), key, Image.fromarray(output)), labels, title)


def sim_panels(root, camera_scene, scene, ticks, keys, rgb, coverage, output, out):
    from mrv.nusc import CAMS

    out.mkdir(parents=True, exist_ok=True)
    for index, tick in enumerate(ticks):
        if tick not in (25, 30, 35):
            continue
        paths = [root / "cams" / camera_scene / f"t{tick:04d}_{cam}.jpg" for cam in CAMS]
        image = panel(camera_grid(paths), rgb[index], coverage[index], Image.fromarray(keys[index]),
                      output[index], (f"Sim cameras {camera_scene}", "TPV control", "Game key", "VACE aligned"),
                      f"{scene} | tick {tick:04d}")
        image.save(out / f"t{tick:04d}.png")


def real_inputs(directory, scene):
    filename = f"{scene}_s0.pt"
    raw = torch.load(RAW / "rgb" / filename, map_location="cpu", weights_only=True)
    full = torch.load(directory / "rgb" / filename, map_location="cpu", weights_only=True)
    for key in ("ticks", "ok", "hard"):
        if not torch.equal(raw[key], full[key]):
            raise ValueError(f"{scene}: FF-GS rerender differs in {key}")
    selected = raw["ok"] & ~raw["hard"]
    alpha = full["alpha"]
    if alpha.shape != (len(selected), KH, KW) or full["rgb"].shape != (len(selected), 3, KH, KW):
        raise ValueError(f"{scene}: Expected uncropped FF-GS RGB and opacity")
    delta = (raw["rgb"][selected].float() - full["rgb"][selected, :, CROP:].float()).abs().mean().item()
    clean = json.loads((directory / "timing.json").read_text()).get("clean")
    if delta >= 0.5 and not clean:  # the clean pass changes pixels on purpose
        raise ValueError(f"{scene}: FF-GS rerender RGB MAE {delta:g}/255")
    return raw, full["rgb"].permute(0, 2, 3, 1).contiguous().numpy(), real_coverage(alpha.numpy()), delta


def coverage_settings():
    # Real-look quality pass: a stricter opacity and an eroded edge turn soft splat borders into holes to repaint.
    return float(os.environ.get("MRV_ALPHA_THRESHOLD", ALPHA_THRESHOLD)), int(os.environ.get("MRV_COVER_ERODE", 0))


def real_coverage(alpha):
    threshold, erode = coverage_settings()
    coverage = alpha >= threshold
    if erode:
        from scipy.ndimage import binary_erosion

        coverage = binary_erosion(coverage, structure=np.ones((1, 2 * erode + 1, 2 * erode + 1), bool))
    return coverage


def window_assignment(length):
    last = max(0, length - FRAMES)
    starts = sorted(set(range(0, last + 1, 8)) | {last})
    groups = {start: [] for start in starts}
    for i in range(length):
        eligible = (start for start in starts if start <= i < start + FRAMES)
        start = min(eligible, key=lambda start: abs(i - (start + FRAMES // 2)))
        groups[start].append(i)
    return groups


def self_test():
    class ProbeVAE:
        device = torch.device("cpu")
        dtype = torch.float32
        config = SimpleNamespace(z_dim=16, latents_mean=[0] * 16, latents_std=[1] * 16)

        def __init__(self):
            self.inputs = []

        def encode(self, video):
            self.inputs.append(video)
            offset = float(len(self.inputs))
            latent = video.new_full((1, 16, 5, 36, 64), offset)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

    vae = ProbeVAE()
    rgb = np.full((FRAMES, KH, KW, 3), 255, dtype=np.uint8)
    coverage = np.zeros(rgb.shape[:-1], dtype=bool)
    coverage[:, 0::8, 0::8] = True
    context = encode_context(vae, rgb, coverage)
    assert torch.equal(vae.inputs[0][0, 0], torch.from_numpy(coverage).float())
    assert vae.inputs[1].count_nonzero() == 0
    assert (context[:, :16] == 1).all() and (context[:, 16:32] == 2).all()
    assert (context[:, 32] == 0).all() and (context[:, 33:] == 1).all()
    with TemporaryDirectory() as scratch:
        folder = Path(scratch) / "control" / "scene-0000"
        folder.mkdir(parents=True)
        alpha = np.zeros((KH, KW), dtype=np.float32)
        alpha[0, :2] = [0.09999, 0.10]
        np.savez(folder / "t0000.npz", rgb=rgb[0], alpha=alpha)
        frame, mask = train_real_inputs(Path(scratch), "scene-0000", [0])
        assert np.array_equal(frame[0], rgb[0])
        assert mask.sum() == 1 and mask[0, 0, 1]
    for length in (1, 17, 22, 96, 181):
        assignment = window_assignment(length)
        indices = [index for group in assignment.values() for index in group]
        assert indices == list(range(length))
        assert all(start <= index < start + FRAMES for start, group in assignment.items() for index in group)


def real_panels(scene, ticks, selected, manifest, rgb, coverage, output, out, *, stills_only=False):
    out.mkdir(parents=True, exist_ok=True)
    first, last = np.flatnonzero(selected)[[0, -1]]
    placements = [i for i in np.flatnonzero(selected) if ticks[i] % 5 == 0]
    stills = {min(placements, key=lambda i: abs(i - point))
              for point in (first + 15, (first + last) / 2, last - 15)}

    def at(i):
        tick = ticks[i]
        paths = [Path("data/nuscenes_full") / name for name in manifest[tick]["files"]]
        with Image.open(KEYS / scene / f"t{tick:04d}.jpg") as key:
            frame = panel(camera_grid(paths), rgb[i], coverage[i], key.convert("RGB"), output[i],
                          ("Real cameras", "FF-GS control · opacity ≥ {:.2f}{}".format(
                               coverage_settings()[0], f" − {coverage_settings()[1]} px" if coverage_settings()[1] else ""),
                           "Game key",
                           "VACE mixed" if stills_only else "VACE aligned"),
                          f"{scene} | tick {tick:04d}")
        if i in stills:
            frame.save(out / f"{scene}_t{tick:04d}.png")
        return frame

    if stills_only:
        for i in sorted(stills):
            at(i)
        return
    staged = out / f"{scene}.partial.mp4"
    with subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-vcodec", "ppm", "-framerate", "10",
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(staged)],
        stdin=subprocess.PIPE,
    ) as video:
        for i in range(first, last + 1):
            if selected[i]:
                frame = at(i)
            frame.save(video.stdin, format="PPM")
        video.stdin.close()
        if video.wait():
            raise RuntimeError(f"Failed to encode {scene}")
    staged.replace(out / f"{scene}.mp4")


def legacy_text_id(text_id):
    """Records written before --text-region had no "region"; they were global ("all") guidance."""
    if isinstance(text_id, dict) and "region" not in text_id:
        return {**text_id, "region": "all"}
    return text_id


def render_real(args, vae, sample, atomic_save, stopped):
    manifest = manifest_rows()
    rgb_dir = args.out / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    timing_path = args.out / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    ff_geometry = json.loads((args.ffgs_control / "timing.json").read_text())
    if (ff_geometry["chase"], ff_geometry["crop_top"]) != ("tpv", 0):
        raise ValueError("Expected full TPV DrivingForward control")
    stills_only = getattr(args, "stills_only", False)
    drive = getattr(args, "real_drive", None)
    only = os.environ.get("MRV_DRIVES")  # e.g. "scene-0234,scene-0468": render a subset (one per eval job)
    for scene in (drive,) if drive else (only.split(",") if only else DRIVES):
        path = rgb_dir / f"{scene}_s0.pt"
        video = args.out / "panels" / f"{scene}.mp4"
        if path.exists() and scene in timing and (stills_only or video.exists()):
            previous = torch.load(path, map_location="cpu", weights_only=True)
            if (previous["checkpoint_sha256"] != args.checkpoint_sha256 or
                    previous.get("noise_sha256") != getattr(args, "noise_sha256", None) or
                    previous.get("blend_windows", False) != bool(getattr(args, "blend_windows", False)) or
                    legacy_text_id(previous.get("text_id")) != getattr(args, "text_id", None)):
                raise ValueError(f"{scene}: existing output belongs to another checkpoint")
            continue
        raw, rgb, coverage, delta = real_inputs(args.ffgs_control, scene)
        ticks = raw["ticks"].tolist()
        selected = (raw["ok"] & ~raw["hard"]).numpy()
        if ticks != list(range(ticks[0], ticks[0] + len(ticks))):
            raise ValueError(f"{scene}: expected a contiguous timeline")
        output = np.zeros_like(rgb)
        seconds = 0.0
        windows = 0
        blend = getattr(args, "blend_windows", False)
        if blend:
            # Overlapping windows every 8 frames, denoised together and cross-faded (no seams).
            n = len(ticks)
            count = 1 if n <= FRAMES else -(-(n - FRAMES) // 8) + 1
            pad = 8 * (count - 1) + FRAMES - n
            padded_rgb = np.concatenate([rgb, np.repeat(rgb[-1:], pad, 0)]) if pad > 0 else rgb
            padded_cov = np.concatenate([coverage, np.repeat(coverage[-1:], pad, 0)]) if pad > 0 else coverage
            started = perf_counter()
            contexts = []
            for j in range(count):
                if stopped():
                    return
                contexts.append(preview_context(args, vae, padded_rgb[8 * j:8 * j + FRAMES],
                                                padded_cov[8 * j:8 * j + FRAMES], f"{scene}-{8 * j:04d}"))
            result = args.sample_windows(contexts)
            if result is None or stopped():
                return
            output = result[:n].copy()
            output[~selected] = 0  # keep the zero-fill convention for rejected ticks
            seconds, windows = perf_counter() - started, count
        for start, assigned in ({} if blend else window_assignment(len(ticks))).items():
            if stopped():
                return
            indices = [i for i in assigned if selected[i]]
            if not indices:
                continue
            clip = slice(start, start + FRAMES)
            clip_rgb, clip_coverage = rgb[clip], coverage[clip]
            if len(clip_rgb) < FRAMES:
                pad = FRAMES - len(clip_rgb)
                clip_rgb = np.pad(clip_rgb, ((0, pad), (0, 0), (0, 0), (0, 0)))
                clip_coverage = np.pad(clip_coverage, ((0, pad), (0, 0), (0, 0)))
            started = perf_counter()
            result = sample(preview_context(args, vae, clip_rgb, clip_coverage, f"{scene}-{start:04d}"))
            seconds += perf_counter() - started
            windows += 1
            output[indices] = result[np.array(indices) - start]
        real_panels(scene, ticks, selected, manifest[scene], rgb, coverage, output, args.out / "panels",
                    stills_only=stills_only)
        atomic_save(raw | {
            "rgb": torch.from_numpy(output[:, CROP:].copy()).permute(0, 3, 1, 2).contiguous(),
            "method": "vace-mixed-ffgs" if stills_only else "vace-aligned-ffgs",
            "checkpoint_sha256": args.checkpoint_sha256, "revision": args.revision,
            "noise_sha256": getattr(args, "noise_sha256", None), "blend_windows": bool(getattr(args, "blend_windows", False)), "text_id": getattr(args, "text_id", None),
            "sample_steps": args.sample_steps,
        }, path)
        timing[scene] = {
            "windows": windows, "accepted": int(selected.sum()), "render_seconds": seconds,
            "seconds_per_accepted_frame": seconds / int(selected.sum()), "ffgs_rerender_rgb_mae": delta,
        }
        staged = timing_path.with_suffix(".tmp")
        staged.write_text(json.dumps(timing, indent=2) + "\n")
        staged.replace(timing_path)
        print(f"REAL_RENDER {scene} {timing[scene]}", flush=True)
