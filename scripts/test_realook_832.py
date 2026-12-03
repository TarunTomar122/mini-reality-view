"""End-to-end CPU test of the real-look render path (vace_aligned.render_real) for 512 / 832 arms.

Probe VAE, fake controls and fake panels: checks render identity reuse and refusals, camera-only controls and
vace_aligned --verify (expected inputs, exact panel frame span). Needs ffmpeg.
  PYTHONPATH=scripts:. python scripts/test_realook_832.py
"""
import json, os, subprocess, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
import vace_aligned as va
from train_vace_sim import atomic_save
from mrv.chase_wh import BASE_WH, GEOMETRY_MODE

class ProbeVAE:
    device = torch.device("cpu"); dtype = torch.float32
    config = SimpleNamespace(z_dim=16, latents_mean=[0] * 16, latents_std=[1] * 16)
    def encode(self, video):
        latent = video.new_zeros((1, 16, 5, video.shape[-2] // 8, video.shape[-1] // 8))
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

root = Path(tempfile.mkdtemp()); va.RAW = root / "raw"; n, scene = 30, "scene-0234"
os.environ["MRV_DRIVES"] = scene
meta = {"ticks": torch.arange(n), "ok": torch.ones(n, dtype=torch.bool), "hard": torch.zeros(n, dtype=torch.bool)}
(va.RAW / "rgb").mkdir(parents=True)
torch.save(meta | {"rgb": torch.zeros(n, 3, 256, 512, dtype=torch.uint8)}, va.RAW / "rgb" / f"{scene}_s0.pt")
def export(wh, geometry=GEOMETRY_MODE, seed=0):
    folder = root / f"ff{wh[0]}-{geometry}-{seed}"; (folder / "rgb").mkdir(parents=True, exist_ok=True)
    (folder / "timing.json").write_text(json.dumps({"chase": "tpv", "crop_top": 0, "clean": {"x": 1}, "chase_wh": list(wh)} | ({"geometry_mode": geometry} if geometry else {})))
    g = torch.Generator().manual_seed(seed)
    torch.save(meta | {"rgb": torch.randint(1, 255, (n, 3, wh[1], wh[0]), dtype=torch.uint8, generator=g),
                       "alpha": torch.rand(n, wh[1], wh[0], generator=g), "chase_wh": list(wh)} | ({"geometry_mode": geometry} if geometry else {}),
               folder / "rgb" / f"{scene}_s0.pt")
    return folder
def panels(scene, ticks, selected, manifest, rgb, coverage, output, out, **k):
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10", "-frames:v", str(PANEL_FRAMES[0]), "-pix_fmt", "yuv420p", str(out / f"{scene}.mp4")], check=True)
PANEL_FRAMES = [n]
va.manifest_rows = lambda: {scene: {}}; va.real_panels = panels
def run(render_wh, mode, ffgs, out, camera_only=True, seed=0, steps=24):
    calls = []
    def windows(contexts):
        calls.append(tuple(contexts[0].shape))
        return np.full((8 * (len(contexts) - 1) + 17, render_wh[1], render_wh[0], 3), 7, np.uint8)
    args = SimpleNamespace(out=out, ffgs_control=ffgs, checkpoint_sha256=CK, revision="r", sample_steps=steps, seed=seed,
                           blend_windows=True, noise_sha256=NZ, text_id=None, render_wh=render_wh, control_mode=mode,
                           sample_windows=windows, camera_only=camera_only)
    va.render_real(args, ProbeVAE(), None, atomic_save, lambda: False)
    return calls
big = (832, 480)
import hashlib
ckpt, noise = root / "ckpt.pt", root / "noise.pt"; ckpt.write_bytes(b"ck"); noise.write_bytes(b"nz")
CK, NZ = (hashlib.sha256(x.read_bytes()).hexdigest() for x in (ckpt, noise))
f512, f832 = export(BASE_WH), export(big)
for wh, mode, ffgs in ((BASE_WH, "native", f512), (big, "upscaled512", f512), (big, "native", f832)):
    out = root / f"out-{wh[0]}-{mode}"
    assert len(run(wh, mode, ffgs, out)) == 1
    va.verify_output(out, scene, wh, mode, expected=va.expected_identity(ffgs, ckpt, noise, "r", wh, mode, scene))
    other = root / "noise2.pt"; other.write_bytes(b"other")
    try:  # a stale render (made with other noise than today's) fails verification
        va.verify_output(out, scene, wh, mode, expected=va.expected_identity(ffgs, ckpt, other, "r", wh, mode, scene))
    except ValueError as e:
        print("  verify refused stale:", str(e)[-40:])
    else:
        raise AssertionError("stale render verified")
    assert run(wh, mode, ffgs, out) == []  # identical identity -> reused
    for label, change in (("seed", dict(seed=1)), ("steps", dict(steps=36)), ("geometry/control", dict(ffgs=export(wh if mode == "native" else BASE_WH, seed=7)))):
        kwargs = dict(render_wh=wh, mode=mode, ffgs=ffgs, out=out) | {k: v for k, v in change.items() if k == "ffgs"}
        try:
            run(**kwargs, **{k: v for k, v in change.items() if k != "ffgs"})
        except ValueError as e:
            print(f"  refused {label}: {str(e)[-90:]}")
        else:
            raise AssertionError(f"reuse with changed {label}")
# legacy GT-pose 512 control refused for camera-only renders
legacy = export(BASE_WH, geometry=None, seed=3)
for wh, mode in ((BASE_WH, "native"), (big, "upscaled512")):
    try:
        run(wh, mode, legacy, root / f"legacy-{wh[0]}")
    except ValueError as e:
        print("  refused legacy:", str(e)[-80:])
    else:
        raise AssertionError("legacy accepted")
# output without identity is never reused
out = root / "out-512-native"; p = out / "rgb" / f"{scene}_s0.pt"; d = torch.load(p, weights_only=True); d.pop("render_identity"); torch.save(d, p)
try:
    run(BASE_WH, "native", f512, out)
except ValueError as e:
    print("  refused no-identity:", str(e)[-70:])
else:
    raise AssertionError("legacy output reused")
# a truncated panel video (one frame short) fails verification
PANEL_FRAMES[0] = n - 1
out = root / "short"; run(big, "native", f832, out)
try:
    va.verify_output(out, scene, big, "native")
except ValueError as e:
    print("  verify refused short video:", str(e)[-45:])
else:
    raise AssertionError("short video verified")
print("E2E2_OK")
