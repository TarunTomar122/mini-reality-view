"""Paste our red car back onto real-look chase videos.

The chase camera is fixed relative to our car, so the car looks the same in every frame. We cut it out once from a
MetaDrive mesh render (beauty + foreground matte, path3_mesh_control.py), keep only the connected foreground piece at
the bottom centre (our car, not traffic), and paste it with a soft contact shadow onto each output frame.

  python scripts/realook_composite.py sprite BEAUTY.png MATTE.png OUT.npz
  python scripts/realook_composite.py video SPRITE.npz PANELS_DIR OUT_DIR   (bottom-right panel of each 2x2 sheet MP4)
"""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy import ndimage

W, H = 512, 288


def make_sprite(beauty, matte, out):
    rgb = np.asarray(Image.open(beauty).convert("RGB")).astype(np.float32) / 255
    matte_rgba = np.asarray(Image.open(matte)).astype(np.float32) / 255
    alpha = 1 - matte_rgba[..., 3]  # matte alpha 0 = foreground
    # At partly covered edge pixels the beauty pass is already mixed with the game background; the matte holds the
    # car-only edge colour there (Astra review).
    edge = (alpha > 0) & (alpha < 1)
    rgb[edge] = matte_rgba[..., :3][edge]  # unmixed mesh colour (resolve_foreground), not premultiplied
    labels, _ = ndimage.label(alpha > .5)
    ours = labels[H - 10, W // 2]
    if not ours:
        raise ValueError("No foreground at the bottom centre: not our car")
    keep = ndimage.binary_dilation(labels == ours, iterations=2)
    car = alpha * keep
    # Soft contact shadow: the car's footprint pushed down a little and blurred.
    footprint = ndimage.shift(car, (6, 0), order=1)
    shadow = ndimage.gaussian_filter(footprint, 7) * .55
    np.savez_compressed(out, rgb=rgb, alpha=car, shadow=shadow)
    print(f"SPRITE {out} car_px={int((car > .5).sum())}")


def paste(frame, sprite):
    f = frame.astype(np.float32) / 255
    f *= 1 - sprite["shadow"][..., None]
    a = sprite["alpha"][..., None]
    return (np.clip(f * (1 - a) + sprite["rgb"] * a, 0, 1) * 255).round().astype(np.uint8)


def video(sprite_path, panels, out):
    sprite = dict(np.load(sprite_path))
    if out.resolve() == panels.resolve():
        raise ValueError("Output folder must differ from the panels folder")
    out.mkdir(parents=True, exist_ok=True)
    for mp4 in sorted(panels.glob("scene-*.mp4")):
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0", str(mp4)], capture_output=True, text=True,
                               check=True).stdout.strip().split(",")
        width, height = map(int, probe)
        reader = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(mp4), "-vf",
                                   f"crop={W}:{H}:{width - W}:{height - H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                  stdout=subprocess.PIPE)
        writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                   "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                                   str(out / f".{mp4.stem}.partial.mp4")], stdin=subprocess.PIPE)
        frames = 0
        while True:
            raw = reader.stdout.read(W * H * 3)
            if len(raw) < W * H * 3:
                break
            writer.stdin.write(paste(np.frombuffer(raw, np.uint8).reshape(H, W, 3), sprite).tobytes())
            frames += 1
        writer.stdin.close()
        read_status, write_status = reader.wait(), writer.wait()
        if read_status or write_status or not frames:
            raise RuntimeError(f"ffmpeg failed on {mp4}")
        (out / f".{mp4.stem}.partial.mp4").replace(out / mp4.name)
        print(f"COMPOSITED {mp4.name} frames={frames}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sprite")
    s.add_argument("beauty", type=Path)
    s.add_argument("matte", type=Path)
    s.add_argument("out", type=Path)
    v = sub.add_parser("video")
    v.add_argument("sprite", type=Path)
    v.add_argument("panels", type=Path)
    v.add_argument("out", type=Path)
    a = p.parse_args()
    make_sprite(a.beauty, a.matte, a.out) if a.mode == "sprite" else video(a.sprite, a.panels, a.out)
