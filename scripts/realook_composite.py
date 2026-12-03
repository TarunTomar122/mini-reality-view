"""Paste our red car back onto real-look chase videos.

The chase camera is fixed relative to our car, so the car looks the same in every frame. We cut it out once from a
MetaDrive mesh render (beauty + foreground matte, path3_mesh_control.py), keep only the connected foreground piece at
the bottom centre (our car, not traffic), and paste it with a soft contact shadow onto each output frame.

The sprite's size is the render size: a 512x288 render gives a 512x288 sprite, and an 832x480 render
(path3_mesh_control.py ego-sprite --wh 832x480, the mrv/chase_wh.py camera) gives a native 832x480 sprite. Videos are
composited with a sprite of their own size only; a 512 sprite is never enlarged onto an 832 render.

  python scripts/realook_composite.py sprite BEAUTY.png MATTE.png OUT.npz
  python scripts/realook_composite.py video SPRITE.npz PANELS_DIR OUT_DIR   (bottom-right panel of each 2x2 sheet MP4)
  python scripts/realook_composite.py check SPRITE_832.npz SPRITE_512.npz   (same car, same place, after letterbox)
  python scripts/realook_composite.py self-test
"""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrv.chase_wh import BASE_WH, letterbox  # noqa: E402

HEADER = 22  # ffgs_chase.sheet() label rows


def make_sprite(beauty, matte, out):
    rgb = np.asarray(Image.open(beauty).convert("RGB")).astype(np.float32) / 255
    matte_rgba = np.asarray(Image.open(matte)).astype(np.float32) / 255
    if matte_rgba.shape[:2] != rgb.shape[:2]:
        raise ValueError("Beauty and matte sizes differ")
    H, W = rgb.shape[:2]
    scale = W / BASE_WH[0]  # shadow offsets were tuned at 512 px wide; keep their size on the road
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
    footprint = ndimage.shift(car, (6 * scale, 0), order=1)
    shadow = ndimage.gaussian_filter(footprint, 7 * scale) * .55
    np.savez_compressed(out, rgb=rgb, alpha=car, shadow=shadow)
    print(f"SPRITE {out} {W}x{H} car_px={int((car > .5).sum())}")


def paste(frame, sprite):
    if frame.shape[:2] != sprite["alpha"].shape:
        raise ValueError(f"Frame {frame.shape[1]}x{frame.shape[0]} does not match the sprite "
                         f"{sprite['alpha'].shape[1]}x{sprite['alpha'].shape[0]}")
    f = frame.astype(np.float32) / 255
    f *= 1 - sprite["shadow"][..., None]
    a = sprite["alpha"][..., None]
    return (np.clip(f * (1 - a) + sprite["rgb"] * a, 0, 1) * 255).round().astype(np.uint8)


def video(sprite_path, panels, out):
    sprite = dict(np.load(sprite_path))
    H, W = sprite["alpha"].shape
    if out.resolve() == panels.resolve():
        raise ValueError("Output folder must differ from the panels folder")
    out.mkdir(parents=True, exist_ok=True)
    for mp4 in sorted(panels.glob("scene-*.mp4")):
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0", str(mp4)], capture_output=True, text=True,
                               check=True).stdout.strip().split(",")
        width, height = map(int, probe)
        if (width, height) != (2 * W, HEADER + 2 * (H + HEADER)):
            # A 2x2 sheet of W x H cells; anything else means the sprite and the render sizes differ.
            raise ValueError(f"{mp4}: {width}x{height} is not a 2x2 sheet of {W}x{H} panels")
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
        print(f"COMPOSITED {mp4.name} {W}x{H} frames={frames}")


def check(big_path, base_path, min_iou=.9, max_shift_px=1.0):
    """The native sprite, mapped back through the letterbox, must cover the 512 sprite's car in the same place."""
    big, base = np.load(big_path)["alpha"], np.load(base_path)["alpha"]
    (bh, bw), (h, w) = big.shape, base.shape
    scale, pad = letterbox((w, h), (bw, bh))
    inner = big[pad:pad + round(h * scale)]
    down = np.asarray(Image.fromarray(inner.astype(np.float32), mode="F").resize((w, h), Image.BOX))
    a, b = down > .5, base > .5
    iou = (a & b).sum() / max((a | b).sum(), 1)
    shift = np.abs(np.array(ndimage.center_of_mass(a)) - ndimage.center_of_mass(b)).max()
    print(f"SPRITE_CHECK {bw}x{bh} vs {w}x{h} iou={iou:.4f} centroid_shift_px={shift:.3f}")
    if iou < min_iou or shift > max_shift_px:
        raise ValueError(f"Native sprite disagrees with the {w}x{h} sprite: iou {iou:.3f}, shift {shift:.2f} px")
    return iou, shift


def self_test():
    """Synthetic car drawn by the same 3D camera at 512x288 and 832x480: sprites, paste and check agree."""
    from mrv.chase_wh import k_full

    def car_images(wh):
        k = k_full(wh)
        w, h = wh
        v, u = np.mgrid[0:h, 0:w] + .5
        rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1]], -1)
        # A car-like silhouette defined by camera rays (the same 3D shape at every size), reaching the bottom edge.
        inside = (np.abs(rays[..., 0]) < .9 / 6.0) & (rays[..., 1] > .08) & (rays[..., 1] < .6)
        beauty = np.zeros((h, w, 3), np.uint8)
        beauty[inside] = (200, 20, 20)
        matte = np.zeros((h, w, 4), np.uint8)
        matte[..., 3] = np.where(inside, 0, 255)
        return beauty, matte

    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        paths = {}
        for wh in (BASE_WH, (832, 480)):
            beauty, matte = car_images(wh)
            tag = f"{wh[0]}x{wh[1]}"
            Image.fromarray(beauty).save(root / f"{tag}.png")
            Image.fromarray(matte).save(root / f"{tag}.matte.png")
            make_sprite(root / f"{tag}.png", root / f"{tag}.matte.png", root / f"{tag}.npz")
            sprite = dict(np.load(root / f"{tag}.npz"))
            assert sprite["alpha"].shape == (wh[1], wh[0])
            frame = paste(np.full((wh[1], wh[0], 3), 128, np.uint8), sprite)
            assert (frame[wh[1] - 5, wh[0] // 2] == (200, 20, 20)).all()
            paths[wh] = root / f"{tag}.npz"
        iou, shift = check(paths[(832, 480)], paths[BASE_WH])
        assert iou > .95 and shift < .75  # box resampling by 1.625 moves edges by under a pixel
        try:  # a 512 sprite never goes onto an 832 frame
            paste(np.zeros((480, 832, 3), np.uint8), dict(np.load(paths[BASE_WH])))
        except ValueError:
            pass
        else:
            raise AssertionError("size mismatch accepted")
    print("realook_composite self-test passed (512x288 and 832x480 sprites agree)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sprite")
    s.add_argument("beauty", type=Path)
    s.add_argument("matte", type=Path)
    s.add_argument("out", type=Path)
    v = sub.add_parser("video")
    v.add_argument("sprite", type=Path)
    v.add_argument("panels", type=Path)
    v.add_argument("out", type=Path)
    c = sub.add_parser("check")
    c.add_argument("big", type=Path)
    c.add_argument("base", type=Path)
    sub.add_parser("self-test")
    a = p.parse_args()
    if a.mode == "sprite":
        make_sprite(a.beauty, a.matte, a.out)
    elif a.mode == "video":
        video(a.sprite, a.panels, a.out)
    elif a.mode == "check":
        check(a.big, a.base)
    else:
        self_test()
