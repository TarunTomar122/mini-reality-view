"""Owner-facing side-by-side video and stills (style of docs/videos/x/splat_vs_model_0234.mp4): a 1920x1080 black
canvas, two panels, one big bold label top-left of each panel, nothing else.

    make_live_sharp_video.py LEFT.npz RIGHT.npz OUT.mp4 --labels "Offline model" "Our live model" [--stills t1 t2 t3]
Each npz holds rgb [T, 480, 832, 3] uint8 (one frame per 10 Hz tick). Stills are written next to the MP4.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, TICK_HZ = 1920, 1080, 30, 10
FONTS = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


def font(size):
    for path in FONTS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def compose(left, right, labels):
    canvas = Image.new("RGB", (W, H), "black")
    pw = W // 2
    ph = round(left.shape[0] * pw / left.shape[1])
    top = (H - ph) // 2
    draw = ImageDraw.Draw(canvas)
    f = font(56)
    for i, (frame, label) in enumerate(zip((left, right), labels)):
        canvas.paste(Image.fromarray(frame).resize((pw - 4, ph), Image.Resampling.LANCZOS), (i * pw + 2, top))
        draw.text((i * pw + 12, top - 80), label, fill="white", font=f)
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--labels", nargs=2, default=["Offline model", "Our live model"])
    p.add_argument("--stills", nargs="*", type=int, default=[])
    a = p.parse_args()
    left, right = np.load(a.left)["rgb"], np.load(a.right)["rgb"]
    n = min(len(left), len(right))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)], stdin=subprocess.PIPE)
    # Ticks the offline renderer skipped (rejected camera ticks) are blank: hold the last shown tick on both sides.
    shown = [t for t in range(n) if left[t].max() > 8 and right[t].max() > 8]
    for t in range(n):
        s = max([u for u in shown if u <= t], default=shown[0])
        frame = np.asarray(compose(left[s], right[s], a.labels)).tobytes()
        for _ in range(FPS // TICK_HZ):
            ff.stdin.write(frame)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    for t in a.stills:
        compose(left[t], right[t], a.labels).save(a.out.with_name(f"{a.out.stem}_t{t:03d}.jpg"), quality=92)
    print("wrote", a.out, n, "frames")


if __name__ == "__main__":
    main()
