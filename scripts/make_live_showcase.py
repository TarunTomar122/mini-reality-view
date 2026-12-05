"""Two-panel 1920x1080 showcase clip in the layout of docs/videos/x/splat_vs_model_0234.mp4.

Black background, two 956x551 panels side by side (8 px gap) at y=304, a big bold white label above each panel.
Input: the .npz from live_showcase_render.py (student frames, splat-only control, accepted-tick timeline).

    python scripts/make_live_showcase.py RENDER.npz docs/videos/x/live_model_0234.mp4 \
        --poster docs/figs/posters/live_model_0234.jpg
"""
import argparse
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
PANEL_W, PANEL_H, GAP, TOP = 956, 551, 8, 304
LABEL_TOP, LABEL_X, LINE = 220, 11, 70          # label ink top, inset from the panel's left edge, line pitch
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
SIZE = 61                                       # matches the reference label size (562 px for "3D Gaussian splats")


def held_indices(selected):
    """Ticks first..last accepted; a rejected tick holds the last accepted frame (as live_step1.held_indices)."""
    accepted = np.flatnonzero(selected)
    out, last = [], accepted[0]
    for i in range(accepted[0], accepted[-1] + 1):
        last = i if selected[i] else last
        out.append(last)
    return out


def text(draw, font, x, top, s):
    """Draw s so its ink starts at (x, top)."""
    l, t, _, _ = font.getbbox(s)
    draw.text((x - l, top - t), s, font=font, fill=(255, 255, 255))


def background(left_label, right_lines):
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    draw, font = ImageDraw.Draw(canvas), ImageFont.truetype(FONT, SIZE)
    text(draw, font, LABEL_X, LABEL_TOP, left_label)
    x = PANEL_W + GAP + LABEL_X
    for k, s in enumerate(right_lines):
        text(draw, font, x, LABEL_TOP - LINE * (len(right_lines) - 1 - k), s)
    return canvas


def compose(base, left, right):
    frame = base.copy()
    for x, img in ((0, left), (PANEL_W + GAP, right)):
        frame.paste(Image.fromarray(img).resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS), (x, TOP))
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz")
    p.add_argument("out")
    p.add_argument("--poster")
    p.add_argument("--poster-tick", type=float, default=0.45, help="fraction of the drive for the poster frame")
    p.add_argument("--left", default="3D Gaussian splats")
    p.add_argument("--right", nargs="+", default=["Our live model", "1 GPU, no delay"])
    p.add_argument("--repeat", type=int, default=3, help="output frames per 10 Hz tick (3 -> 30 fps)")
    a = p.parse_args()
    data = np.load(a.npz)
    student, splat, selected = data["student"], data["splat"], data["selected"]
    order = held_indices(selected)
    base = background(a.left, a.right)
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(10 * a.repeat), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart", a.out],
                          stdin=subprocess.PIPE)
    poster_at = int(a.poster_tick * (len(order) - 1))
    for n, t in enumerate(order):
        frame = compose(base, splat[t], student[t])
        if a.poster and n == poster_at:
            frame.save(a.poster, quality=90)
        raw = np.asarray(frame).tobytes()
        for _ in range(a.repeat):
            ff.stdin.write(raw)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print(f"WROTE {a.out}: {len(order)} ticks, {len(order) / 10:.1f} s, step {int(data['step'])}, seed {int(data['seed'])}")


if __name__ == "__main__":
    main()
