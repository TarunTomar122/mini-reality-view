"""How much of the live model's soft look is just colour? Apply one fixed chroma gain (YCbCr, luminance untouched)
to saved live frames so their mean chroma matches the offline teacher's, and write a comparison still
(teacher | live | live + fixed chroma gain) at a few ticks, for an internal look.

    live_sharp_chroma_preview.py TEACHER.npz LIVE.npz OUT.jpg --ticks 60 90 121
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

M = np.array([[.299, .587, .114], [-.168736, -.331264, .5], [.5, -.418688, -.081312]], np.float32)


def ycc(f):
    return f.astype(np.float32) @ M.T


def rgb(y):
    return np.clip(y @ np.linalg.inv(M).T, 0, 255).round().astype(np.uint8)


def chroma_gain(teacher, live, ticks):
    ct, cl = ycc(teacher[ticks])[..., 1:], ycc(live[ticks])[..., 1:]
    return float(np.hypot(*np.moveaxis(ct, -1, 0)).mean() / np.hypot(*np.moveaxis(cl, -1, 0)).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher", type=Path)
    p.add_argument("live", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ticks", nargs="+", type=int, default=[60, 90, 121])
    a = p.parse_args()
    teacher, live = np.load(a.teacher)["rgb"], np.load(a.live)["rgb"]
    n = min(len(teacher), len(live))
    late = [t for t in range(n * 2 // 3, n) if teacher[t].max() > 8]
    gain = chroma_gain(teacher, live, late)
    rows = []
    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
    for t in a.ticks:
        y = ycc(live[t])
        y[..., 1:] *= gain
        panels = [("Offline", teacher[t]), ("Live", live[t]), (f"Live, chroma x{gain:.2f}", rgb(y))]
        row = Image.new("RGB", (3 * 832, 480))
        for i, (label, img) in enumerate(panels):
            im = Image.fromarray(img)
            ImageDraw.Draw(im).text((10, 8), f"{label} t{t:03d}", fill="white", font=f, stroke_width=2, stroke_fill="black")
            row.paste(im, (i * 832, 0))
        rows.append(row)
    sheet = Image.new("RGB", (3 * 832, 480 * len(rows)))
    for i, r in enumerate(rows):
        sheet.paste(r, (0, 480 * i))
    sheet.save(a.out, quality=90)
    print(f"chroma gain {gain:.3f} (late third), wrote {a.out}")


if __name__ == "__main__":
    main()
