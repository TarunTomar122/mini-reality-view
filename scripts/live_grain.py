"""Grain check on saved renders of scene-0234 / scene-0043: is the live model's fine stipple residual sampler noise, or
a copy of the grainy splat surfaces in the control?

For each render (and the control itself) it takes the fine-grain layer of luminance (luminance minus a Gaussian blur,
sigma 1.5 px) on covered splat pixels away from our car, in the late third of the drive, and reports
  * grain energy: RMS of the fine-grain layer (control, CausVid, each live render)
  * copy score: correlation of a render's fine-grain layer with the control's, pixel by pixel. Copying the splats gives
    a high correlation; sampler noise is uncorrelated with the control.
Also on the side regions only (left / right quarter of the frame, where the parked cars are), and a crop sheet of the
two sides at the requested ticks (control | CausVid | each render).

    live_grain.py SCENE OUT_DIR --render LABEL=frames.npz ... [--ticks 120 150 170]
Runs on CPU (login node is fine): it only loads the control and saved frames.
"""
import argparse
import json
from pathlib import Path

import numpy as np

LUMA = np.array([.2126, .7152, .0722], np.float32)


def blur(y, sigma=1.5):
    r = int(3 * sigma)
    k = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    p = np.pad(y, ((0, 0), (r, r), (r, r)), mode="reflect")
    p = sum(k[i] * p[:, i:i + y.shape[1], :] for i in range(2 * r + 1))
    return sum(k[i] * p[:, :, i:i + y.shape[2]] for i in range(2 * r + 1))


def grain(frames):
    y = frames.astype(np.float32) @ LUMA
    return y - blur(y)


def erode(mask, px):
    from scipy.ndimage import binary_erosion
    return np.stack([binary_erosion(m, iterations=px) for m in mask])


def stats(hp, ref, mask):
    a, b = hp[mask], ref[mask]
    return dict(rms=float(np.sqrt((a ** 2).mean())), copy=float(np.corrcoef(a, b)[0, 1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene")
    p.add_argument("out", type=Path)
    p.add_argument("--render", nargs="+", required=True, help="LABEL=frames.npz (first: CausVid)")
    p.add_argument("--ticks", nargs="+", type=int, default=[120, 150, 170])
    a = p.parse_args()
    import live_egoctl as E

    sprite = E.load_sprite()
    drive = E.drive_inputs(a.scene, sprite)
    ctrl, cov = drive["variants"][False]
    sel = drive["selected"]
    idx = np.flatnonzero(sel)
    late = idx[len(idx) * 2 // 3:][::2]
    ego = sprite["alpha"] > 0
    renders = {}
    for item in a.render:
        label, path = item.split("=", 1)
        renders[label] = np.load(path)["rgb"]
    n = min(len(ctrl), *(len(r) for r in renders.values()))
    late = late[late < n]
    mask = erode(cov[late] & ~ego[None], 3)
    h, w = mask.shape[1:]
    sides = np.zeros((h, w), bool)
    sides[:, :w // 4] = sides[:, 3 * w // 4:] = True
    g_ctrl = grain(ctrl[late])
    out = {"ticks": late.tolist(), "covered_fraction": float(mask.mean()), "regions": {}}
    for region, m in (("covered", mask), ("covered_sides", mask & sides[None])):
        rows = {"control": dict(rms=float(np.sqrt((g_ctrl[m] ** 2).mean())), copy=1.0)}
        for label, frames in renders.items():
            rows[label] = stats(grain(frames[late]), g_ctrl, m)
        out["regions"][region] = rows
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"grain-{a.scene}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["regions"], indent=1))
    # Crop sheet: left and right quarters at the requested ticks.
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    panels = [("control", np.where(cov[..., None], ctrl, 0))] + list(renders.items())
    y0, y1 = 120, 360
    tiles = []
    for t in a.ticks:
        for side, (x0, x1) in (("left", (0, 260)), ("right", (w - 260, w))):
            row = []
            for label, frames in panels:
                im = Image.fromarray(np.ascontiguousarray(frames[t, y0:y1, x0:x1])).resize((520, 480), Image.Resampling.LANCZOS)
                ImageDraw.Draw(im).text((6, 4), f"t{t} {side} | {label}", fill="white", font=font, stroke_width=2,
                                        stroke_fill="black")
                row.append(im)
            tiles.append(row)
    sheet = Image.new("RGB", (520 * len(panels), 480 * len(tiles)))
    for r, row in enumerate(tiles):
        for c, im in enumerate(row):
            sheet.paste(im, (520 * c, 480 * r))
    sheet.save(a.out / f"grain-crops-{a.scene}.jpg", quality=88)


if __name__ == "__main__":
    main()
