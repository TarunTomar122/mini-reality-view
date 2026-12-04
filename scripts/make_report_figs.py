"""Make the few extra pictures the live report page uses (docs/figs/report_*.jpg) and the video posters
(docs/figs/posters/*.jpg). Each report picture is a crop of an existing result sheet with big plain labels.
usage: python3 scripts/make_report_figs.py
"""
import os, subprocess
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def strip(cells, labels, out, w=640, bar=56, gap=10, cols=None):
    """Lay out crops side by side (or in a grid), each with a white label bar on top."""
    cols = cols or len(cells)
    rows = (len(cells) + cols - 1) // cols
    ims = [c.resize((w, round(c.height * w / c.width)), Image.LANCZOS) for c in cells]
    h = max(i.height for i in ims)
    W, H = cols * w + (cols - 1) * gap, rows * (h + bar) + (rows - 1) * gap
    canvas = Image.new("RGB", (W, H), "white")
    d, f = ImageDraw.Draw(canvas), font(30)
    for k, (im, lab) in enumerate(zip(ims, labels)):
        x, y = (k % cols) * (w + gap), (k // cols) * (h + bar + gap)
        d.text((x + 4, y + bar // 2), lab, fill="#1a1a1a", font=f, anchor="lm")
        canvas.paste(im, (x, y + bar))
    canvas.save(P("docs", "figs", out), quality=86)
    print("wrote docs/figs/" + out, canvas.size)


# 1. Training pairs: splat render from an earlier moment vs the real front photo (red = moving cars, ignored).
src = Image.open(P("pulled", "realook", "pairs_check", "check.jpg")).convert("RGB")  # 3 cols x 6 rows of 256x144
cell = lambda c, r: src.crop((c * 256, r * 144, (c + 1) * 256, (r + 1) * 144))
strip([cell(0, 0), cell(1, 0), cell(0, 4), cell(1, 4)],
      ["Input: splats from earlier", "Answer: the real photo", "Input: splats from earlier", "Answer (red = ignored)"],
      "report_train_pair.jpg", w=560, cols=2)

# 2. Video model: same input, old 24-step model vs CausVid + our branch (3 steps). Sheet: live1b_scene-0468.
src = Image.open(P("docs", "figs", "live1b_scene-0468.jpg")).convert("RGB")
cell = lambda c, r: src.crop((c * 512, 48 + r * 278, (c + 1) * 512, 304 + r * 278))
strip([cell(0, 0), cell(2, 0), cell(1, 0)],
      ["Input: splats", "Before: 24 steps, blurry", "Now: CausVid, 3 steps"], "report_model_0468.jpg")

# 3. Live: offline renderer vs the untrained frame-by-frame model, late in the drive (livecf_scene-0043_late_t0091).
src = Image.open(P("docs", "figs", "livecf_scene-0043_late_t0091.jpg")).convert("RGB")
cw = src.width / 3
cell = lambda c: src.crop((round(c * cw), 31, round((c + 1) * cw), 352))
strip([cell(0), cell(1), cell(2)], ["Input", "Offline model", "Frame-by-frame, untrained"], "report_live_drift.jpg")

# 4. Live: first training run blurred the frame-by-frame model (livecft_step250_0043).
src = Image.open(P("docs", "figs", "livecft_step250_0043.png")).convert("RGB")
strip([src.crop((0, 48, 416, 288)), src.crop((416, 48, 832, 288))],
      ["Before training", "After 250 training steps"], "report_live_blur.jpg")

# Posters (first look before a video plays), one frame ~5 s in.
os.makedirs(P("docs", "figs", "posters"), exist_ok=True)
for v in ["x/splat_vs_model_0234", "live3_egoctl_scene-0234", "live3_more_0396", "live3_more_0285",
          "live3_egoctl_scene-0043"]:
    out = P("docs", "figs", "posters", os.path.basename(v) + ".jpg")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "5", "-i", P("docs", "videos", v + ".mp4"), "-frames:v", "1",
                    "-vf", "scale='min(1280,iw)':-2", "-q:v", "4", out], check=True)
    print("wrote", os.path.relpath(out, ROOT))
