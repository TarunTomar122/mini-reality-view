"""Owner picture (not a gate, off the S1 ledger): an MP4 of a few S1 overfit clips, model render | answer key at 10 fps.
Step 1 (slurm/overfit_clips_video.sh) renders the clips' drives from tick 0 with scripts/wan_rollout.py --ledger '' and the overfit
checkpoint (rollout windows are NOT aligned to the training clips' windows); step 2 (this script) cuts exactly the training clips'
20 ticks out of those renders, puts the key beside each frame, labels it and writes one MP4.
  python scripts/overfit_clips_video.py --run runs/wan_ctest_overfit_3757187 --roll runs/overfit_vid/roll --out runs/overfit_vid/overfit_clips.mp4
"""
import argparse, json, os, subprocess, tempfile
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument("--run", required=True); p.add_argument("--roll", required=True); p.add_argument("--out", required=True)
p.add_argument("--cache", default="data/wan_cache_v1"); p.add_argument("--enc", default="data/enc_tpv10"); p.add_argument("--keys", default="data/sim/keys_tpv10")
p.add_argument("--clips", default="", help="comma list of scenes to use (default: every mid clip whose drive was rendered)")
a = p.parse_args()
O = json.load(open(f"{a.run}/overfit.json"))
want = set(a.clips.split(",")) if a.clips else None
try:
    FONT = ImageFont.truetype("DejaVuSans.ttf", 16)
except Exception:  # noqa: BLE001
    FONT = ImageFont.load_default()
frames = []
for kind, d in O["clips"]:
    if kind != "mid":
        continue
    sc, si, j0 = d[0], int(d[1]), int(d[2])
    rf = f"{a.roll}/{sc}_s0.pt"
    if (want and sc not in want) or not os.path.exists(rf):
        continue
    C = torch.load(f"{a.cache}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True)
    pos0 = int(C["streams"][si]["pos0"])
    pos = [pos0 + 4 * j - 3 + k for j in range(j0, j0 + 5) for k in range(4)]
    R = torch.load(rf, map_location="cpu", weights_only=False)
    ticks = R["ticks"].tolist(); rgb = R["rgb"]
    E = torch.load(f"{a.enc}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True)
    etk = E["ticks"].tolist()
    if max(pos) >= len(etk):
        print("skip", sc, "clip beyond the drive"); continue
    for q, p_ in enumerate(pos):
        t = int(etk[p_])
        if t not in ticks:
            print("skip tick", sc, t); continue
        im = rgb[ticks.index(t)].permute(1, 2, 0).numpy()
        kf = f"{a.keys}/{sc}/t{t:04d}.jpg"
        key = np.asarray(Image.open(kf).convert("RGB").resize((im.shape[1], im.shape[0]))) if os.path.exists(kf) else np.zeros_like(im)
        fr = Image.fromarray(np.concatenate([im, key], 1)); dr = ImageDraw.Draw(fr)
        dr.rectangle((0, 0, fr.width, 24), fill=(0, 0, 0))
        dr.text((8, 4), f"{sc} tick {t}   left: Wan S1 model (memorised training clip, update 2,000)   right: answer key", fill=(255, 255, 255), font=FONT)
        frames.append(fr)
    print("clip", sc, "positions", pos[0], "-", pos[-1], flush=True)
if not frames:
    raise SystemExit("no frames")
with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    for i, f in enumerate(frames):
        f.save(f"{tmp}/f{i:04d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", f"{tmp}/f%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", a.out], check=True)
print("WROTE", a.out, len(frames), "frames", flush=True)
