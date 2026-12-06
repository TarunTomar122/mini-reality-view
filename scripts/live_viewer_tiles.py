"""Primary viewer measure of the live model's stipple: the 4 px diagonal weave on foliage and vehicles in the side
strips, on tiles frozen from the reference frames before any checkpoint is scored. ("vehicle" = Cityscapes car / truck
/ bus pixels; parked and moving vehicles are not told apart.)

freeze   For each held-out drive the joined-CausVid teacher latent is streamed through a freshly reset Wan decoder
         (the deployed decode path; parity with the cached full decode is recorded on the scored ticks). On the late
         third of these reference frames, 32x32 tiles in the outer 256 px on each side, rows 160-415, are labelled by
         SegFormer-B5 Cityscapes: foliage (vegetation >= half the tile) or vehicle (car / truck / bus >= half);
         tiles touching our car (sprite alpha > 0) are excluded; every coverage level is kept (the covered fraction is
         recorded). The tile list is written once (tiles.json, with its sha256; a second freeze refuses to overwrite
         it), the teacher is scored on it, and a labelled contact sheet of 12 random frozen tiles per class
         (contact-<class>.png) is written for inspection before any checkpoint is scored.
score    One checkpoint, computed from scratch every time (no reuse): render the held-out drives (seed 0,
         deployed sampler and streaming Wan decode), score every frozen tile, validate the records against the frozen
         tiles, and write OUT/scores/LABEL/score.json into a folder created for this run (it must not exist; an
         interrupted run is rerun under a new label). The record carries the checkpoint hash and the input bindings.
         With --check-determinism the first drive is rendered twice; frames and latents must match bit for bit.
summary  Per drive and class: mean log10 absolute power and mean peak-to-neighbour ratio at both 4 px diagonal bins;
         paired per-drive differences of each arm against a base arm, equal weight per drive, mean with a 95% paired
         Student-t interval over the per-drive differences.

Per tile: Hann-windowed 32x32 luminance (0-255) FFT; the two 4 px diagonal bins are (8, 8) and (8, 24); absolute
power = |F|^2 / 32^2 (per pixel); ratio = power / mean power of the 16 bins at Chebyshev distance 2 around the bin.

    live_viewer_tiles.py freeze OUT [--drives ...]
    live_viewer_tiles.py score OUT --label NAME --ckpt CKPT_ROOT:STEP [--check-determinism]
    live_viewer_tiles.py summary OUT --base cont --arms tex01 texhist005 [--teacher]
    live_viewer_tiles.py self-test
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

TILE = 32
ROWS = (160, 416)
SIDE = 256
BINS = {"D1": (8, 8), "D2": (8, 24)}            # 4 px period along both diagonals in a 32 px tile
FOLIAGE = ("vegetation",)
VEHICLE = ("car", "truck", "bus")
LUMA = np.array([.2126, .7152, .0722], np.float32)
SEGMENTER = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"


def tile_origins(width=832):
    ys = list(range(ROWS[0], ROWS[1], TILE))
    xs = list(range(0, SIDE, TILE)) + list(range(width - SIDE, width, TILE))
    return [(y, x) for y in ys for x in xs]


def classify(labels, names, ego, covered):
    """labels [H, W] class ids, names {id: name} -> [(y, x, class, covered_fraction)] for one frame."""
    foliage = np.isin(labels, [i for i, n in names.items() if n in FOLIAGE])
    vehicle = np.isin(labels, [i for i, n in names.items() if n in VEHICLE])
    out = []
    for y, x in tile_origins(labels.shape[1]):
        sl = np.s_[y:y + TILE, x:x + TILE]
        if ego[sl].any():
            continue
        f, v = foliage[sl].mean(), vehicle[sl].mean()
        cls = "foliage" if f >= .5 else "vehicle" if v >= .5 else None
        if cls:
            out.append((y, x, cls, float(covered[sl].mean())))
    return out


def ring_mask(size=TILE):
    m = np.zeros((size, size), bool)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if max(abs(dy), abs(dx)) == 2:
                m[dy % size, dx % size] = True
    return m


RING = ring_mask()
WIN = (np.hanning(TILE)[:, None] * np.hanning(TILE)[None]).astype(np.float32)


def tile_scores(frame, y, x):
    """Absolute power and peak-to-neighbour ratio at both 4 px diagonal bins of one 32 px tile of frame [H, W, 3]."""
    t = frame[y:y + TILE, x:x + TILE].astype(np.float32) @ LUMA
    t = t - t.mean()
    power = np.abs(np.fft.fft2(t * WIN)) ** 2 / TILE ** 2
    out = {}
    for name, (a, b) in BINS.items():
        around = power[np.roll(np.roll(RING, a, 0), b, 1)].mean()
        out[f"{name}_power"] = float(power[a, b])
        out[f"{name}_ratio"] = float((power[a, b] + 1e-6) / (around + 1e-6))
    return out


def score_frames(frames, tiles):
    """frames {drive: [T, H, W, 3]}, tiles [{drive, tick, y, x, cls, cov}] -> per-tile records."""
    return [dict(t, **tile_scores(frames[t["drive"]][t["tick"]], t["y"], t["x"])) for t in tiles]


def validate_records(records, tiles, keys=("drive", "cls", "tick", "y", "x")):
    """Raise unless there is exactly one record per frozen tile, in the frozen order, with the frozen identity (keys)
    and finite powers and ratios at both bins."""
    if not isinstance(records, list) or len(records) != len(tiles):
        raise ValueError(f"{0 if not isinstance(records, list) else len(records)} records for {len(tiles)} frozen tiles")
    for i, (r, t) in enumerate(zip(records, tiles)):
        if any(r.get(k) != t[k] for k in keys):
            raise ValueError(f"record {i} {[r.get(k) for k in keys]} != frozen tile {[t[k] for k in keys]}")
        values = [r.get(f"{b}_{m}") for b in BINS for m in ("power", "ratio")]
        if not all(isinstance(v, float) and np.isfinite(v) for v in values):
            raise ValueError(f"record {i}: non-finite power or ratio {values}")


def check_tile_drives(tiles, drives):
    """Every manifest drive must be represented by at least one frozen tile (else the result would silently cover
    fewer drives)."""
    have = {t["drive"] for t in tiles}
    if have != set(drives):
        raise SystemExit(f"drives without any frozen tile: {sorted(set(drives) - have)}; extra: {sorted(have - set(drives))}")


def write_new(path, data):
    """Write a result into a fresh place: the parent folder is created for this run and the file must not exist."""
    path.parent.mkdir(parents=True, exist_ok=False)
    with open(path, "x") as f:
        json.dump(data, f, indent=2)


def per_drive(records):
    """{(drive, class): dict(tiles, D1/D2 mean log10 power, mean ratio)}."""
    out = {}
    for key in sorted({(r["drive"], r["cls"]) for r in records}):
        rows = [r for r in records if (r["drive"], r["cls"]) == key]
        stats = {"tiles": len(rows)}
        for b in BINS:
            stats[f"{b}_log10_power"] = float(np.mean([np.log10(r[f"{b}_power"] + 1e-6) for r in rows]))
            stats[f"{b}_ratio"] = float(np.mean([r[f"{b}_ratio"] for r in rows]))
        out[key] = stats
    return out


def paired(base, arm, metric, cls):
    """Per-drive differences arm - base for one class; mean and 95% t interval, equal weight per drive."""
    from scipy.stats import t as student_t

    drives = sorted({d for d, c in base if c == cls} & {d for d, c in arm if c == cls})
    diffs = np.array([arm[(d, cls)][metric] - base[(d, cls)][metric] for d in drives])
    if len(diffs) < 2:
        return dict(drives=len(diffs), mean=float(diffs.mean()) if len(diffs) else None)
    half = student_t.ppf(.975, len(diffs) - 1) * diffs.std(ddof=1) / np.sqrt(len(diffs))
    return dict(drives=len(diffs), mean=float(diffs.mean()), ci95=[float(diffs.mean() - half), float(diffs.mean() + half)],
                per_drive={d: float(x) for d, x in zip(drives, diffs)})


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bindings(LD, HE, drives):
    """Everything a score depends on besides the checkpoint: per drive the raw controls (held-out chase export) and the
    teacher latent; the sprite composited into the controls (live_egoctl.ego_control); and the code that composites,
    packs, samples, decodes and scores (live_cf.code_hashes covers live_egoctl / realook_composite / live_step1 /
    vace_aligned / train_vace_sim / live_cf / the causal Wan modules)."""
    import live_distill2_common as C2
    import mrv.wan_cond as wan_cond

    D, CF, E = LD.D, LD.CF, LD.E
    here = Path(__file__).resolve().parent
    code = CF.code_hashes() | {name: sha256(Path(m.__file__)) for name, m in (
        ("live_drift.py", D), ("live_cft.py", LD.CFT), ("live_distill.py", LD), ("live_distill2_eval.py", HE),
        ("live_distill2_common.py", C2), ("wan_cond.py", wan_cond))} | {"live_viewer_tiles.py": sha256(here / "live_viewer_tiles.py")}
    return dict(drives={d: dict(controls=sha256(C2.HELD_CHASE / f"{d}.npz"), teacher=sha256(C2.HELD_BANK / f"chase-{d}.pt"))
                        for d in drives},
                sprite=sha256(E.SPRITE), code=code)


HELD = []          # open lock files: the process-level flock lasts as long as the process (through publication)


def claim_dir(out):
    """Exclusive ownership of a freeze output folder, in two layers:
    * an O_EXCL lock file naming the Slurm job: only the same job (a requeue) may come back, any other job or a run
      outside Slurm is refused; the file is never removed (a failed freeze needs a new OUT);
    * an exclusive non-blocking flock on that file, held by this process until it exits: a second process of the same
      job (e.g. another step in the allocation) is refused while the first is alive."""
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".freeze.lock"
    me = os.environ.get("SLURM_JOB_ID", f"pid-{os.getpid()}")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w") as f:
            f.write(me + "\n")
    except FileExistsError:
        owner = lock.read_text().strip()
        if owner != me or not os.environ.get("SLURM_JOB_ID"):
            raise SystemExit(f"{out} is owned by {owner}: one writer per freeze folder (use a new OUT)")
    handle = open(lock, "r")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(f"{out} is being frozen by another live process of job {me}")
    HELD.append(handle)
    return me


TEN = 10            # the held-out result is over ten distinct drives (the loader accepts as few as eight)


def check_ten(drives):
    if len(drives) != TEN or len(set(drives)) != TEN:
        raise SystemExit(f"the frozen manifest must hold {TEN} distinct held-out drives, got {sorted(drives)}")


def preflight(out):
    """Before any freeze artifact: take ownership (job lock + process flock), THEN refuse if a tile list is already
    published (checked under the lock, so a second freeze cannot slip in between)."""
    claim_dir(out)
    if (out / "tiles.json").exists():
        raise SystemExit(f"{out / 'tiles.json'} exists: the frozen tile list is never overwritten (use a new OUT)")


def publish_once(staged, final):
    """Publish `staged` as `final` without ever overwriting an existing `final` (hard link fails if it exists)."""
    import os

    os.link(staged, final)
    os.unlink(staged)


def contact_sheet(path, reference, tiles, cls, n=12, seed=0):
    """n random frozen tiles of one class from the reference frames: 96 px context around each, the tile outlined,
    labelled with drive, tick, origin and covered fraction."""
    from PIL import Image, ImageDraw

    pick = [t for t in tiles if t["cls"] == cls]
    rng = np.random.default_rng(seed)
    pick = [pick[i] for i in rng.choice(len(pick), min(n, len(pick)), replace=False)] if pick else []
    cells = []
    for t in pick:
        frame = reference[t["drive"]][t["tick"]]
        h, w = frame.shape[:2]
        y0, x0 = min(max(t["y"] - TILE, 0), h - 3 * TILE), min(max(t["x"] - TILE, 0), w - 3 * TILE)
        im = Image.fromarray(np.ascontiguousarray(frame[y0:y0 + 3 * TILE, x0:x0 + 3 * TILE])).resize((288, 288), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        oy, ox = 3 * (t["y"] - y0), 3 * (t["x"] - x0)
        dr.rectangle([ox, oy, ox + 3 * TILE - 1, oy + 3 * TILE - 1], outline=(255, 255, 0), width=2)
        dr.text((4, 4), f"{t['drive'].removeprefix('scene-')} t{t['tick']} ({t['y']},{t['x']}) cov {t['cov']:.2f}",
                fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        cells.append(im)
    sheet = Image.new("RGB", (4 * 288, 3 * 288 + 24))
    ImageDraw.Draw(sheet).text((4, 4), f"frozen {cls} tiles (yellow box), {len([t for t in tiles if t['cls'] == cls])} "
                                       f"in total, 12 random", fill=(255, 255, 255))
    for i, im in enumerate(cells):
        sheet.paste(im, ((i % 4) * 288, 24 + (i // 4) * 288))
    sheet.save(path)


def freeze(a):
    import signal

    import torch

    import live_distill as LD
    import live_distill2_eval as HE

    D, CF, L, E = LD.D, LD.CF, LD.L, LD.E
    signal.signal(signal.SIGUSR1, L.request_stop)
    preflight(a.out)
    sprite = E.load_sprite()
    ego = sprite["alpha"] > 0
    held = HE.load_drives(sprite, E)
    drives = list(a.drives) if a.drives else list(held)
    missing = [d for d in drives if d not in held]
    if missing:
        raise SystemExit(f"not held-out drives: {missing}")
    check_ten(drives)
    bound = bindings(LD, HE, drives)
    latents = HE.teacher_latents({d: held[d] for d in drives})
    cached = HE.teacher_rgb({d: held[d] for d in drives}, latents, L)
    live = D.build_live(a.out)
    reference, parity = {}, {}
    for d in drives:
        live.reset()
        with torch.no_grad():
            planes = [CF.to_uint8(live.vs.decode(latents[d][:, :, k:k + 1].to(live.device, live.dtype)))
                      for k in range(latents[d].shape[2])]
        live.reset()
        n = len(held[d]["selected"])
        reference[d] = np.concatenate(planes)[:n]
        late = np.arange(n)[n * 2 // 3:]
        diff = np.abs(reference[d][late].astype(np.float32) - cached[d][late])
        parity[d] = dict(mean_abs=float(diff.mean()), max_abs=float(diff.max()))
    from PIL import Image
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    proc = SegformerImageProcessor.from_pretrained(SEGMENTER)
    model = SegformerForSemanticSegmentation.from_pretrained(SEGMENTER).to(live.device).eval()
    names = {int(k): v.lower() for k, v in model.config.id2label.items()}
    tiles = []
    for d in drives:
        n = len(reference[d])
        cover = held[d]["variants"][False][1]
        for tick in range(n * 2 // 3, n):
            img = Image.fromarray(reference[d][tick]).resize((1024, 512), Image.BICUBIC)
            with torch.no_grad():
                logits = model(**proc(images=img, return_tensors="pt").to(live.device)).logits
                labels = torch.nn.functional.interpolate(logits, size=reference[d].shape[1:3], mode="bilinear")
                labels = labels.argmax(1)[0].cpu().numpy()
            for y, x, cls, cov in classify(labels, names, ego, cover[tick]):
                tiles.append(dict(drive=d, tick=tick, y=y, x=x, cls=cls, cov=cov))
    counts = {c: sum(t["cls"] == c for t in tiles) for c in ("foliage", "vehicle")}
    if min(counts.values()) < 12:
        raise SystemExit(f"too few frozen tiles to inspect (need 12 per class): {counts}")
    check_tile_drives(tiles, drives)
    per = {d: {c: sum(t["drive"] == d and t["cls"] == c for t in tiles) for c in counts} for d in drives}
    # Publication order: reference frames, contact sheets and the teacher score first (they name the tile list by
    # the hash of its staged bytes), tiles.json last and never over an existing one.
    for d in drives:
        np.savez_compressed(a.out / f"reference-{d}.npz", rgb=reference[d])
    staged = a.out / f"tiles.json.{os.getpid()}.staged"
    staged.write_text(json.dumps(dict(tiles=tiles, drives=drives, segmenter=SEGMENTER, bindings=bound, counts=counts,
                                      counts_per_drive=per,
                                      rule=dict(tile=TILE, rows=ROWS, side=SIDE, foliage=FOLIAGE, vehicle=VEHICLE),
                                      reference_parity_vs_cached=parity), indent=2) + "\n")
    tiles_sha = sha256(staged)
    for cls in ("foliage", "vehicle"):
        contact_sheet(a.out / f"contact-{cls}.png", reference, tiles, cls)
    records = score_frames(reference, tiles)
    validate_records(records, tiles)
    L.atomic_json(dict(label="teacher", tiles_sha256=tiles_sha, bindings=bound, records=records),
                  a.out / "scores" / "teacher" / "score.json")       # this run owns the folder; tiles.json not yet out
    publish_once(staged, a.out / "tiles.json")
    if sha256(a.out / "tiles.json") != tiles_sha:
        raise RuntimeError("published tiles.json differs from the staged one")
    print("FROZEN", json.dumps(dict(tiles=len(tiles), sha256=tiles_sha, counts=counts, per_drive=per, parity=parity)),
          flush=True)


def score(a):
    import signal

    import torch

    import live_distill as LD
    import live_distill2_eval as HE

    D, CFT, L, E = LD.D, LD.CFT, LD.L, LD.E
    signal.signal(signal.SIGUSR1, L.request_stop)
    frozen = json.loads((a.out / "tiles.json").read_text())
    tiles_sha = sha256(a.out / "tiles.json")
    check_ten(frozen["drives"])
    bound = bindings(LD, HE, frozen["drives"])
    if bound != frozen["bindings"]:
        changed = sorted(k for k in bound if bound[k] != frozen["bindings"].get(k))
        raise ValueError(f"inputs changed since the tiles were frozen: {changed}")
    root, step = a.ckpt.rsplit(":", 1)
    path = Path(root) / f"checkpoint-{int(step):05d}.pt"
    meta = dict(label=a.label, checkpoint=str(path), checkpoint_sha256=sha256(path), tiles_sha256=tiles_sha,
                bindings=bound)
    target = a.out / "scores" / a.label / "score.json"
    target.parent.mkdir(parents=True, exist_ok=False)     # one run per label; an interrupted run gets a new label
    sprite = E.load_sprite()
    held = HE.load_drives(sprite, E)
    live = D.build_live(target.parent / "live")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    CFT.restore_lora(live.model, saved["lora"])
    del saved
    frames, determinism = {}, None
    for i, d in enumerate(frozen["drives"]):
        rgb, cov = held[d]["variants"][True]
        frames[d], _, latents = D.rollout(live, rgb, cov, 0, need_latents=True)
        if a.check_determinism and i == 0:
            again, _, latents2 = D.rollout(live, rgb, cov, 0, need_latents=True)
            same_latents = len(latents) == len(latents2) and all(torch.equal(x, y) for x, y in zip(latents, latents2))
            determinism = dict(drive=d, frames_identical=bool(np.array_equal(again, frames[d])),
                               latents_identical=bool(same_latents),
                               max_abs=int(np.abs(again.astype(np.int16) - frames[d]).max()))
            determinism["passed"] = determinism["frames_identical"] and determinism["latents_identical"]
            print("DETERMINISM", json.dumps(determinism), flush=True)
            if not determinism["passed"]:
                raise RuntimeError(f"rerun of {d} differs: results are not deterministic")
    records = score_frames(frames, frozen["tiles"])
    validate_records(records, frozen["tiles"])
    with open(target, "x") as f:
        json.dump(meta | dict(determinism=determinism, records=records), f, indent=2)
    print("SCORED", a.label, len(records), flush=True)


def summary(a):
    frozen = json.loads((a.out / "tiles.json").read_text())
    tiles_sha = sha256(a.out / "tiles.json")
    check_ten(frozen["drives"])
    expected = {}
    for t in frozen["tiles"]:
        expected[(t["drive"], t["cls"])] = expected.get((t["drive"], t["cls"]), 0) + 1

    def load(label):
        data = json.loads((a.out / "scores" / label / "score.json").read_text())
        validate_records(data["records"], frozen["tiles"])
        # Shared bindings: the same frozen tiles and the same controls / teacher / sprite / code for every arm.
        if data["tiles_sha256"] != tiles_sha or data["bindings"] != frozen["bindings"]:
            raise ValueError(f"{label}: scored on other tiles or other inputs than the frozen list")
        rows = per_drive(data["records"])
        if {k: v["tiles"] for k, v in rows.items()} != expected:
            raise ValueError(f"{label}: tile counts per drive and class differ from the frozen list")
        return rows, data
    base, bdata = load(a.base)
    report = {"base": a.base, "tiles_sha256": tiles_sha, "interval": "paired Student-t over per-drive differences",
              "arms": {}}
    labels = list(a.arms) + (["teacher"] if a.teacher else [])
    for label in labels:
        arm, data = load(label)
        rows = {}
        for cls in ("foliage", "vehicle"):
            for b in BINS:
                for metric in (f"{b}_log10_power", f"{b}_ratio"):
                    pr = paired(base, arm, metric, cls)
                    if pr["drives"] != len({d for d, c in expected if c == cls}):
                        raise ValueError(f"{label} {cls}: paired over {pr['drives']} drives, expected all")
                    rows[f"{cls}/{metric}"] = pr | dict(
                        base_mean=float(np.mean([v[metric] for (d, c), v in base.items() if c == cls])),
                        arm_mean=float(np.mean([v[metric] for (d, c), v in arm.items() if c == cls])))
        rows["tiles"] = {cls: sum(v["tiles"] for (d, c), v in arm.items() if c == cls) for cls in ("foliage", "vehicle")}
        rows["drives_per_class"] = {cls: sum(1 for (d, c) in arm if c == cls) for cls in ("foliage", "vehicle")}
        report["arms"][label] = rows
    write_new(a.out / "summaries" / f"vs-{a.base}-{'-'.join(labels)}" / "summary.json", report)
    for label, rows in report["arms"].items():
        for key, v in rows.items():
            if key not in ("tiles", "drives_per_class"):
                ci = v.get("ci95")
                print(f"{label:12s} {key:26s} {a.base} {v['base_mean']:7.3f}  {label} {v['arm_mean']:7.3f}  "
                      f"diff {v['mean']:+.3f}" + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "") + f"  drives {v['drives']}")
        print(label, "tiles", rows["tiles"], "drives per class", rows["drives_per_class"])


def self_test():
    h, w = 480, 832
    yy, xx = np.mgrid[:h, :w]
    rng = np.random.default_rng(0)
    base = np.clip(100 + rng.normal(0, 8, (h, w)), 0, 255)
    diag = np.clip(base + 20 * np.cos(2 * np.pi * (yy + xx) / 4), 0, 255)       # 4 px diagonal repeat
    anti = np.clip(base + 20 * np.cos(2 * np.pi * (yy - xx) / 4), 0, 255)
    to_rgb = lambda g: g.astype(np.uint8)[..., None].repeat(3, -1)
    s_plain, s_diag, s_anti = (tile_scores(to_rgb(g), 192, 32) for g in (base, diag, anti))
    assert s_plain["D1_ratio"] < 3 and s_plain["D2_ratio"] < 3, s_plain
    big = max(s_diag["D1_ratio"], s_diag["D2_ratio"])
    assert big > 50 and max(s_anti["D1_ratio"], s_anti["D2_ratio"]) > 50, (s_diag, s_anti)
    assert (s_diag["D1_ratio"] > 50) != (s_anti["D1_ratio"] > 50)                 # the two diagonals are distinct
    assert s_diag["D1_power"] + s_diag["D2_power"] > 100 * (s_plain["D1_power"] + s_plain["D2_power"])
    flat = np.full((h, w, 3), 90, np.uint8)
    assert all(np.isfinite(v) for v in tile_scores(flat, 160, 0).values())
    # Tiling and classification: side strips only, rows 160-415, ego tiles out, half-tile class rule.
    origins = tile_origins()
    assert len(origins) == 8 * 16 and all(160 <= y < 416 and (x < 256 or x >= 576) for y, x in origins)
    names = {0: "road", 1: "vegetation", 2: "car"}
    labels = np.zeros((h, w), np.int64)
    labels[160:192, 0:32] = 1                       # foliage tile
    labels[160:176, 32:64] = 1                      # only half foliage -> foliage (>= half)
    labels[160:172, 64:96] = 2                      # 12 of 32 rows car -> not a vehicle tile
    labels[192:224, 576:608] = 2                    # vehicle tile
    labels[224:256, 608:640] = 2                    # vehicle tile, but touches the ego mask below
    ego = np.zeros((h, w), bool)
    ego[250, 620] = True
    got = {(y, x): c for y, x, c, _ in classify(labels, names, ego, np.zeros((h, w), bool))}
    assert got == {(160, 0): "foliage", (160, 32): "foliage", (192, 576): "vehicle"}, got
    # Paired summary: equal weight per drive, sign and interval.
    base_rows = {(f"d{i}", "foliage"): {"m": 1.0 + .1 * i} for i in range(5)}
    arm_rows = {(f"d{i}", "foliage"): {"m": .5 + .1 * i + (.05 if i % 2 else -.05)} for i in range(5)}
    p = paired(base_rows, arm_rows, "m", "foliage")
    assert p["drives"] == 5 and abs(p["mean"] + .51) < 1e-9 and p["ci95"][1] < 0, p
    # Freeze ownership and publication: one writer per folder (the same Slurm job may resume), tiles.json never
    # overwritten.
    import tempfile
    saved_env = os.environ.get("SLURM_JOB_ID")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "freeze"
        os.environ["SLURM_JOB_ID"] = "111"
        claim_dir(out)
        try:
            claim_dir(out)                               # a second live process of the same job
            raise AssertionError("a second live process of the job claimed the folder")
        except SystemExit:
            pass
        HELD.pop().close()                               # the first process ends (requeue) ...
        claim_dir(out)                                   # ... and the same job may resume
        HELD.pop().close()
        os.environ["SLURM_JOB_ID"] = "222"
        try:
            claim_dir(out)
            raise AssertionError("a second writer claimed the folder")
        except SystemExit:
            pass
        os.environ.pop("SLURM_JOB_ID")
        try:
            claim_dir(out)
            raise AssertionError("a writer outside Slurm claimed an owned folder")
        except SystemExit:
            pass
        a1, a2 = out / "a.staged", out / "b.staged"
        a1.write_text("first")
        a2.write_text("second")
        publish_once(a1, out / "tiles.json")
        try:
            publish_once(a2, out / "tiles.json")
            raise AssertionError("tiles.json was overwritten")
        except FileExistsError:
            pass
        assert (out / "tiles.json").read_text() == "first" and not a1.exists() and a2.exists()
        # Post-lock refusal: the owning job comes back (requeue: lock file is its own, flock free) but a tile list is
        # already published -> refused after taking the lock, before any artifact is written.
        os.environ["SLURM_JOB_ID"] = "333"
        out2 = Path(tmp) / "freeze2"
        preflight(out2)
        HELD.pop().close()
        (out2 / "tiles.json").write_text("published")
        before = sorted(x.name for x in out2.iterdir())
        try:
            preflight(out2)
            raise AssertionError("a freeze proceeded over a published tile list")
        except SystemExit:
            pass
        while HELD:
            HELD.pop().close()
        assert sorted(x.name for x in out2.iterdir()) == before and (out2 / "tiles.json").read_text() == "published"
        # Fresh result folders: a second score of the same label is refused.
        write_new(Path(tmp) / "scores" / "x" / "score.json", {"a": 1})
        try:
            write_new(Path(tmp) / "scores" / "x" / "score.json", {"a": 2})
            raise AssertionError("a score was written twice")
        except FileExistsError:
            pass
    if saved_env is None:
        os.environ.pop("SLURM_JOB_ID", None)
    else:
        os.environ["SLURM_JOB_ID"] = saved_env
    # Record validation and drive coverage.
    tiles = [dict(drive="d1", tick=70, y=160, x=0, cls="foliage", cov=0.), dict(drive="d2", tick=71, y=192, x=576, cls="vehicle", cov=1.)]
    good = [dict(t, D1_power=1., D2_power=2., D1_ratio=1., D2_ratio=1.) for t in tiles]
    validate_records(good, tiles)
    for name, bad in (("missing", good[:1]), ("empty", []), ("order", good[::-1]),
                      ("moved", [good[0], dict(good[1], x=608)]), ("NaN", [good[0], dict(good[1], D1_ratio=float("nan"))]),
                      ("inf", [dict(good[0], D2_power=float("inf")), good[1]])):
        try:
            validate_records(bad, tiles)
            raise AssertionError(f"accepted {name}")
        except ValueError:
            pass
    check_tile_drives(tiles, ["d1", "d2"])
    try:
        check_tile_drives(tiles, ["d1", "d2", "d3"])                # a manifest drive with zero eligible tiles
        raise AssertionError("a drive without tiles passed")
    except SystemExit:
        pass
    check_ten([f"scene-{i:04d}" for i in range(10)])
    for bad in ([f"scene-{i:04d}" for i in range(8)], [f"scene-{i:04d}" for i in range(9)] + ["scene-0000"]):
        try:
            check_ten(bad)
            raise AssertionError(f"accepted {bad}")
        except SystemExit:
            pass
    print("SELFTEST PASS viewer tiles: 4 px diagonal bins separate, finite on flat tiles, side-strip tiling, class "
          "rule, ego exclusion, paired per-drive interval, exclusive freeze folder (other job, second live process; "
          "requeue allowed), post-lock refusal over a published tiles.json (nothing written), tiles.json never overwritten, "
          "fresh result folders, record validation (count, order, identity, finite), every manifest drive has tiles, ten "
          "distinct drives", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "score", "summary", "self-test"))
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--drives", nargs="*")
    p.add_argument("--label")
    p.add_argument("--ckpt")
    p.add_argument("--check-determinism", action="store_true")
    p.add_argument("--base", default="cont")
    p.add_argument("--arms", nargs="*", default=[])
    p.add_argument("--teacher", action="store_true")
    a = p.parse_args()
    {"freeze": freeze, "score": score, "summary": summary, "self-test": lambda _: self_test()}[a.action](a)


if __name__ == "__main__":
    main()
