"""Full-Wan viewer loss for the live distillation (pilot wanviewer01): the viewer's 4 px diagonal measure, computed on
the deployed streaming Wan decode of the student's final-step estimate, against the teacher's.

Pieces
  WanStream       the deployed streaming Wan decoder (live_cf.StreamVAE.decode: un-normalise with vae_stats,
                  post_quant_conv, causal decoder with a persistent feature cache, first chunk 1 frame then 4), with
                  advance() (no grad, the ONE history step per plane) and decode_grad() (gradient through the current
                  latent only, on a PRIVATE copy of the cache, so the history never advances twice).
  tile_features   the viewer scorer (live_viewer_tiles.tile_scores) in torch on float RGB: same luminance, Hann window,
                  bins (8, 8) / (8, 24) and 16-bin ring, |F|^2 / 32^2.
  wan_term        per scored plane: on the frozen training tiles of the graded drive at the plane's four ticks (vehicle
                  tiles, minus tiles touching trusted-photo pixels), equal-weight groups:
                    power  (log student power - log teacher power)^2 at D1 and D2,
                    excess relu(log student ratio - log teacher ratio)^2 (only excess peakiness costs),
                    ring   (log student ring power - log teacher ring power)^2 (noise added around the peak costs),
                    guard  the 64 px texture features (live_distill.texture_energy: 12 narrow + 12 broad weave shares,
                           band powers, edge energy) on the same Wan frames, covered / gap tile groups, our car and
                           trusted-photo pixels excluded (against blur and a move to another lattice);
                  foliage tiles are scored and logged, not trained on (vehicle is the primary class).
  freeze-train    the training tile manifest: each training bank item's teacher latent streamed through a freshly
                  reset Wan decoder, SegFormer labels on the ticks of every plane a band can score, the viewer's tile
                  geometry and class rule, ego tiles excluded on chase items; disjoint from the held-out drives;
                  exclusive folder, contact sheets, >= 12 tiles per class, manifest published last.
  probe           one disposable update with the real backbone and the restored Adam state of the init checkpoint,
                  a switched (donor) history, four scored planes forced to the deployed final step; measures time,
                  peak memory, tile counts, per-plane gradient norms of the Wan term and of the corrected tiny texture
                  loss (x 0.05), checks that gradients reach only VACE LoRA tensors and that every history advanced
                  once per plane; the coefficient = 0.05 * sum |g_tiny| / sum |g_wan| is frozen into pass.json, which
                  the arm requires (live_distill.py --wan-viewer-probe).

    live_wan_viewer.py freeze-train OUT
    live_wan_viewer.py probe OUT --manifest TRAIN_OUT/tiles.json --init CKPT
    live_wan_viewer.py self-test
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import live_viewer_tiles as V

EPS = 1e-2              # added to powers before the log (per-pixel luminance power, 0-255 scale)
MIN_OBS, MIN_LOCATIONS = 8, 2   # a plane's viewer groups need >= 8 vehicle tile observations at >= 2 (y, x) places
PROBE_MAX_SECONDS = 80.0
CALIBRATION_REF = .05   # the corrected tiny texture loss at weight 0.05 is the strength reference


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes(LD):
    """Every source the term, its calibration and the student rollout depend on (live_cf.code_hashes covers the control
    composition, packer and causal Wan modules)."""
    import live_viewer_tiles
    import mrv.wan_cond as wan_cond
    import taehv

    mods = {"live_wan_viewer.py": __file__, "live_viewer_tiles.py": live_viewer_tiles.__file__,
            "live_distill.py": LD.__file__, "live_drift.py": LD.D.__file__, "live_cft.py": LD.CFT.__file__,
            "live_roll.py": LD.R.__file__, "wan_cond.py": wan_cond.__file__, "taehv.py": taehv.__file__}
    return LD.CF.code_hashes() | {n: sha256(f) for n, f in mods.items()}


def cohort_sha(paths):
    """The ordered training cohort (chase then photo, in sampling order) and each item's bytes."""
    items = [(p.stem, sha256(p)) for key in ("chase", "photo") for p in paths[key]]
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def calibrated_coefficient(calib):
    """The MEDIAN over eligible planes of norm(grad 0.05 x tiny loss) / norm(grad combined Wan term); rows hold the
    already-weighted tiny norm, so 0.05 is applied once. Guard-only planes are not used. NaN without eligible rows."""
    ratios = [c["tiny"] / c["wan"] for c in calib if c.get("eligible") and c["wan"] > 0]
    return float(np.median(ratios)) if ratios else float("nan")


def eligible(vehicle):
    """A plane's vehicle tiles (after photo exclusion) drive the viewer groups only with >= MIN_OBS observations at
    >= MIN_LOCATIONS distinct (y, x) places; otherwise the plane gets the 64 px guard alone."""
    return len(vehicle) >= MIN_OBS and len({(y, x) for _, y, x in vehicle}) >= MIN_LOCATIONS


# ------------------------------------------------------------------------------------------------ decoder
class WanStream:
    """One streaming Wan decoder history (feature cache + chunk count) over a StreamVAE's model and statistics."""

    def __init__(self, vs):
        self.vs = vs
        self.reset()

    def reset(self):
        self.cache = [None] * self.vs.vae._cached_conv_counts["decoder"]
        self.n = 0
        self.advances = 0
        self.frames = []          # frames produced by each advance (1 for the first chunk, then 4)

    def _decode(self, z, cache, first):
        vs = self.vs
        x = vs.vae.post_quant_conv((z.float() * vs.std + vs.mean).to(vs.dtype))
        out = vs.vae.decoder(x, feat_cache=cache, feat_idx=[0], first_chunk=first)
        return out.clamp(-1, 1).float()[0].permute(1, 0, 2, 3)            # [F, 3, H, W] in [-1, 1]

    @torch.no_grad()
    def advance(self, z):
        """The one history step of a plane (deployed decode); returns its frames."""
        out = self._decode(z, self.cache, self.n == 0)
        self.n += 1
        self.advances += 1
        self.frames.append(int(out.shape[0]))
        return out

    def snapshot(self):
        return list(self.cache), self.n

    def decode_grad(self, z, snap):
        """Decode z from a snapshot with gradient; the snapshot and the history are left untouched."""
        cache, n = snap
        return self._decode(z, list(cache), n == 0)


# ------------------------------------------------------------------------------------------------ scorer
def _ring(a, b, device):
    return torch.from_numpy(np.roll(np.roll(V.RING, a, 0), b, 1)).to(device)


def tile_features(frames, tiles):
    """frames [F, 3, H, W] in [-1, 1] (float, may carry grad); tiles [(f, y, x)] -> {bin: (power, ring, ratio)} each
    [N]. Same arithmetic as live_viewer_tiles.tile_scores on the 0-255 RGB the viewer sees (without byte rounding)."""
    luma = torch.tensor(V.LUMA, device=frames.device)
    lum = ((frames + 1) * 127.5 * luma.view(1, 3, 1, 1)).sum(1)                 # [F, H, W]
    t = torch.stack([lum[f, y:y + V.TILE, x:x + V.TILE] for f, y, x in tiles])
    t = t - t.mean((-2, -1), keepdim=True)
    spec = torch.fft.fft2(t * torch.from_numpy(V.WIN).to(t.device))
    power = (spec.real.square() + spec.imag.square()) / V.TILE ** 2
    out = {}
    for name, (a, b) in V.BINS.items():
        p = power[:, a, b]
        ring = power[:, _ring(a, b, t.device)].mean(-1)
        out[name] = (p, ring, (p + 1e-6) / (ring + 1e-6))
    return out


def viewer_groups(student, teacher, tiles):
    """Per-plane MEAN comparison over the plane's vehicle tiles, each 4 px diagonal separately, squared AFTER the mean:
      power  (mean log student power - mean log teacher power)^2
      excess relu(mean student peak-to-ring ratio - mean teacher ratio)^2   (only extra peakiness costs)
      ring   (mean log student ring power - mean log teacher ring power)^2
    averaged over the two diagonals with equal weight. Invariant to permuting tiles within the plane."""
    s, t = tile_features(student, tiles), tile_features(teacher.detach(), tiles)
    power = excess = ring = 0
    for b in V.BINS:
        (ps, rs, qs), (pt, rt, qt) = s[b], t[b]
        power = power + ((ps + EPS).log().mean() - (pt + EPS).log().mean()).square()
        excess = excess + F.relu(qs.mean() - qt.mean()).square()
        ring = ring + ((rs + EPS).log().mean() - (rt + EPS).log().mean()).square()
    n = len(V.BINS)
    return power / n, excess / n, ring / n


def guard(LD, student, teacher, excluded, covered):
    """The 64 px texture features on the Wan frames ([-1, 1] -> [0, 1]), as live_distill.texture_loss reduces them."""
    s = LD.texture_energy((student + 1) / 2)
    with torch.no_grad():
        t = LD.texture_energy((teacher + 1) / 2)
        groups = LD.texture_groups(excluded, covered)
    err = (s - t).square().mean(-1)
    parts = [err[g].mean() for g in groups if g.any()]
    return sum(parts) if parts else err.sum() * 0


def plane_tiles(index, item, ticks, photo_pixels=None):
    """Frozen tiles of a bank item at a plane's ticks -> ([(f, y, x)] vehicle, [(f, y, x)] foliage); a tile touching a
    trusted-photo pixel OF ITS OWN TICK (photo_pixels [F, H, W] bool, per-pixel trust) is dropped."""
    out = {"vehicle": [], "foliage": []}
    for f, tick in enumerate(ticks):
        for y, x, cls in index.get(item, {}).get(int(tick), []):
            if photo_pixels is not None and photo_pixels[f, y:y + V.TILE, x:x + V.TILE].any():
                continue
            out[cls].append((f, y, x))
    return out["vehicle"], out["foliage"]


def wan_term(LD, x0, wan):
    """The combined, unscaled Wan viewer term for one scored plane, its vehicle-only part (power + excess + ring, None
    without vehicle tiles) and logs. wan: dict(stream, snap, tframes, item, ticks, index, excluded [4, H, W],
    covered [4, H, W], photo_pixels [4, H, W] or None, dtype). x0 is rounded to the model dtype first, exactly as
    deployment rounds its final clean latent before the Wan un-normalisation (the cast passes the gradient)."""
    frames = wan["stream"].decode_grad(x0.to(wan["dtype"]), wan["snap"])
    wan["frames_out"] = frames.detach()
    if frames.shape[0] != 4:
        raise ValueError(f"a scored plane must decode to four frames, got {frames.shape[0]}")
    vehicle, foliage = plane_tiles(wan["index"], wan["item"], wan["ticks"], wan["photo_pixels"])
    g = guard(LD, frames, wan["tframes"], wan["excluded"], wan["covered"])
    ok = eligible(vehicle)
    logs = dict(item=wan["item"], vehicle_tiles=len(vehicle), vehicle_locations=len({(y, x) for _, y, x in vehicle}),
                foliage_tiles=len(foliage), guard=g.detach().item(), eligible=ok)
    total, vehicle_part = g, None
    if ok:
        power, excess, ring = viewer_groups(frames, wan["tframes"], vehicle)
        vehicle_part = power + excess + ring
        total = total + vehicle_part
        logs |= dict(power=power.detach().item(), excess=excess.detach().item(), ring=ring.detach().item())
    if foliage:
        with torch.no_grad():
            fp, fx, fr = viewer_groups(frames.detach(), wan["tframes"], foliage)
        logs |= dict(foliage_power=fp.item(), foliage_excess=fx.item(), foliage_ring=fr.item())
    if not torch.isfinite(total):
        raise RuntimeError(f"non-finite Wan viewer term: {logs}")
    return total, vehicle_part, logs


def graded_item(names, has_prefix, k, switch):
    """The bank item whose teacher (and frozen tile labels) a plane is graded against: the donor before the switch."""
    return names[1] if has_prefix and k < switch else names[0]


def load_index(manifest):
    data = json.loads(Path(manifest).read_text())
    index = {}
    for t in data["tiles"]:
        index.setdefault(t["item"], {}).setdefault(int(t["tick"]), []).append((t["y"], t["x"], t["cls"]))
    return data, index


def load_pass(path, expect):
    """The probe's pass record; refuses a failed probe or any binding that differs from `expect` (dict of code,
    manifest_sha256, init_sha256, cohort_sha256, tae_sha256)."""
    info = json.loads(Path(path).read_text())
    if info.get("passed") is not True:
        raise SystemExit(f"{path}: the probe did not pass")
    for key, value in expect.items():
        if info.get(key) != value:
            raise SystemExit(f"{path}: {key} differs from the probe's")
    coef = info.get("coefficient")
    if not (isinstance(coef, float) and np.isfinite(coef) and coef > 0):
        raise SystemExit(f"{path}: invalid coefficient {coef!r}")
    again = calibrated_coefficient(info["calibration"])
    if not abs(again - coef) <= 1e-12 * max(1.0, coef):            # NaN-safe: a NaN recompute fails
        raise SystemExit(f"{path}: the coefficient does not recompute from the recorded gradient norms ({again!r})")
    timed = info.get("timed_updates") or []
    if len(timed) != 3 or not all(t["seconds"] <= PROBE_MAX_SECONDS and t["allocator_headroom_gib"] >= 1.0 for t in timed):
        raise SystemExit(f"{path}: needs three timed plain updates within {PROBE_MAX_SECONDS} s and 1 GiB headroom")
    return info


def plane_counts(index, item, ticks):
    """(vehicle observations, distinct vehicle locations) of a bank item at a plane's ticks, from the frozen manifest."""
    obs = [(y, x) for t in ticks for y, x, cls in index.get(item, {}).get(int(t), []) if cls == "vehicle"]
    return len(obs), len(set(obs))


def choose_planes(index, items, bands, ticks_of, drives=4, per_drive=2):
    """From the training counts alone: the first `drives` items (cohort order) with eligible planes in at least
    `per_drive` bands -> [(item, scoring)], one plane per band; eligible planes first, the other bands prefer a sparse
    (guard-only) plane so the fallback is exercised."""
    out = []
    for item in items:
        good, sparse = {}, {}
        for b, (lo, hi) in enumerate(bands):
            for k in range(lo, hi + 1):
                n, locs = plane_counts(index, item, ticks_of(k))
                (good if n >= MIN_OBS and locs >= MIN_LOCATIONS else sparse).setdefault(b, k)
        if len(good) >= per_drive:
            chosen = sorted(good)[:per_drive]
            scoring = [good[b] if b in chosen else sparse.get(b, good.get(b)) for b in range(len(bands))]
            out.append((item, scoring))
        if len(out) == drives:
            return out
    raise SystemExit(f"fewer than {drives} training drives with {per_drive} eligible planes")


def choose_switch(index, items, bands, ticks_of, switch=18):
    """A (target, donor) pair with eligible vehicle planes on both sides of the switch: donor planes in the first two
    bands (before the switch), target planes at the switch plane and in the last band -> (target, donor, scoring)."""
    ok = lambda item, k: (lambda n, l: n >= MIN_OBS and l >= MIN_LOCATIONS)(*plane_counts(index, item, ticks_of(k)))
    for target in items:
        late = [k for k in range(bands[3][0], bands[3][1] + 1) if ok(target, k)]
        if not ok(target, switch) or not late:
            continue
        for donor in items:
            if donor == target:
                continue
            first = [k for k in range(bands[0][0], bands[0][1] + 1) if ok(donor, k)]
            second = [k for k in range(bands[1][0], bands[1][1] + 1) if ok(donor, k)]
            if first and second:
                return target, donor, [first[0], second[0], switch, late[0]]
    raise SystemExit("no target/donor pair with eligible planes on both sides of the switch")


def reserved_scenes():
    """Every drive reserved from training: the temporal dev / decision / final lists, the earlier evaluation drives,
    the held-out candidates and the staged held-out chase exports."""
    import live_distill2_common as C2

    lists = json.loads(C2.TEMPORAL.read_text())
    return (set(lists["dev"]) | set(lists["decision"]) | set(lists["final"]) | set(C2.EVAL_DRIVES)
            | set(C2.heldout_candidates()) | {p.stem for p in C2.HELD_CHASE.glob("scene-*.npz")})


def check_disjoint(train_scenes, heldout_scenes):
    both = sorted(set(train_scenes) & set(heldout_scenes))
    if both:
        raise SystemExit(f"training tiles on held-out drives: {both}")


def scored_planes():
    import live_roll as R
    return sorted({k for lo, hi in R.BANDS for k in range(lo, hi + 1)})


# ------------------------------------------------------------------------------------------------ freeze-train
def freeze_train(a):
    import signal

    import live_distill as LD
    import live_distill2_common as C2

    D, CF, L, E = LD.D, LD.CF, LD.L, LD.E
    signal.signal(signal.SIGUSR1, L.request_stop)
    V.preflight(a.out)
    data = Path("runs/realook/live_distill2/832x480")
    LD.BANK, LD.CHASE, LD.AUDIT = data / "bank", data / "chase", data / "data_audit.json"
    LD.OPTS.update(max_chase=128)
    paths = LD.bank_paths()
    items = [p for p in paths["chase"]] + list(paths["photo"])[:64]
    scenes = {p.stem.split("-", 1)[1] for p in items}
    heldout = reserved_scenes()
    check_disjoint(scenes, heldout)                    # before anything is decoded
    sprite = E.load_sprite()
    ego = sprite["alpha"] > 0
    live = D.build_live(a.out / "live")
    stream = WanStream(live.vs)
    planes = scored_planes()
    from PIL import Image
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    proc = SegformerImageProcessor.from_pretrained(V.SEGMENTER)
    model = SegformerForSemanticSegmentation.from_pretrained(V.SEGMENTER).to(live.device).eval()
    names = {int(k): v.lower() for k, v in model.config.id2label.items()}
    tiles = []
    no_ego = np.zeros_like(ego)
    done_dir = a.out / "items"                        # per-item progress: a requeued freeze resumes, never restarts
    done_dir.mkdir(exist_ok=True)
    for p in items:
        item_sha = sha256(p)
        done = done_dir / f"{p.stem}.json"
        if done.is_file():
            saved = json.loads(done.read_text())
            if saved["sha256"] != item_sha:
                raise SystemExit(f"{p.stem} changed since it was labelled")
            tiles += saved["tiles"]
            continue
        start_tiles = len(tiles)
        z = torch.load(p, map_location="cpu", weights_only=True)["z"]
        stream.reset()
        frames = [stream.advance(z[:, :, k:k + 1].to(live.device, live.dtype)) for k in range(z.shape[2])]
        if stream.advances != z.shape[2]:
            raise RuntimeError("the decoder history did not advance once per plane")
        if stream.frames != [1] + [4] * (z.shape[2] - 1):
            raise RuntimeError(f"unexpected streaming frame counts {stream.frames}")
        chase = p.stem.startswith("chase-")
        for k in planes:
            for f, tick in enumerate(CF.chunk_ticks(k)):
                rgb = CF.to_uint8(frames[k][f][None].permute(1, 0, 2, 3)[None])[0]
                img = Image.fromarray(rgb).resize((1024, 512), Image.BICUBIC)
                with torch.no_grad():
                    logits = model(**proc(images=img, return_tensors="pt").to(live.device)).logits
                    labels = F.interpolate(logits, size=rgb.shape[:2], mode="bilinear").argmax(1)[0].cpu().numpy()
                for y, x, cls, _ in V.classify(labels, names, ego if chase else no_ego, np.zeros(rgb.shape[:2], bool)):
                    tiles.append(dict(item=p.stem, drive=p.stem, tick=int(tick), y=y, x=x, cls=cls, cov=0.0))
        LD.L.atomic_json(dict(sha256=item_sha, tiles=tiles[start_tiles:]), done)
        if L.STOP:
            raise SystemExit(75)
    counts = {c: sum(t["cls"] == c for t in tiles) for c in ("foliage", "vehicle")}
    if min(counts.values()) < 12:
        raise SystemExit(f"too few training tiles to inspect (need 12 per class): {counts}")
    staged = a.out / f"tiles.json.{os.getpid()}.staged"
    staged.write_text(json.dumps(dict(tiles=tiles, items=[p.stem for p in items], scenes=sorted(scenes),
                                      heldout_excluded=sorted(heldout), planes=planes, counts=counts,
                                      bank={p.stem: sha256(p) for p in items}, segmenter=V.SEGMENTER,
                                      rule=dict(tile=V.TILE, rows=V.ROWS, side=V.SIDE, foliage=V.FOLIAGE,
                                                vehicle=V.VEHICLE)), indent=2) + "\n")
    # Contact sheets: 12 seeded random tiles per class; only their items are decoded again (frames are not kept).
    rng = np.random.default_rng(0)
    picks = {cls: [t for t in tiles if t["cls"] == cls] for cls in ("foliage", "vehicle")}
    picks = {cls: [ts[i] for i in rng.choice(len(ts), 12, replace=False)] for cls, ts in picks.items()}
    sheet_frames = {}
    by_stem = {p.stem: p for p in items}
    for stem in sorted({t["item"] for ts in picks.values() for t in ts}):
        z = torch.load(by_stem[stem], map_location="cpu", weights_only=True)["z"]
        stream.reset()
        frames = [stream.advance(z[:, :, k:k + 1].to(live.device, live.dtype)) for k in range(z.shape[2])]
        for t in (t for ts in picks.values() for t in ts if t["item"] == stem):
            k = (t["tick"] + 3) // 4
            f = list(CF.chunk_ticks(k)).index(t["tick"])
            sheet_frames.setdefault(stem, {})[t["tick"]] = CF.to_uint8(frames[k][f][None].permute(1, 0, 2, 3)[None])[0]
    for cls in ("foliage", "vehicle"):
        V.contact_sheet(a.out / f"contact-{cls}.png", sheet_frames, picks[cls], cls)
    V.publish_once(staged, a.out / "tiles.json")
    print("FROZEN_TRAIN", json.dumps(dict(tiles=len(tiles), counts=counts, items=len(items),
                                          sha256=sha256(a.out / "tiles.json"))), flush=True)


# ------------------------------------------------------------------------------------------------ probe
class FinalStep:
    @staticmethod
    def choice(seq):
        return seq[-1]


def probe(a):
    """(1) Instrumented calibration: four preselected drives (no donor), every plane on the final step, per-plane
    gradient norms; the coefficient is the median ratio over eligible planes. (2) Instrumented correctness: one switched
    trajectory with eligible vehicle planes on both sides of the switch (replays, cache integrity, provenance, history
    counts). (3) Plain timing: main@150 and its Adam state restored again into a disposable run, then one warm-up and
    three timed updates through the arm's own live_distill.run_update with the frozen coefficient and no calibration,
    replays or cache copies; CUDA-synchronised around each full update."""
    import copy
    import signal

    import live_distill as LD

    R, CF, CFT, L = LD.R, LD.CF, LD.CFT, LD.L
    signal.signal(signal.SIGUSR1, L.request_stop)
    a.out.mkdir(parents=True, exist_ok=False)
    data = Path("runs/realook/live_distill2/832x480")
    LD.BANK, LD.CHASE, LD.AUDIT = data / "bank", data / "chase", data / "data_audit.json"
    LD.OPTS.update(shadow_weight=1.0, shadow_px=16, shadow_down=48, fine_pool=2, fine_weight=.5, fine_edge_gain=1.0,
                   onpolicy=True, max_chase=128, min_chase=128, min_photo=64, texture_weight=0.0,
                   wan_viewer_probe="(probe)")
    manifest, index = load_index(a.manifest)
    manifest_sha = sha256(a.manifest)
    paths = LD.bank_paths()
    stale = [p.stem for v in paths.values() for p in v if manifest["bank"].get(p.stem) != sha256(p)]
    if stale:
        raise SystemExit(f"bank items missing from or changed since the tile manifest: {stale[:5]}")
    check_disjoint({p.stem.split("-", 1)[1] for v in paths.values() for p in v}, reserved_scenes())
    by_stem = {p.stem: p for v in paths.values() for p in v}
    chase = [p.stem for p in paths["chase"]]
    ticks_of = lambda k: list(CF.chunk_ticks(k))
    calibration_plan = choose_planes(index, chase, R.BANDS, ticks_of)
    target, donor, switch_scoring = choose_switch(index, chase, R.BANDS, ticks_of)
    student, sha = CFT.build(a.out / "student", CF.WH, trainable=True)
    warm = torch.load(a.init, map_location="cpu", weights_only=True)
    if any(warm["identity"].get(k) != v for k, v in CFT.provenance(student, sha).items()):
        raise ValueError("init checkpoint provenance differs")
    warm_lora, warm_optimizer = warm["lora"], copy.deepcopy(warm["optimizer"])
    del warm
    CFT.restore_lora(student.model, warm_lora)
    student.model.train()
    student.model.enable_gradient_checkpointing()
    student.packer.precompute_zero(R.PLANES)
    params = {n: q for n, q in student.model.named_parameters() if q.requires_grad}
    assert params and all(n.startswith("vace_blocks.") and ".lora_" in n for n in params)
    for q in student.vs.vae.parameters():
        q.requires_grad_(False)
    LD.setup_sharp(student.device)                          # same ego mask setup as the arm
    import taehv
    if L.sha256_file(Path(LD.TAE[0])) != LD.TAE[2]:
        raise ValueError(f"{LD.TAE[0]}: sha256 mismatch")
    LD.SHARP["tae"] = taehv.TAEHV(checkpoint_path=LD.TAE[0], arch_name=LD.TAE[1]).to(student.device, torch.bfloat16).eval()
    LD.SHARP["tae"].requires_grad_(False)
    band = torch.from_numpy(LD.shadow_band(LD.E.load_sprite(), 16, 48))[None, None, None].to(student.device)
    rows, _ = LD.audited()
    reference = torch.load(paths["chase"][0], map_location="cpu", weights_only=True)["identity"]
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    lora_only = lambda: not [n for n, q in student.model.named_parameters() if q.grad is not None and n not in params] \
        and not [n for n, q in student.vs.vae.named_parameters() if q.grad is not None]

    # (1) + (2) instrumented runs
    calib = []
    LD.SHARP["wan"] = dict(coef=1.0, index=index, calibrate=calib, params=list(params.values()))
    instrumented = []

    def instrumented_run(item, scoring, donor_item=None, switch=None):
        case = LD.case_data(by_stem[item], rows, reference)
        prefix = None if donor_item is None else LD.case_data(by_stem[donor_item], rows, reference)
        for q in params.values():
            q.grad = None
        torch.cuda.synchronize()
        start = perf_counter()
        LD.trajectory(student, case, prefix, switch, scoring, 0, FinalStep(), torch.Generator().manual_seed(0),
                      band=band, names=(item, donor_item))
        torch.cuda.synchronize()
        history = dict(LD.SHARP["wan"]["last_streams"])
        instrumented.append(dict(item=item, donor=donor_item, scoring=scoring, seconds=perf_counter() - start,
                                 history=history))
        student.reset()
        return history

    for item, scoring in calibration_plan:
        instrumented_run(item, scoring)
    n_cal = len(calib)                       # the coefficient comes from the preselected calibration planes only
    first_evidence = len(LD.SHARP["wan"].get("evidence", []))
    history_counts = instrumented_run(target, switch_scoring, donor, 18)
    switch_evidence = LD.SHARP["wan"]["evidence"][first_evidence:]
    evidence = LD.SHARP["wan"]["evidence"]
    pre_clip = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True).item()
    gradients_lora_only = lora_only()
    for q in params.values():
        q.grad = None
    calibration, correctness = calib[:n_cal], calib[n_cal:]
    coef = calibrated_coefficient(calibration)

    # (3) plain timing in a disposable run restored from main@150 and its Adam state. The timed window is the arm's
    # whole per-update path: run_update (case loads, rollout, four backwards, clipping, Adam, reset), a CUDA sync,
    # then log_update (flushed DISTILL_UPDATE line + atomic rewrite of the updates log). The log is pre-filled to the
    # arm's largest size (50 entries at update 200) so the timed rewrite is at least as large as the arm's last one.
    # Periodic checkpoint I/O (every 5 updates and at milestones) is timed separately.
    CFT.restore_lora(student.model, warm_lora)
    optimizer = torch.optim.AdamW(params.values(), lr=CFT.LR)
    optimizer.load_state_dict(copy.deepcopy(warm_optimizer))
    restored_adam = bool(optimizer.state)
    LD.SHARP["wan"] = dict(coef=coef if np.isfinite(coef) else 1.0, index=index)   # no calibration, replays or copies
    log, history, cohorts = a.out / "timed_updates.json", [], paths
    timed = []
    for i in range(4):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = perf_counter()
        entry = LD.run_update(student, params, rows, reference, band, 151 + i, by_stem[target], by_stem[donor], 18,
                              switch_scoring, 0, FinalStep(), torch.Generator().manual_seed(0), optimizer)
        torch.cuda.synchronize()
        if i == 0:
            history = [json.loads(json.dumps(entry, default=str))] * 49
        LD.log_update(entry, history, log, cohorts)
        seconds = perf_counter() - start
        peak = torch.cuda.max_memory_reserved() / 2**30
        timed.append(dict(warmup=i == 0, seconds=seconds, peak_reserved_gib=peak,
                          peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                          allocator_headroom_gib=total - peak, pre_clip_norm=entry["grad"], log_entries=len(history),
                          planes=[dict(plane=l["plane"], t=l["t"], item=(l.get("wan") or {}).get("item"),
                                       wan=l.get("wan")) for l in entry["losses"]]))
    from train_vace_sim import save_checkpoint
    torch.cuda.synchronize()
    start = perf_counter()
    save_checkpoint(a.out / "disposable-checkpoint.pt", params, optimizer, 154, dict(probe=True), random.Random(0),
                    torch.Generator().manual_seed(0))
    checkpoint_seconds = perf_counter() - start
    (a.out / "disposable-checkpoint.pt").unlink()
    timed_updates = [t for t in timed if not t["warmup"]]
    finite_pos = lambda v: v is not None and np.isfinite(v) and v > 0
    eligible_rows = [c for c in calibration if c["eligible"]]
    per_drive = {}
    for c in eligible_rows:
        per_drive[c["item"]] = per_drive.get(c["item"], 0) + 1
    checks = dict(
        restored_adam_state=restored_adam,
        calibration_8_planes_4_drives_2_each=len(eligible_rows) >= 8 and len(per_drive) >= 4
        and all(v >= 2 for v in per_drive.values()),
        eligible_rows_finite_positive=all(finite_pos(c["wan"]) and finite_pos(c["tiny"]) and finite_pos(c["vehicle"])
                                          for c in eligible_rows),
        guard_only_rows_use_guard_alone=all(c["vehicle"] is None and abs(c["term"] - c["guard"]) <= 1e-6 * max(1, c["guard"])
                                            for c in calib if not c["eligible"]),
        coefficient_median_recomputes=finite_pos(coef) and abs(calibrated_coefficient(calibration) - coef) <= 1e-12 * max(1, coef),
        switch_eligible_both_sides=[c["eligible"] for c in correctness] == [True] * 4
        and all(finite_pos(c["vehicle"]) for c in correctness),
        advances_25_25=history_counts["student"] == R.PLANES and history_counts["teacher"] == R.PLANES,
        donor_advances_to_switch=history_counts["donor"] == 18,
        frame_counts_1_then_4=history_counts["student_frames"] == [1] + [4] * (R.PLANES - 1)
        and history_counts["teacher_frames"] == [1] + [4] * (R.PLANES - 1),
        private_replay_identical=all(e["replay_identical"] and e["replay_equals_deployed"] for e in evidence),
        persistent_cache_unchanged_through_backward=all(e["cache_unchanged_through_backward"] for e in evidence),
        teacher_label_provenance=all(e["graded"] == e["teacher_source"] for e in evidence)
        and [e["graded"] for e in switch_evidence] == [donor, donor, target, target],
        trained_vs_deployed_rgb_le_2_levels=all(e["trained_vs_deployed_mean_levels"] <= 2.0 for e in evidence),
        pre_clip_update_norm=finite_pos(pre_clip),
        zero_gradients_outside_vace_lora=gradients_lora_only and lora_only(),
        three_timed_updates_le_80s=len(timed_updates) == 3 and all(t["seconds"] <= PROBE_MAX_SECONDS for t in timed_updates),
        three_timed_updates_allocator_headroom_ge_1gib=all(t["allocator_headroom_gib"] >= 1.0 for t in timed_updates),
        timed_pre_clip_finite_positive=all(finite_pos(t["pre_clip_norm"]) for t in timed))
    passed = all(checks.values())
    record = dict(passed=passed, checks=checks, coefficient=coef, calibration=calibration, correctness_rows=correctness,
                  calibration_plan=calibration_plan, switch=dict(target=target, donor=donor, at=18, scoring=switch_scoring),
                  evidence=evidence, history=history_counts, instrumented=instrumented, timed_updates=timed_updates,
                  checkpoint_save_seconds=checkpoint_seconds,
                  warmup=timed[0], gpu=torch.cuda.get_device_name(0), gpu_total_gib=total, pre_clip_update_norm=pre_clip,
                  manifest=str(a.manifest), manifest_sha256=manifest_sha, init=str(a.init), init_sha256=sha256(a.init),
                  cohort_sha256=cohort_sha(paths), tae_sha256=LD.TAE[2], code=code_hashes(LD),
                  rule=dict(min_obs=MIN_OBS, min_locations=MIN_LOCATIONS, max_seconds=PROBE_MAX_SECONDS,
                            calibration_ref=CALIBRATION_REF))
    with open(a.out / ("pass.json" if passed else "fail.json"), "x") as f:
        json.dump(record, f, indent=2)
    print("WAN_PROBE", json.dumps(dict(passed=passed, checks=checks, coefficient=coef, gpu=record["gpu"],
                                       timed=[round(t["seconds"], 2) for t in timed],
                                       instrumented=[round(r["seconds"], 2) for r in instrumented])), flush=True)
    if not passed:
        raise SystemExit("probe failed: " + ", ".join(k for k, v in checks.items() if not v))


# ------------------------------------------------------------------------------------------------ self-test
class _FakeVAE(torch.nn.Module):
    """Wan-VAE-shaped stand-in: post_quant_conv, a causal 'decoder' whose cache entry is the previous plane's input
    (assigned, never modified in place, like diffusers' feat_cache), 8x upsampling, 1 frame first then 4."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.post_quant_conv = torch.nn.Conv3d(16, 16, 1)
        self.mix = torch.nn.Conv2d(32, 3, 1)
        self._cached_conv_counts = {"decoder": 1}

        class Cfg:
            z_dim = 16
            latents_mean = [.1] * 16
            latents_std = [2.0] * 16
            patch_size = None
        self.config = Cfg()

    def decoder(self, x, feat_cache, feat_idx, first_chunk):
        prev = feat_cache[0] if feat_cache[0] is not None else torch.zeros_like(x)
        feat_cache[0] = x[:, :, -1:].clone()
        y = self.mix(torch.cat((x[:, :, 0], prev[:, :, 0]), 1))
        y = F.interpolate(y, scale_factor=8, mode="nearest")[:, :, None]
        frames = 1 if first_chunk else 4
        return torch.tanh(torch.cat([y * (1 + .1 * i) for i in range(frames)], 2))


def self_test():
    import types
    rng = np.random.default_rng(0)
    vae = _FakeVAE().requires_grad_(False)
    vs = types.SimpleNamespace(vae=vae, dtype=torch.float32, mean=torch.full((1, 16, 1, 1, 1), .1),
                               std=torch.full((1, 16, 1, 1, 1), 2.0))
    zs = [torch.randn(1, 16, 1, 60, 104, generator=torch.Generator().manual_seed(i)) for i in range(3)]
    # 1. Deployed path parity (live_cf.StreamVAE.decode's arithmetic) and first-chunk behaviour.
    ref = WanStream(vs)
    f0 = ref.advance(zs[0])
    f1 = ref.advance(zs[1])
    assert f0.shape[0] == 1 and f1.shape[0] == 4 and ref.n == 2 and ref.advances == 2
    manual_cache = [None]
    out0 = vae.decoder(vae.post_quant_conv(zs[0] * 2.0 + .1), feat_cache=manual_cache, feat_idx=[0], first_chunk=True)
    out1 = vae.decoder(vae.post_quant_conv(zs[1] * 2.0 + .1), feat_cache=manual_cache, feat_idx=[0], first_chunk=False)
    assert torch.equal(out1.clamp(-1, 1)[0].permute(1, 0, 2, 3), f1)
    # 2. Private snapshots: a gradient decode equals the deployed decode from the same state and never advances the
    #    history; the history's own advance happens exactly once per plane.
    s = WanStream(vs)
    s.advance(zs[0])
    snap = s.snapshot()
    before = list(s.cache)
    x = zs[1].clone().requires_grad_(True)
    g1 = s.decode_grad(x, snap)
    g1b = s.decode_grad(x, snap)                     # replay: same snapshot, same output
    assert torch.equal(g1, g1b) and s.n == 1 and s.advances == 1 and all(a is b for a, b in zip(s.cache, before))
    assert torch.allclose(g1, s.advance(zs[1])) and s.n == 2 and s.advances == 2
    g1.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert all(c is None or not c.requires_grad for c in s.cache)          # history carries no graph
    # 3. Scorer parity: the torch features equal live_viewer_tiles.tile_scores on the identical float RGB.
    frames = torch.rand(4, 3, 480, 832, generator=torch.Generator().manual_seed(5)) * 2 - 1
    rgb255 = ((frames + 1) * 127.5).permute(0, 2, 3, 1).numpy()
    tiles = [(0, 160, 0), (2, 192, 576), (3, 384, 800)]
    feats = tile_features(frames.double().float(), tiles)
    for i, (f, y, x0) in enumerate(tiles):
        ref_s = V.tile_scores(rgb255[f], y, x0)
        for b in V.BINS:
            assert abs(feats[b][0][i].item() - ref_s[f"{b}_power"]) <= 1e-3 * max(1, ref_s[f"{b}_power"]), (b, i)
            assert abs(feats[b][2][i].item() - ref_s[f"{b}_ratio"]) <= 1e-3 * max(1, ref_s[f"{b}_ratio"]), (b, i)
    # 4. The loss: zero at the teacher, excess-only on the ratio, ring noise costs, gradients flow, empty masks.
    teacher = torch.rand(4, 3, 480, 832, generator=torch.Generator().manual_seed(6)) * 2 - 1
    vt = [(0, 160, 0), (1, 192, 32), (3, 224, 576)]
    p0, x0e, r0 = viewer_groups(teacher, teacher, vt)
    assert p0.item() == 0 and x0e.item() == 0 and r0.item() == 0
    yy, xx = torch.meshgrid(torch.arange(480.), torch.arange(832.), indexing="ij")
    weave = teacher + .15 * torch.cos(2 * torch.pi * (yy + xx) / 4) + .15 * torch.cos(2 * torch.pi * (yy - xx) / 4)
    _, more, _ = viewer_groups(weave.clamp(-1, 1), teacher, vt)
    assert more.item() > 0                                       # more peaked than the teacher (both diagonals) costs
    noisy = (teacher + .3 * torch.randn(teacher.shape, generator=torch.Generator().manual_seed(7))).clamp(-1, 1)
    _, _, ring_noise = viewer_groups(noisy, teacher, vt)
    assert ring_noise.item() > 0
    xs = teacher.clone().requires_grad_(True)
    sum(viewer_groups(xs + .05 * torch.cos(2 * torch.pi * (yy + xx) / 4), teacher, vt)).backward()
    assert xs.grad.abs().sum() > 0
    _, ex_less, _ = viewer_groups(teacher, weave.clamp(-1, 1), vt)  # student LESS peaked than its teacher at both
    assert ex_less.item() == 0                                   # diagonals: no excess, no cost (one-sided)
    index = {"chase-scene-0001": {65: [(160, 0, "vehicle"), (192, 576, "foliage")], 66: [(224, 32, "vehicle")]}}
    v, fo = plane_tiles(index, "chase-scene-0001", [65, 66, 67, 68])
    assert v == [(0, 160, 0), (1, 224, 32)] and fo == [(0, 192, 576)]
    photo = np.zeros((4, 480, 832), bool)
    photo[0, 170, 10] = True                       # one trusted pixel at tick 65 inside the (160, 0) tile
    v, fo = plane_tiles(index, "chase-scene-0001", [65, 66, 67, 68], photo)
    assert v == [(1, 224, 32)]
    photo = np.zeros((4, 480, 832), bool)
    photo[1, 170, 10] = True                       # the same pixel trusted only at tick 66: the tick-65 tile stays
    v, fo = plane_tiles(index, "chase-scene-0001", [65, 66, 67, 68], photo)
    assert v == [(0, 160, 0), (1, 224, 32)]
    assert plane_tiles(index, "chase-scene-0002", [65, 66, 67, 68]) == ([], [])
    # 5. Switched history: planes before the switch are graded against (and labelled from) the donor.
    assert [graded_item(("t", "d"), True, k, 18) for k in (4, 12, 17, 18, 24)] == ["d", "d", "d", "t", "t"]
    assert graded_item(("t", None), False, 4, None) == "t"
    # 6. The term consumes no random draws (a resumed run takes identical continuation draws).
    import random
    py, th = random.getstate(), torch.get_rng_state()
    wan = dict(stream=WanStream(vs), snap=None, tframes=None, item="chase-scene-0001", ticks=[65, 66, 67, 68], index=index,
               excluded=torch.zeros(4, 480, 832), covered=torch.ones(4, 480, 832), photo_pixels=None,
               dtype=torch.float32)
    wan["stream"].advance(zs[0])
    wan["snap"] = wan["stream"].snapshot()
    wan["tframes"] = wan["stream"].advance(zs[1])
    import live_distill as LD_stub
    term, vehicle_part, logs = wan_term(LD_stub, zs[1].clone().requires_grad_(True), wan)
    assert torch.isfinite(term) and random.getstate() == py and torch.equal(torch.get_rng_state(), th)
    # Two vehicle observations are below the per-plane threshold: guard alone (the sparse fallback).
    assert logs["vehicle_tiles"] == 2 and not logs["eligible"] and vehicle_part is None and term.item() == logs["guard"]
    assert term.item() < 1e-6                     # student decoded from the teacher's own state and latent
    # Eight observations at two places: eligible, the viewer groups are added.
    rich = {"chase-scene-0003": {t: [(160, 0, "vehicle"), (192, 576, "vehicle")] for t in (65, 66, 67, 68)}}
    wan |= dict(index=rich, item="chase-scene-0003")
    term2, part2, logs2 = wan_term(LD_stub, zs[1].clone().requires_grad_(True), wan)
    assert logs2["eligible"] and part2 is not None and logs2["vehicle_tiles"] == 8 and logs2["vehicle_locations"] == 2
    # 9. Eligibility counts observations and places AFTER the photo exclusion.
    assert eligible([(f, 160, 0) for f in range(4)] + [(f, 192, 576) for f in range(4)])
    assert not eligible([(f, 160, 0) for f in range(4)] + [(f, 192, 576) for f in range(3)])          # 7 observations
    assert not eligible([(f, 160, 0) for f in range(4)] * 2)                                            # one place
    photo = np.zeros((4, 480, 832), bool)
    photo[2, 200, 580] = True                    # trusts one pixel of the (192, 576) tile at tick 67 only
    v, _ = plane_tiles(rich, "chase-scene-0003", [65, 66, 67, 68], photo)
    assert len(v) == 7 and not eligible(v)
    assert plane_counts(rich, "chase-scene-0003", [65, 66, 67, 68]) == (8, 2)
    # 10. Per-plane means: permuting tile contents within a plane costs nothing when the distributions agree.
    tframes = torch.rand(4, 3, 480, 832, generator=torch.Generator().manual_seed(9)) * 2 - 1
    tl = [(0, 160, 0), (1, 192, 32), (2, 224, 576), (3, 256, 608)]
    sframes = tframes.clone()
    for (fa, ya, xa), (fb, yb, xb) in ((tl[0], tl[2]), (tl[1], tl[3])):
        sframes[fa, :, ya:ya + 32, xa:xa + 32] = tframes[fb, :, yb:yb + 32, xb:xb + 32]
        sframes[fb, :, yb:yb + 32, xb:xb + 32] = tframes[fa, :, ya:ya + 32, xa:xa + 32]
    assert all(g.item() < 1e-10 for g in viewer_groups(sframes, tframes, tl))
    assert sum(g.item() for g in viewer_groups(sframes, tframes, tl[:2])) > 1e-6      # a different subset differs
    # 7. Coefficient: the recorded reference norm already includes the 0.05, so equal raw gradients give 0.05.
    raw = 3.7
    calib = [dict(wan=raw, tiny=CALIBRATION_REF * raw, eligible=True),
             dict(wan=2 * raw, tiny=CALIBRATION_REF * 2 * raw, eligible=True)]
    assert abs(calibrated_coefficient(calib) - CALIBRATION_REF) < 1e-15
    assert np.isnan(calibrated_coefficient([dict(wan=1.0, tiny=1.0, eligible=False)]))     # guard-only rows excluded
    rows = [dict(wan=w, tiny=t, eligible=e) for w, t, e in ((10, 1, True), (100, 1, True), (1, 1, True), (5, 50, False))]
    assert abs(calibrated_coefficient(rows) - .1) < 1e-15                                   # median of 0.1, 0.01, 1.0
    # 8. The arm's gate on the probe record: every binding must match, the coefficient must recompute.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        bind = dict(code={"a": "1"}, manifest_sha256="m", init_sha256="i", cohort_sha256="c", tae_sha256="t")
        timed = [dict(seconds=70.0, allocator_headroom_gib=6.0)] * 3
        good = dict(passed=True, coefficient=calibrated_coefficient(calib), calibration=calib, timed_updates=timed) | bind
        cases = [("pass", good, True), ("failed", good | dict(passed=False), False),
                 ("nan", good | dict(coefficient=float("nan")), False), ("zero", good | dict(coefficient=0.0), False),
                 ("not recomputed", good | dict(coefficient=.5), False),
                 ("NaN recompute (no eligible rows) with a positive stored coefficient",
                  good | dict(calibration=[dict(wan=1.0, tiny=.05, eligible=False)]), False),
                 ("two timed updates", good | dict(timed_updates=timed[:2]), False),
                 ("slow timed update", good | dict(timed_updates=timed[:2] + [dict(seconds=81.0, allocator_headroom_gib=6.0)]), False),
                 ("no headroom", good | dict(timed_updates=timed[:2] + [dict(seconds=70.0, allocator_headroom_gib=.5)]), False)]
        cases += [(f"other {k}", good | {k: "x"}, False) for k in bind]
        for name, rec, ok in cases:
            path = Path(tmp) / "pass.json"
            path.write_text(json.dumps(rec))
            try:
                load_pass(path, bind)
                assert ok, name
            except SystemExit:
                assert not ok, name
        try:
            load_pass(Path(tmp) / "missing.json", bind)
            raise AssertionError("missing probe accepted")
        except FileNotFoundError:
            pass
    # 11. Plan selection from the training counts alone.
    bands = ((1, 4), (9, 12), (14, 18), (21, 24))
    ticks_of = lambda k: [4 * k - 3, 4 * k - 2, 4 * k - 1, 4 * k]
    def rich_at(planes):
        return {t: [(160, 0, "vehicle"), (192, 576, "vehicle")] for k in planes for t in ticks_of(k)}
    idx = {f"chase-scene-{i:04d}": rich_at([2, 10]) for i in range(5)}
    idx["chase-scene-0000"] = rich_at([2])                         # only one eligible band: skipped
    plan = choose_planes(idx, sorted(idx), bands, ticks_of)
    assert [i for i, _ in plan] == ["chase-scene-0001", "chase-scene-0002", "chase-scene-0003", "chase-scene-0004"]
    assert all(sc[0] == 2 and sc[1] == 10 and sc[2] == 14 and sc[3] == 21 for _, sc in plan)     # sparse fill-ins
    idx2 = {"chase-scene-0010": rich_at([18, 22]), "chase-scene-0011": rich_at([3, 11])}
    assert choose_switch(idx2, sorted(idx2), bands, ticks_of) == ("chase-scene-0010", "chase-scene-0011", [3, 11, 18, 22])
    try:
        choose_switch({"chase-scene-0010": rich_at([18])}, ["chase-scene-0010"], bands, ticks_of)
        raise AssertionError("an ineligible switch pair was accepted")
    except SystemExit:
        pass
    check_disjoint(["scene-0001"], ["scene-0002"])
    try:
        check_disjoint(["scene-0001", "scene-0014"], ["scene-0014"])
        raise AssertionError("overlap accepted")
    except SystemExit:
        pass
    print("SELFTEST PASS wan viewer: deployed decode parity and first-chunk frames, private snapshots (replay never "
          "advances history, one advance per plane, no graph in history, gradient into the current latent), torch "
          "scorer == viewer scorer on identical RGB, loss zero at the teacher / excess-only ratio / ring noise costs / "
          "gradient flows, tile selection with photo exclusion and empty items, train/held-out disjointness, donor "
          "labels before the switch, per-tick pixel trust, no random draws, sparse/empty planes fall back to the guard, "
          "eligibility (>= 8 observations at >= 2 places) after photo exclusion, per-plane means invariant to "
          "permuting tiles, median coefficient over eligible rows (0.05 applied once), probe gate (failed / NaN / zero / "
          "non-recomputing incl. NaN recompute / three timed updates <= 80 s with 1 GiB headroom / any other binding / "
          "missing), plane and switch selection from training counts",
          flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze-train", "probe", "self-test"))
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--init", type=Path)
    a = p.parse_args()
    {"freeze-train": freeze_train, "probe": probe, "self-test": lambda _: self_test()}[a.action](a)


if __name__ == "__main__":
    main()
