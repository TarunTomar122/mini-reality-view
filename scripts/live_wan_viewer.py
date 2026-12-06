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
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import live_viewer_tiles as V

EPS = 1e-2              # added to powers before the log (per-pixel luminance power, 0-255 scale)
PROBE_MAX_SECONDS = 80.0
CALIBRATION_REF = .05   # the corrected tiny texture loss at weight 0.05 is the strength reference


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    here = Path(__file__).resolve().parent
    return {n: sha256(here / n) for n in ("live_wan_viewer.py", "live_distill.py", "live_viewer_tiles.py")}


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
    """Equal-weight viewer groups on the given tiles (mean over tiles and both diagonals)."""
    s, t = tile_features(student, tiles), tile_features(teacher.detach(), tiles)
    power = excess = ring = 0
    for b in V.BINS:
        (ps, rs, qs), (pt, rt, qt) = s[b], t[b]
        power = power + ((ps + EPS).log() - (pt + EPS).log()).square().mean()
        excess = excess + F.relu(qs.log() - qt.log()).square().mean()
        ring = ring + ((rs + EPS).log() - (rt + EPS).log()).square().mean()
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
    """Frozen tiles of a bank item at a plane's ticks -> ([(f, y, x)] vehicle, [(f, y, x)] foliage); tiles touching a
    trusted-photo pixel ([H, W] bool) are dropped."""
    out = {"vehicle": [], "foliage": []}
    for f, tick in enumerate(ticks):
        for y, x, cls in index.get(item, {}).get(int(tick), []):
            if photo_pixels is not None and photo_pixels[y:y + V.TILE, x:x + V.TILE].any():
                continue
            out[cls].append((f, y, x))
    return out["vehicle"], out["foliage"]


def wan_term(LD, x0, wan):
    """The combined, unscaled Wan viewer term for one scored plane and its logs. wan: dict(stream, snap, tframes, item,
    ticks, index, excluded [4, H, W], covered [4, H, W], photo_pixels [H, W] or None)."""
    frames = wan["stream"].decode_grad(x0, wan["snap"])
    if frames.shape[0] != 4:
        raise ValueError(f"a scored plane must decode to four frames, got {frames.shape[0]}")
    vehicle, foliage = plane_tiles(wan["index"], wan["item"], wan["ticks"], wan["photo_pixels"])
    g = guard(LD, frames, wan["tframes"], wan["excluded"], wan["covered"])
    logs = dict(vehicle_tiles=len(vehicle), foliage_tiles=len(foliage), guard=g.detach().item())
    total = g
    if vehicle:
        power, excess, ring = viewer_groups(frames, wan["tframes"], vehicle)
        total = total + power + excess + ring
        logs |= dict(power=power.detach().item(), excess=excess.detach().item(), ring=ring.detach().item())
    if foliage:
        with torch.no_grad():
            fp, fx, fr = viewer_groups(frames.detach(), wan["tframes"], foliage)
        logs |= dict(foliage_power=fp.item(), foliage_excess=fx.item(), foliage_ring=fr.item())
    if not torch.isfinite(total):
        raise RuntimeError(f"non-finite Wan viewer term: {logs}")
    return total, logs


def graded_item(names, has_prefix, k, switch):
    """The bank item whose teacher (and frozen tile labels) a plane is graded against: the donor before the switch."""
    return names[1] if has_prefix and k < switch else names[0]


def load_index(manifest):
    data = json.loads(Path(manifest).read_text())
    index = {}
    for t in data["tiles"]:
        index.setdefault(t["item"], {}).setdefault(int(t["tick"]), []).append((t["y"], t["x"], t["cls"]))
    return data, index


def load_pass(path, manifest_sha=None):
    """The probe's pass record; refuses a failed probe or changed code."""
    info = json.loads(Path(path).read_text())
    if info.get("passed") is not True:
        raise SystemExit(f"{path}: the probe did not pass")
    if info["code"] != code_hashes():
        raise SystemExit(f"{path}: code changed since the probe: {sorted(k for k in info['code'] if info['code'][k] != code_hashes().get(k))}")
    if manifest_sha is not None and info["manifest_sha256"] != manifest_sha:
        raise SystemExit(f"{path}: probe ran on another tile manifest")
    if not (isinstance(info["coefficient"], float) and np.isfinite(info["coefficient"]) and info["coefficient"] > 0):
        raise SystemExit(f"{path}: invalid coefficient {info['coefficient']!r}")
    return info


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
    heldout = {p.stem for p in C2.HELD_CHASE.glob("scene-*.npz")} | set(C2.heldout_candidates())
    check_disjoint(scenes, heldout)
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
    for p in items:
        z = torch.load(p, map_location="cpu", weights_only=True)["z"]
        stream.reset()
        frames = [stream.advance(z[:, :, k:k + 1].to(live.device, live.dtype)) for k in range(z.shape[2])]
        if stream.advances != z.shape[2]:
            raise RuntimeError("the decoder history did not advance once per plane")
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
    import signal

    import live_distill as LD

    R, CF, CFT, L = LD.R, LD.CF, LD.CFT, LD.L
    signal.signal(signal.SIGUSR1, L.request_stop)
    a.out.mkdir(parents=True, exist_ok=False)
    data = Path("runs/realook/live_distill2/832x480")
    LD.BANK, LD.CHASE, LD.AUDIT = data / "bank", data / "chase", data / "data_audit.json"
    LD.OPTS.update(shadow_weight=1.0, shadow_px=16, shadow_down=48, fine_pool=2, fine_weight=.5, fine_edge_gain=1.0,
                   onpolicy=True, max_chase=128, min_chase=128, min_photo=64)
    manifest, index = load_index(a.manifest)
    manifest_sha = sha256(a.manifest)
    student, sha = CFT.build(a.out / "student", CF.WH, trainable=True)
    warm = torch.load(a.init, map_location="cpu", weights_only=True)
    expected = CFT.provenance(student, sha)
    if any(warm["identity"].get(k) != v for k, v in expected.items()):
        raise ValueError("init checkpoint provenance differs")
    CFT.restore_lora(student.model, warm["lora"])
    student.model.train()
    student.model.enable_gradient_checkpointing()
    student.packer.precompute_zero(R.PLANES)
    params = {n: p for n, p in student.model.named_parameters() if p.requires_grad}
    assert params and all(n.startswith("vace_blocks.") and ".lora_" in n for n in params)
    for p in student.vs.vae.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(params.values(), lr=CFT.LR)
    optimizer.load_state_dict(warm["optimizer"])
    del warm
    LD.OPTS.update(texture_weight=0.0)
    LD.setup_sharp(student.device)
    import taehv
    LD.SHARP["tae"] = taehv.TAEHV(checkpoint_path=LD.TAE[0], arch_name=LD.TAE[1]).to(student.device, torch.bfloat16).eval()
    LD.SHARP["tae"].requires_grad_(False)
    sprite = LD.E.load_sprite()
    LD.SHARP["ego"] = F.max_pool2d(torch.from_numpy((sprite["alpha"] > 0).astype(np.float32))[None, None], 9, stride=1,
                                   padding=4).to(student.device)
    band = torch.from_numpy(LD.shadow_band(sprite, 16, 48))[None, None, None].to(student.device)
    calib = []
    LD.SHARP["wan"] = dict(coef=1.0, index=index, calibrate=calib, params=list(params.values()))
    paths = LD.bank_paths()
    rows, _ = LD.audited()
    reference = torch.load(paths["chase"][0], map_location="cpu", weights_only=True)["identity"]
    target, donor = paths["chase"][0], paths["chase"][1]
    case, prefix = LD.case_data(target, rows, reference), LD.case_data(donor, rows, reference)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = perf_counter()
    logs = LD.trajectory(student, case, prefix, 18, [4, 12, 18, 24], 0, FinalStep(), torch.Generator().manual_seed(0),
                         band=band, names=(target.stem, donor.stem))
    norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True).item()
    optimizer.step()
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    peak_res, peak_alloc = torch.cuda.max_memory_reserved() / 2**30, torch.cuda.max_memory_allocated() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    others = [n for n, p in student.model.named_parameters() if p.grad is not None and n not in params]
    vae_grads = [n for n, p in student.vs.vae.named_parameters() if p.grad is not None]
    streams = LD.SHARP["wan"].get("last_streams") or {}
    g_wan = sum(c["wan"] for c in calib)
    g_tiny = sum(c["tiny"] for c in calib)
    coef = float(CALIBRATION_REF * g_tiny / g_wan) if g_wan > 0 else float("nan")
    checks = dict(
        headroom_ok=peak_res <= total - 1.0,
        time_ok=seconds <= PROBE_MAX_SECONDS,
        wan_gradient_nonzero=all(c["wan"] > 0 for c in calib) and len(calib) == 4,
        tiny_gradient_nonzero=all(c["tiny"] > 0 for c in calib),
        gradients_only_vace_lora=not others and not vae_grads,
        one_history_advance_per_plane=streams == {"student": R.PLANES, "teacher": R.PLANES},
        vehicle_tiles_present=any(c["vehicle_tiles"] > 0 for c in calib),
        coefficient_finite=bool(np.isfinite(coef) and coef > 0),
        finite_grad_norm=bool(np.isfinite(norm)))
    passed = all(checks.values())
    record = dict(passed=passed, checks=checks, coefficient=coef, calibration=calib, seconds=seconds,
                  peak_reserved_gib=peak_res, peak_allocated_gib=peak_alloc, gpu_total_gib=total, grad_norm=norm,
                  logs=logs, target=target.stem, donor=donor.stem, switch=18, scoring=[4, 12, 18, 24],
                  manifest=str(a.manifest), manifest_sha256=manifest_sha, init=str(a.init), init_sha256=sha256(a.init),
                  code=code_hashes(), history_advances=streams)
    with open(a.out / ("pass.json" if passed else "fail.json"), "x") as f:
        json.dump(record, f, indent=2)
    print("WAN_PROBE", json.dumps({k: record[k] for k in ("passed", "checks", "coefficient", "seconds",
                                                           "peak_reserved_gib", "peak_allocated_gib")}), flush=True)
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
    photo = np.zeros((480, 832), bool)
    photo[170, 10] = True
    v, fo = plane_tiles(index, "chase-scene-0001", [65, 66, 67, 68], photo)
    assert v == [(1, 224, 32)]
    assert plane_tiles(index, "chase-scene-0002", [65, 66, 67, 68]) == ([], [])
    # 5. Switched history: planes before the switch are graded against (and labelled from) the donor.
    assert [graded_item(("t", "d"), True, k, 18) for k in (4, 12, 17, 18, 24)] == ["d", "d", "d", "t", "t"]
    assert graded_item(("t", None), False, 4, None) == "t"
    # 6. The term consumes no random draws (a resumed run takes identical continuation draws).
    import random
    py, th = random.getstate(), torch.get_rng_state()
    wan = dict(stream=WanStream(vs), snap=None, tframes=None, item="chase-scene-0001", ticks=[65, 66, 67, 68], index=index,
               excluded=torch.zeros(4, 480, 832), covered=torch.ones(4, 480, 832), photo_pixels=None)
    wan["stream"].advance(zs[0])
    wan["snap"] = wan["stream"].snapshot()
    wan["tframes"] = wan["stream"].advance(zs[1])
    import live_distill as LD_stub
    term, logs = wan_term(LD_stub, zs[1].clone().requires_grad_(True), wan)
    assert torch.isfinite(term) and logs["vehicle_tiles"] == 2 and random.getstate() == py and torch.equal(torch.get_rng_state(), th)
    assert term.item() < 1e-6                     # student decoded from the teacher's own state and latent
    # 7. The arm's gate on the probe record.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        good = dict(passed=True, code=code_hashes(), manifest_sha256="m", coefficient=.5)
        for name, rec, ok in (("pass", good, True), ("failed", good | dict(passed=False), False),
                              ("code", good | dict(code={"live_wan_viewer.py": "x"}), False),
                              ("nan", good | dict(coefficient=float("nan")), False), ("zero", good | dict(coefficient=0.0), False)):
            path = Path(tmp) / f"{name}.json"
            path.write_text(json.dumps(rec))
            try:
                load_pass(path, "m")
                assert ok, name
            except SystemExit:
                assert not ok, name
        try:
            load_pass(Path(tmp) / "pass.json", "other")
            raise AssertionError("manifest mismatch accepted")
        except SystemExit:
            pass
        try:
            load_pass(Path(tmp) / "missing.json")
            raise AssertionError("missing probe accepted")
        except FileNotFoundError:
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
          "labels before the switch, no random draws, probe gate (failed / changed code / bad coefficient / other "
          "manifest / missing)",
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
