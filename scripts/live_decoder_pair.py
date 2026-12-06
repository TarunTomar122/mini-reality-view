"""Paired two-decoder check (inference only): does the tiny decoder rank the texture arm the way the real Wan decoder
does? On the FROZEN viewer tiles (live_viewer_tiles.py freeze -> tiles.json), each checkpoint and the joined-CausVid
teacher latent are decoded twice, every sequence from plane 0 with its own, freshly reset decoder history:
  * Wan: the deployed streaming decoder (live.vs); the teacher latent is streamed through the same decoder;
  * tiny: taew2_1 via live_distill.tae_step, kept as float RGB (no byte rounding).
Per decoder and source:
  (a) the viewer scorer (live_viewer_tiles.tile_scores: both 4 px diagonal bins, absolute power and peak ratio) on
      every frozen tile of the drive, one record per tile (tile-list hash, class, tick, origin, D1/D2 power and ratio);
  (b) the training texture loss reduced as training reduces it, on whole late planes only (ticks 65 .. 96 for a
      97-frame drive: tick 64 is a plane's last frame and is left out here so that no plane is under-weighted): per
      plane, tiles touching our car with training's 4 px margin dropped, covered and gap tile groups averaged
      separately and summed; mean over planes;
  (c) latent 2-cell alternation (Nyquist rows / cols / checker) in an 8x8-cell latent window centred on each frozen
      tile, frame t mapped to plane (t + 3) // 4.
Every row is bound to its checkpoint, teacher latent, controls, frozen tiles and scorer hashes; a resumed report
keeps a row only if all of them match. The first checkpoint's first drive is rendered twice: frames and latents must
match bit for bit or the job fails, and a resumed report must carry a passing check for the same inputs.
Interpretation: tiny says texhist005 beats cont but Wan says worse on the same measure -> the proxy decoder misleads;
tiny itself shows texhist005 worse despite a lower training loss -> the objective is the problem.

    live_decoder_pair.py OUT --tiles VIEWER_OUT/tiles.json --ckpt LABEL=CKPT_ROOT:STEP ... [--drives ...]
    live_decoder_pair.py --self-test
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

EGO_MARGIN = 4      # px: training's SHARP["ego"] (sprite alpha > 0, max-pooled 9x9)


def plane_of(tick):
    """Latent plane holding a frame: plane 0 is tick 0, plane k (k >= 1) holds ticks 4k-3 .. 4k."""
    return (int(tick) + 3) // 4


def full_plane_ticks(ticks):
    """The ticks of planes whose four frames are all in `ticks` (drops a partial first late plane)."""
    planes = {}
    for t in ticks:
        planes.setdefault(plane_of(t), []).append(int(t))
    return np.array(sorted(t for k, ts in planes.items() if k and len(ts) == 4 for t in ts))


def grown_ego(alpha, margin=EGO_MARGIN):
    from scipy.ndimage import maximum_filter
    return maximum_filter(alpha > 0, size=2 * margin + 1)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def latent_alternation(latents, tiles):
    """Share of DC-free latent power at the 2-cell repeat (Nyquist rows, cols, checker) in an 8x8-cell window centred
    on each frozen 32 px tile, at the tile frame's plane; per mille, mean over tiles."""
    import torch

    rows = []
    for t in tiles:
        z = latents[plane_of(t["tick"])][0, :, 0].float()
        cy, cx = (t["y"] + 16) // 8, (t["x"] + 16) // 8
        y0, x0 = min(max(cy - 4, 0), z.shape[-2] - 8), min(max(cx - 4, 0), z.shape[-1] - 8)
        x = z[:, y0:y0 + 8, x0:x0 + 8]
        x = x - x.mean((-2, -1), keepdim=True)
        p = torch.fft.fft2(x).abs().square().mean(0)
        total = p.sum().item() + 1e-9
        rows.append([p[4, 0].item() / total, p[0, 4].item() / total, p[4, 4].item() / total])
    if not rows:
        return None
    r = np.mean(rows, 0) * 1e3
    return dict(rows_permille=float(r[0]), cols_permille=float(r[1]), checker_permille=float(r[2]), tiles=len(rows))


def texture_per_plane(LD, student, teacher, ticks, covered, excluded):
    """Training texture loss on float RGB [T, H, W, 3] in [0, 1] (index i <-> ticks[i]), reduced as in training: per
    plane (its four frames), covered and gap tile groups averaged separately and summed, then the mean over planes."""
    import torch

    planes = {}
    for i, t in enumerate(ticks):
        planes.setdefault(plane_of(t), []).append(i)
    per_plane = []
    with torch.no_grad():
        for k, idx in sorted(planes.items()):
            s = LD.texture_energy(torch.from_numpy(student[idx]).permute(0, 3, 1, 2).float())
            t = LD.texture_energy(torch.from_numpy(teacher[idx]).permute(0, 3, 1, 2).float())
            groups = LD.texture_groups(torch.from_numpy(excluded[idx]).float(), torch.from_numpy(covered[idx]).float())
            err = (s - t).square().mean(-1)
            parts = [float(err[g].mean()) for g in groups if g.any()]
            per_plane.append(dict(plane=k, frames=len(idx), loss=float(sum(parts)), covered_tiles=int(groups[0].sum()),
                                  gap_tiles=int(groups[1].sum())))
    return dict(loss=float(np.mean([p["loss"] for p in per_plane])), planes=per_plane)


def viewer_records(frames, tiles, tiles_sha):
    """live_viewer_tiles.tile_scores on every frozen tile; frames uint8 [T, H, W, 3] indexed by tick."""
    from live_viewer_tiles import tile_scores

    return [dict(tiles_sha256=tiles_sha, cls=t["cls"], tick=t["tick"], y=t["y"], x=t["x"], cov=t["cov"],
                 **tile_scores(frames[t["tick"]], t["y"], t["x"])) for t in tiles]


def class_means(records):
    out = {}
    for cls in sorted({r["cls"] for r in records}):
        rows = [r for r in records if r["cls"] == cls]
        out[cls] = dict(tiles=len(rows), **{f"{b}_log10_power": float(np.mean([np.log10(r[f"{b}_power"] + 1e-6) for r in rows]))
                                           for b in ("D1", "D2")},
                        **{f"{b}_ratio": float(np.mean([r[f"{b}_ratio"] for r in rows])) for b in ("D1", "D2")})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--tiles", type=Path, help="frozen viewer tiles (live_viewer_tiles.py freeze)")
    p.add_argument("--ckpt", nargs="+", default=[], help="LABEL=CKPT_ROOT:STEP")
    p.add_argument("--drives", nargs="+", default=["scene-0014", "scene-0104"])
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    import signal

    import torch

    import live_distill as LD
    import live_distill2_eval as HE
    import taehv

    D, CF, CFT, L, E = LD.D, LD.CF, LD.CFT, LD.L, LD.E
    signal.signal(signal.SIGUSR1, L.request_stop)
    a.out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(a.tiles.read_text())
    tiles_sha = sha256(a.tiles)
    here = Path(__file__).resolve().parent
    scorer = {n: sha256(here / n) for n in ("live_decoder_pair.py", "live_viewer_tiles.py", "live_distill.py")}
    scorer["live_drift.py"] = sha256(D.__file__)
    if L.sha256_file(Path(LD.TAE[0])) != LD.TAE[2]:
        raise ValueError("taew2_1 sha256 mismatch")
    live = D.build_live(a.out)
    tae = taehv.TAEHV(checkpoint_path=LD.TAE[0], arch_name=LD.TAE[1]).to(live.device, torch.bfloat16).eval()
    sprite = E.load_sprite()
    ego_train = grown_ego(sprite["alpha"])
    held = HE.load_drives(sprite, E)
    teacher_z = HE.teacher_latents(held)
    path = a.out / "decoder_pair.json"
    report = json.loads(path.read_text()) if path.is_file() else {}

    def wan_stream(latents):
        live.reset()
        with torch.no_grad():
            out = [CF.to_uint8(live.vs.decode(z.to(live.device, live.dtype))) for z in latents]
        live.reset()
        return np.concatenate(out)

    def tiny(latents):
        out, memory = [], {}
        with torch.no_grad():
            for k, z in enumerate(latents):
                rgb, memory = LD.tae_step(tae, z.to(live.device, torch.float32), memory, k == 0)
                out.append(rgb.permute(0, 2, 3, 1).cpu().numpy())                 # float [0, 1], no rounding
        return np.concatenate(out)

    to_u8 = lambda f: np.clip(np.round(f * 255), 0, 255).astype(np.uint8)
    first = True
    for scene in a.drives:
        if frozen["inputs"].get(scene) is None:
            raise ValueError(f"{scene} has no frozen tiles")
        inputs = dict(controls=sha256(HE.C2.HELD_CHASE / f"{scene}.npz"),
                      teacher=sha256(HE.C2.HELD_BANK / f"chase-{scene}.pt"))
        if inputs != frozen["inputs"][scene]:
            raise ValueError(f"{scene}: controls or teacher latent changed since the tiles were frozen")
        tiles = [t for t in frozen["tiles"] if t["drive"] == scene]
        drive = held[scene]
        rgb, cov_ctrl = drive["variants"][True]
        cover = drive["variants"][False][1]
        n = len(rgb)
        late = np.arange(n)[n * 2 // 3:]
        tex_ticks = full_plane_ticks(late)
        z_t = [teacher_z[scene][:, :, k:k + 1] for k in range(teacher_z[scene].shape[2])]
        base_meta = dict(inputs=inputs, tiles_sha256=tiles_sha, scorer=scorer)
        jobs = [("teacher", None)] + [tuple(x.split("=", 1)) for x in a.ckpt]
        decoded = {}
        for label, spec in jobs:
            meta = dict(base_meta)
            if spec is not None:
                root, step = spec.rsplit(":", 1)
                ckpt = Path(root) / f"checkpoint-{int(step):05d}.pt"
                meta |= dict(checkpoint=str(ckpt), checkpoint_sha256=sha256(ckpt))
            needs_check = spec is not None and first
            cached = report.get(f"{scene}/{label}")
            have_check = (report.get("determinism") or {}).get("passed") and \
                report["determinism"].get("meta") == meta
            if cached and cached.get("meta") == meta and (not needs_check or have_check) and label != "teacher":
                first = first and not needs_check
                continue
            if spec is None:
                src = dict(wan=wan_stream(z_t)[:n], tiny=tiny(z_t)[:n], latents=z_t)
            else:
                saved = torch.load(ckpt, map_location="cpu", weights_only=True)
                CFT.restore_lora(live.model, saved["lora"])
                del saved
                frames, _, latents = D.rollout(live, rgb, cov_ctrl, 0, need_latents=True)
                if needs_check:
                    again, _, latents2 = D.rollout(live, rgb, cov_ctrl, 0, need_latents=True)
                    det = dict(drive=scene, label=label, meta=meta,
                               frames_identical=bool(np.array_equal(again, frames)),
                               latents_identical=bool(len(latents) == len(latents2)
                                                      and all(torch.equal(x, y) for x, y in zip(latents, latents2))))
                    det["passed"] = det["frames_identical"] and det["latents_identical"]
                    report["determinism"] = det
                    L.atomic_json(report, path)
                    print("DETERMINISM", json.dumps({k: v for k, v in det.items() if k != "meta"}), flush=True)
                    if not det["passed"]:
                        raise RuntimeError(f"rerun of {label} on {scene} differs: not deterministic")
                    first = False
                src = dict(wan=frames[:n], tiny=tiny(latents)[:n], latents=latents)
            decoded[label] = src
            row = dict(meta=meta, drive=scene)
            for dec in ("wan", "tiny"):
                shown = src[dec] if src[dec].dtype == np.uint8 else to_u8(src[dec])
                records = viewer_records(shown, tiles, tiles_sha)
                row[dec] = dict(viewer_records=records, viewer_means=class_means(records))
            row["latent_alternation"] = latent_alternation(src["latents"], tiles)
            report[f"{scene}/{label}"] = row
            L.atomic_json(report, path)
        # (b) training texture loss of each checkpoint against the teacher, same decoder, whole late planes only.
        if "teacher" not in decoded:
            decoded["teacher"] = dict(wan=wan_stream(z_t)[:n], tiny=tiny(z_t)[:n])
        covered = cover[tex_ticks].astype(np.float32)
        excluded = np.broadcast_to(ego_train[None], covered.shape).astype(np.float32)
        for label, src in decoded.items():
            if label == "teacher":
                continue
            row = report[f"{scene}/{label}"]
            for dec in ("wan", "tiny"):
                as_float = lambda f: f if f.dtype != np.uint8 else f.astype(np.float32) / 255
                row[dec]["texture"] = texture_per_plane(LD, as_float(src[dec][tex_ticks]),
                                                        as_float(decoded["teacher"][dec][tex_ticks]), tex_ticks,
                                                        covered, excluded)
            L.atomic_json(report, path)
            print("PAIR", scene, label, json.dumps({dec: dict(texture=round(row[dec]["texture"]["loss"], 4),
                                                              viewer={c: round(v["D1_ratio"], 2) for c, v in
                                                                      row[dec]["viewer_means"].items()})
                                                    for dec in ("wan", "tiny")}), flush=True)
    print("PAIR_DONE", flush=True)


def self_test():
    assert [plane_of(t) for t in (0, 1, 4, 5, 8, 64, 65, 96)] == [0, 1, 1, 2, 2, 16, 17, 24]
    ticks = full_plane_ticks(np.arange(64, 97))
    assert ticks[0] == 65 and ticks[-1] == 96 and len(ticks) == 32 and 64 not in ticks
    g = grown_ego(np.pad(np.ones((2, 2)), 10))
    assert g.sum() == (2 + 2 * EGO_MARGIN) ** 2
    import torch
    z = torch.zeros(1, 16, 1, 60, 104)
    z[..., ::2, :] = 1                                     # alternating latent rows
    alt = latent_alternation([z] * 25, [dict(tick=96, y=192, x=32)])
    assert alt["rows_permille"] > 900 and alt["cols_permille"] < 1, alt
    print("SELFTEST PASS decoder pair: plane mapping (t + 3) // 4, whole late planes from tick 65, 4 px ego margin, "
          "latent alternation window", flush=True)


if __name__ == "__main__":
    main()
