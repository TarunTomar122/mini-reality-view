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
No resume or reuse: each run writes into a fresh OUT (it must not exist), recomputes everything and writes one
report at the end, after validating every row against the frozen tiles and planes; an interrupted run is rerun.
The report records the input bindings (controls, teacher latents, sprite, code), the tile-list hash and per row the
checkpoint hash. The first checkpoint's first drive is rendered twice: frames and latents must match bit for bit or
the job fails.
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
    if not per_plane or any(p["frames"] != 4 for p in per_plane):
        raise ValueError(f"texture loss needs whole four-frame planes, got {[p['frames'] for p in per_plane]}")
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


def validate_row(row, tiles, planes, texture=True):
    """Raise unless the row is complete and consistent: for BOTH decoders one viewer record per frozen tile of the drive,
    in the frozen order with the frozen (class, tick, y, x), every power and ratio finite; and (checkpoint rows) a
    finite texture loss over exactly the expected whole planes of four frames, each plane loss finite."""
    from live_viewer_tiles import validate_records

    for dec in ("wan", "tiny"):
        part = row.get(dec) or {}
        validate_records(part.get("viewer_records"), tiles, keys=("cls", "tick", "y", "x"))
        if not texture:
            continue
        tex = part.get("texture") or {}
        loss = tex.get("loss")
        if not isinstance(loss, float) or not np.isfinite(loss):
            raise ValueError(f"{dec}: texture loss {loss!r} is not finite")
        got = tex.get("planes") or []
        if [q.get("plane") for q in got] != list(planes) or any(q.get("frames") != 4 for q in got) or \
                not all(np.isfinite(q.get("loss", np.nan)) for q in got):
            raise ValueError(f"{dec}: texture planes {[(q.get('plane'), q.get('frames')) for q in got]} != {list(planes)}")


def build_row(meta, scene, viewer, texture, alternation):
    """Assemble one checkpoint row in memory. viewer(dec) -> records, texture(dec) -> loss dict, alternation() -> dict."""
    row = dict(meta=meta, drive=scene)
    for dec in ("wan", "tiny"):
        records = viewer(dec)
        row[dec] = dict(viewer_records=records, viewer_means=class_means(records))
    for dec in ("wan", "tiny"):
        row[dec]["texture"] = texture(dec)
    row["latent_alternation"] = alternation()
    return row


def write_report(path, report, expected):
    """The single write of a run: every expected row present and valid (expected: key -> (tiles, planes, texture?)),
    no other row, and the file must not exist yet."""
    if set(k for k in report if "/" in k) != set(expected):
        raise ValueError(f"rows {sorted(k for k in report if '/' in k)} != expected {sorted(expected)}")
    for key, (tiles, planes, texture) in expected.items():
        validate_row(report[key], tiles, planes, texture)
    with open(path, "x") as f:                                         # never overwrite
        json.dump(report, f, indent=2)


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
    import live_viewer_tiles as V
    import taehv

    D, CF, CFT, L, E = LD.D, LD.CF, LD.CFT, LD.L, LD.E
    signal.signal(signal.SIGUSR1, L.request_stop)
    a.out.mkdir(parents=True, exist_ok=False)          # a fresh folder per run; an interrupted run is simply rerun
    frozen = json.loads(a.tiles.read_text())
    tiles_sha = sha256(a.tiles)
    V.check_ten(frozen["drives"])
    bound = V.bindings(LD, HE, frozen["drives"])
    if bound != frozen["bindings"]:
        raise ValueError("controls, teacher latents, sprite or code changed since the tiles were frozen")
    here = Path(__file__).resolve().parent
    if L.sha256_file(Path(LD.TAE[0])) != LD.TAE[2]:
        raise ValueError("taew2_1 sha256 mismatch")
    pair_code = dict(live_decoder_pair=sha256(here / "live_decoder_pair.py"), taehv=sha256(here / "taehv.py"),
                     taew2_1_weights=LD.TAE[2])
    live = D.build_live(a.out / "live")
    tae = taehv.TAEHV(checkpoint_path=LD.TAE[0], arch_name=LD.TAE[1]).to(live.device, torch.bfloat16).eval()
    sprite = E.load_sprite()
    ego_train = grown_ego(sprite["alpha"])
    held = HE.load_drives(sprite, E)
    teacher_z = HE.teacher_latents(held)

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

    to_u8 = lambda f: f if f.dtype == np.uint8 else np.clip(np.round(f * 255), 0, 255).astype(np.uint8)
    as_float = lambda f: f if f.dtype != np.uint8 else f.astype(np.float32) / 255
    report = dict(tiles=str(a.tiles), tiles_sha256=tiles_sha, bindings=bound, pair_code=pair_code)
    expected = {}
    for scene in a.drives:
        if scene not in frozen["bindings"]["drives"]:
            raise ValueError(f"{scene} was not frozen")
        tiles = [t for t in frozen["tiles"] if t["drive"] == scene]
        if not tiles:
            raise ValueError(f"{scene} has no frozen tiles")
        drive = held[scene]
        rgb, cov_ctrl = drive["variants"][True]
        cover = drive["variants"][False][1]
        n = len(rgb)
        late = np.arange(n)[n * 2 // 3:]
        tex_ticks = full_plane_ticks(late)
        planes = sorted({plane_of(t) for t in tex_ticks})
        covered = cover[tex_ticks].astype(np.float32)
        excluded = np.broadcast_to(ego_train[None], covered.shape).astype(np.float32)
        z_t = [teacher_z[scene][:, :, k:k + 1] for k in range(teacher_z[scene].shape[2])]
        teacher = dict(wan=wan_stream(z_t)[:n], tiny=tiny(z_t)[:n])
        trow = dict(drive=scene, latent_alternation=latent_alternation(z_t, tiles))
        for dec in ("wan", "tiny"):
            records = viewer_records(to_u8(teacher[dec]), tiles, tiles_sha)
            trow[dec] = dict(viewer_records=records, viewer_means=class_means(records))
        report[f"{scene}/teacher"] = trow
        expected[f"{scene}/teacher"] = (tiles, planes, False)
        for item in a.ckpt:
            label, spec = item.split("=", 1)
            root, step = spec.rsplit(":", 1)
            ckpt = Path(root) / f"checkpoint-{int(step):05d}.pt"
            meta = dict(checkpoint=str(ckpt), checkpoint_sha256=sha256(ckpt))
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            CFT.restore_lora(live.model, saved["lora"])
            del saved
            frames, _, latents = D.rollout(live, rgb, cov_ctrl, 0, need_latents=True)
            if "determinism" not in report:
                again, _, latents2 = D.rollout(live, rgb, cov_ctrl, 0, need_latents=True)
                det = dict(drive=scene, label=label, frames_identical=bool(np.array_equal(again, frames)),
                           latents_identical=bool(len(latents) == len(latents2)
                                                  and all(torch.equal(x, y) for x, y in zip(latents, latents2))))
                det["passed"] = det["frames_identical"] and det["latents_identical"]
                print("DETERMINISM", json.dumps(det), flush=True)
                if not det["passed"]:
                    raise RuntimeError(f"rerun of {label} on {scene} differs: not deterministic")
                report["determinism"] = det
            src = dict(wan=frames[:n], tiny=tiny(latents)[:n])
            row = build_row(
                meta, scene,
                viewer=lambda dec: viewer_records(to_u8(src[dec]), tiles, tiles_sha),
                texture=lambda dec: texture_per_plane(LD, as_float(src[dec][tex_ticks]), as_float(teacher[dec][tex_ticks]),
                                                      tex_ticks, covered, excluded),
                alternation=lambda: latent_alternation(latents, tiles))
            validate_row(row, tiles, planes)
            report[f"{scene}/{label}"] = row
            expected[f"{scene}/{label}"] = (tiles, planes, True)
            print("PAIR", scene, label, json.dumps({dec: dict(texture=round(row[dec]["texture"]["loss"], 4),
                                                              viewer={c: round(v["D1_ratio"], 2) for c, v in
                                                                      row[dec]["viewer_means"].items()})
                                                    for dec in ("wan", "tiny")}), flush=True)
    write_report(a.out / "decoder_pair.json", report, expected)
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
    # Output validation: the single write refuses empty / miscounted / mis-ordered records, non-finite numbers, NaN or
    # wrong planes, missing or extra rows, and an existing file.
    import tempfile
    tiles = [dict(drive="d", cls="foliage", tick=70, y=160, x=0, cov=.2), dict(drive="d", cls="vehicle", tick=71, y=192, x=576, cov=1.)]
    rec = [dict(cls=t["cls"], tick=t["tick"], y=t["y"], x=t["x"], D1_power=1., D2_power=1., D1_ratio=1., D2_ratio=1.)
           for t in tiles]
    planes = [17, 18]
    good_texture = lambda dec: dict(loss=1., planes=[dict(plane=k, frames=4, loss=1.) for k in planes])

    def refused(fn):
        try:
            fn()
        except (ValueError, FileExistsError):
            return True
        return False
    good = build_row({}, "d", viewer=lambda dec: rec, texture=good_texture, alternation=lambda: None)
    validate_row(good, tiles, planes)
    bad_rows = {
        "empty records": build_row({}, "d", viewer=lambda dec: [], texture=good_texture, alternation=lambda: None),
        "one record missing": build_row({}, "d", viewer=lambda dec: rec[:1], texture=good_texture, alternation=lambda: None),
        "records out of order": build_row({}, "d", viewer=lambda dec: rec[::-1], texture=good_texture, alternation=lambda: None),
        "NaN power": build_row({}, "d", viewer=lambda dec: [rec[0], dict(rec[1], D2_power=float("nan"))],
                               texture=good_texture, alternation=lambda: None),
        "empty texture": build_row({}, "d", viewer=lambda dec: rec, texture=lambda dec: {}, alternation=lambda: None),
        "NaN plane loss": build_row({}, "d", viewer=lambda dec: rec, alternation=lambda: None,
                                    texture=lambda dec: dict(loss=1., planes=[dict(plane=17, frames=4, loss=float("nan")),
                                                                              dict(plane=18, frames=4, loss=1.)])),
        "3-frame plane": build_row({}, "d", viewer=lambda dec: rec, alternation=lambda: None,
                                   texture=lambda dec: dict(loss=1., planes=[dict(plane=17, frames=4, loss=1.),
                                                                             dict(plane=18, frames=3, loss=1.)])),
        "NaN loss": build_row({}, "d", viewer=lambda dec: rec, alternation=lambda: None,
                              texture=lambda dec: dict(loss=float("nan"), planes=[dict(plane=k, frames=4, loss=1.) for k in planes])),
    }
    for name, row in bad_rows.items():
        assert refused(lambda: validate_row(row, tiles, planes)), name
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "decoder_pair.json"
        for name, row in bad_rows.items():
            assert refused(lambda: write_report(path, {"d/x": row}, {"d/x": (tiles, planes, True)})), name
            assert not path.exists(), name
        assert refused(lambda: write_report(path, {"d/x": good}, {"d/x": (tiles, planes, True), "d/y": (tiles, planes, True)}))
        write_report(path, {"d/x": good}, {"d/x": (tiles, planes, True)})
        assert refused(lambda: write_report(path, {"d/x": good}, {"d/x": (tiles, planes, True)}))   # never overwritten
    print("SELFTEST PASS decoder pair: plane mapping (t + 3) // 4, whole late planes from tick 65, 4 px ego margin, "
          "latent alternation window; the single output write refuses empty / miscounted / mis-ordered records, NaN "
          "powers, empty texture, NaN or 3-frame planes, missing rows and an existing file", flush=True)


if __name__ == "__main__":
    main()
