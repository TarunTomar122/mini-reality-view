"""Paired two-decoder check (inference only): does the tiny decoder rank the texture arm the way the real Wan decoder
does? For each held-out drive, the same late frames of each checkpoint and of the joined-CausVid teacher latent are
decoded twice, every sequence from plane 0 with its own, freshly reset decoder history:
  * Wan: the deployed streaming decoder (live.vs); the teacher latent is streamed through the same decoder (parity
    with the cached full decode is recorded on the scored ticks);
  * tiny: taew2_1 via live_distill.tae_step, kept as float RGB (no byte rounding) for the training-loss numbers.
On identical tiles (the same control coverage and car mask for every source), per decoder:
  (a) the training texture loss exactly as training reduces it: per plane (its four frames), tiles touching our car
      with training's 4 px margin dropped, covered and gap tile groups averaged separately and summed; mean over the
      late planes;
  (b) the reviewed weave search (live_sharp_eval.region_peaks, gap / covered groups) and the fixed-bin weave on the
      side strips, plus per-tile records (frame, tile origin, group, strongest repeat: period, direction, ratio,
      absolute power) so every pooled number can be traced to its tiles;
  (c) latent 2-cell alternation (Nyquist rows / cols / checker) on the latent tiles under the eligible gap and
      side-strip tiles of each scored frame, frame t mapped to plane (t + 3) // 4.
Rows are bound to the checkpoint, latent and scorer hashes; a resumed report keeps only rows with matching hashes.
The first checkpoint's first drive is rendered twice; results are called deterministic only if that matches.
Interpretation: tiny says texhist005 beats cont but Wan says worse on the same measure -> the proxy decoder misleads;
tiny itself shows texhist005 worse despite a lower training loss -> the objective is the problem.

    live_decoder_pair.py OUT --ckpt LABEL=CKPT_ROOT:STEP ... --drives scene-0014 scene-0104
    live_decoder_pair.py --self-test
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SIDE_ROWS, SIDE_WIDTH = (160, 416), 256
EGO_MARGIN = 4      # px: training's SHARP["ego"] (sprite alpha > 0, max-pooled 9x9)


def plane_of(tick):
    """Latent plane holding a frame: plane 0 is tick 0, plane k (k >= 1) holds ticks 4k-3 .. 4k."""
    return (int(tick) + 3) // 4


def side_strip(h, w):
    m = np.zeros((h, w), bool)
    m[SIDE_ROWS[0]:SIDE_ROWS[1], :SIDE_WIDTH] = m[SIDE_ROWS[0]:SIDE_ROWS[1], w - SIDE_WIDTH:] = True
    return m


def grown_ego(alpha, margin=EGO_MARGIN):
    from scipy.ndimage import maximum_filter
    return maximum_filter(alpha > 0, size=2 * margin + 1)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def eligible_tiles(cover, ego, tile=128):
    """Per frame: the 128 px tile origins of the gap group (region rule) and of the side strips (tile mostly inside)."""
    from live_sharp_eval import tile_origins

    h, w = ego.shape
    strip = side_strip(h, w)
    rows, cols = tile_origins(h, tile), tile_origins(w, tile)
    out = []
    for c in cover:
        gap, side = [], []
        for r in rows:
            for q in cols:
                if ego[r:r + tile, q:q + tile].any():
                    continue
                if c[r:r + tile, q:q + tile].mean() < .5:
                    gap.append((r, q))
                if strip[r:r + tile, q:q + tile].mean() >= .5:
                    side.append((r, q))
        out.append(dict(gap=gap, side=side))
    return out


def latent_alternation(latents, ticks, tiles, group):
    """Share of DC-free latent power at the 2-cell repeat on the 16x16-cell latent tiles under each scored frame's
    eligible pixel tiles (frame t -> plane (t + 3) // 4; each (plane, tile) counted once), per mille."""
    import torch

    seen, rows = set(), []
    for t, frame_tiles in zip(ticks, tiles):
        k = plane_of(t)
        for r, q in frame_tiles[group]:
            if (k, r, q) in seen:
                continue
            seen.add((k, r, q))
            x = latents[k][0, :, 0].float()[:, r // 8:r // 8 + 16, q // 8:q // 8 + 16]
            if x.shape[-2:] != (16, 16):
                continue
            x = x - x.mean((-2, -1), keepdim=True)
            p = torch.fft.fft2(x).abs().square().mean(0)
            total = p.sum().item() + 1e-9
            rows.append([p[8, 0].item() / total, p[0, 8].item() / total, p[8, 8].item() / total])
    if not rows:
        return None
    r = np.mean(rows, 0) * 1e3
    return dict(rows_permille=float(r[0]), cols_permille=float(r[1]), checker_permille=float(r[2]), tiles=len(rows))


def tile_records(frames, ticks, tiles, group, tile=128):
    """Per scored frame and eligible tile: the tile's own strongest 3-32 px repeat (period, direction, ratio, power)."""
    from live_sharp_eval import LUMA, spectrum_peaks

    win = np.hanning(tile)[:, None] * np.hanning(tile)[None]
    out = []
    for f, t, frame_tiles in zip(frames, ticks, tiles):
        y = f.astype(np.float32) @ LUMA
        for r, q in frame_tiles[group]:
            c = y[r:r + tile, q:q + tile]
            c = c - c.mean()
            power = np.abs(np.fft.fft2(c * win)) ** 2 / tile ** 2
            top = spectrum_peaks(power, top=1)["peaks"][0]
            out.append(dict(tick=int(t), y=int(r), x=int(q), group=group, **top))
    return out


def texture_per_plane(LD, student, teacher, ticks, covered, excluded):
    """Training texture loss on float RGB [T, H, W, 3] in [0, 1], reduced as in training: per plane (its frames),
    covered and gap tile groups averaged separately and summed, then the mean over planes."""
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
            per_plane.append(dict(plane=k, loss=float(sum(parts)), covered_tiles=int(groups[0].sum()),
                                  gap_tiles=int(groups[1].sum())))
    return dict(loss=float(np.mean([p["loss"] for p in per_plane])), planes=per_plane)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?")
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
    from live_sharp_eval import region_peaks, weave_scores

    D, CF, CFT, L, E = LD.D, LD.CF, LD.CFT, LD.L, LD.E
    signal.signal(signal.SIGUSR1, L.request_stop)
    a.out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    scorer = {n: sha256(here / n) for n in ("live_decoder_pair.py", "live_sharp_eval.py", "live_distill.py")}
    if L.sha256_file(Path(LD.TAE[0])) != LD.TAE[2]:
        raise ValueError("taew2_1 sha256 mismatch")
    live = D.build_live(a.out)
    tae = taehv.TAEHV(checkpoint_path=LD.TAE[0], arch_name=LD.TAE[1]).to(live.device, torch.bfloat16).eval()
    sprite = E.load_sprite()
    ego = sprite["alpha"] > 0
    ego_train = grown_ego(sprite["alpha"])
    held = HE.load_drives(sprite, E)
    teacher_z = HE.teacher_latents(held)
    cached = HE.teacher_rgb(held, teacher_z, L)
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

    checked = False
    for scene in a.drives:
        drive = held[scene]
        rgb, cov_ctrl = drive["variants"][True]
        cover = drive["variants"][False][1]
        n = len(rgb)
        late = np.arange(n)[n * 2 // 3:]
        z_t = [teacher_z[scene][:, :, k:k + 1] for k in range(teacher_z[scene].shape[2])]
        teacher_wan = wan_stream(z_t)[:n]
        parity = np.abs(teacher_wan[late].astype(np.float32) - cached[scene][late])
        sources = {"teacher": dict(wan=teacher_wan, tiny=tiny(z_t)[:n], latents=z_t,
                                   meta=dict(latent_sha256=sha256(HE.C2.HELD_BANK / f"chase-{scene}.pt")))}
        for item in a.ckpt:
            label, spec = item.split("=", 1)
            root, step = spec.rsplit(":", 1)
            ckpt = Path(root) / f"checkpoint-{int(step):05d}.pt"
            meta = dict(checkpoint=str(ckpt), checkpoint_sha256=sha256(ckpt))
            if report.get(f"{scene}/{label}", {}).get("meta") == meta | dict(scorer=scorer):
                continue
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            CFT.restore_lora(live.model, saved["lora"])
            del saved
            frames, _, latents = D.rollout(live, rgb, cov_ctrl, 0, need_latents=True)
            if not checked:
                again = D.rollout(live, rgb, cov_ctrl, 0)[0]
                report["determinism"] = dict(drive=scene, label=label, identical=bool(np.array_equal(again, frames)),
                                             max_abs=int(np.abs(again.astype(np.int16) - frames).max()))
                print("DETERMINISM", json.dumps(report["determinism"]), flush=True)
                checked = True
            sources[label] = dict(wan=frames[:n], tiny=tiny(latents)[:n], latents=latents, meta=meta)
        cover_late = cover[late]
        tiles = eligible_tiles(cover_late, ego)
        excluded = np.broadcast_to(ego_train[None], cover_late.shape).astype(np.float32)
        teacher_tiny_late = sources["teacher"]["tiny"][late]
        for label, src in sources.items():
            row = dict(meta=src["meta"] | dict(scorer=scorer), drive=scene, ticks=[int(late[0]), int(late[-1])])
            for dec in ("wan", "tiny"):
                f = src[dec][late]
                shown = f if f.dtype == np.uint8 else np.clip(np.round(f * 255), 0, 255).astype(np.uint8)
                rp = region_peaks(shown, cover_late, ego)
                row[dec] = dict(gap=rp["hole"], covered=rp["covered"], side_strip_weave=weave_scores(shown),
                                gap_tiles=tile_records(shown, late, tiles, "gap"),
                                side_tiles=tile_records(shown, late, tiles, "side"))
                if label != "teacher":
                    tf = teacher_tiny_late if dec == "tiny" else sources["teacher"]["wan"][late].astype(np.float32) / 255
                    sf = f if dec == "tiny" else f.astype(np.float32) / 255
                    row[dec]["texture"] = texture_per_plane(LD, sf, tf, late, cover_late.astype(np.float32), excluded)
            row["latent_alternation"] = {g: latent_alternation(src["latents"], late, tiles, g) for g in ("gap", "side")}
            if label == "teacher":
                row["wan_stream_vs_cached"] = dict(mean_abs=float(parity.mean()), max_abs=float(parity.max()))
            report[f"{scene}/{label}"] = row
            show = {dec: dict(gap=round(row[dec]["gap"].get("max_ratio", 0), 1),
                              strip=round(row[dec]["side_strip_weave"]["max"], 1),
                              texture=row[dec].get("texture", {}).get("loss")) for dec in ("wan", "tiny")}
            print("PAIR", scene, label, json.dumps(show), flush=True)
            L.atomic_json(report, path)
    print("PAIR_DONE", flush=True)


def self_test():
    assert [plane_of(t) for t in (0, 1, 4, 5, 8, 96)] == [0, 1, 1, 2, 2, 24]
    ego = np.zeros((480, 832), bool)
    ego[400:480, 300:520] = True
    cover = np.ones((1, 480, 832), bool)
    cover[:, 352:, :] = False
    t = eligible_tiles(cover, ego)[0]
    assert all(r == 352 for r, q in t["gap"]) and not any(q in (256, 384, 512) for r, q in t["gap"]), t["gap"]
    strip = side_strip(480, 832)
    assert t["side"] and all(strip[r:r + 128, q:q + 128].mean() >= .5 for r, q in t["side"])
    assert (0, 0) not in t["side"] and (128, 0) in t["side"] and (128, 384) not in t["side"]
    g = grown_ego(np.pad(np.ones((2, 2)), 10))
    assert g.sum() == (2 + 2 * EGO_MARGIN) ** 2
    print("SELFTEST PASS decoder pair: plane mapping (t + 3) // 4, eligible gap / side tiles, 4 px ego margin",
          flush=True)


if __name__ == "__main__":
    main()
