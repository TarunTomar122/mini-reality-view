"""OFFLINE DIAGNOSTIC ONLY, NOT FOR LIVE INFERENCE: a gap-only weave filter on saved (Wan-decoded) frames. It picks
its frequencies from the same drive's teacher and late (future) frames, and its feathered mask also alters covered
pixels next to the gaps; both are invalid in a causal live renderer. Result (live-sharp): no visible gain, dropped.
Reviving it would need frequencies frozen on separate calibration drives or estimated from current/past frames only,
a hard gap mask after feathering, and a test that changing future frames leaves earlier output identical.

1. Locate the drive's offending repeats with the reviewed gap search (live_sharp_eval.region_peaks, hole tiles,
   late third): the top peaks (period, direction) that are not in the offline teacher's own gap spectrum.
2. Per frame, notch exactly those frequencies (and their mirrors) with narrow Gaussian notches in the full-frame 2-D
   FFT of each colour channel, and blend the filtered frame in only on gap pixels (not covered by the splat control,
   not our car; mask feathered by a few px). Covered pixels and our car are untouched.
3. Score the displayed result (gap and covered peaks, gap edge contrast vs the teacher for smearing, gap
   frame-to-frame change for flicker) before and after.

    live_gap_filter.py OUT --drive SCENE CONTROL.npz TEACHER.npz LIVE.npz [--drive ...] --sprite SPRITE.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from live_sharp_eval import LUMA, edge_stats, region_peaks, weave_scores

NOTCH_SIGMA = .0025     # cycles/px: about 2 full-frame FFT bins across at 832 px
REFINE = .012           # cycles/px: search radius around a tile-spectrum peak (its bins are 1/128 wide)
FEATHER = 3.0           # px


def gap_mask(coverage, ego, feather=FEATHER):
    """Soft gap weights [T, H, W] in [0, 1]: not covered and not our car, edges feathered."""
    from scipy.ndimage import gaussian_filter

    hard = (~coverage & ~ego[None]).astype(np.float32)
    return np.stack([gaussian_filter(m, feather) for m in hard]) * hard.max()


def remove_tones(frames, mask, freqs, tile=64, hop=32):
    """Fit and subtract the located repeats locally: in overlapping 64 px tiles (hop 32), a weighted least-squares fit
    of cos/sin at each frequency (global phase) to every colour channel, weights = Hann window x gap mask; the fitted
    pattern is overlap-added with the same window and removed only where `mask` (soft gap weights) allows.
    frames [T, H, W, 3] uint8, mask [T, H, W] -> float32 frames."""
    t, h, w, _ = frames.shape
    if not freqs:
        return frames.astype(np.float32)
    yy, xx = np.mgrid[:h, :w].astype(np.float64)
    basis = []
    for a, b in freqs:
        phase = 2 * np.pi * (a * yy + b * xx)
        basis += [np.cos(phase), np.sin(phase)]
    basis = np.stack(basis).astype(np.float32)                               # [K, H, W]
    win = (np.hanning(tile)[:, None] * np.hanning(tile)[None]).astype(np.float32)
    rows = list(range(0, h - tile + 1, hop)) + ([h - tile] if (h - tile) % hop else [])
    cols = list(range(0, w - tile + 1, hop)) + ([w - tile] if (w - tile) % hop else [])
    out = frames.astype(np.float32)
    for i in range(t):
        x = out[i]
        tone = np.zeros_like(x)
        norm = np.zeros((h, w), np.float32)
        for r in rows:
            for c in cols:
                wt = win * mask[i, r:r + tile, c:c + tile]
                norm[r:r + tile, c:c + tile] += win
                if wt.sum() < 50:
                    continue
                B = basis[:, r:r + tile, c:c + tile].reshape(len(basis), -1)        # [K, P]
                W = wt.reshape(-1)
                X = x[r:r + tile, c:c + tile].reshape(-1, 3)
                X = X - (W[:, None] * X).sum(0) / W.sum()
                G = (B * W) @ B.T + 1e-3 * np.eye(len(B), dtype=np.float32)
                coef = np.linalg.solve(G, (B * W) @ X)                               # [K, 3]
                tone[r:r + tile, c:c + tile] += (B.T @ coef).reshape(tile, tile, 3) * win[..., None]
        out[i] = x - mask[i][..., None] * tone / np.maximum(norm, 1e-3)[..., None]
    return out


def notch_filter(frames, freqs, sigma=NOTCH_SIGMA):
    """Remove narrow bands at the given (fy, fx) cycles/px and their mirrors from every frame [T, H, W, 3]."""
    t, h, w, _ = frames.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None]
    keep = np.ones((h, w), np.float32)
    for a, b in freqs:
        for sa, sb in ((a, b), (-a, -b)):
            keep *= 1 - np.exp(-((fy - sa) ** 2 + (fx - sb) ** 2) / (2 * sigma ** 2))
    out = np.empty_like(frames, dtype=np.float32)
    for i in range(t):
        out[i] = np.real(np.fft.ifft2(np.fft.fft2(frames[i].astype(np.float32), axes=(0, 1)) * keep[..., None],
                                      axes=(0, 1)))
    return out


def refine(frames, mask, freq, radius=REFINE):
    """The exact frequency of a repeat located on the coarse tile spectrum: the strongest bin of the full-frame gap
    spectrum (luminance on gap pixels, averaged over frames) within `radius` of `freq`."""
    y = frames.astype(np.float32) @ LUMA
    g = (y - y[mask].mean()) * mask
    power = (np.abs(np.fft.fft2(g)) ** 2).mean(0)
    fy, fx = np.fft.fftfreq(y.shape[1])[:, None], np.fft.fftfreq(y.shape[2])[None]
    near = ((fy - freq[0]) ** 2 + (fx - freq[1]) ** 2) <= radius ** 2
    i = np.unravel_index(np.argmax(np.where(near, power, -1)), power.shape)
    return float(fy[i[0], 0]), float(fx[0, i[1]])


def offending(student_peaks, teacher_peaks, top=3, near=.15):
    """Dominant student gap peaks (ratio >= 8 and >= 0.3x the strongest; sidelobes of a strong peak are skipped) whose
    period/direction is not also a teacher gap peak -> coarse [(fy, fx)]."""
    out = []
    floor = max(8.0, .3 * student_peaks[0]["ratio"])
    for p in student_peaks[:top]:
        if p["ratio"] < floor:
            continue
        clash = any(abs(p["period_px"] - q["period_px"]) / q["period_px"] < near
                    and abs(((p["direction_deg"] - q["direction_deg"]) + 90) % 180 - 90) < 10 for q in teacher_peaks)
        if not clash:
            r = 1 / p["period_px"]
            th = np.radians(p["direction_deg"])
            out.append((float(r * np.sin(th)), float(r * np.cos(th))))
    return out


def gap_change(frames, mask):
    """Mean frame-to-frame luminance change on gap pixels (flicker)."""
    y = frames.astype(np.float32) @ LUMA
    m = (mask[1:] > .5) & (mask[:-1] > .5)
    return float(np.abs(np.diff(y, axis=0))[m].mean())


def run_drive(scene, control, teacher, live, ego):
    cov = np.load(control)["coverage"]
    t_rgb = np.load(teacher)["rgb"]
    s_rgb = np.load(live)["rgb"]
    n = min(len(cov), len(t_rgb), len(s_rgb))
    late = np.arange(n)[n * 2 // 3:]
    cov, t_rgb, s_rgb = cov[:n], t_rgb[:n], s_rgb[:n]
    before = region_peaks(s_rgb[late], cov[late], ego)
    teacher_rp = region_peaks(t_rgb[late], cov[late], ego)
    hard = ~cov & ~ego[None]
    freqs = [refine(s_rgb[late], hard[late], f) for f in offending(before["hole"]["peaks"], teacher_rp["hole"]["peaks"])]
    mask = gap_mask(cov, ego)
    shown = np.clip(remove_tones(s_rgb, mask, freqs), 0, 255).round().astype(np.uint8)
    after = region_peaks(shown[late], cov[late], ego)
    hole = (~cov & ~ego[None])
    report = dict(
        notched=[dict(fy=a, fx=b, period_px=float(1 / np.hypot(a, b)), direction_deg=float(np.degrees(np.arctan2(a, b))))
                 for a, b in freqs],
        hole_peaks_before=before["hole"], hole_peaks_after=after["hole"], hole_peaks_teacher=teacher_rp["hole"],
        covered_top_before=before["covered"].get("max_ratio"), covered_top_after=after["covered"].get("max_ratio"),
        weave_before=weave_scores(s_rgb[late]), weave_after=weave_scores(shown[late]),
        hole_edges_before=edge_stats(s_rgb[late], t_rgb[late], hole[late]),
        hole_edges_after=edge_stats(shown[late], t_rgb[late], hole[late]),
        hole_flicker_before=gap_change(s_rgb[late], mask[late]), hole_flicker_after=gap_change(shown[late], mask[late]),
        hole_flicker_teacher=gap_change(t_rgb[late], mask[late]),
        changed_pixels_mean=float(np.abs(shown.astype(np.float32) - s_rgb)[late].mean()))
    return report, shown


def self_test():
    rng = np.random.default_rng(0)
    h, w = 480, 832
    yy, xx = np.mgrid[:h, :w]
    base = np.clip(110 + rng.normal(0, 10, (4, h, w)), 0, 255)
    weave = 14 * np.cos(2 * np.pi * (yy * np.sin(np.radians(34)) + xx * np.cos(np.radians(34))) / 4.4)
    cov = np.zeros((4, h, w), bool)
    cov[:, :, :416] = True                                  # left half covered, right half gap
    ego = np.zeros((h, w), bool)
    frames = base.copy()
    frames[:, :, 416:] += weave[None, :, 416:]
    frames = np.clip(frames, 0, 255).astype(np.uint8)[..., None].repeat(3, -1)
    before = region_peaks(frames, cov, ego)["hole"]
    assert before["max_ratio"] > 20 and abs(before["peaks"][0]["period_px"] - 4.4) < .4, before["peaks"][0]
    coarse = offending(before["peaks"], [dict(period_px=50.0, direction_deg=0.0, ratio=1.0)])
    assert len(coarse) == 1, coarse
    freqs = [refine(frames, ~cov & ~ego[None], f) for f in coarse]
    true = (np.sin(np.radians(34)) / 4.4, np.cos(np.radians(34)) / 4.4)
    assert np.hypot(freqs[0][0] - true[0], freqs[0][1] - true[1]) < .0015, (freqs, true)
    mask = gap_mask(cov, ego)
    shown = np.clip(remove_tones(frames, mask, freqs), 0, 255).round().astype(np.uint8)
    after = region_peaks(shown, cov, ego)["hole"]
    assert after["max_ratio"] < 6, after["peaks"][0]
    assert np.array_equal(shown[:, :, :400], frames[:, :, :400])          # covered pixels away from the edge untouched
    print("SELFTEST PASS gap notch: 4.4 px weave located and removed in the gap, covered pixels untouched", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--drive", nargs=4, action="append", metavar=("SCENE", "CONTROL", "TEACHER", "LIVE"))
    p.add_argument("--sprite", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    ego = np.load(a.sprite)["alpha"] > 0
    a.out.mkdir(parents=True, exist_ok=True)
    reports = {}
    for scene, control, teacher, live in a.drive:
        reports[scene], shown = run_drive(scene, control, teacher, live, ego)
        np.savez_compressed(a.out / f"filtered-{scene}.npz", rgb=shown)
        r = reports[scene]
        print(scene, "notched", [(round(x["period_px"], 2), round(x["direction_deg"])) for x in r["notched"]],
              "| gap top before", round(r["hole_peaks_before"]["max_ratio"], 1), "after", round(r["hole_peaks_after"]["max_ratio"], 1),
              "teacher", round(r["hole_peaks_teacher"]["max_ratio"], 1),
              "| gap edge contrast", round(r["hole_edges_before"]["edge_contrast"], 3), "->", round(r["hole_edges_after"]["edge_contrast"], 3),
              "| gap flicker", round(r["hole_flicker_before"], 2), "->", round(r["hole_flicker_after"], 2),
              "(teacher", round(r["hole_flicker_teacher"], 2), ") | mean change", round(r["changed_pixels_mean"], 2), flush=True)
    (a.out / "gap_filter.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
