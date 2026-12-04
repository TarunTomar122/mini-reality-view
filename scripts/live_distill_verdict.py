"""Judge distillation control swaps against update 0, using paired current-control changes."""
import argparse
import json
from pathlib import Path


CUTS = ("14", "23")
HISTORIES = ("oracle", "free")
MIN_EXTRA_DROP = 2.0


def paired_swap(report, baseline):
    result = {}
    for plane in CUTS:
        scores = report["control_swap"][plane]["scores"]
        zero = baseline["control_swap"][plane]["scores"]
        result[plane] = {}
        for history in HISTORIES:
            original, swapped = scores[history], scores[f"{history}_swap"]
            zero_original, zero_swapped = zero[history], zero[f"{history}_swap"]
            zero_drop = zero_original["vs_swapped"] - zero_swapped["vs_swapped"]
            drop = original["vs_swapped"] - swapped["vs_swapped"]
            extra = drop - zero_drop
            preference_margin = swapped["vs_original"] - swapped["vs_swapped"]
            result[plane][history] = {
                "before": original["vs_swapped"],
                "after": swapped["vs_swapped"],
                "drop": drop,
                "step0_drop": zero_drop,
                "extra_drop": extra,
                "preference_margin": preference_margin,
                "prefers_swap": preference_margin > 0,
                "passes": drop > 0 and extra >= MIN_EXTRA_DROP and preference_margin > 0,
            }
    return result


def self_test():
    def fake(orig, swapped):
        return {"control_swap": {cut: {"scores": {
            key: value for history in HISTORIES for key, value in (
                (history, dict(vs_original=35, vs_swapped=orig)),
                (f"{history}_swap", dict(vs_original=35, vs_swapped=swapped)),
            )
        }} for cut in CUTS}}

    zero = fake(60, 59)
    ignored = paired_swap(fake(39, 38), zero)
    assert all(not item["passes"] for plane in ignored.values() for item in plane.values())
    followed = paired_swap(fake(60, 30), zero)
    assert all(item["passes"] for plane in followed.values() for item in plane.values())
    print("SELFTEST PASS paired drop and swapped-drive preference")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("eval_root", type=Path, nargs="?")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.eval_root is None:
        p.error("expected the directory containing 00000, 00150 and 00300")
    reports = {}
    for step in (0, 150, 300):
        path = a.eval_root / f"{step:05d}" / "report.json"
        if path.is_file():
            reports[step] = json.loads(path.read_text())
    if 0 not in reports:
        raise SystemExit("update-0 report is required for the paired comparison")
    result = {}
    for step, report in reports.items():
        swaps = paired_swap(report, reports[0])
        result[step] = {
            "late_covered_mae": report["two_seed_means"],
            "late_numeric_pass": report["numeric_pass"],
            "causality_pass": report["causality_pass"],
            "swaps": swaps,
            "paired_swap_pass": all(row["passes"] for plane in swaps.values() for row in plane.values()),
        }
        shadow = {f"{scene}/{seed}": {label: round(v, 2) for label, v in row["shadow_contrast"].items()}
                  for scene, seeds in report["drives"].items() for seed, row in seeds.items() if "shadow_contrast" in row}
        if shadow:   # contact-shadow check (live_distill.shadow_hook): the trained layer must reach the gate
            gate = next(row["shadow_gate"] for seeds in report["drives"].values() for row in seeds.values()
                        if "shadow_gate" in row)
            result[step]["shadow_contrast"] = shadow
            result[step]["shadow_pass"] = all(v[f"Update {step}"] >= gate for v in shadow.values() if f"Update {step}" in v)
            # Stricter: at least half of CausVid's own contrast on the same drive (a dark smear can pass 15 levels).
            ratios = [v[f"Update {step}"] / v["CausVid"] for v in shadow.values() if f"Update {step}" in v and v["CausVid"] > 0]
            result[step]["shadow_ratio_min"] = min(ratios) if ratios else None
            result[step]["shadow_pass_strict"] = bool(ratios) and min(ratios) >= .5
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
