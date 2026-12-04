"""Audit continuous 97-frame training drives for the scale run with the pilot's exact rules, past the pilot's twenty.

Same candidate order (random.Random(0) over the pairs2 manifest), the same continuity and join checks and the same
late photo-trust rule as live_roll.audit; only the stopping count differs. Candidates are checked in parallel, but
the results are applied in the original order, so the selection equals the sequential audit's."""
import argparse
from collections import Counter
import json
from multiprocessing import Pool
import os
import random

import numpy as np

import live_distill2_common as C2
import live_roll as R

CF = R.CF


def inspect(clips):
    reason = R.continuity_error(R.checked_metadata(clips))
    if reason is not None:
        return reason, None
    row = {"scene": clips[0]["scene"], "clips": [c["clip"] for c in clips],
           "dense": sum(c["dense_count"] for c in clips) / len(clips)}
    rgb, cover, _, trust = R.source_arrays(row["clips"], include_photo=False)
    if not R.good_controls(rgb, cover):
        return "control_jump", None
    fractions = [float(R.trusted_cells(trust[CF.chunk_ticks(k)]).mean()) for k in range(R.PLANES)]
    return None, row | {"fraction_by_plane": fractions}


def audit(target, minimum, workers):
    possible = list(R.candidates())
    random.Random(0).shuffle(possible)
    print(f"AUDIT manifest has {len(possible)} candidates over {len({c[0]['scene'] for c in possible})} drives",
          flush=True)
    inspected, accepted, sampled, counts = [], [], set(), Counter()
    position = 0
    with Pool(workers) as pool:
        while position < len(possible) and len(inspected) < target:
            batch = []
            while position < len(possible) and len(batch) < 4 * workers:
                if possible[position][0]["scene"] not in sampled:
                    batch.append(possible[position])
                position += 1
            for clips, (reason, row) in zip(batch, pool.map(inspect, batch)):
                scene = clips[0]["scene"]
                if scene in sampled or len(inspected) == target:
                    continue
                counts["timeline_checked"] += 1
                if reason is not None:
                    counts[reason] += 1
                    continue
                sampled.add(scene)
                inspected.append(row)
                late = float(np.mean(row["fraction_by_plane"][21:]))
                if late >= R.MIN_LATE_TRUST:
                    accepted.append(row)
                print(f"AUDIT scene={scene} checked={counts['timeline_checked']} inspected={len(inspected)} "
                      f"late_trust={late:.4%}", flush=True)
    pilot = json.loads(C2.PILOT_AUDIT.read_text())
    same_start = [r["scene"] for r in inspected[:len(pilot["inspected"])]] == [r["scene"] for r in pilot["inspected"]]
    means = np.mean([r["fraction_by_plane"] for r in inspected], axis=0).tolist() if inspected else []
    held = R.P.held_out() | set(C2.EVAL_DRIVES) | set(C2.heldout_candidates())
    if any(r["scene"] in held for r in inspected):
        raise RuntimeError("a held-out drive reached the training audit")
    passed = len(inspected) >= minimum
    report = dict(status="pass" if passed else "insufficient_sequences",
                  candidate_runs=len(possible), target=target, minimum=minimum, continuity=counts,
                  pilot_prefix_identical=same_start, inspected=inspected, mean_photo_fraction_by_plane=means,
                  training_sequences=accepted, min_late_trust=R.MIN_LATE_TRUST)
    C2.atomic_json(report, C2.AUDIT)
    print("AUDIT", json.dumps({k: v for k, v in report.items()
                               if k not in ("inspected", "training_sequences", "mean_photo_fraction_by_plane")}),
          f"inspected={len(inspected)} photo_sequences={len(accepted)}", flush=True)
    if not passed:
        raise RuntimeError(f"scale audit failed: {report['status']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=int, default=180, help="inspected drives (about 80%% survive the chase export)")
    p.add_argument("--minimum", type=int, default=160)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = p.parse_args()
    if C2.AUDIT.is_file():
        raise SystemExit(f"{C2.AUDIT} exists; the bank identity depends on it, so it is never rewritten")
    audit(a.target, a.minimum, a.workers)


if __name__ == "__main__":
    main()
