"""GO / NO-GO for the reuse control (forks) from the deterministic replay's OWN measured times (council/review-20261128-1930-fable.md
(a3), replacing resume-r2's fixed 0.75 slice-h threshold). CPU, read-only. NEW file.
  forecast_h = 1.15 x [ Wan stage + restore + 93.5 GB stage-in + 4 x (slower of the replay's two warm starts + 8 updates) ] / 3600
    Wan stage   = Wan bytes (manifest "wan" files) / the replay's measured cold stage-in rate (smoke leg's startup record, cold)
    restore     = the replay job log: "== HH:MM:SS restore" -> the next "== HH:MM:SS D1" line
    93.5 GB     = the control's train-drive stage (144 drives + Wan, as Fable fixed it) at the same measured rate
    warm start  = max(D1, D2) startup process_to_first_update_s (fresh restart processes reusing the stage)
    8 updates   = 8 x the slowest per-update e2e_s logged by S / D1 / D2
  GO only if forecast_h <= cap (7.5) - ledger (mrv.wan_plan.Ledger.read + charge_h over runs/wan_s1_ledger.jsonl, blank lines
  skipped) AND the time limit below <= the same hours left (guard 23:30 M2: slurm/wan_resume_control.sh refuses itself unbilled when
  its own limit exceeds 7.5 - ledger, so a GO here is a job that will start). Any measurement missing -> NO-GO (exit 3).
  Time limit (Fable 23:30 blocker 2, applied to the forks as to the replay; it used to be the billed figure alone, which left no room
  for the CPU suite and the checks the job runs inside its allocation before the heartbeat) = the billed forecast (already x1.15)
  + 1.15 x (--tests_s 1,022 s, the slowest CPU suite measured + --pre_s 180 s: pin loop, dry-run check, reuse check, memcheck, sweep,
  free, budget check) + 10 min, rounded up to the minute.
Exit 0 GO, 1 NO-GO, 3 NO-GO (cannot forecast).
  python scripts/wan_fork_forecast.py --replay_job <job> [--job_log logs2/wan-det-<job>.out] [--out runs/wan_fork_forecast_<job>.json]
"""
import argparse, json, math, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARGIN, CAP_H, STAGE_GB, FORKS, UPDATES = 1.15, 7.5, 93.5, 4, 8
TESTS_S, PRE_S, PAD_MIN = 1022.0, 180.0, 10


def jsonl(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if not line:          # blank lines (every writer here starts each record with a newline)
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def startup(run_dir):
    s = [r["startup"] for r in jsonl(os.path.join(run_dir, "log.jsonl")) if isinstance(r.get("startup"), dict)]
    return s[-1] if s else None


def last_e2e(run_dir):
    v = [r.get("e2e_s") for r in jsonl(os.path.join(run_dir, "log.jsonl")) if isinstance(r.get("update"), int) and isinstance(r.get("e2e_s"), (int, float))]
    return max(v) if v else None


def restore_seconds(job_log):
    """seconds between the replay's "== HH:MM:SS restore" and the next "== HH:MM:SS D1" line (midnight wrap handled)"""
    if not job_log or not os.path.exists(job_log):
        return None
    t = {}
    for line in open(job_log, errors="replace"):
        m = re.match(r"== (\d\d):(\d\d):(\d\d) (restore|D1)\s*$", line.strip())
        if m and m.group(4) not in t:
            t[m.group(4)] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    if "restore" not in t or "D1" not in t:
        return None
    return (t["D1"] - t["restore"]) % 86400


def ledger_hours(path, now=None):
    from mrv import wan_plan as WP
    return sum(WP.Ledger.charge_h(j, now) for j in WP.Ledger.read(path).values())


def time_limit(fc_h, tests_s=TESTS_S, pre_s=PRE_S, margin=MARGIN, pad_min=PAD_MIN):
    """the billed forecast + margin x the unbilled work inside the allocation + a flat pad, rounded up to the minute -> (minutes, text)"""
    mins = int(math.ceil(fc_h * 60 + margin * (tests_s + pre_s) / 60 + pad_min - 1e-9))
    return mins, f"{mins // 60}:{mins % 60:02d}:00"


def forecast(m, ledger_h, cap=CAP_H, margin=MARGIN, stage_gb=STAGE_GB, tests_s=TESTS_S, pre_s=PRE_S):
    """m: measured {rate_mb_s, wan_bytes, restore_s, warm_s, per_update_s} -> record with GO / NO-GO"""
    missing = [k for k in ("rate_mb_s", "wan_bytes", "restore_s", "warm_s", "per_update_s")
               if not isinstance(m.get(k), (int, float)) or isinstance(m.get(k), bool) or not math.isfinite(m[k]) or m[k] < 0 or (k == "rate_mb_s" and m[k] == 0)]
    left = cap - ledger_h
    if missing:
        return {"decision": "NO-GO", "why": f"cannot forecast: {missing} not measured", "measured": m, "ledger_h": ledger_h, "left_h": left, "exit": 3}
    rate = m["rate_mb_s"] * 1e6
    parts = {"wan_stage_s": m["wan_bytes"] / rate, "restore_s": m["restore_s"], "stage_in_s": stage_gb * 1e9 / rate,
             "forks_s": FORKS * (m["warm_s"] + UPDATES * m["per_update_s"])}
    base = sum(parts.values())
    fc = margin * base / 3600
    tl_min, tl = time_limit(fc, tests_s, pre_s, margin)
    fits, tl_fits = fc <= left, tl_min / 60 <= left + 1e-9
    go = fits and tl_fits
    why = ("fits" if fits else "does not fit") + f" under {cap} - {ledger_h:.4f} = {left:.4f} slice-h"
    if fits and not tl_fits:
        why += f"; but the time limit {tl} ({tl_min / 60:.3f} h, incl. the in-allocation CPU suite and checks) does not: the job would refuse itself unbilled"
    return {"decision": "GO" if go else "NO-GO", "forecast_h": round(fc, 4), "base_s": round(base, 1), "parts_s": {k: round(v, 1) for k, v in parts.items()},
            "margin": margin, "cap_h": cap, "ledger_h": round(ledger_h, 4), "left_h": round(left, 4), "measured": m,
            "time_limit": tl, "time_limit_min": tl_min, "time_limit_inputs": {"tests_s": tests_s, "pre_s": pre_s, "pad_min": PAD_MIN},
            "why": why, "exit": 0 if go else 1}


def measure(root, job, job_log, manifest):
    sm, d1, d2, s = (f"{root}/wan_ctest_det{k}_{job}" for k in ("smoke", "D1", "D2", "S"))
    su = startup(sm) or {}
    w = [x.get("process_to_first_update_s") for x in (startup(d1) or {}, startup(d2) or {})]
    pu = [last_e2e(x) for x in (s, d1, d2)]
    wan_bytes = None
    if manifest and os.path.exists(manifest):
        wan_bytes = sum(int(e["size"]) for e in ((json.load(open(manifest)).get("wan") or {}).get("files") or {}).values()) or None
    return {"rate_mb_s": su.get("stage_mb_s") if su.get("stage_cold") else None, "smoke_stage_cold": su.get("stage_cold"),
            "replay_stage_total_bytes": su.get("stage_total_bytes"), "wan_bytes": wan_bytes, "restore_s": restore_seconds(job_log),
            "warm_s": max(w) if all(isinstance(x, (int, float)) for x in w) else None, "warm_starts_s": w,
            "per_update_s": max(pu) if all(isinstance(x, (int, float)) for x in pu) else None, "per_update_by_leg": pu}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--replay_job", required=True); p.add_argument("--root", default="runs"); p.add_argument("--job_log", default="")
    p.add_argument("--ledger", default="runs/wan_s1_ledger.jsonl"); p.add_argument("--manifest", default="data/wan_manifest_v1.json")
    p.add_argument("--cap", type=float, default=CAP_H); p.add_argument("--out", default="")
    p.add_argument("--tests_s", type=float, default=TESTS_S); p.add_argument("--pre_s", type=float, default=PRE_S)
    a = p.parse_args(argv)
    m = measure(a.root, a.replay_job, a.job_log or f"logs2/wan-det-{a.replay_job}.out", a.manifest)
    rec = forecast(m, ledger_hours(a.ledger), a.cap, tests_s=a.tests_s, pre_s=a.pre_s)
    rec["priced_at_utc"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    rec["replay_job"] = a.replay_job
    out = a.out or f"{a.root}/wan_fork_forecast_{a.replay_job}.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(rec, open(out, "w"), indent=1, default=str)
    print("FORK_FORECAST", rec["decision"], json.dumps({k: rec.get(k) for k in ("forecast_h", "left_h", "ledger_h", "time_limit", "parts_s", "why")}, default=str))
    return rec["exit"]


if __name__ == "__main__":
    sys.exit(main())
