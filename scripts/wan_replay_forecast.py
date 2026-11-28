"""BILLED slice cost of slurm/wan_det_resume.sh forecast from records already on disk (council/review-20261128-2030-fable.md (a''):
the replay was never re-priced; submit only if the forecast is <= 1.0, Astra's hard cap). CPU, read-only. NEW file; it changes
nothing the replay's dry-run record binds.
Billed = everything after the outer heartbeat starts (the CPU test suite runs BEFORE it: outside the bill, inside the time limit):
  forecast_h = 1.15 x [ cold stage-in + 4 process start-ups (smoke, S, D1, D2) + restore check + 34 updates (smoke 2 + S 16 + D1 8
               + D2 8) + misc (memcheck / sweep / free / copy checks / final hashes) ] / 3600
  cold stage-in : the replay's file set (144 train drives + Wan, no dev: --val_every 0) at the measured /disk/scratch rates
                  (stage-rehearsal p1.json mb_s, the dry run's Wan-only stage, any --rate_mb_s given): best = fastest,
                  typical = median, worst = slowest
  start-up      : per fresh process, process_to_first_update_s - stage_in_s (the copy; a warm start keeps its re-hash) from every
                  startup record found (re-time timing.json, the control's A1 / A2, the old resume legs, the replay's own legs, any
                  --start_s given): best / typical / worst = min / median / max, each applied to all four processes
  updates       : best = the fastest measured per-update wall (production_loop.wall_s, logged e2e_s), typical = the slowest
                  measured, worst = max(slowest, the overfit's ~3.0 s + 0.05) (strict deterministic mode may be slower)
  restore       : measured restore seconds: control / replay job logs ("== HH:MM:SS restore" -> next "== " line); stand-alone
                  restore-check job logs (logs2/restore-dry-*.out: py.sbatch 'start' -> 'end' around a RESTORE_CHECK that ran); restore
                  records carrying their own timing; the dry run's restore PASS step wall_s; --restore_s: min / median / max
GO only if typical <= 1.0 (Astra's hard cap) AND worst <= 7.5 - ledger (mrv.wan_plan.Ledger over runs/wan_s1_ledger.jsonl, blank lines
skipped). --time suggestion = 1.15 x worst + the test suite + 10 min, never above 1:40. Any component with no measurement -> NO-GO.
Exit 0 GO, 1 NO-GO, 3 NO-GO (cannot forecast).
  python scripts/wan_replay_forecast.py      (defaults read the cluster paths of 28 Nov; see --help)
"""
import argparse, glob, json, math, os, re, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MARGIN, HARD_CAP_H, LEDGER_CAP_H, MAX_TIME_MIN = 1.15, 1.0, 7.5, 100
UPDATES = 2 + 16 + 8 + 8
PROCESSES = 4
PESSIMISTIC_UPDATE_S = 3.05                 # the overfit's last 500 updates on a busy saxa: 3.02 + 0.05 (Fable 20:30)


def jsonl(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path, errors="replace"):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def startups_of_run(run_dir):
    return [r["startup"] for r in jsonl(os.path.join(run_dir, "log.jsonl")) if isinstance(r.get("startup"), dict)]


def start_beyond_stage(su):
    p, s = su.get("process_to_first_update_s"), su.get("stage_in_s") or 0.0
    return round(p - s, 1) if isinstance(p, (int, float)) else None


def e2e_of_run(run_dir):
    return [r["e2e_s"] for r in jsonl(os.path.join(run_dir, "log.jsonl")) if isinstance(r.get("update"), int) and isinstance(r.get("e2e_s"), (int, float))]


def log_phase_seconds(job_log, name="restore"):
    """seconds from '== HH:MM:SS <name>' to the next '== HH:MM:SS ...' line (midnight wrap)"""
    if not job_log or not os.path.exists(job_log):
        return None
    lines = [m for m in (re.match(r"== (\d\d):(\d\d):(\d\d) (\S+)", l.strip()) for l in open(job_log, errors="replace")) if m]
    for i, m in enumerate(lines[:-1]):
        if m.group(4) == name:
            t = lambda x: int(x.group(1)) * 3600 + int(x.group(2)) * 60 + int(x.group(3))
            return (t(lines[i + 1]) - t(m)) % 86400
    return None


def restore_log_seconds(log):
    """a stand-alone restore-check job log (slurm/py.sbatch: 'start <date> on <host>' ... 'RESTORE_CHECK PASS|MISMATCH ...' ...
    'end <date> rc=<n>'): seconds from start to end, only when the check RAN (a COULD_NOT_RUN crash is not a restore time)"""
    if not log or not os.path.exists(log):
        return None
    t0 = t1 = None; ran = False
    for line in open(log, errors="replace"):
        m = re.search(r"(\d\d):(\d\d):(\d\d)", line)
        if line.startswith("start ") and m and t0 is None:
            t0 = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        elif line.startswith("RESTORE_CHECK PASS") or line.startswith("RESTORE_CHECK MISMATCH"):
            ran = True
        elif line.startswith("end ") and m and t0 is not None:
            t1 = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    return (t1 - t0) % 86400 if ran and t0 is not None and t1 is not None else None


def restore_record_seconds(path):
    """a restore.json with its own timing (wall_s / seconds / t_start + t_end), if the writer recorded one"""
    try:
        j = json.load(open(path))
    except Exception:  # noqa: BLE001
        return None
    if j.get("ran") is False:
        return None
    for k in ("wall_s", "seconds", "elapsed_s"):
        if isinstance(j.get(k), (int, float)):
            return float(j[k])
    if isinstance(j.get("t_start"), (int, float)) and isinstance(j.get("t_end"), (int, float)):
        return float(j["t_end"] - j["t_start"])
    return None


def ledger_hours(path):
    from mrv import wan_plan as WP
    return sum(WP.Ledger.charge_h(j) for j in WP.Ledger.read(path).values())


def gather(a):
    """-> measured samples + their sources (every number traceable to a file or an explicit flag)"""
    src = {"rates": [], "starts": [], "updates": [], "restores": []}
    rates, starts, upd, rst = [], [], [], []
    for f in a.rate_records:
        for p in glob.glob(f):
            j = json.load(open(p))
            if isinstance(j.get("mb_s"), (int, float)) and j.get("files"):
                rates.append(j["mb_s"]); src["rates"].append(f"{p}: {j['mb_s']}")
    for r in a.rate_mb_s:
        rates.append(r); src["rates"].append(f"--rate_mb_s {r}")
    for p in a.timing:
        if os.path.exists(p):
            j = json.load(open(p))
            su = j.get("startup") or {}
            v = start_beyond_stage(su)
            if v is not None:
                starts.append(v); src["starts"].append(f"{p}: {su.get('process_to_first_update_s')} - stage {su.get('stage_in_s')} = {v}")
            w = (j.get("production_loop") or {}).get("wall_s")
            if isinstance(w, (int, float)):
                upd.append(w); src["updates"].append(f"{p}: production_loop.wall_s {w}")
    for pat in a.runs:
        for d in sorted(glob.glob(pat)):
            for su in startups_of_run(d):
                v = start_beyond_stage(su)
                if v is not None:
                    starts.append(v); src["starts"].append(f"{d}: {su.get('process_to_first_update_s')} - stage {su.get('stage_in_s')} = {v} (cold {su.get('stage_cold')})")
            e = e2e_of_run(d)
            if e:
                upd.append(max(e)); src["updates"].append(f"{d}: max e2e_s {max(e)}")
    for s in a.start_s:
        starts.append(s); src["starts"].append(f"--start_s {s}")
    for lg in a.job_logs:
        for p in glob.glob(lg):
            v = log_phase_seconds(p, "restore")
            if v is not None:
                rst.append(v); src["restores"].append(f"{p}: restore {v} s")
    for pat in a.dryrun_records:
        for p in glob.glob(pat):
            try:
                j = json.load(open(p))
            except Exception:  # noqa: BLE001
                continue
            for s_ in j.get("steps") or []:
                if str(s_.get("name", "")).startswith("restore PASS") and isinstance(s_.get("wall_s"), (int, float)):
                    rst.append(s_["wall_s"]); src["restores"].append(f"{p}: {s_['name'][:40]} {s_['wall_s']} s")
    for pat in a.restore_logs:
        for p in sorted(glob.glob(pat)):
            v = restore_log_seconds(p)
            if v is not None:
                rst.append(v); src["restores"].append(f"{p}: start -> end around a RESTORE_CHECK that ran = {v} s")
    for pat in a.restore_records:
        for p in sorted(glob.glob(pat)):
            v = restore_record_seconds(p)
            if v is not None:
                rst.append(v); src["restores"].append(f"{p}: {v} s")
    for s in a.restore_s:
        rst.append(s); src["restores"].append(f"--restore_s {s}")
    stage_bytes = a.stage_gb * 1e9 if a.stage_gb else None
    if stage_bytes is None and a.manifest and os.path.exists(a.manifest):
        from mrv import wan_stage as WS
        man, _ = WS.load_manifest(a.manifest)
        stage_bytes = WS.staged_bytes(man, sorted((man.get("split") or {}).get("train") or []), man["roots"], bool(man.get("use_tokens", True)), True)
        src["stage_bytes"] = f"{a.manifest}: 144 train drives + Wan (no dev) = {stage_bytes / 1e9:.2f} GB"
    elif stage_bytes:
        src["stage_bytes"] = f"--stage_gb {a.stage_gb}"
    return {"rates": rates, "starts": starts, "updates": upd, "restores": rst, "stage_bytes": stage_bytes, "misc_s": a.misc_s, "tests_s": a.tests_s}, src


def forecast(m, ledger_h, margin=MARGIN):
    miss = [k for k in ("rates", "starts", "updates", "restores") if not m.get(k)] + ([] if m.get("stage_bytes") else ["stage_bytes"])
    if miss:
        return {"decision": "NO-GO", "why": f"cannot forecast: no measurement of {miss}", "exit": 3, "ledger_h": ledger_h}
    rate = {"best": max(m["rates"]), "typical": statistics.median(m["rates"]), "worst": min(m["rates"])}
    start = {"best": min(m["starts"]), "typical": statistics.median(m["starts"]), "worst": max(m["starts"])}
    upd = {"best": min(m["updates"]), "typical": max(m["updates"]), "worst": max(max(m["updates"]), PESSIMISTIC_UPDATE_S)}
    rst = {"best": min(m["restores"]), "typical": statistics.median(m["restores"]), "worst": max(m["restores"])}
    out = {}
    for c in ("best", "typical", "worst"):
        parts = {"stage_in_s": m["stage_bytes"] / (rate[c] * 1e6), "startups_s": PROCESSES * start[c], "restore_s": rst[c],
                 "updates_s": UPDATES * upd[c], "misc_s": m["misc_s"]}
        out[c] = {"slice_h": round(margin * sum(parts.values()) / 3600, 3), "parts_s": {k: round(v, 1) for k, v in parts.items()},
                  "inputs": {"rate_mb_s": rate[c], "start_s": start[c], "update_s": upd[c], "restore_s": rst[c]}}
    left = LEDGER_CAP_H - ledger_h
    go = out["typical"]["slice_h"] <= HARD_CAP_H and out["worst"]["slice_h"] <= left
    tmin = min(MAX_TIME_MIN, math.ceil(out["worst"]["slice_h"] * 60 + m["tests_s"] / 60 + 10))
    why = []
    if out["typical"]["slice_h"] > HARD_CAP_H:
        why.append(f"typical {out['typical']['slice_h']} > Astra's hard cap {HARD_CAP_H}")
    if out["worst"]["slice_h"] > left:
        why.append(f"worst {out['worst']['slice_h']} > {LEDGER_CAP_H} - ledger {ledger_h:.4f} = {left:.4f}")
    return {"decision": "GO" if go else "NO-GO", **{c: out[c] for c in out}, "ledger_h": round(ledger_h, 4), "left_h": round(left, 4),
            "time_limit": f"{tmin // 60}:{tmin % 60:02d}:00", "time_limit_capped": tmin == MAX_TIME_MIN, "why": why or ["typical <= 1.0 and worst fits"],
            "exit": 0 if go else 1}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--rate_records", nargs="*", default=["runs/stage_rehearsal_3757644/p1.json", "runs/dryrun/work_*/stage_wan.json"])
    p.add_argument("--rate_mb_s", nargs="*", type=float, default=[])
    p.add_argument("--timing", nargs="*", default=["runs/wan_timing_3757153/timing.json"])
    p.add_argument("--runs", nargs="*", default=["runs/wan_ctest_ctlA1_3757463", "runs/wan_ctest_ctlA2_3757463", "runs/wan_ctest_resA_3757188",
                                                 "runs/wan_ctest_resB_3757188", "runs/wan_ctest_det*_*"])
    p.add_argument("--start_s", nargs="*", type=float, default=[])
    p.add_argument("--job_logs", nargs="*", default=["logs2/wan-resctl-*.out", "logs2/wan-det-*.out"])
    p.add_argument("--dryrun_records", nargs="*", default=["runs/dryrun/*.json"])
    p.add_argument("--restore_logs", nargs="*", default=["logs2/restore-dry-*.out"], help="stand-alone restore-check job logs (py.sbatch)")
    p.add_argument("--restore_records", nargs="*", default=["runs/restore_dryrun/restore.json", "runs/wan_resume_control_*/restore.json",
                                                            "runs/wan_det_resume_*/restore.json"])
    p.add_argument("--restore_s", nargs="*", type=float, default=[])
    p.add_argument("--manifest", default="data/wan_manifest_v1.json"); p.add_argument("--stage_gb", type=float, default=0.0)
    p.add_argument("--misc_s", type=float, default=120.0, help="memcheck, sweep, free check, two copy checks, final hashes (assumed)")
    p.add_argument("--tests_s", type=float, default=900.0, help="the in-job CPU suite: outside the bill, inside --time")
    p.add_argument("--ledger", default="runs/wan_s1_ledger.jsonl"); p.add_argument("--ledger_h", type=float, default=None)
    p.add_argument("--out", default="runs/wan_replay_forecast.json")
    a = p.parse_args(argv)
    m, src = gather(a)
    lh = a.ledger_h if a.ledger_h is not None else ledger_hours(a.ledger)
    rec = forecast(m, lh)
    rec.update(sources=src, samples={k: m[k] for k in ("rates", "starts", "updates", "restores")}, stage_gb=round((m["stage_bytes"] or 0) / 1e9, 2),
               ledger_source="--ledger_h" if a.ledger_h is not None else a.ledger)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(rec, open(a.out, "w"), indent=1, default=str)
    if "best" in rec:
        print(f"REPLAY_FORECAST {rec['decision']} best {rec['best']['slice_h']} / typical {rec['typical']['slice_h']} / worst {rec['worst']['slice_h']} slice-h "
              f"(ledger {rec['ledger_h']}, left {rec['left_h']}; --time {rec['time_limit']}) {'; '.join(rec['why'])}")
    else:
        print("REPLAY_FORECAST", rec["decision"], rec["why"])
    return rec["exit"]


if __name__ == "__main__":
    sys.exit(main())
