"""Mechanical stops for the two billed S1 gate jobs (guard 23:30 M1 + M2; council/review-20261128-2330-guard.md). CPU, read-only.
NEW file. Both checks run inside the slurm script, so they bind to the job that is actually running:
  budget  (M2; slurm/wan_det_resume.sh + slurm/wan_resume_control.sh, BEFORE the billed heartbeat): the job's OWN Slurm time limit
          (squeue -h -j <job> -o %l, or --time_limit for tests) must be <= the S1 budget left = --cap (7.5, the owner's total) - the
          S1 ledger (mrv.wan_plan.Ledger.read + charge_h over runs/wan_s1_ledger.jsonl). A job that could bill past the cap
          refuses UNBILLED (exit 2); a limit that cannot be read (UNLIMITED, squeue missing) also refuses (exit 2). --report:
          print the same numbers and exit 0 whatever they say (the off-ledger rehearsal: exit 3 only if it cannot compute).
  staged  (M1; slurm/wan_det_resume.sh after the restore check): the restore record's wan_source must be exactly "staged folder"
          (scripts/wan_restore_check2.py falls back to the HF cache on Lustre when <stage>/wan is unloadable; resume-r2 (iii)
          forbids a billed Lustre load). Anything else, or no record -> exit 3 (the job labels the replay INVALID).
  selftest: the refusal paths on synthetic inputs (the rehearsal runs it; exit 0 only if every case holds).
  python scripts/wan_s1_guards.py budget --job $SLURM_JOB_ID      |   python scripts/wan_s1_guards.py staged --restore <restore.json>
"""
import argparse, json, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAP_H = 7.5
STAGED = "staged folder"
LEDGER = "runs/wan_s1_ledger.jsonl"


def parse_slurm_time(t):
    """Slurm %l / --time text -> seconds, or None (UNLIMITED / NOT_SET / INVALID / empty / malformed).
    Forms: 'D-HH:MM:SS', 'D-HH:MM', 'D-HH', 'HH:MM:SS', 'MM:SS', 'MM' (squeue prints minutes:seconds below one hour)."""
    t = (t or "").strip()
    if not t or not any(c.isdigit() for c in t):
        return None
    try:
        d, _, h = t.rpartition("-")
        days = int(d) if d else 0
        p = [int(x) for x in h.split(":")]
        if d:   # days given: H, H:M, H:M:S
            if len(p) > 3:
                return None
            p = p + [0] * (3 - len(p))
            s = days * 86400 + p[0] * 3600 + p[1] * 60 + p[2]
        else:   # no days: M, M:S, H:M:S
            if len(p) == 1:
                s = p[0] * 60
            elif len(p) == 2:
                s = p[0] * 60 + p[1]
            elif len(p) == 3:
                s = p[0] * 3600 + p[1] * 60 + p[2]
            else:
                return None
    except ValueError:
        return None
    return s if s > 0 else None


def job_time_limit(job):
    """the running job's own limit as squeue reports it -> (text, seconds or None)"""
    try:
        r = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%l"], capture_output=True, text=True, timeout=60)
        txt = r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else ""
    except Exception as e:  # noqa: BLE001  (no squeue on this host, timeout)
        txt = f"<squeue failed: {type(e).__name__}>"
    return txt, parse_slurm_time(txt)


def ledger_h(path, now=None):
    from mrv import wan_plan as WP   # frozen (council/FREEZE-s1.md): read only
    return sum(WP.Ledger.charge_h(j, now) for j in WP.Ledger.read(path).values())


def budget_check(limit_s, used_h, cap_h=CAP_H):
    """-> (ok, record). ok only if the whole time limit fits in what is left of the cap (conservative: the time before the heartbeat
    is not billed, but it is counted, so a GO here can never bill past the cap)."""
    left = cap_h - used_h
    rec = {"cap_h": cap_h, "ledger_h": round(used_h, 4), "left_h": round(left, 4),
           "time_limit_s": limit_s, "time_limit_h": None if limit_s is None else round(limit_s / 3600, 4)}
    if limit_s is None:
        return False, {**rec, "why": "the job's time limit could not be read (UNLIMITED / not set / squeue failed): refuse"}
    ok = limit_s / 3600 <= left + 1e-9
    return ok, {**rec, "why": (f"time limit {limit_s / 3600:.4f} h <= {cap_h} - ledger {used_h:.4f} = {left:.4f} h" if ok else
                               f"time limit {limit_s / 3600:.4f} h > {cap_h} - ledger {used_h:.4f} = {left:.4f} h left: this job could bill past the S1 cap")}


def staged_check(restore_json):
    """-> (ok, source or reason)"""
    try:
        j = json.load(open(restore_json))
    except Exception as e:  # noqa: BLE001
        return False, f"no readable restore record {restore_json} ({type(e).__name__})"
    s = j.get("wan_source")
    return s == STAGED, s


def selftest():
    res = []
    t = lambda name, cond: res.append((name, bool(cond)))
    t("slurm time forms", parse_slurm_time("1:30:00") == 5400 and parse_slurm_time("30:00") == 1800 and parse_slurm_time("2-00:00:00") == 172800
      and parse_slurm_time("45") == 2700 and parse_slurm_time("1-2") == 93600 and parse_slurm_time("1-02:30") == 95400)
    t("unreadable limits -> None", all(parse_slurm_time(x) is None for x in ("UNLIMITED", "NOT_SET", "INVALID", "", None, "1:2:3:4", "a:b")))
    t("fits: 1:30 with 1.6805 left", budget_check(5400, 5.8195)[0])
    t("does not fit: 1:45 with 1.6805 left", not budget_check(6300, 5.8195)[0])
    t("exactly the budget left fits", budget_check(3600, 6.5)[0])
    t("unreadable limit refuses", not budget_check(None, 0.0)[0])
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.json")
        json.dump({"wan_source": STAGED}, open(p, "w"))
        a_ = staged_check(p)[0]
        json.dump({"wan_source": "HF cache (fallback: stage unloadable)"}, open(p, "w"))
        b_ = staged_check(p)[0]
        json.dump({}, open(p, "w"))
        c_ = staged_check(p)[0]
        led = os.path.join(d, "l.jsonl")
        now = time.time()
        open(led, "w").write("\n" + json.dumps({"job": "alloc-1", "kind": "alloc_x", "t0": now - 7200, "t": now - 3600, "note": "end"}) + "\n\n")
        lh = ledger_h(led, now)
    t("staged folder -> ok; HF-cache fallback / missing field -> refused", a_ and not b_ and not c_)
    t("missing restore record -> refused", not staged_check("/nonexistent/restore.json")[0])
    t("ledger read with mrv.wan_plan.Ledger (one ended 1 h job, blank lines skipped)", abs(lh - 1.0) < 1e-6)
    return all(ok for _, ok in res), res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["budget", "staged", "selftest"])
    p.add_argument("--job", default=os.environ.get("SLURM_JOB_ID", "")); p.add_argument("--time_limit", default=None, help="tests only: instead of squeue")
    p.add_argument("--ledger", default=LEDGER); p.add_argument("--ledger_h", type=float, default=None, help="tests only: instead of the ledger")
    p.add_argument("--cap", type=float, default=CAP_H); p.add_argument("--report", action="store_true")
    p.add_argument("--restore", default=""); p.add_argument("--out", default="")
    a = p.parse_args(argv)
    if a.cmd == "selftest":
        ok, res = selftest()
        for name, good in res:
            print(f"S1_GUARDS_SELFTEST {'ok' if good else 'FAIL'} {name}")
        print("S1_GUARDS_SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    if a.cmd == "staged":
        ok, s = staged_check(a.restore)
        print("restore wan source:", s)   # the replay forecast reads this line from the job log (staged-folder restores only)
        print("S1_GUARD staged", "ok" if ok else f"REFUSED: the restore did not build Wan from the staged scratch folder ({s})")
        return 0 if ok else 3
    if a.time_limit is not None:
        txt, lim = a.time_limit, parse_slurm_time(a.time_limit)
    else:
        txt, lim = job_time_limit(a.job) if a.job else ("<no job id>", None)
    used = a.ledger_h if a.ledger_h is not None else ledger_h(a.ledger)
    ok, rec = budget_check(lim, used, a.cap)
    rec.update(job=a.job or None, time_limit_text=txt, ledger=a.ledger if a.ledger_h is None else "--ledger_h",
               when_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), ok=ok)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(rec, open(a.out, "w"), indent=1)
    print("S1_GUARD budget", "ok" if ok else "REFUSED", json.dumps(rec))
    if a.report:
        return 0 if lim is not None else 3
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
