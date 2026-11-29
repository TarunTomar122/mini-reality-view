"""Checks for the S1 submit and the resume jobs. CPU, read-only (it writes only the --out record it is given).
No compute plan (owner, 29 Nov): the cluster is free; there is no caps file, no budget and no ledger stop. Only the real cluster
limits are checked.
  staged  (M1; slurm/wan_det_resume.sh after the restore check): the restore record's wan_source must be exactly "staged folder"
          (scripts/wan_restore_check2.py falls back to the HF cache on Lustre when <stage>/wan is unloadable). Anything else, or no
          record -> exit 3 (the job labels the replay INVALID).
  submit  (slurm/wan_s1_submit.sh --time): the production train job's --time must be readable and <= the default partition's limit
          (sinfo -h -o '%P %l', the row marked '*'; unreadable -> refused). Refused -> exit 2, nothing submitted.
  scope   (slurm/wan_s1_submit.sh; Fable 23:30 option B): a resume_test PASS carrying "scope" (the 'job 1 only' line written by
          scripts/wan_resume_adjudicate2.py --scope job1) is NEVER a full G1-G6 PASS: --jobs > 1 needs a resume_test PASS for the
          gate key WITHOUT a scope (the full adjudicated or the plain PASS); with only the scoped line -> exit 2.
  selftest: the refusal paths on synthetic inputs (exit 0 only if every case holds).
  python scripts/wan_s1_guards.py staged --restore <restore.json> | submit --time 12:00:00 --jobs 1 | scope --jobs 1
"""
import argparse, hashlib, json, os, re, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FREEZE = "council/FREEZE-s1.md"
STAGED = "staged folder"
GATES = "runs/wan_gates/gates.jsonl"
GATE_KEY = "6a01139c7338c56b"        # = scripts/wan_resume_adjudicate2.py GATE_KEY (a test checks they agree)


# ---------------------------------------------------------------------------------------------------------------- helpers
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pinned_exact(freeze, sha, relpath):
    """True only if FREEZE has a line that is exactly '<sha>  <relpath>' (whitespace-trimmed; full 64-hex sha; same normalised path).
    Stricter than a substring grep (guard 00:30 M3): a struck-through, commented or '<path>.old' line never counts."""
    if not os.path.exists(freeze):
        return False
    for line in open(freeze, errors="replace"):
        m = re.match(r"^([0-9a-f]{64})\s+(\S+)$", line.strip())
        if m and m.group(1) == sha and os.path.normpath(m.group(2)) == os.path.normpath(relpath):
            return True
    return False


# ------------------------------------------------------------------------------------------------------------- slurm reads
def parse_slurm_time(t):
    """Slurm %l / %L / --time text -> seconds, or None (UNLIMITED / NOT_SET / INVALID / empty / malformed / zero).
    Forms: 'D-HH:MM:SS', 'D-HH:MM', 'D-HH', 'HH:MM:SS', 'MM:SS', 'MM' (squeue prints minutes:seconds below one hour)."""
    t = (t or "").strip()
    if not t or not any(c.isdigit() for c in t):
        return None
    try:
        d, _, h = t.rpartition("-")
        days = int(d) if d else 0
        p = [int(x) for x in h.split(":")]
        if days < 0 or any(x < 0 for x in p):
            return None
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


def partition_limit(partition=None):
    """-> (name, limit text, seconds or None) of the given partition or the default one (sinfo marks it with '*')"""
    try:
        r = subprocess.run(["sinfo", "-h", "-o", "%P %l"], capture_output=True, text=True, timeout=60)
        rows = [l.split() for l in r.stdout.splitlines() if len(l.split()) == 2] if r.returncode == 0 else []
    except Exception:  # noqa: BLE001
        rows = []
    for name, lim in rows:
        if (partition and name.rstrip("*") == partition) or (not partition and name.endswith("*")):
            return name.rstrip("*"), lim, parse_slurm_time(lim)
    return partition, None, None


# ------------------------------------------------------------------------------------------------------------------ checks
def submit_check(time_s, part_s):
    """-> (ok, why) for one production train job's --time: readable and within the partition limit (no budget)"""
    if time_s is None:
        return False, "--time is not a readable Slurm time"
    if part_s is None:
        return False, "the partition's time limit could not be read (sinfo): refuse"
    if time_s > part_s:
        return False, f"--time {time_s / 3600:.3f} h > the partition limit {part_s / 3600:.3f} h"
    return True, f"--time {time_s / 3600:.3f} h <= partition {part_s / 3600:.3f} h"


def gate_records(path):
    out = []
    if path and os.path.exists(path):
        for line in open(path, errors="replace"):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def resume_scope(path, key=GATE_KEY):
    """-> 'full' (a resume_test PASS without scope for the key), 'job1' (only scoped PASS lines), or None (no PASS)"""
    ps = [r for r in gate_records(path) if r.get("kind") == "resume_test" and r.get("status") == "PASS" and str(r.get("gate_key", "")).startswith(key)]
    if any("scope" not in r for r in ps):
        return "full"
    return "job1" if ps else None


def scope_check(path, jobs, key=GATE_KEY):
    s = resume_scope(path, key)
    if jobs <= 1:
        return True, s, ("one job: the frozen trainer checks the gate registry itself" + (" (scoped 'job 1 only' resume PASS: one job allowed)" if s == "job1" else ""))
    if s == "full":
        return True, s, f"a full (unscoped) resume_test PASS for {key} is on record"
    return False, s, (f"--jobs {jobs} refused: the only resume_test PASS for {key} is the scoped 'job 1 only' line (never a full G1-G6 PASS)" if s == "job1"
                      else f"--jobs {jobs} refused: no full resume_test PASS for {key} in {path}")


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
    t("unreadable limits -> None", all(parse_slurm_time(x) is None for x in ("UNLIMITED", "NOT_SET", "INVALID", "", None, "1:2:3:4", "a:b", "0:00")))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.json")
        json.dump({"wan_source": STAGED}, open(p, "w"))
        a_ = staged_check(p)[0]
        json.dump({"wan_source": "HF cache (fallback: stage unloadable)"}, open(p, "w"))
        b_ = staged_check(p)[0]
        json.dump({}, open(p, "w"))
        c_ = staged_check(p)[0]
        gp = os.path.join(d, "gates.jsonl")
        open(gp, "w").write("\n" + json.dumps({"kind": "resume_test", "gate_key": GATE_KEY, "status": "PASS", "scope": "job 1 only"}) + "\n")
        sc1 = (scope_check(gp, 1)[0], scope_check(gp, 2)[0])
        open(gp, "a").write("\n" + json.dumps({"kind": "resume_test", "gate_key": GATE_KEY, "status": "PASS", "adjudicated": True}) + "\n")
        sc2 = scope_check(gp, 2)[0]
    t("staged folder -> ok; HF-cache fallback / missing field -> refused", a_ and not b_ and not c_)
    t("missing restore record -> refused", not staged_check("/nonexistent/restore.json")[0])
    t("scope: a 'job 1 only' PASS allows one job, refuses --jobs 2; a full PASS beside it allows --jobs 2", sc1 == (True, False) and sc2)
    t("submit --time: over the partition / unreadable -> refused; within the partition (any length, no budget) -> ok",
      submit_check(43200, 172800)[0] and submit_check(172800, 172800)[0] and not submit_check(43200, 36000)[0]
      and not submit_check(None, 172800)[0] and not submit_check(43200, None)[0])
    return all(ok for _, ok in res), res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["staged", "submit", "scope", "selftest"])
    p.add_argument("--restore", default="")
    p.add_argument("--time", default="12:00:00", help="submit: the production train job's --time"); p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--partition", default=None); p.add_argument("--gates", default=GATES); p.add_argument("--gate_key", default=GATE_KEY)
    a = p.parse_args(argv)
    if a.cmd == "selftest":
        ok, res = selftest()
        for name, good in res:
            print(f"S1_GUARDS_SELFTEST {'ok' if good else 'FAIL'} {name}")
        print("S1_GUARDS_SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    if a.cmd == "staged":
        ok, s = staged_check(a.restore)
        print("restore wan source:", s)
        print("S1_GUARD staged", "ok" if ok else f"REFUSED: the restore did not build Wan from the staged scratch folder ({s})")
        return 0 if ok else 3
    if a.cmd == "scope":
        ok, s, why = scope_check(a.gates, a.jobs, a.gate_key)
        print("S1_GUARD scope", "ok" if ok else "REFUSED", json.dumps({"resume_pass": s, "jobs": a.jobs, "why": why}))
        return 0 if ok else 2
    name, ptxt, part_s = partition_limit(a.partition)   # submit
    t_s = parse_slurm_time(a.time)
    ok, why = submit_check(t_s, part_s)
    print("S1_GUARD submit", "ok" if ok else "REFUSED", json.dumps({"time": a.time, "time_s": t_s, "partition": name, "partition_limit": ptxt, "why": why}))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
