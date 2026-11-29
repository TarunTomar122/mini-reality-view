"""Keep the Python environment warm in saxa's page cache from OUTSIDE the billed job (Fable 00:30 (c)1). CPU only, no GPU, no ledger.
NEW file, OUTSIDE every pin set (no gate script reads it; the forecasts read only its record). Run by slurm/venv_warm.sh.
Why (Fable 00:30 (a)3, untested reading): saxa's client for the shared disk drops cached files untouched for ~10 min, so a trainer
process that starts > 10 min after the last one re-reads the venv from Lustre (379 s cold vs 12 s warm in the start-up probe).
The cache belongs to the node, not to one job, so a separate job that touches the files every 4 min keeps them warm for the billed
job without changing any gate file.
Every --every_s (240 s), one PASS:
  1. a FRESH python process (so nothing is cached in sys.modules) runs `import torch, diffusers, peft` and then the trainer's own
     module-level imports (numpy, mrv.wan_cond, mrv.wan_plan, mrv.wan_stage, mrv.guide, diffusers.AutoencoderKLWan), each timed;
     PYTHONDONTWRITEBYTECODE=1 and CUDA hidden: it writes no __pycache__ and touches no GPU;
  2. re-reads every library file under the venv (and the base interpreter's stdlib when it lives elsewhere) plus mrv/ and scripts/:
     *.so, *.so.*, *.py, *.pyc, read to nowhere in 8 MB blocks, timed, counted.
It writes ONLY runs/venv_warm/<warm job>.json (replaced atomically after each pass: header + every pass's timings); its log is the
Slurm log. It never writes any other runs/ file. Stops when --until_job has left squeue (or is no longer PENDING / RUNNING /
CONFIGURING / COMPLETING / SUSPENDED), after --max_h hours, or on SIGTERM (the record says which).
Forecast rule (Fable 00:30 (c)1, scripts/wan_s1_guards.py warm_rule): a start-up from a run this warmer warmed (until_job = that
job, or the warmer's window covers it) feeds a price only if this warmer's job id is in that run's own record (budget.json
venv_warm_jobs, written by the job's budget stop from squeue at billing start).
  python scripts/venv_warm.py --until_job <billed job> [--max_h 8] [--every_s 240] [--out runs/venv_warm/<job>.json]
"""
import argparse, glob, json, os, signal, socket, subprocess, sys, sysconfig, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBS = "import torch, diffusers, peft"
TRAINER = ("numpy", "torch", "mrv.wan_cond", "mrv.wan_plan", "mrv.wan_stage", "mrv.guide", "diffusers:AutoencoderKLWan")
LIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED", "RESIZING"}
EXTS = (".so", ".py", ".pyc")
_STOP = []

PROBE = r"""
import json, sys, time
out = {}
t = time.time(); import torch, diffusers, peft; out["libs"] = round(time.time() - t, 3)
for m in sys.argv[1:]:
    t = time.time()
    try:
        if ":" in m:
            mod, name = m.split(":"); getattr(__import__(mod, fromlist=[name]), name)
        else:
            __import__(m)
        out[m] = round(time.time() - t, 3)
    except Exception as e:
        out[m] = f"error {type(e).__name__}: {e}"[:200]
print("VENV_WARM_IMPORTS " + json.dumps(out))
"""


def lib_dirs(venv):
    """the directories whose library files a trainer start reads: the venv, the base stdlib if outside it, mrv/, scripts/"""
    dirs = [venv, os.path.join(ROOT, "mrv"), os.path.join(ROOT, "scripts")]
    std = sysconfig.get_paths().get("stdlib")
    if std and not os.path.realpath(std).startswith(os.path.realpath(venv)):
        dirs.append(std)
    return [d for d in dirs if os.path.isdir(d)]


def is_lib(name):
    return name.endswith(EXTS) or ".so." in name


def reread(dirs, block=8 << 20):
    """read every library file under dirs (no symlinked dirs followed twice) -> {files, bytes, seconds, errors}"""
    t, n, b, err, seen = time.time(), 0, 0, 0, set()
    buf = bytearray(block)
    for d in dirs:
        for root, subdirs, files in os.walk(d, followlinks=False):
            for f in files:
                if not is_lib(f):
                    continue
                p = os.path.join(root, f)
                try:
                    rp = os.path.realpath(p)
                    if rp in seen:
                        continue
                    seen.add(rp)
                    with open(rp, "rb", buffering=0) as fh:
                        while True:
                            k = fh.readinto(buf)
                            if not k:
                                break
                            b += k
                    n += 1
                except OSError:
                    err += 1
    return {"files": n, "bytes": b, "seconds": round(time.time() - t, 2), "errors": err}


def imports(python):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": ROOT, "HF_HUB_OFFLINE": "1"}
    t = time.time()
    try:
        r = subprocess.run([python, "-c", PROBE, *TRAINER], capture_output=True, text=True, env=env, cwd=ROOT, timeout=1800)
        line = next((l for l in r.stdout.splitlines() if l.startswith("VENV_WARM_IMPORTS ")), None)
        res = json.loads(line.split(" ", 1)[1]) if line else {"error": (r.stdout + r.stderr)[-300:]}
        res["rc"] = r.returncode
    except Exception as e:  # noqa: BLE001
        res = {"error": f"{type(e).__name__}: {e}"}
    res["process_s"] = round(time.time() - t, 2)
    return res


def job_state(job):
    """squeue state of the job, '' if it has left squeue, None if squeue could not be asked"""
    try:
        r = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%T"], capture_output=True, text=True, timeout=60)
    except Exception:  # noqa: BLE001
        return None
    if r.returncode != 0:
        return "" if "Invalid job id" in (r.stderr or "") else None
    return (r.stdout.strip().splitlines() or [""])[0].strip()


def write_atomic(path, rec):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    json.dump(rec, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def run(a, state_fn=job_state, sleep_fn=time.sleep, now_fn=time.time, pass_fn=None):
    job = a.job or os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}"
    out = a.out or os.path.join(ROOT, "runs", "venv_warm", f"{job}.json")
    venv = os.path.abspath(a.venv)
    py = a.python or os.path.join(venv, "bin", "python")
    dirs = lib_dirs(venv)
    t0 = now_fn()
    rec = {"warm_job": job, "until_job": a.until_job or None, "node": socket.gethostname().split(".")[0], "t_start": round(t0, 1),
           "t_start_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t0)), "t_last": None, "t_end": None, "stop": None,
           "every_s": a.every_s, "max_h": a.max_h, "python": py, "dirs": dirs, "libs": LIBS, "trainer_imports": list(TRAINER), "passes": []}
    do_pass = pass_fn or (lambda: {"imports": imports(py), "reread": reread(dirs)})
    k = 0
    while True:
        if _STOP:
            rec["stop"] = f"signal {_STOP[0]}"; break
        if a.until_job:
            st = state_fn(a.until_job)
            if st is not None and st not in LIVE:
                rec["stop"] = f"job {a.until_job} ended ({st or 'left squeue'})"; break
        if now_fn() - t0 >= a.max_h * 3600:
            rec["stop"] = f"max duration {a.max_h} h"; break
        k += 1
        ts = now_fn()
        p_ = {"pass": k, "t": round(ts, 1), "utc": time.strftime("%H:%M:%S", time.gmtime(ts)), **do_pass()}
        p_["pass_s"] = round(now_fn() - ts, 2)
        rec["passes"].append(p_); rec["t_last"] = round(now_fn(), 1)
        write_atomic(out, rec)
        print("VENV_WARM pass", json.dumps(p_), flush=True)
        wait = a.every_s - (now_fn() - ts)
        while wait > 0 and not _STOP:
            sleep_fn(min(wait, 10.0)); wait = a.every_s - (now_fn() - ts)
    rec["t_end"] = round(now_fn(), 1)
    write_atomic(out, rec)
    print("VENV_WARM stop", rec["stop"], "passes", k, "record", out, flush=True)
    return rec


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--until_job", default=""); p.add_argument("--max_h", type=float, default=8.0); p.add_argument("--every_s", type=float, default=240.0)
    p.add_argument("--venv", default=os.path.join(ROOT, ".venv")); p.add_argument("--python", default="")
    p.add_argument("--job", default=""); p.add_argument("--out", default="")
    a = p.parse_args(argv)
    if not a.until_job and a.max_h <= 0:
        p.error("give --until_job or a positive --max_h")
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
        signal.signal(s, lambda n, f: _STOP.append(n))
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
