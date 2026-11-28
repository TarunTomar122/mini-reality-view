"""Off-ledger dry run of the S2 full-cycle timing (Fable 18:30 signed dry-run rule, council/review-20261128-1830-fable.md). NEW file.
--make  (slurm/wan_s2_timing.sh REHEARSAL=1 on a NON-slice GPU such as h200_1g.18gb, no ledger): every non-trainer command of the
        real job with its real arguments, and the timing code itself on the REAL model at tiny settings that fit 18 GB:
          scratch: sweep, free >= 150 GB, the free refusal and an rm refusal reached on purpose, the Wan folder staged to this job's
                   scratch folder with the frozen staging code (what --wan $STAGE/wan points at), the exact cleanup;
          checkpoint: the overfit checkpoint exists and loads;
          timing : scripts/wan_s2_step_timing.py on the real Wan + WanCond from the staged folder, both role layouts, shared exit,
                   stop at exit, lead-in 1, clean commit, real-score guidance 1.0, fresh critic updates; TINY: 2 planes, batch 2,
                   1 critic update, 2 substeps, 1 rep; no ledger: must exit 0 with gradients isolated and no OOM in either layout;
          forecast: scripts/wan_s2_forecast.py runs on that record (its verdict on tiny settings means nothing; it must run).
        Writes runs/dryrun/<sha256 of slurm/wan_s2_timing.sh>.json with the sha256 of the script and every helper.
        NOT rehearsed at full size: batch 8 / 16, 5 planes, 5 critic updates (the 18 GB slice cannot hold them; listed by name).
--check (the real job, before its heartbeat): the record for the CURRENT script sha exists, passed, and pins exactly the current
        helper hashes; else exit 2.
"""
import argparse, hashlib, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = "slurm/wan_s2_timing.sh"
HELPERS = (SCRIPT, "scripts/wan_s2_step_timing.py", "scripts/wan_s2_forecast.py", "scripts/wan_s2_dryrun.py", "mrv/wan_causal.py", "mrv/wan_scratch.py")
NOT_REHEARSED = ("batch 8 full cycle", "batch 16 full cycle", "batch 16 lead-in 2", "5 planes / 5 critic updates / 4 substeps at full size")


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def helper_shas(root="."):
    return {f: sha(os.path.join(root, f)) for f in HELPERS}


def record_path(out_dir, root="."):
    return os.path.join(out_dir, f"{sha(os.path.join(root, SCRIPT))}.json")


def check(out_dir="runs/dryrun", root="."):
    p = record_path(out_dir, root)
    if not os.path.exists(p):
        return False, f"no dry-run record {p} (run REHEARSAL=1 off-ledger first)"
    r = json.load(open(p))
    cur = helper_shas(root)
    if r.get("helpers") != cur:
        diff = sorted(k for k in set(cur) | set(r.get("helpers") or {}) if (r.get("helpers") or {}).get(k) != cur.get(k))
        return False, f"dry-run record {p} was made for other helper hashes: {diff}"
    if not r.get("ok"):
        return False, f"dry-run record {p} did not pass: {[s['name'] for s in r.get('steps', []) if not s.get('ok')]}"
    return True, "ok"


def run(cmd):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    return r.returncode, (r.stdout + r.stderr)[-1500:], round(time.time() - t0, 1)


def make(out_dir, stage, manifest, ckpt, py=sys.executable):
    from mrv import wan_scratch as SC
    D = os.path.join(out_dir, f"s2work_{os.environ.get('SLURM_JOB_ID') or os.getpid()}")
    os.makedirs(D, exist_ok=True)
    root = SC.default_root()
    stage = stage or SC.stage_path(os.environ.get("SLURM_JOB_ID") or os.getpid())
    steps = []

    def step(name, cmd, expect, **extra):
        rc, out, wall = run(cmd)
        steps.append({"name": name, "cmd": cmd, "expect_rc": list(expect), "rc": rc, "ok": rc in expect, "wall_s": wall, "tail": out, **extra})
        print(f"S2DRY {name}: rc {rc} expect {list(expect)} -> {'ok' if rc in expect else 'FAIL'}", flush=True)
        return rc
    step("scratch sweep", [py, "-m", "mrv.wan_scratch", "sweep"], (0,))
    step("scratch free >= 150 GB", [py, "-m", "mrv.wan_scratch", "free", "--min_gb", "150"], (0,))
    step("scratch free refusal reached (1e9 GB) -> 2", [py, "-m", "mrv.wan_scratch", "free", "--min_gb", "1e9"], (2,))
    step("scratch rm refuses the parent -> 2", [py, "-m", "mrv.wan_scratch", "rm", root], (2,))
    step("Wan folder staged to the scratch stage", [py, "-m", "mrv.wan_scratch", "stage", "--manifest", manifest, "--stage", stage, "--wan_only",
                                                   "--out", f"{D}/stage_wan.json"], (0,))
    steps.append({"name": "staged Wan folder loadable", "ok": all(os.path.isfile(os.path.join(stage, "wan", s_, "config.json")) for s_ in ("transformer", "vae"))})
    steps.append({"name": "overfit checkpoint present", "ok": os.path.isfile(ckpt) and os.path.getsize(ckpt) > 0, "ckpt": ckpt})
    step("timing on the real model, tiny settings (both layouts, shared exit, stop at exit, lead-in 1, clean commit, guidance 1.0)",
         [py, "scripts/wan_s2_step_timing.py", "--ckpt", ckpt, "--wan", os.path.join(stage, "wan"), "--planes", "2", "--global_batch", "2", "--micro", "1",
          "--substeps", "1000,400", "--t_commit", "0", "--stop_at_exit", "1", "--shared_exit", "1", "--lead_in", "1", "--critic_steps", "1",
          "--critic_fresh", "1", "--real_passes", "1", "--roles", "both", "--reps", "1", "--warm", "0", "--ledger", "", "--out", f"{D}/tiny.json"], (0,))
    tj = json.load(open(f"{D}/tiny.json")) if os.path.exists(f"{D}/tiny.json") else {}
    modes = tj.get("modes") or {}
    steps.append({"name": "both layouts ran, no OOM, gradients isolated, built from the staged folder",
                  "ok": set(modes) == {"shared", "separate"} and all("oom" not in v and v.get("gradient_isolation_ok") for v in modes.values())
                  and tj.get("wan") == os.path.join(stage, "wan"), "modes": {m: {"oom": "oom" in v, "iso": v.get("gradient_isolation_ok"),
                                                                                 "peak_gb": v.get("overall_peak_gb")} for m, v in modes.items()}})
    step("forecast runs on the record", [py, "scripts/wan_s2_forecast.py", "--b8", f"{D}/tiny.json", "--out", f"{D}/forecast.json"], (0, 1))
    step("scratch rm of exactly this job's stage folder", [py, "-m", "mrv.wan_scratch", "rm", stage], (0,))
    steps[-1]["ok"] = steps[-1]["ok"] and not os.path.exists(stage)
    rec = {"script": SCRIPT, "script_sha256": sha(SCRIPT), "helpers": helper_shas(), "steps": steps, "ok": all(s.get("ok") for s in steps),
           "failed_steps": [s["name"] for s in steps if not s.get("ok")], "not_rehearsed": list(NOT_REHEARSED), "job": os.environ.get("SLURM_JOB_ID"),
           "when": time.time(), "off_ledger": True, "rule": "council/review-20261128-1830-fable.md (1)"}
    os.makedirs(out_dir, exist_ok=True)
    p = record_path(out_dir)
    json.dump(rec, open(p, "w"), indent=1, default=str)
    print("S2DRY_RECORD", p, "ok" if rec["ok"] else f"FAIL {rec['failed_steps']}", flush=True)
    return 0 if rec["ok"] else 1


def main(argv=None):
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--make", action="store_true"); g.add_argument("--check", action="store_true")
    p.add_argument("--out_dir", default="runs/dryrun"); p.add_argument("--stage", default="")
    p.add_argument("--manifest", default="data/wan_manifest_v1.json"); p.add_argument("--ckpt", default="runs/wan_ctest_overfit_3757187/ckpt.pt")
    a = p.parse_args(argv)
    if a.check:
        ok, why = check(a.out_dir)
        print("S2DRY_CHECK", "ok" if ok else f"REFUSED: {why}", flush=True)
        return 0 if ok else 2
    return make(a.out_dir, a.stage, a.manifest, a.ckpt)


if __name__ == "__main__":
    sys.exit(main())
