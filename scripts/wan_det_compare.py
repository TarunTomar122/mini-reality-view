"""Deterministic replay, CPU comparison (council/review-20261128-1730-fable.md option (iii), amended by -swap-astra.md; not signed
yet). Writes NOTHING to the gate registry: evidence only, labelled "deterministic replay"; the council decides any record. A
bitwise result certifies the tested continuation under the pinned launcher only; the production-mode FAIL stays as it is.

S = 16 straight updates under scripts/wan_det_launch.py; D1, D2 = fresh-process resumes from SHA-verified copies of S's ckpt_8.pt.
At update 9 AND 16, for S/D1, S/D2, D1/D2: BIT-EQUALITY of every trainable tensor (values, dtype, finite), the Adam
exp_avg / exp_avg_sq / step mapped to NAMES (mrv.wan_resume_ctl.adam_by_name) and the param groups, the four RNG states, step,
pick chain, gate key; uncapped per-family counts if not equal. The FROZEN checker (scripts/wan_resume_check.py, subprocess,
never with --gates) is run on S vs D1 and S vs D2 at 16; both reports are archived and its structural conditions must hold.
Readings:
  EXACT            S == D1 == D2 at 9 and 16, everything finite, frozen structural checks pass;
  RESTART_CHANGES  D1 == D2 != S (restarting changes the computation; the step-9 files show whether from the first update);
  NOT_REPEATABLE   D1 != D2, a leg failed, or an op refused deterministic mode (the op is named) -> recorded as unresolved.
Also archives the checkpoint hashes, every leg's effective launcher settings, the smoke leg's actual attention dispatch and the
per-update cost under the launcher (step_s / e2e_s of each leg's last log record).
  python scripts/wan_det_compare.py --job <det job id> [--root runs] [--out runs/wan_det_resume_<job>/compare.json]
"""
import argparse, hashlib, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrv import wan_resume_ctl as RC

LEGS = ("S", "D1", "D2")
PAIRS = (("S", "D1"), ("S", "D2"), ("D1", "D2"))


def bit_equal(ck_a, ck_b):
    """-> {"equal", "diffs", "rng_equal", "finite", "families" (uncapped counts when tensors differ)}"""
    import numpy as np
    import torch
    diffs = []
    for k in ("step", "pick_chain", "gate_key"):
        if ck_a.get(k) != ck_b.get(k):
            diffs.append(k)
    if list(ck_a["trainable"]) != list(ck_b["trainable"]):
        diffs.append("trainable name order")
    finite = all(torch.isfinite(t).all().item() for ck in (ck_a, ck_b) for t in ck["trainable"].values())
    nw = [n for n in ck_a["trainable"] if n not in ck_b["trainable"] or ck_a["trainable"][n].dtype != ck_b["trainable"][n].dtype
          or not torch.equal(ck_a["trainable"][n], ck_b["trainable"][n])]
    if nw:
        diffs.append(f"{len(nw)} trainable tensors")
    aa, ab = RC.adam_by_name(ck_a), RC.adam_by_name(ck_b)
    finite = finite and all(torch.isfinite(v[k]).all().item() for ad in (aa, ab) for v in ad.values() for k in ("exp_avg", "exp_avg_sq"))
    nm = [n for n in aa if n not in ab or aa[n]["step"] != ab[n]["step"]
          or any(aa[n][k].dtype != ab[n][k].dtype or not torch.equal(aa[n][k], ab[n][k]) for k in ("exp_avg", "exp_avg_sq"))]
    if nm:
        diffs.append(f"{len(nm)} Adam slots / steps")
    if list(ck_a["opt"]["param_groups"]) != list(ck_b["opt"]["param_groups"]):
        diffs.append("optimizer param groups")
    ra, rb = ck_a["rng"], ck_b["rng"]
    rng = {"torch": torch.equal(ra["torch"], rb["torch"]),
           "cuda": (ra.get("cuda") is None and rb.get("cuda") is None) or (ra.get("cuda") is not None and rb.get("cuda") is not None and torch.equal(ra["cuda"], rb["cuda"])),
           "python": ra["python"] == rb["python"],
           "numpy": ra["numpy"][0] == rb["numpy"][0] and np.array_equal(ra["numpy"][1], rb["numpy"][1]) and tuple(ra["numpy"][2:]) == tuple(rb["numpy"][2:])}
    if not all(rng.values()):
        diffs.append(f"RNG {[k for k, v in rng.items() if not v]}")
    if not finite:
        diffs.append("non-finite tensor")
    fam = None
    if nw or nm:
        fam = RC.family_counts(ck_a, ck_b)
        for f in fam.values():
            if "tensors" in f:
                f["not_bitwise"] = f["tensors"] - f["bitwise"]
    return {"equal": not diffs, "diffs": diffs, "rng_equal": rng, "finite": finite, "families": fam}


def reading(eq, sidecars, structural_ok=True):
    """eq: {9: {"S_D1", "S_D2", "D1_D2"}, 16: {...}} bit-equality; sidecars: launcher records of every leg"""
    refused = [s.get("refused_op") for s in sidecars if s.get("status") == "DET_OP_REFUSED"]
    if refused:
        return "NOT_REPEATABLE", f"an op refused deterministic mode: {refused} (unresolved)"
    if any(s.get("exit_code") not in (0,) for s in sidecars):
        return "NOT_REPEATABLE", "a launcher leg failed or is missing (see sidecars): replay void, unresolved"
    e16, e9 = eq.get(16) or {}, eq.get(9) or {}
    if not (e16 and e9):
        return "NOT_REPEATABLE", "checkpoints at 9 / 16 missing: replay void"
    if all(e16.values()) and all(e9.values()):
        if not structural_ok:
            return "NOT_REPEATABLE", "bitwise equal but a frozen structural check failed: inspect"
        return "EXACT", "S == D1 == D2 at updates 9 and 16"
    if e16.get("D1_D2") and e9.get("D1_D2"):
        return "RESTART_CHANGES", ("D1 == D2 != S; " + ("already at update 9" if not (e9.get("S_D1") and e9.get("S_D2")) else "from after update 9"))
    return "NOT_REPEATABLE", "D1 != D2: the switches do not give repeatable arithmetic (first divergence recorded as unresolved)"


def last_timing(log_path):
    rec = None
    if os.path.exists(log_path):
        for line in open(log_path):
            line = line.strip()
            if line.startswith("{"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "step_s" in r:
                    rec = r
    return {k: rec.get(k) for k in ("update", "step_s", "e2e_s", "data_s", "wait_s", "mem_gb")} if rec else None


def frozen_check(a_ck, b_ck):
    """the frozen checker, NEVER with --gates; archived as a deterministic-replay report"""
    r = subprocess.run([sys.executable, "scripts/wan_resume_check.py", a_ck, b_ck], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": os.getcwd()})
    line = next((l for l in r.stdout.splitlines() if l.startswith("RESUME_CHECK ")), None)
    js = json.loads(line.split(" ", 1)[1]) if line else {"error": (r.stdout + r.stderr)[-500:]}
    js.update(rc=r.returncode, label="deterministic replay (no --gates)")
    return js


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True); p.add_argument("--root", default="runs"); p.add_argument("--out", default="")
    a = p.parse_args(argv)
    J, R = a.job, a.root
    D = f"{R}/wan_det_resume_{J}"
    dirs = {k: f"{R}/wan_ctest_det{k}_{J}" for k in LEGS}
    side = {}
    for k in ("smoke",) + LEGS:
        f = f"{D}/det_{k}.json"
        side[k] = json.load(open(f)) if os.path.exists(f) else {"status": "missing", "exit_code": -1}
    import torch
    cache = {}
    load = lambda f: cache.setdefault(f, torch.load(f, map_location="cpu", weights_only=False))
    res = {"job": J, "label": "deterministic replay", "sidecars": side, "attention_dispatch": side["smoke"].get("attention_dispatch"),
           "timing": {k: last_timing(f"{d}/log.jsonl") for k, d in dirs.items()}, "at": {}, "checkpoint_sha256": {}}
    eq = {}
    for step in (9, 16):
        files = {k: f"{d}/ckpt_{step}.pt" for k, d in dirs.items()}
        miss = [k for k, f in files.items() if not os.path.exists(f)]
        if miss:
            res["at"][step] = {"missing": miss}; continue
        for k, f in files.items():
            res["checkpoint_sha256"][f] = hashlib.sha256(open(f, "rb").read()).hexdigest()
        pr = {f"{x}_{y}": bit_equal(load(files[x]), load(files[y])) for x, y in PAIRS}
        res["at"][step] = pr
        eq[step] = {k: v["equal"] for k, v in pr.items()}
    reports = {}
    for x, y in (("S", "D1"), ("S", "D2")):
        fa, fb = f"{dirs[x]}/ckpt_16.pt", f"{dirs[y]}/ckpt_16.pt"
        reports[f"{x}_vs_{y}"] = frozen_check(fa, fb) if os.path.exists(fa) and os.path.exists(fb) else {"error": "missing checkpoint"}
    res["frozen_checker_reports"] = reports
    st_ok = all(RC.structural_ok(r) for r in reports.values() if "error" not in r) and not any("error" in r for r in reports.values())
    v, why = reading(eq, [side[k] for k in ("smoke",) + LEGS], st_ok)
    res.update(reading=v, why=why, structural_ok=st_ok, gate_registry_written=False,
               note="nothing is written to the gate registry; the production-mode FAIL stays; the council decides any record")
    out = a.out or f"{D}/compare.json"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=str)
    print("WAN_DET_COMPARE", v, json.dumps({"why": why, "eq": eq, "attention": (res["attention_dispatch"] or {}).get("backends"),
                                            "timing": res["timing"]}, default=str))
    return 0 if v == "EXACT" else 1


if __name__ == "__main__":
    sys.exit(main())
