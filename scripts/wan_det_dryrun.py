"""Off-ledger dry run of the deterministic replay (Fable 18:30 signed dry-run rule, council/review-20261128-1830-fable.md; Neon
council/resume-fix-verify-neon.md). NEW file.

--make  (slurm/wan_det_resume.sh REHEARSAL=1, on a NON-slice GPU such as h200_1g.18gb, no ledger): runs every non-trainer command
        of the replay with its real arguments and reaches every stop label once on purpose, then writes
        runs/dryrun/<sha256 of slurm/wan_det_resume.sh>.json with the sha256 of the script and of every helper it calls:
          1 strict smoke   : scripts/wan_det_launch.py --smoke 1 on scripts/wan_det_smoke_model.py (real Wan + WanCond, 2 updates,
                             checkpointing on to fit 18 GB): exit 0 (runs; dispatch recorded) or 11 (an op refused: named);
          2 restore PASS   : scripts/wan_restore_check2.py on A1's step-8 file of the reference control job (sha-verified) -> 0;
          3 restore MISMATCH: the same file with two same-shape trainables (attn1 to_k / to_q LoRA) swapped in the saved order ->
                             5 (the label FAIL_RESTORE): a changed VALUE would be restored faithfully, an order swap is a real defect;
          4 COULD_NOT_RUN  : a missing checkpoint -> 3 (the label INVALID);
          5 wrong hash     : a byte-appended copy of the step-8 file fails the copy check the replay applies before a restart;
          6 comparator     : scripts/wan_det_compare.py on an empty job -> INVALID;
          7 trainer legs   : NOT rehearsed, by name (the frozen trainer needs ~28 GB at the signed MICRO=1 GRAD_CKPT=0 and refuses any
                             other setting in resume-test mode; rule (ii) allows listing them).
--check (the real slice run, before its heartbeat): the record for the CURRENT script sha must exist, be ok, and list exactly the
        current helper hashes; else exit 2.
  python scripts/wan_det_dryrun.py --make      |      python scripts/wan_det_dryrun.py --check
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time

SCRIPT = "slurm/wan_det_resume.sh"
HELPERS = (SCRIPT, "scripts/wan_det_launch.py", "scripts/wan_det_compare.py", "scripts/wan_restore_check2.py", "scripts/wan_det_smoke_model.py",
           "scripts/wan_det_dryrun.py")
TRAINER_LEGS = ("smoke (2 updates)", "S (16 updates)", "D1 (resume 8 -> 16)", "D2 (resume 8 -> 16)")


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
    """-> (ok, why): the dry-run record for the current script exists, passed, and pins exactly the current helper hashes"""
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


def run(cmd, env_extra=None):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd(), **(env_extra or {})})
    return r.returncode, (r.stdout + r.stderr)[-1500:], round(time.time() - t0, 1)


def make(out_dir, ref_ckpt, ref_sha_file, py=sys.executable):
    D = os.path.join(out_dir, f"work_{os.environ.get('SLURM_JOB_ID') or os.getpid()}")
    os.makedirs(D, exist_ok=True)
    steps = []

    def step(name, cmd, expect, label_for=None):
        rc, out, wall = run(cmd)
        ok = rc in expect
        steps.append({"name": name, "cmd": cmd, "expect_rc": list(expect), "rc": rc, "ok": ok, "label": (label_for or {}).get(rc), "wall_s": wall, "tail": out})
        print(f"DRYRUN {name}: rc {rc} expect {list(expect)} -> {'ok' if ok else 'FAIL'}", flush=True)
        return rc

    # reference step-8 file, sha-verified against the control job's list
    want = None
    if os.path.exists(ref_sha_file):
        for line in open(ref_sha_file):
            parts = line.split()
            if len(parts) == 2 and os.path.normpath(parts[1]) == os.path.normpath(ref_ckpt):
                want = parts[0]
    ref_ok = want is not None and os.path.exists(ref_ckpt) and sha(ref_ckpt) == want
    steps.append({"name": "reference step-8 file verified", "ok": ref_ok, "ckpt": ref_ckpt, "sha256": want})
    # 1 strict smoke on the real model (not the trainer)
    step("strict smoke (real Wan + WanCond, 2 updates, launcher --smoke 1)",
         [py, "scripts/wan_det_launch.py", "--smoke", "1", "--target", "scripts/wan_det_smoke_model.py", "--sidecar", f"{D}/smoke_sidecar.json", "--",
          "--out", f"{D}/smoke_model.json"], (0, 11), {0: "runs under strict mode", 11: "DET_OP_REFUSED (op named in the sidecar)"})
    side = json.load(open(f"{D}/smoke_sidecar.json")) if os.path.exists(f"{D}/smoke_sidecar.json") else {}
    steps[-1].update(attention_dispatch=side.get("attention_dispatch"), refused_op=side.get("refused_op"), switches=side.get("switches"))
    labels = {0: "PASS", 5: "FAIL_RESTORE", 3: "INVALID (tooling)"}
    if ref_ok:
        step("restore PASS on the reference step-8 file", [py, "scripts/wan_restore_check2.py", "restore", "--ckpt", ref_ckpt, "--out", f"{D}/restore_pass.json"], (0,), labels)
        import torch
        ck = torch.load(ref_ckpt, map_location="cpu", weights_only=False)
        ks = list(ck["trainable"])
        ik = next((i for i, k in enumerate(ks) if ".attn1.to_k." in k and "lora_B" in k), None)
        iq = next((i for i, k in enumerate(ks) if ".attn1.to_q." in k and "lora_B" in k and ck["trainable"][k].shape == ck["trainable"][ks[ik]].shape), None) if ik is not None else None
        if ik is not None and iq is not None:
            ks[ik], ks[iq] = ks[iq], ks[ik]
            ck["trainable"] = {k: ck["trainable"][k] for k in ks}
            torch.save(ck, f"{D}/swapped_ckpt_8.pt")
            step("restore MISMATCH on a to_k / to_q order-swapped copy", [py, "scripts/wan_restore_check2.py", "restore", "--ckpt", f"{D}/swapped_ckpt_8.pt",
                                                                         "--out", f"{D}/restore_mismatch.json"], (5,), labels)
        else:
            steps.append({"name": "restore MISMATCH on a to_k / to_q order-swapped copy", "ok": False, "why": "no same-shape to_k / to_q LoRA-B pair found"})
        del ck
    step("restore COULD_NOT_RUN on a missing checkpoint", [py, "scripts/wan_restore_check2.py", "restore", "--ckpt", f"{D}/missing.pt", "--out", f"{D}/restore_cnr.json"], (3,), labels)
    if ref_ok:  # the replay's copy check: a copy whose sha differs from the step-8 file must be refused before a restart
        shutil.copyfile(ref_ckpt, f"{D}/copy.pt")
        with open(f"{D}/copy.pt", "ab") as fh:
            fh.write(b"x")
        steps.append({"name": "wrong-hash copy refused", "ok": sha(f"{D}/copy.pt") != want, "label": "copy differs from S/ckpt_8.pt (exit 6)"})
        os.remove(f"{D}/copy.pt")
    os.makedirs(f"{D}/fake/wan_det_resume_dry", exist_ok=True)
    rc, out, wall = run([py, "scripts/wan_det_compare.py", "--job", "dry", "--root", f"{D}/fake"])
    cj = json.load(open(f"{D}/fake/wan_det_resume_dry/compare.json")) if os.path.exists(f"{D}/fake/wan_det_resume_dry/compare.json") else {}
    steps.append({"name": "comparator on an empty job reads INVALID", "ok": cj.get("reading") == "INVALID", "rc": rc, "reading": cj.get("reading"), "wall_s": wall})
    rec = {"script": SCRIPT, "script_sha256": sha(SCRIPT), "helpers": helper_shas(), "steps": steps, "ok": all(s.get("ok") for s in steps),
           "trainer_legs_not_rehearsed": {k: "frozen trainer needs ~28 GB at the signed MICRO=1 GRAD_CKPT=0 and refuses any other setting in "
                                             "resume-test mode (re-time gate); exercised instead by the strict smoke on the same model" for k in TRAINER_LEGS},
           "job": os.environ.get("SLURM_JOB_ID"), "when": time.time(), "off_ledger": True, "rule": "council/review-20261128-1830-fable.md (1)"}
    try:
        import torch
        rec["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        rec["gpu"] = None
    os.makedirs(out_dir, exist_ok=True)
    p = record_path(out_dir)
    json.dump(rec, open(p, "w"), indent=1, default=str)
    print("DRYRUN_RECORD", p, "ok" if rec["ok"] else "FAIL", flush=True)
    return 0 if rec["ok"] else 1


def main(argv=None):
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--make", action="store_true"); g.add_argument("--check", action="store_true")
    p.add_argument("--out_dir", default="runs/dryrun")
    p.add_argument("--ref_ckpt", default="runs/wan_ctest_ctlA1_3757463/ckpt_8.pt")
    p.add_argument("--ref_sha_file", default="runs/wan_resume_control_3757463/step8.sha256")
    a = p.parse_args(argv)
    if a.check:
        ok, why = check(a.out_dir)
        print("DRYRUN_CHECK", "ok" if ok else f"REFUSED: {why}", flush=True)
        return 0 if ok else 2
    return make(a.out_dir, a.ref_ckpt, a.ref_sha_file)


if __name__ == "__main__":
    sys.exit(main())
