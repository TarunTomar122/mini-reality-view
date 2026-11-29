"""CPU tests for council/resume-r2-fable.md (adjudicator G1-G6, stage audit, restore off Lustre in the billed control job). NEW file,
kept apart from scripts/wan_tests.py because the replay's off-ledger dry-run record binds that file's sha256 (rehearsal 3757655 is
running with it). Folded into scripts/wan_tests.py with the production submit change (branch resume-r2-production) after the replay.
  python3 scripts/wan_tests_r2.py   -> 'WAN_TESTS_R2 FAILS=0'   (torch parts skip with a message where torch is missing)
"""
import contextlib as _cl, copy as _cp, importlib.util as _ilu, io as _io, json, os, subprocess as _sp, sys, tempfile as _tf
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrv import wan_plan as WP, wan_stage as WS, wan_resume_ctl as RCm
try:
    import torch as _torch
except ImportError:
    _torch = None
FAILS = 0


def check(name, cond, info=""):
    global FAILS
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  {info}"))
    FAILS += int(not cond)


def _train_ck(steps, seed=3):
    g = _torch.Generator().manual_seed(seed)
    tr = {"w": _torch.randn(4, 3, generator=g), "gate": _torch.randn(5, generator=g)}
    st = {i: {"step": _torch.tensor(float(steps)), "exp_avg": _torch.randn(*t.shape, generator=g), "exp_avg_sq": _torch.rand(*t.shape, generator=g)}
          for i, t in enumerate(tr.values())}
    return None, {"trainable": tr, "opt": {"state": st, "param_groups": [{"lr": 1e-4, "params": list(st)}]}, "step": steps}


_dsh = open("slurm/wan_det_resume.sh").read()

# ---- resume r2 (council/resume-r2-fable.md, signed by Fable): adjudicator, stage audit, restore off Lustre
_spa = _ilu.spec_from_file_location("wan_resume_adjudicate2", "scripts/wan_resume_adjudicate2.py"); ADJ = _ilu.module_from_spec(_spa); _spa.loader.exec_module(ADJ)
_S8 = "8" * 64; _RS = "R" * 64
_rst_ok = {"ok": True, "ran": True, "status": "PASS", "restore_check_sha256": _RS, "ckpt_sha256": _S8, "wan_source": "staged folder"}
check("G1: the pinned restore check's bitwise PASS on A1's step-8 file (hash = step8.sha256), built from the staged folder -> ok", ADJ.g1(_rst_ok, _S8, _S8, _RS)[0])
for nm_, r_, a8, s8 in (("a record from another restore check", {**_rst_ok, "restore_check_sha256": "X" * 64}, _S8, _S8),
                        ("a MISMATCH", {**_rst_ok, "ok": False, "status": "MISMATCH"}, _S8, _S8), ("ran false", {**_rst_ok, "ran": False}, _S8, _S8),
                        ("built from the HF cache (Lustre)", {**_rst_ok, "wan_source": "recipe repo id (offline HF cache)"}, _S8, _S8),
                        ("A1's step-8 file differs from step8.sha256", _rst_ok, "9" * 64, _S8), ("the record is for another file", {**_rst_ok, "ckpt_sha256": "7" * 64}, _S8, _S8),
                        ("A1's step-8 file missing (None)", {**_rst_ok, "ckpt_sha256": None}, None, None)):
    check(f"G1 repro: {nm_} -> fails", not ADJ.g1(r_, a8, s8, _RS)[0])
_r9 = {"update": 9, "batch_sha": "a2b76c77d5ffff", "pick_chain": "4adb91c42dc6", "lr": 1.8e-06}
_r16 = {"update": 16, "batch_sha": "672f2e80b1eeee", "pick_chain": "37a99ac30110", "lr": 3.2e-06}
_F9 = {f: dict(_r9) for f in ADJ.FORKS}; _F16 = {f: dict(_r16) for f in ADJ.FORKS}
check("G2: update 9 equal in F1-F4, old leg B and the warm-up formula; update 16 equal in F1-F4 and A1's straight record -> ok",
      ADJ.g2(_F9, dict(_r9), _F16, dict(_r16), 1e-4, 500.0)[0], ADJ.g2(_F9, dict(_r9), _F16, dict(_r16), 1e-4, 500.0)[1])
for nm_, mut in (("F3's update-9 batch hash differs", lambda f9, r9, f16, a16: f9["F3"].update(batch_sha="a2b76c77d5XXXX")),
                 ("F2's update-9 pick chain differs", lambda f9, r9, f16, a16: f9["F2"].update(pick_chain="000000000000")),
                 ("old leg B's update 9 differs from the forks", lambda f9, r9, f16, a16: r9.update(batch_sha="ffffffffff")),
                 ("an update-16 lr differs", lambda f9, r9, f16, a16: f16["F4"].update(lr=3.3e-06)),
                 ("A1's straight update 16 differs", lambda f9, r9, f16, a16: a16.update(pick_chain="999999999999")),
                 ("all agree but not the values read before the forks", lambda f9, r9, f16, a16: [x.update(batch_sha="0000000000") for x in list(f16.values()) + [a16]]),
                 ("a fork's update-9 record missing", lambda f9, r9, f16, a16: f9.__setitem__("F1", None)),
                 ("A1's update-16 record missing", lambda f9, r9, f16, a16: a16.clear())):
    f9 = _cp.deepcopy(_F9); r9 = dict(_r9); f16 = _cp.deepcopy(_F16); a16 = dict(_r16); mut(f9, r9, f16, a16)
    check(f"G2 repro: {nm_} -> fails", not ADJ.g2(f9, r9 if r9 else None, f16, a16 if a16 else None, 1e-4, 500.0)[0])
check("G2 repro: a warm-up formula that does not give the recorded lr (warmup 400) -> fails", not ADJ.g2(_F9, dict(_r9), _F16, dict(_r16), 1e-4, 400.0)[0])
_chk = {"step": [16, 16], "expect_step": 16, "chain_equal": True, "init_equal": True, "adam_per_param_equal": True, "adam_max_is_expected": True,
        "gate_key": ["6a01139c7338c56b", "6a01139c7338c56b"], "PASS": False}
_FC = {f: dict(_chk) for f in ADJ.FORKS}; _CP = {f: _S8 for f in ADJ.FORKS}
check("G3: four forks clear every non-tolerance condition (tolerance misses allowed), all finite, copies sha-verified -> ok", ADJ.g3(_FC, False, _CP, _S8)[0])
for nm_, fc, nf, cp in (("F2 at step 15", {**_FC, "F2": {**_chk, "step": [16, 15]}}, False, _CP), ("F1's chain differs", {**_FC, "F1": {**_chk, "chain_equal": False}}, False, _CP),
                        ("F4's Adam steps differ", {**_FC, "F4": {**_chk, "adam_per_param_equal": False}}, False, _CP),
                        ("another gate key", {**_FC, "F3": {**_chk, "gate_key": ["ffff", "ffff"]}}, False, _CP), ("only three forks", {k: v for k, v in _FC.items() if k != "F4"}, False, _CP),
                        ("a non-finite value", _FC, True, _CP), ("F2's copy not verified", _FC, False, {**_CP, "F2": None}), ("F3's copy of another file", _FC, False, {**_CP, "F3": "7" * 64}),
                        ("the frozen checker crashed on F1", {**_FC, "F1": {"error": "boom"}}, False, _CP)):
    check(f"G3 repro: {nm_} -> fails", not ADJ.g3(fc, nf, cp, _S8)[0])
check("G4: replay EXACT -> ok; RESTART_CHANGES / NOT_REPEATABLE / FAIL_RESTORE / INVALID / missing -> fail",
      ADJ.g4("EXACT")[0] and not any(ADJ.g4(x)[0] for x in ("RESTART_CHANGES", "NOT_REPEATABLE", "FAIL_RESTORE", "INVALID", None)))
_R10 = {f"{x}-{y}": (16.0, 15.0) for x, y in ADJ.PAIRS}
check("G5: ten pairs within 17.195 / 17.862 -> ok; the pair list is exactly the ten pairs among A1, F1-F4", ADJ.g5(_R10)[0] and len(ADJ.PAIRS) == 10
      and set(_R10) == {"A1-F1", "A1-F2", "A1-F3", "A1-F4", "F1-F2", "F1-F3", "F1-F4", "F2-F3", "F2-F4", "F3-F4"})
check("G5 boundary: worst weight ratio 17.195 exactly passes", ADJ.g5({**_R10, "F2-F3": (17.195, 15.0)})[0])
check("G5 boundary: worst weight ratio 17.1951 fails", not ADJ.g5({**_R10, "F2-F3": (17.1951, 15.0)})[0])
check("G5 boundary: worst Adam ratio 17.862 exactly passes", ADJ.g5({**_R10, "A1-F4": (16.0, 17.862)})[0])
check("G5 boundary: worst Adam ratio 17.8621 fails", not ADJ.g5({**_R10, "A1-F4": (16.0, 17.8621)})[0])
check("G5 repro: a fork-vs-fork pair over the ceiling (random restart error stretching its own yardstick) -> fails", not ADJ.g5({**_R10, "F1-F3": (18.1, 15.0)})[0])
check("G5 repro: nine pairs / a non-finite ratio -> fails", not ADJ.g5({k: v for k, v in _R10.items() if k != "F3-F4"})[0] and not ADJ.g5({**_R10, "A1-F1": (float("nan"), 1.0)})[0])
def _fw(scores):
    top = max(scores.values()); lead = [n for n, v in scores.items() if v == top]
    return {"scores": scores, "leaders": lead, "focus_unique_farthest": lead == ["A1"], "tie_for_top": len(lead) > 1}
check("G6: A1 strictly below at least one fork -> ok", ADJ.g6(_fw({"A1": 1.0, "F1": 1.2, "F2": 0.9, "F3": 1.0, "F4": 1.1}))[0])
check("G6 repro: A1 the highest -> fails", not ADJ.g6(_fw({"A1": 2.0, "F1": 1.2, "F2": 0.9, "F3": 1.0, "F4": 1.1}))[0])
check("G6 repro: A1 tied for the highest -> fails", not ADJ.g6(_fw({"A1": 1.2, "F1": 1.2, "F2": 0.9, "F3": 1.0, "F4": 1.1}))[0])
check("G6: the five-way ranking is mrv.wan_resume_ctl.five_way (Astra's signed distance, mean over four pairs)",
      RCm.five_way({(i, j): 1.0 for i, j in ADJ.PAIRS}, list(ADJ.NAMES), "A1")["tie_for_top"] is True)
_FOK = {"missing": [], "unpinned": [], "existing_pass": False, "plain_pass": False, "restore": _rst_ok, "a1_8_sha": _S8, "step8_sha": _S8, "restore_sha": _RS,
        "forks9": _F9, "ref9": dict(_r9), "forks16": _F16, "a1_16": dict(_r16), "base_lr": 1e-4, "warmup": 500.0, "fork_checks": _FC, "nonfinite": False,
        "copies": _CP, "replay_reading": "EXACT", "ratios": _R10, "five": _fw({"A1": 1.0, "F1": 1.2, "F2": 0.9, "F3": 1.0, "F4": 1.1})}
check("adjudicate2: all six gates -> ADJUDICATED_PASS", ADJ.decide(_FOK)[:2] == ("ADJUDICATED_PASS", True), ADJ.decide(_FOK))
for nm_, over, lab in (("an input missing", {"missing": ["runs/x"]}, "INVALID"), ("an input script unpinned", {"unpinned": ["scripts/wan_det_compare.py"]}, "INVALID"),
                       ("a PASS already in the registry", {"existing_pass": True}, "REFUSED"), ("all four forks pass the frozen tolerance", {"plain_pass": True}, "PLAIN_PASS_PATH"),
                       ("G1 miss", {"restore": {**_rst_ok, "ok": False, "status": "MISMATCH"}}, "FAIL_RESTORE"),
                       ("G2 miss", {"ref9": {**_r9, "lr": 2e-06}}, "FAIL_RESTORE"), ("G3 miss", {"nonfinite": True}, "FAIL_RESTORE"),
                       ("G4 replay RESTART_CHANGES", {"replay_reading": "RESTART_CHANGES"}, "FAIL"), ("G4 replay NOT_REPEATABLE (kernel)", {"replay_reading": "NOT_REPEATABLE"}, "INVALID"),
                       ("G4 replay INVALID (crash)", {"replay_reading": "INVALID"}, "INVALID"),
                       ("G5 miss, A1 not farthest", {"ratios": {**_R10, "A1-F2": (17.2, 1.0)}}, "INCONCLUSIVE"),
                       ("G5 miss, A1 uniquely farthest", {"ratios": {**_R10, "A1-F2": (17.2, 1.0)}, "five": _fw({"A1": 3.0, "F1": 1.2, "F2": 0.9, "F3": 1.0, "F4": 1.1})}, "DIAGNOSE"),
                       ("G6 tie", {"five": _fw({"A1": 1.2, "F1": 1.2, "F2": 0.9, "F3": 1.0, "F4": 1.1})}, "INCONCLUSIVE")):
    lab_, ok_, why_ = ADJ.decide({**_FOK, **over})
    check(f"adjudicate2 repro: {nm_} -> {lab}, nothing appended", lab_ == lab and not ok_, (lab_, why_))
with _tf.TemporaryDirectory() as td:
    _gates = f"{td}/gates.jsonl"; open(_gates, "w").write(json.dumps({"kind": "overfit", "gate_key": "6a01139c7338c56b", "status": "PASS"}) + "\n")
    _fz = f"{td}/FREEZE.md"
    def _gf(a_):
        F_ = _cp.deepcopy(_FOK); F_["existing_pass"] = any(r.get("kind") == "resume_test" and r.get("status") == "PASS" for r in ADJ.records(a_.gates))
        F_.update(fork_checks={f: {**_chk, "gate_key": ["6a01139c7338c56b", "6a01139c7338c56b"]} for f in ADJ.FORKS}, distances={}, fail_counts={}, jobs={})
        return F_
    _args = ["--control_job", "9001", "--replay_job", "9002", "--root", td, "--gates", _gates, "--freeze", _fz]
    open(_fz, "w").write("```\n```\n")
    with _cl.redirect_stdout(_io.StringIO()):
        rc_ = ADJ.main(_args, gather_fn=_gf)
    check("adjudicate2 repro: its own sha not pinned -> refused before reading anything, nothing appended", rc_ == 1 and len(ADJ.records(_gates)) == 1)
    open(_fz, "w").write(f"```\n{WS.sha256_file('scripts/wan_resume_adjudicate2.py')}  scripts/wan_resume_adjudicate2.py\n```\n")
    before_ = open(_gates, "rb").read()
    with _cl.redirect_stdout(_io.StringIO()):
        rc1 = ADJ.main(_args, gather_fn=_gf)
    G_ = ADJ.records(_gates)
    check("adjudicate2: all gates -> ONE resume_test PASS appended (adjudicated, astra_countersign pending, rule, jobs, original FAIL 3757188, "
          "ratios + ceiling), earlier bytes untouched", rc1 == 0 and len(G_) == 2 and open(_gates, "rb").read().startswith(before_)
          and G_[1]["kind"] == "resume_test" and G_[1]["status"] == "PASS" and G_[1]["adjudicated"] is True and G_[1]["astra_countersign"] == "pending"
          and G_[1]["rule"] == "council/resume-r2-fable.md" and G_[1]["original_verdict"] == "FAIL" and G_[1]["original_job"] == "3757188"
          and G_[1]["control_job"] == "9001" and G_[1]["replay_job"] == "9002" and G_[1]["gate_key"] == "6a01139c7338c56b" and len(G_[1]["ratios"]) == 10, G_[-1])
    check("adjudicate2: the frozen MODE=train gate check accepts the appended record (gates_ok)", WP.gates_ok(_gates, "6a01139c7338c56b")[0])
    with _cl.redirect_stdout(_io.StringIO()) as _o:
        rc2 = ADJ.main(_args, gather_fn=_gf)
    check("adjudicate2 repro: a repeat call refuses (one adjudicated resume PASS per key), nothing appended", rc2 == 1 and len(ADJ.records(_gates)) == 2
          and "REFUSED" in _o.getvalue(), _o.getvalue()[-200:])
    class _A: pass
    a_ = _A(); a_.root, a_.control_job, a_.ab_job, a_.replay_job, a_.freeze, a_.gates, a_.gate_key = td, "9001", "3757463", "9002", _fz, _gates, "6a01139c7338c56b"
    F_ = ADJ.gather(a_)
    check("adjudicate2 repro: missing control / A1 files -> listed, decide -> INVALID (never a result label)", F_["missing"] and ADJ.decide(F_)[0] == "INVALID", F_["missing"][:3])
if _torch is None:
    print("SKIP G5 unrounded-vs-printed ratio check (torch unavailable here)")
else:
    with _tf.TemporaryDirectory() as td:
        _, ka = _train_ck(16, seed=3); _, kb = _train_ck(16, seed=4)
        for k_, c_ in (("a", ka), ("b", kb)):
            c_.update(pick_chain="c", gate_key="6a01139c7338c56b", init_sha="i"); _torch.save(c_, f"{td}/{k_}.pt")
        _js = ADJ.frozen_check(f"{td}/a.pt", f"{td}/b.pt")
        w_, ad_ = ADJ.worst_ratios(ka, kb)
        check("G5: the unrounded recomputation equals the frozen checker's printed worst weight / Adam ratios (3 decimals)",
              "error" not in _js and abs(round(w_, 3) - _js["worst_weight_ratio"][0][0]) < 1e-9 and abs(round(ad_, 3) - _js["worst_adam_ratio"][0][0]) < 1e-9,
              (w_, ad_, _js.get("worst_weight_ratio", [None])[:1], _js.get("worst_adam_ratio", [None])[:1]))
# stage audit
_spau = _ilu.spec_from_file_location("wan_stage_audit", "scripts/wan_stage_audit.py"); AUD = _ilu.module_from_spec(_spau); _spau.loader.exec_module(AUD)
with _tf.TemporaryDirectory() as td:
    lg = f"{td}/log.jsonl"
    open(lg, "w").write(json.dumps({"startup": {"job": "111"}}) + "\n" + json.dumps({"update": 1}) + "\n" + json.dumps({"update": 100}) + "\n"
                        + json.dumps({"startup": {"job": "222"}}) + "\n" + json.dumps({"update": 101}) + "\n")
    check("audit trigger: the train job's first 32-update block = its first log record at >= start + 32 (the frozen trainer logs 1, 100, 200, ...)",
          AUD.block_done(lg, "111")[0] is True and AUD.block_done(lg, "222")[0] is False and AUD.block_done(lg, "333")[0] is False)
    open(lg, "a").write(json.dumps({"update": 200}) + "\n")
    check("audit trigger: job 222 resumed at 100 -> done once it logs 200 (>= 132); a record of another job never triggers", AUD.block_done(lg, "222")[0] is True
          and AUD.block_done(lg, "222")[1]["start"] == 100)
_au = open("slurm/wan_stage_audit.sh").read()
check("audit job: CPU, off-ledger (no heartbeat), runs scripts/wan_stage_audit.py for TRAIN_JOB on STAGE", "mrv.wan_plan beat" not in _au
      and "scripts/wan_stage_audit.py --train_job $TRAIN_JOB --stage $STAGE" in _au)
with _tf.TemporaryDirectory() as td:  # audit functional: a staged set re-hashed against the manifest; a corrupted copy / foreign receipt fails
    td = os.path.realpath(td); root = f"{td}/scr"; os.makedirs(root); os.makedirs(f"{td}/cache"); os.makedirs(f"{td}/tokens"); os.makedirs(f"{td}/wan/vae")
    files = {}
    for sc in ("scene-a", "scene-d"):
        for k in ("cache", "tokens"):
            for ext in ("pt", "json"):
                f = f"{td}/{k}/{sc}.{ext}"; open(f, "wb").write((sc + k + ext).encode() * 40)
                files[WS.norm(f)] = {"sha256": WS.sha256_file(f), "size": os.path.getsize(f), "mtime": os.stat(f).st_mtime}
    open(f"{td}/wan/vae/config.json", "w").write("{}")
    json.dump({"version": WS.MANIFEST_VERSION, "files": files, "roots": {"cache": f"{td}/cache", "tokens": f"{td}/tokens"}, "use_tokens": True,
               "split": {"train": ["scene-a"], "dev": ["scene-d"]}, "wan": {"dir": f"{td}/wan", "files": {"vae/config.json": {"sha256": WS.sha256_file(f"{td}/wan/vae/config.json"), "size": 2}}}},
              open(f"{td}/man.json", "w"))
    stg = f"{root}/mrv_stage_s1"
    _r = _sp.run([sys.executable, "-m", "mrv.wan_scratch", "stage", "--manifest", f"{td}/man.json", "--stage", stg, "--out", f"{td}/p.json"], capture_output=True, text=True,
                 env={**os.environ, "PYTHONPATH": os.getcwd(), "MRV_SCRATCH_ROOT": root, "SLURM_JOB_ID": "5151"})
    r_ok = AUD.audit(stg, f"{td}/man.json", "5151")
    check("audit functional: the train job's own staged set re-hashes equal to the manifest -> ok", _r.returncode == 0 and r_ok["ok"] and r_ok["files"] == 9, (r_ok, _r.stderr[-200:]))
    check("audit repro: a receipt of another job -> fails", not AUD.audit(stg, f"{td}/man.json", "5152")["ok"])
    open(f"{stg}/tokens/scene-a.pt", "r+b").write(b"Z")
    r_bad = AUD.audit(stg, f"{td}/man.json", "5151")
    check("audit repro: one staged byte changed on disk -> fails, the file named", not r_bad["ok"] and any("tokens/scene-a.pt" in m for m in r_bad["mismatches"]), r_bad)
    os.remove(f"{stg}/cache/scene-d.json")
    check("audit repro: a staged file missing -> fails", not AUD.audit(stg, f"{td}/man.json", "5151")["ok"])
    open(f"{td}/log.jsonl", "w").write(json.dumps({"startup": {"job": "5151"}}) + "\n" + json.dumps({"update": 1}) + "\n" + json.dumps({"update": 100}) + "\n")
    with _cl.redirect_stdout(_io.StringIO()):
        rc_ = AUD.main(["--train_job", "5151", "--stage", stg, "--manifest", f"{td}/man.json", "--run_dir", td, "--out", f"{td}/aud.json", "--no_scancel"])
    check("audit CLI: triggered by the job's update-100 record, a corrupted stage -> exit 5 with the record written", rc_ == 5 and json.load(open(f"{td}/aud.json"))["ok"] is False)
# restore off Lustre in the billed control job; the replay script unchanged
_rcs = open("slurm/wan_resume_control.sh").read()
check("resume-r2 (iii) control: the Wan folder is staged to this job's scratch folder BEFORE the restore when no receipt exists (reuse mode), the folder "
      "must be loadable, and the restore must report the staged folder as its source (else INVALID exit 3)",
      _rcs.index('if [ ! -f "$STAGE/STAGED.json" ]; then') < _rcs.index("mrv.wan_scratch stage --manifest $MANIFEST --stage $STAGE --wan_only")
      < _rcs.index("wan_restore_check2.py restore --ckpt $A1/ckpt_8.pt --wan $STAGE/wan") and "[ -f $STAGE/wan/transformer/config.json ]" in _rcs
      and "s=='staged folder'" in _rcs and "did not build from the staged scratch folder" in _rcs)
check("resume-r2 (iii) replay: the restore follows smoke + S, which staged the scratch folder, and reads --wan $STAGE/wan",
      _dsh.index("leg smoke 1 $SM") < _dsh.index("leg S 0 $S") < _dsh.index("wan_restore_check2.py restore --ckpt $S/ckpt_8.pt --wan $STAGE/wan"))
# ---- Fable 19:30 (a4) / main thread: a slow stage-in is a COST, not a stop
_spv = _ilu.spec_from_file_location("wan_stage_verdict", "scripts/wan_stage_verdict.py"); SV = _ilu.module_from_spec(_spv); _spv.loader.exec_module(SV)
_p1 = {"cold": True, "hash_equals_manifest": True, "files": 900, "total_files": 900, "mb_s": 51.4, "mem": {"peak": 120e9, "oom_kill": 0}, "mem_request": 170 * (1 << 30)}
_p2 = {"cold": False, "files": 0, "total_files": 900, "reused_files": 900, "recopied_after_rehash": 0, "rehash_s": 200.0, "mem": {"peak": 125e9, "oom_kill": 0}}
ok_, r_ = SV.verdict(_p1, _p2)
check("C7 amended: 51.4 MB/s (the measured rehearsal) passes, the rate recorded as informational with band 'cost (45-55)'",
      ok_ and r_["informational"]["mb_s"] == 51.4 and r_["informational"]["p1_mb_s_ge_55"] is False and r_["informational"]["band"].startswith("cost") and "p1_mb_s_ge_55" not in r_["lines"], r_)
ok_, r_ = SV.verdict({**_p1, "mb_s": 40.0}, _p2)
check("C7 amended: 40 MB/s still passes (cost, not a stop), flagged for council", ok_ and r_["informational"]["band"].startswith("below 45"))
check("C7 amended: >= 55 recorded as the signed line met", SV.verdict({**_p1, "mb_s": 60.0}, _p2)[1]["informational"]["band"].startswith("signed line met"))
for nm_, a1, a2 in (("re-hash 6 min", {}, {"rehash_s": 360.0}), ("one file re-copied", {}, {"recopied_after_rehash": 1, "files": 1}), ("an OOM kill", {}, {"mem": {"peak": 1e9, "oom_kill": 1}}),
                    ("peak above the request", {}, {"mem": {"peak": 190e9, "oom_kill": 0}}), ("process 1 not cold / a hash mismatch", {"hash_equals_manifest": False}, {})):
    check(f"C7 amended repro: {nm_} still FAILS", not SV.verdict({**_p1, **a1}, {**_p2, **a2})[0])
_sr = open("slurm/stage_rehearsal.sh").read()
check("C7 amended: the stage rehearsal job uses scripts/wan_stage_verdict.py (mrv/wan_scratch.py, bound by the replay record, unchanged)",
      "$PY scripts/wan_stage_verdict.py --p1 $O/p1.json --p2 $O/p2.json --sample $O/mem_sample.json --out $O/verdict.json; RC=$?" in _sr
      and "-m mrv.wan_scratch rehearsal_verdict" not in _sr)
# ---- S2 timing script: pure helpers (no torch needed), overall peak, gradient verdict, configurations
_spt = _ilu.spec_from_file_location("wan_s2_step_timing", "scripts/wan_s2_step_timing.py"); S2T = _ilu.module_from_spec(_spt); _spt.loader.exec_module(S2T)
check("S2 timing (Neon W2): overall_peak = the max over ALL parts (48 GB real-score forward beats a 38 GB backward)",
      S2T.overall_peak({"student_rollout_grad": 20.0, "real_score_fwd": 48.0, "student_bwd": 38.0, "critic_fwd_bwd": 30.0}) == 48.0 and S2T.overall_peak({}) == 0.0)
def _raises(f):
    try:
        f()
    except (SystemExit, Exception):  # noqa: BLE001
        return True
    return False
check("S2 timing (S1 / Fable (a)4): --configs parses global_batch:lead_in:roles in the given order; malformed items refuse",
      S2T.parse_configs("16:2:shared,8:2:shared,16:0:both,8:0:both") == [(16, 2, "shared"), (8, 2, "shared"), (16, 0, "both"), (8, 0, "both")]
      and all(_raises(lambda c=c: S2T.parse_configs(c)) for c in ("16:2", "16:x:shared", "16:2:mixed", "", "0:0:both"))
      and _raises(lambda: S2T.parse_configs("3:0:both", micro=2)))
_row = lambda ok, nz: {"gradient_isolation": {"ok": ok, "student_grads_nonzero": nz}}
check("S2 timing (Neon M1b): a layout is isolated only if every rep is AND the nonzero student-gradient check ran (rep >= 1 after a critic step)",
      S2T.mode_summary([_row(True, None), _row(True, True)], 5)[0] is True and S2T.mode_summary([_row(True, None)], 5)[0] is False
      and S2T.mode_summary([_row(True, None), _row(True, False)], 5)[0] is False and S2T.mode_summary([_row(True, None), _row(True, None)], 0)[0] is False
      and "NOT exercised" in S2T.mode_summary([_row(True, None)], 5)[2])
check("S2 timing: an OOM layout is a result, an error / non-isolated layout a failure (exit 4)",
      not S2T.layout_failed({"oom": "x"}) and S2T.layout_failed({"error": "x"}) and S2T.layout_failed({"gradient_isolation_ok": False})
      and not S2T.layout_failed({"gradient_isolation_ok": True}))
_tsrc = open("scripts/wan_s2_step_timing.py").read()
check("S2 timing (Neon 21:30 (2)): each layout runs inside try / finally (wrapper uninstalled, trainable tensors restored, grads dropped); the JSON is "
      "rewritten after every layout; USR1 / TERM caught; max_memory_reserved recorded",
      "try:\n        return _run_mode(" in _tsrc and "finally:\n        holder[\"cw\"].uninstall()" in _tsrc and "dump(out, a.out)   # after EVERY layout" in _tsrc
      and "signal.SIGUSR1, signal.SIGTERM" in _tsrc and "max_memory_reserved" in _tsrc and "--fault_inject is for off-ledger" in _tsrc)
if _torch is None:
    print("SKIP S2 timing tiny runs: multi-configuration, nonzero gradients, injected OOM / error recovery (torch unavailable here)")
else:
    _T = [sys.executable, "scripts/wan_s2_step_timing.py", "--tiny", "1", "--device", "cpu", "--dtype", "fp32", "--shared_exit", "1", "--stop_at_exit", "1",
          "--critic_steps", "1", "--reps", "2", "--warm", "0", "--planes", "2", "--substeps", "1000,400"]
    _env = {**os.environ, "PYTHONPATH": os.getcwd()}
    with _tf.TemporaryDirectory() as td:
        _r = _sp.run(_T + ["--configs", "2:2:shared,2:0:both", "--out", f"{td}/t.json"], capture_output=True, text=True, env=_env)
        tj = json.load(open(f"{td}/t.json")) if os.path.exists(f"{td}/t.json") else {}
        md = {f"{c['name']}/{m}": v for c in tj.get("configs", []) for m, v in c["modes"].items()}
        check("S2 timing (tiny, CPU): ONE process runs 2:2:shared then 2:0:both (Wan built once, load recorded); every layout isolated with the NONZERO "
              "student-gradient check exercised on rep 1; lead-in 2 + 2 scored planes = 4 appends; attention restored after each layout",
              _r.returncode == 0 and tj.get("complete") is True and list(md) == ["b2_lead2_shared/shared", "b2_lead0_both/shared", "b2_lead0_both/separate"]
              and all(v["gradient_isolation_ok"] and v["student_grads_nonzero_checked"] and v["processors_restored"] for v in md.values())
              and md["b2_lead2_shared/shared"]["rows"][0]["appends_last_window"] == 4 and md["b2_lead2_shared/shared"]["rows"][1]["gradient_isolation"]["student_grads_nonzero"] is True
              and md["b2_lead2_shared/shared"]["rows"][0]["gradient_isolation"]["student_grads_nonzero"] is None and isinstance(tj.get("load", {}).get("build_s"), float),
              _r.stderr[-400:])
        _r = _sp.run(_T + ["--configs", "2:1:shared,2:0:shared,2:2:shared", "--fault_inject", "oom:b2_lead1_shared/shared;error:b2_lead0_shared/shared",
                           "--out", f"{td}/f.json"], capture_output=True, text=True, env=_env)
        fj = json.load(open(f"{td}/f.json")) if os.path.exists(f"{td}/f.json") else {}
        _spd0 = _ilu.spec_from_file_location("wan_s2_dryrun0", "scripts/wan_s2_dryrun.py"); _D0 = _ilu.module_from_spec(_spd0); _spd0.loader.exec_module(_D0)
        check("S2 timing (Neon 21:30 (2)): an injected OOM is recorded and the NEXT configuration still runs with the stock attention; an injected error "
              "is recorded and fails the job (exit 4); the clean configuration after both is isolated", _r.returncode == 4 and _D0.fault_ok(fj), (_r.returncode, fj.get("failed_layouts")))
        _r = _sp.run(_T[:-8] + ["--reps", "1", "--warm", "0", "--critic_steps", "1", "--planes", "2", "--global_batch", "2", "--roles", "shared", "--out", f"{td}/one.json"],
                     capture_output=True, text=True, env=_env)
        oj = json.load(open(f"{td}/one.json")) if os.path.exists(f"{td}/one.json") else {}
        check("S2 timing: the old single-config flags still work (top-level global_batch / lead_in / modes); ONE rep cannot exercise the nonzero check -> exit 4",
              _r.returncode == 4 and oj.get("global_batch") == 2 and oj.get("lead_in") == 0 and "shared" in oj.get("modes", {})
              and oj["modes"]["shared"]["gradient_isolation_ok"] is False, _r.stderr[-300:])
        _r = _sp.run(_T + ["--configs", "2:0:shared", "--fault_inject", "oom:b2_lead0_shared/shared", "--ledger", "runs/x.jsonl", "--tiny", "0", "--out", f"{td}/n.json"],
                     capture_output=True, text=True, env=_env)
        check("S2 timing repro: --fault_inject with a ledger (a billed run) refuses", _r.returncode != 0 and "off-ledger" in (_r.stdout + _r.stderr))
# ---- S2 wall forecast: information + the in-job clock check's prices (no compute plan, owner 29 Nov: no cap, never a refusal)
_spw = _ilu.spec_from_file_location("wan_s2_wall_forecast", "scripts/wan_s2_wall_forecast.py"); S2W = _ilu.module_from_spec(_spw); _spw.loader.exec_module(S2W)
check("S2 wall forecast: --selftest (work counts, unit scaling, formula, NOT_PRICED on missing measurements) passes", S2W.selftest()[0],
      [x for x in S2W.selftest()[1] if not x[1]])
_parts1 = {p_: 0.5 for p_ in S2W.PARTS}
_tiny = {"planes": 2, "substeps": [1000, 400], "stop_at_exit": True, "real_passes": 1, "critic_steps": 1, "micro": 1, "load": {"import_s": 12.0, "build_s": 90.0},
         "configs": [{"name": "b2_lead2_shared", "global_batch": 2, "lead_in": 2, "modes": {"shared": {"rows": [{"rep": 0, "parts_s": {p_: 9.0 for p_ in S2W.PARTS}},
                                                                                                             {"rep": 1, "parts_s": _parts1}], "setup_s": 2.0}}}]}
with _tf.TemporaryDirectory() as td:
    json.dump({"tiny_timing": _tiny, "stage_record": {"wall_s": 120.0, "wan_only": True}, "gpu": "NVIDIA H200 MIG 1g.18gb"}, open(f"{td}/dry.json", "w"))
    with _cl.redirect_stdout(_io.StringIO()) as _o:
        rc_ = S2W.main(["--rehearsal", f"{td}/dry.json", "--out", f"{td}/w.json"])
    wj = json.load(open(f"{td}/w.json"))
    check("S2 wall forecast: priced from the rehearsal's LAST row (rep 1, warm), stage-in 120 s + load 102 s, separate NOT rehearsed priced as shared + 60 s, "
          "assumptions and the cumulative minutes printed (information); priced -> exit 0 whatever the minutes (no cap)",
          wj["raw_s"]["stage_in_s"] == 120.0 and wj["raw_s"]["model_load_s"] == 102.0 and wj["per_layout"][0]["rehearsal_row"]["rep"] == 1
          and next(x_ for x_ in wj["per_layout"] if x_["layout"] == "separate")["priced_from"].startswith("shared") and "WAN_S2_WALL assumptions" in _o.getvalue()
          and "cumulative" in _o.getvalue() and rc_ == 0 and wj["decision"] == "PRICED" and "cap_min" not in wj, (rc_, wj.get("billed_min")))
    check("no compute plan: the wall forecast has no --cap_min and never prints GO / REFUSE",
          "--cap_min" not in open("scripts/wan_s2_wall_forecast.py").read() and "REFUSE" not in open("scripts/wan_s2_wall_forecast.py").read())
    json.dump({"tiny_timing": {**_tiny, "load": {}}, "stage_record": None}, open(f"{td}/old.json", "w"))
    with _cl.redirect_stdout(_io.StringIO()) as _o:
        rc_ = S2W.main(["--rehearsal", f"{td}/old.json"])
    check("S2 wall forecast repro: a record from the old timing script (no load measurement, no stage record) -> NOT_PRICED exit 2, both named as missing",
          rc_ == 2 and "model load" in _o.getvalue() and "stage-in" in _o.getvalue(), _o.getvalue())
    check("S2 wall forecast (Fable 22:30 item 1 / Neon W1): the speed-ratio route is GONE (no speed_ratio, no --speed_logs; speed fixed at 1.0)",
          not hasattr(S2W, "speed_ratio") and "--speed_logs" not in open("scripts/wan_s2_wall_forecast.py").read() and wj["assumptions"]["speed_rehearsal_to_target"] == 1.0)
# ---- CPU test record (the suite runs in its own CPU job, never inside the slice allocation)
_spq = _ilu.spec_from_file_location("wan_test_record", "scripts/wan_test_record.py"); TRQ = _ilu.module_from_spec(_spq); _spq.loader.exec_module(TRQ)
with _tf.TemporaryDirectory() as td:
    ok_, why_ = TRQ.check(td)
    check("CPU test record repro: none for the current files -> refused", not ok_ and "no CPU test record" in why_)
    shas_ = TRQ.file_shas(); rp_ = os.path.join(td, f"{TRQ.key_of(shas_)}.json")
    good_ = {"files": shas_, "ok": True, "torch": "2.x", "when": __import__("time").time(), "suites": {s_: {"rc": 0} for s_ in TRQ.SUITES}}
    json.dump(good_, open(rp_, "w"))
    check("CPU test record: a recent passing record (with torch) for the current files -> accepted", TRQ.check(td)[0], TRQ.check(td)[1])
    for nm_, over in (("older than 24 h", {"when": 0.0}), ("ran without torch (checks skipped)", {"torch": None}), ("failed", {"ok": False, "suites": {}}),
                      ("lists other file hashes", {"files": {**shas_, "scripts/wan_tests.py": "0" * 64}})):
        json.dump({**good_, **over}, open(rp_, "w"))
        check(f"CPU test record repro: a record that {nm_} -> refused", not TRQ.check(td)[0])
check("CPU test record: the key binds both suites, itself, the CPU job, the S2 job + helpers and every mrv/*.py",
      {"scripts/wan_tests.py", "scripts/wan_tests_r2.py", "scripts/wan_test_record.py", "slurm/wan_cpu_tests.sh", "slurm/wan_s2_timing.sh", "scripts/wan_s2_step_timing.py",
       "scripts/wan_s2_wall_forecast.py", "mrv/wan_causal.py", "mrv/wan_hw.py"} <= set(TRQ.bound()))
_ct = open("slurm/wan_cpu_tests.sh").read()
check("CPU test job: no GPU (no --gres, CUDA_VISIBLE_DEVICES empty), no ledger, runs scripts/wan_test_record.py make and exits with its code",
      "--gres" not in _ct and "CUDA_VISIBLE_DEVICES=" in _ct and "wan_plan beat" not in _ct and "$PY scripts/wan_test_record.py make; RC=$?" in _ct and "exit $RC" in _ct)
# ---- S2 dry run (rehearsal hardware only, NOT_REHEARSED, helpers, forecast exercised)
from mrv import wan_hw as HW
check("rehearsal hardware: 1g slice / A6000 / 2080 Ti allowed; an h200 3g slice, a full H200, an unknown or no GPU refused; a '1g' name with 70 GB visible refused",
      [HW.gpu_class(n_) for n_ in ("NVIDIA H200 MIG 1g.18gb", "NVIDIA RTX A6000", "NVIDIA GeForce RTX 2080 Ti")] == ["h200_1g", "a6000", "2080ti"]
      and all(HW.gpu_class(n_) not in HW.ALLOWED for n_ in ("NVIDIA H200 MIG 3g.71gb", "NVIDIA H200", "Tesla V100", ""))
      and HW.gpu_class("NVIDIA H200 MIG 1g.18gb", 70.0) not in HW.ALLOWED and HW.gpu_class("NVIDIA H200 MIG 1g.18gb", 16.0) == "h200_1g")
_spd = _ilu.spec_from_file_location("wan_s2_dryrun", "scripts/wan_s2_dryrun.py"); S2D = _ilu.module_from_spec(_spd); _spd.loader.exec_module(S2D)
with _tf.TemporaryDirectory() as td:
    ok_, why_ = S2D.check(td)
    check("S2 dry-run rule repro: no record for the current script sha -> refused", not ok_ and "no dry-run record" in why_)
    cur_ = S2D.helper_shas(); rp_ = S2D.record_path(td)
    json.dump({"ok": True, "helpers": {**cur_, "scripts/wan_s2_step_timing.py": "0" * 64}, "steps": [], "gpu_class": "h200_1g"}, open(rp_, "w"))
    check("S2 dry-run rule repro: a record for another timing-script hash -> refused, named", not S2D.check(td)[0] and "wan_s2_step_timing.py" in S2D.check(td)[1])
    json.dump({"ok": False, "helpers": cur_, "steps": [{"name": "timing on the real model", "ok": False}], "gpu_class": "h200_1g"}, open(rp_, "w"))
    check("S2 dry-run rule repro: a failed record -> refused", not S2D.check(td)[0])
    json.dump({"ok": True, "helpers": cur_, "steps": [], "gpu": "NVIDIA H200 MIG 3g.71gb", "gpu_class": "h200_3g"}, open(rp_, "w"))
    check("S2 dry-run rule repro (Neon 21:30): an 'ok' record made on a 3g slice -> refused (not rehearsal hardware)", not S2D.check(td)[0] and "rehearsal hardware" in S2D.check(td)[1])
    json.dump({"ok": True, "helpers": cur_, "steps": [], "gpu_class": "h200_1g"}, open(rp_, "w"))
    check("S2 dry-run rule: a passing record for the current hashes made on a 1g slice -> accepted", S2D.check(td)[0])
check("S2 dry-run (Neon M1a): the record binds the script, timing, wall forecast, itself, the causal wrapper, scratch, BOTH test suites, the CPU "
      "test job + record tool and the hardware helper (the S2 budget forecast is deleted)", set(S2D.HELPERS) == {"slurm/wan_s2_timing.sh", "scripts/wan_s2_step_timing.py",
      "scripts/wan_s2_wall_forecast.py", "scripts/wan_s2_dryrun.py", "mrv/wan_causal.py", "mrv/wan_scratch.py", "scripts/wan_tests.py", "scripts/wan_tests_r2.py",
      "slurm/wan_cpu_tests.sh", "scripts/wan_test_record.py", "mrv/wan_hw.py", "mrv/wan_dmd.py", "mrv/wan_s2data.py"})
check("S2 dry-run rule (ii): on a 1g slice the tiny timing runs 'shared' and lists the separate layout NOT_REHEARSED; on an A6000 both layouts run",
      S2D.rehearsal_layouts("h200_1g")[0] == "shared" and "separate" in S2D.rehearsal_layouts("h200_1g")[1][0] and S2D.rehearsal_layouts("a6000") == ("both", []))
_dsrc = open("scripts/wan_s2_dryrun.py").read()
check("S2 dry-run (Neon M1b / pin-verify 5): the tiny timing uses --reps 2 (the nonzero check runs); the wall forecast runs --selftest and computes a "
      "number (exit 0, no cap); no S2 budget forecast; the GPU is recorded",
      '"--reps", "2", "--warm", "0"' in _dsrc and "wan_s2_forecast.py" not in _dsrc and "--cap_min" not in _dsrc
      and '"scripts/wan_s2_wall_forecast.py", "--selftest"' in _dsrc and '"gpu": gname' in _dsrc and "(0, 1)" not in _dsrc)
_tok = {"configs": [{"name": "b2_lead2_shared", "modes": {"shared": {"gradient_isolation_ok": True, "student_grads_nonzero_checked": True, "processors_restored": True}}}],
        "wan": "/s/wan", "complete": True}
check("S2 dry-run: the clean tiny record passes only with isolation, the nonzero check, restored attention and the staged folder",
      S2D.tiny_ok(_tok, "shared", "/s/wan")[0] and not S2D.tiny_ok(_tok, "both", "/s/wan")[0] and not S2D.tiny_ok(_tok, "shared", "/other")[0]
      and not S2D.tiny_ok({**_tok, "configs": [{"name": "x", "modes": {"shared": {"gradient_isolation_ok": True, "student_grads_nonzero_checked": False,
                                                                                  "processors_restored": True}}}]}, "shared", "/s/wan")[0])
_s2 = open("slurm/wan_s2_timing.sh").read()
check("no compute plan (owner 29 Nov): S2 has no hour cap; the header asks the partition maximum and the clock check's deadline is the job's own "
      "Slurm limit - 6 min (orderly stop before wall time)",
      _s2.splitlines()[1] == "#SBATCH --time=2-00:00:00" and "HARD CAP" not in _s2 and "CAP_MIN" not in _s2 and "squeue -h -j $J -o %l" in _s2
      and "not <= 1:00:00" not in _s2 and "DEADLINE_MIN=$(" in _s2 and "int(s // 60 - 6)" in _s2)
check("S2 slurm (Neon S1): no test suite inside the allocation; instead the CPU test-record gate, all BEFORE the heartbeat: REHEARSAL exits first, then the "
      "time-limit read < dry-run check < CPU test record < wall forecast (information) < sweep < free < heartbeat",
      "$PY scripts/wan_tests.py" not in _s2.split("cd $HOME/mini-reality-view", 1)[1] and _s2.index('if [ "$REHEARSAL" = 1 ]') < _s2.index("squeue -h -j $J")
      < _s2.index("$PY scripts/wan_s2_dryrun.py --check") < _s2.index("$PY scripts/wan_test_record.py check") < _s2.index("$PY scripts/wan_s2_wall_forecast.py")
      < _s2.index("$PY -m mrv.wan_scratch sweep") < _s2.index("free --min_gb 150") < _s2.index("mrv.wan_plan beat") and "--cap_min" not in _s2
      and "running without the per-layout clock check" in _s2 and "$CLOCK --out $O/timing.json" in _s2)
check("S2 slurm (Fable 22:30 / Neon M2 / guard M5): ONE timing process, order 16:2:shared, 16:2:shared:cf0 + 16:2:shared:nb (optional, after the decisive one), "
      "8:2:shared, 16:0:shared, then the separates (each with a shared twin), converged settings, the staged Wan",
      _s2.count("scripts/wan_s2_step_timing.py --ckpt") == 1 and "CONFIGS=${CONFIGS:-16:2:shared,16:2:shared:cf0,16:2:shared:nb,8:2:shared,16:0:shared,16:0:separate,8:2:separate}" in _s2
      and '--configs "$CONFIGS"' in _s2 and "--planes 5 --substeps 1000,857,667,400 --t_commit 0 --stop_at_exit 1 --shared_exit 1" in _s2
      and "--critic_steps 5 --critic_fresh 1 --real_passes 1" in _s2 and "--wan $STAGE/wan" in _s2 and "CKPT=${CKPT:-runs/wan_ctest_overfit_3757187/ckpt.pt}" in _s2)
check("S2 slurm (Neon M1c): no '|| echo' swallowing a failure; a failed timing process exits with its code; no S2 budget forecast",
      "|| echo" not in _s2 and '[ $TRC -eq 0 ] || {' in _s2 and "exit $TRC; }" in _s2 and "wan_s2_forecast.py" not in _s2 and _s2.rstrip().endswith("exit 0"))
check("S2 slurm: the S2 ledger only; REHEARSAL refuses unless the GPU is rehearsal hardware, before the dry run; cleanup through the name-checked rm",
      "LEDGER=runs/wan_s2_ledger.jsonl" in _s2 and "wan_s1_ledger" not in _s2 and "alloc_s2_timing" in _s2
      and _s2.index("$PY scripts/wan_s2_dryrun.py --gpu_check") < _s2.index("$PY scripts/wan_s2_dryrun.py --make")
      and 'cleanup() { stop_beat; $PY -m mrv.wan_scratch rm "$STAGE"; }' in _s2 and "rm -rf" not in _s2)
# ---- deterministic replay comparator: label order (Neon pin-verify 21:38 item 1)
_spc = _ilu.spec_from_file_location("wan_det_compare_r2", "scripts/wan_det_compare.py"); DCR = _ilu.module_from_spec(_spc); _spc.loader.exec_module(DCR)
_okc = {"status": "ok", "exit_code": 0}; _TT = {"S_D1": True, "S_D2": True, "D1_D2": True}
_ref = {"status": "DET_OP_REFUSED", "exit_code": 11, "refused_op": "index_add_cuda_"}
check("det compare repro (Neon item 1): restore PASS, D1 refused an op (exit 11, no update-9 record -> u9 tooling) -> NOT_REPEATABLE, not INVALID",
      DCR.reading({}, [_okc, _okc, _ref, {"status": "missing", "exit_code": -1}], False, False, False, False, False, True, True)[0] == "NOT_REPEATABLE")
check("det compare repro (Neon item 1): unpinned tooling + a restore mismatch -> INVALID (pins decide first), not FAIL_RESTORE",
      DCR.reading({}, [_okc, _okc], True, False, False, True, False, False, False)[0] == "INVALID")
check("det compare: restore PASS, every leg ok, an update-9 record missing -> INVALID; a restore mismatch with D1 / D2 never run -> FAIL_RESTORE",
      DCR.reading({9: _TT, 16: _TT}, [_okc] * 4, True, True, False, False, False, True, True)[0] == "INVALID"
      and DCR.reading({}, [_okc, _okc, {"status": "missing", "exit_code": -1}] * 1, True, False, False, True, False, True, False)[0] == "FAIL_RESTORE")
_dcs2 = open("scripts/wan_det_compare.py").read()
check("det compare: main passes pins and the update-9 tooling apart (record keeps restore_tooling = record or u9 for older readers)",
      "u9_tooling = restore_pass and (u9_missing or not s8_sha)" in _dcs2 and "restore_tooling, pins_ok, u9_tooling)" in _dcs2
      and "restore_tooling=restore_tooling or u9_tooling" in _dcs2)
# ---- adjudicator v2: input gaps are INVALID, a NaN reads FAIL_RESTORE (Neon pin-verify 21:38 item 3)
for nm_, over in (("a fork's update-9 log record missing", {"forks9": {**_F9, "F2": None}}), ("a fork's update-16 log record missing", {"forks16": {**_F16, "F4": None}}),
                  ("old leg B's update-9 record missing", {"ref9": None}), ("A1's update-16 record missing", {"a1_16": None}),
                  ("the restore did not run (ran false)", {"restore": {**_rst_ok, "ran": False, "ok": False}}),
                  ("the restore COULD_NOT_RUN", {"restore": {**_rst_ok, "status": "COULD_NOT_RUN", "ok": False}}),
                  ("the restore record from another script", {"restore": {**_rst_ok, "restore_check_sha256": "X" * 64}}),
                  ("the restore record for another file", {"restore": {**_rst_ok, "ckpt_sha256": "7" * 64}}),
                  ("A1's step-8 file no longer matching step8.sha256", {"a1_8_sha": "9" * 64, "restore": {**_rst_ok, "ckpt_sha256": "9" * 64}})):
    lab_, ok_, why_ = ADJ.decide({**_FOK, **over})
    check(f"adjudicate2 repro (Neon item 3): {nm_} -> INVALID (never FAIL_RESTORE)", lab_ == "INVALID" and not ok_, (lab_, why_))
check("adjudicate2: a restore that ran and MISMATCHED still reads FAIL_RESTORE; built from Lustre still fails G1 (g1 itself) but the verdict is INVALID "
      "(Fable 22:30 item 3 (iii): a check of another build tested nothing)",
      ADJ.decide({**_FOK, "restore": {**_rst_ok, "ok": False, "status": "MISMATCH"}})[0] == "FAIL_RESTORE"
      and not ADJ.g1({**_rst_ok, "wan_source": "recipe repo id (offline HF cache)"}, _S8, _S8, _RS)[0]
      and ADJ.decide({**_FOK, "restore": {**_rst_ok, "wan_source": "recipe repo id (offline HF cache)"}})[0] == "INVALID")
_inf = float("inf"); _nan = float("nan")
check("adjudicate2 repro (Neon item 3 (2)): a NaN tensor (recomputed ratio inf vs a finite print) skips the cross-check, and the non-finite value reads "
      "FAIL_RESTORE through G3; equal finite ratios pass the cross-check, a disagreement fails it",
      ADJ.ratio_crosscheck_ok(_inf, 1.0, 16.5, 1.0) and ADJ.ratio_crosscheck_ok(_nan, _nan, 3.0, 2.0) and ADJ.ratio_crosscheck_ok(16.4999, 2.0001, 16.5, 2.0)
      and not ADJ.ratio_crosscheck_ok(16.4, 2.0, 16.5, 2.0) and ADJ.decide({**_FOK, "nonfinite": True})[0] == "FAIL_RESTORE")
check("adjudicate2: the replay comparator is re-run with --old (the update-9 reference job)", '"--old", str(a.old)' in open("scripts/wan_resume_adjudicate2.py").read())
# ---- resume control: dry-run gate + REHEARSAL (Neon pin-verify 21:38 item 2), mirroring the replay script
_rcs2 = open("slurm/wan_resume_control.sh").read()
check("resume control slurm: REHEARSAL=1 (rehearsal hardware only) exits before the pin check / heartbeat; the real run refuses without the dry-run record, "
      "checked after the pins and BEFORE the tests / heartbeat; the dry-run tool and hardware helper are pinned too",
      _rcs2.index('if [ "$REHEARSAL" = 1 ]') < _rcs2.index("$PY scripts/wan_resume_dryrun.py --gpu_check") < _rcs2.index("$PY scripts/wan_resume_dryrun.py --make")
      < _rcs2.index("not pinned in council/FREEZE-s1.md") < _rcs2.index("$PY scripts/wan_resume_dryrun.py --check") < _rcs2.index("$PY scripts/wan_tests.py > /dev/null || { echo \"WAN_TESTS failed\"; exit 3; }   # BEFORE")
      < _rcs2.index("mrv.wan_plan beat") and "scripts/wan_fork_copy.py mrv/wan_scratch.py scripts/wan_resume_dryrun.py mrv/wan_hw.py scripts/wan_tests.py" in _rcs2
      and "--export=ALL,REHEARSAL=1 slurm/wan_resume_control.sh" in _rcs2 and "rm -rf" not in _rcs2)
_spr2 = _ilu.spec_from_file_location("wan_resume_dryrun", "scripts/wan_resume_dryrun.py"); RDR = _ilu.module_from_spec(_spr2); _spr2.loader.exec_module(RDR)
with _tf.TemporaryDirectory() as td:
    check("resume dry-run rule repro: no record for the current control script -> refused", not RDR.check(td)[0] and "no dry-run record" in RDR.check(td)[1])
    cur_ = RDR.helper_shas(); rp_ = RDR.record_path(td)
    json.dump({"ok": True, "helpers": {**cur_, "scripts/wan_restore_check2.py": "0" * 64}, "steps": [], "gpu_class": "h200_1g"}, open(rp_, "w"))
    check("resume dry-run rule repro: a record for another restore-check hash -> refused, named", "wan_restore_check2.py" in RDR.check(td)[1])
    json.dump({"ok": True, "helpers": cur_, "steps": [], "gpu_class": "h200_3g"}, open(rp_, "w"))
    check("resume dry-run rule repro: an ok record from a 3g slice -> refused", not RDR.check(td)[0])
    json.dump({"ok": True, "helpers": cur_, "steps": [], "gpu_class": "a6000"}, open(rp_, "w"))
    check("resume dry-run rule: a passing record for the current hashes on an A6000 -> accepted", RDR.check(td)[0])
check("resume dry-run: binds the control script, restore check v2, summary, verdict v2, resume_ctl, reuse check, fork copy, scratch, itself, the hardware "
      "helper and wan_tests.py; the six trainer legs are listed NOT rehearsed", set(RDR.HELPERS) == {"slurm/wan_resume_control.sh", "scripts/wan_restore_check2.py",
      "scripts/wan_resume_summary.py", "scripts/wan_resume_control_verdict2.py", "mrv/wan_resume_ctl.py", "scripts/wan_resume_reuse_check.py", "scripts/wan_fork_copy.py",
      "mrv/wan_scratch.py", "scripts/wan_resume_dryrun.py", "mrv/wan_hw.py", "scripts/wan_tests.py"} and len(RDR.TRAINER_LEGS) == 6)
# ---- S2 real losses + real data + CPU cycle (Astra 17:30 precondition: "a Neon-verified CPU cycle with real data, losses and role isolation")
_spd = _ilu.spec_from_file_location("wan_dmd_nt", "mrv/wan_dmd.py"); DMDn = _ilu.module_from_spec(_spd); _spd.loader.exec_module(DMDn)
_dd = DMDn.__doc__
check("S2 losses (mrv/wan_dmd.py): the docstring cites DMD 2311.18828 eq. 7-8, DMD2 2405.14867, Self-Forcing 2506.08009, the stop-gradient MSE, the "
      "flow-matching critic target eps - x in the S1 parametrisation, and the open choices (timestep range / shift) as flags",
      all(k in _dd for k in ("2311.18828", "2405.14867", "2506.08009", "eq. 7", "eq. 8", "0.5 * mean( (x - sg(x - g))^2 )", "(eps - x)", "x_s = (1 - s) x0 + s eps",
                              "--dmd_tmin", "--dmd_shift", "v_uncond + w (v_cond - v_uncond)")))
check("S2 losses: sigma_shift = the S1 / Wan shift formula (u=0.5, shift 2 -> 2/3; shift 1 = identity)",
      abs(DMDn.sigma_shift(0.5, 2.0) - 2 / 3) < 1e-12 and DMDn.sigma_shift(0.3, 1.0) == 0.3)
_tsrc2 = open("scripts/wan_s2_step_timing.py").read()
check("S2 timing: the PLACEHOLDER losses are gone; the cycle calls mrv/wan_dmd.py (rollout, DMD generator loss, critic loss, roles) and the real-data pool; "
      "--data defaults to real (synthetic only with --tiny 1); losses recorded per row and their finiteness is part of the gradient verdict",
      "PLACEHOLDER" not in _tsrc2 and "placeholder" not in _tsrc2 and all(k in _tsrc2 for k in ("DMD.generator_loss(", "DMD.critic_loss(", "DMD.rollout(cw, inp, spec, g, rng, True",
      "DMD.build_roles(", "SD.real_pool(", 'a.data = a.data or ("synthetic" if a.tiny else "real")', "losses_finite=DMD.finite(")))
_s2sh = open("slurm/wan_s2_timing.sh").read()
check("S2 timing slurm: the billed run passes --data real --manifest $MANIFEST --guidance 1.0 and hashes the two new modules",
      "--guidance 1.0 --data real --manifest $MANIFEST" in _s2sh and "mrv/wan_dmd.py mrv/wan_s2data.py" in _s2sh)
_cyc = open("slurm/wan_s2_cpu_cycle.sh").read()
_cpus = [int(l.split("=")[1]) for l in _cyc.splitlines() if l.startswith("#SBATCH --cpus-per-task=")]
check("S2 CPU cycle slurm: no GPU requested and CUDA hidden, <= 8 CPUs, relative log path logs2/%x-%j.out, no ledger / heartbeat, real data with the manifest",
      "--gres" not in _cyc and "CUDA_VISIBLE_DEVICES=" in _cyc and _cpus and max(_cpus) <= 8 and "-o logs2/%x-%j.out" in _cyc and "beat" not in _cyc
      and "--ledger" not in _cyc and "--data real --manifest $MANIFEST" in _cyc and "scripts/wan_s2_cpu_cycle.py" in _cyc)
if _torch is None:
    print("SKIP S2 losses / data / CPU cycle torch checks (torch unavailable here)")
else:
    from mrv import wan_dmd as DMD, wan_s2data as S2D_, wan_cond as _WC
    _g = _torch.Generator().manual_seed(5)
    _x = _torch.randn(2, 16, 3, 4, 8, generator=_g, dtype=_torch.float64)
    _sig = _torch.tensor([0.3, 0.8], dtype=_torch.float64); _eps = _torch.randn(_x.shape, generator=_g, dtype=_torch.float64)
    _xt = DMD.add_noise(_x, _sig, _eps)
    _vr, _vf = _torch.randn(_x.shape, generator=_g, dtype=_torch.float64), _torch.randn(_x.shape, generator=_g, dtype=_torch.float64)
    _x0r, _x0f = DMD.x0_from_v(_xt, _vr, _sig), DMD.x0_from_v(_xt, _vf, _sig)
    # independent route: scores from x0 predictions (a = 1 - s, b = s), DMD eq. 7 x eq. 8's weight w = b^2 / a * CS / ||x - x0_real||_1
    _a5, _b5 = (1 - _sig).view(-1, 1, 1, 1, 1), _sig.view(-1, 1, 1, 1, 1)
    _score = lambda x0: -(_xt - _a5 * x0) / _b5 ** 2
    _CS = _x[0].numel()
    _w = _b5 ** 2 / _a5 * _CS / (_x - _x0r).abs().sum(dim=(1, 2, 3, 4), keepdim=True)
    _eq7 = _w * _a5 * (_score(_x0f) - _score(_x0r))
    _xg = _x.clone().requires_grad_(True)
    _L, _st = DMD.dmd_loss(_xg, _x0r, _x0f); _L.backward()
    check("S2 DMD: the implemented direction x a_s equals DMD eq. 7 with eq. 8's weight (scores from the flow x0 predictions; the reference DMD2 / "
          "Self-Forcing code drops a_s = 1 - s), and d L / d x = g / N exactly (stop-gradient MSE); the loss value is 0.5 mean(g^2)",
          _torch.allclose(DMD.dmd_direction(_x, _x0r, _x0f) * _a5, _eq7, rtol=1e-10, atol=1e-12)
          and _torch.allclose(_xg.grad, DMD.dmd_direction(_x, _x0r, _x0f) / _x.numel(), rtol=1e-10, atol=1e-15)
          and abs(_st["dmd_loss"] - 0.5 * float((DMD.dmd_direction(_x, _x0r, _x0f) ** 2).mean())) < 1e-12)
    check("S2 DMD: x0 from v inverts the S1 noising (v = eps - x0 -> x0 back); fake == real -> direction exactly 0",
          _torch.allclose(DMD.x0_from_v(_xt, _eps - _x, _sig), _x, atol=1e-12) and bool((DMD.dmd_direction(_x, _x0r, _x0r) == 0).all()))
    _v = _torch.randn(_x.shape, generator=_g)
    check("S2 critic: the flow-matching loss is the S1 trainer's objective mean((v - (eps - x0))^2) on the (detached) rollout",
          abs(float(DMD.critic_flow_loss(_v, _x.float(), _eps.float())) - float(((_v.double() - (_eps - _x)) ** 2).mean())) < 1e-5)
    check("S2 guidance: w = 1 is the conditional forward; guidance != 1 with one real pass refuses; a timestep range outside (0, 1) refuses",
          _torch.allclose(DMD.guided(_vr, _vf, 1.0), _vr, atol=1e-12) and _raises(lambda: DMD.Spec(guidance=1.5, real_passes=1)) and _raises(lambda: DMD.Spec(tmin=0.0)))
    _spx = DMD.Spec(shift=2.0); _ss = DMD.sample_sigma(_torch.Generator().manual_seed(1), 4000, _spx)
    check("S2 re-noise: one sigma per window from U[0.02, 0.98] shifted by the S1 shift (2.0): range [shift(0.02), shift(0.98)], = wan_cond.sigma_shift",
          float(_ss.min()) >= DMD.sigma_shift(0.02, 2.0) - 1e-6 and float(_ss.max()) <= DMD.sigma_shift(0.98, 2.0) + 1e-6
          and abs(DMD.sigma_shift(0.37, 2.0) - float(_WC.sigma_shift(_torch.tensor(0.37), 2.0))) < 1e-7)
    with _tf.TemporaryDirectory() as td:
        _roots, _lists, _man = S2D_.make_standin(td, n_ticks=40)
        _pool = S2D_.real_pool(7, "last", True, 2, 6, 0, roots=_roots, lists=_lists, manifest=_man, log=lambda m: None)
        _C, _T, _ = S2D_.load_drives(_pool.info["drives"], {k: S2D_.WS.norm(v) for k, v in _roots.items()}, None, verify=False, log=lambda m: None)
        _inp, _ds = _pool.batch(1, _torch.Generator().manual_seed(3), "cpu", 5)
        _w5 = S2D_.window(_C, _T, tuple(_ds[0]), 5, "last")
        _sc, _si, _j0 = _ds[0]; _st0 = _C[_sc]["streams"][_si]; _last = _st0["pos0"] + 4 * _j0
        check("S2 data (stand-in in the real file format): geometry (32, 64, 1 slot, 6 views, 777 patches, 384) = the S1 model's; a 5-latent batch from the "
              "7-latent pool equals the trainer-style 5-latent window; extra = [guide latent | folded source planes] (24); tokens = the newest tick of each group; "
              "every opened file hashed against the manifest",
              _pool.geom == (32, 64, 1, 6, 777, 384) and _inp[0].shape == (1, 24, 5, 32, 64) and _torch.equal(_inp[0][0], _w5["extra"])
              and _torch.equal(_inp[1][0], _w5["tok"]) and _torch.equal(_w5["extra"][:16], _st0["guide"][:, _j0:_j0 + 5].float())
              and _torch.equal(_w5["tok"][0, 0], _T[_sc]["tokens"][_last].half()) and _pool.info["manifest_verified"] is True
              and len(_pool.info["files"]) == 4 and all(len(v.get("sha256", "")) == 64 for v in _pool.info["files"].values()))
        _f = f"{_roots['tokens']}/{_pool.info['drives'][0]}.pt"; _b = bytearray(open(_f, "rb").read()); _b[-1] ^= 1; open(_f, "wb").write(bytes(_b))
        check("S2 data repro: one flipped byte in a token cache after the manifest -> refused (sha256 != manifest)",
              _raises(lambda: S2D_.real_pool(7, "last", True, 2, 6, 0, roots=_roots, lists=_lists, manifest=_man, log=lambda m: None)))
        check("S2 data repro: --data real without a manifest -> refused", _raises(lambda: S2D_.real_pool(7, roots=_roots, lists=_lists, manifest="", log=lambda m: None)))
        json.dump({"train": ["scene-standin-a"], "dev": ["scene-standin-a"]}, open(f"{td}/bad.json", "w"))
        check("S2 data repro: a train list overlapping dev -> refused", _raises(lambda: S2D_.real_pool(7, roots=_roots, lists=f"{td}/bad.json", manifest=_man, log=lambda m: None)))
        check("S2 data repro: no window long enough (a 40-latent window from 40 ticks) -> refused",
              _raises(lambda: S2D_.real_pool(40, roots=_roots, lists=_lists, manifest="", allow_no_manifest=True, log=lambda m: None)))
    _spc = _ilu.spec_from_file_location("wan_s2_cpu_cycle", "scripts/wan_s2_cpu_cycle.py"); CYC = _ilu.module_from_spec(_spc); _spc.loader.exec_module(CYC)
    with _tf.TemporaryDirectory() as td:
        _r = _sp.run([sys.executable, "scripts/wan_s2_cpu_cycle.py", "--data", "standin", "--out", f"{td}/c.json"], capture_output=True, text=True,
                     env={**os.environ, "PYTHONPATH": os.getcwd()})
        cj = json.load(open(f"{td}/c.json")) if os.path.exists(f"{td}/c.json") else {}
        _need = {"losses_finite", "gen_step_student_grads_present", "gen_step_student_grads_nonzero", "gen_step_critic_grads_empty", "gen_step_real_grads_empty",
                 "critic_step_critic_grads_nonzero", "critic_step_student_grads_empty", "critic_step_real_grads_empty", "critic_params_changed",
                 "real_score_params_unchanged", "real_score_never_requires_grad", "one_append_per_plane", "real_inputs_reach_the_model",
                 "cycle0_dmd_direction_exactly_zero_(critic_equals_real)", "causal_processors_restored"}
        _lay = cj.get("layouts", {})
        check("S2 CPU cycle (stand-in data, local logic test): exit 0, one 'CPU_CYCLE PASS' line; both layouts (all roles resident) pass every check; lead-in 1; "
              "2 x (1 generator + 5 fresh critic updates); shared and separate give the same losses; code shas + data hashes recorded; marked NOT evidence",
              _r.returncode == 0 and _r.stdout.count("CPU_CYCLE PASS") == 1 and set(_lay) == {"shared", "separate"}
              and all(_need <= set(v["checks"]) and all(v["checks"].values()) for v in _lay.values())
              and all(len(v["losses"]["dmd"]) == 2 and len(v["losses"]["critic"]) == 10 for v in _lay.values())
              and _lay["shared"]["losses"] == _lay["separate"]["losses"] and cj["spec"]["lead_in"] == 1 and cj.get("evidence") is False
              and cj["code_sha16"].get("mrv/wan_dmd.py") and cj["data_info"]["manifest_verified"] is True, (_r.returncode, _r.stdout[-300:], _r.stderr[-300:]))
        _orig_gl, _orig_br = DMD.generator_loss, DMD.build_roles

        def _leaky(x, inp_s, real_fwd, fake_fwd, spec, g, T=DMD._plain):
            l_, st_ = _orig_gl(x, inp_s, real_fwd, fake_fwd, spec, g, T)
            vf_ = DMD.score_v(fake_fwd, x.detach(), _torch.full((x.shape[0],), 0.5), inp_s, spec)   # the critic forward WITH a graph
            return l_ + 0.0 * vf_.sum(), st_

        def _real_is_critic(student, holder, layout, wk):
            R_ = _orig_br(student, holder, layout, wk)
            R_.update(real_fwd=R_["fake_fwd"], real_params=R_["critic_params"], real_named=list(enumerate(R_["critic_params"])))
            return R_
        for nm_, attr, fn_, want in (("the generator step builds a graph through the critic", "generator_loss", _leaky, "gen_step_critic_grads_empty"),
                                     ("the real score is the critic (shared tensors)", "build_roles", _real_is_critic, "real_score_params_unchanged")):
            setattr(DMD, attr, fn_)
            try:
                with _cl.redirect_stdout(_io.StringIO()) as _o:
                    rc_ = CYC.main(["--data", "standin", "--layouts", "shared", "--out", f"{td}/m.json"])
            finally:
                DMD.generator_loss, DMD.build_roles = _orig_gl, _orig_br
            mj = json.load(open(f"{td}/m.json"))
            check(f"S2 CPU cycle repro: {nm_} -> CPU_CYCLE FAIL naming {want}", rc_ == 1 and "CPU_CYCLE FAIL" in _o.getvalue()
                  and mj["layouts"]["shared"]["checks"].get(want) is False, (rc_, _o.getvalue()[-300:]))
        _r = _sp.run([sys.executable, "scripts/wan_s2_cpu_cycle.py", "--data", "real", "--manifest", f"{td}/none.json", "--out", f"{td}/r.json"],
                     capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
        check("S2 CPU cycle repro: --data real with a missing manifest -> exit 2 'could not run' (never PASS)", _r.returncode == 2 and "CPU_CYCLE FAIL could not run" in _r.stdout)
        _r = _sp.run([sys.executable, "scripts/wan_s2_step_timing.py", "--tiny", "1", "--device", "cpu", "--dtype", "fp32", "--shared_exit", "1", "--stop_at_exit", "1",
                      "--critic_steps", "2", "--reps", "2", "--warm", "0", "--planes", "2", "--substeps", "1000,400", "--configs", "2:1:shared", "--out", f"{td}/t.json"],
                     capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
        tj = json.load(open(f"{td}/t.json")) if os.path.exists(f"{td}/t.json") else {}
        _rw = (tj.get("configs") or [{}])[0].get("modes", {}).get("shared", {}).get("rows", [])
        check("S2 timing (tiny, synthetic): real losses recorded and finite per row (DMD 0 at rep 0, > 0 at rep 1), critic gradients nonzero, real-score "
              "gradients empty after the generator step; the spec (guidance 1.0, shift 2.0, 0.02-0.98) and data kind recorded",
              _r.returncode == 0 and len(_rw) == 2 and _rw[0]["losses"]["dmd_mean"] == 0.0 and _rw[1]["losses"]["dmd_mean"] > 0
              and all(x["gradient_isolation"]["losses_finite"] and x["gradient_isolation"]["critic_got_grads"] and x["gradient_isolation"]["generator_step_left_real_grads_empty"] for x in _rw)
              and tj.get("data") == "synthetic" and tj["s2_spec"]["guidance"] == 1.0 and tj["s2_spec"]["dmd_shift"] == 2.0 and tj["s2_spec"]["dmd_tmin"] == 0.02,
              _r.stderr[-300:])
        _r = _sp.run([sys.executable, "scripts/wan_s2_step_timing.py", "--tiny", "1", "--data", "real", "--device", "cpu", "--out", f"{td}/x.json"], capture_output=True, text=True,
                     env={**os.environ, "PYTHONPATH": os.getcwd()})
        check("S2 timing repro: --tiny 1 --data real (toy token widths) refuses", _r.returncode != 0 and "--data synthetic only" in (_r.stdout + _r.stderr))
# ======================================================================== council 22:30 rulings (Fable 22:30 + Neon 22:30), one check per change
# ---- A2 replay dry run: the strict smoke loads Wan from the staged folder (Neon 21:30 S2)
_spd2 = _ilu.spec_from_file_location("wan_det_dryrun2", "scripts/wan_det_dryrun.py"); DRY2 = _ilu.module_from_spec(_spd2); _spd2.loader.exec_module(DRY2)
_drs2 = open("scripts/wan_det_dryrun.py").read()
check("A2 replay dry run: the strict smoke passes --wan=<stage>/wan and a step requires the smoke record to name that folder (not Lustre / the HF cache); "
      "the smoke model records which Wan it built", 'f"--wan={wan}"' in _drs2 and 'smj.get("wan") == wan' in _drs2
      and '"wan": a.wan' in open("scripts/wan_det_smoke_model.py").read())
with _tf.TemporaryDirectory() as td:
    _old_run2, _env2 = DRY2.run, os.environ.get("MRV_SCRATCH_ROOT")
    os.environ["MRV_SCRATCH_ROOT"] = os.path.realpath(td) + "/root"; os.makedirs(os.environ["MRV_SCRATCH_ROOT"])
    _seen = {}
    def _fr2(cmd, env_extra=None):
        if "scripts/wan_det_launch.py" in cmd:
            _seen["smoke"] = cmd
            wan_ = next(x.split("=", 1)[1] for x in cmd if x.startswith("--wan="))
            json.dump({"ok": True, "wan": wan_}, open(cmd[cmd.index("--out") + 1], "w"))
            json.dump({"refused_op": None, "attention_dispatch": {}}, open(cmd[cmd.index("--sidecar") + 1], "w"))
        return 0, "", 0.0
    try:
        DRY2.run = _fr2
        with _cl.redirect_stdout(_io.StringIO()):
            DRY2.make(f"{td}/dry", f"{td}/none.pt", f"{td}/none.sha", stage=os.environ["MRV_SCRATCH_ROOT"] + "/mrv_stage_1")
        rec_ = json.load(open(DRY2.record_path(f"{td}/dry")))
        st_ = next(x for x in rec_["steps"] if x["name"].startswith("strict smoke built Wan from the staged"))
        check("A2 replay dry run (fake runner): the smoke command carries --wan=<stage>/wan and the staged-source step passes on it",
              f"--wan={os.environ['MRV_SCRATCH_ROOT']}/mrv_stage_1/wan" in _seen.get("smoke", []) and st_["ok"], (st_, _seen.get("smoke")))
    finally:
        DRY2.run = _old_run2
        if _env2 is None:
            os.environ.pop("MRV_SCRATCH_ROOT", None)
        else:
            os.environ["MRV_SCRATCH_ROOT"] = _env2
# ---- A3 adjudicator (Fable 22:30 item 3 (i)-(iii))
lab_, ok_, why_ = ADJ.decide({**_FOK, "restore": {**_rst_ok, "wan_source": "recipe repo id (offline HF cache)"}})
check("A3 adjudicator (iii): a restore NOT built from the staged folder -> INVALID (never FAIL_RESTORE), cause named", lab_ == "INVALID" and not ok_
      and "not the job's staged scratch folder" in " ".join(why_), (lab_, why_))
_chg = {**_FOK, "a1_8_sha": "9" * 64, "restore": {**_rst_ok, "ckpt_sha256": "9" * 64}, "copies": {f: "9" * 64 for f in ADJ.FORKS}}
lab_, ok_, why_ = ADJ.decide(_chg)
check("A3 adjudicator (ii): A1's step-8 file changed on disk -> INVALID with an INCIDENT line first; forks copied from the changed file VOID and refused",
      lab_ == "INVALID" and why_[0].startswith("INCIDENT") and any("VOID" in w for w in why_) and ADJ.void_forks(_chg) == list(ADJ.FORKS), (lab_, why_))
_vf = {**_FOK, "copies": {**{f: _S8 for f in ADJ.FORKS}, "F3": "7" * 64}}
check("A3 adjudicator (ii): one fork's copy is not the 3757463 reference line -> that fork VOID, INVALID (no incident when A1's file is unchanged)",
      ADJ.decide(_vf)[0] == "INVALID" and ADJ.void_forks(_vf) == ["F3"] and not ADJ.incident(_vf), ADJ.decide(_vf))
check("A3 adjudicator (ii): the tool never writes step8.sha256 (the reference line stays as job 3757463 wrote it)",
      "step8.sha256\", \"w\"" not in open("scripts/wan_resume_adjudicate2.py").read() and "step8.sha256', 'w'" not in open("scripts/wan_resume_adjudicate2.py").read())
with _tf.TemporaryDirectory() as td:
    _fz2 = f"{td}/FREEZE.md"; open(_fz2, "w").write(f"```\n{WS.sha256_file('scripts/wan_resume_adjudicate2.py')}  scripts/wan_resume_adjudicate2.py\n```\n")
    with _cl.redirect_stdout(_io.StringIO()) as _o:
        rc_ = ADJ.main(["--control_job", "9", "--replay_job", "8", "--freeze", _fz2, "--gates", f"{td}/g.jsonl", "--out", f"{td}/a.json"],
                       gather_fn=lambda a: dict(_chg))
    o_ = _o.getvalue(); aj_ = json.load(open(f"{td}/a.json"))
    check("A3 adjudicator (i): the INVALID cause is printed FIRST (INVALID_CAUSE lines before the label line), the incident and void forks are in the "
          "evidence file, nothing appended, exit 1", rc_ == 1 and o_.startswith("RESUME_ADJUDICATE INVALID_CAUSE INCIDENT") and o_.index("INVALID_CAUSE")
          < o_.index("RESUME_ADJUDICATE INVALID (nothing appended)") and aj_["incident"] and aj_["void_forks"] == list(ADJ.FORKS)
          and not os.path.exists(f"{td}/g.jsonl"), o_[:300])
# ---- A4 pin helper
_spp = _ilu.spec_from_file_location("wan_pin", "scripts/wan_pin.py"); PIN = _ilu.module_from_spec(_spp); _spp.loader.exec_module(PIN)
with _tf.TemporaryDirectory() as td:
    _fz3 = f"{td}/F.md"
    open(_fz3, "w").write(f"```\n{WS.sha256_file('scripts/wan_fork_copy.py')}  scripts/wan_fork_copy.py\n{'0' * 64}  scripts/wan_det_launch.py\n```\n")
    _b = open(_fz3, "rb").read()
    L_ = PIN.freeze_lines(_fz3)
    check("A4 pin helper: FREEZE lines parsed; a listed sha -> PINNED, a listed path with another sha -> STALE, not listed -> UNPINNED",
          PIN.state("scripts/wan_fork_copy.py", L_)[1] == "PINNED" and PIN.state("scripts/wan_det_launch.py", L_)[1] == "STALE"
          and PIN.state("scripts/wan_det_compare.py", L_)[1] == "UNPINNED")
    with _cl.redirect_stdout(_io.StringIO()) as _o:
        rc_ = PIN.main(["--set", "s1gate", "--freeze", _fz3])
    _s1 = PIN.named("s1gate")
    check("A4 pin helper: --set s1gate = every file the replay / control pin loops and dry-run HELPERS and the adjudicator's INPUTS check; full sha lines "
          "printed; exit 1 while any is unpinned; the FREEZE file is never written",
          rc_ == 1 and {"slurm/wan_det_resume.sh", "scripts/wan_det_dryrun.py", "scripts/wan_det_smoke_model.py", "slurm/wan_resume_control.sh",
                        "scripts/wan_resume_dryrun.py", "mrv/wan_hw.py", "scripts/wan_resume_adjudicate2.py", "scripts/wan_resume_check.py", "scripts/wan_tests.py",
                        "scripts/wan_det_launch.py", "scripts/wan_det_compare.py", "scripts/wan_restore_check2.py", "mrv/wan_resume_ctl.py"} <= set(_s1)
          and len(_s1) == len(set(_s1)) and f"{WS.sha256_file('scripts/wan_fork_copy.py')}  scripts/wan_fork_copy.py    # PINNED" in _o.getvalue()
          and open(_fz3, "rb").read() == _b, (rc_, sorted(_s1)))
# ---- B1 S2 gate: first configuration at speed 1.0; in-job clock check; SKIPPED_FOR_TIME is a result
check("B1 S2 timing: clock_ok = elapsed + 1.15 x priced x measured / priced so far <= deadline (ratio 1 before any layout; no price -> not started)",
      S2T.clock_ok(600.0, 1000.0, [], 3240.0) == (True, 600.0 + 1150.0, 1.0) and S2T.clock_ok(600.0, 1000.0, [(1200.0, 500.0)], 3240.0)[0] is False
      and abs(S2T.clock_ok(600.0, 1000.0, [(250.0, 500.0)], 3240.0)[1] - (600.0 + 575.0)) < 1e-9 and S2T.clock_ok(0.0, None, [], 3240.0)[0] is False)
check("B1 S2 timing: SKIPPED_FOR_TIME is a result, never a failure (exit 0)", not S2T.layout_failed({"status": "SKIPPED_FOR_TIME"}))
_s2n = open("slurm/wan_s2_timing.sh").read()
check("B1 S2 slurm: no SPEED_LOGS; the wall forecast gets --warm_windows; the timing process gets --budget <the job's wall_forecast.json> and "
      "--deadline_min <the job's own Slurm limit - 6 min>", "SPEED_LOGS" not in _s2n and "--warm_windows $WARM_WINDOWS" in _s2n
      and 'CLOCK="--budget $O/wall_forecast.json --deadline_min $DEADLINE_MIN"' in _s2n and "DEADLINE_MIN=54" not in _s2n
      and "WARM=${WARM:-0}; WARM_WINDOWS=${WARM_WINDOWS:-1}" in _s2n)
_wtiny = {"planes": 2, "substeps": [1000, 400], "stop_at_exit": True, "real_passes": 1, "critic_steps": 1, "micro": 1, "load": {"import_s": 12.0, "build_s": 90.0},
          "configs": [{"name": "b2_lead2_shared", "global_batch": 2, "lead_in": 2, "modes": {"shared": {"rows": [{"rep": 1, "parts_s": {p_: 0.5 for p_ in S2W.PARTS}}],
                                                                                                        "setup_s": 2.0, "warmup_s": 3.0}}}]}
_wr = S2W.forecast({"tiny": _wtiny, "stage": {"wall_s": 120.0}}, S2W.parse_configs("16:2:shared,8:2:shared"), {"planes": 5, "S": 4, "stop_at_exit": True,
                   "real_passes": 1, "critic_steps": 5, "micro": 1}, 2, 0)
check("B1 S2 wall forecast: billed = 1.15 x (stage + load + the FIRST configuration only + forecast + misc); the second is priced for the clock check only",
      abs(_wr["billed_min"] - round(1.15 * (120.0 + 102.0 + _wr["per_config"][0]["config_s"] + 15.0 + 60.0) / 60, 1)) < 1e-9 and len(_wr["per_layout"]) == 2
      and _wr["first_config"] == "16:2:shared" and _wr["whole_list_billed_min_info"] > _wr["billed_min"], _wr.get("billed_min"))
# ---- B2 one-window warm-up, exits logged, counted work
_lay0 = _wr["per_layout"][0]
check("B2 S2 wall forecast: warm-up = ONE window (cycle / ACC) + the rehearsal's own warm-up seconds, no full warm cycle",
      abs(_lay0["warmup_s"] - round(_lay0["cycle_real_s"] / 16 + 3.0, 1)) <= 0.11 and _lay0["cycles"] == 2, _lay0)
check("B2 counted rollout work: lead-in 1, 2 scored planes, S 2, stop at exit, exits [0, 0] / [1, 1] at rho 0 -> 2+1 + (1+1)x2 = 7 and 2+1 + (2+1)x2 = 9; "
      "the timing helper and the forecast use the same weights", S2T.counted_rollout_work([[0, 0]], 1, 2, True, 0.0) == 7.0
      and S2T.counted_rollout_work([[1, 1]], 1, 2, True, 0.0) == 9.0 and S2T.counted_rollout_work([[0, 1]], 1, 2, False, 0.0) == S2W.rollout_work(1, 2, 2, False, 0.0)
      and abs(S2T.counted_rollout_work([[0, 0], [1, 1]], 2, 2, True) - (S2W.rollout_work(2, 2, 2, True) * 2)) < 1e-9)
check("B2 attention weight 0.05 and margin 1.15 unchanged (signed)", S2W.RHO == 0.05 and S2W.MARGIN == 1.15)
# ---- B4 rehearsal hardware: the nvidia-smi fallback never passes a multi-MIG listing as 1g (Neon 22:30 M2)
_L3 = "GPU 0: NVIDIA H200 (UUID: GPU-aa)\n  MIG 3g.71gb     Device  0: (UUID: MIG-33)\n  MIG 1g.18gb     Device  1: (UUID: MIG-11)\n"
check("B4 hardware: a multi-MIG listing with no single-UUID CUDA_VISIBLE_DEVICES -> no name -> refused; resolved through CUDA_VISIBLE_DEVICES to the slice "
      "this process sees (3g refused, 1g allowed); one listed slice still works; two whole GPUs -> refused",
      HW.gpu_class(HW.pick_smi(_L3, None)[0]) not in HW.ALLOWED and HW.gpu_class(HW.pick_smi(_L3, "0")[0]) not in HW.ALLOWED
      and HW.gpu_class(HW.pick_smi(_L3, "MIG-33")[0]) == "h200_3g" and HW.gpu_class(HW.pick_smi(_L3, "MIG-11")[0]) == "h200_1g"
      and HW.gpu_class(HW.pick_smi("GPU 0: NVIDIA H200 (UUID: GPU-aa)\n  MIG 1g.18gb Device 0: (UUID: MIG-11)\n")[0]) == "h200_1g"
      and HW.pick_smi("GPU 0: NVIDIA RTX A6000 (UUID: GPU-b)\nGPU 1: NVIDIA H200 (UUID: GPU-c)\n")[0] == "")
check("B4 hardware: the torch path refuses when more than one CUDA device is visible", "torch.cuda.device_count()" in open("mrv/wan_hw.py").read()
      and "CUDA devices visible; refused" in open("mrv/wan_hw.py").read())
# ---- B5 batched gradient-free rollouts (flag, default OFF)
check("B5 S2 timing: --batch_nograd_rollouts defaults OFF, ':nb' parses per configuration, keys 'shared_nb' / '16:2:shared:nb'",
      "--batch_nograd_rollouts\", type=int, default=0" in open("scripts/wan_s2_step_timing.py").read()
      and S2T.parse_configs("16:2:shared,16:2:shared:nb", with_nb=True) == [(16, 2, "shared", False), (16, 2, "shared", True)]
      and _raises(lambda: S2T.parse_configs("16:2:shared:xx")) and S2T.mode_key("shared", True) == "shared_nb" and S2T.config_key(16, 2, "shared", True) == "16:2:shared:nb")
# ---- B6 1g memory: shrink the tiny case first (Fable 22:30 (a)4)
check("B6 S2 dry run: OOM or > 15 GB reserved in the tiny case -> shrink (1 scored plane + lead-in 1), listed NOT_REHEARSED; a clean 14 GB case is kept",
      S2D.needs_shrink({"configs": [{"name": "b2_lead2_shared", "modes": {"shared": {"oom": "x"}}}]})[0]
      and S2D.needs_shrink({"configs": [{"name": "b2_lead2_shared", "modes": {"shared": {"overall_reserved_gb": 15.73}}}]})[0]
      and not S2D.needs_shrink({"configs": [{"name": "b2_lead2_shared", "modes": {"shared": {"overall_reserved_gb": 14.0}}}]})[0]
      and S2D.SHRINK_GB == 15.0 and "2 scored planes + lead-in 2 at tiny size" in open("scripts/wan_s2_dryrun.py").read()
      and 'f"2:1:{roles}"' in open("scripts/wan_s2_dryrun.py").read() and "planes=1" in open("scripts/wan_s2_dryrun.py").read())
check("B6 S2 dry run: the rehearsal's wall-forecast command and tiny timing use the real job's warm-up (one window) and the new configuration list",
      S2D.REAL_CONFIGS == S2W.DEFAULT_CONFIGS and '"--warm_windows", "1"' in open("scripts/wan_s2_dryrun.py").read())
if _torch is None:
    print("SKIP 22:30 tiny runs (torch unavailable here)")
else:
    _T2 = [sys.executable, "scripts/wan_s2_step_timing.py", "--tiny", "1", "--device", "cpu", "--dtype", "fp32", "--shared_exit", "1", "--stop_at_exit", "1",
           "--critic_steps", "2", "--reps", "2", "--warm", "0", "--warm_windows", "1", "--planes", "2", "--substeps", "1000,400", "--nograd_chunk", "2"]
    _env2 = {**os.environ, "PYTHONPATH": os.getcwd()}
    with _tf.TemporaryDirectory() as td:
        json.dump({"per_layout": [{"config": "2:2:shared", "layout": "shared", "layout_s": 1.0}, {"config": "4:2:shared:nb", "layout": "shared", "layout_s": 1.0},
                                  {"config": "2:0:separate", "layout": "separate", "layout_s": 1e9}]}, open(f"{td}/b.json", "w"))
        _r = _sp.run(_T2 + ["--configs", "2:2:shared,4:2:shared:nb,2:0:separate", "--budget", f"{td}/b.json", "--out", f"{td}/t.json"], capture_output=True, text=True, env=_env2)
        tj = json.load(open(f"{td}/t.json")) if os.path.exists(f"{td}/t.json") else {}
        md = {f"{c['name']}/{m}": v for c in tj.get("configs", []) for m, v in c["modes"].items()}
        r0 = (md.get("b2_lead2_shared/shared") or {}).get("rows") or [{}]
        check("B1/B2/B5 S2 timing (tiny, CPU): the separate layout priced past the deadline is SKIPPED_FOR_TIME (exit 0, listed, not failed); the ':nb' "
              "configuration runs isolated under 'shared_nb'; one warm-up window recorded; every row logs its exits and counted work",
              _r.returncode == 0 and md.get("b2_lead0_separate/separate", {}).get("status") == "SKIPPED_FOR_TIME" and tj.get("skipped_for_time") == ["b2_lead0_separate/separate"]
              and tj.get("failed_layouts") == [] and md.get("b4_lead2_shared_nb/shared_nb", {}).get("gradient_isolation_ok") is True
              and isinstance(md["b2_lead2_shared/shared"].get("warmup_s"), float) and len(r0[0]["exits_drawn"]["student"]) == 2
              and len(r0[0]["exits_drawn"]["critic"]) == 4 and r0[0]["counted_rollout_work"]["critic_rollout_nograd"] > 0
              and len(md["b4_lead2_shared_nb/shared_nb"]["rows"][0]["exits_drawn"]["critic"]) == 8, (_r.returncode, _r.stderr[-300:], list(md)))
        _spd1 = _ilu.spec_from_file_location("wan_s2_dryrun1", "scripts/wan_s2_dryrun.py"); _D1 = _ilu.module_from_spec(_spd1); _spd1.loader.exec_module(_D1)
        json.dump({"per_layout": [{"config": c_, "layout": "shared", "layout_s": 1.0} for c_ in ("2:1:shared", "2:0:shared", "2:2:shared", "2:0:shared:nb")]
                   + [{"config": "2:0:separate", "layout": "separate", "layout_s": 1e9}]}, open(f"{td}/fb.json", "w"))
        _r = _sp.run(_T2 + ["--configs", "2:1:shared,2:0:shared,2:2:shared,2:0:shared:nb,2:0:separate", "--fault_inject",
                            "oom:b2_lead1_shared/shared;error:b2_lead0_shared/shared", "--budget", f"{td}/fb.json", "--deadline_min", "100000", "--out", f"{td}/f.json"],
                     capture_output=True, text=True, env=_env2)
        fj = json.load(open(f"{td}/f.json")) if os.path.exists(f"{td}/f.json") else {}
        check("B6 S2 dry run's recovery run (tiny, CPU): injected OOM / error recorded, the clean, ':nb' and SKIPPED_FOR_TIME layouts as the rehearsal expects "
              "(fault_ok with nb + skip), exit 4", _r.returncode == 4 and _D1.fault_ok(fj, nb="b2_lead0_shared_nb", skip="b2_lead0_separate"),
              (_r.returncode, fj.get("failed_layouts"), fj.get("skipped_for_time")))
    # B5: the batched no-grad rollout gives the per-call rollout's samples (B = 1: bitwise; per-row exits never shared across groups)
    from diffusers import WanTransformer3DModel as _WT
    from mrv import wan_cond as _WC, wan_causal as _WK, wan_dmd as _DMD, wan_s2data as _SD
    _torch.manual_seed(0)
    _tf_m = _WT(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16, text_dim=_WC.TEXT_DIM, freq_dim=32,
                ffn_dim=48, num_layers=3, cross_attn_norm=True, qk_norm="rms_norm_across_heads", rope_max_seq_len=64)
    _m = _WC.WanCond(_tf_m, tok_ticks="last", use_tokens=True, prompt=None); _m.proj = _WC.TokenProjector(1, d_tok=8, d=16, d_out=_WC.TEXT_DIM, n_views=2)
    _m.eval(); _cw = _WK.CausalWan(_m)
    try:
        _sp5 = _DMD.Spec([1000, 667, 400], 0.0, True, True, 1, 2, 1.0, 1, 0.02, 0.98, 2.0, _torch.float32, "cpu")
        _data = _SD.Synthetic(3, 8, 8, 1, 2, 3, 8, use_tokens=True)
        _inp = _data.batch(1, _torch.Generator().manual_seed(1), "cpu", 3)[0]
        import random as _rnd
        _e1, _e2 = [], []
        with _torch.no_grad():
            _a = _DMD.rollout(_cw, _inp, _sp5, _torch.Generator().manual_seed(5), _rnd.Random(9), False, "cpu", _e1)
            _b = _DMD.rollout_nograd_rows(_cw, _inp, _sp5, _torch.Generator().manual_seed(5), _rnd.Random(9), "cpu", 1, _e2)
        check("B5 batched no-grad rollout: one window -> bitwise the per-call rollout's output and the same exits drawn", _torch.equal(_a, _b) and _e1 == _e2, (_e1, _e2))
        _inp2 = _data.batch(4, _torch.Generator().manual_seed(2), "cpu", 3)[0]
        _e3 = []
        with _torch.no_grad():
            _c = _DMD.rollout_nograd_rows(_cw, _inp2, _sp5, _torch.Generator().manual_seed(5), _rnd.Random(3), "cpu", 1, _e3)
        _ok_rows = True
        for q in range(4):   # each row = the per-call rollout of that window with its own exit (re-run row q alone with the same noise / exit)
            g_ = _torch.Generator().manual_seed(5); zs = [_torch.randn(4, 16, 1, 8, 8, generator=g_) for _ in range(3)]
            class _R1:
                def randrange(self, n, _e=_e3[q][0]):
                    return _e
            g1 = _torch.Generator(); _orig_randn = _torch.randn; it = iter(zs)
            _torch.randn = lambda *s, generator=None, **k: next(it)[q:q + 1]
            try:
                with _torch.no_grad():
                    one = _DMD.rollout(_cw, tuple(None if x is None else x[q:q + 1] for x in _inp2), _sp5, g1, _R1(), False, "cpu")
            finally:
                _torch.randn = _orig_randn
            _ok_rows = _ok_rows and _torch.allclose(one, _c[q:q + 1], atol=1e-5)
        check("B5 batched no-grad rollout: 4 windows, each with its OWN exit, each row equals the per-call rollout of that window (same noise, same exit)",
              _ok_rows and len(_e3) == 4, _e3)
    finally:
        _cw.uninstall()
# ---- guard 23:30 (council/review-20261128-2330-guard.md M1-M5, W1) + Fable 23:30 blocker 2 / (c)2: the last change before pinning
_spg = _ilu.spec_from_file_location("wan_s1_guards", "scripts/wan_s1_guards.py"); S1G = _ilu.module_from_spec(_spg); _spg.loader.exec_module(S1G)
check("S1 guards: selftest (Slurm time forms, staged source, scope, submit within the partition limit) passes",
      S1G.selftest()[0], [n for n, ok in S1G.selftest()[1] if not ok])
def _g(args):
    with _cl.redirect_stdout(_io.StringIO()) as o_:
        rc = S1G.main(args)
    return rc, o_.getvalue()
_gsrc = open("scripts/wan_s1_guards.py").read()
check("no compute plan (owner 29 Nov): wan_s1_guards has no caps / budget command, no caps-file reader and no ledger / budget in the submit check",
      'choices=["staged", "submit", "scope", "selftest"]' in _gsrc and not hasattr(S1G, "load_caps") and not hasattr(S1G, "budget_check")
      and "S1-caps" not in _gsrc and S1G.submit_check.__code__.co_argcount == 2)
with _tf.TemporaryDirectory() as td:
    json.dump({"wan_source": "staged folder"}, open(f"{td}/ok.json", "w")); json.dump({"wan_source": "recipe repo id (offline HF cache)"}, open(f"{td}/hf.json", "w"))
    rc_ok, o_ok = _g(["staged", "--restore", f"{td}/ok.json"]); rc_hf, _ = _g(["staged", "--restore", f"{td}/hf.json"])
    rc_no, _ = _g(["staged", "--restore", f"{td}/none.json"])
    check("S1 guards M1 CLI: staged folder -> 0 and prints 'restore wan source: staged folder'; HF-cache (Lustre) source -> 3; "
          "no record -> 3", rc_ok == 0 and "restore wan source: staged folder" in o_ok and rc_hf == 3 and rc_no == 3, (rc_ok, rc_hf, rc_no))
_d3 = open("slurm/wan_det_resume.sh").read(); _r3 = open("slurm/wan_resume_control.sh").read()
_d3b, _r3b = _d3.split('if [ "$REHEARSAL" = 1 ]', 1)[1], _r3.split('if [ "$REHEARSAL" = 1 ]', 1)[1]
for nm_, sh_, tag_ in (("replay", _d3, "DET_RESUME"), ("control", _r3, "RESUME_CONTROL")):
    body_ = sh_.split("cd $HOME/mini-reality-view", 1)[1]
    check(f"no compute plan {nm_}: no caps-file check and no budget stop before the heartbeat (scratch free check kept)",
          "wan_s1_guards.py budget" not in sh_ and "wan_s1_guards.py caps" not in sh_ and "S1-caps" not in sh_
          and body_.index("free --min_gb 150") < body_.index("mrv.wan_plan beat"))
    loop_ = [w_ for w_ in PIN.shell_pin_loop("slurm/wan_det_resume.sh" if nm_ == "replay" else "slurm/wan_resume_control.sh")]
    check(f"guard M3 (P2) {nm_}: the pin loop also checks the script itself, scripts/wan_tests.py and scripts/wan_s1_guards.py",
          {"slurm/wan_det_resume.sh" if nm_ == "replay" else "slurm/wan_resume_control.sh", "scripts/wan_tests.py", "scripts/wan_s1_guards.py"} <= set(loop_), loop_)
    reh_ = sh_.split('if [ "$REHEARSAL" = 1 ]', 1)[1].split("\nfi\n", 1)[0]
    check(f"guard M1 {nm_} rehearsal: drives the guards' selftest (no budget read), and hashes the guards file",
          "$PY scripts/wan_s1_guards.py selftest" in reh_ and "budget --job" not in reh_ and "scripts/wan_s1_guards.py" in reh_.split("echo")[0])
check("guard M1 replay: before R the staged Wan folder must be loadable (else INVALID exit 3); after R a PASS or MISMATCH counts only if the restore record says "
      "'staged folder' (scripts/wan_s1_guards.py staged), else INVALID exit 3 before any label or restart",
      _d3b.index("[ -f $STAGE/wan/transformer/config.json ]") < _d3b.index("wan_restore_check2.py restore --ckpt $S/ckpt_8.pt --wan $STAGE/wan")
      < _d3b.index("$PY scripts/wan_s1_guards.py staged --restore $O/restore.json") < _d3b.index("case $RST in") < _d3b.index("wan_fork_copy.py --src $S/ckpt_8.pt")
      and 'if [ $RST -eq 0 ] || [ $RST -eq 5 ]; then' in _d3b and "the restore did not build Wan from the staged scratch folder (rc $RST)" in _d3b
      and _d3b.split("$PY scripts/wan_s1_guards.py staged --restore $O/restore.json", 1)[1].split("\n")[1].strip().endswith("exit 3; }"))
check("no compute plan: the replay / control headers ask any --time within the partition (the price tools are deleted)",
      "--time=<any limit within the partition>" in _r3 and "--time=<any limit within the partition>" in _d3 and "forecast.py" not in _d3 + _r3
      and not os.path.exists("scripts/wan_replay_forecast.py") and not os.path.exists("scripts/wan_fork_forecast.py"))
# M3 / M5: S2 timing
_s2n = open("slurm/wan_s2_timing.sh").read()
_s2b = _s2n.split("cd $HOME/mini-reality-view", 1)[1]
_s2loop = PIN.shell_pin_loop("slurm/wan_s2_timing.sh")
check("guard M3 S2 timing: the FREEZE pin loop checks the script itself and EXACTLY scripts/wan_s2_dryrun.py HELPERS, outside REHEARSAL, before the time-limit "
      "check and the heartbeat, refusing unbilled (exit 2)", set(_s2loop) == set(S2D.HELPERS) and "slurm/wan_s2_timing.sh" in _s2loop
      and _s2b.index('if [ "$REHEARSAL" = 1 ]') < _s2b.index("for f in slurm/wan_s2_timing.sh") < _s2b.index("TL=$(squeue -h -j $J -o %l") < _s2b.index("mrv.wan_plan beat")
      and 'echo "S2_TIMING refused (unbilled): $f not pinned in council/FREEZE-s1.md"; exit 2; }' in _s2b, sorted(set(_s2loop) ^ set(S2D.HELPERS)))
_cfg_default = _s2n.split("CONFIGS=${CONFIGS:-", 1)[1].split("}", 1)[0]
check("guard M5 S2 timing: ONE optional ':cf0' (--critic_fresh 0) row right after the decisive 16:2:shared; the same list in the wall forecast and the dry run; "
      "the clock check kept (--budget / --deadline_min)", _cfg_default.split(",")[:2] == ["16:2:shared", "16:2:shared:cf0"] and _cfg_default.count(":cf0") == 1
      and _cfg_default == S2W.DEFAULT_CONFIGS == S2D.REAL_CONFIGS and "--budget $O/wall_forecast.json --deadline_min $DEADLINE_MIN" in _s2n, _cfg_default)
check("guard M5 S2 timing parse: ':cf0' -> 5-tuples (nb False, cf0 True), keys 'shared_cf0' / '16:2:shared:cf0' / 'b16_lead2_shared_cf0'; the 4-field form "
      "refuses ':cf0' (never silently dropped); ':nb' unchanged",
      S2T.parse_configs("16:2:shared,16:2:shared:cf0,16:2:shared:nb", with_cf=True) == [(16, 2, "shared", False, False), (16, 2, "shared", False, True), (16, 2, "shared", True, False)]
      and _raises(lambda: S2T.parse_configs("16:2:shared:cf0", with_nb=True)) and _raises(lambda: S2T.parse_configs("16:2:shared:cf1", with_cf=True))
      and S2T.mode_key("shared", False, True) == "shared_cf0" and S2T.config_key(16, 2, "shared", False, True) == "16:2:shared:cf0"
      and S2T.config_name(16, 2, "shared", False, True) == "b16_lead2_shared_cf0"
      and S2T.parse_configs("16:2:shared,16:2:shared:nb", with_nb=True) == [(16, 2, "shared", False), (16, 2, "shared", True)])
_tiny5 = {"planes": 2, "substeps": [1000, 400], "stop_at_exit": True, "real_passes": 1, "critic_steps": 1, "micro": 1, "load": {"import_s": 10.0, "build_s": 50.0},
          "configs": [{"name": "b2_lead1_shared", "global_batch": 2, "lead_in": 1, "modes": {"shared": {"rows": [{"rep": 1, "parts_s": {k_: 1.0 for k_ in S2W.PARTS}}], "setup_s": 1.0},
                                                                                               "shared_cf0": {"rows": [{"rep": 1, "parts_s": {k_: 0.01 for k_ in S2W.PARTS}}], "setup_s": 1.0}}}]}
_real5 = {"planes": 5, "S": 4, "stop_at_exit": True, "real_passes": 1, "critic_steps": 5, "micro": 1}
_w5 = S2W.forecast({"tiny": _tiny5, "stage": {"wall_s": 100.0}}, S2W.parse_configs("16:2:shared,16:2:shared:cf0"), _real5, 2, 0, rho=0.0)
check("guard M5 wall forecast: the ':cf0' row is priced as the plain method (upper bound; a rehearsal 'shared_cf0' row never prices anything), keyed '16:2:shared:cf0'; "
      "the plain configuration listed first", _w5["per_layout"][1]["config"] == "16:2:shared:cf0" and abs(_w5["per_layout"][1]["layout_s"] - _w5["per_layout"][0]["layout_s"]) < 1e-9
      and "critic_fresh 0 priced as the plain method" in _w5["per_layout"][1]["priced_from"] and _w5["first_config"] == "16:2:shared", _w5.get("per_layout"))
check("guard M5 S2 dry run: the recovery run also drives a ':cf0' configuration, which must run clean with critic_fresh False (fault_ok cf0)",
      "2:0:shared:cf0" in open("scripts/wan_s2_dryrun.py").read() and 'cf0="b2_lead0_shared_cf0"' in open("scripts/wan_s2_dryrun.py").read()
      and not S2D.fault_ok({"configs": []}, cf0="b2_lead0_shared_cf0"))
# Neon M3: the CPU test record also runs and binds scripts/wan_causal_tests.py
check("Neon M3 CPU test record: SUITES = wan_tests, wan_tests_r2 AND wan_causal_tests (bound in the key), each with its own summary prefix",
      TRQ.SUITES == ("scripts/wan_tests.py", "scripts/wan_tests_r2.py", "scripts/wan_causal_tests.py") and "scripts/wan_causal_tests.py" in TRQ.bound()
      and TRQ.SUMMARY["scripts/wan_causal_tests.py"] == "WAN_CAUSAL_TESTS"
      and TRQ.fails_line("x\nWAN_CAUSAL_TESTS FAILS=0\n", TRQ.SUMMARY["scripts/wan_causal_tests.py"]) == "WAN_CAUSAL_TESTS FAILS=0")
with _tf.TemporaryDirectory() as td:
    shas_ = TRQ.file_shas(); rp_ = os.path.join(td, f"{TRQ.key_of(shas_)}.json")
    json.dump({"files": shas_, "ok": True, "torch": "2.x", "when": __import__("time").time(),
               "suites": {"scripts/wan_tests.py": {"rc": 0}, "scripts/wan_tests_r2.py": {"rc": 0}}}, open(rp_, "w"))
    ok_a, why_a = TRQ.check(td)
    json.dump({"files": shas_, "ok": True, "torch": "2.x", "when": __import__("time").time(), "suites": {s_: {"rc": 0} for s_ in TRQ.SUITES}}, open(rp_, "w"))
    check("Neon M3 CPU test record repro: an old two-suite record (no wan_causal_tests) is refused; a three-suite record is accepted",
          not ok_a and "wan_causal_tests" in why_a and TRQ.check(td)[0], (why_a, TRQ.check(td)[1]))
# M4 + sets
_s1n, _s2set = PIN.named("s1gate"), PIN.named("s2timing")
check("guard M4 pin sets: s1gate adds the merged production submit and the guards file (the two price tools are deleted); s2timing = the S2 job's "
      "pin loop + its dry-run HELPERS (incl. the job itself); no duplicates",
      {"slurm/wan_s1_submit.sh", "scripts/wan_s1_guards.py"} <= set(_s1n) and not {"scripts/wan_replay_forecast.py", "scripts/wan_fork_forecast.py"} & set(_s1n)
      and set(_s2set) == set(S2D.HELPERS) and "slurm/wan_s2_timing.sh" in _s2set and len(_s1n) == len(set(_s1n)) and len(_s2set) == len(set(_s2set))
      and "s2timing" in PIN.SETS, (len(_s1n), len(_s2set)))
# Fable 23:30 (c)2: start-up probe
_sp7 = open("slurm/startup_probe.sh").read()
check("Fable (c)2 start-up probe: CPU only on saxa (no --gres, CUDA hidden), 4 CPUs, logs2/%x-%j.out, no ledger / heartbeat, writes runs/startup_probe/<job>.json",
      "--gres" not in _sp7 and "#SBATCH -w saxa" in _sp7 and "#SBATCH --cpus-per-task=4" in _sp7 and "#SBATCH -o logs2/%x-%j.out" in _sp7
      and "CUDA_VISIBLE_DEVICES=" in _sp7 and "wan_plan beat" not in _sp7 and "jsonl" not in _sp7 and "LEDGER" not in _sp7
      and "O=runs/startup_probe/$J.json" in _sp7)
check("Fable (c)2 start-up probe: libs = 'import torch, diffusers, peft' and the trainer's module-level imports, each cold then warm back to back, then once more "
      "after reading every *.so of .venv and every *.py of .venv / mrv", 'LIBS="import torch, diffusers, peft"' in _sp7
      and "from mrv import wan_cond, wan_plan, wan_stage, guide; from diffusers import AutoencoderKLWan" in _sp7 and "for phase in cold warm; do" in _sp7
      and _sp7.index("for phase in cold warm; do") < _sp7.index("preread so .venv -name '*.so*'") < _sp7.index("preread py .venv mrv -name '*.py'")
      < _sp7.index("probe $name after_preread"))
check("Fable (c)2 start-up probe: valid bash", _sp.run(["bash", "-n", "slurm/startup_probe.sh"]).returncode == 0)
_have_libs = _sp.run([sys.executable, "-c", _sp7.split('TRAINER="', 1)[1].split('"', 1)[0] + "; import diffusers, peft"], capture_output=True,
                     env={**os.environ, "PYTHONPATH": os.getcwd()}).returncode == 0
if not _have_libs:
    print("SKIP start-up probe end-to-end (the probe's imports, e.g. torch / diffusers / peft / mrv.guide's pyquaternion, not importable here)")
else:
    with _tf.TemporaryDirectory() as td:   # the probe as the job runs it, in a fake $HOME whose mini-reality-view points at this checkout's mrv + this python
        rp = f"{td}/mini-reality-view"; os.makedirs(f"{rp}/.venv/bin")
        open(f"{rp}/.venv/bin/python", "w").write(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n'); os.chmod(f"{rp}/.venv/bin/python", 0o755)
        os.symlink(os.path.abspath("mrv"), f"{rp}/mrv"); os.makedirs(f"{rp}/hf")
        _r = _sp.run(["bash", os.path.abspath("slurm/startup_probe.sh")], capture_output=True, text=True, env={**os.environ, "HOME": td, "SLURM_JOB_ID": "t7"}, timeout=900)
        pj = json.load(open(f"{rp}/runs/startup_probe/t7.json")) if os.path.exists(f"{rp}/runs/startup_probe/t7.json") else {}
        check("Fable (c)2 start-up probe end-to-end (fake $HOME, local python): exit 0, record with base / libs / trainer at cold / warm / after_preread, both pre-reads timed",
              _r.returncode == 0 and pj.get("ok") is True and all(set(pj["probes"][k_]) >= {"cold", "warm", "after_preread"} for k_ in ("base", "libs", "trainer"))
              and set(pj.get("preread", {})) == {"so", "py", "base"} and "STARTUP_PROBE runs/startup_probe/t7.json" in _r.stdout, (_r.returncode, _r.stdout[-600:], _r.stderr[-300:]))
if _torch is None:
    print("SKIP guard M5 tiny ':cf0' run (torch unavailable here)")
else:
    _T5 = [sys.executable, "scripts/wan_s2_step_timing.py", "--tiny", "1", "--device", "cpu", "--dtype", "fp32", "--shared_exit", "1", "--stop_at_exit", "1",
           "--critic_steps", "2", "--reps", "2", "--warm", "0", "--warm_windows", "1", "--planes", "2", "--substeps", "1000,400"]
    with _tf.TemporaryDirectory() as td:
        json.dump({"per_layout": [{"config": c_, "layout": "shared", "layout_s": 1.0} for c_ in ("2:2:shared", "2:2:shared:cf0")]}, open(f"{td}/b.json", "w"))
        _r = _sp.run(_T5 + ["--configs", "2:2:shared,2:2:shared:cf0", "--budget", f"{td}/b.json", "--out", f"{td}/t.json"], capture_output=True, text=True,
                     env={**os.environ, "PYTHONPATH": os.getcwd()})
        tj = json.load(open(f"{td}/t.json")) if os.path.exists(f"{td}/t.json") else {}
        md = {f"{c['name']}/{m}": v for c in tj.get("configs", []) for m, v in c["modes"].items()}
        pl_, cf_ = md.get("b2_lead2_shared/shared") or {}, md.get("b2_lead2_shared_cf0/shared_cf0") or {}
        check("guard M5 S2 timing (tiny, CPU): the ':cf0' configuration runs under 'shared_cf0' with critic_fresh False, gradients isolated, ONE critic rollout "
              "per cycle (re-used) where the plan's method draws critic_steps x ACC = 4; the plain configuration keeps critic_fresh True",
              _r.returncode == 0 and cf_.get("critic_fresh") is False and cf_.get("gradient_isolation_ok") is True and pl_.get("critic_fresh") is True
              and len(cf_["rows"][0]["exits_drawn"]["critic"]) == 1 and len(pl_["rows"][0]["exits_drawn"]["critic"]) == 4
              and [c["method_change"] for c in tj["configs"]] == [False, True], (_r.returncode, _r.stderr[-400:], list(md)))
# ---- Fable 00:30 PLAN (2) builder round: --time, scoped line, venv warmer (the caps file, time-left stop and price tools were removed: no compute plan, owner 29 Nov)
import shutil as _shx, socket as _sock, time as _tm, calendar as _cal, types as _types
def _fakebin(td, squeue_out="1:20:00|2:21:00|2026-11-29T03:00:00", warm_out=None, sinfo_out="gpu* 2-00:00:00\nshort 1:00:00\n"):
    b = f"{td}/bin"; os.makedirs(b, exist_ok=True)
    wo = warm_out if warm_out is not None else f"111 {_sock.gethostname().split('.')[0]}\n222 elsewhere\n"
    open(f"{b}/squeue", "w").write("#!/bin/bash\nif [[ \" $* \" == *\" -n venv-warm \"* ]]; then printf '%s' \"" + wo + "\"; else echo '" + squeue_out + "'; fi\n")
    open(f"{b}/sinfo", "w").write("#!/bin/bash\nprintf '" + sinfo_out.replace("\n", "\\n") + "'\n")
    for f in ("squeue", "sinfo"):
        os.chmod(f"{b}/{f}", 0o755)
    return b
# 3 --time in the submit script
_fb_root = _tf.mkdtemp()
def _sub_run(args, td_setup=None, ledger_h=0.0, gates=None, sinfo="gpu* 2-00:00:00\n", env_extra=None):
    with _tf.TemporaryDirectory() as td:
        for d_ in ("slurm", "scripts", "council", "runs/wan_gates"):
            os.makedirs(f"{td}/{d_}")
        _shx.copy("slurm/wan_s1_submit.sh", f"{td}/slurm/"); _shx.copy("scripts/wan_s1_guards.py", f"{td}/scripts/"); os.symlink(os.path.abspath("mrv"), f"{td}/mrv")
        open(f"{td}/council/FREEZE-s1.md", "w").write("```\n```\n")
        if ledger_h:
            open(f"{td}/runs/wan_s1_ledger.jsonl", "w").write("\n" + json.dumps({"job": "a", "kind": "alloc", "t0": 0.0, "t": ledger_h * 3600, "beat_s": 60.0, "note": "end"}) + "\n")
        if gates:
            open(f"{td}/runs/wan_gates/gates.jsonl", "w").write("".join("\n" + json.dumps(g_) + "\n" for g_ in gates))
        if td_setup:
            td_setup(td)
        b_ = _fakebin(td, sinfo_out=sinfo)
        env = {**os.environ, "MICRO": "1", "GRAD_CKPT": "0", "MEM": "170G", "SCRATCH_USER": "u", "PY": sys.executable, "PATH": b_ + os.pathsep + os.environ["PATH"],
               **(env_extra or {})}
        r = _sp.run(["bash", f"{td}/slurm/wan_s1_submit.sh"] + args, capture_output=True, text=True, env=env)
        return r, [l for l in r.stderr.splitlines() if l.startswith("sbatch ") and "slurm/wan_teacher.sh" in l]
_r, _t = _sub_run(["--dry"])
check("PLAN(2) 3 --time: default 12:00:00 (the old fixed value) on the train job; the old hard-coded --time=12:00:00 is gone from the script",
      _r.returncode == 0 and len(_t) == 1 and "--time=12:00:00" in _t[0] and "--time=12:00:00" not in open("slurm/wan_s1_submit.sh").read()
      and 'TL=12:00:00' in open("slurm/wan_s1_submit.sh").read(), (_r.returncode, _r.stdout[-300:]))
_r, _t = _sub_run(["--time", "2-00:00:00", "--dry"], ledger_h=23.0)
check("no compute plan: --time 2-00:00:00 (the partition limit) with 23 h in the elapsed-time log -> accepted, the train job gets --time=2-00:00:00",
      _r.returncode == 0 and "--time=2-00:00:00" in _t[0], (_r.stdout[-300:],))
for nm_, args_, kw_ in (("over the partition limit (13 h > 12 h)", ["--time", "13:00:00"], {"sinfo": "gpu* 12:00:00\n"}),
                        ("the partition limit unreadable (no default partition)", ["--time", "1:00:00"], {"sinfo": "gpu 2-00:00:00\n"}),
                        ("not a Slurm time", ["--time", "abc"], {}), ("an empty --time", ["--time"], {})):
    _r, _t = _sub_run(args_ + ["--dry"], **kw_)
    check(f"PLAN(2) 3 --time refused: {nm_} -> exit 2, nothing submitted", _r.returncode == 2 and not _t and "S1_SUBMIT refused" in _r.stdout, (_r.returncode, _r.stdout[-300:]))
# 5 scoped line: never a G1-G6 PASS for the submit
_GK = ADJ.GATE_KEY
_scoped = {"kind": "resume_test", "gate_key": _GK, "status": "PASS", "adjudicated": True, "scope": "job 1 only"}
_full = {"kind": "resume_test", "gate_key": _GK, "status": "PASS", "adjudicated": True, "astra_countersign": "pending"}
def _cs_ok(td):
    open(f"{td}/council/astra-countersign-resume.md", "w").write("# Astra\nCOUNTERSIGNED (resume adjudication): yes\n")
    open(f"{td}/council/FREEZE-s1.md", "w").write(f"```\n{WS.sha256_file(f'{td}/council/astra-countersign-resume.md')}  council/astra-countersign-resume.md\n```\n")
_r1, _t1 = _sub_run(["--dry"], gates=[_scoped])
_r2_, _t2_ = _sub_run(["--jobs", "2", "--dry"], gates=[_scoped], td_setup=_cs_ok)
_r3_, _t3_ = _sub_run(["--jobs", "2", "--dry"], gates=[_scoped, _full], td_setup=_cs_ok)
_r4_, _t4_ = _sub_run(["--jobs", "2", "--dry"], gates=[], td_setup=_cs_ok)
check("PLAN(2) 5 scope: with ONLY the scoped 'job 1 only' line, one job is submitted; --jobs 2 is refused EVEN with Astra's pinned countersign (never read as a "
      "full G1-G6 PASS); a full PASS beside it + the countersign -> two jobs; no PASS at all -> --jobs 2 refused",
      _r1.returncode == 0 and len(_t1) == 1 and "job 1 only" in _r1.stdout and _r2_.returncode == 2 and not _t2_ and "never a full G1-G6 PASS" in _r2_.stdout
      and _r3_.returncode == 0 and len(_t3_) == 2 and _r4_.returncode == 2 and not _t4_, (_r1.stdout[-200:], _r2_.stdout[-300:], _r3_.stdout[-200:]))
_sF = {"missing": [], "unpinned": [], "existing_pass": False, "restore_sha": _RS, "s8_sha": _S8, "step8_sha": _S8, "replay_reading": "EXACT",
       "restore": {"ok": True, "ran": True, "status": "PASS", "restore_check_sha256": _RS, "ckpt_sha256": _S8, "wan_source": "staged folder"}}
check("PLAN(2) 5 scoped decide: the replay's restore PASS + EXACT -> SCOPED_PASS_JOB1", ADJ.decide_scoped(_sF)[:2] == ("SCOPED_PASS_JOB1", True), ADJ.decide_scoped(_sF))
for nm_, ch_, lab_ in (("restore MISMATCH", {"restore": {**_sF["restore"], "ok": False, "status": "MISMATCH"}}, "FAIL_RESTORE"),
                       ("restore did not run", {"restore": {**_sF["restore"], "ran": False, "status": "COULD_NOT_RUN"}}, "INVALID"),
                       ("restore from the HF cache", {"restore": {**_sF["restore"], "wan_source": "recipe repo id (offline HF cache)"}}, "INVALID"),
                       ("restore by another script", {"restore": {**_sF["restore"], "restore_check_sha256": "X" * 64}}, "INVALID"),
                       ("restore of another file", {"restore": {**_sF["restore"], "ckpt_sha256": "Y" * 64}}, "INVALID"),
                       ("step8.sha256 differs from the file", {"step8_sha": "Z" * 64}, "INVALID"), ("reading RESTART_CHANGES", {"replay_reading": "RESTART_CHANGES"}, "FAIL"),
                       ("reading NOT_REPEATABLE", {"replay_reading": "NOT_REPEATABLE"}, "INVALID"), ("reading FAIL_RESTORE", {"replay_reading": "FAIL_RESTORE"}, "FAIL_RESTORE"),
                       ("an existing resume PASS", {"existing_pass": True}, "REFUSED"), ("an unpinned input", {"unpinned": ["scripts/wan_det_compare.py"]}, "INVALID"),
                       ("a missing record", {"missing": ["runs/wan_det_resume_1/restore.json"]}, "INVALID")):
    l_, ok_, w_ = ADJ.decide_scoped({**_sF, **ch_})
    check(f"PLAN(2) 5 scoped decide repro: {nm_} -> {lab_}, nothing appended", l_ == lab_ and not ok_, (l_, w_))
with _tf.TemporaryDirectory() as td:
    _gp = f"{td}/gates.jsonl"; _fz = f"{td}/FREEZE.md"
    open(_fz, "w").write(f"```\n{WS.sha256_file('scripts/wan_resume_adjudicate2.py')}  scripts/wan_resume_adjudicate2.py\n```\n")
    _ga = ["--scope", "job1", "--replay_job", "4321", "--gates", _gp, "--freeze", _fz, "--out", f"{td}/adj.json"]
    with _cl.redirect_stdout(_io.StringIO()) as _o:
        rc_ = ADJ.main(_ga, gather_fn=lambda a: dict(_sF))
    recs_ = ADJ.records(_gp); out_ = _o.getvalue()
    with _cl.redirect_stdout(_io.StringIO()):
        rc2_ = ADJ.main(_ga, gather_fn=lambda a: {**_sF, "existing_pass": any(r.get("status") == "PASS" for r in ADJ.records(_gp))})
    check("PLAN(2) 5 scoped line: ONE resume_test PASS with scope 'job 1 only', G1 / G4 recorded and G2 / G3 / G5 / G6 'not run', the option-B rule, and the "
          "printout says 'job 1 only' and 'NOT a G1-G6 PASS'; a repeat call refuses", rc_ == 0 and len(recs_) == 1 and recs_[0]["scope"] == "job 1 only"
          and recs_[0]["status"] == "PASS" and recs_[0]["adjudicated"] is True and all(recs_[0]["gates"][g_] == "not run" for g_ in ("G2", "G3", "G5", "G6"))
          and recs_[0]["gates"]["G4"] == "EXACT" and "option B" in recs_[0]["rule"] and "job 1 only" in out_ and "NOT a G1-G6 PASS" in out_
          and rc2_ == 1 and len(ADJ.records(_gp)) == 1, (rc_, recs_, out_[:300]))
    check("PLAN(2) 5 scoped line: the frozen MODE=train check accepts it (job 1 can start: overfit PASS + this line), the submit's scope check allows ONE job and "
          "refuses two", (open(_gp, "a").write("\n" + json.dumps({"kind": "overfit", "gate_key": _GK, "status": "PASS"}) + "\n") and False) or
          (WP.gates_ok(_gp, _GK)[0] and S1G.scope_check(_gp, 1)[0] and not S1G.scope_check(_gp, 2)[0] and S1G.resume_scope(_gp) == "job1"))
    Fg_ = ADJ.gather(_types.SimpleNamespace(root=f"{td}/runs", control_job="1", ab_job="2", replay_job="3", gates=_gp, freeze=_fz, gate_key=_GK, old="3757188", control_log=""))
    check("PLAN(2) 5 full mode after a scoped line: the scoped line does NOT block the full G1-G6 adjudication (only a full PASS does)", Fg_["existing_pass"] is False)
    open(_gp, "a").write("\n" + json.dumps(_full) + "\n")
    Fg2_ = ADJ.gather(_types.SimpleNamespace(root=f"{td}/runs", control_job="1", ab_job="2", replay_job="3", gates=_gp, freeze=_fz, gate_key=_GK, old="3757188", control_log=""))
    check("PLAN(2) 5 full mode: an existing FULL resume PASS still blocks a second full line", Fg2_["existing_pass"] is True)
_adj_src = open("scripts/wan_resume_adjudicate2.py").read()
check("PLAN(2) 5 scoped mode: documented as BUILT, NOT PINNED (Astra checks it herself); --control_job no longer required by argparse but required in full mode",
      "BUILT, NOT PINNED" in _adj_src and 'p.error("--control_job is required (full G1-G6 mode)")' in _adj_src and '"--scope", choices=["full", "job1"]' in _adj_src)
# 6 the venv warmer
_spw = _ilu.spec_from_file_location("venv_warm", "scripts/venv_warm.py"); VW = _ilu.module_from_spec(_spw); _spw.loader.exec_module(VW)
_vws = open("slurm/venv_warm.sh").read()
check("PLAN(2) 6 venv warmer job: CPU on saxa (no --gres), 2 CPUs, --mem 16G, log logs2/%x-%j.out, job name venv-warm, no ledger / heartbeat, "
      "valid bash", "#SBATCH -w saxa" in _vws and "#SBATCH --cpus-per-task=2" in _vws and "#SBATCH --mem=16G" in _vws and "#SBATCH -o logs2/%x-%j.out" in _vws
      and "#SBATCH -J venv-warm" in _vws and "--gres" not in _vws and "wan_plan beat" not in _vws and "LEDGER" not in _vws
      and _sp.run(["bash", "-n", "slurm/venv_warm.sh"]).returncode == 0 and "scripts/venv_warm.py" in _vws)
_allsets = {f_ for s_ in PIN.SETS for f_ in PIN.named(s_)}
check("PLAN(2) 6 venv warmer: outside every pin set (slurm/venv_warm.sh, scripts/venv_warm.py); the caps files are deleted",
      not ({"slurm/venv_warm.sh", "scripts/venv_warm.py"} & _allsets) and not os.path.exists("council/S1-caps.md") and not os.path.exists("council/S1-caps.example.md"))
check("PLAN(2) 6 venv warmer: repeats 'import torch, diffusers, peft' + the trainer's imports in a FRESH process, re-reads .so / .py (/ .pyc), every 240 s",
      VW.LIBS == "import torch, diffusers, peft" and {"mrv.wan_cond", "mrv.wan_plan", "mrv.wan_stage", "diffusers:AutoencoderKLWan"} <= set(VW.TRAINER)
      and VW.is_lib("a.so") and VW.is_lib("libx.so.12") and VW.is_lib("m.py") and VW.is_lib("m.cpython-311.pyc") and not VW.is_lib("x.txt")
      and "PYTHONDONTWRITEBYTECODE" in open("scripts/venv_warm.py").read() and VW.main.__code__ is not None and "default=240.0" in open("scripts/venv_warm.py").read())
with _tf.TemporaryDirectory() as td:
    os.makedirs(f"{td}/v/lib"); [open(f"{td}/v/lib/{n_}", "wb").write(b"x" * 1000) for n_ in ("a.so", "b.so.1", "c.py", "d.pyc", "e.txt")]
    rr_ = VW.reread([f"{td}/v"])
    st_ = iter(["RUNNING", "RUNNING", ""])
    clock = [1000.0]
    a_ = _types.SimpleNamespace(job="w1", out=f"{td}/runs/venv_warm/w1.json", venv=f"{td}/v", python=sys.executable, until_job="77", max_h=8.0, every_s=240.0)
    before_ = set(os.listdir(td))
    with _cl.redirect_stdout(_io.StringIO()):
        rec_ = VW.run(a_, state_fn=lambda j: next(st_), sleep_fn=lambda s: clock.__setitem__(0, clock[0] + s), now_fn=lambda: clock[0],
                      pass_fn=lambda: (clock.__setitem__(0, clock[0] + 30.0), {"imports": {"libs": 1.0}, "reread": {"files": 4}})[1])
    after_ = {os.path.relpath(os.path.join(r_, f_), td) for r_, _, fs_ in os.walk(td) for f_ in fs_}
    clock2 = [0.0]
    a2_ = _types.SimpleNamespace(**{**vars(a_), "until_job": "", "max_h": 0.25, "out": f"{td}/runs/venv_warm/w2.json"})
    with _cl.redirect_stdout(_io.StringIO()):
        rec2_ = VW.run(a2_, sleep_fn=lambda s: clock2.__setitem__(0, clock2[0] + s), now_fn=lambda: clock2[0], pass_fn=lambda: {"imports": {}, "reread": {}})
    check("PLAN(2) 6 venv warmer: re-reads exactly the library files (4 of 5, 4,000 bytes)", rr_["files"] == 4 and rr_["bytes"] == 4000 and rr_["errors"] == 0, rr_)
    check("PLAN(2) 6 venv warmer: passes every 240 s while --until_job is live, stops when it leaves squeue, logs each pass's timings, and writes ONLY its own "
          "runs/venv_warm/<job>.json", rec_["stop"] == "job 77 ended (left squeue)" and len(rec_["passes"]) == 2 and rec_["passes"][1]["t"] - rec_["passes"][0]["t"] == 240.0
          and rec_["until_job"] == "77" and rec_["warm_job"] == "w1" and json.load(open(a_.out))["stop"] == rec_["stop"]
          and {x_ for x_ in after_ if not x_.startswith("v/")} == {"runs/venv_warm/w1.json"}, (rec_.get("stop"), len(rec_.get("passes", [])), after_))
    check("PLAN(2) 6 venv warmer: without --until_job it stops after --max_h (0.25 h = 4 passes at 240 s)", rec2_["stop"] == "max duration 0.25 h" and len(rec2_["passes"]) == 4,
          (rec2_.get("stop"), len(rec2_.get("passes", []))))
    if _torch is not None:
        im_ = VW.imports(sys.executable)
        check("PLAN(2) 6 venv warmer: one real import pass in a fresh process (torch, diffusers, peft + the trainer imports) is timed",
              im_.get("rc") == 0 and isinstance(im_.get("libs"), float) and isinstance(im_.get("mrv.wan_plan"), float) and isinstance(im_.get("diffusers:AutoencoderKLWan"), float), im_)
# 7 runbook
_rb = open("council/S1-gate-runbook.md").read()
check("PLAN(2) 7 runbook: the no-compute-plan line, no caps / time-left / forecast steps, --time, the scoped line (not pinned) and the --continue "
      "continuation", "No compute plan (owner, 29 Nov)" in _rb and "time LEFT" not in _rb and "S1_TOTAL_CAP_H" not in _rb and "wan_replay_forecast.py`" not in _rb
      and all(k_ in _rb for k_ in ("--time", "--scope job1", "NOT pinned", "slurm/wan_s1_submit.sh --continue")))
print(f"WAN_TESTS_R2 FAILS={FAILS}")
sys.exit(1 if FAILS else 0)
