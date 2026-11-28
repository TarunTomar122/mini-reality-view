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
# ---- Fable 19:30 (a3): reuse-control GO / NO-GO from the replay's own measured times
_spf = _ilu.spec_from_file_location("wan_fork_forecast", "scripts/wan_fork_forecast.py"); FF = _ilu.module_from_spec(_spf); _spf.loader.exec_module(FF)
_m = {"rate_mb_s": 51.4, "wan_bytes": 6.18e9, "restore_s": 300.0, "warm_s": 878.0, "per_update_s": 3.3}
r_ = FF.forecast(_m, 5.8195)
check("fork forecast: Fable's formula 1.15 x [Wan stage + restore + 93.5 GB + 4 x (warm start + 8 updates)] at the measured rate; an 878 s warm start "
      "does not fit 7.5 - 5.8195 -> NO-GO (exit 1)", r_["decision"] == "NO-GO" and r_["exit"] == 1 and abs(r_["forecast_h"] - 1.15 * (6.18e9 / 51.4e6 + 300 + 93.5e9 / 51.4e6
      + 4 * (878 + 8 * 3.3)) / 3600) < 1e-3, r_)
r_ = FF.forecast({**_m, "warm_s": 120.0}, 5.8195)
check("fork forecast: a 2-min warm start fits -> GO (exit 0) with the time limit from the same figure", r_["decision"] == "GO" and r_["exit"] == 0
      and r_["forecast_h"] <= r_["left_h"] and r_["time_limit"] == "0:55:00", r_)
_fc0 = FF.forecast({**_m, "warm_s": 120.0}, 0.0, cap=100.0)["forecast_h"]
check("fork forecast boundary: hours left == forecast -> GO, 0.0001 h less -> NO-GO", FF.forecast({**_m, "warm_s": 120.0}, 7.5 - _fc0)["decision"] == "GO"
      and FF.forecast({**_m, "warm_s": 120.0}, 7.5 - _fc0 + 1e-4)["decision"] == "NO-GO")
for k_ in ("rate_mb_s", "wan_bytes", "restore_s", "warm_s", "per_update_s"):
    r_ = FF.forecast({**_m, k_: None}, 5.0)
    check(f"fork forecast repro: {k_} not measured -> NO-GO, exit 3 (never a guess)", r_["decision"] == "NO-GO" and r_["exit"] == 3, r_)
check("fork forecast repro: a zero stage-in rate -> NO-GO exit 3", FF.forecast({**_m, "rate_mb_s": 0.0}, 5.0)["exit"] == 3)
with _tf.TemporaryDirectory() as td:
    lg = f"{td}/ledger.jsonl"
    open(lg, "w").write("\n" + json.dumps({"job": "alloc-1", "kind": "alloc_x", "t0": 0.0, "t": 0.0, "beat_s": 60.0}) + "\n\n"
                        + json.dumps({"job": "alloc-1", "kind": "alloc_x", "t0": 0.0, "t": 3600.0, "beat_s": 60.0, "note": "end"}) + "\n\n   \n"
                        + json.dumps({"job": "alloc-2", "kind": "alloc_y", "t0": 100.0, "t": 1900.0, "beat_s": 60.0, "note": "end"}) + "\n" + '{"job": "torn')
    check("fork forecast: the ledger is read with blank / whitespace / torn lines skipped (1 h + 0.5 h = 1.5 h)", abs(FF.ledger_hours(lg) - 1.5) < 1e-9, FF.ledger_hours(lg))
    open(f"{td}/job.out", "w").write("start\n== 23:58:10 S\n== 23:59:30 restore\nRESTORE_CHECK PASS\n== 00:04:30 D1\n== 00:20:00 D2\n")
    check("fork forecast: restore seconds from the job log ('restore' -> 'D1'), across midnight", FF.restore_seconds(f"{td}/job.out") == 300)
    open(f"{td}/job2.out", "w").write("== 10:00:00 restore\nDET_RESUME INVALID\n")
    check("fork forecast repro: no D1 line (the job stopped) -> restore not measured", FF.restore_seconds(f"{td}/job2.out") is None)
    J_ = "777"
    for k_, su, ups in (("smoke", {"stage_cold": True, "stage_mb_s": 51.4, "stage_total_bytes": 93.5e9, "process_to_first_update_s": 2000.0}, [3.1]),
                        ("S", {"stage_cold": False, "process_to_first_update_s": 150.0}, [3.0, 3.2]),
                        ("D1", {"stage_cold": False, "process_to_first_update_s": 110.0}, [3.25]), ("D2", {"stage_cold": False, "process_to_first_update_s": 130.0}, [3.3])):
        d = f"{td}/wan_ctest_det{k_}_{J_}"; os.makedirs(d)
        open(f"{d}/log.jsonl", "w").write("\n" + json.dumps({"startup": su}) + "\n" + "".join("\n" + json.dumps({"update": i + 1, "e2e_s": v}) + "\n" for i, v in enumerate(ups)))
    json.dump({"wan": {"files": {"a": {"size": 4e9}, "b": {"size": 2.18e9}}}}, open(f"{td}/man.json", "w"))
    open(f"{td}/wan-det-{J_}.out", "w").write("== 10:00:00 restore\n== 10:05:00 D1\n")
    mm = FF.measure(td, J_, f"{td}/wan-det-{J_}.out", f"{td}/man.json")
    check("fork forecast: measured from the replay's own records (smoke cold rate, the slower of D1 / D2 warm starts, slowest e2e of S / D1 / D2, restore, Wan bytes)",
          mm["rate_mb_s"] == 51.4 and mm["warm_s"] == 130.0 and mm["per_update_s"] == 3.3 and mm["restore_s"] == 300 and mm["wan_bytes"] == int(4e9) + int(2.18e9), mm)
    open(f"{td}/ledger.jsonl", "w").write(json.dumps({"job": "alloc-1", "kind": "alloc_x", "t0": 0.0, "t": 5.8195 * 3600, "beat_s": 60.0, "note": "end"}) + "\n")
    with _cl.redirect_stdout(_io.StringIO()) as _o:
        rc_ = FF.main(["--replay_job", J_, "--root", td, "--job_log", f"{td}/wan-det-{J_}.out", "--ledger", f"{td}/ledger.jsonl", "--manifest", f"{td}/man.json"])
    rj = json.load(open(f"{td}/wan_fork_forecast_{J_}.json"))
    check("fork forecast CLI: prints GO / NO-GO with the numbers and writes the record", rc_ == rj["exit"] and rj["decision"] in ("GO", "NO-GO")
          and "FORK_FORECAST " + rj["decision"] in _o.getvalue() and abs(rj["ledger_h"] - 5.8195) < 1e-6, (rc_, rj.get("decision"), rj.get("forecast_h")))
    shutil_ = __import__("shutil"); shutil_.rmtree(f"{td}/wan_ctest_detD2_{J_}")
    check("fork forecast repro: D2 never ran (no warm start) -> NO-GO exit 3", FF.forecast(FF.measure(td, J_, f"{td}/wan-det-{J_}.out", f"{td}/man.json"), 5.0)["exit"] == 3)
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
# ---- Fable 20:30 (a''): billed replay forecast from records on disk
_spr = _ilu.spec_from_file_location("wan_replay_forecast", "scripts/wan_replay_forecast.py"); RF = _ilu.module_from_spec(_spr); _spr.loader.exec_module(RF)
with _tf.TemporaryDirectory() as td:
    os.makedirs(f"{td}/reh"); json.dump({"mb_s": 50.0, "files": 600}, open(f"{td}/reh/p1.json", "w")); json.dump({"mb_s": 40.0, "files": 5}, open(f"{td}/reh/wan.json", "w"))
    json.dump({"files": 0, "mb_s": None}, open(f"{td}/reh/p2.json", "w"))
    json.dump({"startup": {"process_to_first_update_s": 1300.0, "stage_in_s": 800.0}, "production_loop": {"wall_s": 2.7}}, open(f"{td}/timing.json", "w"))
    for d, sus, e2e in (("ctlA1", [{"process_to_first_update_s": 2400.0, "stage_in_s": 1900.0, "stage_cold": True}], [2.8]),
                        ("ctlA2", [{"process_to_first_update_s": 900.0, "stage_in_s": 0.0, "stage_cold": False}], [2.9]),
                        ("resB", [{"process_to_first_update_s": 600.0, "stage_in_s": 0.0}, {"process_to_first_update_s": 100.0, "stage_in_s": 0.0}], [])):
        os.makedirs(f"{td}/{d}")
        open(f"{td}/{d}/log.jsonl", "w").write("".join("\n" + json.dumps({"startup": x}) + "\n" for x in sus) + "".join("\n" + json.dumps({"update": 16, "e2e_s": v}) + "\n" for v in e2e))
    open(f"{td}/ctl.out", "w").write("== 10:00:00 A2\n== 10:20:00 restore\nRESTORE_CHECK PASS\n== 10:26:40 F1\n")
    open(f"{td}/ledger.jsonl", "w").write("\n\n" + json.dumps({"job": "a", "kind": "alloc", "t0": 0.0, "t": 5.8195 * 3600, "beat_s": 60.0, "note": "end"}) + "\n\n")
    base = ["--rate_records", f"{td}/reh/p1.json", f"{td}/reh/wan.json", f"{td}/reh/p2.json", "--timing", f"{td}/timing.json", "--runs", f"{td}/ctlA1", f"{td}/ctlA2", f"{td}/resB",
            "--job_logs", f"{td}/ctl.out", "--dryrun_records", f"{td}/none*.json", "--stage_gb", "93.5", "--ledger", f"{td}/ledger.jsonl", "--out", f"{td}/rf.json"]
    with _cl.redirect_stdout(_io.StringIO()) as _o:
        rc_ = RF.main(base)
    rj = json.load(open(f"{td}/rf.json"))
    # samples: rates 50, 40 (p2 skipped); starts 500 (timing), 500 (A1 cold: 2400 - 1900), 900, 600, 100; updates 2.7, 2.8, 2.9; restore 400
    _h = lambda st, rate, sta, rs, up: round(1.15 * (93.5e9 / (rate * 1e6) + 4 * sta + rs + 34 * up + 120.0) / 3600, 3)
    check("replay forecast: samples read from the records (rates 50 / 40, a p2 reuse record skipped; start-ups = process start - copy: 500, 500, 900, 600, 100; "
          "per-update 2.7 / 2.8 / 2.9; restore 400 s from the job log; ledger 5.8195 with blank lines skipped)",
          sorted(rj["samples"]["rates"]) == [40.0, 50.0] and sorted(rj["samples"]["starts"]) == [100.0, 500.0, 500.0, 600.0, 900.0]
          and sorted(rj["samples"]["updates"]) == [2.7, 2.8, 2.9] and rj["samples"]["restores"] == [400] and abs(rj["ledger_h"] - 5.8195) < 1e-6, rj.get("samples"))
    check("replay forecast: best / typical / worst = 1.15 x [stage at fastest / median / slowest rate + 4 x min / median / max start + restore + 34 updates "
          "(fastest / slowest / max(slowest, 3.05)) + 120 s]",
          rj["best"]["slice_h"] == _h(0, 50.0, 100.0, 400, 2.7) and rj["typical"]["slice_h"] == _h(0, 45.0, 500.0, 400, 2.9)
          and rj["worst"]["slice_h"] == _h(0, 40.0, 900.0, 400, 3.05), (rj["best"]["slice_h"], rj["typical"]["slice_h"], rj["worst"]["slice_h"]))
    check("replay forecast: typical above 1.0 (Astra's hard cap) -> NO-GO, exit 1, the three numbers printed", rc_ == 1 and rj["decision"] == "NO-GO"
          and "REPLAY_FORECAST NO-GO best" in _o.getvalue() and "typical" in rj["why"][0], (rc_, rj["why"]))
    with _cl.redirect_stdout(_io.StringIO()):
        rc_ = RF.main(base[:-6] + ["--stage_gb", "10", "--ledger_h", "5.8195", "--out", f"{td}/rf2.json", "--runs", f"{td}/resB"])
    r2 = json.load(open(f"{td}/rf2.json"))
    check("replay forecast: small stage + short starts -> typical <= 1.0 and worst fits under 7.5 - ledger -> GO (exit 0), --time = 1.15 x worst + tests + 10 min",
          rc_ == 0 and r2["decision"] == "GO" and r2["typical"]["slice_h"] <= 1.0 and r2["worst"]["slice_h"] <= r2["left_h"], (r2.get("typical"), r2.get("worst")))
    f_ = RF.forecast({"rates": [50.0], "starts": [100.0], "updates": [2.7], "restores": [300.0], "stage_bytes": 10e9, "misc_s": 0.0, "tests_s": 0.0}, 7.4)
    check("replay forecast repro: typical fits 1.0 but the worst does not fit under 7.5 - ledger (7.4) -> NO-GO", f_["decision"] == "NO-GO" and f_["typical"]["slice_h"] <= 1.0, f_)
    f_ = RF.forecast({"rates": [5.0], "starts": [3000.0], "updates": [3.0], "restores": [600.0], "stage_bytes": 93.5e9, "misc_s": 0.0, "tests_s": 900.0}, 0.0)
    check("replay forecast: the suggested --time never exceeds 1:40", f_["time_limit"] == "1:40:00" and f_["time_limit_capped"])
    for k_ in ("rates", "starts", "updates", "restores", "stage_bytes"):
        mm_ = {"rates": [50.0], "starts": [100.0], "updates": [2.7], "restores": [300.0], "stage_bytes": 10e9, "misc_s": 0.0, "tests_s": 0.0}
        mm_[k_] = [] if k_ != "stage_bytes" else None
        check(f"replay forecast repro: no measurement of {k_} -> NO-GO exit 3 (never a guess)", RF.forecast(mm_, 5.0)["exit"] == 3)
with _tf.TemporaryDirectory() as td:  # the replay forecast reads the stand-alone restore dry run (logs2/restore-dry-3757580.out form)
    open(f"{td}/restore-dry-1.out", "w").write("NVIDIA H200\nstart Fri Nov 28 18:35:09 UTC 2026 on saxa\nRESTORE_CHECK PASS {\"ok\": true}\nend Fri Nov 28 18:58:41 UTC 2026 rc=0\n")
    open(f"{td}/restore-dry-2.out", "w").write("start Fri Nov 28 19:00:00 UTC 2026 on saxa\nRESTORE_CHECK COULD_NOT_RUN {}\nend Fri Nov 28 19:01:00 UTC 2026 rc=3\n")
    open(f"{td}/restore-dry-3.out", "w").write("start Fri Nov 28 23:59:00 UTC 2026 on saxa\nRESTORE_CHECK MISMATCH {}\nend Sat Nov 29 00:04:00 UTC 2026 rc=5\n")
    check("replay forecast (restore): a stand-alone restore-check log gives start -> end (18:35:09 -> 18:58:41 = 1412 s); a COULD_NOT_RUN log gives nothing; "
          "midnight wraps", RF.restore_log_seconds(f"{td}/restore-dry-1.out") == 1412 and RF.restore_log_seconds(f"{td}/restore-dry-2.out") is None
          and RF.restore_log_seconds(f"{td}/restore-dry-3.out") == 300)
    json.dump({"ok": True, "ran": True, "status": "PASS"}, open(f"{td}/r_none.json", "w")); json.dump({"ok": True, "ran": True, "wall_s": 412.0}, open(f"{td}/r_t.json", "w"))
    json.dump({"ok": False, "ran": False, "wall_s": 5.0}, open(f"{td}/r_cnr.json", "w"))
    check("replay forecast (restore): a restore record counts only if it carries its own timing and ran",
          RF.restore_record_seconds(f"{td}/r_none.json") is None and RF.restore_record_seconds(f"{td}/r_t.json") == 412.0 and RF.restore_record_seconds(f"{td}/r_cnr.json") is None)
    json.dump({"mb_s": 52.4, "files": 600}, open(f"{td}/p1.json", "w"))
    json.dump({"startup": {"process_to_first_update_s": 1300.0, "stage_in_s": 800.0}, "production_loop": {"wall_s": 2.74}}, open(f"{td}/timing.json", "w"))
    with _cl.redirect_stdout(_io.StringIO()) as _o:
        rc_ = RF.main(["--rate_records", f"{td}/p1.json", "--timing", f"{td}/timing.json", "--runs", "--job_logs", "--dryrun_records",
                       "--restore_logs", f"{td}/restore-dry-*.out", "--restore_records", f"{td}/r_*.json", "--stage_gb", "93.5", "--ledger_h", "5.8195", "--out", f"{td}/rf.json"])
    rj = json.load(open(f"{td}/rf.json"))
    check("replay forecast (restore): with only the restore dry-run log + records as restore sources it forecasts (no 'no measurement of restores')",
          "best" in rj and sorted(rj["samples"]["restores"]) == [300, 412.0, 1412], (rj.get("why"), rj.get("samples")))
# ---- S2 full-cycle timing in an idle slice (council 17:30 Astra / Fable, 16:39 swap): forecast, dry run, slurm script
_sps = _ilu.spec_from_file_location("wan_s2_forecast", "scripts/wan_s2_forecast.py"); S2F = _ilu.module_from_spec(_sps); _sps.loader.exec_module(S2F)
check("S2 forecast: required updates = max(floor, ceil(240,000 / (batch x 19.55))): batch 8 -> 1,535 (the tick floor binds), batch 16 -> 770",
      S2F.required(8) == 1535 and S2F.required(16) == 770 and S2F.required(16, 17.0) == 883)
check("S2 forecast: updates in a budget with the lead-in schedule (first 250 at the lead-in-0 cycle, the rest at the lead-in-2 cycle)",
      S2F.max_updates(1000.0, 10.0) == 100 and S2F.max_updates(250 * 10.0 + 300.0, 10.0, 15.0) == 270 and S2F.max_updates(0, 10.0) == 0)
_mk2 = lambda b, cs, cp=None: {"global_batch": b, "modes": {"shared": {"per_generator_update": {"cycle_s": cs}}, **({"separate": {"per_generator_update": {"cycle_s": cp}}}
                                                                                                                     if cp is not None else {"separate": {"oom": "CUDA out of memory"}})}}
r_ = S2F.forecast({8: {"lead0": _mk2(8, 60.0, 70.0), "lead2": None}, 16: {"lead0": _mk2(16, 120.0), "lead2": _mk2(16, 150.0)}})
b8, b16 = r_["batches"][8], r_["batches"][16]
check("S2 forecast: batch 8 at 60 s / 70 s per cycle -> 1,800 / 1,542 updates in 30 h, both >= 1,535 -> PASS; lead-in NOT priced (no lead-2 record)",
      b8["layouts"]["shared"]["updates"] == 1800 and b8["layouts"]["separate"]["updates"] == 1542 and b8["pass_any_layout"]
      and b8["layouts"]["shared"]["lead_in_priced"] is False, b8)
check("S2 forecast: batch 16 at 120 s (lead-in 2 at 150 s from update 250) -> 250 + (108,000 - 30,000) / 150 = 770 updates -> PASS (exactly the floor); "
      "the OOM layout is left out", b16["layouts"]["shared"]["updates"] == 770 and b16["layouts"]["shared"]["pass"] and "separate" not in b16["layouts"], b16)
r_ = S2F.forecast({16: {"lead0": _mk2(16, 120.0), "lead2": _mk2(16, 150.1)}})
check("S2 forecast boundary: a lead-in-2 cycle 0.1 s slower -> 769 updates -> MISS", r_["batches"][16]["layouts"]["shared"]["updates"] == 769
      and not r_["batches"][16]["pass_any_layout"])
check("S2 forecast repro: a record for the wrong batch -> error, not a forecast", "error" in S2F.forecast({8: {"lead0": _mk2(16, 60.0), "lead2": None}})["batches"][8])
with _tf.TemporaryDirectory() as td:
    json.dump(_mk2(8, 60.0, 70.0), open(f"{td}/b8.json", "w")); json.dump(_mk2(16, 140.0), open(f"{td}/b16.json", "w"))
    with _cl.redirect_stdout(_io.StringIO()) as _o:
        rc_ = S2F.main(["--b8", f"{td}/b8.json", "--b16", f"{td}/b16.json", "--b16_lead2", f"{td}/none.json", "--out", f"{td}/f.json"])
    check("S2 forecast CLI: prints each batch / layout vs its floor (batch 16 at 140 s: 771 updates, PASS) and exits 0 when one passes",
          rc_ == 0 and "batch 16 shared: 771 generator updates" in _o.getvalue() and "PASS" in _o.getvalue() and "lead-in NOT priced" in _o.getvalue(), _o.getvalue())
    with _cl.redirect_stdout(_io.StringIO()):
        check("S2 forecast CLI: no record -> exit 3", S2F.main(["--b8", f"{td}/none.json"]) == 3)
_spd = _ilu.spec_from_file_location("wan_s2_dryrun", "scripts/wan_s2_dryrun.py"); S2D = _ilu.module_from_spec(_spd); _spd.loader.exec_module(S2D)
with _tf.TemporaryDirectory() as td:
    ok_, why_ = S2D.check(td)
    check("S2 dry-run rule repro: no record for the current script sha -> refused", not ok_ and "no dry-run record" in why_)
    cur_ = S2D.helper_shas(); rp_ = S2D.record_path(td)
    json.dump({"ok": True, "helpers": {**cur_, "scripts/wan_s2_step_timing.py": "0" * 64}, "steps": []}, open(rp_, "w"))
    check("S2 dry-run rule repro: a record for another timing-script hash -> refused, named", not S2D.check(td)[0] and "wan_s2_step_timing.py" in S2D.check(td)[1])
    json.dump({"ok": False, "helpers": cur_, "steps": [{"name": "timing on the real model", "ok": False}]}, open(rp_, "w"))
    check("S2 dry-run rule repro: a failed record -> refused", not S2D.check(td)[0])
    json.dump({"ok": True, "helpers": cur_, "steps": []}, open(rp_, "w"))
    check("S2 dry-run rule: a passing record for the current hashes -> accepted", S2D.check(td)[0])
check("S2 dry-run: the record binds the script, the timing code, the forecast, itself, the causal wrapper and the scratch helpers",
      set(S2D.HELPERS) == {"slurm/wan_s2_timing.sh", "scripts/wan_s2_step_timing.py", "scripts/wan_s2_forecast.py", "scripts/wan_s2_dryrun.py", "mrv/wan_causal.py", "mrv/wan_scratch.py"})
_s2 = open("slurm/wan_s2_timing.sh").read()
check("S2 slurm: the S2 ledger only (never the S1 ledger); REHEARSAL exits before the check / tests / heartbeat; the real run checks the record, runs the "
      "tests, sweeps and requires 150 GB BEFORE the heartbeat; cleanup through the name-checked rm",
      "LEDGER=runs/wan_s2_ledger.jsonl" in _s2 and "wan_s1_ledger" not in _s2 and "alloc_s2_timing" in _s2
      and _s2.index('if [ "$REHEARSAL" = 1 ]') < _s2.index("$PY scripts/wan_s2_dryrun.py --check") < _s2.index("$PY scripts/wan_tests.py")
      < _s2.index("$PY -m mrv.wan_scratch sweep") < _s2.index("free --min_gb 150") < _s2.index("mrv.wan_plan beat")
      and 'cleanup() { stop_beat; $PY -m mrv.wan_scratch rm "$STAGE"; }' in _s2 and "rm -rf" not in _s2)
check("S2 slurm: the converged settings passed explicitly (5 planes, 4 substeps, clean commit, stop at exit, shared exit, 5 fresh critic updates, guidance 1.0) "
      "on the overfit checkpoint, built from the staged scratch Wan; batch 8 AND 16 both timed (both layouts), batch 16 lead-in 2; the forecast; 1:00:00 limit",
      "--planes 5 --substeps 1000,857,667,400 --t_commit 0 --stop_at_exit 1 --shared_exit 1" in _s2 and "--critic_steps 5 --critic_fresh 1 --real_passes 1" in _s2
      and "CKPT=${CKPT:-runs/wan_ctest_overfit_3757187/ckpt.pt}" in _s2 and "--wan $STAGE/wan" in _s2 and "for B in 8 16; do" in _s2
      and "--global_batch $B --lead_in 0 --roles both" in _s2 and "--global_batch 16 --lead_in 2" in _s2 and "scripts/wan_s2_forecast.py --b8 $O/b8.json --b16 $O/b16.json" in _s2
      and _s2.index("mrv.wan_scratch stage --manifest $MANIFEST --stage $STAGE --wan_only") < _s2.index("for B in 8 16; do")
      and "--time=1:00:00 -J wan-s2t" in _s2 and "--gres=gpu:h200_1g.18gb:1" in _s2)
if _torch is None:
    print("SKIP S2 timing tiny run with the new flags (torch unavailable here)")
else:
    with _tf.TemporaryDirectory() as td:
        _r = _sp.run([sys.executable, "scripts/wan_s2_step_timing.py", "--tiny", "1", "--device", "cpu", "--dtype", "fp32", "--shared_exit", "1", "--lead_in", "2",
                      "--stop_at_exit", "1", "--critic_steps", "2", "--reps", "1", "--warm", "0", "--global_batch", "2", "--planes", "3", "--out", f"{td}/t.json"],
                     capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
        tj = json.load(open(f"{td}/t.json")) if os.path.exists(f"{td}/t.json") else {}
        check("S2 timing (tiny, CPU): shared exit + lead-in 2 + stop at exit run in both layouts with gradients isolated; the cache holds lead-in + scored "
              "planes (5 appends); the record states the settings", _r.returncode == 0 and tj.get("shared_exit") is True and tj.get("lead_in") == 2
              and all(v.get("gradient_isolation_ok") and v["rows"][0]["appends_last_window"] == 5 for v in tj.get("modes", {}).values()) and len(tj.get("modes", {})) == 2,
              _r.stderr[-400:])
print(f"WAN_TESTS_R2 FAILS={FAILS}")
sys.exit(1 if FAILS else 0)
