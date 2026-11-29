"""S1 re-time rule + measured panel cost (council/s1-timing-r1-CONVERGED.md items 4, 7), run by slurm/wan_teacher.sh MODE=timing
after the trainer timing and the panel-loop rehearsal. CPU only after the width guard; can be re-run at any time (e.g. once the
2080 Ti scorer parity has landed) to refresh retime_pass:
  python scripts/wan_forecast.py --timing_dir runs/wan_timing_<job>
No compute plan (owner, 29 Nov): there is no budget, no update forecast against hours and no ledger refusal. This script records
INFORMATION (the measured render-only panel cost at the load-once rollout rate with the donor plan, start-up, 2080 Ti scoring hours,
the elapsed-time log by kind) in timing.json["forecast_final"], and the technical re-time rules (exact lists, start-up measured,
>= 200 production updates in 32-update blocks, queue / wall ratios, sweep + matched update, gates of the final recipe, staged ==
manifest == Lustre, memory, scorer parity, six valid donors, rehearsal byte-equal, evidence code identity) in ["retime_pass"];
the trainer refuses overfit / resume test / train unless all pass. Prints WAN_FORECAST / RETIME_PASS.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mrv import wan_plan as WP

p = argparse.ArgumentParser()
p.add_argument("--timing_dir", required=True)
p.add_argument("--rehearsal", default="", help="default: <timing_dir>/rehearsal/rehearsal.json")
p.add_argument("--ledger", default="runs/wan_s1_ledger.jsonl", help="elapsed-time log (information only)"); p.add_argument("--lists", default="data/temporal_lists.json"); p.add_argument("--enc", default="data/enc_tpv10")
p.add_argument("--window_latents", type=int, default=5, help="rollout window size the S1 panels will use (prices the donor plan)")
p.add_argument("--swap_at", type=int, default=50, help="swap position the S1 panels will use")
p.add_argument("--score_parity", default="runs/wroll/score_parity_2080.json")
p.add_argument("--a_metrics", default="runs/troll/m_A20k_indep_dev.json"); p.add_argument("--a_roll", default="runs/troll/A20k_indep_dev")
p.add_argument("--canon", default=WP.CANON_LISTS, help="canonical lists (data/temporal_lists.json); tests point it at a fixture")
a = p.parse_args()
J = json.load(open(f"{a.timing_dir}/timing.json"))
# Astra t2 item 3: the forecast's own train / dev IDs must be EXACTLY the canonical 144 + 6 BEFORE any encoding is read (six
# shorter substitute dev drives would underprice the panel)
CANON = json.load(open(a.canon))
L_ = json.load(open(a.lists))
_ok_l, _why_l = WP.check_lists(list(L_["train"]), list(L_["dev"]), CANON, "full")
if not _ok_l:
    raise SystemExit(f"forecast lists {a.lists} refused (not the canonical {a.canon}): {_why_l}")
RHP = a.rehearsal or f"{a.timing_dir}/rehearsal/rehearsal.json"
RH = json.load(open(RHP)) if os.path.exists(RHP) else None
if RH is None:
    raise SystemExit(f"no panel-loop rehearsal record {RHP}: the slice panel cost (load-once rate) is unmeasured; refused")
if RH.get("window_latents") != a.window_latents:  # Astra S1f 4b: rates measured at one width never price another
    raise SystemExit(f"rehearsal rollout measured at window {RH.get('window_latents')}, forecast asked for {a.window_latents}: refused "
                     f"(re-run MODE=timing with PANEL_WIN={a.window_latents})")
import torch  # after the width guard (CPU tests run the guard without torch)
if "roll_tick_hit_s" not in RH or "enc_fill_tick_s" not in RH:  # Astra T3 / Neon C: cache fills priced separately
    raise SystemExit("rehearsal.json lacks roll_tick_hit_s / enc_fill_tick_s (pre-T3 rehearsal): re-run MODE=timing")
roll_tick, load_s, enc_fill = float(RH["roll_tick_hit_s"]), float(RH["load_s"]), float(RH["enc_fill_tick_s"])
dev = list(CANON["dev"])  # list order = the conventional donor pairing order (wan_swap_preflight.py)
_drv = {}
for d in dev:
    E_ = torch.load(f"{a.enc}/{d}.pt", map_location="cpu", weights_only=False, mmap=True)
    _drv[d] = {"ticks": [int(t) for t in E_["ticks"].tolist()], "ok": [bool(x) for x in E_["ok"].tolist()], "hard": [bool(x) for x in E_["hard"].tolist()]}
dev_ticks = sum(len(v["ticks"]) for v in _drv.values())
# priced with the SAME window size / swap position the panel will use (Astra S1e item 4b); the panel and trainer refuse a total
# made for other settings; a total is only defined for a COMPLETE plan (six valid assignments)
PLAN = WP.plan_donors(_drv, a.window_latents, a.swap_at, lambda sc, t: os.path.exists(f"data/sim/keys_tpv10/{sc}/t{int(t):04d}.jpg"))
plan_ok = bool(PLAN["ok"] and len(PLAN["donors"]) == 6)
_dt = {d: len(v["ticks"]) for d, v in _drv.items()}  # Astra T3b: swaps priced at their planned per-receiver lengths
panel_base_h = WP.panel_render_h(2 * dev_ticks, roll_tick, load_s, enc_fill_tick_s=enc_fill, drive_ticks=_dt)
panel_h = WP.panel_render_h(2 * dev_ticks, roll_tick, load_s, donors=PLAN["donors"], enc_fill_tick_s=enc_fill, drive_ticks=_dt) if plan_ok else None
kinds = WP.Ledger(a.ledger, "forecast", write=False).by_kind()  # elapsed-time log by kind: information only
prod_train = len(L_["train"])
startup, st_info = WP.startup_for_forecast(J)
if startup is None:
    raise SystemExit(f"timing.json lacks the measured production start components ({st_info['components']}): re-run MODE=timing")
GK = J.get("gate_key")  # the gate key of the SELECTED setting (what overfit / train will run): Astra S1c item 5
fc = {"basis": "information only (no compute plan, owner 29 Nov)", "wall_s_per_update": J["production_loop"]["wall_s"]}
score = {}
if os.path.exists(a.score_parity):
    PR = json.load(open(a.score_parity))
    if PR.get("score_tick_s"):
        score = {"score_tick_s_2080": PR["score_tick_s"], "device": PR.get("device"),
                 "score_gpu_h_per_panel": round(WP.panel_score_h(2 * dev_ticks, float(PR["score_tick_s"])), 3),
                 "note": "2080 Ti hours (information)"}
fc.update(dev_ticks=dev_ticks, panel_h=panel_h, panel_plan_complete=panel_h is not None,
          panel_cost_basis="render_only_load_once", shared_ref_start_s=0.0, gate_key=GK,
          panel_settings={"window_latents": a.window_latents, "swap_at": a.swap_at}, rollout_window_latents=RH["window_latents"],
          panel_base_h=panel_base_h, panel_h_total=panel_h,  # Astra t2 item 5: full precision, the SAME value as inputs.panel_h
          donor_plan=PLAN["donors"], donor_plan_ok=plan_ok, startup_s=round(startup, 1), startup_info=st_info,
          timing_train_drives=J.get("train_drives"), prod_train_drives=prod_train, roll_tick_s=round(roll_tick, 4), roll_start_s=round(load_s, 1),
          rehearsal=RHP, wall_basis=J["production_loop"].get("basis"), wall_detail={k: J["production_loop"].get(k) for k in ("full_run_mean", "last_two_blocks")},
          scoring=score, ledger_by_kind=kinds, evidence_sha=WP.evidence_sha(), ledger_path=os.path.normpath(a.ledger))
# Astra t2 item 8: finalise the allocation peak AFTER the rehearsal (the slurm sampler keeps running through it); a later CPU
# re-run of this script keeps the stored final value
_asp = os.environ.get("MRV_MEM_SAMPLE") or (J.get("memory") or {}).get("alloc_sampler_path")
if _asp and os.path.exists(_asp) and os.environ.get("SLURM_JOB_ID") == str(J.get("job")):
    _AS = json.load(open(_asp))
    J.setdefault("memory", {})["final"] = WP.memory_final(J.get("memory") or {}, _AS, os.path.getmtime(RHP), J.get("job"))
try:
    SP = WP.score_parity_ok(a.score_parity, WP.score_binding(a.a_metrics, a.a_roll))
except Exception as e:  # noqa: BLE001
    SP = (False, f"cannot check ({type(e).__name__}: {e})")
RT = WP.retime_rules(J, fc, CANON, SP, RH)
J["forecast_final"] = fc
J["retime_pass"] = RT
json.dump(J, open(f"{a.timing_dir}/timing.json", "w"), indent=1, default=str)
print("WAN_FORECAST (information)", json.dumps({k: v for k, v in fc.items() if k != "donor_plan"}, default=str))
for k, v in RT["rules"].items():
    print(f"RETIME {'PASS' if v['pass'] else 'FAIL'} {k} {json.dumps({x: y for x, y in v.items() if x != 'pass'}, default=str)}")
print("RETIME_PASS", "ALL PASS" if RT["all_pass"] else f"FAIL {RT['failing']}")
