"""S2 long-run forecast from the full-cycle timing records (scripts/wan_s2_step_timing.py, slurm/wan_s2_timing.sh). CPU, read-only.
NEW file. For each effective batch (8 and 16) and each role layout that ran (shared trunk / separate copies, not OOM):
  updates in the long run = the largest N with cost(N) <= --hours (30 h, Fable's Q7 long-run share) - --overhead_h, where
    cost(N) = min(N, 250) x cycle(lead-in 0) + max(0, N - 250) x cycle(lead-in 2)   (council 16:39 Q4: from generator update 250
    0-4 gradient-free own planes, uniform, mean 2); without a lead-in-2 record for that batch / layout the lead-in-0 cycle is used
    for every update and the record says "lead-in NOT priced"
  required = max(the batch's update floor, ceil(240,000 counted ticks / (batch x ticks per window)))
    floors (council): batch 8 >= 1,500 generator updates (Astra 16:30 Q5); batch 16 >= 770 (Fable 16:39 Q5); both >= 240,000 counted
    gradient-bearing ticks; ticks per window 19.55 (15 % true starts at 17 ticks, 85 % mid-stream at 20; --ticks_per_window)
  PASS if updates >= required. Also printed: the cycle each layout needs to meet its floor in the budget.
  python scripts/wan_s2_forecast.py --b8 runs/wan_s2_timing_<job>/b8.json --b16 runs/wan_s2_timing_<job>/b16.json \
         [--b16_lead2 runs/wan_s2_timing_<job>/b16_lead2.json] [--out runs/wan_s2_timing_<job>/forecast.json]
Exit 0 = at least one batch passes in at least one layout; 1 = none; 3 = no usable timing record.
"""
import argparse, json, math, os, sys

FLOORS = {8: 1500, 16: 770}
TICK_FLOOR = 240000
TICKS_PER_WINDOW = 19.55
LEAD_FROM = 250


def cycles(rec):
    """{layout: seconds per generator update} for layouts that ran (not OOM)"""
    out = {}
    for m, v in (rec.get("modes") or {}).items():
        c = (v.get("per_generator_update") or {}).get("cycle_s")
        if isinstance(c, (int, float)) and c > 0 and "oom" not in v:
            out[m] = float(c)
    return out


def max_updates(budget_s, c0, c2=None, lead_from=LEAD_FROM):
    c2 = c0 if c2 is None else c2
    if budget_s <= 0:
        return 0
    if budget_s <= lead_from * c0:
        return int(budget_s // c0)
    return int(lead_from + (budget_s - lead_from * c0) // c2)


def required(batch, ticks_per_window=TICKS_PER_WINDOW):
    return max(FLOORS.get(batch, 0), math.ceil(TICK_FLOOR / (batch * ticks_per_window)))


def forecast(recs, hours=30.0, overhead_h=0.0, ticks_per_window=TICKS_PER_WINDOW):
    """recs: {batch: {"lead0": timing record, "lead2": timing record or None}}"""
    budget = (hours - overhead_h) * 3600
    out = {}
    for b, r in sorted(recs.items()):
        c0s = cycles(r["lead0"]) if r.get("lead0") else {}
        c2s = cycles(r["lead2"]) if r.get("lead2") else {}
        if r.get("lead0") and int(r["lead0"].get("global_batch", b)) != b:
            out[b] = {"error": f"record is for batch {r['lead0'].get('global_batch')}, not {b}"}; continue
        need = required(b, ticks_per_window)
        lay = {}
        for m, c0 in c0s.items():
            c2 = c2s.get(m)
            n = max_updates(budget, c0, c2)
            lay[m] = {"cycle_lead0_s": c0, "cycle_lead2_s": c2, "lead_in_priced": c2 is not None, "updates": n, "required": need,
                      "counted_ticks": round(n * b * ticks_per_window), "pass": n >= need,
                      "cycle_needed_s": round(budget / need, 2) if c2 is None else None}
        out[b] = {"layouts": lay, "required": need, "floor_updates": FLOORS.get(b), "tick_floor": TICK_FLOOR,
                  "pass_any_layout": any(v["pass"] for v in lay.values())} if lay else {"error": "no layout ran (missing record or OOM)"}
    return {"hours": hours, "overhead_h": overhead_h, "ticks_per_window": ticks_per_window, "lead_from_update": LEAD_FROM, "batches": out}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--b8", default=""); p.add_argument("--b16", default="")
    p.add_argument("--b8_lead2", default=""); p.add_argument("--b16_lead2", default="")
    p.add_argument("--hours", type=float, default=30.0); p.add_argument("--overhead_h", type=float, default=0.0)
    p.add_argument("--ticks_per_window", type=float, default=TICKS_PER_WINDOW); p.add_argument("--out", default="")
    a = p.parse_args(argv)
    ld = lambda f: json.load(open(f)) if f and os.path.exists(f) else None
    recs = {b: {"lead0": ld(f0), "lead2": ld(f2)} for b, f0, f2 in ((8, a.b8, a.b8_lead2), (16, a.b16, a.b16_lead2)) if ld(f0)}
    if not recs:
        print("WAN_S2_FORECAST no usable timing record"); return 3
    rec = forecast(recs, a.hours, a.overhead_h, a.ticks_per_window)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(rec, open(a.out, "w"), indent=1)
    for b, v in rec["batches"].items():
        if "error" in v:
            print(f"WAN_S2_FORECAST batch {b}: {v['error']}"); continue
        for m, x in v["layouts"].items():
            print(f"WAN_S2_FORECAST batch {b} {m}: {x['updates']} generator updates in {a.hours - a.overhead_h:g} h (cycle {x['cycle_lead0_s']} s"
                  f"{'' if x['lead_in_priced'] else ', lead-in NOT priced'}), {x['counted_ticks']} ticks; need {x['required']} -> {'PASS' if x['pass'] else 'MISS'}")
    ok = any(v.get("pass_any_layout") for v in rec["batches"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
