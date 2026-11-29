# S1 caps file: format (EXAMPLE ONLY: this file is never read; the real file is `council/S1-caps.md`)

Fable 00:30 (a)4: the S1 caps are read from ONE signed council file, so a raise needs no edit to a pinned, record-bound script.
Read by `scripts/wan_s1_guards.py load_caps`, which both billed S1 gate jobs (budget stop + an early `caps` check), the replay and
fork forecasts, and `slurm/wan_s1_submit.sh --time` use.

## Rules
- **Absent** `council/S1-caps.md` -> the current caps: `S1_TOTAL_CAP_H 7.5`, `REPLAY_CAP_H 1.0`, `S1_TRAIN_BUDGET_H 24`.
- **Present** -> honoured ONLY if all of these hold; otherwise every reader REFUSES (exit 2, unbilled, nothing priced or submitted),
  never silently the defaults:
  - a regular file (not a symlink);
  - its full sha256 is pinned in `council/FREEZE-s1.md` on a line of its own, exactly `<sha256>  council/S1-caps.md`
    (revoking = deleting that line; a struck-through or `.old` line does not count). `python scripts/wan_pin.py council/S1-caps.md --block`
    prints the line;
  - a `SIGNED: Astra <date>` line (every `SIGNED:` line must be Astra's);
  - `S1_TOTAL_CAP_H` and `REPLAY_CAP_H` present, each once, positive and finite; `S1_TRAIN_BUDGET_H` optional (default 24);
  - `REPLAY_CAP_H <= S1_TOTAL_CAP_H <= S1_TRAIN_BUDGET_H <= 24` (the frozen trainer's `--budget_hours` limit);
  - no other `KEY: value` line in capitals (a typo such as `S1_TOTAL_CAP: 9` is refused, never ignored). Free prose is fine.
- Any edit after the pin changes the sha -> refused until re-pinned.

## What each cap does
- `S1_TOTAL_CAP_H`: the S1 ledger total the gate work may reach. Each billed gate job refuses unbilled when its time LEFT at
  billing start (squeue `%L`) exceeds `S1_TOTAL_CAP_H - ledger`; both forecasts need worst <= that and the time left at
  billing start (time limit - the fastest unbilled phase) <= that.
- `REPLAY_CAP_H`: Astra's hard cap on the replay's TYPICAL billed price (`scripts/wan_replay_forecast.py`); recorded in the
  replay job's `budget.json`, not a stop inside the job.
- `S1_TRAIN_BUDGET_H`: the production train job's `--time` must be <= `S1_TRAIN_BUDGET_H - ledger` (`slurm/wan_s1_submit.sh`).

## Example (option B as drilled 29 Nov 03:33: exact minimum total 7.92 = ledger 5.8195 + 2.0989 h left at billing start; 7.8 would
## make the replay refuse itself. Fable 04:30 advises 8.2 (the replay can then never refuse itself); 8.0 / 1.9 was also drilled.
## Refused: any other `KEY:` line in capitals (e.g. `OPTION: B`) and a comment after a number. The 7.8 below is kept only because a
## pinned test parses this block: DO NOT COPY IT (7.8 refuses). The real file signed by the owner on 29 Nov uses 8.2 / 1.9)
```
S1_TOTAL_CAP_H: 7.8
REPLAY_CAP_H: 1.9
SIGNED: Astra 2026-11-29 07:55 UTC
```
