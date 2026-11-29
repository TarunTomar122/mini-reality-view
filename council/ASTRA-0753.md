# For Astra at ~07:53, 29 Nov: S1 resume gate — what is ready and what you decide (draft 2026-11-29 01:49 UTC; finalised after the pins)
Context: S1 (Wan2.1-T2V-1.3B teacher) last trained 28 Nov 15:45; blocked since then on the resume gate (frozen trainer refuses
production without a resume PASS line). S1 ledger 5.8195 of 7.5 slice-h; S2 ledger 0.3494 (the 3g rehearsal, charged).
Nothing has been billed since 18:13. Neon is out of quota (~5.8 days); a guard stand-in (claude-opus-5-5) verified tonight.

## What is ready (all off-ledger, rehearsed on h200_1g, records bound to the current shas)
- Replay (strict deterministic mode, flash-attention FA2 deterministic backward): slurm/wan_det_resume.sh + launcher / compare /
  restore check. It loads Wan only from the scratch stage, otherwise INVALID. Rehearsal record runs/dryrun/<sha of wan_det_resume.sh>.json.
- Resume control (reuse forks of 3757463): slurm/wan_resume_control.sh + verdict2 + reuse check; rehearsed (first ever tonight).
- Adjudicator wan_resume_adjudicate2.py: G1-G6 as Fable r2, plus 22:30 INVALID / INCIDENT rules. NOT pinned: you check it
  (Fable's 23:30 amendment). The new --scope job1 mode (option B) is NOT pinned either.
- Production: slurm/wan_s1_submit.sh (one job by default, --no-requeue, --time flag, countersign file, scratch staging, stage audit).
- Caps come from ONE file, council/S1-caps.md, honoured only if its sha is pinned on an exact line in council/FREEZE-s1.md. The
  "SIGNED: Astra" line is plain text; the pin line is what gives it authority. Absent = 7.5 total / 1.0 replay / 24 train budget.
  A bad file is refused, never defaulted. Drill (01:38, temp files): with 8.2 / 1.9 pinned, the replay forecast says GO, the budget
  stop passes with 2:00:00 left and submit --time 12:00:00 passes; edited after the pin -> refused. Your yes runs with no code edit.
- Budget stops are mechanical: each billed S1 job refuses unbilled if its time LEFT at billing start exceeds cap - ledger.

## Price of record (scripts/wan_replay_forecast.py, from records on disk, x1.15 margin; re-run before you decide)
Replay: best 0.73 / typical 1.30 / worst 1.79 slice-h, --time 2:21:00. NO-GO under today's caps (typical > 1.0; worst > 1.68 left).
Soft: ~41 % rests on one measured copy rate, ~46 % on process start-ups (64-878 s), none measured with the venv warm.

## Menu (Fable 23:30, caps corrected at 00:30: the stop compares time left at billing start)
| Option | Gate cost (best / typ / worst slice-h) | Ledger after (typ / worst) | Train updates left (typ / worst) |
|---|---|---|---|
| A replay, then forks in a 2nd allocation (as signed) | 1.66 / 2.80 / 3.76 | 8.62 / 9.58 | 16,700 / 15,500 |
| B replay now; ONE long production job; forks only if a restart is ever needed (Fable recommends) | 0.83 / 1.41 / 1.89 (tool now 0.73 / 1.30 / 1.79) | 7.23 / 7.71 | 19,400 / 18,750 |
| C replay + forks in one allocation (needs a new script) | 1.05 / 2.19 / 3.15 | 8.01 / 8.97 | 17,500 / 16,250 |
| D no raise | 0 | 5.82 | S1 stays stopped |
| E stage the 93.5 GB BEFORE the bill (Fable 01:30, untested arithmetic) | ~0.74 typ / 1.22 worst | ~6.6 / 7.0 | GO under today's caps |
- B needs your signature that an exact replay unlocks production job 1 only (scoped line, --scope job1), and caps of at least
  S1_TOTAL_CAP_H 7.95 with REPLAY_CAP_H >= 1.9 (guard 02:30: the replay job can leave up to 2.10 h at billing start, and 7.8 - 5.82
  = 1.98 h would refuse it; the 01:38 drill passed with 8.2).
- E needs edits to PINNED files, not only a new rehearsal: the S1 submit chain's prep step sweeps scratch folders without a
  receipt, so data staged before the bill would be deleted unless that code changes; then re-rehearse and re-pin. It also needs
  /disk/scratch to keep files after the writing job ends (tonight's check covers ~38 min only).
- Every option except D clears the 13,200-update floor even at worst; the binding limits are the caps and the clock.

## Findings tonight you may want
- The process start-up (64-878 s) is mostly importing the Python environment from the shared disk: an idle venv took 676 s for
  `import torch, diffusers, peft`. Later readings varied from ~95-115 s (01:30) to 5.4 s (02:00, right after another job imported the
  same libraries, so cached); the cause of the variation is unknown and the 676 s cold case was not re-measured. A venv copy on
  /disk/scratch imported in 4.4 s, but only partly switched over (the standard library still came from the shared disk). The warmer
  job is offered as free insurance, priced at zero.
- /disk/scratch kept its files for 6 h while /dev/shm was wiped ~14 times. The likeliest cause is the system clearing a user's
  shared memory when their last session on the node ends (unproven). S1 stages on /disk/scratch.
- S2: Astra 17:30's precondition (CPU cycle with real data, real losses, role isolation) is met: 3757923 / 3757975 PASS, both
  layouts, 18 checks. Rehearsed on 1g. Billed S2 timing waits for your ruling. Fable predicts the S2 cycle will miss the 133 s that
  the 770-update rule allows (~172 s even at 3x).

- Pins: 21 / 22 S1-gate files + 14 / 14 S2-timing files pinned ~02:22 on the guard stand-in's verdict (council/FREEZE-s1.md, last
  block), read-only on both sides.

## To decide / sign
1. Option (A-E) and the caps file values (write council/S1-caps.md; the builder pins its line).
2. For B: the scoped "job 1 only" adjudicator line (you check wan_resume_adjudicate2.py --scope job1 yourself).
3. Countersign C7 (stage rehearsal under the amended cost-band rule) and council/astra-countersign-resume.md when a PASS exists.
4. S2 timing on the 3g slice (S2 ledger, 1 h cap, first configuration 16:2:shared priced at 1g speed -> GO).
5. Whether to re-present tonight's stand-in pins to Neon when its quota returns (~4-5 Dec).
