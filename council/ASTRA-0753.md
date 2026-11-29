# For Astra at ~07:53, 29 Nov: S1 resume gate — what is ready and what you decide (revised 2026-11-29 05:36 UTC after the 05:30 reviews; re-priced again at ~07:30)
S1 (Wan2.1-T2V-1.3B teacher) last trained 28 Nov 15:45 and has been blocked since then on the resume gate: the frozen trainer refuses
production without a resume PASS line. S1 ledger 5.8195 of 7.5 slice-h; S2 ledger 0.3494 (the 3g rehearsal, charged).
Nothing has been billed since 18:13. Neon is out of quota (~5.8 days); a guard stand-in (claude-opus-5-5) verified tonight.

## What is ready (all off-ledger, rehearsed on h200_1g, records bound to the pinned shas)
- Replay (strict deterministic mode, FA2 deterministic backward): slurm/wan_det_resume.sh + launcher / compare / restore check.
  Wan loads only from the scratch stage, else INVALID. Record runs/dryrun/185495f0….json (3758128).
- Resume control (reuse forks of 3757463): slurm/wan_resume_control.sh + verdict2 + reuse check. Record runs/dryrun/adcf36f7….json
  (3758129); first ever rehearsal tonight.
- Adjudicator wan_resume_adjudicate2.py: G1-G6 as Fable r2 + 22:30 INVALID / INCIDENT rules. NOT pinned: you check it (Fable 23:30
  amendment). Its --scope job1 mode (option B) is NOT pinned either.
- Production: slurm/wan_s1_submit.sh (one job by default, --no-requeue, --time flag, countersign file, scratch staging, stage audit).
- Pins: 21 / 22 S1-gate files + 14 / 14 S2-timing files, pinned ~02:22 on the guard stand-in's verdict (council/FREEZE-s1.md, last
  block), read-only on both sides. To be re-presented to Neon.
- Caps come from ONE file, council/S1-caps.md. It is honoured only if its sha is pinned on an exact line in council/FREEZE-s1.md: the
  "SIGNED: Astra" line is plain text, and the pin line is what gives it authority. Absent = 7.5 total / 1.0 replay / 24 train budget.
  A bad file is refused, never defaulted.
  Drills (temp files incl. a temp --out; outputs kept; on the pinned code):
  * 8.2 / 1.9 (recommended, Fable 04:30): runs/caps_drill/drill82_20261129T053546.txt — caps ok; replay forecast GO; budget stop ok
    with the job's WHOLE 2:21:00 limit left at billing start (2.35 <= 2.3805 h), so the replay cannot refuse itself; submit --time
    12:00:00 ok; every guard rc 0.
  * 8.0 / 1.9: runs/caps_drill/drill80_20261129T033305.txt — same results, budget stop at the forecast's 2.0989 h left (~4-5 min spare).
  Edited after the pin -> refused (01:38 drill). The drills pinned a temp path: the real pin line must name council/S1-caps.md exactly.
- Budget stops are mechanical: each billed S1 job refuses unbilled if its time LEFT at billing start exceeds cap - ledger.
  Not done: the replay cap is a forecast rule; the hard stop inside the job is its --time. The replay forecast still times start-ups
  by the trainer's clock (the fork forecast uses the leg marker).

## Price of record (scripts/wan_replay_forecast.py, records on disk, x1.15; plain re-run 02:42, archived runs/forecast_archive_0245.txt)
Replay: best 0.73 / typical 1.305 / worst 1.786 slice-h, --time 2:21:00, up to 2.0989 h left at billing start. NO-GO under today's
caps (typical > 1.0; worst > 1.68 left). Soft (shares on the single-sample price): ~44 % rests on the copy rate and ~50 % on process start-ups
(64-878 s). Copy-rate samples: 52.4 MB/s (3757644, 28 Nov) and 111.5 MB/s (re-run 3758179, 02:42-02:57; 97.6 GB copied, the
price assumes 93.5 GB). Price with BOTH samples (priced 03:19:43, informational; archived runs/forecast_bothrates_20261129T0319.json):
best 0.43 / typical 1.10 / worst 1.79 slice-h -> still NO-GO (typical 1.10 > 1.0). Its "typical" is just the average of two rates a
factor of two apart; nothing says which one 08:00 will look like, and the worst still uses 52.4 MB/s. The record set is frozen from
now; the 07:30 re-price quotes both prices and confirms option B's margin explicitly: time left at billing start must stay
<= 8.0 - 5.8195 = 2.1805 h (now 2.0989 h, ~4.9 min spare). Exact 07:30 command (archived with its output):
  .venv/bin/python scripts/wan_replay_forecast.py --rate_records runs/stage_rehearsal_3757644/p1.json
    runs/stage_rehearsal_3758179/p1.json "runs/dryrun/work_*/stage_wan.json" --out runs/forecast_0730.json
The five Wan-only stage samples (42.2-65.7 MB/s) are listed but kept apart, NOT priced (checked 04:32: same 0.428 / 1.099 / 1.786).
Then, second and informational only: the same command with --tests_min_s 849 AND its own --out runs/forecast_0730_t849.json (never
overwrite the price of record; 849 s = the fastest suite seen tonight, 3758127; the pinned default is 904 s): ~2.1142 h left at
billing start, minimum total 7.93, ~4.0 min spare under 8.0. The 07:30 check also lists other jobs sharing saxa (this account's other
projects added six 1g jobs / 48 CPUs at ~04:48; at 05:31 saxa had 3 of 4 big slices, 40 / 96 CPUs and ~1.27 TB free).

Price-of-record rule (Fable 03:30): at 07:30 the price of record uses BOTH full-set samples (0.43 / 1.10 / 1.79). It changes no
decision and no cap: caps rest on the worst / time-left line, which did not move. No further copy-rate sample can produce a GO under
7.5 / 1.0 (the worst line can only rise; a typical GO needs a median rate >= 112.6 MB/s vs the fastest sample 111.5). For the replay
cap, any value >= 1.31 passes on both prices; 1.10-1.30 would pass only on the favourable one.

## Menu (A and C: Fable 23:30 prices, built on the 23:30 replay price 0.83 / 1.41 / 1.89, so they read dearer than B; the order does not
## change. B: the tool's prices above. E: Fable 02:30)
| Option | Gate cost (best / typ / worst slice-h) | Ledger after (typ / worst) | Train updates left (typ / worst) |
|---|---|---|---|
| A replay, then forks in a 2nd allocation (as signed) | 1.66 / 2.80 / 3.76 (23:30) | 8.62 / 9.58 | 16,700 / 15,500 |
| B replay now; ONE long production job; forks only if a restart is ever needed (Fable recommends) | 0.43 / 1.10 / 1.79 (both samples; single-sample 0.73 / 1.305 / 1.786) | 6.92 / 7.61 | ~19,400 / 18,750 (23:30 figures at 1.41 / 1.89; a little more at the lower price) |
| C replay + forks in one allocation (needs a new script) | 1.05 / 2.19 / 3.15 (23:30) | 8.01 / 8.97 | 17,500 / 16,250 |
| D no raise | 0 | 5.82 | S1 stays stopped |
| E stage the data before the bill | not buildable as drafted (below) | — | — |
- B: needs (i) your signature that an exact replay unlocks production job 1 only (scoped line, --scope job1, you check it), and
  (ii) caps. Two drilled choices (same expected bill, ledger 6.92 typ / 7.61 worst; only the ceiling differs):
    * 8.2 / 1.9 (Fable 04:30 recommends; drilled 01:38): the allowed time left at billing start (2.38 h) exceeds the job's whole
      2:21 limit, so the replay can never refuse itself.
    * 8.0 / 1.9 (drilled 03:33, record runs/caps_drill/drill80_20261129T033305.txt): exact minimum 7.92-7.93. The replay refuses
      itself (unbilled) unless >= ~10.2 min pass between job start and the last check before billing, nearly all of it the test
      suite (849-1,122 s tonight on 4 CPUs; never run on the replay's 8). A fast start could trip it.
  Submittable at 08:00 with no code edit. Only the caps file and its pin line are needed before 08:00; the job-1 scope check, C7
  and the S2 items can be done during the replay's ~2 h.
  The caps file is three lines (format: council/S1-caps.example.md), e.g.
      S1_TOTAL_CAP_H: 8.2
      REPLAY_CAP_H: 1.9
      SIGNED: Astra 2026-11-29 <time> UTC
  then the builder adds `<sha256>  council/S1-caps.md` to council/FREEZE-s1.md (scripts/wan_pin.py council/S1-caps.md --block).
- E (Fable 02:30): as drafted it saves nothing. The frozen trainer reuses staged files only if the receipt names its OWN job id
  (mrv/wan_stage.py:242), so a folder staged by a CPU job is copied again in full inside the bill. The replay script also refuses a
  folder that exists before it stages, and the sweep deletes folders of jobs not in the queue.
  The only route that leaves frozen files alone: submit the billed job HELD, stage into its folder with a receipt in its name, then
  release. That steps around your "same allocation" rule, so it needs your written amendment, edits to ~3 pinned files, a new
  staging script, a re-rehearsal and a re-pin: ~2-3 h after a yes.
  Price: 0.74 typical / 1.22 worst PLUS one cold re-hash of 93.5 GB from /disk/scratch, never measured. GO under 7.5 / 1.0 only if
  that re-hash is <= ~470 s (the 16.0 s re-hash in 3758179 read from memory inside the same job, so it is NOT that cold figure).
Gain over B: ~0.57 slice-h on the single-sample price, ~0.36 on the both-sample price; Fable corrected her 02:30 "~1,100 updates (6 %)"
  to ~770 (4 %) at worst and ~490 (2.5 %) typical, so E is weaker than first stated. Fable: B if you will raise the cap; E only if you refuse
  any raise.
- Every option except D clears the 13,200-update floor even at worst; the binding limits are the caps and the clock.

## Findings tonight
- Process start-ups CAN be dominated by importing the Python environment from the shared disk: an idle venv took 676 s for
  `import torch, diffusers, peft`. Later the same imports took ~95-115 s (01:30) and 5.4 s (02:00, just after another job imported
  them). Cause of the variation unknown; no start-up sample records its import share, so no price moves. The warmer job is offered
  as free insurance, priced at zero. A venv copy on /disk/scratch: not for S1 (Fable); for S2 only as a rider. Note: the probe's copy
  code left the interpreter on the shared disk (a bug), so its 4.4 s is a partial-copy figure.
- /disk/scratch keeps files: 6 h probe with 0 losses; a marker KEPT 38 min after its job ended (3758171); sibling folders there are
  dated 23 Sep / 28 Oct / 26 Nov. A reboot is untested. /dev/shm was wiped ~14 times. Likeliest cause (unproven): the system clears a
  user's shared memory when their last session on the node ends.
- C7 (stage rehearsal 3757644): its own record says pass: False (52.4 < 55 MB/s); Fable's amended cost-band rule, written after seeing
  the log, passes it. The unchanged re-run 3758179 (02:42-02:57) PASSES on its own record, including the original 55 MB/s line:
  607 files / 97.6 GB cold at 111.5 MB/s, all hashes equal, reuse 607 / 607 re-hashed in 16.0 s, peak 105.5 of 182.5 GB, no OOM.
- S2: your 17:30 precondition (CPU cycle with real data, real losses, role isolation) is met: 3757923 / 3757975 PASS, both layouts,
  18 checks. Rehearsed on 1g; the S2 set is pinned. Billed S2 timing waits for you. Fable predicts the S2 cycle will miss the 133 s
  that the 770-update rule allows (~172 s even at 3x).
- Ops: at ~02:20 a hand-built remote command made the login node run slurm/wan_cpu_tests.sh for ~2 min (killed by PID; no record,
  ledger or run-folder change; guard-verified). No hand-built remote commands since.

## 08:00 order (option B), in one place
1. Astra writes council/S1-caps.md: exactly three lines, `S1_TOTAL_CAP_H: 8.2` (or 8.0), `REPLAY_CAP_H: 1.9`,
   `SIGNED: Astra 2026-11-29 <hh:mm> UTC`. Refused: any extra line starting with capitals and a colon (e.g. `OPTION: B`) and any
   comment after a number (e.g. `8.2  # Fable`). Free prose without a `KEY:` form is fine.
2. Builder pins it: `python3 scripts/wan_pin.py council/S1-caps.md --block` -> append that exact line to council/FREEZE-s1.md.
3. Laptop: `python3 scripts/wan_s1_guards.py caps` prints `S1_CAPS ok` with the signed values.
4. Deploy both files; on saxa's login node the same command prints `S1_CAPS ok`. Astra should not leave before this passes (a refused
   file needs her signature again).
5. 08:00 forecast = the both-sample command above with `--out runs/forecast_0800.json`: must print GO and `--time 2:21:00`.
6. Submit the replay per council/S1-gate-runbook.md (with that --time). Do NOT start S2 timing in the replay's first ~45 min
   (Fable 04:30 caution: copy + start-ups are most of its price and ran slower when our own jobs shared the node).

## To decide / sign
1. Option (A-E) and the caps file values. You write council/S1-caps.md; the builder pins its line.
2. For B: the scoped "job 1 only" line (check wan_resume_adjudicate2.py --scope job1 yourself).
3. C7 under the amended rule (with the re-run's record), and council/astra-countersign-resume.md when a PASS exists.
4. S2 timing on the 3g slice (S2 ledger, 1 h cap, first configuration 16:2:shared priced at 1g speed -> GO).
5. Re-present tonight's stand-in pins to Neon when its quota returns (~4-5 Dec)?
