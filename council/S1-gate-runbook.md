# S1 gate runbook — morning of 29 Nov (Fable 22:30 O1; builder draft, the lead runs every step)

On saxa, in `~/mini-reality-view`, after the lead has committed and deployed the 22:30 build. `PY=.venv/bin/python`.
Any edit to a bound file after step 2 voids that rehearsal record and its pins: start again at step 2.

## Fable 00:30 PLAN (2) builder round (one round; read this first)
- **Caps file** `council/S1-caps.md` (format: `council/S1-caps.example.md`; the builder did NOT create the real file). Absent -> the
  current caps (S1 total 7.5, replay hard cap 1.0, train budget 24). Present -> honoured only if signed `SIGNED: Astra <date>` AND its
  sha256 is pinned in `council/FREEZE-s1.md` on its own line `<sha256>  council/S1-caps.md` (`$PY scripts/wan_pin.py council/S1-caps.md --block`);
  otherwise every reader REFUSES (exit 2, unbilled): both S1 gate jobs (early `wan_s1_guards.py caps` + the budget stop), both
  forecasts, `wan_s1_submit.sh`. `$PY scripts/wan_s1_guards.py caps` prints the caps in force. Adding or changing the caps file voids
  no rehearsal record (it is pinned by itself, not bound by any job's pin loop). Revoking it = deleting its FREEZE line.
- **Time-left check** (Fable 00:30 (a)5): each billed gate job's last stop before the heartbeat compares its time LEFT at that moment
  (squeue `%L`, else end time - now) with `S1_TOTAL_CAP_H - ledger`, not the whole `--time` (which includes ~23 min of unbilled
  tests and the pad). Both forecasts now need `--time - the fastest unbilled phase (904 s)` <= cap - ledger (printed as
  `up to X h left at billing start`). Record: `runs/<job dir>/budget.json` (caps, time left, time limit, `venv_warm_jobs`).
- **`--time` in `slurm/wan_s1_submit.sh`**: default 12:00:00; refused (exit 2, nothing submitted) if unreadable, over the default
  partition's limit (sinfo) or over `S1_TRAIN_BUDGET_H - ledger` (caps file, default 24). E.g. `... slurm/wan_s1_submit.sh --time 20:00:00 --dry`.
- **Venv warmer** `slurm/venv_warm.sh` (outside every pin set; CPU on saxa, 2 CPUs, 16G, `logs2/%x-%j.out`): every 4 min a fresh
  process repeats `import torch, diffusers, peft` + the trainer's imports and re-reads the venv's .so / .py / .pyc; writes only
  `runs/venv_warm/<warmer job>.json`. Start it once the billed (or rehearsal) job is queued, before its first trainer process:
  `sbatch slurm/venv_warm.sh --until_job <job>` (stops when that job ends, or `--max_h`). The billed job's budget stop records the
  warmers running on saxa at billing start (`venv_warm_jobs`). Forecast rule (Fable (c)1): a start-up from a warmed run feeds a
  price only if the warmer's id is in that run's `budget.json`; otherwise the forecasts exclude it and list why. Never pass the
  probe's import-only seconds as `--start_s`.
- **Fork forecast** counts each launcher start from the leg's `== HH:MM:SS Dn` line (the job now prints `MRV_ALLOC_T0 <epoch>`):
  the trainer's own clock misses the launcher's torch import. A replay log without that line -> fork forecast exit 3.
- **Scoped line for option B** (built, **NOT pinned: Astra checks it herself**): `$PY scripts/wan_resume_adjudicate2.py --scope job1
  --replay_job <det job>` appends ONE `resume_test` PASS with `"scope": "job 1 only"` (G1 = the replay's own restore PASS, G4 = EXACT;
  G2 / G3 / G5 / G6 "not run") only if both hold and no resume PASS exists. The frozen trainer accepts it (job 1 starts);
  `wan_s1_submit.sh` reads it as job 1 ONLY: `--jobs 2` then needs a full G1-G6 (or plain) PASS + the countersign. The full mode
  still runs after a scoped line. Pin note: the stand-in pins s1gate MINUS `scripts/wan_resume_adjudicate2.py`.

## 0. Free forecast (CPU, login node)
`$PY scripts/wan_replay_forecast.py`
- Expect `REPLAY_FORECAST GO|NO-GO best/typical/worst ...` with `saves` measured (overfit 3757187 save points or `save_s`); a line `NOTE: ... FALLBACK` means saves came from checkpoint size (say so on the page). Exit 3 now prints `MISSING <part>: searched ...`.
- Pass rule: GO (typical <= REPLAY_CAP_H, worst <= S1_TOTAL_CAP_H - ledger, AND its --time - 904 s <= S1_TOTAL_CAP_H - ledger: the time-left rule). The
  printout's first line `REPLAY_FORECAST caps ...` names the caps in force (default or the signed file). NO-GO -> billed steps 4-6 wait for Astra's caps
  file (option B needs a total of at least 7.92 = 5.8195 + 2.0989 under the time-left rule: use 8.0 / 1.9, drilled 03:33; 7.8 refuses);
  steps 1-3 still run.
- Guard 23:30 W1 / Fable 23:30 blocker 2 (builder round 23:4x): the output starts `REPLAY_FORECAST priced_at <UTC> from N records` + one `record <path> mtime sha256` line each (quote the price with that moment); `--time` = worst billed + 1.15 x (CPU suite 1,022 s + pre-heartbeat checks 180 s) + 10 min, never capped (was 1:40). Archive the printout with the price.

## 1. Rehearsals — off-ledger, h200_1g, both may run at once
```
sbatch -w saxa --gres=gpu:h200_1g.18gb:1 --cpus-per-task=4 --mem=48G --time=1:30:00 -J wan-detdry -o logs2/%x-%j.out --export=ALL,REHEARSAL=1 slurm/wan_det_resume.sh
sbatch -w saxa --gres=gpu:h200_1g.18gb:1 --cpus-per-task=4 --mem=48G --time=1:00:00 -J wan-resdry -o logs2/%x-%j.out --export=ALL,REHEARSAL=1 slurm/wan_resume_control.sh
```
- Records: `runs/dryrun/<sha256 slurm/wan_det_resume.sh>.json` and `runs/dryrun/<sha256 slurm/wan_resume_control.sh>.json`.
- Both rehearsals now also print `S1_GUARDS_SELFTEST PASS` and `S1_GUARD budget ... ` for their own limit (report only, off-ledger); the S2 rehearsal's recovery run also drives a `:cf0` row.
- Pass rule (replay): `DRYRUN_RECORD ... ok`, rc 0; strict smoke rc 0 AND "strict smoke built Wan from the staged scratch folder" ok (new: `--wan=<stage>/wan`); restore PASS 0 from the staged folder, swapped copy 5, missing 3; copy check 0 / 6 / 3; comparator on an empty job INVALID; stage folder removed.
- Pass rule (control): record ok, rc 0; GPU class h200_1g; reuse check + refusal, restore PASS + staged-source check, MISMATCH / COULD_NOT_RUN, fork copy 0 / 6 / 3, verdict refusal.
- Memory on 1g: no trainer leg runs here. Expect <= ~6 GB of the 16 GB visible (strict smoke peaked 5.25 GB with checkpointing in 3757655; restores load one bf16 model). Above ~14 GB: stop and report, never move to a 3g slice unbilled.
- Either record FAIL -> fix, re-rehearse; nothing billed.

## 2. Neon pin
`$PY scripts/wan_pin.py --set s1gate --block` -> Neon verifies each file, the lead adds the block to `council/FREEZE-s1.md` (new section), commits, deploys.
- Pass rule: `$PY scripts/wan_pin.py --set s1gate` exits 0 (`PIN_SUMMARY 22 files: 22 pinned`: + scripts/wan_s1_guards.py, the two forecast tools, slurm/wan_s1_submit.sh) on the laptop AND on saxa. S2: `--set s2timing` (14 files; slurm/wan_s2_timing.sh now refuses unless all are pinned).

## 3. Billed replay (S1 ledger, h200_3g) — only on GO / a cap
```
M=$($PY -m mrv.wan_stage need --manifest data/wan_manifest_v1.json --no_dev)
sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=<forecast time_limit> -J wan-det -o logs2/%x-%j.out slurm/wan_det_resume.sh
sbatch -d afterany:<det job> --cpus-per-task=4 --mem=32G --time=0:30:00 -J wan-detcmp -o logs2/%x-%j.out slurm/py.sbatch scripts/wan_det_compare.py --job <det job>
```
- The job itself refuses unbilled (exit 2) if a caps file is present but unsigned / unpinned, or if its time LEFT when billing would start exceeds S1_TOTAL_CAP_H - ledger
  (`runs/wan_det_resume_<job>/budget.json`), and labels the replay INVALID (exit 3) if the restore did not build Wan from the staged folder.
- Warmer (optional, recommended by Fable (c)1): `sbatch slurm/venv_warm.sh --until_job <det job>` right after the sbatch above.
- Record: `runs/wan_det_resume_<job>/compare.json`. Pass rule: reading EXACT. NOT_REPEATABLE / RESTART_CHANGES / FAIL_RESTORE / INVALID -> stop, council.

## 4. Forks (S1 ledger, h200_3g)
`$PY scripts/wan_fork_forecast.py --replay_job <det job>` -> must be GO (exit 0); use its --time (billed forecast + 1.15 x (suite + checks) + 10 min; GO needs that --time - 904 s <= S1_TOTAL_CAP_H - ledger, the time left the job re-checks before its heartbeat). Warm starts are launcher starts from the replay log's `== HH:MM:SS` lines.
```
sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=<fork forecast> -J wan-resctl -o logs2/%x-%j.out --export=ALL,REUSE_JOB=3757463 slurm/wan_resume_control.sh
sbatch -d afterany:<ctl job> --cpus-per-task=4 --mem=32G --time=0:45:00 -J wan-resvd -o logs2/%x-%j.out slurm/py.sbatch scripts/wan_resume_control_verdict2.py --job <ctl job> --ab_job 3757463
```
- Records: `runs/wan_resume_control_<ctl job>/restore.json` (PASS, staged folder), `FORK_COPY F1..F4 ok` in the job log, verdict2 output. Plain PASS -> skip step 5.

## 5. Adjudicator (CPU)
Option B instead (Astra's ruling only; the mode is NOT pinned until she has checked it): `$PY scripts/wan_resume_adjudicate2.py --scope job1 --replay_job <det job>`
-> `RESUME_ADJUDICATE SCOPED_PASS appended: job 1 only`, then step 7 with `--jobs 1` only (the submit refuses `--jobs 2` on this line).
`$PY scripts/wan_resume_adjudicate2.py --control_job <ctl job> --ab_job 3757463 --replay_job <det job>`
- Pass rule: exit 0, `ADJUDICATED_PASS appended (astra_countersign pending)`, one new line in `runs/wan_gates/gates.jsonl`.
- `INVALID_CAUSE` lines come first on any INVALID. An `INCIDENT` (A1's step-8 file changed on disk) -> stop: do not regenerate `runs/wan_resume_control_3757463/step8.sha256`; forks copied from the changed file are void.

## 6. Countersign
Astra writes `council/astra-countersign-resume.md`, last line exactly `COUNTERSIGNED (resume adjudication): yes`; Neon pins its sha in FREEZE. Needed only for `--jobs 2` (the restart); job 1 starts on step 5.

## 7. Production (branch resume-r2-production, 6c31c06)
After step 5 only (the merge changes `scripts/wan_tests.py`, which voids the step-1 records): `git merge resume-r2-production`, re-run the CPU tests (`slurm/wan_cpu_tests.sh`), tell the owner the one plain line (resume-r2 (iv)), then
`MICRO=1 GRAD_CKPT=0 slurm/wan_s1_submit.sh [--time <h:mm:ss>] --dry` -> check the lines (`S1_CAPS`, `S1_GUARD submit ok`, `S1_GUARD scope ok`) -> the same without --dry (one train job, --no-requeue, stage audit). `--jobs 2` only after step 6 AND a full (unscoped) resume PASS.
