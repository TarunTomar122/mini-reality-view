# S1 gate runbook — morning of 29 Nov (Fable 22:30 O1; builder draft, the lead runs every step)

On saxa, in `~/mini-reality-view`, after the lead has committed and deployed the 22:30 build. `PY=.venv/bin/python`.
Any edit to a bound file after step 2 voids that rehearsal record and its pins: start again at step 2.

No compute plan (owner, 29 Nov): the cluster is free; stages run until their quality checks say they are done.
There is no caps file, budget, ledger stop, time-left check or GO / NO-GO forecast any more (council/S1-caps*.md, scripts/wan_replay_forecast.py and scripts/wan_fork_forecast.py were deleted). Only the real cluster limits apply: the Slurm --time (max 2 days on the partition), the orderly USR1 stop before it, and the 16-job cap.

## Fable 00:30 PLAN (2) builder round (one round; read this first)
- **Scoped line for option B** (built, **NOT pinned: Astra checks it herself**): `$PY scripts/wan_resume_adjudicate2.py --scope job1
  --replay_job <det job>` appends ONE `resume_test` PASS with `"scope": "job 1 only"` (G1 = the replay's own restore PASS, G4 = EXACT;
  G2 / G3 / G5 / G6 "not run") only if both hold and no resume PASS exists. The frozen trainer accepts it (job 1 starts);
  `wan_s1_submit.sh` reads it as job 1 ONLY: `--jobs 2` then needs a full G1-G6 (or plain) PASS + the countersign. The full mode
  still runs after a scoped line. Pin note: the stand-in pins s1gate MINUS `scripts/wan_resume_adjudicate2.py`.

## 1. Rehearsals — off-ledger, h200_1g, both may run at once
```
sbatch -w saxa --gres=gpu:h200_1g.18gb:1 --cpus-per-task=4 --mem=48G --time=1:30:00 -J wan-detdry -o logs2/%x-%j.out --export=ALL,REHEARSAL=1 slurm/wan_det_resume.sh
sbatch -w saxa --gres=gpu:h200_1g.18gb:1 --cpus-per-task=4 --mem=48G --time=1:00:00 -J wan-resdry -o logs2/%x-%j.out --export=ALL,REHEARSAL=1 slurm/wan_resume_control.sh
```
- Records: `runs/dryrun/<sha256 slurm/wan_det_resume.sh>.json` and `runs/dryrun/<sha256 slurm/wan_resume_control.sh>.json`.
- Both rehearsals now also print `S1_GUARDS_SELFTEST PASS`; the S2 rehearsal's recovery run also drives a `:cf0` row.
- Pass rule (replay): `DRYRUN_RECORD ... ok`, rc 0; strict smoke rc 0 AND "strict smoke built Wan from the staged scratch folder" ok (new: `--wan=<stage>/wan`); restore PASS 0 from the staged folder, swapped copy 5, missing 3; copy check 0 / 6 / 3; comparator on an empty job INVALID; stage folder removed.
- Pass rule (control): record ok, rc 0; GPU class h200_1g; reuse check + refusal, restore PASS + staged-source check, MISMATCH / COULD_NOT_RUN, fork copy 0 / 6 / 3, verdict refusal.
- Memory on 1g: no trainer leg runs here. Expect <= ~6 GB of the 16 GB visible (strict smoke peaked 5.25 GB with checkpointing in 3757655; restores load one bf16 model). Above ~14 GB: stop and report, never move to a 3g slice unbilled.
- Either record FAIL -> fix, re-rehearse; nothing billed.

## 2. Neon pin
`$PY scripts/wan_pin.py --set s1gate --block` -> Neon verifies each file, the lead adds the block to `council/FREEZE-s1.md` (new section), commits, deploys.
- Pass rule: `$PY scripts/wan_pin.py --set s1gate` exits 0 (+ scripts/wan_s1_guards.py and slurm/wan_s1_submit.sh; the two forecast tools are deleted) on the laptop AND on saxa. S2: `--set s2timing` (13 files; slurm/wan_s2_timing.sh now refuses unless all are pinned).

## 3. Replay (h200_3g)
```
M=$($PY -m mrv.wan_stage need --manifest data/wan_manifest_v1.json --no_dev)
sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=<any limit within the partition> -J wan-det -o logs2/%x-%j.out slurm/wan_det_resume.sh
sbatch -d afterany:<det job> --cpus-per-task=4 --mem=32G --time=0:30:00 -J wan-detcmp -o logs2/%x-%j.out slurm/py.sbatch scripts/wan_det_compare.py --job <det job>
```
- The job labels the replay INVALID (exit 3) if the restore did not build Wan from the staged folder.
- Record: `runs/wan_det_resume_<job>/compare.json`. Pass rule: reading EXACT. NOT_REPEATABLE / RESTART_CHANGES / FAIL_RESTORE / INVALID -> stop, council.

## 4. Forks (h200_3g)
```
sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=<any limit within the partition> -J wan-resctl -o logs2/%x-%j.out --export=ALL,REUSE_JOB=3757463 slurm/wan_resume_control.sh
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

## 7. Production (resume-r2-production is ALREADY merged into main: 93238a9, 28 Nov 23:4x; no merge step)
After step 5 only: tell the owner the one plain line (resume-r2 (iv)), then
`MICRO=1 GRAD_CKPT=0 slurm/wan_s1_submit.sh [--time <h:mm:ss>] --dry` -> check the lines (`S1_GUARD submit ok`, `S1_GUARD scope ok`) -> the same without --dry (one train job, --no-requeue, stage audit). `--jobs 2` only after step 6 AND a full (unscoped) resume PASS.
Continuation of the running production run (e.g. after 3758236 stops at its old 24 h budget stop): `MICRO=1 GRAD_CKPT=0
slurm/wan_s1_submit.sh --continue [--time <up to 2-00:00:00>]` -> the train job gets CONTINUE=1, the trainer `--continue_run`
resumes `runs/wan_s1/ckpt.pt` under the run's own gate key (owner waiver; no new gate tests) and stops only at --steps 40000 or the
orderly USR1 stop before --time.
