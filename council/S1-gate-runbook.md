# S1 gate runbook — morning of 29 Nov (Fable 22:30 O1; builder draft, the lead runs every step)

On saxa, in `~/mini-reality-view`, after the lead has committed and deployed the 22:30 build. `PY=.venv/bin/python`.
Any edit to a bound file after step 2 voids that rehearsal record and its pins: start again at step 2.

## 0. Free forecast (CPU, login node)
`$PY scripts/wan_replay_forecast.py`
- Expect `REPLAY_FORECAST GO|NO-GO best/typical/worst ...` with `saves` measured (overfit 3757187 save points or `save_s`); a line `NOTE: ... FALLBACK` means saves came from checkpoint size (say so on the page). Exit 3 now prints `MISSING <part>: searched ...`.
- Pass rule: GO (typical <= 1.0 and worst <= 7.5 - ledger). NO-GO -> billed steps 4-6 wait for an owner / Astra cap (Fable: ~8.2 needed); steps 1-3 still run.

## 1. Rehearsals — off-ledger, h200_1g, both may run at once
```
sbatch -w saxa --gres=gpu:h200_1g.18gb:1 --cpus-per-task=4 --mem=48G --time=1:30:00 -J wan-detdry -o logs2/%x-%j.out --export=ALL,REHEARSAL=1 slurm/wan_det_resume.sh
sbatch -w saxa --gres=gpu:h200_1g.18gb:1 --cpus-per-task=4 --mem=48G --time=1:00:00 -J wan-resdry -o logs2/%x-%j.out --export=ALL,REHEARSAL=1 slurm/wan_resume_control.sh
```
- Records: `runs/dryrun/<sha256 slurm/wan_det_resume.sh>.json` and `runs/dryrun/<sha256 slurm/wan_resume_control.sh>.json`.
- Pass rule (replay): `DRYRUN_RECORD ... ok`, rc 0; strict smoke rc 0 AND "strict smoke built Wan from the staged scratch folder" ok (new: `--wan=<stage>/wan`); restore PASS 0 from the staged folder, swapped copy 5, missing 3; copy check 0 / 6 / 3; comparator on an empty job INVALID; stage folder removed.
- Pass rule (control): record ok, rc 0; GPU class h200_1g; reuse check + refusal, restore PASS + staged-source check, MISMATCH / COULD_NOT_RUN, fork copy 0 / 6 / 3, verdict refusal.
- Memory on 1g: no trainer leg runs here. Expect <= ~6 GB of the 16 GB visible (strict smoke peaked 5.25 GB with checkpointing in 3757655; restores load one bf16 model). Above ~14 GB: stop and report, never move to a 3g slice unbilled.
- Either record FAIL -> fix, re-rehearse; nothing billed.

## 2. Neon pin
`$PY scripts/wan_pin.py --set s1gate --block` -> Neon verifies each file, the lead adds the block to `council/FREEZE-s1.md` (new section), commits, deploys.
- Pass rule: `$PY scripts/wan_pin.py --set s1gate` exits 0 (`PIN_SUMMARY 18 files: 18 pinned`) on the laptop AND on saxa.

## 3. Billed replay (S1 ledger, h200_3g) — only on GO / a cap
```
M=$($PY -m mrv.wan_stage need --manifest data/wan_manifest_v1.json --no_dev)
sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=<forecast time_limit> -J wan-det -o logs2/%x-%j.out slurm/wan_det_resume.sh
sbatch -d afterany:<det job> --cpus-per-task=4 --mem=32G --time=0:30:00 -J wan-detcmp -o logs2/%x-%j.out slurm/py.sbatch scripts/wan_det_compare.py --job <det job>
```
- Record: `runs/wan_det_resume_<job>/compare.json`. Pass rule: reading EXACT. NOT_REPEATABLE / RESTART_CHANGES / FAIL_RESTORE / INVALID -> stop, council.

## 4. Forks (S1 ledger, h200_3g)
`$PY scripts/wan_fork_forecast.py --replay_job <det job>` -> must be GO (exit 0); use its --time.
```
sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=<fork forecast> -J wan-resctl -o logs2/%x-%j.out --export=ALL,REUSE_JOB=3757463 slurm/wan_resume_control.sh
sbatch -d afterany:<ctl job> --cpus-per-task=4 --mem=32G --time=0:45:00 -J wan-resvd -o logs2/%x-%j.out slurm/py.sbatch scripts/wan_resume_control_verdict2.py --job <ctl job> --ab_job 3757463
```
- Records: `runs/wan_resume_control_<ctl job>/restore.json` (PASS, staged folder), `FORK_COPY F1..F4 ok` in the job log, verdict2 output. Plain PASS -> skip step 5.

## 5. Adjudicator (CPU)
`$PY scripts/wan_resume_adjudicate2.py --control_job <ctl job> --ab_job 3757463 --replay_job <det job>`
- Pass rule: exit 0, `ADJUDICATED_PASS appended (astra_countersign pending)`, one new line in `runs/wan_gates/gates.jsonl`.
- `INVALID_CAUSE` lines come first on any INVALID. An `INCIDENT` (A1's step-8 file changed on disk) -> stop: do not regenerate `runs/wan_resume_control_3757463/step8.sha256`; forks copied from the changed file are void.

## 6. Countersign
Astra writes `council/astra-countersign-resume.md`, last line exactly `COUNTERSIGNED (resume adjudication): yes`; Neon pins its sha in FREEZE. Needed only for `--jobs 2` (the restart); job 1 starts on step 5.

## 7. Production (branch resume-r2-production, 6c31c06)
After step 5 only (the merge changes `scripts/wan_tests.py`, which voids the step-1 records): `git merge resume-r2-production`, re-run the CPU tests (`slurm/wan_cpu_tests.sh`), tell the owner the one plain line (resume-r2 (iv)), then
`MICRO=1 GRAD_CKPT=0 slurm/wan_s1_submit.sh --dry` -> check the lines -> `MICRO=1 GRAD_CKPT=0 slurm/wan_s1_submit.sh` (one train job, --no-requeue, stage audit). `--jobs 2` only after step 6.
