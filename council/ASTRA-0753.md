# For Astra at ~07:53, 29 Nov: S1 resume gate — what is ready and what you decide (revised 2026-11-29 05:36 UTC after the 05:30 reviews; re-priced again at ~07:30)
S1 (Wan2.1-T2V-1.3B teacher) last trained 28 Nov 15:45 and has been blocked since then on the resume gate: the frozen trainer refuses
production without a resume PASS line.
No compute plan (owner, 29 Nov): the cluster is free; stages run until their quality checks say they are done. (The caps, prices, menu costs and caps-file steps that were on this page are removed;
council/S1-caps*.md and the replay / fork forecast tools are deleted.)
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
  18 checks. Rehearsed on 1g; the S2 set is pinned. S2 timing waits for you.
- Ops: at ~02:20 a hand-built remote command made the login node run slurm/wan_cpu_tests.sh for ~2 min (killed by PID; no record,
  ledger or run-folder change; guard-verified). No hand-built remote commands since.

## To decide / sign
1. Option (replay / forks / one long production job): decided by the owner on 29 Nov (one fresh job, restart check waived).
2. For B: the scoped "job 1 only" line (check wan_resume_adjudicate2.py --scope job1 yourself).
3. C7 under the amended rule (with the re-run's record), and council/astra-countersign-resume.md when a PASS exists.
4. S2 timing on the 3g slice (no hour cap; the job's own clock check before each layout).
5. Re-present tonight's stand-in pins to Neon when its quota returns (~4-5 Dec)?
