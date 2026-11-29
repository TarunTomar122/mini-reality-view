# S2 launch — causal 4-step student from a chosen S1 checkpoint (branch s2-train)

No compute plan (owner, 29 Nov): nothing here is a budget, cap, ledger stop or forecast gate. An S2 run stops only when
`--steps` is done, when Slurm sends USR1 300 s before `--time` (the orderly save, after which you resubmit the same line), or
on a non-finite value (`WAN_S2_NONFINITE`, exit 5, with no checkpoint written for that update). Run every command from the
repo root on the cluster (`cd ~/mini-reality-view`).

## 0. Once, before the first launch (CPU only, off the GPU)
```
sbatch -J wan-s2smoke --cpus-per-task=4 --mem=24G --time=1:00:00 -o logs2/%x-%j.out slurm/py.sbatch \
       scripts/wan_s2_cpu_cycle.py --smoke --out runs/s2_smoke/smoke.json        # expect "SMOKE PASS (38 checks ...)"
sbatch -J wan-s2tests --cpus-per-task=4 --mem=24G --time=1:00:00 -o logs2/%x-%j.out slurm/py.sbatch scripts/wan_tests.py   # WAN_TESTS FAILS=0
```
The smoke drives `scripts/train_wan_s2.py` end to end with a tiny Wan of the same class on stand-in data in the real file
format. It runs 3 warm-start updates and 3 DMD updates. The staged data path ends bit-identical to the in-place hashed path.
A USR1 stop in either phase followed by `--resume` ends bit-identical to the straight run (student, EMA, critic, all three
optimizers, step). If any one of those parts is perturbed, the final state changes, which shows the check reads every
restored part. A NaN injected in either phase stops the run with exit 5 and writes no checkpoint for that update.

## 1. Choose the S1 checkpoint and start S2
Use a NUMBERED S1 file (`runs/wan_s1/ckpt_<k>.pt`; the rolling `ckpt.pt` keeps changing). At a fresh start the trainer copies it
to `runs/wan_s2/s1_teacher.pt` (sha256 in every S2 checkpoint), and every resume reloads that copy.
```
sbatch --export=ALL,S1_CKPT=runs/wan_s1/ckpt_12000.pt slurm/wan_s2_train.sh
#   to continue after the time limit / a USR1 stop: the SAME line again (it always passes --resume)
#   other output folder:  --export=ALL,S1_CKPT=...,OUT=runs/wan_s2_b     extra trainer flags after the script, e.g.  ... wan_s2_train.sh --steps 4000
#   with the plan's 4-vs-30-step decider record:  ... wan_s2_train.sh --decider runs/s2_decider.json     ({"f1_4": .., "f1_30": ..})
```
Job: saxa, h200_3g.71gb, 8 CPUs, 170G, `--time=2-00:00:00`, `--signal=B:USR1@300`, log `logs2/wan-s2-<job>.out`. It stages the
144 train drives' latent + token caches and Wan to `/disk/scratch/$USER/mrv_stage_<job>` (hash while copying against
`data/wan_manifest_v1.json`; the folder is removed on exit).
Defaults (all flags; see the trainer docstring):
- Phase 1, warm start B: 1,000 updates. Batch 16 windows of 9 planes, each with its own noise level; half the windows get a
  clean, no-loss prefix of 1 to 4 planes. lr 2e-5.
- Phase 2, DMD: 3,000 generator updates at batch 16 (micro 1). Each update runs 5 critic updates, each on fresh rollouts.
  Guidance 1.0. 4 substeps (1000 / 857 / 667 / 400) with one shared exit per window. Stop at the exit and commit clean
  (t 0).
- Lead-in: own-history lead-in of 0 to 4 planes from DMD update 250.
- EMA: 0.99 from DMD update 0.
- Optimizer: lr 1e-5 / critic 2e-6, betas (0, 0.999), clip 1.0.
- Saves: rolling `ckpt.pt` every 50 updates. Numbered `ckpt_<k>.pt` at the end of phase 1 (k = 1000) and at DMD updates
  250, 500, 1000, 1500, 2000, 2500, 3000 (k = 1250 … 4000).

Watch: `tail -f logs2/wan-s2-<job>.out`; per-update JSON in `runs/wan_s2/log.jsonl` (warm_loss / dmd_loss, critic_loss_*,
gn_student, gn_critic_*, lead_in, exits, sigma, step_s, data_s, peak_alloc_gb / peak_reserved_gb).
Scored weights = the EMA: `ckpt["ema"]`, also stored as `ckpt["trainable"]` (S1-style loaders read the scored weights);
`ckpt["student"]` = raw.

## 2. Preview a checkpoint (2080 Ti, never training's slice)
```
mkdir -p runs/previews/wan_s2 && cp runs/wan_s2/ckpt_1250.pt runs/previews/wan_s2/
sbatch -J s2prev-u1250 slurm/wan_s2_preview.sh runs/previews/wan_s2/ckpt_1250.pt runs/previews/wan_s2
#   -> runs/previews/wan_s2/ema/preview_u1250.{mp4,gif,json};  add --weights student for the raw weights, --seconds 12 for longer
```
Each dev drive (unseen) is one continuous causal rollout: 8 s = 20 planes, which is 4× a training window. It runs with the
4-plane cache and 4 steps per plane and never restarts, so a seam or drift between blocks is visible. Frames show real
cameras | answer key | model. The same script also takes an S1 checkpoint and runs the teacher causally, as a baseline.
It primes the decoder with preceding answer-key latents for the mid-stream clip.
CPU self-test: `python scripts/wan_s2_preview.py --selftest`.

For whole-drive own-history RGB and the signed scorer, see [S2-rollout.md](S2-rollout.md).

## Not built here
- The 4-vs-30-step decider measurement itself (teacher 4-step vs 30-step car F1 on the six dev drives, signed scorer).
  The trainer only reads its record (`--decider`).
- Warm start A (ODE endpoints). If the decider says A, the trainer refuses to run B and says so.
