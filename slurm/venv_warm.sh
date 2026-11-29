#!/bin/bash
#SBATCH -J venv-warm
#SBATCH -w saxa
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=10:00:00
#SBATCH -o logs2/%x-%j.out
# Venv warmer (Fable 00:30 (c)1): a CPU job on saxa, OUTSIDE every pin set, no GPU, no ledger, no heartbeat. Every 4 min it repeats
# `import torch, diffusers, peft` + the trainer's imports in a fresh process and re-reads the venv's library files (.so / .py / .pyc),
# logging each pass's timings, so a billed job's trainer starts find the node's page cache warm. Stops when --until_job has ended,
# after --max_h, or at its Slurm limit. Writes ONLY runs/venv_warm/<this job>.json (scripts/venv_warm.py). The job name venv-warm is
# what the billed jobs' budget stop lists into their budget.json (venv_warm_jobs), the record the forecasts' warmed-start rule needs.
# Start it AFTER the billed job is queued (its id is --until_job) and before that job's first trainer process:
#   sbatch slurm/venv_warm.sh --until_job <billed job> [--max_h 8] [--every_s 240]
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
mkdir -p logs2
PY=.venv/bin/python
echo "VENV_WARM start $(date -u) on $(hostname) job ${SLURM_JOB_ID:-manual} args: $*"
exec $PY scripts/venv_warm.py --job "${SLURM_JOB_ID:-manual}" "$@"
