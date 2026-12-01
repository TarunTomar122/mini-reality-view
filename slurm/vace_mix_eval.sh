#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-vace-mix-eval
#SBATCH --dependency=singleton
#SBATCH --time=3:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:h200_1g.18gb:1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
run=runs/vace_mix
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/$run/code" TMPDIR="$PWD/$run/tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
mkdir -p "$TMPDIR"
exec .venv/bin/python -u "$run/code/scripts/train_vace_sim.py" mix-preview \
    --aligned-sim runs/vace_aligned/sim --checkpoint "${1:?Pass a mixed checkpoint}" \
    --revision ec4d2cb062b548996b179d493fdd05340de702a1 --verify-transformer --out "$run/previews"
