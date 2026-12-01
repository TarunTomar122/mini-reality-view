#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-vace-mix-fit
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 077
run=runs/vace_mix
big=runs/vace_aligned/big
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/$run/code" TMPDIR="$PWD/$run/tmp"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
mkdir -p "$run/fit" "$TMPDIR"
exec 9>"$run/fit.lock"
flock -n 9
ln -sfn ../../../data "$run/code/data"
ext/DrivingForward/.venv/bin/python -u "$run/code/scripts/ffgs_train.py" verify
shopt -s nullglob
checkpoints=("$run/fit"/checkpoint-*.pt)
resume=()
if (( ${#checkpoints[@]} )); then
    resume=(--checkpoint "${checkpoints[-1]}")
fi

.venv/bin/python -u "$run/code/scripts/train_vace_sim.py" train \
    --aligned-sim "$big" --aligned-windows "$big/windows.json" --real-train "$run" \
    --init-checkpoint runs/vace_aligned/fit/checkpoint-03000.pt "${resume[@]}" \
    --revision ec4d2cb062b548996b179d493fdd05340de702a1 --verify-transformer --out "$run/fit" \
    --steps 20000 --save_every 500 --preview-after-fit "$run/previews" \
    --preview-steps 2000 4000 6000 8000 10000 12000 14000 16000 18000 20000 &
pid=$!
trap 'kill -USR1 "$pid"; wait "$pid"; exit 0' USR1
wait "$pid"

test -s "$run/fit/checkpoint-20000.pt"
test -s "$run/previews/step-20000/real/summary.json"
test -s "$run/previews/step-20000/sim/summary.json"
touch "$run/fit.done"
