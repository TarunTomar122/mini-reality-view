#!/bin/bash
# pairs2: full nuScenes harvest at native 832x480 (scripts/realook_pairs2.py). Code copies live in scripts_pairs2/,
# data in runs/realook/pairs2/. Launch from the cluster root. Modes:
#   plan                   CPU: self-test, plan every window (+ diagnosis), choose the 60-clip sample
#       sbatch --job-name=mrv-realook-pairs2-plan --cpus-per-task=4 --mem=48G --time=02:00:00 \
#              scripts_pairs2/realook_pairs2.sh plan
#   render N               GPU array: shard $SLURM_ARRAY_TASK_ID of N (2080 Ti, DrivingForward venv)
#       sbatch --job-name=mrv-realook-pairs2 --array=0-49%8 --gres=gpu:nvidia_geforce_rtx_2080_ti:1 \
#              scripts_pairs2/realook_pairs2.sh render 50
#   sample                 GPU: render the clips in runs/realook/pairs2/sample.txt
#   sheet [LIST]           CPU: contact sheets of the sample (or of LIST)
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-pairs2
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --exclude=saxa,damnii10,damnii11
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
umask 077
out=runs/realook/pairs2
mkdir -p "$out/tmp" logs
export TMPDIR="$PWD/$out/tmp" PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/scripts_pairs2:$PWD/scripts:$PWD"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
py="ext/DrivingForward/.venv/bin/python -u scripts_pairs2/realook_pairs2.py"
case "$1" in
  plan)
    MRV_CARFT_WH=832x480 $py self-test
    $py plan --out "$out"
    $py sample --out "$out"
    ;;
  render)
    exec $py render --out "$out" --shards "$2" --shard "${SLURM_ARRAY_TASK_ID:-0}"
    ;;
  sample)
    exec $py render --out "$out" --sample "$out/sample.txt"
    ;;
  sheet)
    exec $py sheet --out "$out" --sample "${2:-$out/sample.txt}"
    ;;
  *) exit 2 ;;
esac
