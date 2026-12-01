#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=08:00:00
#SBATCH --mem=28G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd "$HOME/mini-reality-view"
repo="$PWD"
root="$repo/runs/path3_s2"
m1="$repo/runs/path3_m1"
scripts="$root/code-grounded/scripts"
python="$repo/.venv/bin/python"
export PYTHONPATH="$root/code-grounded:$repo:$repo/scripts" HF_HOME="$repo/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TMPDIR="$root/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR"
mode="$1"
shift
case "$mode" in
  val)
    scene="$1"
    "$python" "$scripts/path3_control.py" --root "$root/val-grounded" --scene "$scene" \
      --boxes "$m1/$scene-boxes.json" --controls "$root/val-grounded/controls"
    "$python" "$scripts/path3_judge.py" --root "$root/val-grounded" --scene "$scene"
    ;;
  judge)
    "$python" "$scripts/path3_judge.py" --root "$root/val-grounded" --scene "$1"
    ;;
  road)
    "$python" "$scripts/path3_control.py" --root "$root/train" --scenes "$1" --road "$root/train/road"
    ;;
  prepare|augment)
    args=()
    if [[ "$mode" == augment ]]; then args=(--render "$1"); fi
    "$python" "$scripts/path3_s2_data.py" "${args[@]}"
    ;;
  oracle)
    "$python" "$scripts/path3_oracle.py" "$root/val-grounded"
    ;;
  prove|cache|merge|panels)
    "$python" "$scripts/path3_s2_fit.py" "$mode" "$@"
    ;;
  eval)
    "$python" "$scripts/path3_s2_fit.py" rollout "$@"
    "$python" "$scripts/path3_s2_fit.py" score "$@"
    ;;
  fit)
    mkdir -p "$root/fit"
    exec 9>"$root/fit.lock"
    flock -n 9
    exec "$python" "$scripts/path3_s2_fit.py" fit
    ;;
  *) exit 2 ;;
esac
