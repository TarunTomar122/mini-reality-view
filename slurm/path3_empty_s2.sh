#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=00:40:00
#SBATCH --mem=20G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii07,damnii08,damnii10,damnii11
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run="$PWD/runs/path3_empty_s2"
export TMPDIR="$run/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mesh="$PWD/runs/path3_mesh_s2/code"
sealed="$PWD/runs/path3_s2/code-sealed"
export PYTHONPATH="$run/code:$mesh/scripts:$mesh:$sealed:$sealed/scripts:$PWD:$PWD/scripts"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR"

case "$1" in
  render)
    shift
    output="$1"; split="$2"; scenarios="$3"; manifest="$4"
    shift 4
    exec envs/sim/bin/python -u "$run/code/sim_render.py" "$scenarios" data/nuscenes_full v1.0-trainval "$run/$output" \
      --view tpv --dense --full_replay --keys_only --split "$split" --empty_ticks "$manifest" "$@"
    ;;
  gate|merge|road|road-merge)
    exec .venv/bin/python "$run/code/path3_empty_gate.py" "$@"
    ;;
  *) exit 2 ;;
esac
