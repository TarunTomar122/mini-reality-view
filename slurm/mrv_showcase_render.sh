#!/bin/bash
# Native 832x480 render of one live-distill drive for a showcase video (A6000, short).
#   sbatch slurm/mrv_showcase_render.sh CKPT_ROOT STEP OUT.npz [SCENE] [SEED]
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-showcase-render
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
code="$PWD/scripts_distill2"
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$code:$PWD/scripts_roll/v3:$PWD/scripts_drift/paired:$PWD/scripts_cft2:$PWD/scripts_realook:$PWD/scripts:$PWD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="$PWD/runs/realook/showcase/tmp-${SLURM_JOB_ID:-login}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
mkdir -p "$TMPDIR" logs
# -P: do not put scripts/ (older copies of the live_* modules) ahead of PYTHONPATH.
exec "$PWD/.venv/bin/python" -P -u "$PWD/scripts/live_showcase_render.py" \
    --ckpt-root "$1" --step "$2" --out "$3" --scene "${4:-scene-0234}" --seed "${5:-0}"
