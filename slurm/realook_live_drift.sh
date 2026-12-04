#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
root="$PWD/runs/realook/live_drift"
code="${MRV_DRIFT_CODE:-$PWD/scripts_drift}"
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$code:$PWD/scripts_cft2:$PWD/scripts_realook:$PWD/scripts:$PWD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="$root/tmp-${SLURM_JOB_ID:-login}"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
mkdir -p "$TMPDIR" logs "$root/models"

if [[ ${1:-} == submit ]]; then
    shift
    stage=${1:?oracle, screen or full}
    name="mrv-live-drift-$stage"
    case "$stage" in
        oracle|screen|full) ;;
        *) exit 2 ;;
    esac
    gres="${MRV_DRIFT_GRES:-gpu:h200_1g.18gb:1}"
    case "$gres" in
        gpu:h200_1g.18gb:1|gpu:nvidia_rtx_a6000:1) ;;
        *) exit 2 ;;
    esac
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 90 9
    queue=$(squeue -r -h -u "$USER" -o '%i %j')
    awk -v n="$name" '$2 ~ /^mrv-/ {count++} $2 == n {found=1} END {exit (count>=16 || found)}' <<< "$queue"
    touch "$root/jobs.tsv"
    id=$(sbatch --parsable --export="ALL,MRV_DRIFT_CODE=$code" --job-name="$name" \
        --gres="$gres" --time=02:00:00 \
        "$code/realook_live_drift.sh" "$@")
    echo "SUBMITTED $name ${id%%;*}"
    printf '%s\t%s\n' "$name" "${id%%;*}" >> "$root/jobs.tsv"
else
    exec "$PWD/.venv/bin/python" -u "$code/live_drift.py" "$@"
fi
