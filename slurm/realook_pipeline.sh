#!/bin/bash
# Live step pipeline (scripts/live_pipeline.py): the streaming replay renderer with one GPU per stage (encode | step 1 |
# step 2 | step 3 | Wan decode) on ONE A6000 node, camera replayed at 10 Hz from the saved controls.
#   job stages: serial (the one-GPU optimized-replay reference, GPU 0) -> run (the 5-process pipeline) -> report
#   outputs: runs/realook/live_stream/pipeline/{timing.json,serial_timing.json,summary.md,compare/,frames/,serial/}
# Code on mlp: scripts_stream/{live_pipeline.py, live_stream.py} + copies of live_egoctl.py, live_step1.py, taehv.py.
# Usage (login node, ~/mini-reality-view): bash slurm/realook_pipeline.sh setup | selftest | submit [5|4] | cancel
# Pull: rsync -a --timeout=60 --include='*/' --include='*.mp4' --include='*.jpg' --include='*.json' --include='*.md' \
#         --exclude='*' --prune-empty-dirs mlp:mini-reality-view/runs/realook/live_stream/pipeline/ pulled/realook/live_stream/pipeline/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-pipeline
#SBATCH --time=01:15:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=4
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
code="$(realpath -m scripts_stream)"
base=runs/realook/live_stream
root=$base/pipeline
mkdir -p logs "$root"
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
export TORCHINDUCTOR_CACHE_DIR="$PWD/$base/inductor_cache" TRITON_CACHE_DIR="$PWD/$base/triton_cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
py() { .venv/bin/python -u "$code/live_pipeline.py" "$@"; }

need_code() {
  for f in live_pipeline.py live_stream.py live_egoctl.py live_step1.py taehv.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (run setup)" >&2; exit 2; }
  done
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then echo "CODE $code"; sha256sum "$code"/*.py; fi
}

case "${1:-}" in
  setup)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "setup on the login node" >&2; exit 2; }
    bash slurm/realook_stream.sh setup > /dev/null
    cp -p runs/realook/live_step1/causvid_verified.json "$root/causvid_verified.json"
    ls -la "$code" data/temporal_manifest.json
    ;;
  selftest)
    need_code
    mkdir -p "$root/selftest/tmp"
    TMPDIR="$PWD/$root/selftest/tmp" CUDA_VISIBLE_DEVICES= py self-test --root "$root"
    ;;
  submit)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    need_code
    gpus="${2:-5}"
    name="mrv-pipeline-a6000x$gpus"
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 120 9 || { echo "another submission holds $lock" >&2; exit 3; }
    queue=$(squeue -u "$USER" -r -h -o "%i %j") || { echo "squeue failed: not submitting" >&2; exit 3; }
    mine=$(awk '$2 ~ /^mrv-(stream|pipeline)-/ {n++} END {print n + 0}' <<< "$queue")
    (( mine < 2 )) || { echo "already $mine of my jobs" >&2; exit 3; }
    used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
    (( used + 1 <= 16 )) || { echo "16-job MRV cap: $used mrv-* jobs queued/running" >&2; exit 3; }
    id=$(sbatch --parsable --export=ALL,PL_GPUS="$gpus" --partition=Teaching --gres="gpu:nvidia_rtx_a6000:$gpus" \
      -J "$name" --cpus-per-task=4 --mem=96G --time="${PL_TIME:-01:15:00}" slurm/realook_pipeline.sh run)
    id=${id%%;*}
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$name" "$id" >> "$base/submitted_jobs.tsv"
    echo "SUBMITTED $id $name"
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-pipeline-/ {print $1}' | xargs -r scancel
    ;;
  run)
    need_code
    gpus="${PL_GPUS:-5}"
    mkdir -p "$root/tmp"
    export TMPDIR="$PWD/$root/tmp"
    nvidia-smi -L || true
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    first="${CUDA_VISIBLE_DEVICES%%,*}"
    for stage in serial run report; do
      echo "STAGE $stage $(date -u +%FT%TZ)"
      if [[ "$stage" == serial ]]; then
        CUDA_VISIBLE_DEVICES="$first" py serial --root "$root" --gpus "$gpus" &
      else
        py "$stage" --root "$root" --gpus "$gpus" &
      fi
      pid=$!
      trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; echo "USR1: stopped" >&2; exit 75' USR1
      wait "$pid"
      trap - USR1
    done
    echo "ALL_DONE $(date -u +%FT%TZ)"
    ;;
  *) echo "usage: $0 setup|selftest|submit [5|4]|cancel|run" >&2; exit 2 ;;
esac
