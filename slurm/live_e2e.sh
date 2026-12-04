#!/bin/bash
# End-to-end live run (scripts/live_e2e.py): six camera JPEGs at 10 Hz -> splat front end (GPU 5, DrivingForward venv)
# -> sprite -> the 5-A6000 streaming CausVid step pipeline (GPUs 0-4), on ONE A6000 node.
#   job stages: run (warm-ups, then per drive: saved controls | front end on the manifest JPEGs | front end on the
#               newest exposure per camera, all paced at 10 Hz) -> report (3-panel MP4s, stills, summary.md)
#   outputs: runs/realook/live_e2e/{timing.json,summary.md,videos/,frames/,controls/,gpu_mem.csv,frontend.log}
# Code on mlp: scripts_e2e/ (live_e2e*.py + copies of live_pipeline.py, live_stream.py, live_egoctl.py, live_step1.py,
#   taehv.py from scripts_stream/ and ffgs_fast.py, ffgs_chase.py from scripts_fast5/).
# Usage (login node, ~/mini-reality-view): bash slurm/live_e2e.sh setup | selftest | submit | cancel
# Pull: rsync -a --timeout=60 --include='*/' --include='*.mp4' --include='*.jpg' --include='*.json' --include='*.md' \
#         --include='*.csv' --include='*.log' --exclude='*' --prune-empty-dirs mlp:mini-reality-view/runs/realook/live_e2e/ pulled/realook/live_e2e/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-e2e
#SBATCH --time=01:00:00
#SBATCH --mem=96G
#SBATCH --cpus-per-task=6
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
code="$(realpath -m scripts_e2e)"
base=runs/realook/live_stream
root=runs/realook/live_e2e
mkdir -p logs "$root"
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
export TORCHINDUCTOR_CACHE_DIR="$PWD/$base/inductor_cache" TRITON_CACHE_DIR="$PWD/$base/triton_cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
py() { .venv/bin/python -u "$code/live_e2e.py" "$@"; }
FILES="live_e2e.py live_e2e_frontend.py live_pipeline.py live_stream.py live_egoctl.py live_step1.py taehv.py ffgs_fast.py ffgs_chase.py"

need_code() {
  for f in $FILES; do [[ -s "$code/$f" ]] || { echo "missing $code/$f (run setup)" >&2; exit 2; }; done
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then echo "CODE $code"; sha256sum "$code"/*.py; fi
}

case "${1:-}" in
  setup)   # live_e2e*.py are rsynced into scripts_e2e/ from the laptop; the rest are copied from the tested folders
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "setup on the login node" >&2; exit 2; }
    mkdir -p "$code"
    for f in live_pipeline.py live_stream.py live_egoctl.py live_step1.py taehv.py; do cp -p "scripts_stream/$f" "$code/"; done
    for f in ffgs_fast.py ffgs_chase.py; do cp -p "scripts_fast5/$f" "$code/"; done
    cp -p runs/realook/live_step1/causvid_verified.json "$root/causvid_verified.json"   # the CausVid weights record
    sha256sum "$code"/*.py
    ;;
  selftest)
    need_code
    mkdir -p "$root/selftest/tmp"
    TMPDIR="$PWD/$root/selftest/tmp" CUDA_VISIBLE_DEVICES= py self-test --root "$root"
    ;;
  submit)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    need_code
    queue=$(squeue -u "$USER" -r -h -o "%i %j") || { echo "squeue failed: not submitting" >&2; exit 3; }
    mine=$(awk '$2 ~ /^mrv-e2e/ {n++} END {print n + 0}' <<< "$queue")
    (( mine < 2 )) || { echo "already $mine of my jobs" >&2; exit 3; }
    id=$(sbatch --parsable --partition=Teaching --gres="gpu:nvidia_rtx_a6000:6" -J mrv-e2e --cpus-per-task="${E2E_CPUS:-6}" \
      --mem=96G --time="${E2E_TIME:-01:00:00}" slurm/live_e2e.sh run)
    id=${id%%;*}
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" mrv-e2e "$id" >> "$root/submitted_jobs.tsv"
    echo "SUBMITTED $id"
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-e2e/ {print $1}' | xargs -r scancel
    ;;
  run)
    need_code
    mkdir -p "$root/tmp"
    export TMPDIR="$PWD/$root/tmp"
    nvidia-smi -L || true
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES nproc=$(nproc)"
    nvidia-smi --query-compute-apps=timestamp,pid,process_name,gpu_uuid,used_memory --format=csv -l 2 \
      > "$root/gpu_mem.csv" 2>/dev/null &
    smi=$!
    nvidia-smi --query-gpu=index,uuid,name --format=csv > "$root/gpu_uuid.csv" || true
    for stage in run report; do
      echo "STAGE $stage $(date -u +%FT%TZ)"
      py "$stage" --root "$root" ${E2E_ARGS:-} &
      pid=$!
      trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; kill "$smi" 2>/dev/null; echo "USR1: stopped" >&2; exit 75' USR1
      wait "$pid"
      trap - USR1
      [[ "$stage" == run ]] && kill "$smi" 2>/dev/null || true
    done
    echo "ALL_DONE $(date -u +%FT%TZ)"
    ;;
  *) echo "usage: $0 setup|selftest|submit|cancel|run" >&2; exit 2 ;;
esac
