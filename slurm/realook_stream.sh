#!/bin/bash
# Streaming CausVid renderer (scripts/live_stream.py): the offline look (live_egoctl ego KEEP arm, checkpoint 03000, seed 0)
# rendered one 8-frame advance at a time with the past frozen, timed at 832x480.
#   a6000: render (offline joined + streaming renoise/replay/keepout on scene-0234 + scene-0043), bench (speed levers on
#          scene-0234), report (side-by-side MP4s + stills, metrics)          -> runs/realook/live_stream/a6000
#   1g:    bench only (h200_1g.18gb slice)                                     -> runs/realook/live_stream/1g
# Code on mlp: scripts_stream/{live_stream.py} + read-only copies of scripts_live3/{live_egoctl.py, live_step1.py} and
# scripts_livefast/taehv.py (setup). Baseline code (vace_aligned.py, train_vace_sim.py, ...) from scripts_realook/.
# Usage (login node, ~/mini-reality-view):
#   bash slurm/realook_stream.sh setup | selftest | submit a6000|1g | cancel
# Pull: rsync -a --timeout=60 --include='*/' --include='*.mp4' --include='*.jpg' --include='*.json' --include='*.md' \
#         --exclude='*' mlp:mini-reality-view/runs/realook/live_stream/ pulled/realook/live_stream/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-stream
#SBATCH --time=01:30:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
code="$(realpath -m scripts_stream)"
base=runs/realook/live_stream
mkdir -p logs "$base"
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
export TORCHINDUCTOR_CACHE_DIR="$PWD/$base/inductor_cache" TRITON_CACHE_DIR="$PWD/$base/triton_cache"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
py() { .venv/bin/python -u "$code/live_stream.py" "$@"; }

need_code() {
  for f in live_stream.py live_egoctl.py live_step1.py taehv.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (run setup)" >&2; exit 2; }
  done
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then echo "CODE $code"; sha256sum "$code"/*.py; fi
}

gres_for() {
  case "$1" in
    a6000) echo gpu:nvidia_rtx_a6000:1 ;;
    1g) echo gpu:h200_1g.18gb:1 ;;   # 1g slices only; never 3g / full H200
    *) echo "target must be a6000 or 1g" >&2; exit 2 ;;
  esac
}

case "${1:-}" in
  setup)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "setup on the login node" >&2; exit 2; }
    mkdir -p "$code"
    for f in live_egoctl.py live_step1.py; do [[ -s "$code/$f" ]] || cp -p "scripts_live3/$f" "$code/$f"; done
    [[ -s "$code/taehv.py" ]] || cp -p scripts_livefast/taehv.py "$code/taehv.py"
    for t in a6000 1g selftest; do
      mkdir -p "$base/$t"
      cp -p runs/realook/live_step1/causvid_verified.json "$base/$t/causvid_verified.json"
    done
    ls -la "$code"
    ;;
  selftest)
    need_code
    mkdir -p "$base/selftest/tmp"
    TMPDIR="$PWD/$base/selftest/tmp" CUDA_VISIBLE_DEVICES= py self-test
    ;;
  submit)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    need_code
    target="${2:?submit a6000|1g}"
    gres=$(gres_for "$target")
    name="mrv-stream-$target"
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 120 9 || { echo "another submission holds $lock" >&2; exit 3; }
    queue=$(squeue -u "$USER" -r -h -o "%i %j") || { echo "squeue failed: not submitting" >&2; exit 3; }
    if awk -v n="$name" '$2 == n {found = 1} END {exit !found}' <<< "$queue"; then
      echo "$name is already queued or running" >&2; exit 3
    fi
    mine=$(awk '$2 ~ /^mrv-stream-/ {n++} END {print n + 0}' <<< "$queue")
    (( mine < 2 )) || { echo "already $mine mrv-stream-* jobs" >&2; exit 3; }
    used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
    (( used + 1 <= 16 )) || { echo "16-job MRV cap: $used mrv-* jobs queued/running" >&2; exit 3; }
    cpus=4; [[ "$target" == 1g ]] && cpus=6
    id=$(sbatch --parsable --export=ALL,ST_TARGET="$target" --partition=Teaching --gres="$gres" -J "$name" \
      --cpus-per-task="$cpus" --mem=48G --time="${ST_TIME:-01:30:00}" slurm/realook_stream.sh run)
    id=${id%%;*}
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$name" "$id" >> "$base/submitted_jobs.tsv"
    echo "SUBMITTED $id $name"
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-stream-/ {print $1}' | xargs -r scancel
    ;;
  run)
    need_code
    target="${ST_TARGET:?ST_TARGET}"
    root="$base/$target"
    mkdir -p "$root/tmp"
    export TMPDIR="$PWD/$root/tmp"
    nvidia-smi -L || true
    if [[ "$target" == a6000 ]]; then stages=(render bench report); else stages=(bench report); fi
    for stage in "${stages[@]}"; do
      echo "STAGE $stage $(date -u +%FT%TZ)"
      py "$stage" --root "$root" &
      pid=$!
      trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; echo "USR1: stopped" >&2; exit 75' USR1
      wait "$pid"
      trap - USR1
    done
    echo "ALL_DONE $(date -u +%FT%TZ)"
    ;;
  *) echo "usage: $0 setup|selftest|submit a6000|1g|cancel|run" >&2; exit 2 ;;
esac
