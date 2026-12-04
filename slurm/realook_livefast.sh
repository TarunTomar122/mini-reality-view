#!/bin/bash
# Live speed at 832x480 (scripts/live_fast.py, council/live-speed-832.md): every speed lever of the frame-by-frame CF++ +
# our VACE renderer measured alone and stacked on the same ticks / checkpoint / noise, plus a side-by-side quality clip.
#
# Code on mlp (a NEW dir; other tracks' scripts_* are not touched):
#   scripts_livefast/{live_fast.py, taehv.py, live_cf.py, wan_causal_vace.py, live_egoctl.py, live_step1.py}
#   hf/tae/  tiny decoder weights (taew2_1 MIT; lighttaew2_1, lighttaew2_1_v2, lightvaew2_1 Apache-2.0), sha256-pinned
# Baseline code (train_vace_sim.py, vace_aligned.py, realook_composite.py, stage1_preview.py) from scripts_realook/ +
# scripts/.
#
# Usage (login node, from ~/mini-reality-view):
#   bash slurm/realook_livefast.sh selftest                    CPU self-test
#   bash slurm/realook_livefast.sh submit a6000|1g [extra args] one job mrv-livefast-<gpu> -> runs/realook/live_fast/<gpu>/
#                                                              (1g adds --slice: the main arms only)
#   bash slurm/realook_livefast.sh cancel                      scancel this user's mrv-livefast* jobs
# Pull: rsync -a --timeout=60 mlp:mini-reality-view/runs/realook/live_fast/<gpu>/{compare,summary.md,timing.json,calibrate.json} ...
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-livefast
#SBATCH --time=02:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
code="$(realpath -m scripts_livefast)"
mkdir -p logs runs/realook/live_fast
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD:$code/pydeps"   # pydeps: sageattention 1.0.6 only
mkdir -p runs/realook/live_fast/tmp; export TMPDIR="$PWD/runs/realook/live_fast/tmp"   # /tmp on saxa is full (gcc for triton failed)
export TORCHINDUCTOR_CACHE_DIR="$PWD/runs/realook/live_fast/inductor_cache" TRITON_CACHE_DIR="$PWD/runs/realook/live_fast/triton_cache"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
py() { .venv/bin/python -u "$code/live_fast.py" "$@"; }

need_code() {
  for f in live_fast.py taehv.py live_cf.py wan_causal_vace.py live_egoctl.py live_step1.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (upload it first)" >&2; exit 2; }
  done
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then echo "CODE $code"; sha256sum "$code"/*.py; fi
}

target_gres() {
  case "${1:-}" in
    a6000) echo gpu:nvidia_rtx_a6000:1 ;;
    1g) echo gpu:h200_1g.18gb:1 ;;   # 1g slices only; 3g / full H200 are never requested here
    *) echo "target must be a6000 or 1g" >&2; exit 2 ;;
  esac
}

case "${1:-}" in
  selftest)
    need_code
    CUDA_VISIBLE_DEVICES= py self-test
    ;;
  submit)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    need_code
    target="${2:-}"
    gres=$(target_gres "$target")
    shift 2
    extra="$*"
    [[ "$target" == 1g ]] && extra="--slice $extra"
    extra="${extra//,/+}"   # sbatch --export splits on commas: lists travel as a+b+c and are restored in run
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 120 9 || { echo "another submission holds $lock" >&2; exit 3; }
    queue=$(squeue -u "$USER" -r -h -o "%i %j") || { echo "squeue failed: not submitting" >&2; exit 3; }
    name="mrv-livefast-$target${LF_TAG:+-$LF_TAG}"   # LF_TAG: a second job on the same GPU type, its own root
    if awk -v n="$name" '$2 == n {found = 1} END {exit !found}' <<< "$queue"; then
      echo "$name is already queued or running" >&2; exit 3
    fi
    used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
    (( used + 1 <= 16 )) || { echo "16-job MRV cap: $used mrv-* jobs queued/running" >&2; exit 3; }
    id=$(sbatch --parsable --export=ALL,LF_TARGET="$target",LF_ARGS="$extra",LF_TAG="${LF_TAG:-}" --partition=Teaching --gres="$gres" -J "$name" \
      --cpus-per-task="${LF_CPUS:-4}" --mem="${LF_MEM:-48G}" --time="${LF_TIME:-00:50:00}" slurm/realook_livefast.sh run)
    id=${id%%;*}
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$name" "$id" "$extra" >> runs/realook/live_fast/submitted_jobs.tsv
    echo "SUBMITTED $id $name"
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-livefast/ {print $1}' | xargs -r scancel
    ;;
  run)
    need_code
    target="${LF_TARGET:?LF_TARGET}"
    nvidia-smi -L || true
    # shellcheck disable=SC2086
    args="${LF_ARGS:-}"; echo "ARGS ${args//+/,}"
    py run --root "runs/realook/live_fast/$target${LF_TAG:+_$LF_TAG}" ${args//+/,} &
    pid=$!
    trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; echo "USR1: stopped" >&2; exit 75' USR1
    wait "$pid"
    ;;
  *) echo "usage: $0 selftest|submit a6000|1g [args]|cancel|run" >&2; exit 2 ;;
esac
