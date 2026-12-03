#!/bin/bash
# From the cluster root, with the code and this launcher deployed in scripts_round2/.
#   bash scripts_round2/realook_round2.sh submit-sample-prep
#   bash scripts_round2/realook_round2.sh submit-sample-encode PREP_JOB
#   bash scripts_round2/realook_round2.sh arm 3772115 [SAMPLE_ENCODE_JOB]
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-round2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --exclude=damnii10,damnii11
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
umask 077
code="$PWD/scripts_round2"
script="$code/realook_round2.sh"
root=runs/realook/round2
job=mrv-realook-round2
mode=${1:?submit-sample-prep|submit-sample-encode PREP_JOB|arm PAIRS_JOB [SAMPLE_ENCODE_JOB]|launch|prep|encode|finish}
shards=${2:-1}
sample=0
if [[ "${3:-}" == sample ]]; then
  root="$root/sample"
  sample=1
fi
mkdir -p logs "$root/tmp"
threads=${SLURM_CPUS_PER_TASK:-2}
export MRV_CARFT_WH=832x480 PYTHONPATH="$code:$PWD" PYTHONUNBUFFERED=1
export TMPDIR="$PWD/$root/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_CARFT_DEVICE

py() {
  local python=$1
  shift
  if (( sample )); then set -- "$@" --sample; fi
  "$python" -u "$code/realook_round2.py" "$@" --root "$root"
}
capacity() {
  local lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}" queue
  mkdir -p "$(dirname "$lock")"
  exec 9>>"$lock"
  flock -w 120 9
  queue=$(squeue -u "$USER" -r -h -o '%i %j')
  if awk -v name="$1" '$2 ~ name {found=1} END {exit !found}' <<< "$queue"; then
    echo "round2 already has matching jobs in the queue" >&2
    exit 3
  fi
  free=$((16 - $(awk '$2 ~ /^mrv-/ {n++} END {print n+0}' <<< "$queue")))
}
submit() {
  local name=$1 id
  shift
  id=$(sbatch --parsable -J "$job-$name" "$@") || return
  id=${id%%;*}
  [[ "$id" =~ ^[0-9]+$ ]] || { echo "unexpected sbatch response for $name: $id" >&2; return 4; }
  printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$name" "$id" >> "$root/jobs.tsv" || return
  echo "$id"
}
case "$mode" in
  submit-sample-prep)
    root="$root/sample"
    sample=1
    py .venv/bin/python self-test
    py .venv/bin/python plan
    capacity '^mrv-realook-round2-sample-'
    (( free >= 1 )) || { echo "sample prep requires 1 slot; available=$free" >&2; exit 3; }
    prep=$(submit sample-prep --exclude=saxa,damnii10,damnii11 \
      --gres=gpu:nvidia_geforce_rtx_2080_ti:1 "$script" prep 1 sample)
    echo "sample prep=$prep"
    ;;
  submit-sample-encode)
    [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "requires the sample prep job ID" >&2; exit 2; }
    root="$root/sample"
    capacity '^mrv-realook-round2-sample-encode$'
    (( free >= 1 )) || { echo "sample encode requires 1 slot; available=$free" >&2; exit 3; }
    state=$(sacct -j "$2" -X -n -P -o State)
    after_job=$2
    set --
    case "$state" in
      COMPLETED) ;;
      PENDING|RUNNING|COMPLETING) set -- --dependency="afterok:$after_job" --kill-on-invalid-dep=yes ;;
      *) echo "sample prep $after_job: ${state:-no accounting state}" >&2; exit 3 ;;
    esac
    encode=$(submit sample-encode "$@" --gres=gpu:h200_1g.18gb:1 \
      "$script" encode 1 sample)
    echo "sample encode=$encode"
    ;;
  arm)
    [[ "${2:-}" =~ ^[0-9]+$ ]] || { echo "arm requires the pairs2 job ID" >&2; exit 2; }
    dependency="afterok:$2"
    if [[ ! -s "$root/sample/summary.json" ]]; then
      [[ "${3:-}" =~ ^[0-9]+$ ]] && \
        awk -F '\t' -v id="$3" '$2 == "sample-encode" && $3 == id {ok=1} END {exit !ok}' "$root/sample/jobs.tsv" \
        || { echo "complete the sample or supply its queued encode job" >&2; exit 2; }
      dependency="$dependency:$3"
    fi
    capacity '^mrv-realook-round2-(launch|prep|encode|finish)$'
    (( free >= 1 )) || { echo "need one slot for the dependent launcher" >&2; exit 3; }
    launcher=$(submit launch --dependency="$dependency" --kill-on-invalid-dep=yes \
      --cpus-per-task=1 --mem=4G --time=00:10:00 "$script" launch)
    echo "launcher=$launcher"
    ;;
  launch)
    [[ -s "$root/sample/summary.json" ]] || { echo "missing successful sample summary" >&2; exit 2; }
    py .venv/bin/python plan
    capacity '^mrv-realook-round2-(prep|encode|finish)$'
    # Pending array elements count toward the cap too.
    shards=$(((free - 1) / 2))
    (( shards <= 7 )) || shards=7
    (( shards >= 1 )) || { echo "prep, encode and finish need at least 3 slots; available=$free" >&2; exit 3; }
    prep=$(submit prep --array="0-$((shards-1))%5" --exclude=saxa,damnii10,damnii11 \
      --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --time=20:00:00 "$script" prep "$shards")
    encode=$(submit encode --array="0-$((shards-1))%5" --dependency="aftercorr:$prep" --kill-on-invalid-dep=yes \
      --gres=gpu:h200_1g.18gb:1 --time=12:00:00 "$script" encode "$shards")
    finish=$(submit finish --dependency="afterok:$encode" --kill-on-invalid-dep=yes \
      --cpus-per-task=1 --mem=4G --time=00:20:00 "$script" finish "$shards")
    echo "production prep=$prep encode=$encode finish=$finish shards=$shards"
    ;;
  prep) py ext/DrivingForward/.venv/bin/python prep --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "$shards" ;;
  encode)
    py .venv/bin/python encode --shard "${SLURM_ARRAY_TASK_ID:-0}" --shards "$shards"
    if (( sample )); then py .venv/bin/python finish --shards "$shards"; fi
    ;;
  finish) py .venv/bin/python finish --shards "$shards" ;;
  *) exit 2 ;;
esac
