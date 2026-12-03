#!/bin/bash
# Live track, Step 1 (council/PLAN-realook-live.md): few-step look probe + timing. scripts/live_step1.py (arms, timing,
# report) and scripts/live_splat_profile.py (FF-GS front-end profile).
#
# Code on mlp (upload by hand; scripts_realook/ is NOT touched, running jobs use it):
#   scripts_live/live_step1.py          <- scripts/live_step1.py
#   scripts_live/live_splat_profile.py  <- scripts/live_splat_profile.py
#   slurm/realook_live.sh               <- this file
# Baseline code (train_vace_sim.py, vace_aligned.py, ffgs_chase.py) is read from scripts_realook/, as realook.sh eval.
#
# Usage (login node, from ~/mini-reality-view):
#   bash slurm/realook_live.sh download   CausVid bidirectional_checkpoint2/model.pt into hf/ (pinned revision; a no-op if
#                                         cached), then hash it against the HF etag -> runs/realook/live_step1/causvid_verified.json
#   bash slurm/realook_live.sh selftest   CPU self-test with the cluster .venv (+ py3.8 compile of the profiler)
#   bash slurm/realook_live.sh submit     two independent jobs:
#       mrv-realook-live-render   A6000: parity + forward timing + every arm + report     (~0.5 GPU-h, limit 2 h)
#       mrv-realook-live-profile  A6000 (MRV_PROFILE_GPU=2080ti for a 2080 Ti): splat front-end profile + report
#     Under the shared submission lock ($MRV_SUBMIT_LOCK, default ~/.cache/mrv-slurm-submit.lock): refuses if squeue
#     fails, if any mrv-realook-live-* job is queued or running, or if fewer than 2 of the 16 MRV slots are free (only
#     this user's mrv-* jobs count, array tasks expanded). Accepted ids go to runs/realook/live_step1/submitted_jobs.tsv.
#   bash slurm/realook_live.sh cancel     scancel only this user's mrv-realook-live-* jobs
#   bash slurm/realook_live.sh report     rebuild compare/ from what exists (also run at the end of both jobs)
# Optional env: MRV_LIVE_ARMS (subset / opt-in arms, e.g. "a_unipc24 b_unipc4 a_unipc24_n1"; list: live_step1.py arms),
#   MRV_PROFILE_GPU (a6000 | 2080ti), MRV_PROFILE_SCENE (default scene-0468).
# Pull: rsync -a --timeout=60 mlp:mini-reality-view/runs/realook/live_step1/compare/ pulled/realook/live_step1/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-live
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=6
#SBATCH --exclude=damnii10,damnii11,saxa
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
root="$(realpath -m runs/realook/live_step1)"
code="$PWD/scripts_live"
mkdir -p "$root/tmp" logs
export TMPDIR="$root/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
# The baseline keep rule, drive set and text must not be changed by an inherited variable (the python refuses too).
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
arms=()
if [[ -n "${MRV_LIVE_ARMS:-}" ]]; then read -r -a arms <<< "--arms ${MRV_LIVE_ARMS}"; fi
live() { .venv/bin/python -u "$code/live_step1.py" "$@" --root "$root"; }

need_code() {
  for f in live_step1.py live_splat_profile.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (upload it first)" >&2; exit 2; }
  done
}

case "${1:-}" in
  download)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "download on the login node" >&2; exit 2; }
    need_code
    HF_HUB_OFFLINE=0 .venv/bin/python -u -c '
from huggingface_hub import hf_hub_download
import live_step1 as L
print("CAUSVID", hf_hub_download(L.CAUSVID_REPO, L.CAUSVID_FILE, revision=L.CAUSVID_REV), flush=True)'
    live verify-causvid
    ;;
  selftest)
    need_code
    live self-test
    ext/DrivingForward/.venv/bin/python -m py_compile "$code/live_splat_profile.py" && echo "PROFILER_COMPILES py3.8"
    ;;
  submit)
    need_code
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    [[ -s "$root/causvid_verified.json" ]] || { echo "run 'bash slurm/realook_live.sh download' first" >&2; exit 2; }
    case "${MRV_PROFILE_GPU:-a6000}" in
      a6000) profile_gres=gpu:nvidia_rtx_a6000:1 ;;
      2080ti) profile_gres=gpu:nvidia_geforce_rtx_2080_ti:1 ;;
      *) echo "MRV_PROFILE_GPU must be a6000 or 2080ti" >&2; exit 2 ;;
    esac
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 120 9 || { echo "another submission holds $lock" >&2; exit 3; }
    if ! queue=$(squeue -u "$USER" -r -h -o "%i %j"); then
      echo "squeue failed: not submitting" >&2; exit 3
    fi
    if awk '$2 ~ /^mrv-realook-live-/ {found = 1} END {exit !found}' <<< "$queue"; then
      echo "mrv-realook-live-* jobs are already queued or running:" >&2
      awk '$2 ~ /^mrv-realook-live-/' <<< "$queue" >&2
      exit 3
    fi
    used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
    need=2
    if (( used + need > 16 )); then
      echo "16-job MRV cap: $used mrv-* jobs of $USER queued/running (array tasks expanded), this submit needs $need" >&2
      exit 3
    fi
    ledger="$root/submitted_jobs.tsv"
    if ! { : >> "$ledger" && [[ -w "$ledger" ]]; }; then
      echo "cannot write the job ledger $ledger: not submitting" >&2; exit 4
    fi
    chain="live-$(date -u +%Y%m%dT%H%M%SZ)"
    submit_job() {  # NAME SBATCH-FLAGS...: prints the id; records it the moment sbatch accepts; never retries
      local name=$1 id
      shift
      if [[ "$name" != mrv-realook-live-* ]]; then
        echo "refusing to submit '$name': this launcher's jobs are named mrv-realook-live-*" >&2
        return 4
      fi
      if ! id=$(sbatch --parsable --export=ALL --partition=Teaching --exclude=damnii10,damnii11,saxa -J "$name" "$@"); then
        echo "sbatch refused $name; ids already accepted for $chain are in $ledger (bash slurm/realook_live.sh cancel)" >&2
        return 4
      fi
      id=${id%%;*}
      if ! printf '%s\t%s\t%s\t%s\n' "$chain" "$(date -u +%FT%TZ)" "$name" "$id" >> "$ledger"; then
        echo "ACCEPTED job $id ($name, chain $chain) but failed to write the ledger $ledger" >&2
        return 4
      fi
      echo "$id"
    }
    render=$(submit_job mrv-realook-live-render --gres=gpu:nvidia_rtx_a6000:1 \
      --cpus-per-task=6 --mem=64G --time=02:00:00 slurm/realook_live.sh render)
    profile=$(submit_job mrv-realook-live-profile --gres="$profile_gres" \
      --cpus-per-task=4 --mem=32G --time=00:40:00 slurm/realook_live.sh profile)
    echo "SUBMITTED $chain render=$render profile=$profile (ledger $ledger)"
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-realook-live-/ {print $1}' | xargs -r scancel
    ;;
  render)
    need_code
    live render "${arms[@]}" &
    pid=$!
    # Time limit: let the sampler stop, reap it, and fail the job; an interrupted run is never a success.
    trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; echo "render interrupted by USR1: failing the job" >&2; exit 75' USR1
    status=0
    wait "$pid" || status=$?
    trap - USR1
    live report "${arms[@]}" || true  # also for a partial render ((c) unusable): look at what exists
    exit "$status"
    ;;
  profile)
    need_code
    ext/DrivingForward/.venv/bin/python -u "$code/live_splat_profile.py" --scene "${MRV_PROFILE_SCENE:-scene-0468}" \
      --out "$root/splat_profile.json"
    live report "${arms[@]}"
    ;;
  report)
    need_code
    live report "${arms[@]}"
    ;;
  *) echo "usage: $0 download|selftest|submit|cancel|render|profile|report" >&2; exit 2 ;;
esac
