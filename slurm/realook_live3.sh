#!/bin/bash
# Live track, ego-in-control test (scripts/live_egoctl.py): CausVid 3-step at native 832x480, with and without our car
# composited into the control as KEEP content, 2 noises x 2 drives (scene-0234, scene-0043), then the report.
#
# Code on mlp (a NEW dir; scripts_live/ and scripts_live2/ are not touched):
#   scripts_live3/live_egoctl.py  <- scripts/live_egoctl.py
#   scripts_live3/live_step1.py   <- scripts/live_step1.py   (CausVid sampler, key conversion, report helpers)
#   slurm/realook_live3.sh        <- this file
# Baseline code (train_vace_sim.py, vace_aligned.py, realook_composite.py) is read from scripts_realook/.
#
# Usage (login node, from ~/mini-reality-view):
#   bash slurm/realook_live3.sh selftest   CPU self-test (tiny models, synthetic drives) with the cluster .venv
#   bash slurm/realook_live3.sh prefetch   detector weights into hf/torch (login node has the network) + the CausVid
#                                          hash record copied from runs/realook/live_step1
#   bash slurm/realook_live3.sh submit     one job mrv-realook-live3-egoctl on gpu:h200_1g.18gb:1 (render, then report)
#     Under the shared submission lock: refuses if squeue fails, if any mrv-realook-live* job is queued or running, or
#     if the 16-job MRV cap would be exceeded. The id goes to runs/realook/live_step1_egoctl/submitted_jobs.tsv.
#   bash slurm/realook_live3.sh cancel     scancel only this user's mrv-realook-live* jobs
#   bash slurm/realook_live3.sh report     rebuild compare/ (CPU detector if no GPU: slow)
# Pull: rsync -a --timeout=60 mlp:mini-reality-view/runs/realook/live_step1_egoctl/compare/ pulled/realook/live_egoctl/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-live3-egoctl
#SBATCH --time=04:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=6
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
root="$(realpath -m runs/realook/live_step1_egoctl)"
code="$(realpath -m scripts_live3)"
gres=gpu:h200_1g.18gb:1   # 1g slices live on saxa; 3g / full H200 are HALO's and never requested here
mkdir -p "$root/tmp" logs
export TMPDIR="$root/tmp" HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
py() { .venv/bin/python -u "$code/live_egoctl.py" "$@" --root "$root"; }

need_code() {
  for f in live_egoctl.py live_step1.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (upload it first)" >&2; exit 2; }
  done
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then echo "CODE $code"; sha256sum "$code"/live_egoctl.py "$code"/live_step1.py; fi
}

case "${1:-}" in
  selftest)
    need_code
    CUDA_VISIBLE_DEVICES= py self-test
    ;;
  prefetch)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "prefetch on the login node" >&2; exit 2; }
    need_code
    cp -p runs/realook/live_step1/causvid_verified.json "$root/causvid_verified.json"
    HF_HUB_OFFLINE=0 .venv/bin/python -c '
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights as W, fasterrcnn_resnet50_fpn_v2
fasterrcnn_resnet50_fpn_v2(weights=W.COCO_V1)
print("DETECTOR_CACHED", W.COCO_V1.url)'
    ;;
  submit)
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    need_code
    [[ -s "$root/causvid_verified.json" ]] || { echo "run 'bash slurm/realook_live3.sh prefetch' first" >&2; exit 2; }
    lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -w 120 9 || { echo "another submission holds $lock" >&2; exit 3; }
    queue=$(squeue -u "$USER" -r -h -o "%i %j") || { echo "squeue failed: not submitting" >&2; exit 3; }
    if awk '$2 ~ /^mrv-realook-live/ {found = 1} END {exit !found}' <<< "$queue"; then
      echo "mrv-realook-live* jobs are already queued or running:" >&2
      awk '$2 ~ /^mrv-realook-live/' <<< "$queue" >&2
      exit 3
    fi
    used=$(awk '$2 ~ /^mrv-/ {n++} END {print n + 0}' <<< "$queue")
    (( used + 1 <= 16 )) || { echo "16-job MRV cap: $used mrv-* jobs queued/running" >&2; exit 3; }
    ledger="$root/submitted_jobs.tsv"
    : >> "$ledger" || { echo "cannot write $ledger" >&2; exit 4; }
    id=$(sbatch --parsable --export=ALL --partition=Teaching --exclude=damnii10,damnii11 --gres="$gres" \
      -J mrv-realook-live3-egoctl --cpus-per-task=6 --mem=64G --time=04:00:00 slurm/realook_live3.sh run)
    id=${id%%;*}
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" mrv-realook-live3-egoctl "$id" >> "$ledger"
    echo "SUBMITTED $id code=$code root=$root"
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-realook-live/ {print $1}' | xargs -r scancel
    ;;
  run)
    need_code
    nvidia-smi -L || true
    py render &
    pid=$!
    trap 'kill -USR1 "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; echo "USR1: render stopped" >&2; exit 75' USR1
    status=0
    wait "$pid" || status=$?
    trap - USR1
    report_status=0
    py report || report_status=$?
    (( status == 0 )) || exit "$status"
    exit "$report_status"
    ;;
  report)
    need_code
    py report
    ;;
  *) echo "usage: $0 selftest|prefetch|submit|cancel|run|report" >&2; exit 2 ;;
esac
