#!/bin/bash
# Live track: DrivingForward-SF splat front end on torch 2.x / H200 (scripts_port/; report in runs/realook/port_frontend).
# Code on mlp: scripts_port/ (port_frontend.py, port_env.py, shims/, and unchanged copies of ffgs_chase.py,
# live_splat_profile.py, stage1_preview.py). Venvs: old = ext/DrivingForward/.venv (torch 1.12 / cu113, untouched),
# new = ext/DrivingForward/.venv-modern (bash scripts_port/setup_modern.sh on the login node).
#
#   bash slurm/realook_port.sh selftest          login node, CPU: both venvs import the model, shims check out
#   bash slurm/realook_port.sh submit            4 jobs (needs 4 free mrv-* slots of 16), ids -> submitted_jobs.tsv:
#       mrv-realook-port-ref2080   2080 Ti: old venv (reference) then new venv, same GPU, same ticks
#       mrv-realook-port-refa6000  A6000:   old venv then new venv (the old path's own GPU-to-GPU spread)
#       mrv-realook-port-h200      h200 1g: new venv fp32 with TF32 off, then TF32 default (after ref2080)
#       mrv-realook-port-h200mix   h200 1g: new venv fp16 / bf16 / fp16-heads / bf16-heads (after ref2080)
#   bash slurm/realook_port.sh compare           login node: every run vs old-2080ti -> equivalence.json + stills
#   bash slurm/realook_port.sh cancel            scancel this user's mrv-realook-port* jobs only
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-port
#SBATCH --time=01:30:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
code="$PWD/scripts_port"
base="runs/realook/port_frontend"
root="$base/runs"
OLD=ext/DrivingForward/.venv/bin/python
NEW=ext/DrivingForward/.venv-modern/bin/python
mkdir -p "$root" logs "$base/tmp"
export PYTHONUNBUFFERED=1 TMPDIR="$PWD/$base/tmp" PYTHONPATH="$code:$PWD" HF_HUB_OFFLINE=1
threads="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
SIZES=(--sizes 512x288:1 832x480:10)
run() { local py=$1 name=$2; shift 2; echo "== RUN $name ($py) $*"; "$py" -u "$code/port_frontend.py" run --out "$root/$name" "$@"; }
job_header() { echo "JOB ${SLURM_JOB_ID:-} host $(hostname) gres ${MRV_PORT_GRES:-?}"; nvidia-smi -L || true; sha256sum "$code"/*.py; }

case "${1:-}" in
  selftest)
    "$OLD" -u "$code/port_frontend.py" selftest
    "$NEW" -u "$code/port_frontend.py" selftest
    ;;
  submit)
    used=$(squeue -u "$USER" -h -r -o %j | grep -c '^mrv-' || true)
    if squeue -u "$USER" -h -o %j | grep -q '^mrv-realook-port'; then echo "mrv-realook-port jobs already queued" >&2; exit 2; fi
    (( used + 4 <= 16 )) || { echo "only $((16 - used)) mrv slots free" >&2; exit 2; }
    sub() { local name=$1 gres=$2; shift 2
      sbatch --parsable --job-name="$name" --gres="$gres" --export=ALL,MRV_PORT_GRES="$gres" "$@" "$0" "${name#mrv-realook-port-}"; }
    r2080=$(sub mrv-realook-port-ref2080 gpu:nvidia_geforce_rtx_2080_ti:1 --exclude=damnii10,damnii11,saxa)
    ra6000=$(sub mrv-realook-port-refa6000 gpu:nvidia_rtx_a6000:1 --exclude=damnii10,damnii11,saxa)
    h200=$(sub mrv-realook-port-h200 gpu:h200_1g.18gb:1 --dependency=afterok:"$r2080")
    h200mix=$(sub mrv-realook-port-h200mix gpu:h200_1g.18gb:1 --dependency=afterok:"$r2080")
    for pair in "ref2080 $r2080" "refa6000 $ra6000" "h200 $h200" "h200mix $h200mix"; do
      echo -e "$(date -u +%FT%TZ)\t${pair% *}\t${pair#* }" | tee -a "$base/submitted_jobs.tsv"; done
    ;;
  ref2080)
    job_header
    run "$OLD" old-2080ti "${SIZES[@]}"
    run "$NEW" new-2080ti-fp32 "${SIZES[@]}" --fields-from "$root/old-2080ti"
    ;;
  refa6000)
    job_header
    run "$OLD" old-a6000 "${SIZES[@]}"
    run "$NEW" new-a6000-fp32 "${SIZES[@]}" --fields-from "$root/old-a6000"
    ;;
  h200)
    job_header
    run "$NEW" new-h200-fp32-tf32off --tf32 off "${SIZES[@]}" --fields-from "$root/old-2080ti"
    run "$NEW" new-h200-fp32 "${SIZES[@]}" --fields-from "$root/old-2080ti"
    ;;
  h200mix)
    job_header
    for p in fp16 bf16 fp16-heads bf16-heads; do run "$NEW" "new-h200-$p" --precision "$p"; done
    ;;
  compare)
    news=()
    for d in "$root"/*/; do d=${d%/}; [[ "$(basename "$d")" == old-2080ti || ! -s "$d/run.json" ]] || news+=("$d"); done
    "$NEW" -u "$code/port_frontend.py" compare --ref "$root/old-2080ti" --new "${news[@]}" \
      --out "$base/equivalence.json" --stills "$base/stills" --profile "$base/profile.json"
    ;;
  cancel)
    squeue -u "$USER" -h -o "%i %j" | awk '$2 ~ /^mrv-realook-port/ {print $1}' | xargs -r scancel
    ;;
  *) echo "usage: $0 selftest|submit|compare|cancel" >&2; exit 2 ;;
esac
