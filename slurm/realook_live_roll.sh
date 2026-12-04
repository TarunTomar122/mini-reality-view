#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
root="$PWD/runs/realook/live_roll/832x480"
code="${MRV_ROLL_CODE:-$PWD/scripts_roll}"
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$code:$PWD/scripts_drift:$PWD/scripts_cft2:$PWD/scripts_realook:$PWD/scripts:$PWD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="$root/tmp-${SLURM_JOB_ID:-login}"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
mkdir -p "$TMPDIR" logs

run() {
    local child rc=0
    "$PWD/.venv/bin/python" -u "$code/live_roll.py" "$@" &
    child=$!
    trap 'kill -USR1 "$child" 2>/dev/null || true' USR1
    wait "$child" || rc=$?
    if (( rc == 138 )); then
        rc=0
        wait "$child" || rc=$?
    fi
    trap - USR1
    if (( rc == 75 )); then
        scontrol requeue "${SLURM_JOB_ID:?}"
        exit 0
    fi
    return "$rc"
}

case "${1:-}" in
    submit)
        stage="${2:?audit or pilot}"
        name="mrv-live-roll-$stage"
        case "$stage" in
            audit) alloc=(--time=00:30:00 --exclude=saxa) ;;
            pilot)
                [[ -s "$root/data_audit.json" ]]
                alloc=(--gres=gpu:nvidia_rtx_a6000:1 --time=03:00:00 --requeue)
                ;;
            *) exit 2 ;;
        esac
        lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
        mkdir -p "$(dirname "$lock")"
        exec 9>>"$lock"
        flock -w 90 9
        queue=$(squeue -r -h -u "$USER" -o '%i %j')
        awk -v n="$name" '$2 ~ /^mrv-/ {count++} $2 == n {found=1} END {exit (count>=16 || found)}' <<< "$queue"
        touch "$root/jobs.tsv"
        id=$(sbatch --parsable --export="ALL,MRV_ROLL_CODE=$code" --job-name="$name" \
            "${alloc[@]}" "$code/realook_live_roll.sh" "$stage")
        echo "SUBMITTED $name ${id%%;*}"
        printf '%s\t%s\n' "$name" "${id%%;*}" >> "$root/jobs.tsv"
        ;;
    audit|self-test) run "$1" ;;
    pilot)
        for step in 0 150 300; do
            printf -v stamp '%05d' "$step"
            if [[ ! -s "$root/checkpoint-$stamp.pt" ]]; then
                run train
            fi
            [[ -s "$root/eval/$stamp/report.json" ]] || run eval --step "$step"
        done
        ;;
    *) exit 2 ;;
esac
