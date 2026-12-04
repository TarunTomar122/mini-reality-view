#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%j.out
#SBATCH --signal=B:USR1@120
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
root="$PWD/runs/realook/live_distill/832x480"
code="${MRV_DISTILL_CODE:-$PWD/scripts_distill}"
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$code:$PWD/scripts_roll/v3:$PWD/scripts_drift/paired:$PWD/scripts_cft2:$PWD/scripts_realook:$PWD/scripts:$PWD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="$root/tmp-${SLURM_JOB_ID:-login}"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
mkdir -p "$TMPDIR" logs

run() {
    local child rc=0
    "$PWD/.venv/bin/python" -u "$code/live_distill.py" "$@" &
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
        stage="${2:?chase, bank or pilot}"
        shift 2
        name="mrv-live-distill-$stage"
        case "$stage" in
            chase) opts=(--gres=gpu:nvidia_geforce_rtx_2080_ti:1 --exclude=saxa,damnii10,damnii11 --time=02:00:00) ;;
            bank) opts=(--gres=gpu:h200_1g.18gb:1 --time=02:00:00 --requeue) ;;
            pilot)
                opts=(--gres=gpu:nvidia_rtx_a6000:1 --time=03:00:00 --requeue)
                ;;
            *) exit 2 ;;
        esac
        lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
        mkdir -p "$(dirname "$lock")"
        exec 9>>"$lock"
        flock -w 90 9
        queue=$(squeue -r -h -u "$USER" -o '%i %j')
        awk -v n="$name" '
            $2 ~ /^mrv-/ {count++}
            $2 ~ /^mrv-live-(drift|roll|distill)-/ {mine++}
            $2 == n {found=1}
            END {exit (count>=16 || mine>=3 || found)}
        ' <<< "$queue"
        touch "$root/jobs.tsv"
        id=$(sbatch --parsable --export="ALL,MRV_DISTILL_CODE=$code" --job-name="$name" \
            "${opts[@]}" "$code/realook_live_distill.sh" "$stage" "$@")
        echo "SUBMITTED $name ${id%%;*}"
        printf '%s\t%s\n' "$name" "${id%%;*}" >> "$root/jobs.tsv"
        ;;
    chase)
        shift
        unset PYTORCH_CUDA_ALLOC_CONF
        exec "$PWD/ext/DrivingForward/.venv/bin/python" -u "$code/live_distill_chase.py" "$@"
        ;;
    bank)
        shift
        run bank "$@"
        ;;
    pilot)
        for step in 150 300; do
            printf -v stamp '%05d' "$step"
            if [[ ! -s "$root/checkpoint-$stamp.pt" ]]; then
                run train --step "$step"
            fi
            [[ -s "$root/eval/00000/report.json" ]] || run eval --step 0
            [[ -s "$root/eval/$stamp/report.json" ]] || run eval --step "$step"
        done
        ;;
    self-test) run self-test ;;
    *) exit 2 ;;
esac
