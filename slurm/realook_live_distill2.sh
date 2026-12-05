#!/bin/bash
# Scale run of the live distillation (128 chase drives) and its data jobs. Code lives in scripts_distill2/ on the
# cluster so the pilot's scripts_distill/ copy is never touched.
#
#   slurm/realook_live_distill2.sh submit audit                 # CPU, 8 cores
#   slurm/realook_live_distill2.sh submit chase N [--heldout-first]   # N work-stealing 2080 Ti workers
#   slurm/realook_live_distill2.sh submit bank N                # N work-stealing h200_1g.18gb workers
#   slurm/realook_live_distill2.sh submit scale [trainer flags] # A6000, 2 h resumable slices (NOT auto-submitted)
#   slurm/realook_live_distill2.sh submit heldout CKPT_ROOT OUT_ROOT STEP...   # A6000 held-out eval only
#SBATCH --partition=Teaching
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --signal=B:USR1@180
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
root="$PWD/runs/realook/live_distill2/832x480"
code="${MRV_DISTILL_CODE:-$PWD/scripts_distill2}"
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$code:$PWD/scripts_roll/v3:$PWD/scripts_drift/paired:$PWD/scripts_cft2:$PWD/scripts_realook:$PWD/scripts:$PWD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="$root/tmp-${SLURM_JOB_ID:-login}-${SLURM_ARRAY_TASK_ID:-0}"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
mkdir -p "$TMPDIR" logs
py="$PWD/.venv/bin/python"

run() {   # run a python entry point; USR1 asks it to save and exit 75, which requeues this job
    local child rc=0
    "$py" -u "$@" &
    child=$!
    # Ask the child to save and exit 75. A model load or an eval cannot always stop in time, so also requeue the
    # job 90 s later; otherwise Slurm ends it as TIMEOUT and never requeues it.
    trap 'kill -USR1 "$child" 2>/dev/null || true; (sleep 90; scontrol requeue "${SLURM_JOB_ID:?}") &' USR1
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

arm="${MRV_ARM:-main}"   # one training folder per arm; all arms share the audit, chase controls and teacher bank
train_root="$root/arm-$arm"
trainer=("$code/live_distill.py" --root "$train_root" --data-root "$root" --audit "$root/data_audit.json")

case "${1:-}" in
    submit)
        stage="${2:?audit, chase, bank, scale or heldout}"
        shift 2
        name="mrv-live-distill2-$stage"
        [[ "$stage" == scale ]] && name="$name-${MRV_ARM:-main}"
        tasks=1
        case "$stage" in
            audit) opts=(--cpus-per-task=8 --mem=48G --time=02:00:00) ;;
            chase)
                tasks="${1:?worker count}"; shift
                opts=(--gres=gpu:nvidia_geforce_rtx_2080_ti:1 --exclude=saxa,damnii10,damnii11 --time=02:00:00
                      --requeue --array=0-$((tasks - 1)))
                ;;
            bank)
                tasks="${1:?worker count}"; shift
                # h200_1g.18gb only: the joined-CausVid teacher needs a 7.7 GiB buffer and runs out of memory on a 2080 Ti.
                opts=(--gres=gpu:h200_1g.18gb:1 --time=02:00:00 --requeue --array=0-$((tasks - 1)))
                ;;
            scale)
                # Refuse until the 128 chase + 128 photo teacher latents and the held-out bank are final.
                "$py" "$code/live_distill2_bank.py" --check-ready || exit 1
                opts=(--gres=gpu:nvidia_rtx_a6000:1 --time=02:00:00 --requeue)
                ;;
            heldout) opts=(--gres=gpu:nvidia_rtx_a6000:1 --time=02:00:00 --requeue) ;;
            *) exit 2 ;;
        esac
        lock="${MRV_SUBMIT_LOCK:-$HOME/.cache/mrv-slurm-submit.lock}"
        mkdir -p "$(dirname "$lock")"
        exec 9>>"$lock"
        flock -w 90 9
        queue=$(squeue -r -h -u "$USER" -o '%i %j')
        # At most 16 mrv-* jobs overall and 6 of this run's jobs (array tasks counted), one scale run at a time.
        awk -v n="$name" -v add="$tasks" '
            $2 ~ /^mrv-/ {count++}
            $2 ~ /^mrv-live-distill2-/ {mine++}
            $2 == n && n ~ /-scale-/ {found=1}
            END {exit (count + add > 16 || mine + add > 6 || found)}
        ' <<< "$queue" || { echo "REFUSED: job cap (16 mrv-*, 6 distill2) or scale run already queued"; exit 1; }
        mkdir -p "$root"
        read -r -a extra <<< "${MRV_SBATCH_EXTRA:-}"   # e.g. MRV_SBATCH_EXTRA="--dependency=afterok:123"
        id=$(sbatch --parsable --export="ALL,MRV_DISTILL_CODE=$code,MRV_ARM=${MRV_ARM:-main}" --job-name="$name" \
            "${opts[@]}" "${extra[@]}" "$code/realook_live_distill2.sh" "$stage" "$@")
        echo "SUBMITTED $name ${id%%;*} tasks=$tasks"
        printf '%s\t%s\t%s\n' "$name" "${id%%;*}" "$*" >> "$root/jobs.tsv"
        ;;
    audit)
        shift
        exec "$py" -u "$code/live_distill2_audit.py" "$@"
        ;;
    chase)
        shift
        unset PYTORCH_CUDA_ALLOC_CONF
        exec "$PWD/ext/DrivingForward/.venv/bin/python" -u "$code/live_distill2_chase.py" "$@"
        ;;
    bank)
        shift
        run "$code/live_distill2_bank.py" "$@"
        ;;
    scale)
        shift
        flags=("$@")
        for step in 150 300; do
            printf -v stamp '%05d' "$step"
            if [[ ! -s "$train_root/checkpoint-$stamp.pt" ]]; then
                run "${trainer[@]}" train --step "$step" "${flags[@]}"
            fi
            [[ -s "$train_root/eval/00000/report.json" ]] || run "${trainer[@]}" eval --step 0 "${flags[@]}"
            [[ -s "$train_root/eval/$stamp/report.json" ]] || run "${trainer[@]}" eval --step "$step" "${flags[@]}"
        done
        for step in 0 150 300; do
            printf -v stamp '%05d' "$step"
            [[ -s "$train_root/heldout_eval/$stamp/report.json" ]] || \
                run "$code/live_distill2_eval.py" --ckpt-root "$train_root" --out "$train_root/heldout_eval" --step "$step"
        done
        "$py" "$code/live_distill2_eval.py" --verdict --out "$train_root/heldout_eval" | tee "$train_root/heldout_eval/verdict.json"
        ;;
    heldout)
        shift
        ckpt="${1:?checkpoint root}" out="${2:?output root}"
        shift 2
        for step in "$@"; do
            printf -v stamp '%05d' "$step"
            [[ -s "$out/$stamp/report.json" ]] || \
                run "$code/live_distill2_eval.py" --ckpt-root "$ckpt" --out "$out" --step "$step"
        done
        "$py" "$code/live_distill2_eval.py" --verdict --out "$out" | tee "$out/verdict.json"
        ;;
    *) exit 2 ;;
esac
