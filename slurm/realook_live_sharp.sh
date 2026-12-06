#!/bin/bash
# Live sharpness arms: short continuations of the scale main arm (live_distill2 arm-main) with extra terms, and the
# sharpness / colour metrics. Code lives in scripts_sharp/ on the cluster (the running distill2 arms use
# scripts_distill2/, which this never touches).
#
#   slurm/realook_live_sharp.sh submit arm NAME [trainer flags]       # A6000, 55 min resumable slices
#   slurm/realook_live_sharp.sh submit metrics CKPT_ROOT STEP OUT     # sharpness / colour metrics of one checkpoint
#   MRV_UNTIL=200 (default) is the update the arm trains to; its evals then run in a 2 h job it submits itself.
#SBATCH --partition=Teaching
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%A.out
#SBATCH --signal=B:USR1@180
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
data="$PWD/runs/realook/live_distill2/832x480"
root="$PWD/runs/realook/live_sharp/832x480"
code="${MRV_SHARP_CODE:-$PWD/scripts_sharp}"
export HF_HOME="$PWD/hf" TORCH_HOME="$PWD/hf/torch" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$code:$PWD/scripts_roll/v3:$PWD/scripts_drift/paired:$PWD/scripts_cft2:$PWD/scripts_realook:$PWD/scripts:$PWD"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8
export TMPDIR="$root/tmp-${SLURM_JOB_ID:-login}"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
mkdir -p "$TMPDIR" logs
py="$PWD/.venv/bin/python"
until="${MRV_UNTIL:-200}"

run() {   # run a python entry point; USR1 asks it to save and exit 75, which requeues this job
    local child rc=0
    "$py" -u "$@" &
    child=$!
    # A model load cannot always stop in time, so also requeue 90 s later (Slurm never requeues a TIMEOUT).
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

submit() {   # submit NAME TIME STAGE ARGS...: at most 16 mrv-* jobs overall and 4 mrv-sharp-* jobs
    local name="$1" time="$2"
    shift 2
    queue=$(squeue -r -h -u "$USER" -o '%i %j')
    awk -v n="$name" '
        $2 ~ /^mrv-/ {count++}
        $2 ~ /^mrv-sharp-/ {mine++}
        $2 == n {found=1}
        END {exit (count + 1 > 16 || mine + 1 > 4 || found)}
    ' <<< "$queue" || { echo "REFUSED: job cap (16 mrv-*, 4 mrv-sharp-*) or $name already queued"; return 1; }
    id=$(sbatch --parsable --export="ALL,MRV_SHARP_CODE=$code,MRV_UNTIL=$until" --job-name="$name" \
        --gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=4 --mem=48G --time="$time" --requeue \
        "$code/realook_live_sharp.sh" "$@")
    echo "SUBMITTED $name ${id%%;*}"
    mkdir -p "$root"
    printf '%s\t%s\t%s\n' "$name" "${id%%;*}" "$*" >> "$root/jobs.tsv"
}

case "${1:-}" in
    submit)
        stage="${2:?arm or metrics}"
        shift 2
        case "$stage" in
            arm)
                # A full-Wan viewer arm must name its passing probe; without it the trainer would run ordinary training.
                if [[ "${1:?arm name}" == wanviewer* && " $* " != *" --wan-viewer-probe "* ]]; then
                    echo "REFUSED: arm $1 needs --wan-viewer-probe PASS.json"; exit 1
                fi
                submit "mrv-sharp-$1" 00:55:00 arm "$@" ;;
            metrics) submit "mrv-sharp-metrics-$(basename "${3:?out}")" 00:55:00 metrics "$@" ;;
            steps) submit "mrv-sharp-steps-${1:?name}" 00:55:00 steps "$@" ;;
            weave) submit "mrv-sharp-weave" 00:55:00 weave "$@" ;;
            weavetae) submit "mrv-sharp-weavetae" 00:55:00 weavetae "$@" ;;
            texprobe) submit "mrv-sharp-texprobe" 00:55:00 texprobe "$@" ;;
            pair) submit "mrv-sharp-pair" 00:55:00 pair "$@" ;;
            wanfreeze) submit "mrv-sharp-wanfreeze" 02:00:00 wanfreeze "$@" ;;
            wanprobe) submit "mrv-sharp-wanprobe" 00:55:00 wanprobe "$@" ;;
            viewer) submit "mrv-sharp-viewer-${1:?freeze or score}-${3:-}" 00:55:00 viewer "$@" ;;
            selftest)
                id=$(sbatch --parsable --export="ALL,MRV_SHARP_CODE=$code" --job-name=mrv-sharp-selftest \
                    --cpus-per-task=4 --mem=16G --time=00:20:00 "$code/realook_live_sharp.sh" selftest)
                echo "SUBMITTED mrv-sharp-selftest $id" ;;
            *) exit 2 ;;
        esac
        ;;
    arm)
        name="${2:?arm name}"
        shift 2
        arm="$root/arm-$name"
        trainer=("$code/live_distill.py" --root "$arm" --data-root "$data" --audit "$data/data_audit.json")
        printf -v stamp '%05d' "$until"
        [[ -s "$arm/checkpoint-$stamp.pt" ]] || run "${trainer[@]}" train --step "$until" "$@"
        [[ -s "$arm/sharp/$stamp/sharp.json" ]] || \
            run "$code/live_sharp_eval.py" run --ckpt-root "$arm" --step "$until" --out "$arm/sharp/$stamp"
        # Gates (standard 0234/0043 eval with swaps, shadow and causality; held-out drives) in one 2 h job.
        sbatch --parsable --export="ALL,MRV_SHARP_CODE=$code,MRV_UNTIL=$until" --job-name="mrv-sharp-$name-eval" \
            --gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=4 --mem=48G --time=02:00:00 --requeue \
            "$code/realook_live_sharp.sh" gates "$name" "$@"
        ;;
    gates)
        name="${2:?arm name}"
        shift 2
        arm="$root/arm-$name"
        trainer=("$code/live_distill.py" --root "$arm" --data-root "$data" --audit "$data/data_audit.json")
        printf -v stamp '%05d' "$until"
        # Paired swaps are judged against update 0: the pilot's held-out update-0 report (same cft2 update-0 LoRA
        # that every distill2 arm starts from).
        mkdir -p "$arm/heldout_eval/00000"
        [[ -s "$arm/heldout_eval/00000/report.json" ]] || \
            cp "$data/heldout_eval/pilot/00000/report.json" "$arm/heldout_eval/00000/report.json"
        [[ -s "$arm/heldout_eval/$stamp/report.json" ]] || \
            run "$code/live_distill2_eval.py" --ckpt-root "$arm" --out "$arm/heldout_eval" --step "$until"
        "$py" "$code/live_distill2_eval.py" --verdict --out "$arm/heldout_eval" > "$arm/heldout_eval/verdict.json"
        [[ -s "$arm/eval/$stamp/report.json" ]] || run "${trainer[@]}" eval --step "$until" "$@"
        ;;
    viewer)   # primary viewer measure: viewer freeze OUT | viewer score OUT --label L --ckpt ROOT:STEP [--check-determinism]
        shift
        run "$code/live_viewer_tiles.py" "$@"
        ;;
    pair)   # paired two-decoder check: pair OUT --ckpt LABEL=ROOT:STEP ... [--drives ...]
        shift
        run "$code/live_decoder_pair.py" "$@"
        ;;
    texprobe)   # memory / tile probe of the corrected texture term: texprobe OUT CKPT
        shift
        run "$code/live_texture_probe.py" "$@"
        ;;
    weavetae)   # does the tiny decoder show the weave: weavetae OUT CKPT_ROOT STEP
        shift
        run "$code/live_weave_tae.py" "$@"
        ;;
    selftest)   # CPU self-tests (never on the login node)
        export CUDA_VISIBLE_DEVICES=""
        "$py" -u "$code/live_distill.py" self-test --root "$TMPDIR/selftest"
        "$py" -u "$code/live_sharp_eval.py" self-test
        "$py" -u "$code/live_viewer_tiles.py" self-test
        "$py" -u "$code/live_decoder_pair.py" --self-test
        "$py" -u "$code/live_wan_viewer.py" self-test
        ;;
    wanfreeze)   # full-Wan viewer pilot: training tile manifest (wanfreeze OUT)
        shift
        run "$code/live_wan_viewer.py" freeze-train "$@"
        ;;
    wanprobe)   # full-Wan viewer pilot: one disposable update (wanprobe OUT --manifest M --init CKPT)
        shift
        run "$code/live_wan_viewer.py" probe "$@"
        ;;
    weave)   # inference-only weave tests: weave OUT [--ckpt LABEL=ROOT:STEP ...]
        out="${2:?out}"
        shift 2
        run "$code/live_weave.py" "$out" "$@"
        ;;
    metrics)
        ckpt="${2:?checkpoint root}" step="${3:?step}" out="${4:?out}"
        shift 4
        [[ -s "$out/sharp.json" ]] || run "$code/live_sharp_eval.py" run --ckpt-root "$ckpt" --step "$step" --out "$out" "$@"
        ;;
    steps)   # inference-only schedule screen: steps NAME CKPT_ROOT STEP OUT_BASE, two schedules in one job
        ckpt="${3:?checkpoint root}" step="${4:?step}" base="${5:?out base}"
        for sched in "1000 500 250" "1000 750 500 250"; do
            out="$base/later-${sched// /-}"
            # shellcheck disable=SC2086
            [[ -s "$out/sharp.json" ]] || run "$code/live_sharp_eval.py" run --ckpt-root "$ckpt" --step "$step" --out "$out" \
                --save scene-0234:0 scene-0043:0 scene-0016:0 --later $sched
        done
        ;;
    *) exit 2 ;;
esac
