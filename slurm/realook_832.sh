#!/bin/bash
# Real-look sharpness rank 1 (council/PLAN-realook-sharpness.md): native 832x480 splat controls + 832x480 VACE.
# Same checkpoint (fit-warm3e5 update 3000, keep conditioning), --blend-windows stitched decode, fixed noise, 4 drives.
# Arms, one output folder per (arm, drive) so parallel jobs never share a timing.json:
#   base512      512x288 control -> 512x288 VACE (noise_seed0_a6000.pt)              shown x1.625 at display time
#   upscaled832  512x288 control letterboxed into the 832x480 camera -> 832x480 VACE (noise_seed0_832x480.pt)
#   native832    832x480 DrivingForward control (--chase-wh 832x480) -> 832x480 VACE (noise_seed0_832x480.pt)
# Camera at 832x480: same pose, 60 deg HFOV, square pixels, fx = fy = 720.533, (cx, cy) = (416, 240) (mrv/chase_wh.py).
#
# Login host, after copying the reviewed code into scripts_realook/ (and mrv/chase_wh.py into mrv/):
#   bash slurm/realook_832.sh submit          queues 7 jobs (ffgs, sprite, 4 x eval, compare) inside the 16-job cap
# Job modes (submitted by "submit"): ffgs | sprite | eval SCENE | compare
# Results: runs/realook/native832/compare/ -> pull to pulled/realook/native832/:
#   rsync -a mlp:mini-reality-view/runs/realook/native832/compare/ pulled/realook/native832/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-832
#SBATCH --time=4:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=damnii10,damnii11
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
run=runs/realook
out=$run/native832
code=scripts_realook
wh=832x480
ffgs832=$run/ffgs-clean-$wh
noise512=$run/noise_seed0_a6000.pt
noise832=$run/noise_seed0_$wh.pt
sprite512=$run/composite/sprite.npz
sprite832=$out/sprite_$wh.npz
ckpt=$run/fit-warm3e5/checkpoint-03000.pt
rev=ec4d2cb062b548996b179d493fdd05340de702a1
scenes=(scene-0234 scene-0043 scene-0396 scene-0285)
arms=(base512 upscaled832 native832)
mkdir -p "$out/tmp" logs
export TMPDIR="$PWD/$out/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/$code:$PWD/scripts:$PWD"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
# Keep conditioning with the default keep rule: nothing inherited from other real-look experiments.
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_CACHE MRV_DRIVES

child=
trap '[[ -n "$child" ]] && kill -USR1 "$child" 2>/dev/null; wait "$child"; exit 0' USR1
run_child() {  # forward the pre-timeout USR1 so the renderer stops between windows
  "$@" &
  child=$!
  wait "$child"
  child=
}

case "${1:-}" in
  ffgs)  # DrivingForward venv, 2080 Ti (the same GPU type as the 512 ffgs-clean export)
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    .venv/bin/python -m mrv.chase_wh
    .venv/bin/python "$code/ffgs_chase.py" --self-test
    .venv/bin/python "$code/vace_aligned.py" --self-test
    df=ext/DrivingForward/.venv/bin/python
    for size in 512x288 $wh; do  # one-tick smoke: render works, peak memory, coverage at each size
      "$df" "$code/ffgs_chase.py" --scene scene-0234 --tick 90 --clean --alpha --chase-wh "$size" \
        --out "$out/ffgs-smoke-$size"
    done
    if [[ -f "$ffgs832/timing.json" ]] && .venv/bin/python - "$ffgs832/timing.json" <<'EOF'
import json, sys
t = json.load(open(sys.argv[1]))
sys.exit(0 if t.get("chase_wh") == [832, 480] and t["crop_top"] == 0 and t["clean"]
         and {"scene-0234", "scene-0043", "scene-0396", "scene-0285"} <= set(t["drives"]) else 1)
EOF
    then
      echo "FFGS_EXISTS $ffgs832"
    else
      [[ -e "$ffgs832" ]] && { echo "refusing to overwrite incomplete $ffgs832; move it aside" >&2; exit 1; }
      run_child "$df" "$code/ffgs_chase.py" --out "$ffgs832" --full-alpha --clean --chase-wh "$wh"
    fi
    .venv/bin/python "$code/vace_aligned.py" --make-noise "$wh" --seed 0 --out "$noise832"
    ;;
  sprite)  # MetaDrive env: our car alone, rendered natively at 832x480 (and 512x288 to check the renderer)
    for size in 512x288 $wh; do
      envs/sim/bin/python "$code/path3_mesh_control.py" ego-sprite --wh "$size" --out "$out/sprite"
      .venv/bin/python "$code/realook_composite.py" sprite "$out/sprite/ego_$size.png" \
        "$out/sprite/ego_$size.matte.png" "$out/sprite_$size.npz"
    done
    .venv/bin/python "$code/realook_composite.py" self-test
    # The ego-only 512 render must reproduce the sprite in use, and the 832 one must land on it after the letterbox.
    .venv/bin/python "$code/realook_composite.py" check "$out/sprite_512x288.npz" "$sprite512"
    .venv/bin/python "$code/realook_composite.py" check "$sprite832" "$sprite512"
    ;;
  eval)  # .venv, A6000: three arms for one drive, same checkpoint and window rule
    scene="${2:?scene}"
    [[ " ${scenes[*]} " == *" $scene "* ]] || { echo "unknown drive $scene" >&2; exit 2; }
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    export MRV_DRIVES="$scene"
    common=(render --aligned-sim runs/vace_aligned/sim --first 22 --seed 0 --revision "$rev" --checkpoint "$ckpt"
            --blend-windows)
    for arm in "${arms[@]}"; do
      case "$arm" in
        base512) extra=(--ffgs-control "$run/ffgs-clean" --noise-file "$noise512") ;;
        upscaled832) extra=(--ffgs-control "$run/ffgs-clean" --render-wh "$wh" --control-mode upscaled512
                            --noise-file "$noise832") ;;
        native832) extra=(--ffgs-control "$ffgs832" --render-wh "$wh" --control-mode native --noise-file "$noise832") ;;
      esac
      echo "EVAL_ARM $arm $scene $(date -u +%H:%M:%S)"
      run_child .venv/bin/python -u "$code/train_vace_sim.py" "${common[@]}" "${extra[@]}" --out "$out/eval-$arm-$scene"
    done
    ;;
  compare)  # ego car per size, then side-by-side MP4s and detail crops
    for arm in "${arms[@]}"; do
      panels="$out/panels-$arm"
      mkdir -p "$panels"
      for scene in "${scenes[@]}"; do
        ln -sfn "$PWD/$out/eval-$arm-$scene/panels/$scene.mp4" "$panels/$scene.mp4"
      done
      sprite=$sprite832
      [[ "$arm" == base512 ]] && sprite=$sprite512
      .venv/bin/python "$code/realook_composite.py" video "$sprite" "$panels" "$out/composite-$arm"
    done
    .venv/bin/python "$code/realook_compare.py" --scenes "${scenes[@]}" --out "$out/compare" --blind \
      --arm base512="$out/composite-base512" --arm upscaled832="$out/composite-upscaled832" \
      --arm native832="$out/composite-native832"
    .venv/bin/python - "$out" "${scenes[@]}" <<'EOF'
import json, sys
from pathlib import Path
out, scenes = Path(sys.argv[1]), sys.argv[2:]
rows = {}
for arm in ("base512", "upscaled832", "native832"):
    for scene in scenes:
        rows[f"{arm} {scene}"] = json.loads((out / f"eval-{arm}-{scene}" / "timing.json").read_text())[scene]
(out / "compare" / "timing.json").write_text(json.dumps(rows, indent=2) + "\n")
for name, row in rows.items():
    print(f"TIMING {name} s/frame={row['seconds_per_accepted_frame']:.3f} windows={row['windows']}")
EOF
    ;;
  submit)  # login host only
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit runs on the login host" >&2; exit 2; }
    for marker in "$code/ffgs_chase.py:--chase-wh" "$code/train_vace_sim.py:--render-wh" \
                  "$code/vace_aligned.py:letterbox_upscale" "$code/realook_composite.py:def check" \
                  "$code/path3_mesh_control.py:def render_ego" "$code/realook_compare.py:def compare" \
                  "mrv/chase_wh.py:def k_full"; do
      grep -q -- "${marker#*:}" "${marker%%:*}" || { echo "deploy first: ${marker%%:*} lacks ${marker#*:}" >&2; exit 1; }
    done
    for path in "$ckpt" "$noise512" "$sprite512" "$run/ffgs-clean/timing.json"; do
      [[ -f "$path" ]] || { echo "missing $path" >&2; exit 1; }
    done
    if squeue -u "$USER" -h -o "%j" | grep -q '^mrv-realook-832-'; then
      echo "mrv-realook-832-* jobs are already queued" >&2; exit 1
    fi
    queued=$(squeue -u "$USER" -h -o "%Z" | grep -cx "$PWD" || true)
    if (( queued + 7 > 16 )); then
      echo "16-job cap: $queued project jobs queued, this chain needs 7" >&2; exit 1
    fi
    s() {  # no retries: an ambiguous receipt must be reconciled by hand, never resubmitted blindly
      sbatch --parsable --export=ALL --partition=Teaching "$@" slurm/realook_832.sh "${ARGS[@]}"
    }
    t2080=--gres=gpu:nvidia_geforce_rtx_2080_ti:1
    ta6000=--gres=gpu:nvidia_rtx_a6000:1
    ARGS=(ffgs);   ffgs=$(s $t2080 --cpus-per-task=4 --mem=32G --time=2:00:00 -J mrv-realook-832-ffgs)
    ARGS=(sprite); sprite=$(s $t2080 --cpus-per-task=4 --mem=16G --time=1:00:00 -J mrv-realook-832-sprite)
    evals=()
    for scene in "${scenes[@]}"; do
      ARGS=(eval "$scene")
      evals+=("$(s $ta6000 --cpus-per-task=4 --mem=64G --time=3:00:00 -d "afterok:$ffgs" \
                 -J "mrv-realook-832-eval-${scene#scene-}")")
    done
    deps=$(IFS=:; echo "${evals[*]}:$sprite")
    ARGS=(compare); compare=$(s $t2080 --cpus-per-task=4 --mem=32G --time=1:00:00 -d "afterok:$deps" \
                              -J mrv-realook-832-compare)
    echo "SUBMITTED ffgs=$ffgs sprite=$sprite evals=${evals[*]} compare=$compare"
    ;;
  *) echo "usage: $0 submit | ffgs | sprite | eval SCENE | compare" >&2; exit 2 ;;
esac
