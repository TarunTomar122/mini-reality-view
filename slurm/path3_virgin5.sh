#!/bin/bash
#SBATCH --partition=Teaching
#SBATCH --time=02:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run="$PWD/runs/path3_virgin5"
repo="$PWD"
frozen="$run/frozen"
empty="$PWD/runs/path3_empty_s2"
smoothed="$empty/unanchored-smooth/code"
mesh="$PWD/runs/path3_mesh_s2/code"
sealed="$PWD/runs/path3_s2/code-sealed"
export TMPDIR="$run/tmp" PATH3_ROOT="$run" PATH3_MESH_ROOT="$run"
export HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$smoothed:$empty/code-v2:$empty/code:$mesh/scripts:$mesh:$sealed/scripts:$sealed:$frozen:$repo:$repo/scripts"
mkdir -p "$TMPDIR" "$run/poses" "$run/val-sealed"
python="$PWD/.venv/bin/python"

mapfile -t scenes < <(/usr/bin/python3 -c 'import json, sys; s=json.load(open(sys.argv[1])); assert s["status"] == "frozen" and len(s["scenes"]) == 5; print(*s["scenes"], sep="\n")' "$run/selection.json")
[[ ${#scenes[@]} == 5 ]]
mode="$1"
case "$mode" in
  manifest)
    exec 9>"$run/manifest.lock"
    flock -n 9
    if [[ ! -s "$run/split.json" ]]; then
      PYTHONPATH="$repo:$repo/scripts" "$python" "$repo/scripts/path3_manifest.py" --out "$run" --scenes "${scenes[@]}"
    fi
    /usr/bin/python3 -c 'import json, sys; a,b=(json.load(open(p)) for p in sys.argv[1:]); assert a["scenes"] == b["scenes"]' "$run/selection.json" "$run/split.json"
    ;;
  controls)
    scene="${scenes[$SLURM_ARRAY_TASK_ID]}"
    printf '%s\n' "$scene" > "$run/$scene.txt"
    scenario=$(/usr/bin/python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["per_drive"][sys.argv[2]]["scenario_dir"])' "$run/split.json" "$scene")
    # M1's original key render and detector entry points. The renderer snapshots are staged before submission.
    envs/sim/bin/python "$frozen/sim_render.py" "$scenario" data/nuscenes_full v1.0-trainval "$run" \
      --split val --view tpv --keys_only --dense --full_replay --only "$scene"
    if [[ ! -s "$run/$scene-boxes.json" ]]; then
      (
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
        conda activate "$repo/envs/bev"
        cd bev/BEVFormer
        python "$frozen/bev_extract.py" --split val --scenes_file "$run/$scene.txt" \
          --fixed_calib --zero_canbus --no_prev --no_feats --workers 2 --out "$run" \
          --sweep_manifest "$run/stage1_manifest.json" --boxes_out "$run/$scene-boxes.json"
      )
    fi
    "$python" "$empty/code-v2/path3_control.py" --root "$run" --scenes "$run/$scene.txt" --road "$run/val-sealed/road"
    "$python" -m path3_virgin5 prepare "$scene"
    envs/sim/bin/python -m path3_virgin5 render "$scene"
    ;;
  model-a|signed)
    exec bash "$frozen/path3_m1.sh" "$mode"
    ;;
  evaluate)
    scene="${scenes[$SLURM_ARRAY_TASK_ID]}"
    "$python" -m path3_virgin5 rollout "$scene"
    exec "$python" -m path3_virgin5 score "$scene"
    ;;
  merge)
    exec "$python" -m path3_virgin5 merge
    ;;
  *)
    exit 2
    ;;
esac
