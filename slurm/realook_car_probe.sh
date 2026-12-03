#!/bin/bash
# Real-look car-clarity probe, Step 1 (scripts/realook_car_probe.py). Camera-only car masks (BEVFormer on causal
# six-camera rigs + our causal tracker), 3-zone VACE conditioning, five arms on the exact realook baseline settings
# (u3000 = runs/realook/fit-warm3e5/checkpoint-03000.pt, fixed A6000 noise, joined windows, stitched decode, ego paste).
#
# Code on mlp (upload by hand, nothing else is touched):
#   scripts_carprobe/realook_car_probe.py      <- scripts/realook_car_probe.py
#   scripts_carprobe/path3_mesh_control.py     <- scripts/path3_mesh_control.py (repo version: track_frames, matte_pass;
#                                                 mlp's scripts/ copy is older and stays untouched)
#   slurm/realook_car_probe.sh                 <- this file
# The baseline code (vace_aligned.py, train_vace_sim.py, ffgs_chase.py, realook_composite.py) is read from
# scripts_realook/, exactly as slurm/realook.sh eval does.
#
# Usage (login node, from ~/mini-reality-view):
#   bash slurm/realook_car_probe.sh submit      chain: prep (2080 Ti) -> mesh (2080 Ti) -> render (A6000, + report)
#   bash slurm/realook_car_probe.sh selftest    CPU self-test with the cluster .venv
#   bash slurm/realook_car_probe.sh cancel      scancel only this user's mrv-realook-carprobe-* jobs
# Stages (run inside the jobs; also resubmittable one by one with the same sbatch flags as `submit`):
#   prep    causal manifest -> BEVFormer boxes (skipped if present) -> tracks
#   mesh    Panda3D meshes in the FF-GS chase frame -> hints + alignment sheets
#   render  five arms -> report (side-by-side MP4s, car crops)          report  report only
# Optional env: MRV_PROBE_ARGS (extra flags for every python stage, e.g. "--box-dilate-px 6 --with-pedestrians"),
#   MRV_PROBE_ARMS (subset of: baseline b1_u3000_splat b2_base_splat c1_base_mesh3d c2_u3000_mesh3d).
# Pull: rsync -a mlp:mini-reality-view/runs/realook/car_probe/report/ pulled/realook/car_probe/
#SBATCH --partition=Teaching
#SBATCH --job-name=mrv-realook-carprobe
#SBATCH --time=04:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=damnii10,damnii11
#SBATCH --signal=B:USR1@120
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mini-reality-view}"
umask 077
root="$(realpath -m runs/realook/car_probe)"
code="$PWD/scripts_carprobe"
mkdir -p "$root/tmp" logs
export TMPDIR="$root/tmp" HF_HOME="$PWD/hf" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$code:$PWD/scripts_realook:$PWD/scripts:$PWD"
threads="${SLURM_CPUS_PER_TASK:-2}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
# The baseline keep rule must not be changed by an inherited variable (the probe refuses these too).
unset MRV_REPAINT MRV_ALPHA_THRESHOLD MRV_COVER_ERODE MRV_TEXT MRV_NEG MRV_CFG MRV_TEXT_REGION MRV_DRIVES MRV_NOISE
read -r -a extra <<< "${MRV_PROBE_ARGS:-}"
arms=()
if [[ -n "${MRV_PROBE_ARMS:-}" ]]; then read -r -a arms <<< "--arms ${MRV_PROBE_ARMS}"; fi
scenes=(scene-0234 scene-0043)
probe() { .venv/bin/python -u "$code/realook_car_probe.py" "$@" --root "$root" "${extra[@]}"; }

need_code() {
  for f in realook_car_probe.py path3_mesh_control.py; do
    [[ -s "$code/$f" ]] || { echo "missing $code/$f (upload it first)" >&2; exit 2; }
  done
}

case "${1:-}" in
  submit)
    need_code
    [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "submit from the login node" >&2; exit 2; }
    common=(--parsable --export=ALL --partition=Teaching --exclude=damnii10,damnii11)
    prep=$(sbatch "${common[@]}" -J mrv-realook-carprobe-prep --gres=gpu:nvidia_geforce_rtx_2080_ti:1 \
      --cpus-per-task=4 --mem=48G --time=02:00:00 slurm/realook_car_probe.sh prep)
    mesh=$(sbatch "${common[@]}" -J mrv-realook-carprobe-mesh --dependency=afterok:"$prep" \
      --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --cpus-per-task=2 --mem=24G --time=01:30:00 slurm/realook_car_probe.sh mesh)
    render=$(sbatch "${common[@]}" -J mrv-realook-carprobe-render --dependency=afterok:"$mesh" \
      --gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=4 --mem=64G --time=04:00:00 slurm/realook_car_probe.sh render)
    echo "SUBMITTED prep=$prep mesh=$mesh render=$render (logs/mrv-realook-carprobe-*-<id>.out)"
    ;;
  selftest)
    need_code
    .venv/bin/python -u "$code/realook_car_probe.py" self-test
    ;;
  cancel)
    squeue -h -u "$USER" -o "%i %j" | awk '$2 ~ /^mrv-realook-carprobe-/ {print $1}' | xargs -r scancel
    ;;
  prep)
    need_code
    probe self-test
    probe manifest
    missing=()
    for s in "${scenes[@]}"; do
      if [[ ! -s "$root/boxes/$s-boxes.json" ]]; then missing+=("$s"); fi
    done
    if (( ${#missing[@]} )); then
      # Camera-only BEVFormer on each tick's six causal exposures: fixed rig calibration (no recorded ego poses),
      # zeroed CAN bus, no previous BEV (single frame), boxes only. Both drives are in the nuScenes train split.
      mkdir -p "$root/boxes"
      printf '%s\n' "${missing[@]}" > "$root/bev_scenes.txt"
      (
        set +u
        source "$HOME/miniconda3/etc/profile.d/conda.sh"
        conda activate "$PWD/envs/bev"
        set -u
        export PYTHONPATH="$PWD"
        cd bev/BEVFormer
        python ../../scripts/bev_extract.py --split train --scenes_file "$root/bev_scenes.txt" \
          --fixed_calib --zero_canbus --no_prev --no_feats --workers 2 --out "$root/boxes" \
          --sweep_manifest "$root/stage1_manifest.json" --boxes_out "$root/boxes" --boxes_per_scene
      )
    fi
    for s in "${scenes[@]}"; do
      if [[ ! -s "$root/boxes/$s-boxes.json" ]]; then echo "no boxes for $s" >&2; exit 1; fi
    done
    probe tracks
    ;;
  mesh)
    need_code
    envs/sim/bin/python -u "$code/realook_car_probe.py" mesh --root "$root" "${extra[@]}"
    probe hints
    ;;
  render)
    need_code
    reference=()
    for s in "${scenes[@]}"; do
      f="runs/realook/eval-warm3e5-03000-blend-scene-${s#scene-}/rgb/${s}_s0.pt"
      if [[ -s "$f" ]]; then reference+=("$f"); fi
    done
    .venv/bin/python -u "$code/realook_car_probe.py" render --root "$root" "${arms[@]}" \
      --reference "${reference[@]}" "${extra[@]}" &
    pid=$!
    trap 'kill -USR1 "$pid"; wait "$pid"; exit 0' USR1
    wait "$pid"
    probe report "${arms[@]}"
    ;;
  report)
    need_code
    probe report "${arms[@]}"
    ;;
  *) echo "usage: $0 submit|selftest|cancel|prep|mesh|render|report" >&2; exit 2 ;;
esac
