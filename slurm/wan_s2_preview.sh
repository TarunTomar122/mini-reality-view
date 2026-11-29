#!/bin/bash
#SBATCH --gres=gpu:nvidia_geforce_rtx_2080_ti:1
#SBATCH --exclude=damnii10,damnii11
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH -J s2-preview
#SBATCH -o logs2/%x-%j.out
# Owner PREVIEW video of one Stage-2 checkpoint (no verdict, no gate): one continuous causal rollout per dev drive (8 s = 20 planes,
# longer than a training window), real cameras | key | model. 2080 Ti, never training's slice. damnii10 / damnii11 are the SRM thread's.
# Arg 1 = a COPIED checkpoint (cp runs/wan_s2/ckpt_<k>.pt runs/previews/wan_s2/), arg 2 = output folder; further args go to
# scripts/wan_s2_preview.py (e.g. --weights student --seconds 12 --drives scene-a,scene-b).
#   sbatch -J s2prev-u1250 slurm/wan_s2_preview.sh runs/previews/wan_s2/ckpt_1250.pt runs/previews/wan_s2
cd $HOME/mini-reality-view || exit 1
CK=${1:?copied checkpoint path}; OUT=${2:?output folder}; shift 2
case $CK in /dev/shm/*) echo "refused: never read /dev/shm"; exit 2 ;; esac
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
mkdir -p "$OUT" $TMPDIR logs2
echo "S2 PREVIEW job ${SLURM_JOB_ID:-manual} on $(hostname) ckpt $CK -> $OUT"
exec .venv/bin/python scripts/wan_s2_preview.py --ckpt "$CK" --out_dir "$OUT" "$@"
