#!/bin/bash
# Owner picture, OFF the S1 ledger: render 3 overfit clips' drives with the overfit checkpoint, then cut the clips into one MP4.
#   sbatch --gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=4 --mem=48G --time=1:30:00 -J ovf-vid -o logs2/%x-%j.out slurm/overfit_clips_video.sh
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
O=runs/overfit_vid; mkdir -p $O $TMPDIR; printf "scene-0684\nscene-0402\nscene-0192\n" > $O/drives.txt
.venv/bin/python scripts/wan_rollout.py --ckpt runs/wan_ctest_overfit_3757187/ckpt.pt --split train --lists data/temporal_lists.json \
  --drive_list $O/drives.txt --seeds 0 --max_ticks 180 --ledger '' --sd_lat 0 --allow_inert --out $O/roll || exit $?
.venv/bin/python scripts/overfit_clips_video.py --run runs/wan_ctest_overfit_3757187 --roll $O/roll --out $O/overfit_clips.mp4
