#!/bin/bash
#SBATCH -w saxa
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=170G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH -J wan-s2
#SBATCH -o logs2/%x-%j.out
# PLAN-video Stage 2 TRAINING (scripts/train_wan_s2.py): causal 4-step student from ONE chosen S1 checkpoint; phase 1 warm start B
# on real train clips, then DMD with the critic 5:1, guidance 1.0, own-history lead-in, EMA 0.99 (the scored weights).
# The ONLY limit is the Slurm --time (<= 2 days): Slurm sends USR1 300 s before it, this shell forwards it, the trainer writes its
# rolling checkpoint at the next update boundary and exits 0 (WAN_S2_SIGNAL_STOP); resubmit the SAME line to continue (--resume
# is always passed; the trainer refuses a different recipe or teacher). No budget, ledger, forecast or test-suite step in here
# (the CPU tests / smoke run before, off the GPU: council/S2-launch.md). A non-finite loss stops with WAN_S2_NONFINITE (exit 5).
# Data: train drives only, staged with hash-on-copy to /disk/scratch/$USER/mrv_stage_<job> (mrv.wan_scratch C1-C3; removed on exit).
#   sbatch --export=ALL,S1_CKPT=runs/wan_s1/ckpt_12000.pt slurm/wan_s2_train.sh            [OUT=runs/wan_s2 default]
#   extra trainer flags after the script name, e.g.  sbatch --export=ALL,S1_CKPT=... slurm/wan_s2_train.sh --steps 4000
cd $HOME/mini-reality-view || exit 1
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MALLOC_ARENA_MAX=2
mkdir -p $TMPDIR logs2
PY=.venv/bin/python; J=${SLURM_JOB_ID:-manual}
S1=${S1_CKPT:?export S1_CKPT=<the chosen S1 checkpoint, e.g. runs/wan_s1/ckpt_12000.pt>}
OUT=${OUT:-runs/wan_s2}; MANIFEST=${MANIFEST:-data/wan_manifest_v1.json}
case $S1 in /dev/shm/*) echo "refused: never read /dev/shm"; exit 2 ;; esac
[ -s "$S1" ] || [ -s "$OUT/s1_teacher.pt" ] || { echo "S1 checkpoint $S1 missing"; exit 2; }
[ -s "$MANIFEST" ] || { echo "MANIFEST $MANIFEST missing"; exit 2; }
STAGE=$($PY -m mrv.wan_scratch path $J)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
sha256sum scripts/train_wan_s2.py mrv/wan_dmd.py mrv/wan_causal.py mrv/wan_cond.py mrv/wan_s2data.py mrv/wan_stage.py slurm/wan_s2_train.sh $MANIFEST
echo "S2 start $(date -u) on $(hostname) job $J s1=$S1 out=$OUT stage=$STAGE"
$PY -m mrv.wan_scratch sweep                                   # leftovers of finished jobs only (C2)
$PY -m mrv.wan_scratch free --min_gb 150 || { echo "S2: < 150 GB free on /disk/scratch for the stage"; exit 2; }   # C3
cleanup() { $PY -m mrv.wan_scratch rm "$STAGE"; }               # exactly this job's folder (C2)
trap cleanup EXIT
TPID=
on_sig() {
  if [ -n "$TPID" ] && kill -0 $TPID 2>/dev/null; then echo "forwarding $1 to trainer $TPID"; kill -$1 $TPID
  elif [ "$1" != USR1 ]; then cleanup; exit 143; fi
}
trap 'on_sig USR1' USR1
trap 'on_sig TERM' TERM
trap 'on_sig INT' INT
run_fg() {  # background + wait, so the shell can forward signals while the trainer runs
  "$@" & TPID=$!; local rc
  while :; do wait $TPID; rc=$?; kill -0 $TPID 2>/dev/null || break; done
  TPID=; return $rc
}
run_fg $PY scripts/train_wan_s2.py --s1_ckpt "$S1" --out "$OUT" --resume --manifest $MANIFEST --stage_dir "$STAGE" "$@"; rc=$?
$PY -m mrv.wan_scratch report "$STAGE" 2>/dev/null
echo "S2 end $(date -u) rc=$rc"
exit $rc
