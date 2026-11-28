#!/bin/bash
#SBATCH --signal=B:USR1@300
export MRV_ALLOC_T0=$(date +%s.%N)
# S1 resume CONTROL (council/s1-resume-r1-swap-astra.md, -swap-fable.md; signed council/s1-resume-r1-sign-astra.md + amendment): ONE
# slice allocation, the FROZEN trainer and checker as they are, new ctest dirs only (the old legs of 3757188 stay untouched):
#   A1, A2 : two straight 16-update runs, the exact frozen resume-test recipe (--resume_test --kind resume_test --steps 16
#            --save_every 8 --val_every 0) + --save_at 8,16 (outside the recipe and the gate key) so each keeps ckpt_8.pt
#   sha256 : of both step-8 files -> runs/wan_resume_control_<job>/step8.sha256
#   R      : scripts/wan_restore_check.py restore on A1's ckpt_8.pt (fresh process; bitwise by name); not bitwise -> stop here
#   F1..F4 : four fresh processes, each --resume from a byte COPY of A1's ckpt_8.pt (sha-checked) to update 16 (--save_at 16)
#   U9     : scripts/wan_restore_check.py update9 (forks' update-9 batch hash / lr vs each other, old leg B, the warm-up formula)
# Same staging (one stage-in, re-hashed on reuse by every later trainer process of this job), MICRO=1 GRAD_CKPT=0 (the re-time
# selection; the trainer refuses anything else), manifest and gate key as the signed setting; ONE outer heartbeat charges the
# whole allocation to the S1 ledger (kind alloc_resume_control). The verdict (frozen checker on every pair, uncapped summary,
# the frozen checker appends the plain PASS only when everything passes) runs afterwards on CPU:
#   M=$(.venv/bin/python -m mrv.wan_stage need --manifest data/wan_manifest_v1.json --no_dev)      # ~170G
#   sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=2:00:00 -J wan-resctl -o logs2/%x-%j.out \
#          slurm/wan_resume_control.sh
#   sbatch -d afterany:<that job> --cpus-per-task=4 --mem=32G --time=0:45:00 -J wan-resvd -o logs2/%x-%j.out \
#          slurm/py.sbatch scripts/wan_resume_control_verdict.py --job <that job>
# Refuses to start unless the four control files are pinned in council/FREEZE-s1.md (Neon-verified).
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MALLOC_ARENA_MAX=2
mkdir -p $TMPDIR logs2
PY=.venv/bin/python; J=${SLURM_JOB_ID:-manual}; LEDGER=runs/wan_s1_ledger.jsonl
MANIFEST=${MANIFEST:-data/wan_manifest_v1.json}; export MRV_MANIFEST=$MANIFEST
MICRO=${MICRO:-1}; GRAD_CKPT=${GRAD_CKPT:-0}
OLD=${OLD:-3757188}
[ -s "$MANIFEST" ] || { echo "MANIFEST $MANIFEST missing"; exit 2; }
for f in scripts/wan_restore_check.py scripts/wan_resume_summary.py scripts/wan_resume_control_verdict.py mrv/wan_resume_ctl.py; do
  grep -q "$(sha256sum $f | cut -d' ' -f1)  $f" council/FREEZE-s1.md || { echo "RESUME_CONTROL refused: $f not pinned in council/FREEZE-s1.md"; exit 2; }
done
[ -s runs/wan_ctest_resB_$OLD/log.jsonl ] || { echo "old leg B log runs/wan_ctest_resB_$OLD/log.jsonl missing (update-9 reference)"; exit 2; }
STAGE=/dev/shm/mrv_$J
O=runs/wan_resume_control_$J; mkdir -p $O
A1=runs/wan_ctest_ctlA1_$J; A2=runs/wan_ctest_ctlA2_$J
for d in $A1 $A2 runs/wan_ctest_ctlF{1,2,3,4}_$J; do [ -e $d ] && { echo "$d exists: refusing to reuse"; exit 2; }; done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
sha256sum scripts/train_wan_teacher.py scripts/wan_resume_check.py scripts/wan_restore_check.py scripts/wan_resume_summary.py \
          scripts/wan_resume_control_verdict.py mrv/wan_resume_ctl.py slurm/wan_resume_control.sh $MANIFEST
echo "start $(date -u) on $(hostname) resume control micro=$MICRO grad_ckpt=$GRAD_CKPT manifest=$MANIFEST stage=$STAGE"
$PY -m mrv.wan_stage memcheck --manifest $MANIFEST --no_dev || { echo "memory request too small for the stage-in"; exit 9; }
export WAN_LEDGER_OUTER=1
$PY -m mrv.wan_plan beat $LEDGER alloc_resume_control & BEAT=$!
stop_beat() { kill -TERM $BEAT 2>/dev/null; wait $BEAT 2>/dev/null; }
cleanup() { stop_beat; [ -n "$STAGE" ] && rm -rf "$STAGE"; }
trap cleanup EXIT
TPID=
on_sig() {
  if [ -n "$TPID" ] && kill -0 $TPID 2>/dev/null; then echo "forwarding $1 to $TPID"; kill -$1 $TPID
  elif [ "$1" != USR1 ]; then cleanup; exit 143; fi
}
trap 'on_sig USR1' USR1
trap 'on_sig TERM' TERM
trap 'on_sig INT' INT
run_fg() { "$@" & TPID=$!; local rc; while :; do wait $TPID; rc=$?; kill -0 $TPID 2>/dev/null || break; done; TPID=; return $rc; }
$PY scripts/wan_tests.py > /dev/null || { echo "WAN_TESTS failed"; exit 3; }   # charged: after the heartbeat (Neon 13:30)
T="$PY scripts/train_wan_teacher.py --ledger $LEDGER --manifest $MANIFEST --micro $MICRO --grad_ckpt $GRAD_CKPT --stage_dir $STAGE --keep_stage 1"
C="--resume_test --kind resume_test --steps 16 --save_every 8 --val_every 0"   # the frozen resume-test recipe (slurm/wan_teacher.sh)
step() { echo "== $(date -u +%H:%M:%S) $*"; }
step A1; run_fg $T --out $A1 $C --save_at 8,16 || { echo "RESUME_CONTROL A1 failed"; exit 4; }
step A2; run_fg $T --out $A2 $C --save_at 8,16 || { echo "RESUME_CONTROL A2 failed"; exit 4; }
sha256sum $A1/ckpt_8.pt $A2/ckpt_8.pt | tee $O/step8.sha256
S8=$(sha256sum $A1/ckpt_8.pt | cut -d' ' -f1)
step restore; run_fg $PY scripts/wan_restore_check.py restore --ckpt $A1/ckpt_8.pt --wan $STAGE/wan --out $O/restore.json
RST=$?
if [ $RST -ne 0 ]; then echo "RESUME_CONTROL FAIL_RESTORE: restore not bitwise (see $O/restore.json); forks not run"; exit 5; fi
for i in 1 2 3 4; do
  F=runs/wan_ctest_ctlF${i}_$J; mkdir -p $F; cp $A1/ckpt_8.pt $F/ckpt.pt
  [ "$(sha256sum $F/ckpt.pt | cut -d' ' -f1)" = "$S8" ] || { echo "fork $i copy differs from A1/ckpt_8.pt"; exit 6; }
  step F$i; run_fg $T --out $F $C --save_at 16 --resume || { echo "RESUME_CONTROL fork $i failed"; exit 4; }
done
step update9
$PY scripts/wan_restore_check.py update9 --ckpt $A1/ckpt_8.pt --forks F1=runs/wan_ctest_ctlF1_$J F2=runs/wan_ctest_ctlF2_$J F3=runs/wan_ctest_ctlF3_$J \
    F4=runs/wan_ctest_ctlF4_$J --ref_log runs/wan_ctest_resB_$OLD/log.jsonl --out $O/update9.json
echo "RESUME_CONTROL done $(date -u); next (CPU): scripts/wan_resume_control_verdict.py --job $J"
exit 0
