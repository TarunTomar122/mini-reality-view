#!/bin/bash
#SBATCH --signal=B:USR1@120
export MRV_ALLOC_T0=$(date +%s.%N)
# S2 full-cycle timing in an idle slice (approved: council/review-20261128-1730-astra.md, -1730-fable.md, -1630-swap-*.md). The S2
# ledger ONLY (runs/wan_s2_ledger.jsonl, one outer heartbeat, kind alloc_s2_timing), hard cap 1.0 slice-h = the --time limit below
# (the heartbeat starts after the CPU suite, so the bill is < the limit), NEVER ahead of an S1 job that is verified and ready.
# Weights do not matter for cost: the overfit checkpoint (runs/wan_ctest_overfit_3757187/ckpt.pt). Converged settings, passed
# explicitly: 5 scored planes, 4 substeps (1.0 / 0.857 / 0.667 / 0.4), ONE exit per window shared by its planes, stop at the exit,
# clean cache commit (t 0), 5 FRESH critic updates per generator update, real-score guidance 1.0 (one cond forward), both role
# layouts (shared trunk / separate copies, each with its own peak), hybrid inputs (guide-only not timed: cheaper). Runs:
#   b8.json : effective batch 8, lead-in 0;  b16.json : effective batch 16, lead-in 0;  b16_lead2.json : batch 16, lead-in 2, shared
#   (council 16:39 Q4: from generator update 250, 0-4 gradient-free own planes, mean 2; LEAD2=0 skips it)
# then scripts/wan_s2_forecast.py -> forecast.json (long-run updates in 30 h vs the floors: batch 8 >= 1,500, batch 16 >= 770, both
# >= 240,000 counted ticks). Per part: seconds per generator update + peak allocated GB (scripts/wan_s2_step_timing.py).
# Stage (council/shm-r1-fable.md C1-C5, mrv.wan_scratch): only the Wan folder is needed (inputs are synthetic), staged to
# /disk/scratch/$USER/mrv_stage_<job> with the frozen staging code; sweep, >= 150 GB free or exit 2 unbilled, exact cleanup, folder +
# receipt printed after every process; the model is built from the staged folder (never a billed Lustre load of Wan).
# Fable's dry-run rule: the real job refuses (exit 2, before the heartbeat) without runs/dryrun/<sha256 of this script>.json matching
# the current hashes of this script and its helpers (scripts/wan_s2_dryrun.py --check). The record is made by the SAME script with
# REHEARSAL=1 on a non-slice GPU (tiny settings on the real model, no ledger):
#   sbatch -w saxa --gres=gpu:h200_1g.18gb:1 --cpus-per-task=4 --mem=48G --time=1:00:00 -J wan-s2dry -o logs2/%x-%j.out \
#          --export=ALL,REHEARSAL=1 slurm/wan_s2_timing.sh
#   sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=64G --time=1:00:00 -J wan-s2t -o logs2/%x-%j.out slurm/wan_s2_timing.sh
cd $HOME/mini-reality-view
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD HF_HOME=$PWD/hf HF_HUB_OFFLINE=1 TMPDIR=$PWD/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MALLOC_ARENA_MAX=2
mkdir -p $TMPDIR logs2
PY=.venv/bin/python; J=${SLURM_JOB_ID:-manual}; LEDGER=runs/wan_s2_ledger.jsonl
MANIFEST=${MANIFEST:-data/wan_manifest_v1.json}; CKPT=${CKPT:-runs/wan_ctest_overfit_3757187/ckpt.pt}
REHEARSAL=${REHEARSAL:-0}; LEAD2=${LEAD2:-1}
STAGE=$($PY -m mrv.wan_scratch path $J)   # C1
O=runs/wan_s2_timing_$J
[ -s "$MANIFEST" ] || { echo "MANIFEST $MANIFEST missing"; exit 2; }
[ -s "$CKPT" ] || { echo "checkpoint $CKPT missing"; exit 2; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
sha256sum slurm/wan_s2_timing.sh scripts/wan_s2_step_timing.py scripts/wan_s2_forecast.py scripts/wan_s2_dryrun.py mrv/wan_causal.py mrv/wan_scratch.py $CKPT
if [ "$REHEARSAL" = 1 ]; then  # off-ledger: no heartbeat, tiny settings on the real model
  echo "S2 REHEARSAL start $(date -u) on $(hostname) job $J stage=$STAGE (off-ledger)"
  trap '$PY -m mrv.wan_scratch rm "$STAGE"' EXIT
  $PY scripts/wan_s2_dryrun.py --make --stage $STAGE --manifest $MANIFEST --ckpt $CKPT; RC=$?
  echo "S2 REHEARSAL done $(date -u) rc=$RC"; exit $RC
fi
$PY scripts/wan_s2_dryrun.py --check || { echo "S2_TIMING refused: no matching off-ledger dry-run record (run REHEARSAL=1 first)"; exit 2; }
echo "start $(date -u) on $(hostname) S2 timing ckpt=$CKPT stage=$STAGE ledger=$LEDGER"
$PY scripts/wan_tests.py > /dev/null || { echo "WAN_TESTS failed"; exit 3; }   # BEFORE the billed heartbeat
$PY -m mrv.wan_scratch sweep                                                     # C2
[ -e "$STAGE" ] && { echo "$STAGE exists before this job staged: refusing"; exit 2; }
$PY -m mrv.wan_scratch free --min_gb 150 || { echo "S2_TIMING refused (unbilled): < 150 GB free on /disk/scratch"; exit 2; }   # C3
mkdir -p $O
export WAN_LEDGER_OUTER=1
$PY -m mrv.wan_plan beat $LEDGER alloc_s2_timing & BEAT=$!
stop_beat() { kill -TERM $BEAT 2>/dev/null; wait $BEAT 2>/dev/null; }
cleanup() { stop_beat; $PY -m mrv.wan_scratch rm "$STAGE"; }   # C2: exactly this job's folder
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
echo "== $(date -u +%H:%M:%S) stage-wan"
$PY -m mrv.wan_scratch stage --manifest $MANIFEST --stage $STAGE --wan_only --out $O/stage_wan.json || { echo "S2_TIMING INVALID: staging Wan failed"; exit 3; }
[ -f $STAGE/wan/transformer/config.json ] && [ -f $STAGE/wan/vae/config.json ] || { echo "S2_TIMING INVALID: $STAGE/wan not loadable"; exit 3; }
$PY -m mrv.wan_scratch report "$STAGE"
T="$PY scripts/wan_s2_step_timing.py --ckpt $CKPT --wan $STAGE/wan --planes 5 --substeps 1000,857,667,400 --t_commit 0 --stop_at_exit 1 --shared_exit 1 \
   --critic_steps 5 --critic_fresh 1 --real_passes 1 --micro 1 --ledger $LEDGER"
for B in 8 16; do
  echo "== $(date -u +%H:%M:%S) batch $B lead-in 0"
  run_fg $T --global_batch $B --lead_in 0 --roles both --reps 2 --warm 1 --out $O/b$B.json || echo "S2_TIMING batch $B failed (rc $?)"
  $PY -m mrv.wan_scratch report "$STAGE"
done
if [ "$LEAD2" = 1 ]; then
  echo "== $(date -u +%H:%M:%S) batch 16 lead-in 2 (shared)"
  run_fg $T --global_batch 16 --lead_in 2 --roles shared --reps 1 --warm 1 --out $O/b16_lead2.json || echo "S2_TIMING batch 16 lead-in 2 failed (rc $?)"
  $PY -m mrv.wan_scratch report "$STAGE"
fi
$PY scripts/wan_s2_forecast.py --b8 $O/b8.json --b16 $O/b16.json --b16_lead2 $O/b16_lead2.json --out $O/forecast.json; RC=$?
echo "S2_TIMING done $(date -u) forecast rc=$RC (0 = a batch passes its floor, 1 = none, 3 = no record)"
exit 0
