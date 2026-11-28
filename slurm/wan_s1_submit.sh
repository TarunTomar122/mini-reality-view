#!/bin/bash
# Production S1 submit chain on node-local /disk/scratch (council/shm-r1-fable.md; this account's /dev/shm on saxa is wiped every
# few minutes). slurm/wan_teacher.sh is FROZEN and hard-codes STAGE=/dev/shm/mrv_$J, but it forwards the sbatch script arguments
# ("$@") AFTER its own --stage_dir to the frozen trainer, whose argparse keeps the LAST value: so `slurm/wan_teacher.sh --stage_dir X`
# stages to X. Read in scripts/train_wan_teacher.py: STAGE = a.stage_dir (:255) is the only use of the option; the receipt is
# X/STAGED.json (:256); memcheck (the shell's and the trainer's, :266-271) depends on staged bytes, not on the path; the recipe /
# gate key (:449, mrv/wan_plan.py GATE_RECIPE_KEYS) have no stage path; --keep_stage 1 stops the trainer removing X; the frozen
# script's EXIT trap removes only /dev/shm/mrv_<job> (never created). So X must be removed by a job of our own:
#   for each of N jobs (wan-s1, wan-s1b, ...):  <name>-prep (CPU, saxa: sweep, receipt-less folder removed, >= 150 GB free) ->
#   <name> (afterok prep, --kill-on-invalid-dep=yes: no space -> cancelled unbilled; MODE=train, --mem from `need` = 170G, C4)
#   and after the last one: wan-s1-clean (afterany) removing exactly /disk/scratch/$USER/mrv_stage_s1.
# Fixed folder name mrv_stage_s1 (per the brief). NOTE: the frozen stage_reuse binds reuse to the receipt's job id (mrv/wan_stage.py
# :242), so wan-s1b re-hashes nothing and RE-COPIES every file (cold, ~23 min, each copy hashed) over the old ones; correct, not
# faster. Nothing here is run by this script except sbatch; --dry prints the lines with fake ids.
#   MICRO=<selected> GRAD_CKPT=<selected> slurm/wan_s1_submit.sh [--jobs 2] [--dry]
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}; NJ=2; DRY=0
while [ $# -gt 0 ]; do
  case $1 in --jobs) NJ=$2; shift 2 ;; --dry) DRY=1; shift ;; *) echo "unknown argument $1"; exit 2 ;; esac
done
[ -n "${MICRO:-}" ] && [ -n "${GRAD_CKPT:-}" ] || { echo "MICRO=<n> GRAD_CKPT=<0|1> must be set (the re-time's selected setting)"; exit 2; }
MANIFEST=${MANIFEST:-data/wan_manifest_v1.json}
M=${MEM:-$($PY -m mrv.wan_stage need --manifest $MANIFEST)} || { echo "cannot compute --mem"; exit 2; }
STAGE=/disk/scratch/${SCRATCH_USER:-$USER}/mrv_stage_s1
sb() {  # sb LABEL ARGS... -> prints the job id (dry: the sbatch line on stderr and the fake id DRY_<label>)
  local lab=$1; shift
  if [ $DRY = 1 ]; then echo "sbatch $*" >&2; echo "DRY_$lab"; else sbatch --parsable "$@" | cut -d';' -f1; fi
}
prev=
for i in $(seq 1 $NJ); do
  case $i in 1) name=wan-s1 ;; 2) name=wan-s1b ;; *) name=wan-s1-$i ;; esac
  P=$(sb $name-prep -w saxa --cpus-per-task=1 --mem=2G --time=0:15:00 -J $name-prep -o logs2/%x-%j.out ${prev:+-d afterany:$prev} \
         --export=ALL,ACTION=prep,STAGE=$STAGE slurm/wan_scratch_job.sh) || exit 3
  T=$(sb $name -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=$M --time=12:00:00 -J $name -o logs2/%x-%j.out \
         -d afterok:$P --kill-on-invalid-dep=yes --export=ALL,MODE=train,MICRO=$MICRO,GRAD_CKPT=$GRAD_CKPT,MANIFEST=$MANIFEST \
         slurm/wan_teacher.sh --stage_dir $STAGE) || exit 3
  echo "S1_SUBMIT $name prep=$P train=$T stage=$STAGE mem=$M"
  prev=$T
done
C=$(sb clean -w saxa --cpus-per-task=1 --mem=2G --time=0:15:00 -J wan-s1-clean -o logs2/%x-%j.out -d afterany:$prev \
       --export=ALL,ACTION=clean,STAGE=$STAGE slurm/wan_scratch_job.sh) || exit 3
echo "S1_SUBMIT cleanup=$C (afterany $prev) removes exactly $STAGE"
