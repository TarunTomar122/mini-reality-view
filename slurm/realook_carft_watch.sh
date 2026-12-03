#!/bin/bash
# Login-host watcher for the car-redraw fine-tune: one eval job (probe arms baseline / b1 / c2 on scene-0234 and
# scene-0043, then the 6-panel report) per checkpoint step 500, 1000, 1500, ... as soon as it is saved.
# A step is marked only after its sbatch succeeds; a failed eval is resubmitted once; at most $MRV_CARFT_EVALS (default
# 2) evals queued or running at a time; never above the 16-job mrv-* cap. Exits once training ended and every eval is
# terminal.   Usage: nohup bash slurm/realook_carft_watch.sh TRAIN_JOB_ID > runs/realook/carft/watch.log 2>&1 &
cd ~/mini-reality-view || exit 2
train_job=${1:?training job id}
fit=runs/realook/fit-carft
marks=runs/realook/carft/eval-marks
mkdir -p "$marks"
exec 8>runs/realook/carft/watch.lock
flock -n 8 || { echo "another carft watcher is running"; exit 1; }
state() { sacct -j "$1" -X -n -o State 2>/dev/null | head -1 | tr -d " "; }
terminal() { case "$(state "$1")" in COMPLETED*|FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_ME*|NODE_FAIL*|PREEMPTED*) return 0 ;; *) return 1 ;; esac; }
failed() { case "$(state "$1")" in FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_ME*|NODE_FAIL*|PREEMPTED*) return 0 ;; *) return 1 ;; esac; }
open_evals() {
  local n=0 m
  for m in "$marks"/*; do [[ -s "$m" ]] && ! terminal "$(tail -1 "$m")" && n=$((n + 1)); done
  echo "$n"
}
scan() {
  local ck step mark out
  for ck in "$fit"/checkpoint-*.pt; do
    [[ -e "$ck" ]] || continue
    step=$(basename "$ck" .pt); step=${step#checkpoint-}
    (( 10#$step % 500 == 0 )) || continue
    mark="$marks/$step"
    if [[ -s "$mark" ]]; then
      failed "$(tail -1 "$mark")" || continue
      [[ "$(wc -l < "$mark")" -ge 2 ]] && continue  # retried once already
    fi
    (( $(open_evals) < ${MRV_CARFT_EVALS:-2} )) || return 0
    if out=$(bash slurm/realook_carft.sh submit eval "$step" 2>&1); then
      echo "$out" | awk '/^SUBMITTED/ {print $NF}' >> "$mark"
      echo "$(date -u +%H:%M) $out"
    else
      echo "$(date -u +%H:%M) submit eval $step refused: $out"
    fi
  done
}
until terminal "$train_job"; do scan; sleep 180; done
for _ in $(seq 1 200); do  # drain: keep submitting until every saved step has a terminal eval
  scan
  pending=0
  for ck in "$fit"/checkpoint-*.pt; do
    step=$(basename "$ck" .pt); step=${step#checkpoint-}
    (( 10#$step % 500 == 0 )) || continue
    m="$marks/$step"
    if [[ ! -s "$m" ]] || ! terminal "$(tail -1 "$m")" || { failed "$(tail -1 "$m")" && [[ "$(wc -l < "$m")" -lt 2 ]]; }; then
      pending=1
    fi
  done
  (( pending )) || break
  sleep 180
done
echo "$(date -u +%H:%M) training $train_job ended ($(state "$train_job")); carft watcher exiting"
