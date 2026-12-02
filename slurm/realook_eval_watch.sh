#!/bin/bash
# Submit one eval job per dev drive for each new 250-step checkpoint of the real-look fit (login host).
cd ~/mini-reality-view
fit=runs/realook/fit-warm3e5
while true; do
  for ck in $fit/checkpoint-*.pt; do
    [ -e "$ck" ] || continue
    step=$(basename $ck .pt | sed "s/checkpoint-//")
    [ $((10#$step % 250)) -eq 0 ] || continue
    case $((10#$step)) in 250|500|1000|1500|2000|2500|3000) ;; *) continue ;; esac
    mark=runs/realook/eval-warm3e5-$step.submitted
    [ -e $mark ] && continue
    for s in scene-0285 scene-0396 scene-0234 scene-0468 scene-0043; do
      sbatch --parsable --gres=gpu:h200_1g.18gb:1 --time=4:00:00 -J mrv-realook-eval slurm/realook.sh eval warm3e5-$step-$s $ck $s >> $mark
    done
  done
  sleep 120
done
