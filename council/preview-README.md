# Stage-1 preview videos (owner request: see the model about every 3,000 updates)

Preview only: no verdict, no gate, no ledger, no council review. Nothing here blocks or touches the production job.

## Start the watcher for a production job
From the repo root on the cluster (`~/mini-reality-view`), once the production job id is known (e.g. from `slurm/wan_s1_submit.sh`):

```
sbatch slurm/stage1_preview_watch.sh <production job id>                 # run dir defaults to runs/wan_s1
sbatch slurm/stage1_preview_watch.sh <production job id> runs/wan_s1 --first 1000   # optional: an early first preview
```
CPU only (1 CPU, 2G, up to 2 days). Every 10 min it looks at `runs/wan_s1/ckpt_<k>.pt` and takes the first numbered checkpoint
at or past each 3,000-update target. With the trainer's save list this means previews at **4000, 6000, 10000, 12000, 16000,
20000, 24000, 28000, …** (about one per 3,000 updates). For each it copies the file to `runs/previews/wan_s1/ckpt_<k>.pt`
(sha checked against a re-read of the copy) and submits one render job (`slurm/stage1_preview.sh`: 2080 Ti, excludes
damnii10 / damnii11, ≤ 45 min). A failed render is skipped; the next checkpoint gets the next preview. At most one render job
at a time, and none while Mini Reality View has 16 jobs (owner cap). When the production job leaves the queue it does one
final pass (also previews the rolling `ckpt.pt` if training stopped past the last preview) and exits.
Restarting it is safe: `runs/previews/wan_s1/state.json` remembers what is done. One watcher per run (lock file).

Default mode is **sbatch from the watcher job** (PROGRESS.md: in-job sbatch works on compute nodes, "sbtest"). If that ever
stops working, run the watcher on its own GPU and it renders in-process:
```
MODE=inproc sbatch --gres=gpu:nvidia_geforce_rtx_2080_ti:1 --exclude=damnii10,damnii11 --cpus-per-task=4 --mem=48G \
     slurm/stage1_preview_watch.sh <production job id>
```
(`MODE=auto` = try sbatch, render in-process only if sbatch fails and the job has a GPU.)

## Where the outputs land
`runs/previews/<run name>/` (e.g. `runs/previews/wan_s1/`):
- `preview_u<step>.mp4`: 10 fps, three dev drives one after another, ~4 s each; each frame is one strip
  **real cameras (6 views) | answer key | model**, stamped "update <step>", drive, tick, window;
- `preview_u<step>.gif`: the same, downscaled, ≤ 6 MB;
- `preview_u<step>.json`: checkpoint sha16, step, drives / windows / ticks, wall time, GPU, peak memory;
- `state.json` (watcher bookkeeping); copied checkpoints are deleted after their preview is done (the run folder keeps the originals).
Logs: `logs2/s1-preview-watch-<job>.out`, `logs2/s1prev-u<k>-<job>.out`.

## Render one by hand
Copy the checkpoint first (never point the render at the live run folder), then submit:
```
mkdir -p runs/previews/wan_s1 && cp runs/wan_s1/ckpt_6000.pt runs/previews/wan_s1/ckpt_6000.pt
sbatch -J s1prev-u6000 slurm/stage1_preview.sh runs/previews/wan_s1/ckpt_6000.pt runs/previews/wan_s1
# options after the two paths go to scripts/stage1_preview.py, e.g.  --drives scene-xxxx,scene-yyyy --seconds 3
```

## Which drives
The trainer's held-out dev split (`sorted(data/temporal_lists.json["dev"])`, 6 drives, asserted not in train / decision /
final). Default: dev positions 0, 2, 4 (spread over the sorted list), the next one if a drive has no clean 4 s stretch. In each
drive: two consecutive aligned 2 s windows (the training clip size) nearest the drive's middle, sampled with fixed noise, so
previews from different checkpoints differ only by the weights. The JSON names the drives and ticks used. The visible change
at the 2 s mark is a window boundary (S1 has no memory between windows), not a bug.

## Self-tests (local, no GPU)
```
python3 scripts/stage1_preview.py --selftest --out_dir /tmp/s1prev_test     # fake frames through the real writer
python3 scripts/stage1_preview_watch.py --selftest                          # fake checkpoints + fake cluster + fake render
```
