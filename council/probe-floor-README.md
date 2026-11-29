# Floor probe: what it answers, how to run it, how to read it

Built for Fable's 01:30 "next step" (council/review-20261129-0130-fable.md, (d)). It's a free CPU job on saxa: no GPU, no ledger, and no gate file is touched. Its files are outside every pin set: `slurm/floor_probe.sh`, `slurm/persist_check.sh` and `scripts/floor_probe.py`.

## What it answers

| | Question | Why Astra's page needs it |
|---|---|---|
| A | Is the ~100 s `import torch, diffusers, peft` floor CPU work, or time spent waiting on the shared disk? | If it is CPU work (or CPU contention on a busy node), no copy or warmer removes it. |
| B | Does a copy of the venv (plus its uv base Python) on /disk/scratch import in <= 30 s? | Decides whether the "venv on scratch" fix is worth an edit to the pinned scripts, for S1 or S2. |
| C | Does a file on /disk/scratch outlive the job that wrote it? | Option E ("stage before the bill") only works if it does. |

Fable's predictions are copied word for word into the record before anything is measured:
- A: CPU above 60 % of wall.
- B: first import <= 30 s, second <= 15 s. Over 60 s means the copy is dropped for S1 and S2.
- C: a later job finds the 1 GB file.

## How to run

From `~/mini-reality-view` on the login node:

```
sbatch slurm/floor_probe.sh                                        # -> job P (saxa, 4 CPUs, 32G, <= 40 min)
sbatch --dependency=afterany:P slurm/persist_check.sh P            # waits until >= 30 min after P ended, checks C, cleans up
```

`persist_check.sh` sleeps until 30 min after the probe ended (up to 30 min of sleep inside its 45 min limit), so it can be queued right away. If it would need to wait longer than that, it exits 3 ("TOO EARLY") and leaves the folder; run it again later.

Local self-test, no cluster needed: `python3 scripts/floor_probe.py selftest` (expect `FLOOR_PROBE_SELFTEST FAILS=0`).

## What it does, in order

1. **C first.** Writes `<scratch root>/mrv_persist_P/blob` (1 GB of random bytes) and `marker` (the blob's sha256, the job id and the node's boot id). It leaves them in place.
2. **A.** Runs the same import 3x back to back, each in a fresh process, from the venv on the shared disk. It uses the trainer's cwd and PYTHONPATH (the project folder).
3. **B.**
   - Copies `.venv` with `cp -a` to `mrv_venvprobe_P/venv`. If the venv's base Python (pyvenv.cfg `home`, uv's `~/.local/share/uv/python/...`) is on the shared disk, it is copied to `mrv_venvprobe_P/base` too, and the copy's `home` and absolute symlinks are re-pointed at it.
   - Times the copy, then runs the same import 3x from the copy with the same cwd and PYTHONPATH.
   - Each run records `torch.__file__` and `sys.base_prefix`. If torch did not load from inside the copy, B reads "COPY NOT USED".
4. Removes `mrv_venvprobe_P`. This also happens on SIGTERM, because the job gets TERM 2 min before its limit.

Folder rules (as in mrv/wan_scratch.py): the probe only creates or removes `<scratch root>/mrv_venvprobe_<digits>` and `mrv_persist_<digits>`. Each must sit directly in the scratch root, be written literally, and not be a symlink. Nothing else there is touched (reds-v1, ring-*, 3653412 and other jobs' folders). Use `python scripts/floor_probe.py rm <path>` for a leftover; it applies the same rules.

## How to read it

The log line to look for:

```
FLOOR_PROBE job=P A_cpu_over_60pct_of_wall=MET|NOT MET(0.xx) B_first_le_30s=...(s) B_second_le_15s=...(s) B_drop_rule_over_60s=... C_...=PENDING A_wall=a/b/c A_cpu=a/b/c copy_s=... B_wall=a/b/c
FLOOR_PERSIST KEPT|LOST {...}
```

Records:
- `runs/floor_probe/P.json`: the predictions, every run, and the verdicts.
- `runs/floor_probe/P_persist.json`: the result of C.

**A. Each run records:**
- `wall_s`.
- `cpu_s`: user + sys over all of the child's threads, from wait4.
- `cpu_frac` = cpu / wall.
- `majflt`: page faults that had to read the file (the .so loads).
- `nvcsw`: voluntary context switches. The process gave up the CPU to wait for something, so a high count means waiting.
- `main_thread`: from /proc schedstat, split into on CPU, `runq_wait_s` (waiting for a free CPU, meaning the node is busy) and `blocked_s` (the rest: disk, network or locks).
- `importtime`: the slowest modules.
- `load`: node load and PSI stall seconds around the run.

The verdict uses the median `cpu_frac` of the 3 runs, because run 1 may carry a cold penalty:
- **Above 0.6: work.** Copying the venv will not remove the floor. Look at `runq_wait_s`; if it is large, the floor is CPU contention from the node's other jobs.
- **Below 1/3: waiting.** Mostly blocked, so the disk is the likely cause and B should show it.
- **In between: mixed.**

**B:**
- `copy[].s` and `mb_s` are the copy's cost. Every billed job that used the copy would pay it, unless a CPU job did the copy ahead of time (the same question as option E).
- B runs 1 and 2 are judged against 30 s and 15 s. A first run over 60 s means the copy is dropped for S1 and S2 (Fable's rule).
- If `venv_info.copy_base` is false, the record says why the base was not copied.

**C:**
- **KEPT:** both files are present with the recorded sha, >= 30 min after the probe ended. Option E's premise holds.
- **LOST:** the folder or a file is gone, or a sha differs. Option E is dead; say so on Astra's page.
- `same_boot` = false means the node rebooted in between, which also explains a loss.

**Limits:**
- No root, so the page cache is never dropped. "Run 1" means first in this job, which is not guaranteed cold.
- `-X importtime` adds a little overhead to every run, on the shared venv and on the copy alike.
- One job is one sample, taken on whatever the node is doing at that time; the record's `load` says how busy it was.

## The warmer (trimmed at the same time, see `scripts/venv_warm.py`)

- Runs imports only by default. A file re-read is opt-in: `--reread so` (the .so files) or `--reread all`.
- Starts a pass every 240 s, but always waits at least `--rest_s` 120 s after the previous pass ends, so passes never run back to back.
- Records start-to-start gaps over 480 s in `long_gaps`.
- `--until_job` is required, `--max_h` defaults to 3 and the Slurm limit is 3:15:00. To run without `--until_job`, pass `--no_until`.
- `sbatch slurm/venv_warm.sh --until_job <billed job>`
- It is still insurance, not a proven fix; it does not change the price of record.
