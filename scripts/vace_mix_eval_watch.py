"""Submit one mixed-fit preview at a time from the Teaching login host."""

import fcntl
from pathlib import Path
import re
import subprocess
import time

from vace_aligned_big_queue import CAP, queue, slurm

RUN = Path("runs/vace_mix")
NAME = "mrv-vace-mix-eval"
STEPS = tuple(range(2000, 20001, 2000))
MIG = "h200_1g.18gb"
A6000 = "nvidia_rtx_a6000"


def eval_gpu(nodes, needs_a6000):
    if needs_a6000:
        return A6000
    available = set()
    for line in nodes.splitlines():
        node, cpus, *gres_used = line.split(maxsplit=2)
        gpu, count = {"saxa": (MIG, 35), "landonia11": (A6000, 8)}[node]
        allocation = re.search(rf"gpu:{re.escape(gpu)}:(\d+)", " ".join(gres_used))
        if int(cpus.split("/")[1]) >= 2 and (not allocation or int(allocation[1]) < count):
            available.add(gpu)
    return A6000 if A6000 in available and MIG not in available else MIG


def poll(ledger):
    history = {step: [] for step in STEPS}
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            step, job, gpu = line.split()
            history[int(step)].append((job, gpu))
    missing = [step for step in STEPS if not all(
        (RUN / "previews" / f"step-{step:05d}" / arm / "summary.json").is_file()
        for arm in ("real", "sim")
    )]
    if not missing:
        return True
    active = queue()
    if any(name == NAME for name, _ in active.values()):
        return False
    if sum(name.startswith("mrv-") and reason not in {"JobHeldUser", "JobHeldAdmin"}
           for name, reason in active.values()) >= CAP:
        return False
    needs_a6000 = False
    for attempts in history.values():
        for job, gpu in attempts:
            if gpu == MIG:
                log = Path("logs") / f"{NAME}-{job}.out"
                if log.is_file() and "out of memory" in log.read_text(errors="replace").lower():
                    needs_a6000 = True
                    break
    for step in missing:
        checkpoint = RUN / "fit" / f"checkpoint-{step:05d}.pt"
        if len(history[step]) >= 2 or not checkpoint.is_file():
            continue
        nodes = slurm("sinfo", "-p", "Teaching", "-N", "-n", "saxa,landonia11", "-h",
                      "-O", "NodeList:20,CPUsState:20,GresUsed:300")
        gpu = eval_gpu(nodes, needs_a6000)
        job = slurm("sbatch", "--parsable", f"--gres=gpu:{gpu}:1",
                    str(RUN / "code/slurm/vace_mix_eval.sh"), str(checkpoint)).split(";")[0]
        with ledger.open("a") as stream:
            print(step, job, gpu, file=stream)
        print(f"Preview step {step}: submitted {job} on {gpu}", flush=True)
        return False
    if all(len(history[step]) >= 2 for step in missing):
        raise RuntimeError(f"Preview jobs exhausted retries at steps {missing}")
    return False


if __name__ == "__main__":
    with (RUN / "eval-watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                if poll(RUN / "eval-jobs.tsv"):
                    break
            except subprocess.CalledProcessError as exc:
                print(f"Slurm query or submission failed: {exc}", flush=True)
            time.sleep(120)
