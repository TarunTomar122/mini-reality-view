"""Paths, work claims and drive lists shared by the scale-run data jobs (no torch or DrivingForward imports)."""
import json
import os
from pathlib import Path
import random
import time

RUN = Path("runs/realook/live_distill2/832x480")
AUDIT = RUN / "data_audit.json"
CHASE = RUN / "chase"
BANK = RUN / "bank"
HELD = RUN / "heldout"
HELD_CHASE = HELD / "chase"
HELD_BANK = HELD / "bank"
HELD_RGB = HELD / "causvid"
PILOT_AUDIT = Path("runs/realook/live_roll/832x480/data_audit.json")
TEMPORAL = Path("data/temporal_lists.json")
EVAL_DRIVES = ("scene-0234", "scene-0043", "scene-0396", "scene-0285", "scene-0468")
HELD_TARGET = 10   # export this many fresh held-out drives; evaluation needs at least HELD_MIN
HELD_MIN = 8
SCALE_CHASE = 128   # training chase drives the scale run uses (densest first); extra exports are a reserve
PHOTO_CAP = 64      # photo-aligned drives: 300 updates x 20% photo = ~60 photo updates, so more than 64 would go unused
STALE_SECONDS = 20 * 60   # one item takes about 2 minutes; an older claim belongs to a dead job


def job_label():
    return f"{os.environ.get('SLURM_JOB_ID', 'login')}:{os.environ.get('SLURM_ARRAY_TASK_ID', '-')}"


def claim(output):
    """Atomically claim the work that produces `output`. Returns the marker path, or None if another live job has it."""
    marker = output.with_name(output.name + ".claim")
    marker.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                age = time.time() - marker.stat().st_mtime
            except FileNotFoundError:
                continue
            if age < STALE_SECONDS:
                return None
            marker.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as stream:
            stream.write(job_label() + "\n")
        return marker
    return None


def release(marker):
    if marker is not None:
        marker.unlink(missing_ok=True)


def atomic_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + f".{os.getpid()}.partial")
    staged.write_text(json.dumps(data, indent=2) + "\n")
    staged.replace(path)


def audit_rows():
    """Inspected training drives in the chase/bank priority order (densest first, as the pilot)."""
    audit = json.loads(AUDIT.read_text())
    if audit["status"] != "pass":
        raise ValueError("the scale-run audit did not pass")
    rows = sorted(audit["inspected"], key=lambda row: (-row["dense"], row["scene"]))
    photo = [row["scene"] for row in rows if row["scene"] in {r["scene"] for r in audit["training_sequences"]}]
    return rows, photo


def heldout_candidates():
    """Fresh held-out drives: the 'decision' list minus every drive already used for evaluation, in a fixed order.

    The pairs2 training index excludes all temporal held-out lists, so none of these has ever been trained on.
    The 'final' list stays untouched for the final test."""
    lists = json.loads(TEMPORAL.read_text())
    never = set(EVAL_DRIVES) | set(lists["final"])
    scenes = sorted(set(lists["decision"]) - never)
    random.Random(0).shuffle(scenes)
    return scenes


def chase_status(rows):
    """-> (exported scenes, skipped scenes, complete?) for the training chase export."""
    done = [row["scene"] for row in rows if (CHASE / f"{row['scene']}.npz").is_file()]
    skipped = [row["scene"] for row in rows if (CHASE / f"{row['scene']}.skip").is_file()]
    return done, skipped, len(done) + len(skipped) == len(rows)
