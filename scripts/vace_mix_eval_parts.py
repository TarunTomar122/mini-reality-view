"""Score mixed-fit preview parts and publish the usual summary files."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from ffgs_chase import DRIVES
from vace_aligned import SCENES
from vace_aligned_score import matched, read, real_summary, score, sim_summary

RUN = Path("runs/vace_mix")
FFGS = Path("runs/vace_aligned/ffgs")
BASELINE = Path("runs/vace_aligned/real-eval")
PROBE_DRIVE = "scene-0043"


def write(path, result):
    staged = path.with_suffix(".partial")
    staged.write_text(json.dumps(result, indent=2) + "\n")
    staged.replace(path)


def render_digest(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["checkpoint_sha256"]


def score_part(root, part):
    if part == "sim":
        out = root / "sim"
        digests = {render_digest(out / arm / f"{scene}_s0.pt")
                   for arm in ("aligned", "wrong") for scene in SCENES}
        if len(digests) != 1:
            raise ValueError("Sim outputs come from different checkpoints")
        result = sim_summary(out)
        write(out / "summary.json", result | {"checkpoint_sha256": digests.pop()})
        return
    out = root / "real" / "parts" / part
    digest = render_digest(out / "rgb" / f"{part}_s0.pt")
    result = score(out / "rgb", out / "score.json")
    if set(result["drives"]) != {f"{part}_s0"}:
        raise ValueError(f"{part}: expected one signed score")
    write(out / "receipt.json", {"checkpoint_sha256": digest})


def publish_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_suffix(".publish")
    staged.unlink(missing_ok=True)
    os.link(source, staged)
    staged.replace(destination)


def merge_real(root, checkpoint):
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    out = root / "real"
    drives, inputs, timing, bindings = {}, {}, {}, []
    roll = out / "score-roll"
    for scene in sorted(DRIVES):
        part = out / "parts" / scene
        stem = f"{scene}_s0"
        if read(part / "receipt.json")["checkpoint_sha256"] != digest:
            raise ValueError(f"{scene}: score belongs to another checkpoint")
        signed = read(part / "score.json")
        binding = signed["binding"]
        if set(signed["drives"]) != {stem} or set(binding["inputs"]) != {f"{stem}.pt"}:
            raise ValueError(f"{scene}: unexpected signed score inputs")
        drives.update(signed["drives"])
        inputs.update(binding["inputs"])
        bindings.append(binding)
        timing[scene] = read(part / "timing.json")[scene]
        publish_file(part / "rgb" / f"{stem}.pt", out / "rgb" / f"{stem}.pt")
        publish_file(Path(signed["roll"]) / f"{stem}.pt", roll / f"{stem}.pt")
        for panel in (part / "panels").glob("*.png"):
            publish_file(panel, out / "panels" / panel.name)

    for field in ("score_rgb", "temporal_metrics", "wan_score", "sd_vae", "weights"):
        if any(binding[field] != bindings[0][field] for binding in bindings):
            raise ValueError(f"Signed shards differ at {field}")
    devices = sorted({binding["device"] for binding in bindings})
    aligned = {
        "roll": str(roll), "cold": None, "drives": drives,
        "binding": bindings[0] | {
            "device": devices[0] if len(devices) == 1 else devices,
            "src": str(out / "rgb"), "inputs": inputs,
            "inputs_sha": hashlib.sha256("".join(k + v for k, v in sorted(inputs.items())).encode()).hexdigest(),
            "ticks": sum(binding["ticks"] for binding in bindings),
            "wall_s": round(sum(binding["wall_s"] for binding in bindings), 1),
            "shards": bindings,
        },
    }
    result = real_summary(out, FFGS, aligned)
    matched(aligned, read(BASELINE / "score.json"))
    baseline = read(BASELINE / "summary.json")
    for row, reference in [(result["mean"], baseline["mean"])] + [
        (row, baseline["drives"][name]) for name, row in result["drives"].items()
    ]:
        row["mixed"] = row.pop("aligned")
        row["aligned_sim"] = reference["aligned"]
    write(out / "timing.json", timing)
    write(out / "score.json", aligned)
    write(out / "summary.json", result | {"checkpoint_sha256": digest})
    print(f"MIX_PREVIEW {checkpoint.stem} real {result['mean']}", flush=True)


def probe_turing(root, reference, report):
    part = root / "real" / "parts" / PROBE_DRIVE
    stem = f"{PROBE_DRIVE}_s0"
    actual = torch.load(part / "rgb" / f"{stem}.pt", map_location="cpu", weights_only=True)
    expected = torch.load(reference / "rgb" / f"{stem}.pt", map_location="cpu", weights_only=True)
    if actual["checkpoint_sha256"] != expected["checkpoint_sha256"]:
        raise ValueError("Turing probe requires the same checkpoint")
    same_rgb = torch.equal(actual["rgb"], expected["rgb"])
    same_score = json.dumps(read(part / "score.json")["drives"][stem], sort_keys=True) == json.dumps(
        read(reference / "score.json")["drives"][stem], sort_keys=True)
    result = {"approved": same_rgb and same_score, "identical_rgb": same_rgb, "identical_score": same_score}
    write(report, result)
    print(f"TURING_PARITY {result}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=(*DRIVES, "sim", "merge", "probe"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = args.out / args.checkpoint.stem.replace("checkpoint-", "step-", 1)
    if args.part == "merge":
        merge_real(root, args.checkpoint)
    elif args.part == "probe":
        score_part(root, PROBE_DRIVE)
        probe_turing(root, RUN / "previews" / root.name / "real", args.out / "parity.json")
    else:
        score_part(root, args.part)
