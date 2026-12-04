"""Train the existing VACE LoRA on 25-plane student rollouts and evaluate it at 832x480."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import signal
from time import perf_counter

import numpy as np
import torch

import live_drift as D
import realook_pairs2 as P

CF, CFT, CFT2, L = D.CF, D.CFT, D.CFT2, D.L
ROOT = CF.RUN / "live_roll" / "832x480"
PLAN = CF.RUN / "pairs2/plan.jsonl"
ROUND2 = CF.RUN / "round2/clips.json"
RAW = CF.RUN / "pairs2/clips"
TICKS, PLANES = 97, 25
BANDS = ((1, 4), (9, 12), (14, 18), (21, 24))
MILESTONES = (0, 150, 300)
MIN_LATE_TRUST = .001


def pair_path(clip):
    return RAW / f"{clip}.npz"


@lru_cache(maxsize=1024)
def metadata(clip):
    with np.load(pair_path(clip), allow_pickle=False) as data:
        return json.loads(str(data["meta"]))


def continuity_error(metas):
    """Check the actual target and rendered source timeline, including boundaries between exports."""
    target, source, cameras, origins = [], [], [], []
    for meta in metas:
        for frame in meta["frames"]:
            target.append(frame["t_us"])
            source.append(frame["s_us"])
            origin = np.asarray(frame["origin_to_world"])
            cameras.append(origin @ np.asarray(frame["cam_to_ego"]))
            origins.append(origin)
    target, source = np.array(target[:TICKS]), np.array(source[:TICKS])
    cameras, origins = np.array(cameras[:TICKS]), np.array(origins[:TICKS])
    if len(target) != TICKS:
        return "length"
    dt, ds = np.diff(target), np.diff(source)
    if not ((dt > 0) & (dt <= 180000) & (source[1:] < target[1:])).all() or source[0] >= target[0]:
        return "target_times"
    joins = np.arange(P.FRAMES - 1, TICKS - 1, P.FRAMES)
    inside = np.ones(len(ds), dtype=bool)
    inside[joins] = False
    if not ((ds[inside] >= 0) & (ds[inside] <= 265000)).all():
        return "source_times_inside_clip"
    displacement = np.linalg.norm(np.diff(cameras[:, :3, 3], axis=0), axis=1)
    cos_angle = (np.einsum("ijk,ijk->i", cameras[1:, :3, :3], cameras[:-1, :3, :3]) - 1) / 2
    if not ((displacement < 30 * dt / 1e6 + .10) & (cos_angle > np.cos(np.deg2rad(12)))).all():
        return "target_pose"
    # Each export chooses its source offset independently. A small offset change is acceptable
    # when the target pose and the rendered RGB and coverage remain continuous across the join.
    source_step = np.linalg.norm(origins[joins + 1, :3, 3] - origins[joins, :3, 3], axis=1)
    source_cos = (np.einsum("ijk,ijk->i", origins[joins + 1, :3, :3], origins[joins, :3, :3]) - 1) / 2
    if not ((np.abs(ds[joins]) <= 400000) & (source_step <= 2.5)
            & (source_cos > np.cos(np.deg2rad(12)))).all():
        return "source_join"
    return None


def candidates():
    """Use stride-17 manifest starts and the round-2 index to select rear-camera training sequences."""
    index = json.loads(ROUND2.read_text())
    indexed = set(index)
    held = set(P.held_out())
    clips = defaultdict(dict)
    rows = [json.loads(line) for line in PLAN.read_text().splitlines()]
    if len(indexed) != len(index) or len(rows) != len(indexed) or set(r["clip"] for r in rows) != indexed:
        raise ValueError("pairs2 manifest and round-2 index disagree")
    for row in rows:
        if row["scene"] in held or row["scene"] in P.EVAL_DRIVES:
            raise ValueError(f"held-out scene in training index: {row['scene']}")
        if row["cam"] == "CAM_BACK":
            clips[row["scene"]][row["start"]] = row
    for scene, starts in sorted(clips.items()):
        for start in sorted(starts):
            offsets = [start + P.FRAMES * i for i in range((TICKS + P.FRAMES - 1) // P.FRAMES)]
            if not all(i in starts for i in offsets):
                continue
            yield [starts[i] for i in offsets]


def checked_metadata(rows):
    names = ("clip", "scene", "cam", "start", "targets", "rigs", "delta_us", "dense_count")
    metas = [metadata(row["clip"]) for row in rows]
    for row, meta in zip(rows, metas, strict=True):
        if any(meta[key] != row[key] for key in names) or len(meta["frames"]) != P.FRAMES:
            raise ValueError(f"pair metadata differs from pairs2 manifest: {row['clip']}")
    return metas


def trusted_pixels(alpha, moving, trust, seen):
    return (alpha >= CFT2.GOOD_ALPHA) & (trust >= CFT2.GOOD_TRUST) & seen & ~moving


def trusted_cells(pixels):
    f, h, w = pixels.shape
    return pixels.reshape(f, h // 8, 8, w // 8, 8).all(axis=(0, 2, 4))


def source_arrays(clips, include_photo=True):
    names = ["rgb", "alpha", "moving", "trust", "trust_seen"]
    if include_photo:
        names.append("target")
    chunks = defaultdict(list)
    for clip in clips:
        with np.load(pair_path(clip), allow_pickle=False) as data:
            for key in names:
                channels = (3,) if key in ("rgb", "target") else ()
                dtype = np.bool_ if key in ("moving", "trust_seen") else np.uint8
                a = data[key]
                if a.shape != (P.FRAMES, P.H, P.W, *channels) or a.dtype != dtype:
                    raise ValueError(f"{clip}: invalid {key}")
                chunks[key].append(a[:max(0, TICKS - P.FRAMES * len(chunks[key]))])
    arrays = {key: np.concatenate(values) for key, values in chunks.items()}
    return arrays["rgb"], arrays["alpha"] >= CFT2.KEEP, arrays.get("target"), trusted_pixels(
        arrays["alpha"], arrays["moving"], arrays["trust"], arrays["trust_seen"])


def good_controls(rgb, cover):
    """Reject joins whose covered RGB or coverage jumps relative to nearby in-clip changes."""
    small = rgb[:, ::8, ::8].astype(np.float32)
    mask = cover[:, ::8, ::8]
    common = mask[:-1] & mask[1:]
    overlap = common.sum(axis=(1, 2))
    rgb_change = (np.abs(np.diff(small, axis=0)).mean(axis=-1) * common).sum(axis=(1, 2)) / np.maximum(overlap, 1)
    cover_change = (mask[:-1] != mask[1:]).mean(axis=(1, 2))
    for i in range(P.FRAMES - 1, len(rgb) - 1, P.FRAMES):
        adjacent = [i - 2, i - 1, i + 1, i + 2]
        if (overlap[i] < .1 * mask.shape[1] * mask.shape[2]
                or rgb_change[i] > 2 * max(rgb_change[adjacent]) + 5
                or cover_change[i] > 2 * max(cover_change[adjacent]) + .03):
            return False
    return True


def audit():
    possible = list(candidates())
    random.Random(0).shuffle(possible)
    # Audit twenty distinct training drives before any trajectory reaches the GPU.
    inspected, accepted, sampled, counts = [], [], set(), Counter()
    print(f"AUDIT manifest has {len(possible)} candidates", flush=True)
    for clips in possible:
        scene = clips[0]["scene"]
        if scene in sampled:
            continue
        counts["timeline_checked"] += 1
        reason = continuity_error(checked_metadata(clips))
        if reason is not None:
            counts[reason] += 1
            continue
        row = {"scene": scene, "clips": [c["clip"] for c in clips],
               "dense": sum(c["dense_count"] for c in clips) / len(clips)}
        rgb, cover, _, trust = source_arrays(row["clips"], include_photo=False)
        if not good_controls(rgb, cover):
            counts["control_jump"] += 1
            continue
        sampled.add(scene)
        fractions = [float(trusted_cells(trust[CF.chunk_ticks(k)]).mean()) for k in range(PLANES)]
        audited = row | {"fraction_by_plane": fractions}
        inspected.append(audited)
        if np.mean(fractions[21:]) >= MIN_LATE_TRUST:
            accepted.append(audited)
        print(f"AUDIT scene={scene} checked={counts['timeline_checked']} accepted={len(inspected)} "
              f"late_trust={np.mean(fractions[21:]):.4%}", flush=True)
        if len(inspected) == 20:
            break
    means = np.mean([r["fraction_by_plane"] for r in inspected], axis=0).tolist() if inspected else []
    passed = len(inspected) == 20 and len(accepted) >= 10 and np.mean(means[21:]) >= MIN_LATE_TRUST
    status = "pass" if passed else "insufficient_sequences" if len(inspected) < 20 else "insufficient_photo_support"
    report = dict(status=status, candidate_runs=len(possible),
                  continuity=counts, inspected=inspected,
                  mean_photo_fraction_by_plane=means, training_sequences=accepted,
                  min_late_trust=MIN_LATE_TRUST)
    L.atomic_json(report, ROOT / "data_audit.json")
    print("AUDIT", json.dumps({k: v for k, v in report.items() if k not in ("inspected", "training_sequences")}),
          f"training_sequences={len(accepted)}", flush=True)
    if not passed:
        raise RuntimeError(f"rollout audit failed: {status}")


def flow_backward(student, teacher, photo, ctx, reliable, t, generator):
    epsilon = torch.randn(photo.shape, generator=generator).to(photo.device)
    noisy = torch.lerp(photo.float(), epsilon, CF.sigma_of(t)).to(student.dtype)
    mask = torch.from_numpy(reliable)[None, None, None].to(photo.device)
    with torch.no_grad():
        frozen = teacher._forward(noisy, t, ctx)
        target = CFT2.training_target(epsilon, photo, frozen, mask)
    with student.cv.differentiable_step(**student.forward_kwargs(noisy, t, ctx)) as pred:
        sq = (pred.float() - target).square().mean(dim=1, keepdim=True)
        (sq.mean() / len(BANDS)).backward()
    cells = mask.sum().item()
    return dict(trusted_fraction=cells / mask.numel(),
                photo_mse=sq.detach().masked_select(mask).mean().item() if cells else None,
                teacher_mse=sq.detach().masked_select(~mask).mean().item() if cells != mask.numel() else None)


def trajectory(student, teacher, row, scoring, seed, rng, generator):
    rgb, coverage, photo, trust = source_arrays(row["clips"])
    student.reset()
    teacher.reset()
    logs = []
    for k in range(PLANES):
        if L.STOP:
            return None
        ticks = CF.chunk_ticks(k)
        with torch.no_grad():
            ctx = student.packer.pack(k, rgb[ticks], coverage[ticks])
            z = D.encode_pixels(student, "photo", photo[ticks])
            student_x0 = D.sample_plane(student, k, ctx, seed)
        if k in scoring:
            assert student.cv.state.next_pos == teacher.cv.state.next_pos == k
            t = rng.choice(student.later)
            losses = flow_backward(student, teacher, z, ctx, trusted_cells(trust[ticks]), t, generator)
            logs.append(losses | {"plane": k, "timestep": t})
        with torch.no_grad():
            student._forward(student_x0, 0, ctx, commit=True)
            teacher._forward(student_x0, 0, ctx, commit=True)
    assert len(logs) == len(BANDS) and student.cv.state.next_pos == teacher.cv.state.next_pos == PLANES
    return logs


def train():
    from train_vace_sim import save_checkpoint

    data_path = ROOT / "data_audit.json"
    data = json.loads(data_path.read_text())
    if data["status"] != "pass":
        raise RuntimeError("training requires the 20-sequence photo support audit")
    for name in ("student", "teacher"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    teacher, sha = CFT.build(ROOT / "teacher", CF.WH)
    student, student_sha = CFT.build(ROOT / "student", CF.WH, trainable=True)
    expected = CFT.provenance(teacher, sha)
    if CFT.provenance(student, student_sha) != expected:
        raise RuntimeError("teacher and student backbone identities differ")
    path0 = CFT2.PILOT / "checkpoint-00000.pt"
    warm = torch.load(path0, map_location="cpu", weights_only=True)
    if warm["step"] != 0 or any(warm["identity"].get(k) != v for k, v in expected.items()):
        raise ValueError("cft2 update-0 checkpoint identity differs")
    warm_weights = warm["lora"]
    CFT.restore_lora(teacher.model, warm_weights)
    CFT.restore_lora(student.model, warm_weights)
    del warm
    student.model.train()
    student.model.enable_gradient_checkpointing()
    student.packer.precompute_zero(PLANES)
    params = {k: p for k, p in student.model.named_parameters() if p.requires_grad}
    assert params and all(k.startswith("vace_blocks.") and ".lora_" in k for k in params)
    assert not any(p.requires_grad for p in teacher.model.parameters())
    optimizer = torch.optim.AdamW(params.values(), lr=CFT.LR)
    audit_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    identity = expected | {"live_roll": dict(source=L.sha256_file(path0), data=audit_sha,
                                            code=L.sha256_file(Path(__file__)),
                                            sampler=L.sha256_file(Path(D.__file__)),
                                            planes=PLANES, bands=[list(b) for b in BANDS],
                                            lr=CFT.LR, warmup=CFT.WARMUP)}
    L.atomic_json(identity, ROOT / "training_identity.json")
    sequences = data["training_sequences"]
    rng, generator = random.Random(0), torch.Generator().manual_seed(0)

    def update(step, row, scoring, rollout_seed, rng, generator, optimizer):
        started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = trajectory(student, teacher, row, scoring, rollout_seed, rng, generator)
        if out is None:
            return None
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True).item()
        if norm <= 0:
            raise RuntimeError("zero student gradient")
        optimizer.param_groups[0]["lr"] = CFT.LR * min(step / CFT.WARMUP, 1)
        optimizer.step()
        student.reset()
        teacher.reset()
        return dict(step=step, scene=row["scene"], clips=row["clips"], gradient_norm=norm,
                    losses=out, elapsed_s=perf_counter() - started, **CFT.memory())

    memory = ROOT / "memory.json"
    if not memory.exists():
        # Separate optimizer/RNG and restore warm weights so the probe never affects update 0.
        torch.cuda.reset_peak_memory_stats()
        probe_optim = torch.optim.AdamW(params.values(), lr=CFT.LR)
        result = update(1, sequences[0], [4, 12, 18, 24], 0, random.Random(0),
                        torch.Generator().manual_seed(0), probe_optim)
        if result is None:
            raise SystemExit(75)
        if result["reserved_gib"] >= torch.cuda.get_device_properties(0).total_memory / 2**30 - 1:
            raise RuntimeError(f"memory probe lacks 1 GiB of headroom: {result['reserved_gib']:.2f} GiB reserved")
        CFT.restore_lora(student.model, warm_weights)
        del probe_optim
        L.atomic_json(result | {"status": "pass", "identity": identity}, memory)
        print("MEMORY_PROBE", json.dumps(result), flush=True)
    gate = json.loads(memory.read_text())
    if gate["status"] != "pass" or gate["identity"] != identity or gate["gpu"] != L.gpu_label(CFT.DEVICE):
        raise RuntimeError("memory probe identity differs from the requested run")
    del warm_weights

    def save(path, step):
        save_checkpoint(path, params, optimizer, step, identity, rng, generator)

    latest = ROOT / "resume.pt"
    log_path = ROOT / "updates.json"
    rows = json.loads(log_path.read_text()) if log_path.is_file() else []
    complete = 0
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("resume identity differs")
        CFT.restore_lora(student.model, state["lora"])
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        generator.set_state(state["generator"])
        complete = state["step"]
        del state
    else:
        save(ROOT / "checkpoint-00000.pt", 0)
    rows = rows[:complete]
    if len(rows) != complete:
        raise ValueError("missing per-update logs before resume point")
    if complete in MILESTONES:
        milestone = ROOT / f"checkpoint-{complete:05d}.pt"
        if not milestone.exists():
            save(milestone, complete)

    for step in range(complete + 1, MILESTONES[-1] + 1):
        rng_state, noise_state = rng.getstate(), generator.get_state()
        row = rng.choice(sequences)
        scoring = [rng.randint(lo, hi) for lo, hi in BANDS]
        result = update(step, row, scoring, rng.randrange(2**20), rng, generator, optimizer)
        if result is None:
            rng.setstate(rng_state)
            generator.set_state(noise_state)
            break
        complete = step
        rows.append(result)
        print("UPDATE", json.dumps(result), flush=True)
        L.atomic_json(rows, log_path)
        if step % 5 == 0 or L.STOP:
            save(latest, step)
        if step in MILESTONES:
            save(ROOT / f"checkpoint-{step:05d}.pt", step)
        if L.STOP:
            break
    if L.STOP:
        save(latest, complete)
        raise SystemExit(75)
    L.atomic_json(dict(completed=complete, first_ten_seconds=[r["elapsed_s"] for r in rows[:10]],
                       slurm_job=os.environ.get("SLURM_JOB_ID"), **CFT.memory()), ROOT / "training.json")


@torch.no_grad()
def evaluate(step, *, output_root=ROOT, after_render=None, after_drive=None):
    path = output_root / f"checkpoint-{step:05d}.pt"
    root = output_root / "eval" / f"{step:05d}"
    root.mkdir(parents=True, exist_ok=True)
    live = D.build_live(root)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["step"] != step or saved["identity"] != json.loads((output_root / "training_identity.json").read_text()):
        raise ValueError(f"{path}: checkpoint identity differs")
    CFT.restore_lora(live.model, saved["lora"])
    del saved
    sprite = D.E.load_sprite()
    ego = D.E.sprite_keep(sprite)
    drives = {scene: D.E.drive_inputs(scene, sprite) for scene in CF.SCENES}
    a, b = (drives[scene]["variants"][True] for scene in CF.SCENES)
    try:
        causal = CF.causality_test(live, *a, *b, TICKS, cuts=(41, 93))
    except TypeError:
        if L.STOP:
            raise SystemExit(75)
        raise
    L.atomic_json(causal, root / "causality.json")
    if not causal["pass"]:
        raise RuntimeError("future-control test failed after eviction")
    result = {}
    for scene, drive in drives.items():
        rgb, coverage = drive["variants"][True]
        selected = drive["selected"]
        seen = np.where(coverage[..., None], rgb, 0)
        layer_by_seed = {}
        result[scene] = {}
        for seed in CF.BIDIR_ARMS:
            base, ref = D.baselines(scene, seed, drive)
            current = D.rollout(live, rgb, coverage, seed)[0] if step else base
            result[scene][seed] = dict(cf=D.summarize(current, drive, ego), step0=D.summarize(base, drive, ego),
                                       causvid=D.summarize(ref, drive, ego))
            layers = [("CausVid", ref), ("Update 0", base), (f"Update {step}", current)]
            layer_by_seed[seed] = layers
            if after_drive is not None:   # e.g. the ego-shadow check; returns extra per-seed metrics
                result[scene][seed].update(after_drive(root, scene, seed, selected, layers))
            ix = np.flatnonzero(selected)
            ticks = ix[np.linspace(0, len(ix) - 1, 7, dtype=int)]
            D.grid(root / f"{scene}-seed{seed}.png", [("Control", seen), *layers], ticks, f"{scene} | seed {seed}")
        CFT.compare_video(root / f"{scene}.mp4", scene, step, selected, seen, layer_by_seed)
        print("EVAL", step, scene, [r["cf"]["late_covered_mae"] for r in result[scene].values()], flush=True)
    gates = {"scene-0234": 40.7, "scene-0043": 39.6}
    means = {s: float(np.mean([r["cf"]["late_covered_mae"] for r in rows.values()])) for s, rows in result.items()}
    extra = {} if after_render is None else after_render(live, drives, ego, root)
    L.atomic_json(dict(step=step, checkpoint_sha256=L.sha256_file(path), drives=result, numeric_gate=gates,
                       two_seed_means=means, numeric_pass=all(means[s] <= gates[s] for s in gates),
                       causality_pass=causal["pass"], **extra), root / "report.json")


def self_test():
    pixels = np.ones((4, 16, 16), bool)
    pixels[0, 0, 0] = pixels[3, 8, 8] = False
    np.testing.assert_array_equal(trusted_cells(pixels), [[False, True], [True, False]])
    rgb = np.zeros((TICKS, 32, 32, 3), np.uint8)
    mask = np.ones(rgb.shape[:3], bool)
    assert good_controls(rgb, mask)
    rgb[P.FRAMES:] = 255
    assert not good_controls(rgb, mask)
    eye = np.eye(4).tolist()
    frames = [dict(t_us=2_000_000 + k * 83_333, s_us=k * 83_333, origin_to_world=eye, cam_to_ego=eye)
              for k in range(6 * P.FRAMES)]
    rigs = [{cam: f"{cam}-{k}" for cam in P.CAMS} for k in range(len(frames))]
    metas = [dict(frames=frames[i:i + P.FRAMES], rigs=rigs[i:i + P.FRAMES])
             for i in range(0, len(frames), P.FRAMES)]
    assert continuity_error(metas) is None
    for frame in frames[P.FRAMES:2 * P.FRAMES]:
        frame["s_us"] -= 500000
    assert continuity_error(metas) == "source_join"
    print("SELFTEST PASS temporal trust, source timestamps and join rejection", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("audit", "train", "eval", "self-test"))
    p.add_argument("--step", type=int, choices=MILESTONES)
    a = p.parse_args()
    signal.signal(signal.SIGUSR1, L.request_stop)
    ROOT.mkdir(parents=True, exist_ok=True)
    if a.mode == "eval":
        if a.step is None:
            p.error("eval requires --step")
        evaluate(a.step)
    else:
        {"audit": audit, "train": train, "self-test": self_test}[a.mode]()


if __name__ == "__main__":
    main()
