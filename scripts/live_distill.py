"""Distill current-control layout from CausVid into the causal CF++ VACE adapter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
from time import perf_counter, sleep

import numpy as np
import torch
import torch.nn.functional as F

import live_roll as R

D, CF, CFT, CFT2, L = R.D, R.CF, R.CFT, R.CFT2, R.L
E = D.E
ROOT = CF.RUN / "live_distill/832x480"
BANK = ROOT / "bank"
AUDIT = R.ROOT / "data_audit.json"
POOL = 4
MISMATCH_FRACTION = .25
PHOTO_FRACTION = .20


def audited():
    audit = json.loads(AUDIT.read_text())
    if audit["status"] != "pass":
        raise ValueError("continuous training data did not pass its audit")
    return {r["scene"]: r for r in audit["inspected"]}, {r["scene"] for r in audit["training_sequences"]}


def controls(domain, row, photos=False):
    if domain == "photo":
        rgb, cov, photo, trust = R.source_arrays(row["clips"], include_photo=photos)
        return rgb, cov, photo, trust
    path = ROOT / "chase" / f"{row['scene']}.npz"
    with np.load(path, allow_pickle=False) as clip:
        meta = json.loads(str(clip["meta"]))
        if meta["scene"] != row["scene"] or meta["row"] != row["clips"] or meta["wh"] != list(CF.WH):
            raise ValueError(f"chase controls differ from the audit: {path}")
        rgb, cov = E.ego_control(clip["rgb"], clip["coverage"], E.load_sprite())
    return rgb, cov, None, None


@torch.no_grad()
def bank():
    from train_vace_sim import load_codec
    from vace_aligned import encode_context

    rows, photo_scenes = audited()
    BANK.mkdir(parents=True, exist_ok=True)
    device, dtype = CFT.DEVICE, CFT.DTYPE
    L.check_env()
    model, warm_sha = L.load_vace_with_lora(device, dtype, step=3000)
    vae = load_codec(device, dtype, disable_mmap=True)
    state, _ = L.load_causvid(L.causvid_path(), CF.BIDIR.parent)
    converted = L.convert_wan_state(state)
    before = L.vace_fingerprint(model)
    L.check_swap_names(L.base_parameters(model), converted)
    L.swap_backbone(model, converted)
    del state, converted
    if L.vace_fingerprint(model) != before:
        raise RuntimeError("CausVid swap changed the teacher VACE branch")
    text = torch.zeros((1, 1, model.config.text_dim), device=device, dtype=dtype)
    noises, nsha = E.load_noises()
    ident = dict(warm_sha=warm_sha, causvid_sha=L.CAUSVID_SHA256, noise_sha=nsha[0], teacher_steps=list(L.CAUSVID_TIMESTEPS),
                 dtype=str(dtype), scale=E.SCALE, audit=L.sha256_file(AUDIT), sprite=L.sha256_file(E.SPRITE),
                 code=E.code_hashes())
    ordered = sorted(rows, key=lambda scene: (-rows[scene]["dense"], scene))
    idle_since = perf_counter()
    while not L.STOP:
        waiting = []
        for scene in ordered:
            if (ROOT / "chase" / f"{scene}.npz").is_file():
                waiting.append(("chase", scene))
            if scene in photo_scenes:
                waiting.append(("photo", scene))
        work = [(domain, scene) for domain, scene in waiting if not (BANK / f"{domain}-{scene}.pt").is_file()]
        if not work:
            if (ROOT / "chase_done.json").is_file():
                L.atomic_json(dict(identity=ident, count=len(waiting)), ROOT / "bank_done.json")
                return
            if perf_counter() - idle_since > 20 * 60:
                raise RuntimeError("teacher bank has waited 20 minutes for new chase controls")
            sleep(15)
            continue
        domain, scene = work[0]
        started = perf_counter()
        rgb, cov, _, _ = controls(domain, rows[scene])
        ctx = [encode_context(vae, *clip) for clip in E.joined_inputs(rgb, cov)]
        z = E.causvid_joined(model, ctx, text, noises[0], E.SCALE, 0)
        if z is None:
            break
        if z.shape != (1, 16, R.PLANES, CF.WH[1] // 8, CF.WH[0] // 8) or not torch.isfinite(z).all():
            raise RuntimeError(f"{scene}: invalid stitched teacher latent")
        path = BANK / f"{domain}-{scene}.pt"
        L.atomic_torch_save(dict(domain=domain, scene=scene, clips=rows[scene]["clips"], z=z.cpu(), identity=ident), path)
        print(f"TEACHER_READY {domain} {scene} {perf_counter()-started:.1f}s", flush=True)
        idle_since = perf_counter()
    raise SystemExit(75)


def pooled_layout_loss(x0, teacher, covered):
    """Compare low spatial frequencies over visible content at the teacher's own latent stride."""
    wt = covered[:, :, 0].float()
    errors = (x0 - teacher.float())[:, :, 0]
    counts = F.avg_pool2d(wt, POOL, stride=POOL)
    residual = F.avg_pool2d(errors * wt, POOL, stride=POOL) / counts.clamp_min(1e-6)
    return (residual.square() * counts).sum() / (counts.sum().clamp_min(1e-6) * errors.shape[1])


def backward(student, clean, ctx, teacher, covered, photo_mask, t, generator):
    epsilon = torch.randn(teacher.shape, generator=generator).to(student.device)
    sigma = CF.sigma_of(t)
    noisy = torch.lerp(clean.float(), epsilon, sigma).to(student.dtype)
    with student.cv.differentiable_step(**student.forward_kwargs(noisy, t, ctx)) as pred:
        x0 = noisy.float() - sigma * pred.float()
        layout = pooled_layout_loss(x0, teacher, covered * ~photo_mask)
        fraction = photo_mask.float().mean().item()
        photo = None if not fraction else (pred.float() - (epsilon - clean.float())).square().masked_select(
            photo_mask.expand_as(pred)).mean()
        loss = layout if photo is None else layout + .20 * photo
        (loss / len(R.BANDS)).backward()
    return dict(layout=layout.detach().item(), photo_flow=None if photo is None else photo.detach().item(),
                photo_fraction=fraction)


def case_data(path, audit_rows, expected_bank):
    data = torch.load(path, weights_only=True, map_location="cpu")
    domain, scene = data["domain"], data["scene"]
    row = audit_rows[scene]
    if data["identity"] != expected_bank or data["clips"] != row["clips"] or path.stem != f"{domain}-{scene}":
        raise ValueError(f"{path}: teacher bank row has different provenance")
    return data["z"], controls(domain, row, photos=domain == "photo")


def trajectory(student, case, prefix, switch, scoring, rollout_seed, rng, generator):
    student.reset()
    logs = []
    for k in range(R.PLANES):
        if L.STOP:
            return None
        teacher, (rgb, cov, photo, trust) = prefix if prefix is not None and k < switch else case
        ticks = CF.chunk_ticks(k)
        with torch.no_grad():
            ctx = student.packer.pack(k, rgb[ticks], cov[ticks])
            generated = D.sample_plane(student, k, ctx, rollout_seed)
            photo_z = None
            if photo is not None:
                target_photo = D.encode_pixels(student, "photo_target", case[1][2][ticks])
                if prefix is not None and k < switch:
                    photo_z = D.encode_pixels(student, "photo_donor", prefix[1][2][ticks])
                else:
                    photo_z = target_photo
        if k in scoring:
            z = teacher[:, :, k:k + 1].to(student.device, student.dtype)
            pixel_cov = cov[ticks]
            f, h, w = pixel_cov.shape
            cov_cells = torch.from_numpy(pixel_cov.reshape(f, h // 8, 8, w // 8, 8).mean((0, 2, 4)))
            cov_cells = cov_cells[None, None, None].to(student.device, torch.float32)
            mask = (np.zeros((h // 8, w // 8), bool) if trust is None else R.trusted_cells(trust[ticks]))
            mask = torch.from_numpy(mask)[None, None, None].to(student.device)
            clean = z if photo_z is None else torch.where(mask, photo_z, z)
            t = rng.choice(student.later)
            logs.append(backward(student, clean, ctx, z, cov_cells, mask, t, generator) | {"plane": k, "t": t})
        with torch.no_grad():
            student._forward(generated, 0, ctx, commit=True)
    assert len(logs) == len(R.BANDS) and student.cv.state.next_pos == R.PLANES
    return logs


def bank_paths():
    return {domain: sorted(BANK.glob(f"{domain}-scene-*.pt")) for domain in ("chase", "photo")}


def train(until):
    from train_vace_sim import save_checkpoint

    paths = bank_paths()
    if len(paths["chase"]) < 4 or len(paths["photo"]) < 2:
        raise RuntimeError("need at least four chase and two photo-bank latents to start")
    rows, _ = audited()
    reference = torch.load(paths["chase"][0], map_location="cpu", weights_only=True)["identity"]
    if reference["audit"] != L.sha256_file(AUDIT):
        raise ValueError("the teacher bank's data audit differs")
    build = ROOT / "student"
    build.mkdir(exist_ok=True)
    student, sha = CFT.build(build, CF.WH, trainable=True)
    expected = CFT.provenance(student, sha)
    source = CFT2.PILOT / "checkpoint-00000.pt"
    warm = torch.load(source, map_location="cpu", weights_only=True)
    if warm["step"] != 0 or any(warm["identity"].get(k) != v for k, v in expected.items()):
        raise ValueError("update-0 provenance differs")
    weights0 = warm["lora"]
    del warm
    CFT.restore_lora(student.model, weights0)
    student.model.train()
    student.model.enable_gradient_checkpointing()
    student.packer.precompute_zero(R.PLANES)
    params = {name: p for name, p in student.model.named_parameters() if p.requires_grad}
    assert params and all(name.startswith("vace_blocks.") and ".lora_" in name for name in params)
    ident = expected | {"distillation": {
        "audit": L.sha256_file(AUDIT), "bank": reference, "initial": L.sha256_file(source),
        "code": L.sha256_file(Path(__file__)), "rollout": L.sha256_file(Path(R.__file__)),
        "sampler": L.sha256_file(Path(D.__file__)), "bands": [list(b) for b in R.BANDS],
        "pool": POOL, "mismatch_fraction": MISMATCH_FRACTION, "photo_fraction": PHOTO_FRACTION,
        "timesteps": student.later, "lr": CFT.LR, "warmup": CFT.WARMUP,
    }}
    L.atomic_json(ident, ROOT / "training_identity.json")
    rng, generator = random.Random(0), torch.Generator().manual_seed(0)

    def one_update(step, path, donor, switch, scoring, rollout_seed, rng, generator, optimizer):
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        target = case_data(path, rows, reference)
        prefix = None if donor is None else case_data(donor, rows, reference)
        losses = trajectory(student, target, prefix, switch, scoring, rollout_seed, rng, generator)
        if losses is None:
            return None
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True).item()
        if norm <= 0:
            raise RuntimeError("zero VACE LoRA gradient")
        optimizer.param_groups[0]["lr"] = CFT.LR * min(step / CFT.WARMUP, 1.0)
        optimizer.step()
        student.reset()
        return dict(step=step, target=path.stem, donor=None if donor is None else donor.stem, switch=switch,
                    scoring=scoring, grad=norm, losses=losses, seconds=perf_counter() - start, **CFT.memory())

    memory = ROOT / "memory.json"
    if not memory.is_file():
        torch.cuda.reset_peak_memory_stats()
        probe_optim = torch.optim.AdamW(params.values(), lr=CFT.LR)
        # Exercise the additional photo encoder and the longest, mismatched-history backward.
        probe = one_update(1, paths["photo"][0], paths["photo"][1], 18, [4, 12, 18, 24], 0,
                           random.Random(0), torch.Generator().manual_seed(0), probe_optim)
        if probe is None:
            raise SystemExit(75)
        if probe["reserved_gib"] >= torch.cuda.get_device_properties(0).total_memory / 2**30 - 1:
            raise RuntimeError("rollout does not fit with at least 1 GiB of headroom")
        CFT.restore_lora(student.model, weights0)
        del probe_optim
        L.atomic_json(probe | {"identity": ident, "pass": True}, memory)
        print("DISTILL_MEMORY", json.dumps(probe), flush=True)
    del weights0
    gate = json.loads(memory.read_text())
    if not gate["pass"] or gate["identity"] != ident or gate["gpu"] != L.gpu_label(CFT.DEVICE):
        raise RuntimeError("memory gate does not match this run")

    optimizer = torch.optim.AdamW(params.values(), lr=CFT.LR)
    latest, log = ROOT / "resume.pt", ROOT / "updates.json"
    history = json.loads(log.read_text()) if log.is_file() else []
    complete = 0

    def save(step, path):
        save_checkpoint(path, params, optimizer, step, ident, rng, generator)

    if latest.is_file():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["identity"] != ident:
            raise ValueError("resumed pilot identity differs")
        CFT.restore_lora(student.model, saved["lora"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.setstate(saved["rng"])
        generator.set_state(saved["generator"])
        complete = saved["step"]
        del saved
    history = history[:complete]
    if len(history) != complete:
        raise ValueError("missing update logs before resume")
    if complete in R.MILESTONES and not (ROOT / f"checkpoint-{complete:05d}.pt").exists():
        save(complete, ROOT / f"checkpoint-{complete:05d}.pt")
    for step in range(complete + 1, until + 1):
        rng_state, noise_state = rng.getstate(), generator.get_state()
        cohorts = bank_paths()
        group = cohorts["photo" if rng.random() < PHOTO_FRACTION else "chase"]
        path = rng.choice(group)
        wrong = [candidate for candidate in group if candidate != path]
        donor = rng.choice(wrong) if wrong and rng.random() < MISMATCH_FRACTION else None
        scored = [rng.randint(lo, hi) for lo, hi in R.BANDS]
        switch = rng.choice(scored[2:]) if donor is not None else None
        entry = one_update(step, path, donor, switch, scored, rng.randrange(2**20), rng, generator, optimizer)
        if entry is None:
            rng.setstate(rng_state)
            generator.set_state(noise_state)
            break
        complete = step
        entry["bank_counts"] = {key: len(value) for key, value in cohorts.items()}
        history.append(entry)
        print("DISTILL_UPDATE", json.dumps(entry), flush=True)
        L.atomic_json(history, log)
        if step % 5 == 0 or L.STOP:
            save(step, latest)
        if step in R.MILESTONES:
            save(step, ROOT / f"checkpoint-{step:05d}.pt")
        if L.STOP:
            break
    if L.STOP:
        save(complete, latest)
        raise SystemExit(75)
    L.atomic_json(dict(completed=complete, first_ten_seconds=[r["seconds"] for r in history[:10]], **CFT.memory()),
                  ROOT / "training.json")


def swap_eval(live, drives, ego, root):
    a, b = drives[D.SCREEN_SCENE], drives["scene-0234"]
    n = D.SCREEN_TICKS
    rgb, cov = (x[:n] for x in a["variants"][True])
    swap = b["variants"][True]
    refa, ca = a["variants"][False]
    refb, cb = b["variants"][False]
    common = ca[:n] & cb[:n] & ~ego & (a["selected"][:n] & b["selected"][:n])[:, None, None]
    free, _, prefix = D.rollout(live, rgb, cov, 0, need_latents=True)
    saved = torch.load(D.ROOT / "causvid-scene-0043-s0.pt", weights_only=True, map_location="cpu")
    if saved["source"] != a["source"]:
        raise ValueError("wrong-drive test oracle has a different source")
    oracle = saved["z"]
    thresholds = {14: 44.47, 23: 47.27}
    report = {}
    for k in D.CUTS:
        t0, t1 = CF.chunk_ticks(k)[0], CF.chunk_ticks(k)[-1] + 1
        args = dict(cut=k, free_prefix=prefix)
        results = {
            "free": free[:t1],
            "free_swap": D.rollout(live, rgb[:t1], cov[:t1], 0, swap=swap, **args)[0],
            "oracle": D.rollout(live, rgb[:t1], cov[:t1], 0, oracle=oracle, **args)[0],
            "oracle_swap": D.rollout(live, rgb[:t1], cov[:t1], 0, oracle=oracle, swap=swap, **args)[0],
        }
        if not all(np.array_equal(x[:t0], free[:t0]) for x in results.values()):
            raise RuntimeError(f"future control changed the decoded prefix at plane {k}")
        tick_slice = slice(t0, t1)
        scores = {name: dict(vs_original=D.error(x, refa, common, tick_slice),
                             vs_swapped=D.error(x, refb, common, tick_slice)) for name, x in results.items()}
        visible_original = np.where(cov[..., None], rgb, 0)
        visible_swap = np.where(swap[1][:n, ..., None], swap[0][:n], 0)
        panels = [("0043 control", visible_original), ("0234 control", visible_swap), *results.items()]
        D.grid(root / f"swap-plane{k}.png", panels, [t0, t1 - 1], f"Matched history and current control swap, plane {k}")
        D.video(root / f"swap-plane{k}.mp4", D.SCREEN_SCENE, "Current control swap", a["selected"][t0-4:t1],
                [(label, x[t0-4:t1]) for label, x in panels], tick_offset=t0 - 4)
        chosen = scores["oracle_swap"]
        report[k] = {"scores": scores, "threshold": thresholds[k],
                     "pass": chosen["vs_swapped"] <= thresholds[k],
                     "prefers_swapped": chosen["vs_swapped"] < chosen["vs_original"]}
        print("DISTILL_SWAP", k, json.dumps(report[k]), flush=True)
    L.atomic_json(report, root / "swap.json")
    return dict(control_swap=report, swap_numeric_pass=all(item["pass"] for item in report.values()))


def self_test():
    z = torch.zeros(1, 16, 1, 8, 8)
    wt = torch.ones(1, 1, 1, 8, 8)
    pattern = (torch.arange(8) % 2 * 2 - 1)[None, None, None, None, :].expand_as(z)
    assert pooled_layout_loss(z + 1, z, wt) == 1
    assert pooled_layout_loss(pattern, z, wt) == 0
    wt[:, :, :, :4] = 0
    z[:, :, :, :4] = 100
    assert pooled_layout_loss(z, torch.zeros_like(z), wt) == 0
    print("SELFTEST PASS low-pass layout preserves visible weighting and ignores uncoupled high frequencies", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("bank", "train", "eval", "self-test"))
    p.add_argument("--step", type=int, choices=R.MILESTONES)
    a = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGUSR1, L.request_stop)
    if a.action in ("train", "eval") and a.step is None:
        p.error("train and eval require --step")
    if a.action == "train":
        train(a.step)
    elif a.action == "eval":
        R.evaluate(a.step, output_root=ROOT, after_render=swap_eval)
    elif a.action == "bank":
        bank()
    else:
        self_test()


if __name__ == "__main__":
    main()
