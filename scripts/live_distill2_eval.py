"""Held-out eval for the live distillation: fresh drives never trained on, control swaps in both directions.

For each held-out chase drive (97 ticks, ego sprite KEEP) and a distillation checkpoint:
  * late covered MAE against the drive's own control (as the 0234/0043 gate), next to the joined-CausVid teacher;
  * control swaps: drives are paired (d0, d1), (d2, d3), ...; for every pair both A->B and B->A are run at planes
    14 and 23 with free (own rollout) and oracle (teacher latent) history, scored against B's control pixels and
    judged by live_distill_verdict.paired_swap against the same case at update 0.
`--verdict` summarises the reports of steps 0/150/300 in an output folder."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import live_distill2_common as C2
import live_distill_verdict as V

CUTS = (14, 23)
SEED = 0
SHADOW_GATE = 15.0   # == live_distill.SHADOW_GATE (kept here so --verdict needs no torch)


def load_drives(sprite, E):
    drives = {}
    paths = sorted(p for p in C2.HELD_CHASE.glob("scene-*.npz") if not p.name.endswith(".partial.npz"))
    for path in paths:
        with np.load(path, allow_pickle=False) as clip:
            meta = json.loads(str(clip["meta"]))
            rgb, cov = clip["rgb"], clip["coverage"]
        if not meta["heldout"]:
            raise ValueError(f"{path} is not a held-out drive")
        drives[meta["scene"]] = dict(order=meta["order"], selected=np.ones(len(rgb), bool), source=meta,
                                     variants={False: (rgb, cov), True: E.ego_control(rgb, cov, sprite)})
    # Parallel export workers can overshoot the target; evaluate the first HELD_TARGET in the fixed candidate order.
    ordered = dict(sorted(drives.items(), key=lambda item: item[1]["order"])[:C2.HELD_TARGET])
    if len(ordered) < C2.HELD_MIN:
        raise RuntimeError(f"only {len(ordered)} held-out drives exported")
    return ordered


def teacher_latents(drives):
    out = {}
    for scene in drives:
        saved = torch.load(C2.HELD_BANK / f"chase-{scene}.pt", map_location="cpu", weights_only=True)
        if saved["scene"] != scene or not saved["identity"].get("heldout"):
            raise ValueError(f"held-out teacher latent for {scene} has the wrong provenance")
        out[scene] = saved["z"]
    return out


@torch.no_grad()
def teacher_rgb(drives, latents, L):
    """Decode each held-out teacher latent once with the full Wan VAE (cached as uint8)."""
    from train_vace_sim import load_codec

    missing = [s for s in drives if not (C2.HELD_RGB / f"{s}.npz").is_file()]
    if missing:
        vae = load_codec(torch.device("cuda"), torch.bfloat16, disable_mmap=True)
        for scene in missing:
            rgb = L.decode_rgb(vae, latents[scene].to("cuda", torch.bfloat16))[:len(drives[scene]["selected"])]
            C2.HELD_RGB.mkdir(parents=True, exist_ok=True)
            staged = C2.HELD_RGB / f"{scene}.partial.npz"
            np.savez_compressed(staged, rgb=rgb)
            staged.replace(C2.HELD_RGB / f"{scene}.npz")
        del vae
        torch.cuda.empty_cache()
    out = {}
    for scene in drives:
        with np.load(C2.HELD_RGB / f"{scene}.npz") as data:
            out[scene] = data["rgb"]
    return out


def pairs(scenes):
    scenes = list(scenes)
    out = []
    for a, b in zip(scenes[0::2], scenes[1::2]):
        out += [(a, b), (b, a)]
    return out


def evaluate(step, ckpt_root, out_root):
    import live_distill as LD

    D, CF, CFT, L, E = LD.D, LD.CF, LD.CFT, LD.L, LD.E
    root = out_root / f"{step:05d}"
    root.mkdir(parents=True, exist_ok=True)
    marker = C2.claim(root / "report.json")
    if marker is None:
        raise SystemExit(f"another job is evaluating {root}")
    try:
        path = ckpt_root / f"checkpoint-{step:05d}.pt"
        sprite = E.load_sprite()
        ego = E.sprite_keep(sprite)
        drives = load_drives(sprite, E)
        latents = teacher_latents(drives)
        causvid = teacher_rgb(drives, latents, L)
        live = D.build_live(root)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["step"] != step or saved["identity"] != json.loads((ckpt_root / "training_identity.json").read_text()):
            raise ValueError(f"{path}: checkpoint identity differs")
        CFT.restore_lora(live.model, saved["lora"])
        del saved
        report = dict(step=step, checkpoint=str(path), checkpoint_sha256=L.sha256_file(path), seed=SEED,
                      drives={}, swaps={})
        free, crops = {}, []
        for scene, drive in drives.items():
            rgb, cov = drive["variants"][True]
            frames, _, prefix = D.rollout(live, rgb, cov, SEED, need_latents=True)
            free[scene] = frames, prefix
            late = np.arange(len(frames))[len(frames) * 2 // 3:]
            report["drives"][scene] = dict(student=D.summarize(frames, drive, ego),
                                           causvid=D.summarize(causvid[scene], drive, ego),
                                           shadow_contrast=dict(student=LD.shadow_contrast(frames, sprite, late)[0],
                                                                causvid=LD.shadow_contrast(causvid[scene], sprite, late)[0]))
            crops.append((scene, frames[late[-8]], causvid[scene][late[-8]]))
            seen = np.where(cov[..., None], rgb, 0)
            ticks = np.linspace(0, len(rgb) - 1, 7, dtype=int)
            D.grid(root / f"{scene}.png", [("Control", seen), ("CausVid teacher", causvid[scene]),
                                           (f"Update {step}", frames)], ticks, f"held-out {scene} | seed {SEED}")
            print("HELDOUT_DRIVE", step, scene, json.dumps({f"{k}_late_mae": report["drives"][scene][k]["late_covered_mae"]
                                                            for k in ("student", "causvid")}
                                                           | {f"{k}_shadow": v for k, v in report["drives"][scene]["shadow_contrast"].items()}), flush=True)
            L.atomic_json(report, root / "partial.json")
            marker.touch()   # keep the claim fresh during a long eval
        # One crop sheet of the area under our car: a late tick per drive, CausVid next to the student.
        stack = lambda i: np.stack([c[i] for c in crops])
        LD.shadow_crops(root / "shadow-crops.png", sprite, [("CausVid", stack(2)), (f"Update {step}", stack(1))],
                        list(range(len(crops))), f"held-out contact shadow, update {step} (rows: "
                        + ", ".join(c[0].removeprefix("scene-") for c in crops) + ")")
        for a, b in pairs(drives):
            da, db = drives[a], drives[b]
            n = len(da["selected"])
            rgb, cov = da["variants"][True]
            swap = db["variants"][True]
            refa, ca = da["variants"][False]
            refb, cb = db["variants"][False]
            common = ca[:n] & cb[:n] & ~ego
            frames, prefix = free[a]
            case = {}
            for k in CUTS:
                t0, t1 = CF.chunk_ticks(k)[0], CF.chunk_ticks(k)[-1] + 1
                args = dict(cut=k, free_prefix=prefix)
                results = {
                    "free": frames[:t1],
                    "free_swap": D.rollout(live, rgb[:t1], cov[:t1], SEED, swap=swap, **args)[0],
                    "oracle": D.rollout(live, rgb[:t1], cov[:t1], SEED, oracle=latents[a], **args)[0],
                    "oracle_swap": D.rollout(live, rgb[:t1], cov[:t1], SEED, oracle=latents[a], swap=swap, **args)[0],
                }
                if not all(np.array_equal(x[:t0], frames[:t0]) for x in results.values()):
                    raise RuntimeError(f"future control changed the decoded prefix at plane {k}")
                ticks = slice(t0, t1)
                scores = {name: dict(vs_original=D.error(x, refa, common, ticks), vs_swapped=D.error(x, refb, common, ticks))
                          for name, x in results.items()}
                case[str(k)] = {"scores": scores}
                if k == max(CUTS):
                    panels = [(f"{a} control", np.where(cov[..., None], rgb, 0)),
                              (f"{b} control", np.where(swap[1][..., None], swap[0], 0)), *results.items()]
                    D.grid(root / f"swap-{a}-to-{b}.png", panels, [t0, t1 - 1], f"{a} history, {b} control at plane {k}")
            report["swaps"][f"{a}->{b}"] = {"control_swap": case}
            print("HELDOUT_SWAP", step, a, b, json.dumps({k: v["scores"]["free_swap"] for k, v in case.items()}),
                  flush=True)
            L.atomic_json(report, root / "partial.json")
            marker.touch()   # keep the claim fresh during a long eval
        L.atomic_json(report, root / "report.json")
        (root / "partial.json").unlink(missing_ok=True)
    finally:
        C2.release(marker)


def verdict(out_root):
    reports = {}
    for step in (0, 150, 300):
        path = out_root / f"{step:05d}" / "report.json"
        if path.is_file():
            reports[step] = json.loads(path.read_text())
    if 0 not in reports:
        raise SystemExit("the held-out update-0 report is required for paired swaps")
    zero = reports[0]
    out = {}
    for step, report in reports.items():
        late = {s: r["student"]["late_covered_mae"] for s, r in report["drives"].items()}
        late0 = {s: zero["drives"][s]["student"]["late_covered_mae"] for s in late}
        teacher = {s: r["causvid"]["late_covered_mae"] for s, r in report["drives"].items()}
        swaps = {case: V.paired_swap(r, zero["swaps"][case]) for case, r in report["swaps"].items()}
        rows = [row for case in swaps.values() for plane in case.values() for row in plane.values()]
        shadow = {s: r["shadow_contrast"]["student"] for s, r in report["drives"].items()}
        out[step] = {
            "drives": len(late),
            "shadow_contrast_mean": float(np.mean(list(shadow.values()))),
            "shadow_contrast_causvid_mean": float(np.mean([r["shadow_contrast"]["causvid"]
                                                           for r in report["drives"].values()])),
            "shadow_gate_pass": all(v >= SHADOW_GATE for v in shadow.values()),
            "shadow_ratio_min": min(r["shadow_contrast"]["student"] / r["shadow_contrast"]["causvid"]
                                    for r in report["drives"].values() if r["shadow_contrast"]["causvid"] > 0),
            "shadow_pass_strict": all(r["shadow_contrast"]["student"] >= .5 * r["shadow_contrast"]["causvid"]
                                      for r in report["drives"].values()),
            "shadow_per_drive": shadow,
            "late_covered_mae_mean": float(np.mean(list(late.values()))),
            "update0_mean": float(np.mean(list(late0.values()))),
            "causvid_mean": float(np.mean(list(teacher.values()))),
            "drives_better_than_update0": sum(late[s] < late0[s] for s in late),
            "per_drive": {s: dict(student=late[s], update0=late0[s], causvid=teacher[s]) for s in late},
            "swap_cases": len(rows),
            "swap_pass_fraction": sum(r["passes"] for r in rows) / len(rows) if rows else None,
            "mean_extra_drop": float(np.mean([r["extra_drop"] for r in rows])) if rows else None,
            "mean_preference_margin": float(np.mean([r["preference_margin"] for r in rows])) if rows else None,
            "swaps": swaps,
        }
    print(json.dumps(out, indent=2))


def self_test():
    assert pairs(["a", "b", "c", "d", "e"]) == [("a", "b"), ("b", "a"), ("c", "d"), ("d", "c")]
    scenes = C2.heldout_candidates()
    lists = json.loads(C2.TEMPORAL.read_text())
    assert scenes and not set(scenes) & (set(C2.EVAL_DRIVES) | set(lists["final"])) and set(scenes) <= set(lists["decision"])
    assert scenes == C2.heldout_candidates()
    print(f"SELFTEST PASS held-out pairs both directions; {len(scenes)} fresh decision-list candidates", flush=True)


def main():
    import signal

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt-root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--step", type=int, choices=(0, 150, 300))
    p.add_argument("--verdict", action="store_true")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.verdict:
        verdict(a.out)
    else:
        import live_step1 as L
        signal.signal(signal.SIGUSR1, L.request_stop)
        evaluate(a.step, a.ckpt_root, a.out)


if __name__ == "__main__":
    main()
