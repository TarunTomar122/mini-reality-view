"""Render paired, cold-start S2 dev drives for scripts/score_rgb.py. See council/S2-rollout.md."""
import argparse
import hashlib
import io
import json
import os
import sys
import time
import zlib
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrv import wan_causal as WK, wan_cond as WC, wan_plan as WP, wan_stage as WS
from wan_s2_preview import causal_rollout


def load_tensor(raw):
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)


def load_checkpoints(a):
    arms = {}
    configs = {}
    for arm, path, field in (("teacher", a.teacher, "trainable"), ("warm", a.warm, "student"), ("ema", a.ema, "ema")):
        if not path:
            continue
        ck_path = Path(path).resolve()
        if ck_path.is_relative_to("/dev/shm"):
            raise SystemExit(f"{path}: use a copied checkpoint outside /dev/shm")
        raw = ck_path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        ck = load_tensor(raw)
        del raw
        weights = ck.get(field)
        if not weights or ck.get("timing") or (ck.get("kind") == "wan_s2") != (arm != "teacher"):
            raise SystemExit(f"{path}: expected a {arm} checkpoint containing {field} weights")
        step = int(ck["step"])
        ident = {"snapshot": path, "snapshot_step": step, "weights": field, "ckpt_sha": sha[:16], "ckpt_sha256": sha,
                 "weights_sha16": WC.tensor_sha(weights.items())}
        if arm == "teacher":
            teacher = ck
            ident["code_sha"] = ck.get("code_sha")
        else:
            pin = ck["s1"]
            if (pin["sha256"], pin["step"]) != (arms["teacher"][1]["ckpt_sha256"], arms["teacher"][1]["snapshot_step"]):
                raise SystemExit(f"{path}: S1 checkpoint differs from the trainer's pinned teacher")
            if ck["data"]["manifest_sha16"] != a.manifest_sha[:16]:
                raise SystemExit(f"{path}: render manifest differs from the training manifest")
            warm_steps, dmd_step, ema_updates = (int(ck[k]) for k in ("warm_steps", "dmd_step", "ema_updates"))
            if arm == "warm" and not (step == warm_steps > 0 and dmd_step == 0):
                raise SystemExit(f"{path}: expected the exact warm-end checkpoint")
            if arm == "ema" and not (step == warm_steps + dmd_step and dmd_step > 0 and ema_updates > 0):
                raise SystemExit(f"{path}: expected a DMD checkpoint with EMA updates")
            ident.update(warm_steps=warm_steps, dmd_step=dmd_step, ema_updates=ema_updates, code_sha=ck.get("code_sha16"))
        arms[arm] = weights, ident
        configs[arm] = ck["cfg"]

    cfg = configs["teacher"]
    spec = configs["warm"]["s2"]
    if any(configs[arm] != {**cfg, "s2": spec} for arm in arms if arm != "teacher"):
        raise SystemExit("teacher, warm and EMA must share the backbone and conditioning config, and the S2 arms must share a sampler")
    if "ema" in arms and arms["warm"][1]["warm_steps"] != arms["ema"][1]["warm_steps"]:
        raise SystemExit("warm and EMA checkpoints have different warm-end updates")
    sub = spec["substeps"]
    if (len(sub) != 4 or not (1000 >= sub[0] > sub[1] > sub[2] > sub[3] > 0)
            or spec["t_commit"] != 0.0 or spec["window"] != WK.WINDOW):
        raise SystemExit(f"incompatible S2 sampler: {spec}")
    if cfg["n_extra"] != WC.N_EXTRA or tuple(cfg["tok_grid"]) != WC.TOK_GRID:
        raise SystemExit("checkpoint input layout differs from the renderer")
    return arms, cfg, spec, {k: teacher[k] for k in ("guide_version", "base_sha", "vae_sha")}


def load_drive(a, sc, manifest, guide_version, use_tokens):
    def pinned(path):
        expected = WS.entry(manifest, path)["sha256"]
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise SystemExit(f"{path}: bytes differ from the input manifest")
        return raw

    ep, gp, tp = (f"{d}/{sc}.pt" for d in (a.enc, a.guides, a.tokens))
    meta = load_tensor(pinned(ep))
    meta = {k: meta[k] for k in ("ticks", "ok", "hard")}
    ticks, hard = meta["ticks"].tolist(), meta["hard"].tolist()
    if not ticks or len(ticks) != len(hard) or len(ticks) != len(meta["ok"]):
        raise SystemExit(f"{ep}: expected nonempty, aligned ticks and flags")
    guide = load_tensor(pinned(gp))
    WC.check_guide(gp, guide, json.loads(pinned(f"{a.guides}/{sc}.json")), ticks, hard, sc, guide_version)
    tok = None
    if use_tokens:
        side = json.loads(pinned(f"{a.tokens}/{sc}.json"))
        names = {"guide_sha": gp, "enc_sha": ep, "sha256": tp}
        if (not side.get("complete") or not side.get("shared_pass_ok") or not side.get("weights_sha")
                or side.get("guide_version") != guide_version
                or any(side.get(k) != WS.entry(manifest, p)["sha256"] for k, p in names.items())):
            raise SystemExit(f"{tp}: incomplete tokens or mismatched guide / enc provenance")
        tok = load_tensor(pinned(tp))
        if not torch.equal(tok["ticks"], meta["ticks"]) or not torch.equal(tok["hard"], meta["hard"]):
            raise SystemExit(f"{tp}: token ticks or hard flags differ from enc")
    return meta, guide["rgb"], WC.src_lowres(guide["src"]), tok


@torch.no_grad()
def prepare_drive(vae, meta, guide, src_lr, tok, tt, dev):
    """S1 segment/codec alignment, with one causal stream per non-hard, consecutive run."""
    parts = []
    for seg in WP.segments(meta["ticks"].tolist(), meta["hard"].tolist()):
        n_planes = 1 + (len(seg) + 2) // 4
        frames = seg + [seg[-1]] * (4 * n_planes - 3 - len(seg))
        spans = WP.latent_spans(n_planes)
        video = guide[frames].permute(1, 0, 2, 3)[None].to(dev, torch.float32).div_(127.5).sub_(1)
        extra = torch.cat([WC.wan_encode(vae, video).cpu(), WC.fold_src(src_lr[frames], spans)[None]], 1)
        tk = ray = None
        if tok is not None:
            idx = torch.tensor([[frames[i] for i in WP.token_slots(span, tt)] for span in spans])
            tk, ray = tok["tokens"][idx][None], tok["rays"][idx][None]
        parts.append((seg, [[frames[i] for i in span] for span in spans], (extra, tk, ray)))
    return parts


@torch.no_grad()
def render_drive(model, vae, sc, meta, parts, seed, spec, dtype, dev, *, window=WK.WINDOW):
    ticks = meta["ticks"]
    rgb = torch.zeros(len(ticks), 3, 256, 512, dtype=torch.uint8)
    restart = meta["hard"].bool().clone()
    segments = []
    for seg, spans, (extra, tok, ray) in parts:
        first = int(ticks[seg[0]])
        # One S1 noise key for the whole causal stream (window start 0).
        noise = zlib.crc32(f"{sc}|{seed}|{first}|0".encode())
        inp = (extra.to(dev), tok.to(dev) if tok is not None else None,
               ray.to(dev, torch.float32) if ray is not None else None, torch.ones(1, dtype=torch.bool, device=dev))
        generated, appends, max_cache = causal_rollout(
            model, inp, spec["substeps"], spec["t_commit"], noise, dtype, dev, dev, window=window)
        # Wan's VAE starts a fresh causal decoder cache on each call. Its entire input is generated.
        video = WC.wan_decode(vae, generated)[0]
        if (video.shape != (3, 4 * len(spans) - 3, 256, 512) or not torch.isfinite(generated).all()
                or not torch.isfinite(video).all()):
            raise RuntimeError(f"{sc} at tick {first}: invalid generated video {tuple(video.shape)}")
        rgb[seg] = ((video[:, :len(seg)].permute(1, 0, 2, 3) + 1) * 127.5).round().byte().cpu()
        restart[seg[0]] = True
        segments.append({"ticks": [int(ticks[i]) for i in seg], "plane_ticks": ticks[torch.tensor(spans)].tolist(),
                         "noise_seed": noise, "cache_appends_per_layer": appends, "max_cached_planes": max_cache})
    return {**meta, "src_ticks": ticks.clone(), "restart": restart, "rgb": rgb, "seed": seed, "segments": segments,
            "rgb_sha": hashlib.sha256(rgb.numpy().tobytes()).hexdigest(), "swap_from": -1, "other": "", "s": -1.0}


def main(argv=None):
    started = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", required=True, help="S2 trainer's pinned s1_teacher.pt")
    p.add_argument("--warm", required=True, help="numbered checkpoint at the exact warm-end update")
    p.add_argument("--ema", help="numbered DMD checkpoint with EMA weights")
    p.add_argument("--ema_cold_only", action="store_true", help="render just EMA with zero retained attention planes")
    p.add_argument("--out", required=True, help="new folder for arm directories and the RGB manifest")
    p.add_argument("--manifest", default="data/wan_manifest_v1.json")
    p.add_argument("--manifest_sha", required=True, help="full SHA-256 of the verified training input manifest")
    p.add_argument("--lists", default="data/temporal_lists.json")
    p.add_argument("--drive_list", help="file with one dev scene per line (default: all dev scenes)")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--enc", default="data/enc_tpv10")
    p.add_argument("--guides", default="data/guides_v1")
    p.add_argument("--tokens", default="data/wan_tok_v1")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    a = p.parse_args(argv)
    if a.ema_cold_only and not a.ema:
        p.error("--ema_cold_only requires --ema")
    seeds = [int(s) for s in a.seeds.split(",")]
    if len(set(seeds)) != len(seeds) or min(seeds) < 0:
        p.error("--seeds needs distinct nonnegative integers")

    lists_raw = Path(a.lists).read_bytes()
    lists = json.loads(lists_raw)
    drives = sorted(set(Path(a.drive_list).read_text().split() if a.drive_list else lists["dev"]))
    if not drives:
        p.error("no dev drives selected")
    WP.check_split_membership(drives, lists, allowed=("dev",))

    man_raw = Path(a.manifest).read_bytes()
    if hashlib.sha256(man_raw).hexdigest() != a.manifest_sha:
        p.error("input manifest differs from --manifest_sha")
    manifest = json.loads(man_raw)
    if manifest["version"] != WS.MANIFEST_VERSION or manifest["lists_sha256"] != hashlib.sha256(lists_raw).hexdigest():
        p.error("input manifest version or split-list digest differs")
    WP.check_split_membership(drives, manifest["split"], allowed=("dev",))
    arms, cfg, spec, pins = load_checkpoints(a)
    teacher_sha = arms["teacher"][1]["ckpt_sha256"]
    if a.ema_cold_only:
        arms = {"ema_cold": arms["ema"]}
    window = 0 if a.ema_cold_only else WK.WINDOW
    wan = manifest["wan"]
    wan_dir = wan["dir"]
    if wan["id"] != cfg["wan"] or set(WS.wan_files(wan_dir)) != set(wan["files"]):
        p.error("local Wan snapshot differs from the input manifest")
    for rel, entry in wan["files"].items():
        if WC.file_sha(Path(wan_dir) / rel) != entry["sha256"]:
            p.error(f"{rel}: local Wan bytes differ from the input manifest")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    dirs = {arm: out / arm for arm in arms}
    for path in dirs.values():
        path.mkdir()

    dev = a.device
    dtype = torch.float32
    if dev == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    prompt = torch.load(cfg["prompt_embed"], map_location="cpu", weights_only=True) if cfg.get("prompt_embed") else None
    model = WC.build(wan_dir, rank=cfg["rank"], tok_ticks=cfg["tok_ticks"], use_tokens=cfg["use_tokens"], dtype=dtype,
                     device=dev, prompt=prompt, seed=cfg.get("seed", 0)).eval()
    loaded_base_sha = WC.base_sha(model)
    if dtype == torch.bfloat16 and loaded_base_sha != pins["base_sha"]:
        raise SystemExit("frozen Wan transformer differs from the teacher's base_sha")
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(wan_dir, subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(dev).eval()
    if WC.vae_sha(vae) != pins["vae_sha"]:
        raise SystemExit("Wan VAE differs from the teacher's vae_sha")
    settings = {"split": "dev", "inputs_manifest_sha": a.manifest_sha, "substeps": spec["substeps"], "t_commit": spec["t_commit"],
                "cache_planes": window, "base_sha": pins["base_sha"], "loaded_base_sha": loaded_base_sha, "vae_sha": pins["vae_sha"], "amp": str(dtype),
                "teacher_sha256": teacher_sha,
                "roll_code": WC.code_sha(__file__, str(Path(__file__).with_name("wan_s2_preview.py")),
                                        "mrv/wan_cond.py", "mrv/wan_causal.py", "mrv/wan_dmd.py", "mrv/wan_plan.py")}
    entries = {}
    for sc in drives:
        meta, *inputs = load_drive(a, sc, manifest, pins["guide_version"], cfg["use_tokens"])
        parts = prepare_drive(vae, meta, *inputs, cfg["tok_ticks"], dev)
        del inputs
        for arm, (weights, ident) in arms.items():
            model.load_trainable(weights)
            for seed in seeds:
                rec = render_drive(model, vae, sc, meta, parts, seed, spec, dtype, dev, window=window)
                path = dirs[arm] / f"{sc}_s{seed}.pt"
                torch.save({**rec, **settings, **ident, "arm": arm, "method": f"wan_s2_causal_{arm}"}, path)
                entries[os.path.normpath(path)] = {**ident, "arm": arm, "seed": seed, "ticks": len(rec["ticks"]),
                                      "sha256": WC.file_sha(path), "rgb_sha": rec["rgb_sha"]}
                print(f"{arm} {sc} seed {seed}: {len(meta['ticks'])} ticks, "
                      f"{[len(s['plane_ticks']) for s in rec['segments']]} planes by segment", flush=True)
    result = {**settings, "dirs": {k: str(v) for k, v in dirs.items()}, "drives": drives, "seeds": seeds, "runs": entries}
    result["elapsed_s"] = time.monotonic() - started
    if dev == "cuda":
        result["gpu"] = torch.cuda.get_device_name()
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    path = out / "rgb_manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1) + "\n")
    tmp.replace(path)
    path.with_suffix(".json.sha256").write_text(f"{WC.file_sha(path)}  {path.name}\n")
    return result


if __name__ == "__main__":
    main()
