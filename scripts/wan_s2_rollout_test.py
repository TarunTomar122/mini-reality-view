"""Local CPU integration test with tiny Wan weights and synthetic camera data."""
import argparse
import importlib.machinery
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import zlib

import torch
from PIL import Image

import wan_s2_rollout as R
from wan_s2_cpu_cycle import build_tiny


def write_json(path, value):
    Path(path).write_text(json.dumps(value))


def fixtures(root, model, vae):
    sc = "scene-0001"
    for name in ("enc", "guides", "tokens"):
        (root / name).mkdir()
    lists = root / "lists.json"
    write_json(lists, {"dev": [sc], "decision": ["scene-0002"], "final": ["scene-0003"]})
    drive_list = root / "drives.txt"
    drive_list.write_text(sc + "\n")

    ticks = torch.tensor([*range(30), 33, 34])
    hard = ticks == 26
    ok = ~hard & (ticks != 3)
    meta = {"ticks": ticks, "ok": ok, "hard": hard}
    prov = {"note": "camera-only", "every": 1, "underlay": True, "scale_sha": "scale", "depth_model_id": "tiny-depth"}
    version = R.WC.guide_version(prov)
    g = torch.Generator().manual_seed(11)
    camera = torch.randint(256, (len(ticks), 3, 256, 512), dtype=torch.uint8, generator=g)
    src = (ticks % 3).byte()[:, None, None, None].expand(-1, 1, 256, 512).contiguous()
    guide = {"rgb": camera, "src": src, "provenance": prov, "built": ~hard, **meta}
    tokens = torch.randn(len(ticks), 6, 4, 384, generator=g).half()
    rays = torch.randn(len(ticks), 6, 4, 6, generator=g)
    tok = {"ticks": ticks, "hard": hard, "tokens": tokens, "rays": rays}

    ep, gp, tp = (root / d / f"{sc}.pt" for d in ("enc", "guides", "tokens"))
    torch.save(meta, ep)
    torch.save(guide, gp)
    torch.save(tok, tp)
    write_json(gp.with_suffix(".json"), {**prov, "complete": True})
    write_json(tp.with_suffix(".json"), {"complete": True, "guide_version": version, "weights_sha": "weights", "shared_pass_ok": True,
                                      "sha256": R.WC.file_sha(tp), "guide_sha": R.WC.file_sha(gp), "enc_sha": R.WC.file_sha(ep)})
    manifest = root / "input.json"
    paths = (ep, gp, tp, gp.with_suffix(".json"), tp.with_suffix(".json"))
    for d in ("transformer", "vae"):
        (root / "wan" / d).mkdir(parents=True)
        (root / "wan" / d / "config.json").write_text("{}")
    wan = root / "wan"
    write_json(manifest, {"wan": {"id": "tiny", "dir": str(wan),
                                  "files": {p: {"sha256": R.WC.file_sha(wan / p)} for p in R.WS.wan_files(wan)}},
                          "version": R.WS.MANIFEST_VERSION, "lists_sha256": R.WC.file_sha(lists), "split": {"dev": [sc]},
                          "files": {str(p): {"sha256": R.WC.file_sha(p)} for p in paths}})
    msha = R.WC.file_sha(manifest)

    cfg = {"wan": "tiny", "seed": 0, "rank": 4, "tok_ticks": "last", "use_tokens": True, "prompt_embed": "",
           "n_extra": R.WC.N_EXTRA, "tok_grid": R.WC.TOK_GRID}
    teacher, warm, ema = (root / f"{p}.pt" for p in ("teacher", "warm", "ema"))
    w = model.trainable_state()
    torch.save({"cfg": cfg, "trainable": w, "step": 4000, "guide_version": version,
                "base_sha": R.WC.base_sha(model), "vae_sha": R.WC.vae_sha(vae)}, teacher)
    spec = {"substeps": [1000., 857., 667., 400.], "t_commit": 0., "window": 4}
    ck = {"kind": "wan_s2", "cfg": {**cfg, "s2": spec}, "warm_steps": 1000, "data": {"manifest_sha16": msha[:16]},
          "s1": {"sha256": R.WC.file_sha(teacher), "step": 4000}}
    shifted = {k: v + 0.01 for k, v in w.items()}
    torch.save({**ck, "step": 1000, "dmd_step": 0, "ema_updates": 0, "student": shifted, "trainable": w, "ema": None}, warm)
    torch.save({**ck, "step": 1250, "dmd_step": 250, "ema_updates": 250, "student": w, "ema": {k: v - .01 for k, v in w.items()}}, ema)
    args = ["--teacher", str(teacher), "--warm", str(warm), "--ema", str(ema), "--device", "cpu",
            "--manifest", str(manifest), "--manifest_sha", msha, "--lists", str(lists), "--drive_list", str(drive_list),
            "--enc", str(ep.parent), "--guides", str(gp.parent), "--tokens", str(tp.parent)]
    return args, sc, drive_list, meta, camera, R.WC.src_lowres(src), tok, spec, w


def downstream(out, root, sc, original, *, cold_pair=False):
    """Execute the real RGB adapter and signed scorer scripts with CPU doubles for metric models."""
    import diffusers
    import huggingface_hub
    import transformers
    from torchvision.models import optical_flow

    class Batch(dict):
        def to(self, _):
            return self

    seen = []

    class Processor:
        def __call__(self, images, **kwargs):
            seen.append(images.copy())
            return Batch()

        def post_process_panoptic_segmentation(self, *args, **kwargs):
            return [{"segmentation": torch.ones(256, 512), "segments_info": [{"id": 1, "label_id": 0}]}]

    class MetricModel(torch.nn.Module):
        config = SimpleNamespace(id2label={0: "road", 1: "car"})

        def forward(self):
            return None

    lpips = ModuleType("lpips")
    lpips.__spec__ = importlib.machinery.ModuleSpec("lpips", loader=None)
    class PixelDistance(torch.nn.Module):
        def forward(self, a, b):
            return (a - b).square().mean()

    lpips.LPIPS = lambda **_: PixelDistance()
    real_to, real_tensor = torch.Tensor.to, torch.tensor

    def on_cpu(tensor, *args, **kwargs):
        return real_to(tensor, *("cpu" if t == "cuda" else t for t in args), **kwargs)

    def tensor_cpu(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return real_tensor(*args, **kwargs)

    metrics_path = root / ("cold_metrics.json" if cold_pair else "metrics.json")
    if cold_pair:
        out = root / "same-rgb"
        ticks = torch.arange(170)
        flags = torch.zeros(170, dtype=torch.bool)
        restart = flags.clone()
        restart[0] = True
        record = {**original, "ticks": ticks, "src_ticks": ticks, "ok": ~flags, "hard": flags,
                  "restart": restart, "rgb": original["rgb"][:1].repeat(170, 1, 1, 1)}
        frames = torch.cat((ticks[:1].repeat(3), ticks, ticks[-1:].repeat(3)))
        record["segments"] = [{"ticks": ticks.tolist(), "plane_ticks": frames.reshape(-1, 4).tolist(),
                               "noise_seed": 7, "cache_appends_per_layer": [44, 44]}]
        for name, window in (("ema", 4), ("ema_cold", 0)):
            folder = out / name
            folder.mkdir(parents=True)
            path = folder / f"{sc}_s0.pt"
            seg = {**record["segments"][0], "max_cached_planes": window}
            torch.save({**record, "cache_planes": window, "segments": [seg]}, path)
            write_json(folder / "manifest.json", {"runs": {str(path): {"sha256": R.WC.file_sha(path)}}})
        key_root = Path(f"data/sim/keys_tpv10/{sc}")
        for tick in (5, 150):
            (key_root / f"t{tick:04d}.jpg").write_bytes((key_root / "t0000.jpg").read_bytes())
        argv = ["scripts/score_rgb.py", "--rgb", str(out / "ema"), "--rgb_manifest", str(out / "ema/manifest.json"),
                "--cold", str(out / "ema_cold"), "--cold_rgb_manifest", str(out / "ema_cold/manifest.json"),
                "--out", str(metrics_path)]
    else:
        argv = ["scripts/score_rgb.py", "--rgb", str(out / "teacher"), "--rgb_manifest", str(out / "rgb_manifest.json"),
                "--out", str(metrics_path)]
    with (patch.object(sys, "argv", argv), patch.dict(sys.modules, {"lpips": lpips}),
          patch.object(torch.Tensor, "to", on_cpu), patch.object(torch, "tensor", tensor_cpu),
          patch.object(torch.cuda, "get_device_name", return_value="CPU fixture"),
          patch.object(huggingface_hub, "snapshot_download", return_value=str(root / "mock_weights")),
          patch.object(transformers.AutoImageProcessor, "from_pretrained", return_value=Processor()),
          patch.object(transformers.Mask2FormerForUniversalSegmentation, "from_pretrained", return_value=MetricModel()),
          patch.object(transformers.AutoModel, "from_pretrained", return_value=MetricModel()),
          patch.object(optical_flow, "raft_small", return_value=MetricModel()),
          patch.object(diffusers.AutoencoderKL, "from_pretrained")):
        runpy.run_path("scripts/score_rgb.py", run_name="__main__")
    scores = json.loads(metrics_path.read_text())
    if cold_pair:
        sc0 = scores["drives"][f"{sc}_s0"]
        assert sc0["contiguous_170"] and sc0["early_lpips_gap"] == sc0["late_lpips_gap"] == 0.0
        assert scores["binding"]["cold_rgb_manifest_sha"] == R.WC.file_sha(out / "ema_cold/manifest.json")
        print("ok: signed scorer with matched Wan RGB gives zero early and late gap for identical images")
        return
    for seed in (0, 1):
        rec = scores["drives"][f"{sc}_s{seed}"]
        assert (rec["ticks"], rec["accepted"], rec["placement_ticks"], rec["road_iou"]) == (32, 1, [0], 1.0)
    expected = Image.fromarray(original["rgb"][0].permute(1, 2, 0).numpy()).resize((1024, 512), Image.Resampling.BICUBIC)
    assert seen[1].tobytes() == expected.tobytes(), "the signed scorer saw different RGB at the first tick"
    assert scores["binding"]["rgb_manifest_sha"] == R.WC.file_sha(out / "rgb_manifest.json")
    assert scores["binding"]["ticks"] == 64 and len(scores["binding"]["inputs"]) == 2
    print("ok: actual score_rgb manifest binding, pseudo-latent reader, signed scorer RGB and tick placement")


def check(root):
    from diffusers import AutoencoderKLWan

    model, _ = build_tiny(0)
    vae = AutoencoderKLWan(base_dim=2, num_res_blocks=1).eval()
    args, sc, drive_list, meta, camera, src, tok, spec, weights = fixtures(root, model, vae)
    out = root / "out"
    key = Path(f"data/sim/keys_tpv10/{sc}/t0000.jpg")
    latent_cache = Path(f"data/wan_cache_v1/{sc}.pt")
    latent_cache.parent.mkdir(parents=True)
    latent_cache.write_bytes(b"invalid target cache, rendering must never load it")
    with (patch.object(R.WC, "build", return_value=model),
          patch.object(AutoencoderKLWan, "from_pretrained", return_value=vae)):
        manifest = R.main(args + ["--out", str(out)])
        assert len(manifest["runs"]) == 6
        records = {arm: [torch.load(out / arm / f"{sc}_s{s}.pt", weights_only=True) for s in (0, 1)]
                   for arm in ("teacher", "warm", "ema")}
        original = records["teacher"][0]
        for arm, (rec0, rec1) in records.items():
            assert rec0["weights"] == {"teacher": "trainable", "warm": "student", "ema": "ema"}[arm]
            assert rec0["snapshot_step"] == {"teacher": 4000, "warm": 1000, "ema": 1250}[arm]
            assert rec0["segments"] == original["segments"] and rec0["rgb_sha"] != rec1["rgb_sha"]
            assert all(torch.equal(rec0[k], meta[k]) for k in meta)
        assert len({rec[0]["rgb_sha"] for rec in records.values()}) == 3
        assert original["restart"].nonzero().flatten().tolist() == [0, 26, 27, 30]
        assert not original["rgb"][26].any() and original["rgb"][3].any()
        seg = original["segments"][0]
        assert seg["plane_ticks"][:2] == [[0, 0, 0, 0], [1, 2, 3, 4]]
        assert seg["plane_ticks"][-2:] == [[21, 22, 23, 24], [25, 25, 25, 25]]
        assert seg["cache_appends_per_layer"] == [8, 8] and seg["max_cached_planes"] == 4
        assert [s["noise_seed"] for s in original["segments"]] == [zlib.crc32(f"{sc}|0|{t}|0".encode()) for t in (0, 27, 33)]
        print("ok: paired weights, seeds, full ticks, first/tail plane, soft reject, hard break, gap and cache eviction")

        cold_out = root / "cold"
        R.main(args + ["--out", str(cold_out), "--ema_cold_only", "--seeds", "0"])
        cold = torch.load(cold_out / "ema_cold" / f"{sc}_s0.pt", weights_only=True)
        ema = records["ema"][0]
        assert cold["cache_planes"] == 0 and cold["ckpt_sha256"] == ema["ckpt_sha256"]
        assert all(torch.equal(cold[k], ema[k]) for k in ("ticks", "ok", "hard", "restart"))
        for left, zero in zip(ema["segments"], cold["segments"], strict=True):
            assert {**left, "max_cached_planes": 0} == zero
        first_frames = ema["restart"] & ~ema["hard"]
        assert torch.equal(cold["rgb"][first_frames], ema["rgb"][first_frames])
        assert not torch.equal(cold["rgb"][~first_frames], ema["rgb"][~first_frames])
        print("ok: zero-window EMA preserves segment alignment and first frame, with zero retained attention planes")

        key.parent.mkdir(parents=True)
        Image.new("RGB", (512, 288), (100, 130, 70)).save(key)
        latent_cache.unlink()
        repeated = R.main(args + ["--out", str(root / "repeated"), "--seeds", "0"])
        assert all(e["rgb_sha"] == records[e["arm"]][0]["rgb_sha"] for e in repeated["runs"].values())
        print("ok: byte-identical RGB with different answer-key availability")

        for scene in ("scene-0002", "scene-0003"):
            drive_list.write_text(scene + "\n")
            try:
                R.main(args + ["--out", str(root / "sealed")])
            except SystemExit as e:
                assert "sealed" in str(e)
            else:
                raise AssertionError("sealed scene was accepted")
        assert not (root / "sealed").exists()
        other_teacher = root / "other-teacher.pt"
        teacher = torch.load(root / "teacher.pt", weights_only=True)
        torch.save({**teacher, "code_sha": "different checkpoint bytes"}, other_teacher)
        mismatched = args.copy()
        mismatched[mismatched.index("--teacher") + 1] = str(other_teacher)
        drive_list.write_text(sc + "\n")
        try:
            R.main(mismatched + ["--out", str(root / "wrong-teacher")])
        except SystemExit as e:
            assert "differs from the trainer's pinned teacher" in str(e)
        else:
            raise AssertionError("different S1 checkpoint substituted for the pinned teacher")
        print("ok: sealed drives refused, different S1 checkpoint refused as teacher")

    model.load_trainable(weights)
    first = {k: v[:1] for k, v in meta.items()}
    head = R.prepare_drive(vae, first, camera[:1], src[:1], tok, "last", "cpu")
    head_rgb = R.render_drive(model, vae, sc, first, head, 0, spec, torch.float32, "cpu")["rgb"]
    assert torch.equal(head_rgb, original["rgb"][:1])
    print("ok: single-tick cold start equals the first frame inside the full drive")

    cut = 21  # perturb cameras after five completed planes, past the first eviction
    camera[cut:26] ^= 255
    src[cut:26] = 0
    tok["tokens"][cut:26] += 8
    tok["rays"][cut:26] *= -1
    parts = R.prepare_drive(vae, meta, camera, src, tok, "last", "cpu")
    change = R.render_drive(model, vae, sc, meta, parts, 0, spec, torch.float32, "cpu")["rgb"]
    assert torch.equal(original["rgb"][:cut], change[:cut]) and not torch.equal(original["rgb"][cut:26], change[cut:26])
    assert torch.equal(original["rgb"][26:], change[26:])
    print("ok: future-camera perturbation after eviction preserves past RGB and clears at the hard break")
    camera[27:30] ^= 255
    tok["tokens"][27:30] += 8
    parts = R.prepare_drive(vae, meta, camera, src, tok, "last", "cpu")
    gap = R.render_drive(model, vae, sc, meta, parts, 0, spec, torch.float32, "cpu")["rgb"]
    assert not torch.equal(change[27:30], gap[27:30]) and torch.equal(change[30:], gap[30:])
    print("ok: camera perturbation before the tick gap clears at the gap")
    downstream(out, root, sc, original)
    downstream(out, root, sc, records["ema"][0], cold_pair=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(2)
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="wan-s2-rollout-") as tmp:
        root = Path(tmp)
        for d in ("scripts", "mrv"):
            (root / d).symlink_to(repo / d, target_is_directory=True)
        os.chdir(root)
        try:
            check(root)
        finally:
            os.chdir(repo)
    print("WAN_S2_ROLLOUT_TEST PASS")
