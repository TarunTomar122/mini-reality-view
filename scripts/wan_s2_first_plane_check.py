"""Compare stock and empty-cache velocities at matched states of the scene-0043 rehearsal."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import wan_s2_rollout as R
from diffusers import AutoencoderKLWan


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("render_dir", type=Path)
    args = parser.parse_args()
    folder = args.render_dir
    manifest = json.loads((folder / "rgb_manifest.json").read_text())
    assert manifest["drives"] == ["scene-0043"] and manifest["amp"] == "torch.float16"
    input_bytes = Path("data/wan_manifest_v1.json").read_bytes()
    assert hashlib.sha256(input_bytes).hexdigest() == manifest["inputs_manifest_sha"]
    inputs = json.loads(input_bytes)
    rec = torch.load(folder / "teacher/scene-0043_s0.pt", weights_only=False, map_location="cpu")
    assert R.WC.file_sha(rec["snapshot"]) == manifest["teacher_sha256"]
    teacher = torch.load(rec["snapshot"], weights_only=False, map_location="cpu", mmap=True)
    cfg = teacher["cfg"]
    wan = inputs["wan"]["dir"]
    dtype = torch.float16
    vae = AutoencoderKLWan.from_pretrained(wan, subfolder="vae", torch_dtype=torch.float32,
                                           local_files_only=True).to("cuda").eval()
    meta, *camera = R.load_drive(argparse.Namespace(**inputs["roots"]), "scene-0043", inputs,
                                 teacher["guide_version"], cfg["use_tokens"])
    parts = R.prepare_drive(vae, meta, *camera, cfg["tok_ticks"], "cuda")
    seg, _, (extra, tokens, rays) = parts[0]
    assert int(meta["ticks"][seg[0]]) == rec["segments"][0]["ticks"][0]
    del vae, camera, parts
    prompt = torch.load(cfg["prompt_embed"], map_location="cpu", weights_only=True) if cfg["prompt_embed"] else None
    model = R.WC.build(wan, rank=cfg["rank"], tok_ticks=cfg["tok_ticks"], use_tokens=cfg["use_tokens"],
                       dtype=dtype, device="cuda", prompt=prompt, seed=cfg["seed"]).eval()
    model.load_trainable(teacher["trainable"])
    wrapper = R.WK.CausalWan(model)
    extra = extra[:, :, :1].to("cuda")
    tokens, rays = tokens[:, :1].to("cuda"), rays[:, :1].to("cuda", torch.float32)
    keep = torch.ones(1, device="cuda", dtype=torch.bool)
    schedule = manifest["substeps"] + [0.]
    for seed in manifest["seeds"]:
        rec = torch.load(folder / f"teacher/scene-0043_s{seed}.pt", weights_only=False, map_location="cpu")
        gen = torch.Generator().manual_seed(rec["segments"][0]["noise_seed"])
        z = torch.randn(1, 16, 1, *extra.shape[-2:], generator=gen).to("cuda")
        wrapper.reset()
        for t, following in zip(schedule, schedule[1:]):
            call = (z, extra, torch.full((1,), t, device="cuda"), tokens, rays, keep)
            with torch.autocast("cuda", dtype=dtype):
                with wrapper.bidirectional():
                    stock = model(*call).float()
                    repeat = model(*call).float()
                causal = wrapper.step(*call).float()
            assert torch.isfinite(stock).all() and torch.isfinite(causal).all() and torch.isfinite(repeat).all()
            print(json.dumps(dict(seed=seed, t=t, diff_max=(causal-stock).abs().max().item(),
                                  diff_rms=(causal-stock).square().mean().sqrt().item(),
                                  repeat_max=(stock-repeat).abs().max().item(), stock_rms=stock.square().mean().sqrt().item())), flush=True)
            z = z + (following-t)/1000 * causal
    wrapper.uninstall()


if __name__ == "__main__":
    main()
