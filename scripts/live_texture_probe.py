"""A6000 probe of the corrected texture term (the texhist01 arm's flags) (no optimizer step): full 25-plane trajectories with every scored plane
graded on the deployed final step, both decoder histories populated, for a chase drive, a photo drive and a chase
drive with a switched (donor) history. Records peak reserved / allocated GPU memory, the texture loss and the
retained covered / hole tile counts per scored plane, and that only VACE LoRA tensors receive gradient.

    live_texture_probe.py OUT CKPT
"""
import json
import sys
from pathlib import Path

import torch


class FinalStep:
    """Stands in for the trainer's rng: always picks the deployed last step (t=833 for later planes)."""
    @staticmethod
    def choice(seq):
        return seq[-1]


def main():
    out, ckpt = Path(sys.argv[1]), Path(sys.argv[2])
    import live_distill as LD

    R, CF, CFT, L = LD.R, LD.CF, LD.CFT, LD.L
    flags = dict(shadow_weight=1.0, shadow_px=16, shadow_down=48, fine_pool=2, fine_weight=.5, fine_edge_gain=1.0,
                 onpolicy=True, max_chase=128, min_chase=128, min_photo=64, texture_weight=.1)
    LD.OPTS.update(flags)
    data = Path("runs/realook/live_distill2/832x480")
    LD.BANK, LD.CHASE, LD.AUDIT = data / "bank", data / "chase", data / "data_audit.json"
    out.mkdir(parents=True, exist_ok=True)
    student, sha = CFT.build(out / "student", CF.WH, trainable=True)
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    CFT.restore_lora(student.model, saved["lora"])
    del saved
    student.model.train()
    student.model.enable_gradient_checkpointing()
    student.packer.precompute_zero(R.PLANES)
    LD.setup_sharp(student.device)
    band = torch.from_numpy(LD.shadow_band(LD.E.load_sprite(), 16, 48))[None, None, None].to(student.device)
    paths = LD.bank_paths()
    rows, _ = LD.audited()
    reference = torch.load(paths["chase"][0], map_location="cpu", weights_only=True)["identity"]
    report = {}
    cases = [("chase", paths["chase"][0], None, None), ("photo", paths["photo"][0], None, None),
             ("chase, switched history at plane 18", paths["chase"][1], paths["chase"][2], 18)]
    for name, path, donor, switch in cases:
        case = LD.case_data(path, rows, reference)
        prefix = None if donor is None else LD.case_data(donor, rows, reference)
        student.model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        logs = LD.trajectory(student, case, prefix, switch, [4, 12, 18, 24], 0, FinalStep(), torch.Generator().manual_seed(0),
                             band=band)
        graded = [n for n, q in student.model.named_parameters() if q.grad is not None]
        report[name] = dict(target=path.stem, donor=None if donor is None else donor.stem,
                            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                            gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
                            planes=[dict(plane=x["plane"], texture=x.get("texture"), tiles=x.get("texture_tiles"),
                                         layout=x["layout"]) for x in logs],
                            grad_tensors=len(graded),
                            only_vace_lora=all(n.startswith("vace_blocks.") and ".lora_" in n for n in graded))
        print("TEXTURE_PROBE", name, json.dumps(report[name]), flush=True)
        L.atomic_json(report, out / "texture_probe.json")


if __name__ == "__main__":
    main()
