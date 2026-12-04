"""Teacher bank for the scale run: the pilot's joined-CausVid teacher on more drives, from any number of workers.

Each item is rendered exactly as live_distill.bank does (same model swap, noise 0, VACE scale 1.3, ego sprite on
chase controls). Order: held-out eval drives first (small, needed by the eval), then training chase drives, then
photo-aligned drives. A few previews (control vs teacher) are decoded so the teacher can be looked at."""
import argparse
import json
from time import perf_counter, sleep

import numpy as np
import torch

import live_distill as LD
import live_distill2_common as C2

R, CF, L, E = LD.R, LD.CF, LD.L, LD.E
PREVIEW_TICKS = (0, 24, 48)


def use_scale_paths():
    LD.ROOT, LD.BANK, LD.AUDIT, LD.CHASE = C2.RUN, C2.BANK, C2.AUDIT, C2.CHASE


def heldout_controls(scene):
    with np.load(C2.HELD_CHASE / f"{scene}.npz", allow_pickle=False) as clip:
        meta = json.loads(str(clip["meta"]))
        if meta["scene"] != scene or not meta["heldout"] or meta["wh"] != list(CF.WH):
            raise ValueError(f"held-out chase controls differ: {scene}")
        return E.ego_control(clip["rgb"], clip["coverage"], E.load_sprite())


def work_items(rows, photo):
    held = sorted(p.stem for p in C2.HELD_CHASE.glob("scene-*.npz") if not p.name.endswith(".partial.npz"))
    items = [("heldout", scene, C2.HELD_BANK / f"chase-{scene}.pt") for scene in held]
    chase = [("chase", row["scene"], C2.BANK / f"chase-{row['scene']}.pt") for row in rows
             if (C2.CHASE / f"{row['scene']}.npz").is_file()]
    # The scale run's 128 chase drives and 128 photo drives first; the reserve chase drives last.
    items += chase[:C2.SCALE_CHASE]
    items += [("photo", scene, C2.BANK / f"photo-{scene}.pt") for scene in photo[:C2.PHOTO_CAP]]
    return items + chase[C2.SCALE_CHASE:]


def preview(vae, scene, domain, rgb, z, out):
    frames = L.decode_rgb(vae, z[:, :, :13])
    panels = [("Control (ego KEEP)", rgb), ("Teacher (joined CausVid)", frames)]
    tiles = [L.tile(frame[t], f"t{t:03d} | {label}") for t in PREVIEW_TICKS for label, frame in panels]
    out.parent.mkdir(parents=True, exist_ok=True)
    L.grid(tiles, 2, f"{domain} {scene}").save(out)


@torch.no_grad()
def run(previews):
    from train_vace_sim import load_codec
    from vace_aligned import encode_context

    use_scale_paths()
    rows, photo = C2.audit_rows()
    audit_rows = {row["scene"]: row for row in rows}
    device, dtype = LD.CFT.DEVICE, LD.CFT.DTYPE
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
                 dtype=str(dtype), scale=E.SCALE, audit=L.sha256_file(C2.AUDIT), sprite=L.sha256_file(E.SPRITE),
                 code=E.code_hashes())
    preview_left = previews
    idle_since = perf_counter()
    while not L.STOP:
        items = work_items(rows, photo)
        todo = [item for item in items if not item[2].is_file()]
        picked = None
        for item in todo:
            marker = C2.claim(item[2])
            if marker is not None:
                picked = item, marker
                break
        if picked is None:
            chase_complete = (C2.RUN / "chase_done.json").is_file()
            held_complete = (C2.HELD / "chase_done.json").is_file()
            if not todo and chase_complete and held_complete:
                counts = {d: sum(i[0] == d for i in items) for d in ("heldout", "chase", "photo")}
                C2.atomic_json(dict(identity=ident, counts=counts), C2.RUN / "bank_done.json")
                print("BANK_DONE", counts, flush=True)
                return
            if perf_counter() - idle_since > 40 * 60:
                raise RuntimeError("teacher bank waited 40 minutes for new controls")
            sleep(30)
            continue
        (domain, scene, path), marker = picked
        try:
            started = perf_counter()
            if domain == "heldout":
                rgb, cov = heldout_controls(scene)
            else:
                rgb, cov, _, _ = LD.controls(domain, audit_rows[scene])
            ctx = [encode_context(vae, *clip) for clip in E.joined_inputs(rgb, cov)]
            z = E.causvid_joined(model, ctx, text, noises[0], E.SCALE, 0)
            if z is None:
                break
            if z.shape != (1, 16, R.PLANES, CF.WH[1] // 8, CF.WH[0] // 8) or not torch.isfinite(z).all():
                raise RuntimeError(f"{scene}: invalid stitched teacher latent")
            row = dict(domain="chase" if domain == "heldout" else domain, scene=scene, z=z.cpu(),
                       clips=None if domain == "heldout" else audit_rows[scene]["clips"],
                       identity=ident | ({"heldout": True} if domain == "heldout" else {}))
            L.atomic_torch_save(row, path)
            print(f"TEACHER_READY {domain} {scene} {perf_counter()-started:.1f}s", flush=True)
            if preview_left and domain in ("heldout", "chase"):
                try:
                    preview(vae, scene, domain, rgb, z, C2.RUN / "previews" / f"{domain}-{scene}.png")
                    preview_left -= 1
                except Exception as exc:  # a preview must never stop the bank
                    print(f"PREVIEW_FAILED {scene} {exc!r}", flush=True)
                torch.cuda.empty_cache()
        finally:
            C2.release(marker)
        idle_since = perf_counter()
    raise SystemExit(75)


def ready():
    """Exit 0 only when the scale run's data is final: chase and held-out exports complete, the first 128 chase
    drives and 128 photo drives in bank order all have teacher latents, and the held-out teacher latents exist."""
    rows, photo = C2.audit_rows()
    items = work_items(rows, photo)
    chase = [i for i in items if i[0] == "chase"][:C2.SCALE_CHASE]
    photos = [i for i in items if i[0] == "photo"]
    held = [i for i in items if i[0] == "heldout"]
    status = dict(chase_export=(C2.RUN / "chase_done.json").is_file(), heldout_export=(C2.HELD / "chase_done.json").is_file(),
                  chase=sum(i[2].is_file() for i in chase), chase_needed=C2.SCALE_CHASE,
                  photo=sum(i[2].is_file() for i in photos), photo_needed=min(C2.PHOTO_CAP, len(photo)),
                  heldout=sum(i[2].is_file() for i in held), heldout_needed=len(held))
    ok = (status["chase_export"] and status["heldout_export"] and status["chase"] == C2.SCALE_CHASE == len(chase)
          and status["photo"] == status["photo_needed"] and status["heldout"] == len(held) >= C2.HELD_MIN)
    print("READY" if ok else "NOT_READY", json.dumps(status), flush=True)
    raise SystemExit(0 if ok else 1)


def main():
    import signal

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previews", type=int, default=2)
    p.add_argument("--check-ready", action="store_true")
    a = p.parse_args()
    if a.check_ready:
        ready()
    signal.signal(signal.SIGUSR1, L.request_stop)
    run(a.previews)


if __name__ == "__main__":
    main()
