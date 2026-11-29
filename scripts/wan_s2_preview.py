"""Owner preview video of a Stage-2 (causal student) checkpoint: PREVIEW ONLY (no verdict, no gate, no ledger). Fits a 2080 Ti.

One COPIED S2 checkpoint (scripts/train_wan_s2.py) -> a few fixed UNSEEN dev drives, each rendered LIVE-style: ONE causal
rollout over a run of consecutive aligned latent planes (default 8 s = 20 planes = 4 S1-sized windows, i.e. much longer than one
training window), plane by plane with the 4-plane K/V cache (mrv/wan_causal.py), each plane with the student's 4 substeps
(1.0 / 0.857 / 0.667 / 0.4 from the checkpoint's cfg["s2"]) and committed clean, exactly mrv.wan_dmd.rollout (the trained code)
with all four steps at evaluation. Nothing restarts at a window boundary, so the video shows whether the student stays smooth
and keeps the cars ACROSS blocks. Strip per frame (scripts/stage1_preview.py helpers): real cameras | answer key | model, stamped
with the update, drive, tick and plane. Decode = the S1 preview's causal-context Wan-VAE decode (key latents before the run as
context, one pass). Fixed noise per drive: previews of different checkpoints differ only by the weights.
--weights ema (default; the scored weights) | student (raw). An S1 checkpoint is accepted too (its weights run causally: the
"teacher used as a live model" baseline). Memory (2080 Ti, 11 GB): bf16 if supported else fp16 transformer, fp32 VAE, batch 1,
one plane per forward plus <= 4 cached planes. Wan loads with local_files_only (HF_HUB_OFFLINE=1); never reads /dev/shm.
Writes <out_dir>/<weights>/preview_u<step>.{mp4,gif,json}.
  python scripts/wan_s2_preview.py --ckpt runs/previews/wan_s2/ckpt_1250.pt --out_dir runs/previews/wan_s2
  python scripts/wan_s2_preview.py --selftest        # CPU: tiny Wan, causal rollout across > 1 window, spans, determinism
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stage1_preview as P1   # noqa: E402  (plan_drive, choose_drives, montage, compose, finish, font, sha256_file)

NL = 5                         # plane run planned in S1-sized windows of 5 latents (20 ticks)
FPS = P1.FPS
SUB_DEFAULT = "1000,857,667,400"


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="", help="a COPIED checkpoint (never the live run folder's file)")
    p.add_argument("--out_dir", default="")
    p.add_argument("--weights", default="ema", choices=["ema", "student"])
    p.add_argument("--drives", default=""); p.add_argument("--n_drives", type=int, default=2)
    p.add_argument("--seconds", type=float, default=8.0, help="per drive, one continuous causal rollout (rounded to 2 s)")
    p.add_argument("--substeps", default="", help="default: the checkpoint's cfg['s2'] substeps, else " + SUB_DEFAULT)
    p.add_argument("--wan", default="", help="Wan folder (default: the checkpoint's recipe id, HF cache)")
    p.add_argument("--cache", default="data/wan_cache_v1"); p.add_argument("--tokens", default="data/wan_tok_v1")
    p.add_argument("--keys", default="data/sim/keys_tpv10"); p.add_argument("--lists", default="data/temporal_lists.json")
    p.add_argument("--manifest", default="data/temporal_manifest.json", help="6 camera files per tick (scripts/build_guides.py)")
    p.add_argument("--dataroot", default="data/nuscenes_full")
    p.add_argument("--gif_max_mb", type=float, default=6.0)
    p.add_argument("--selftest", action="store_true")
    return p.parse_args(argv)


def plane_spans(pos0, j0, n_planes):
    """cache-frame indices of each plane of a run starting at latent j0 of a stream starting at pos0 (4 frames per plane)"""
    return [[pos0 + 4 * j - 3 + k for k in range(4)] for j in range(j0, j0 + n_planes)]


def pick_weights(ck, which):
    """-> (state dict, label). S2: EMA (scored) or raw student; S1: its trainables"""
    if ck.get("kind") != "wan_s2":
        return ck["trainable"], "S1 weights run causally"
    if which == "ema" and ck.get("ema") is not None:
        return ck["ema"], "S2 EMA (scored)"
    if which == "ema":
        print("NOTE no EMA in this checkpoint yet (phase 1): showing the raw student", flush=True)
    return ck["student"], "S2 raw student"


def run_inputs(C, T, si, j0, n_planes, tok_ticks, use_tok, dev):
    """(extra [1,24,P,32,64], tok, ray, keep) for P consecutive planes; spans"""
    import torch
    from mrv import wan_cond as WC, wan_plan as WP
    st = C["streams"][si]
    spans = plane_spans(int(st["pos0"]), j0, n_planes)
    lo = min(min(s) for s in spans)
    gd = st["guide"][:, j0:j0 + n_planes].float()
    ex = torch.cat([gd, WC.fold_src(C["src_lr"][lo:max(max(s) for s in spans) + 1].float(), [[i - lo for i in s] for s in spans])], 0)[None]
    tok = ray = None
    if use_tok:
        S = WC.SLOTS[tok_ticks]
        idx = torch.tensor([i for sp in spans for i in WP.token_slots(sp, tok_ticks)])
        tk, ry = T["tokens"][idx], T["rays"][idx]
        tok = tk.reshape(1, n_planes, S, *tk.shape[1:]).to(dev)
        ray = ry.reshape(1, n_planes, S, *ry.shape[1:]).float().to(dev)
    return (ex.to(dev), tok, ray, torch.ones(1, dtype=torch.bool, device=dev)), spans


def causal_rollout(model, inp, substeps, t_commit, seed, amp, ac, dev, *, window=None):
    """one continuous own-history rollout of every plane in inp (mrv.wan_dmd.rollout, all substeps, no gradient)"""
    import torch
    from mrv import wan_causal as WK, wan_dmd as DMD
    n = inp[0].shape[2]
    spec = DMD.Spec(substeps, t_commit, stop_at_exit=False, shared_exit=True, lead_in=0, planes=n, amp=amp, autocast_device=ac)
    cw = WK.CausalWan(model, window=WK.WINDOW if window is None else window)
    try:
        with torch.no_grad():
            z = DMD.rollout(cw, inp, spec, torch.Generator().manual_seed(seed), random.Random(seed), False, dev)
        return z, cw.appends(), max(len(x) for x in cw.state.k)
    finally:
        cw.uninstall(); cw.reset()


def render(a):
    t0 = time.time()
    if not (a.ckpt and a.out_dir):
        raise SystemExit("give --ckpt and --out_dir (or --selftest)")
    if a.ckpt.startswith("/dev/shm"):
        raise SystemExit("PREVIEW refused: never read /dev/shm")
    import torch
    from PIL import Image
    from mrv import guide as GD, wan_cond as WC
    ck_sha = P1.sha256_file(a.ckpt)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    W_, label = pick_weights(ck, a.weights)
    CFG, step = ck["cfg"], int(ck["step"])
    s2 = CFG.get("s2") or {}
    SUB = [float(x) for x in (a.substeps or ",".join(str(v) for v in s2.get("substeps", [])) or SUB_DEFAULT).split(",")]
    T_COMMIT = float(s2.get("t_commit", 0.0))
    USE_TOK, TT = bool(CFG["use_tokens"]), CFG["tok_ticks"]
    n_win = max(1, int(round(a.seconds * FPS / (4 * NL))))
    lists = json.load(open(a.lists))
    plans = {}

    def has_plan(sc):
        if not (os.path.exists(f"{a.cache}/{sc}.pt") and (not USE_TOK or os.path.exists(f"{a.tokens}/{sc}.pt"))):
            print(f"skip {sc}: cache / token file missing", flush=True); return False
        C = torch.load(f"{a.cache}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True)
        st = [{"pos0": int(s["pos0"]), "L": int(s["key"].shape[1])} for s in C["streams"]]
        pl = P1.plan_drive(st, C["ok"].tolist(), C["hard"].tolist(), NL, n_win)
        if pl is None:
            print(f"skip {sc}: no valid aligned run", flush=True); return False
        plans[sc] = pl; return True

    drives = P1.choose_drives(lists, [s for s in a.drives.split(",") if s], a.n_drives, has_plan)
    if not drives:
        raise SystemExit("PREVIEW: no drive with a valid run")
    print(f"update {step} ({label}): drives {drives} plans {[plans[d] for d in drives]} substeps {SUB}", flush=True)
    MAN = json.load(open(a.manifest)) if os.path.exists(a.manifest) else {}
    dev = "cuda"
    DT = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    prompt = torch.load(CFG["prompt_embed"], map_location="cpu") if CFG.get("prompt_embed") else None
    model = WC.build(a.wan or CFG["wan"], rank=CFG["rank"], tok_ticks=TT, use_tokens=USE_TOK, dtype=DT, device=dev, prompt=prompt,
                     seed=CFG.get("seed", 0))
    model.load_trainable(W_); model.eval()
    del ck, W_
    from diffusers import AutoencoderKLWan
    vae = AutoencoderKLWan.from_pretrained(a.wan or CFG["wan"], subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(dev).eval()
    fnt, fnt_s = P1.font(15), P1.font(13)

    def cams_at(sc, tick):
        row = next((r for r in MAN.get(sc, []) if int(r["tick"]) == tick), None)
        views = [None] * 6
        for i, f in enumerate((row or {}).get("files", [])[:6]):
            try:
                im = Image.open(f"{a.dataroot}/{f}"); im.draft("RGB", (P1.VW * 2, P1.VH * 2)); views[i] = im.convert("RGB")
            except Exception:  # noqa: BLE001
                pass
        return P1.montage(views, fnt)

    frames, used = [], []
    for di, sc in enumerate(drives):
        si, j0, n = plans[sc]
        NP = n * NL
        C = torch.load(f"{a.cache}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True)
        T = torch.load(f"{a.tokens}/{sc}.pt", map_location="cpu", weights_only=False, mmap=True) if USE_TOK else None
        inp, spans = run_inputs(C, T, si, j0, NP, TT, USE_TOK, dev)
        z, appends, max_cache = causal_rollout(model, inp, SUB, T_COMMIT, 31337 + 1000 * di, DT, "cuda", dev)
        st = C["streams"][si]
        ctx = st["key"][:, :j0].float().to(dev)[None]
        with torch.no_grad():
            xs = WC.wan_decode(vae, torch.cat([ctx, z.to(dev)], 2))[0][:, 4 * j0 - 3:4 * (j0 + NP) - 3]
        del z, ctx, inp
        torch.cuda.empty_cache()
        ticks = C["ticks"]
        fidx = [i for sp in spans for i in sp]
        for q, fi in enumerate(fidx):
            t = int(ticks[fi])
            im = Image.fromarray(((xs[:, q] + 1) * 127.5).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy())
            stamp = (f"update {step}   ·   {sc}  (dev, unseen)   ·   tick {t}   ·   plane {q // 4 + 1}/{NP} (one causal rollout)   ·   "
                     f"drive {di + 1}/{len(drives)}   ·   preview only")
            frames.append(P1.compose(cams_at(sc, t), GD.key_image(a.keys, sc, t), im, stamp, fnt, fnt_s, label=f"model ({label}, live)"))
        used.append({"drive": sc, "stream": si, "j0": j0, "planes": NP, "ticks": [int(ticks[fidx[0]]), int(ticks[fidx[-1]])],
                     "cache_appends": appends[0], "max_cached_planes": max_cache})
        print(f"rendered {sc} ({NP} planes, {len(fidx)} frames, one causal rollout)", flush=True)
    a.out_dir = os.path.join(a.out_dir, a.weights)
    P1.finish(a, step, frames, {"_t0": t0, "step": step, "ckpt": a.ckpt, "ckpt_sha16": ck_sha[:16], "weights": label, "drives": used,
                                "seconds_per_drive": n_win * 4 * NL / FPS, "substeps": SUB, "t_commit": T_COMMIT, "dtype": str(DT),
                                "gpu": torch.cuda.get_device_name(), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                "host": os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID"),
                                "note": "preview only: no verdict; one continuous causal rollout per drive"})


def selftest(_a):
    import torch
    import wan_s2_cpu_cycle as CYC
    fails = []

    def check(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg); cond or fails.append(msg)
    sp = plane_spans(2, 3, 6)
    check(len(sp) == 6 and all(sp[i + 1][0] == sp[i][-1] + 1 for i in range(5)) and sp[0][0] == 2 + 4 * 3 - 3,
          f"plane spans are consecutive 4-tick groups: {sp[:2]} ...")
    m, _ = CYC.build_tiny(0, 1, 4)
    m.eval()
    g = torch.Generator().manual_seed(1)
    NP = 12   # 2.4 windows of 5 planes: the rollout must run straight through, the cache capped at 4 planes
    tok = torch.randn(1, NP, 1, 6, 48, 384, generator=g).half()
    inp = (torch.randn(1, 24, NP, 8, 16, generator=g), tok, torch.randn(1, NP, 1, 6, 48, 6, generator=g), torch.ones(1, dtype=torch.bool))
    sub = [1000.0, 857.0, 667.0, 400.0]
    z1, app, mx = causal_rollout(m, inp, sub, 0.0, 7, None, "cpu", "cpu")
    z2, _, _ = causal_rollout(m, inp, sub, 0.0, 7, None, "cpu", "cpu")
    z3, _, _ = causal_rollout(m, inp, sub, 0.0, 8, None, "cpu", "cpu")
    check(tuple(z1.shape) == (1, 16, NP, 8, 16) and bool(torch.isfinite(z1).all()), f"rollout of {NP} planes, finite, shape {tuple(z1.shape)}")
    check(app[0] == NP and mx == 4, f"one cache append per plane ({app[0]}), cache capped at 4 planes ({mx})")
    check(torch.equal(z1, z2) and not torch.equal(z1, z3), "fixed noise: same seed -> identical rollout, other seed -> different")
    check(all(not isinstance(b.attn1.processor, __import__("mrv.wan_causal", fromlist=["x"]).CausalSelfAttnProcessor) for b in m.tf.blocks),
          "stock attention restored after the rollout")
    ck = {"kind": "wan_s2", "ema": {"a": 1}, "student": {"b": 2}}
    check(pick_weights(ck, "ema")[0] == {"a": 1} and pick_weights(ck, "student")[0] == {"b": 2} and
          pick_weights({"kind": "wan_s2", "ema": None, "student": {"b": 2}}, "ema")[0] == {"b": 2} and
          pick_weights({"trainable": {"c": 3}}, "ema")[0] == {"c": 3}, "weight choice: EMA / raw / no-EMA fallback / S1")
    print(f"SELFTEST {'PASS' if not fails else 'FAIL'} ({len(fails)} failures)")
    return 0 if not fails else 1


if __name__ == "__main__":
    A = parse()
    sys.exit(selftest(A) if A.selftest else (render(A) or 0))
