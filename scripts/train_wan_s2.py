"""PLAN-video Stage 2 TRAINING: causal few-step student from a chosen S1 checkpoint (council/PLAN-video.md S2; the S2 swaps
council/review-20261128-1630-swap-{astra,fable}.md as converged in PROGRESS.md 16:41; Self-Forcing arXiv:2506.08009, CausVid,
DMD arXiv:2311.18828 / DMD2 arXiv:2405.14867). The cycle code is the tested code: mrv/wan_dmd.py (rollout, DMD generator loss,
critic flow loss, roles), mrv/wan_causal.py (block = one latent plane = 4 ticks, 4-plane K/V cache), mrv/wan_s2data.py (real
train-drive windows), the same files scripts/wan_s2_step_timing.py times and scripts/wan_s2_cpu_cycle.py checks.

Three roles, all from the selected S1 checkpoint (--s1_ckpt; copied once to <out>/s1_teacher.pt, sha256 recorded, and every
resume reloads that copy, so a moving rolling S1 file can never change the teacher under a running S2):
  student     = the S1 weights, run block-causally (CausalWan); trainable = the S1 trainables (LoRA r32 + guide conv +
                projector + gates), base frozen;
  real score  = the S1 teacher, FROZEN (bidirectional, stock attention);
  critic      = fake score, initialised from the S1 weights, trainable (bidirectional).
  --roles shared (default): one frozen bf16 trunk, the three roles differ only in their trainable tensors (torch.func);
  --roles separate: full copies. Roles are built while the student still equals S1 (before phase 1), so phase 1 never moves
  the teacher or the critic's starting point.

Phase 1 = warm start B (--warm_steps; 0 skips it): causal flow matching on REAL train clips under the block-causal mask
  (CausalWan.masked), an independent noise level per plane (Diffusion Forcing, arXiv:2407.01392), on half the clips
  (--warm_p_prefix 0.5) a CLEAN prefix of 1..--warm_prefix_max (4) planes with no loss on them (the cache is committed clean;
  S1 never saw level 0 history). Windows = prefix_max + --warm_planes (5) = 9 mid-stream latents; target v = eps - x0 (the S1
  objective, shift = the S1 shift). The plan's 4-vs-30-step decider (teacher 4-step car F1 >= 0.90 x 30-step F1 -> B, else A =
  ODE-endpoint warm start) is an evaluation on the dev panel; pass its record with --decider <json {"f1_4", "f1_30"}> and the
  trainer applies it (A is not built: below 0.90 it refuses to run B and says so). Without a record B runs (the record notes it).
Phase 2 = DMD (--steps generator updates), per update:
  1 generator update: --batch windows (= --micro x accumulation) of own-history rollouts with the K/V cache: --lead_in planes
    without gradient (0 before DMD update --lead_from; from then 0..--lead_max uniform per update), then --planes (5) scored
    planes; 4 substeps 1.0 / 0.857 / 0.667 / 0.4; ONE exit drawn per window, shared by its planes; stop at the exit, its x0 is the
    plane's output, committed clean (t 0) and detached; DMD loss (real score guidance 1.0 = one conditional forward; critic);
  then --critic_steps (5) critic updates, each on FRESH no-grad rollouts of fresh windows (flow matching on the detached rollout).
  EMA (decay --ema 0.99) of every student trainable, started at DMD update --ema_start (0), restored on resume; the EMA is
  the scored weight set (ckpt "trainable" = EMA, so S1-style loaders read the scored weights; "student" = raw).
Optimizers: AdamW, no weight decay, betas --betas (0.0, 0.999 as in the Self-Forcing / CausVid configs), linear lr warm-up
  --warmup updates at the start of each phase, gradient clip --clip; lr --lr / critic --lr_critic keep Self-Forcing's 5:1
  generator:critic ratio (their 2e-6 / 4e-7 are for a full fine-tune; ours trains LoRA at scale 1, hence 1e-5 / 2e-6).

Saves (atomic: .tmp + os.replace): numbered ckpt_<k>.pt at --save_at FIRST, then the rolling ckpt.pt every --save_every updates,
  at the end of phase 1, at the end and on a signal. k = the global update count (phase-1 updates + generator updates).
  Each holds: student, EMA, critic, the three optimizer states (warm, student, critic), step, phase, the S1 identity
  (path / sha256 / step / cfg), the recipe, the data identity, code sha. Resume (--resume) refuses a different recipe or teacher.
Stops: only --steps done, or a signal (Slurm USR1 300 s before --time, TERM): rolling checkpoint at the next update boundary,
  WAN_S2_SIGNAL_STOP, exit 0, resubmit the same line. A non-finite loss / gradient norm / rollout stops at once with
  WAN_S2_NONFINITE (exit 5) and writes NO checkpoint for that update (the last good one stays). There is no budget, ledger,
  forecast or time-based stop.
Logs: <out>/log.jsonl, one JSON line per update (phase, losses, gradient norms, lr, lead-in, exits, sigma, step_s, data_s,
  peak allocated / reserved GB); <out>/args.json (recipe, S1 identity, data identity incl. the stage record).
Data: data/temporal_lists.json "train" only (dev / decision / final never read); production stages the latent + token caches
  (+ sidecars) of every train drive and the Wan folder to node-local /disk/scratch/<user>/mrv_stage_<job> with the frozen
  mrv.wan_stage staging (hash while copying, every byte must equal the read-only manifest) and memory-maps them from there;
  --stage_dir none reads in place and hashes every opened file in full (SD.load_drives verify). Mid-stream windows of
  lead_in + planes latents (mrv.wan_s2data.candidates / window), hybrid inputs (guide + tokens), no dropout.
Tests only (refused without --tiny 1): --inject_nan K (NaN loss in the update with 0-based index K), --signal_at K (SIGUSR1 to
  itself once K updates are done).
  python scripts/train_wan_s2.py --s1_ckpt runs/wan_s1/ckpt_12000.pt --out runs/wan_s2 --resume --manifest data/wan_manifest_v1.json
  sbatch --export=ALL,S1_CKPT=runs/wan_s1/ckpt_12000.pt slurm/wan_s2_train.sh      (council/S2-launch.md)
  python scripts/wan_s2_cpu_cycle.py --smoke --out /tmp/s2smoke.json                  (CPU smoke: tiny Wan, stand-in data)
"""
import time
T_PROC0 = time.time()
import argparse, hashlib, importlib.util, io, json, math, os, random, shutil, signal, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch

EXIT_NONFINITE = 5
CODE = ("scripts/train_wan_s2.py", "mrv/wan_dmd.py", "mrv/wan_causal.py", "mrv/wan_cond.py", "mrv/wan_s2data.py", "mrv/wan_stage.py")
# recipe = everything that changes what is trained; a resume must match it (steps / save cadence may change)
RECIPE_KEYS = ("seed", "batch", "warm_batch", "micro", "warm_steps", "warm_planes", "warm_prefix_max", "warm_p_prefix", "warm_lr", "lr",
               "lr_critic", "betas", "critic_steps", "guidance", "real_passes", "substeps", "t_commit", "stop_at_exit", "shared_exit", "planes",
               "lead_max", "lead_from", "dmd_tmin", "dmd_tmax", "dmd_shift", "ema", "ema_start", "clip", "warmup", "roles", "crop",
               "tok_patches", "tiny")


def parse(argv=None):
    p = argparse.ArgumentParser(description="S2 causal student training (see the module docstring)")
    p.add_argument("--s1_ckpt", required=True, help="the selected S1 checkpoint (copied to <out>/s1_teacher.pt at a fresh start)")
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true", help="continue <out>/ckpt.pt (refused if the recipe or the teacher differ)")
    # phase 1: warm start B
    p.add_argument("--warm_steps", type=int, default=1000, help="phase-1 updates (warm start B); 0 = no warm start")
    p.add_argument("--warm_planes", type=int, default=5, help="noisy planes with loss after the prefix slot")
    p.add_argument("--warm_prefix_max", type=int, default=4, help="clean prefix of 1..this many planes (no loss)")
    p.add_argument("--warm_p_prefix", type=float, default=0.5, help="share of warm-start clips with a clean prefix")
    p.add_argument("--warm_lr", type=float, default=2e-5)
    p.add_argument("--warm_batch", type=int, default=0, help="windows per phase-1 update (0 = --batch)")
    p.add_argument("--decider", default="", help="the 4-vs-30-step decider record: json {\"f1_4\": .., \"f1_30\": ..}")
    p.add_argument("--decider_ratio", type=float, default=0.90)
    # phase 2: DMD
    p.add_argument("--steps", type=int, default=3000, help="phase-2 generator updates")
    p.add_argument("--batch", type=int, default=16, help="windows per generator / critic update (both roles)")
    p.add_argument("--micro", type=int, default=1, help="windows per forward (accumulation = batch / micro)")
    p.add_argument("--lr", type=float, default=1e-5); p.add_argument("--lr_critic", type=float, default=2e-6)
    p.add_argument("--betas", default="0.0,0.999"); p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=50, help="linear lr warm-up at the start of each phase (updates)")
    p.add_argument("--critic_steps", type=int, default=5)
    p.add_argument("--critic_rollout_chunk", type=int, default=4,
                   help="windows per no-grad critic rollout, in whole microbatches (1 = serial)")
    p.add_argument("--guidance", type=float, default=1.0); p.add_argument("--real_passes", type=int, default=1, choices=[1, 2])
    p.add_argument("--substeps", default="1000,857,667,400"); p.add_argument("--t_commit", type=float, default=0.0)
    p.add_argument("--stop_at_exit", type=int, default=1); p.add_argument("--shared_exit", type=int, default=1)
    p.add_argument("--planes", type=int, default=5)
    p.add_argument("--lead_max", type=int, default=4, help="own-history lead-in planes: uniform 0..lead_max per update ...")
    p.add_argument("--lead_from", type=int, default=250, help="... from this DMD update on (0 before)")
    p.add_argument("--dmd_tmin", type=float, default=0.02); p.add_argument("--dmd_tmax", type=float, default=0.98)
    p.add_argument("--dmd_shift", type=float, default=None, help="re-noise shift (default: the S1 checkpoint's shift)")
    p.add_argument("--ema", type=float, default=0.99); p.add_argument("--ema_start", type=int, default=0)
    p.add_argument("--roles", default="shared", choices=["shared", "separate"])
    # saves / logs
    p.add_argument("--save_every", type=int, default=50, help="rolling ckpt.pt every N updates")
    p.add_argument("--save_at", default="auto", help="global update counts for numbered ckpt_<k>.pt; 'auto' = end of phase 1 and DMD "
                                                     "updates 250, 500, 1000, 1500, 2000, 2500, 3000, ... and the last update")
    p.add_argument("--seed", type=int, default=0)
    # data
    p.add_argument("--manifest", default="data/wan_manifest_v1.json"); p.add_argument("--lists", default="data/temporal_lists.json")
    p.add_argument("--cache", default="data/wan_cache_v1"); p.add_argument("--tokens", default="data/wan_tok_v1")
    p.add_argument("--guides", default="data/guides_v1"); p.add_argument("--enc", default="data/enc_tpv10")
    p.add_argument("--stage_dir", default="", help="node-local stage folder (default /disk/scratch/<user>/mrv_stage_<job>); 'none' = read "
                                                   "in place, every opened file hashed in full")
    p.add_argument("--stage_streams", type=int, default=8)
    p.add_argument("--wan", default="", help="Wan folder (default: the staged, hashed copy)")
    p.add_argument("--crop", default="", help="latent crop y0,x0,h,w (CPU smoke only)")
    p.add_argument("--tok_patches", type=int, default=0, help="strided subset of the 777 token patches (CPU smoke only)")
    # device / tests
    p.add_argument("--device", default="cuda"); p.add_argument("--threads", type=int, default=0)
    p.add_argument("--tiny", type=int, default=0, help="CPU smoke: the tiny same-class Wan of scripts/wan_s2_cpu_cycle.py, fp32")
    p.add_argument("--inject_nan", type=int, default=-1, help="TESTS (--tiny 1): NaN loss in the update with this 0-based global index")
    p.add_argument("--signal_at", type=int, default=-1, help="TESTS (--tiny 1): SIGUSR1 to itself once this many updates are done")
    a = p.parse_args(argv)
    if a.critic_rollout_chunk < 1:
        p.error("--critic_rollout_chunk must be positive")
    a.warm_batch = a.warm_batch or a.batch
    for b in (a.batch, a.warm_batch):
        if b < 1 or b % a.micro:
            raise SystemExit("--batch / --warm_batch must be positive multiples of --micro")
    if (a.inject_nan >= 0 or a.signal_at >= 0) and not a.tiny:
        raise SystemExit("--inject_nan / --signal_at are test hooks: --tiny 1 only")
    if not 1 <= a.warm_prefix_max < a.warm_prefix_max + a.warm_planes or a.warm_planes < 1:
        raise SystemExit("--warm_prefix_max >= 1 and --warm_planes >= 1")
    if a.lead_max < 0 or a.planes < 1 or a.critic_steps < 0 or a.steps < 0 or a.warm_steps < 0:
        raise SystemExit("bad --lead_max / --planes / --critic_steps / --steps / --warm_steps")
    return a


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16] if os.path.exists(path) else None


def lr_at(base, k, warmup):
    """linear warm-up over `warmup` updates of a phase, then constant"""
    return base * min(1.0, (k + 1) / warmup) if warmup > 0 else base


def save_points(spec, W, steps):
    """global update counts that get a numbered checkpoint"""
    total = W + steps
    if spec == "auto":
        pts = ({W} if W else set()) | {W + d for d in (250, 500, 1000, 1500, 2000, 2500)} | {W + d for d in range(3000, steps + 1, 1000)} | {total}
    else:
        pts = {int(x) for x in spec.split(",") if x.strip()}
    return sorted(k for k in pts if 0 < k <= total)


def critic_rollouts(cw, draw_input, spec, g, rng, dev, micro, acc, chunk, exits):
    """Yield the fresh rollouts and optional pre-drawn critic noise, in loss microbatch order."""
    from mrv import wan_dmd as DMD

    groups = max(1, chunk // micro)
    for start in range(0, acc, groups):
        count = min(groups, acc - start)
        if count == 1:
            inp = draw_input()
            with torch.no_grad():
                x = DMD.rollout(cw, inp, spec, g, rng, False, dev, exits)
            yield inp, x, None
            continue

        inputs, plane_noise, window_exits, critic_noise = [], [], [], []
        for _ in range(count):
            inp = draw_input()
            inputs.append(inp)
            B, _, n, h, w = inp[0].shape
            e_win = rng.randrange(len(spec.substeps))
            # Keep each CPU draw at its original shape and ahead of the next window selection.
            noises, drawn = [], []
            for pl in range(n):
                noises.append(torch.randn(B, 16, 1, h, w, generator=g))
                if pl >= spec.lead_in:
                    drawn.append(e_win if spec.shared_exit else rng.randrange(len(spec.substeps)))
            plane_noise.append(noises)
            window_exits.append(drawn)
            critic_noise.append((DMD.sample_sigma(g, B, spec), torch.randn(B, 16, spec.planes, h, w, generator=g)))

        merged = tuple(None if cols[0] is None else torch.cat(cols) for cols in zip(*inputs))
        draws = [torch.cat(planes) for planes in zip(*plane_noise)], list(zip(*window_exits))
        x = DMD.rollout_nograd_rows(cw, merged, spec, g, rng, dev, group=micro, exits_log=exits, draws=draws)
        cw.reset()  # Release the batched cache before critic backward.
        del merged, draws, plane_noise
        yield from zip(inputs, x.split(micro), critic_noise)


def lead_for(d, a, step_seed):
    """own-history lead-in planes of DMD update d: 0 before --lead_from, then uniform 0..--lead_max (step-seeded)"""
    if d < a.lead_from or a.lead_max == 0:
        return 0
    return random.Random(step_seed * 31 + 7).randint(0, a.lead_max)


class NonFinite(Exception):
    pass


def check_finite(what, v):
    if v is None or not math.isfinite(float(v)):
        raise NonFinite(f"{what} = {v}")


class Windows:
    """real train windows of n latents on demand (mrv.wan_s2data.candidates / window), drawn with the update's CPU generator"""

    def __init__(s, C, T, tok_ticks, use_tokens, crop=None, tok_idx=None):
        s.C, s.T, s.tt, s.use_tokens, s.crop, s.tok_idx = C, T, tok_ticks, use_tokens, crop, tok_idx
        s.cand = {}

    def cands(s, n):
        if n not in s.cand:
            from mrv import wan_s2data as SD
            s.cand[n] = SD.candidates(s.C, n)
            if not s.cand[n]:
                raise SystemExit(f"no train drive has a mid-stream window of {n} latents")
        return s.cand[n]

    def batch(s, B, g, dev, n, keys=False):
        from mrv import wan_s2data as SD
        c = s.cands(n)
        ix = torch.randint(0, len(c), (B,), generator=g).tolist()
        w = [SD.window(s.C, s.T, c[i], n, s.tt, s.use_tokens, s.crop, s.tok_idx) for i in ix]

        def st(k):
            return None if w[0][k] is None else torch.stack([x[k] for x in w]).to(dev)
        return (st("extra"), st("tok"), st("ray"), torch.ones(B, dtype=torch.bool, device=dev)), (st("key") if keys else None), [x["desc"] for x in w]


# ---------------------------------------------------------------------------------------------------------------- data
def load_data(a, use_tokens, tok_ticks, log):
    """-> (Windows, data identity record, Wan folder or None). Train drives only; every byte hashed against the manifest."""
    from mrv import wan_stage as WS, wan_s2data as SD, wan_cond as WC
    roots = {k: WS.norm(getattr(a, k)) for k in ("cache", "tokens", "guides", "enc")}
    man, msha = WS.load_manifest(a.manifest)
    if {k: (man.get("roots") or {}).get(k) for k in roots} != roots:
        raise SystemExit(f"manifest roots {man.get('roots')} != the data folders {roots}")
    L = json.load(open(a.lists))
    train = sorted(L["train"])
    sealed = set(L.get("dev", [])) | set(L.get("decision", [])) | set(L.get("final", []))
    if set(train) & sealed:
        raise SystemExit("train list overlaps dev / sealed drives")
    msplit = (man.get("split") or {}).get("train")
    if msplit is not None and sorted(msplit) != train:
        raise SystemExit("the manifest was written for another train list: re-run verify_manifest")
    alarm = WS.change_alarm(man, [f"{roots['guides']}/{s}.pt" for s in train] + [f"{roots['enc']}/{s}.pt" for s in train])
    if alarm:
        raise SystemExit(f"guide / enc files changed since the manifest was hashed ({len(alarm)}, e.g. {alarm[:3]}): re-run verify_manifest")
    rec = {"drives": len(train), "manifest": a.manifest, "manifest_sha16": msha[:16], "split": "train only"}
    wan_dir = None
    if a.stage_dir == "none":   # read in place: every opened cache / token file hashed in full against the manifest
        C, T, prov = SD.load_drives(train, roots, man, tok_ticks, use_tokens, verify=True, log=lambda m: None)
        rec.update(stage=None, hashed="every opened file hashed in full on load", files=len(prov["files"]), guide_version=prov["guide_version"])
    else:
        from mrv import wan_scratch as SC
        stage = a.stage_dir or SC.stage_path(os.environ.get("SLURM_JOB_ID") or str(os.getpid()))
        os.makedirs(stage, exist_ok=True)
        jobs, layout = WS.stage_plan(man, train, roots, stage, use_tokens, include_wan=not a.tiny)
        log(f"stage-in: {len(jobs)} files ({sum(j[3] for j in jobs) / 1e9:.1f} GB) -> {stage}")
        srec = WS.stage_reuse(jobs, os.path.join(stage, "STAGED.json"), os.environ.get("SLURM_JOB_ID"), msha, a.stage_streams, log=log)
        if not srec.get("hash_equals_manifest") or srec.get("mismatches"):
            raise SystemExit(f"staging: hashes differ from the manifest: {srec.get('mismatches')}")
        for sc in train:   # the staged sidecars were hashed equal to the manifest; their contents must name the manifest's files
            jc = json.load(open(f"{layout['cache']}/{sc}.json"))
            if jc.get("sha256") != WS.entry(man, f"{roots['cache']}/{sc}.pt")["sha256"]:
                raise SystemExit(f"{sc}: cache sidecar sha differs from the manifest")
            if (WS.entry(man, f"{roots['guides']}/{sc}.pt")["sha256"] != jc.get("guide_sha")
                    or WS.entry(man, f"{roots['enc']}/{sc}.pt")["sha256"] != jc.get("enc_sha")):
                raise SystemExit(f"{sc}: guide / enc file in the manifest differs from the one the caches were built from")
            if use_tokens and json.load(open(f"{layout['tokens']}/{sc}.json")).get("sha256") != WS.entry(man, f"{roots['tokens']}/{sc}.pt")["sha256"]:
                raise SystemExit(f"{sc}: token sidecar sha differs from the manifest")
        sroots = {"cache": layout["cache"], "tokens": layout["tokens"], "guides": roots["guides"], "enc": roots["enc"]}
        C, T, prov = SD.load_drives(train, sroots, None, tok_ticks, use_tokens, verify=False, log=lambda m: None)
        rec.update(stage={k: v for k, v in srec.items() if k != "mismatches"}, stage_dir=stage,
                   hashed="every staged byte hashed against the manifest while copying (mrv.wan_stage)", guide_version=prov["guide_version"])
        wan_dir = layout["wan"] if not a.tiny else None
    crop = tuple(int(x) for x in a.crop.split(",")) if a.crop else None
    tok_idx = None
    if a.tok_patches and a.tok_patches < WC.TOK_P:
        tok_idx = torch.linspace(0, WC.TOK_P - 1, a.tok_patches).round().long().unique()
    log(f"S2 data: {len(train)} train drives loaded ({rec['hashed']})")
    return Windows(C, T, tok_ticks, use_tokens, crop, tok_idx), rec, wan_dir


# ---------------------------------------------------------------------------------------------------------------- model
def load_tiny_builder():
    spec = importlib.util.spec_from_file_location("wan_s2_cpu_cycle", os.path.join(ROOT, "scripts", "wan_s2_cpu_cycle.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.build_tiny


def build_student(a, cfg, wan_dir, dev):
    from mrv import wan_cond as WC
    if a.tiny:
        m, _ = load_tiny_builder()(int(cfg.get("seed", 0)), WC.SLOTS[cfg["tok_ticks"]], int(cfg.get("rank", 4)))
        return m.to(dev)
    prompt = torch.load(cfg["prompt_embed"], map_location="cpu") if cfg.get("prompt_embed") else None
    return WC.build(a.wan or wan_dir or cfg["wan"], rank=cfg["rank"], tok_ticks=cfg["tok_ticks"], use_tokens=cfg["use_tokens"],
                    dtype=torch.bfloat16, device=dev, prompt=prompt, grad_ckpt=False, seed=cfg.get("seed", 0))


# ---------------------------------------------------------------------------------------------------------------- losses
def warm_loss(cw, inp, key, g, a, shift, amp, ac, dev):
    """phase 1 (warm start B): flow matching under the block-causal mask, independent sigma per plane, a clean no-loss prefix of
    1..warm_prefix_max planes on warm_p_prefix of the clips. -> (loss, stats)"""
    from mrv import wan_cond as WC
    extra, tok, ray, keep = inp
    B, _, n, H, W = key.shape
    sig = WC.sigma_shift(torch.rand(B, n, generator=g), shift).clamp(1e-4, 1.0)
    has = torch.rand(B, generator=g) < a.warm_p_prefix
    k = torch.randint(1, a.warm_prefix_max + 1, (B,), generator=g)
    pref = torch.where(has, k, torch.zeros_like(k))
    lmask = torch.arange(n)[None, :] >= pref[:, None]                     # [B, n] planes with loss
    sig = torch.where(lmask, sig, torch.zeros_like(sig))                  # prefix planes clean (timestep 0)
    eps = torch.randn(key.shape, generator=g).to(dev)
    x0 = key.float()
    s5 = sig.to(dev)[:, None, :, None, None]
    xt = (1 - s5) * x0 + s5 * eps
    tpp = (H // cw.patch[1]) * (W // cw.patch[2])
    ts = (sig * 1000.0).repeat_interleave(tpp, dim=1).to(dev)             # per-token timesteps [B, n * tpp]
    on = amp is not None and amp != torch.float32
    with torch.autocast(ac, dtype=amp if on else torch.float32, enabled=on):
        v = cw.masked(xt, extra, ts, tok, ray, keep).float()
    per = ((v - (eps - x0)) ** 2).mean(dim=(1, 3, 4))                      # [B, n]
    m = lmask.to(dev).float()
    loss = (per * m).sum() / m.sum()
    return loss, {"prefix_mean": float(pref.float().mean()), "loss_planes": int(m.sum()), "sigma_mean": round(float(sig[lmask].mean()), 4)}


# ---------------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    a = parse(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    log = lambda m: print(m, flush=True)
    SIG = {"got": None}

    def _on_signal(signum, _frame):   # flag only: the save happens at the next update boundary
        SIG["got"] = signal.Signals(signum).name
    for s_ in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s_, _on_signal)
    from mrv import wan_cond as WC, wan_causal as WK, wan_dmd as DMD
    dev = a.device
    CUDA = dev.startswith("cuda")
    AMP = None if a.tiny else torch.bfloat16
    AC = "cuda" if CUDA else "cpu"
    os.makedirs(a.out, exist_ok=True)
    CK = f"{a.out}/ckpt.pt"
    TEACHER = f"{a.out}/s1_teacher.pt"
    resume = None
    if os.path.exists(CK):
        if not a.resume:
            raise SystemExit(f"{CK} exists: pass --resume or use a fresh --out")
        resume = torch.load(CK, map_location="cpu", weights_only=False)
        if resume.get("kind") != "wan_s2":
            raise SystemExit(f"{CK} is not an S2 checkpoint")

    # ---- the S1 teacher: copied once into the run folder, every resume reloads that copy
    raw = open(a.s1_ckpt, "rb").read()
    s1_sha = sha256_bytes(raw)
    if resume is not None:
        want = resume["s1"]["sha256"]
        if s1_sha != want:
            if not os.path.exists(TEACHER):
                raise SystemExit(f"--s1_ckpt sha {s1_sha[:16]} != the run's teacher {want[:16]} and {TEACHER} is missing")
            log(f"NOTE --s1_ckpt {a.s1_ckpt} changed since the run started ({s1_sha[:16]}); using the run's copy {TEACHER}")
            raw = open(TEACHER, "rb").read(); s1_sha = sha256_bytes(raw)
            if s1_sha != want:
                raise SystemExit(f"{TEACHER} sha {s1_sha[:16]} != the run's teacher {want[:16]}")
    elif not os.path.exists(TEACHER) or sha16(TEACHER) != s1_sha[:16]:
        open(TEACHER + ".tmp", "wb").write(raw); os.replace(TEACHER + ".tmp", TEACHER)
    s1 = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False); del raw
    S1CFG = dict(s1["cfg"])
    S1INFO = {"path": a.s1_ckpt, "copy": TEACHER, "sha256": s1_sha, "step": s1.get("step"), "timing": bool(s1.get("timing")),
              "gate_key": s1.get("gate_key"), "manifest_sha": s1.get("manifest_sha"), "vae_sha": s1.get("vae_sha")}
    if s1.get("timing"):
        log("WARNING the S1 checkpoint is a timing / test checkpoint")
    if bool(S1CFG.get("tiny")) != bool(a.tiny):
        raise SystemExit("--tiny 1 needs a tiny stand-in S1 checkpoint and vice versa")
    a.dmd_shift = float(a.dmd_shift if a.dmd_shift is not None else S1CFG.get("shift", 2.0))
    betas = tuple(float(x) for x in a.betas.split(","))
    SUB = [float(x) for x in a.substeps.split(",")]
    RECIPE = {k: getattr(a, k) for k in RECIPE_KEYS}
    if resume is not None:
        diff = {k: (resume["recipe"].get(k), v) for k, v in RECIPE.items() if resume["recipe"].get(k) != v}
        if diff:
            raise SystemExit(f"incompatible resume: recipe differs {diff}")
    W, TOTAL = a.warm_steps, a.warm_steps + a.steps
    DECIDER = None
    if a.decider:
        dj = json.load(open(a.decider))
        ratio = float(dj["f1_4"]) / float(dj["f1_30"]) if float(dj["f1_30"]) > 0 else 0.0
        DECIDER = {"record": a.decider, "f1_4": dj["f1_4"], "f1_30": dj["f1_30"], "ratio": round(ratio, 4), "threshold": a.decider_ratio,
                   "verdict": "B" if ratio >= a.decider_ratio else "A"}
        if DECIDER["verdict"] == "A" and W > 0:
            raise SystemExit(f"the 4-vs-30-step decider says A (4-step / 30-step car F1 {ratio:.3f} < {a.decider_ratio}): the ODE-endpoint "
                             "warm start A is not built in this trainer; build A, or run --warm_steps 0 knowingly")
    # spec validation before any data is read
    DMD.Spec(SUB, a.t_commit, a.stop_at_exit, a.shared_exit, 0, a.planes, a.guidance, a.real_passes, a.dmd_tmin, a.dmd_tmax, a.dmd_shift, AMP, AC)

    # ---- data (train drives only, hashed)
    data, DATA_ID, wan_dir = load_data(a, bool(S1CFG["use_tokens"]), S1CFG["tok_ticks"], log)

    # ---- model + roles (built while the student equals S1)
    t_b = time.time()
    student = build_student(a, S1CFG, wan_dir, dev)
    student.load_trainable(s1["trainable"]); del s1
    student.train()
    names = [n for n, q in student.named_parameters() if q.requires_grad]
    S_TR = [q for n, q in student.named_parameters() if q.requires_grad]
    holder = {"cw": WK.CausalWan(student)}
    R = DMD.build_roles(student, holder, a.roles, WK)
    cw = holder["cw"]
    CRIT = R["critic_params"]
    if len(CRIT) != len(names):
        raise SystemExit("critic tensors do not line up with the student's trainables")
    REAL_SHA0 = DMD.tensors_sha(R["real_named"])
    w_opt = torch.optim.AdamW(S_TR, lr=a.warm_lr, betas=(0.9, 0.999), weight_decay=0.0)   # phase 1 = the S1 objective: S1's betas
    s_opt = torch.optim.AdamW(S_TR, lr=a.lr, betas=betas, weight_decay=0.0)
    f_opt = torch.optim.AdamW(CRIT, lr=a.lr_critic, betas=betas, weight_decay=0.0)
    EMA = {"w": None, "n": 0}
    step = 0
    if resume is not None:
        student.load_trainable(resume["student"])
        with torch.no_grad():
            for n, q in zip(names, CRIT):
                q.copy_(resume["critic"][n].to(q.dtype))
        if resume.get("ema") is not None:
            EMA["w"] = {n: v.to(dev).float().clone() for n, v in resume["ema"].items()}
            EMA["n"] = int(resume.get("ema_updates", 0))
        w_opt.load_state_dict(resume["opt_warm"]); s_opt.load_state_dict(resume["opt_student"]); f_opt.load_state_dict(resume["opt_critic"])
        step = int(resume["step"])
        log("RESUMED " + json.dumps({"step": step, "phase": resume["phase"], "ema_updates": EMA["n"],
                                     "student_sha16": DMD.tensors_sha(sorted(resume["student"].items())),
                                     "critic_sha16": DMD.tensors_sha(sorted(resume["critic"].items())),
                                     "ema_sha16": DMD.tensors_sha(sorted(resume["ema"].items())) if resume.get("ema") is not None else None}))
        del resume
    build_s = time.time() - t_b
    CODE_SHA = {f: sha16(os.path.join(ROOT, f)) for f in CODE}
    SAVE_AT = save_points(a.save_at, W, a.steps)
    SPEC_REC = DMD.Spec(SUB, a.t_commit, a.stop_at_exit, a.shared_exit, 0, a.planes, a.guidance, a.real_passes, a.dmd_tmin, a.dmd_tmax,
                        a.dmd_shift, AMP, AC).record()
    SPEC_REC.update(lead_max=a.lead_max, lead_from=a.lead_from, critic_steps=a.critic_steps, ema=a.ema, ema_start=a.ema_start, window=WK.WINDOW)
    CFG = {**S1CFG, "s2": SPEC_REC}
    json.dump({"args": vars(a), "recipe": RECIPE, "s1": S1INFO, "data": DATA_ID, "decider": DECIDER, "code_sha16": CODE_SHA, "save_at": SAVE_AT,
               "roles": a.roles, "real_score_sha16": REAL_SHA0, "trainable_M": round(sum(q.numel() for q in S_TR) / 1e6, 3), "build_s": round(build_s, 1),
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__,
               "note": "no budget / ledger / time-based stop: only --steps, a signal, or a non-finite value stop the run"},
              open(f"{a.out}/args.json", "w"), indent=1)
    if DECIDER is None and W > 0 and step < W:
        log("NOTE no 4-vs-30-step decider record given (--decider): running warm start B (the plan's default branch)")

    def save(path, k):
        st_ = student.trainable_state()
        ema_ = {n: v.detach().cpu().clone() for n, v in EMA["w"].items()} if EMA["w"] is not None else None
        d = {"kind": "wan_s2", "step": k, "phase": "warm" if k < W else "dmd", "warm_steps": W, "dmd_step": max(0, k - W),
             "student": st_, "ema": ema_, "ema_updates": EMA["n"],
             "critic": {n: q.detach().float().cpu().clone() for n, q in zip(names, CRIT)},
             "opt_warm": w_opt.state_dict(), "opt_student": s_opt.state_dict(), "opt_critic": f_opt.state_dict(),
             "trainable": ema_ if ema_ is not None else st_, "scored": "ema" if ema_ is not None else "student (no EMA yet)",
             "cfg": CFG, "recipe": RECIPE, "s1": S1INFO, "data": DATA_ID, "code_sha16": CODE_SHA, "args": vars(a), "timing": False}
        torch.save(d, path + ".tmp"); os.replace(path + ".tmp", path)

    LOGF = open(f"{a.out}/log.jsonl", "a")

    def logj(rec):
        LOGF.write(json.dumps(rec) + "\n"); LOGF.flush()

    def mem():
        if not CUDA:
            return None, None
        return round(torch.cuda.max_memory_allocated() / 1e9, 2), round(torch.cuda.max_memory_reserved() / 1e9, 2)

    def sync():
        if CUDA:
            torch.cuda.synchronize()

    def ema_update(d):
        if d < a.ema_start:
            return
        with torch.no_grad():
            if EMA["w"] is None:
                EMA["w"] = {n: q.detach().float().clone() for n, q in zip(names, S_TR)}
            else:
                for n, q in zip(names, S_TR):
                    EMA["w"][n].mul_(a.ema).add_(q.detach().float(), alpha=1.0 - a.ema)
        EMA["n"] += 1

    log(f"S2 start at update {step} of {TOTAL} (warm start {W}, DMD {a.steps}); roles {a.roles}; batch {a.batch} (micro {a.micro}); "
        f"numbered saves at {SAVE_AT}")
    done_here = 0
    last_saved = step if os.path.exists(CK) else None
    try:
        while step < TOTAL:
            if SIG["got"]:
                break
            k = step
            seed_k = a.seed * 100003 + k
            g = torch.Generator().manual_seed(seed_k)
            rng = random.Random(seed_k)
            if CUDA:
                torch.cuda.reset_peak_memory_stats()
            sync(); t0 = time.time(); data_s = 0.0
            rec = {"step": k, "t_utc": time.strftime("%H:%M:%S", time.gmtime())}
            if k < W:   # ------------------------------------------------ phase 1: warm start B
                lr = lr_at(a.warm_lr, k, a.warmup)
                for pg in w_opt.param_groups:
                    pg["lr"] = lr
                w_opt.zero_grad(set_to_none=True)
                acc = a.warm_batch // a.micro; losses = []; st = {}
                for _ in range(acc):
                    td = time.time()
                    inp, key, _d = data.batch(a.micro, g, dev, a.warm_prefix_max + a.warm_planes, keys=True)
                    data_s += time.time() - td
                    loss, st = warm_loss(cw, inp, key, g, a, float(S1CFG.get("shift", 2.0)), AMP, AC, dev)
                    if k == a.inject_nan:
                        loss = loss * float("nan")
                    check_finite(f"warm-start loss (update {k})", float(loss.detach()))
                    (loss / acc).backward(); losses.append(float(loss.detach()))
                gn = float(torch.nn.utils.clip_grad_norm_(S_TR, a.clip))
                check_finite(f"student gradient norm (warm start, update {k})", gn)
                w_opt.step(); w_opt.zero_grad(set_to_none=True)
                rec.update(phase="warm", phase_step=k, lr=lr, warm_loss=sum(losses) / len(losses), gn_student=gn, **st)
            else:       # ------------------------------------------------ phase 2: DMD + critic 5:1
                d = k - W
                lead = lead_for(d, a, seed_k)
                spec = DMD.Spec(SUB, a.t_commit, a.stop_at_exit, a.shared_exit, lead, a.planes, a.guidance, a.real_passes,
                                a.dmd_tmin, a.dmd_tmax, a.dmd_shift, AMP, AC)
                n = lead + a.planes
                lr, lrc = lr_at(a.lr, d, a.warmup), lr_at(a.lr_critic, d, a.warmup)
                for pg in s_opt.param_groups:
                    pg["lr"] = lr
                for pg in f_opt.param_groups:
                    pg["lr"] = lrc
                acc = a.batch // a.micro
                exits = {"student": [], "critic": []}
                s_opt.zero_grad(set_to_none=True); f_opt.zero_grad(set_to_none=True)
                dl, dirs, sig_ = [], [], []
                for _ in range(acc):
                    td = time.time(); inp, _k, _d = data.batch(a.micro, g, dev, n); data_s += time.time() - td
                    x = DMD.rollout(cw, inp, spec, g, rng, True, dev, exits["student"])
                    check_finite(f"student rollout max |x| (update {k})", float(x.detach().abs().max()))
                    loss, st = DMD.generator_loss(x, DMD.scored(inp, lead), R["real_fwd"], R["fake_fwd"], spec, g)
                    if k == a.inject_nan:
                        loss = loss * float("nan")
                    check_finite(f"DMD generator loss (update {k})", float(loss.detach()))
                    (loss / acc).backward()
                    dl.append(st["dmd_loss"]); dirs.append(st["dmd_dir_abs_mean"]); sig_ += st["sigma"]
                    x = loss = None
                gn = float(torch.nn.utils.clip_grad_norm_(S_TR, a.clip))
                check_finite(f"student gradient norm (DMD, update {k})", gn)
                s_opt.step(); s_opt.zero_grad(set_to_none=True)
                ema_update(d)
                def draw_critic_input():
                    nonlocal data_s
                    td = time.time()
                    inp, _key, _desc = data.batch(a.micro, g, dev, n)
                    data_s += time.time() - td
                    return inp

                cl, cgn = [], []
                for _c in range(a.critic_steps):
                    f_opt.zero_grad(set_to_none=True)
                    for inp, xg, noise in critic_rollouts(cw, draw_critic_input, spec, g, rng, dev, a.micro, acc,
                                                          a.critic_rollout_chunk, exits["critic"]):
                        lc, _stc = DMD.critic_loss(xg, DMD.scored(inp, lead), R["fake_fwd"], spec, g, noise=noise)
                        check_finite(f"critic loss (update {k}, critic step {_c})", float(lc.detach()))
                        (lc / acc).backward(); cl.append(float(lc.detach()))
                        xg = lc = None
                    g_c = float(torch.nn.utils.clip_grad_norm_(CRIT, a.clip))
                    check_finite(f"critic gradient norm (update {k}, critic step {_c})", g_c)
                    f_opt.step(); f_opt.zero_grad(set_to_none=True); cgn.append(g_c)
                rec.update(phase="dmd", phase_step=d, lr=lr, lr_critic=lrc, lead_in=lead, dmd_loss=sum(dl) / len(dl),
                           dmd_dir_abs_mean=sum(dirs) / len(dirs), critic_loss_mean=(sum(cl) / len(cl)) if cl else None,
                           critic_loss_first=cl[0] if cl else None, critic_loss_last=cl[-1] if cl else None,
                           gn_student=gn, gn_critic_mean=(sum(cgn) / len(cgn)) if cgn else None, gn_critic_max=max(cgn) if cgn else None,
                           sigma=[round(v, 4) for v in sig_], exits=exits["student"], ema_updates=EMA["n"])
            sync()
            pa, pr = mem()
            rec.update(step_s=round(time.time() - t0, 3), data_s=round(data_s, 3), peak_alloc_gb=pa, peak_reserved_gb=pr)
            step = k + 1; done_here += 1
            logj(rec)
            if step == a.signal_at:
                os.kill(os.getpid(), signal.SIGUSR1)
            if step in SAVE_AT:
                save(f"{a.out}/ckpt_{step}.pt", step)
            if step % a.save_every == 0 or step == TOTAL or step == W or SIG["got"]:
                save(CK, step); last_saved = step
            if step % 10 == 0 or step <= 3 or step == W:
                log(f"update {step}/{TOTAL} {rec['phase']} " + " ".join(f"{q}={rec[q]:.4g}" for q in ("warm_loss", "dmd_loss", "critic_loss_mean", "gn_student", "step_s")
                                                                       if isinstance(rec.get(q), (int, float))))
    except NonFinite as e:
        msg = (f"WAN_S2_NONFINITE {e}: run stopped; NO checkpoint written for this update; last good rolling checkpoint "
               f"{CK if last_saved is not None else '(none)'} at update {last_saved}")
        logj({"step": step, "nonfinite": str(e), "last_saved": last_saved, "t_utc": time.strftime("%H:%M:%S", time.gmtime())})
        log(msg)
        return EXIT_NONFINITE
    real_ok = DMD.tensors_sha(R["real_named"]) == REAL_SHA0
    if not real_ok:   # cannot happen (frozen, no optimizer); recorded loudly if it ever does
        log("WARNING the real-score tensors changed during training")
    if SIG["got"]:
        if done_here and last_saved != step:
            save(CK, step); last_saved = step
        logj({"step": step, "signal_stop": SIG["got"], "saved": last_saved, "real_score_unchanged": real_ok})
        log(f"WAN_S2_SIGNAL_STOP {SIG['got']} at update {step}: rolling checkpoint {CK} (update {last_saved}); resubmit the same line to continue")
        return 0
    logj({"step": step, "done": True, "real_score_unchanged": real_ok})
    log(f"WAN_S2_DONE update {step}: {CK} (scored weights = EMA, ckpt['trainable'])")
    return 0


if __name__ == "__main__":
    sys.exit(main())
