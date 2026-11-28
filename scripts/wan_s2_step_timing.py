"""S2 groundwork: time ONE FULL S2 update cycle on the H200 slice from an S1 checkpoint (council 15:30: Fable item 1, Neon P1).
NOT training and NO loss choice: every scalar backpropagated here is a PLACEHOLDER with the right graph shape (council has not
chosen the S2 loss, the warm start or the critic details); the point is the cost and peak memory of each part.

One generator update at a global batch of --global_batch windows (= --micro windows per pass x accumulation):
  1 student own-rollout window with the K/V cache (mrv/wan_causal.py): --planes (5) latent planes, --substeps (4, Fable's sigma
    1.0 / 0.857 / 0.667 / 0.4), gradient through ONE sampled substep per plane (the rest no_grad), history K/V detached, final
    latent re-encoded at --t_commit (0 = clean) and appended once (--stop_at_exit 1: the plane stops at its sampled substep,
    Self-Forcing style; default 0 = all four substeps, the conservative price);
  2 frozen real-score forward(s) on the re-noised window (S1 weights, bidirectional; --real_passes 2 = guidance, cond + uncond);
  3 fake-score (critic) forward on the same input, no grad;
  4 student backward of a placeholder shaped like a score-difference step, accumulated; student AdamW step;
then --critic_steps (5) critic updates, each at the same global batch: (--critic_fresh 1) a fresh no-grad student rollout,
re-noise, fake-score forward + backward of a flow-matching-shaped placeholder, AdamW step on the critic.
Roles (--roles): "shared" = ONE frozen trunk, the student's own trainable tensors, a frozen copy of them for the real score
and a separate trainable copy for the critic (torch.func.functional_call, stock attention via CausalWan.bidirectional());
"separate" = full deep copies of the model for the real score and the critic; "both" runs shared then separate, each with its
own peak memory. Records per part: seconds per generator update and peak allocated GB, plus the whole cycle.
Ledger: --ledger (default runs/wan_s2_ledger.jsonl, the S2 budget, never the S1 ledger); --tiny 1 never writes a ledger.
  sbatch -w saxa --gres=gpu:h200_3g.71gb:1 --cpus-per-task=8 --mem=96G --time=1:30:00 -J wan-s2t -o logs2/%x-%j.out \
         slurm/py.sbatch scripts/wan_s2_step_timing.py --ckpt runs/wan_s1/ckpt.pt --out runs/wan_s2_timing_$SLURM_JOB_ID/timing.json
  python scripts/wan_s2_step_timing.py --tiny 1 --device cpu --dtype fp32 --out /tmp/s2t.json      # CPU self-test, no ledger
"""
import argparse, copy, hashlib, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=""); p.add_argument("--out", required=True)
p.add_argument("--planes", type=int, default=5)
p.add_argument("--global_batch", type=int, default=8, help="windows per generator / critic update")
p.add_argument("--micro", type=int, default=1, help="windows per forward pass (accumulation = global_batch / micro)")
p.add_argument("--substeps", default="1000,857,667,400"); p.add_argument("--t_commit", type=float, default=0.0)
p.add_argument("--stop_at_exit", type=int, default=0)
p.add_argument("--shared_exit", type=int, default=0, help="1 = ONE exit substep drawn per window, shared by its planes (council 16:39 Q4)")
p.add_argument("--lead_in", type=int, default=0, help="gradient-free own planes (full substeps, committed clean, no loss) before the scored planes")
p.add_argument("--wan", default="", help="Wan folder to build from (the job's staged /disk/scratch copy); default the checkpoint's recipe id")
p.add_argument("--critic_steps", type=int, default=5); p.add_argument("--critic_fresh", type=int, default=1)
p.add_argument("--real_passes", type=int, default=1, choices=[1, 2], help="2 = guidance (cond + uncond real-score forwards)")
p.add_argument("--roles", default="both", choices=["shared", "separate", "both"])
p.add_argument("--reps", type=int, default=2); p.add_argument("--warm", type=int, default=1)
p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"]); p.add_argument("--device", default="cuda")
p.add_argument("--ledger", default="runs/wan_s2_ledger.jsonl", help="'' = no ledger")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tiny", type=int, default=0, help="CPU self-test: tiny random WanCond, never writes a ledger")
a = p.parse_args()
if a.global_batch % a.micro:
    raise SystemExit("--global_batch must be a multiple of --micro")
ACC = a.global_batch // a.micro
from mrv import wan_cond as WC, wan_causal as WK, wan_plan as WP
dev = a.device
CUDA = dev.startswith("cuda")
AMP = torch.bfloat16 if a.dtype == "bf16" else torch.float32
AC = "cuda" if CUDA else "cpu"
SUB = [float(x) for x in a.substeps.split(",")]
rng = random.Random(a.seed)
LEDGER = WP.Ledger("" if a.tiny else a.ledger, "s2_timing")  # Neon 15:30 P1: the CPU self-test never charges the S2 ledger


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def sync():
    if CUDA:
        torch.cuda.synchronize()


def build_student():
    if a.tiny:  # same structure as scripts/wan_causal_tests.py
        from diffusers import WanTransformer3DModel
        tf = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
                                   text_dim=WC.TEXT_DIM, freq_dim=32, ffn_dim=48, num_layers=3, cross_attn_norm=True,
                                   qk_norm="rms_norm_across_heads", rope_max_seq_len=64)
        m = WC.WanCond(tf, tok_ticks="last", use_tokens=True, prompt=None)
        m.proj = WC.TokenProjector(1, d_tok=8, d=16, d_out=WC.TEXT_DIM, n_views=2)
        for n_, q in m.named_parameters():
            q.requires_grad_(n_.startswith("proj.") or ".patch_embedding.extra." in n_ or n_.endswith(".attn2.gate") or ".attn1." in n_)
        return m.to(dev), (8, 8, 1, 2, 3, 8), None
    if not a.ckpt:
        raise SystemExit("--ckpt (an S1 checkpoint) is required unless --tiny 1")
    import io
    raw = open(a.ckpt, "rb").read(); ck_sha = hashlib.sha256(raw).hexdigest()[:16]
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False); del raw
    CFG = ck["cfg"]
    prompt = torch.load(CFG["prompt_embed"], map_location="cpu") if CFG.get("prompt_embed") else None
    m = WC.build(a.wan or CFG["wan"], rank=CFG["rank"], tok_ticks=CFG["tok_ticks"], use_tokens=CFG["use_tokens"], dtype=torch.bfloat16, device=dev,
                 prompt=prompt, grad_ckpt=False, seed=CFG.get("seed", 0))
    m.load_trainable(ck["trainable"])
    return m, (32, 64, WC.SLOTS[CFG["tok_ticks"]], WC.N_VIEWS, WC.TOK_P, WC.TOK_DIM), ck_sha


class Parts:
    """seconds and peak allocated memory per named part of one generator update"""
    def __init__(s):
        s.t, s.peak = {}, {}

    def run(s, name, fn):
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        sync(); t0 = time.time(); out = fn(); sync()
        s.t[name] = s.t.get(name, 0.0) + time.time() - t0
        if CUDA:
            s.peak[name] = max(s.peak.get(name, 0.0), torch.cuda.max_memory_allocated() / 1e9)
        return out


def run_mode(mode, student, geom):
    HH, WW, S, V, P, D = geom
    B, PL = a.micro, a.planes
    cw = WK.CausalWan(student)
    names = [n for n, q in student.named_parameters() if q.requires_grad]
    S_TR = [q for n, q in student.named_parameters() if q.requires_grad]
    s_opt = torch.optim.AdamW(S_TR, lr=1e-5)
    if mode == "shared":  # one trunk; per-role trainable tensors, substituted with functional_call
        real_p = {n: q.detach().clone() for n, q in student.named_parameters() if q.requires_grad}
        fake_p = {n: torch.nn.Parameter(q.detach().clone()) for n, q in student.named_parameters() if q.requires_grad}
        f_opt = torch.optim.AdamW(list(fake_p.values()), lr=1e-5)

        def real_fwd(*args):
            with cw.bidirectional():
                return torch.func.functional_call(student, real_p, args)

        def fake_fwd(*args):
            with cw.bidirectional():
                return torch.func.functional_call(student, fake_p, args)
    else:  # separate full copies (copied with the stock processors, before the causal wrapper is installed below)
        cw.uninstall()
        real_m = copy.deepcopy(student).requires_grad_(False)
        fake_m = copy.deepcopy(student)
        for (n, q), (_, q0) in zip(fake_m.named_parameters(), student.named_parameters()):
            q.requires_grad_(q0.requires_grad)
        f_opt = torch.optim.AdamW([q for q in fake_m.parameters() if q.requires_grad], lr=1e-5)
        cw = WK.CausalWan(student)
        real_fwd, fake_fwd = real_m, fake_m

    LEAD = a.lead_in
    NP = LEAD + PL

    def inputs(g):
        extra = torch.randn(B, 24, NP, HH, WW, generator=g).to(dev)
        tok = torch.randn(B, NP, S, V, P, D, generator=g).half().to(dev) if student.use_tokens else None
        ray = torch.randn(B, NP, S, V, P, 6, generator=g).to(dev) if student.use_tokens else None
        return extra, tok, ray, torch.ones(B, dtype=torch.bool, device=dev)

    def scored(inp):
        """the scored planes' inputs (the lead-in planes only feed the cache)"""
        extra, tok, ray, keep = inp
        return extra[:, :, LEAD:], (tok[:, LEAD:] if tok is not None else None), (ray[:, LEAD:] if ray is not None else None), keep

    def rollout(inp, g, grad):
        """own-history window with the cache: LEAD gradient-free lead-in planes (all substeps, committed clean, no output), then PL
        scored planes; returns [B,16,PL,H,W] (graph through each scored plane's exit substep if grad). --shared_exit: one exit per window"""
        extra, tok, ray, keep = inp
        cw.reset(); outs = []
        e_win = rng.randrange(len(SUB))
        for pl in range(NP):
            lead = pl < LEAD
            z = torch.randn(B, 16, 1, HH, WW, generator=g).to(dev)
            e = -1 if lead else (e_win if a.shared_exit else rng.randrange(len(SUB))); xe = None
            sl = slice(pl, pl + 1)
            for k, tk in enumerate(SUB):
                s_k, s_n = tk / 1000.0, (SUB[k + 1] / 1000.0 if k + 1 < len(SUB) else 0.0)
                with torch.set_grad_enabled(grad and k == e), torch.autocast(AC, dtype=AMP, enabled=AMP != torch.float32):
                    v = cw.step(z, extra[:, :, sl], torch.full((B,), tk, device=dev), tok[:, sl] if tok is not None else None,
                                ray[:, sl] if ray is not None else None, keep).float()
                if k == e:
                    xe = z - s_k * v
                    if a.stop_at_exit:
                        break
                z = (z + (s_n - s_k) * v).detach()
            final = xe.detach() if (a.stop_at_exit and not lead) else z
            with torch.no_grad(), torch.autocast(AC, dtype=AMP, enabled=AMP != torch.float32):
                cw.commit(final, extra[:, :, sl], torch.full((B,), a.t_commit, device=dev), tok[:, sl] if tok is not None else None,
                          ray[:, sl] if ray is not None else None, keep)
            if not lead:
                outs.append(xe if grad else final)
        return torch.cat(outs, 2)

    def renoise(x0, g):
        s_ = torch.rand(B, generator=g).to(dev).clamp(0.02, 0.98)
        eps = torch.randn(x0.shape, generator=g).to(dev)
        s5 = s_.view(-1, 1, 1, 1, 1)
        return (1 - s5) * x0 + s5 * eps, s_ * 1000.0, eps

    def bidir(fn, x, t, inp, uncond=False):
        extra, tok, ray, keep = inp
        if uncond:
            extra, keep = torch.zeros_like(extra), torch.zeros_like(keep)
        with torch.autocast(AC, dtype=AMP, enabled=AMP != torch.float32):
            return fn(x, extra, t, tok, ray, keep).float()

    rows = []
    for r in range(a.warm + a.reps):
        g = torch.Generator().manual_seed(a.seed * 1000 + r)
        P_ = Parts(); t_all = time.time()
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        overall = 0.0
        # ---------------------------------------------------------------- generator update (accumulated to the global batch)
        s_opt.zero_grad(set_to_none=True); f_opt.zero_grad(set_to_none=True)  # isolation is checked from a clean start
        for _ in range(ACC):
            inp = inputs(g)
            x0w = P_.run("student_rollout_grad", lambda: rollout(inp, g, True))
            xt, tt, _eps = renoise(x0w.detach(), g)
            with torch.no_grad():
                rv = P_.run("real_score_fwd", lambda: sum(bidir(real_fwd, xt, tt, scored(inp), uncond=(i == 1)) for i in range(a.real_passes)))
                fv = P_.run("fake_score_fwd_nograd", lambda: bidir(fake_fwd, xt, tt, scored(inp)))
            direction = (fv - rv).detach()
            # PLACEHOLDER (no S2 loss chosen): a scalar shaped like a score-difference step, only to drive the student backward
            P_.run("student_bwd", lambda x=x0w, d=direction: ((x.float() * d).mean() / ACC).backward())
            if CUDA:
                overall = max(overall, torch.cuda.max_memory_allocated() / 1e9)
            x0w = xt = rv = fv = direction = None
        crit_params = list(fake_p.values()) if mode == "shared" else [q for q in fake_m.parameters() if q.requires_grad]
        real_params = list(real_p.values()) if mode == "shared" else list(real_m.parameters())
        iso = {"generator_step_left_critic_grads_empty": all(q.grad is None for q in crit_params),
               # gradients REACH the student (at the very first update the critic equals the real score, so the placeholder
               # direction is exactly zero and the values are zero: existence, not size, is the plumbing check)
               "student_grads_reached": any(q.grad is not None for q in S_TR)}
        P_.run("student_opt", lambda: s_opt.step())
        s_opt.zero_grad(set_to_none=True)
        # ---------------------------------------------------------------- critic updates
        last = None
        for _c in range(a.critic_steps):
            f_opt.zero_grad(set_to_none=True)
            for _ in range(ACC):
                inp = inputs(g)
                if a.critic_fresh or last is None:
                    with torch.no_grad():
                        last = P_.run("critic_rollout_nograd", lambda: rollout(inp, g, False))
                xt, tt, eps = renoise(last, g)
                # PLACEHOLDER: flow-matching-shaped scalar for the critic, only to drive its backward
                P_.run("critic_fwd_bwd", lambda: ((bidir(fake_fwd, xt, tt, scored(inp)) - (eps - last)).pow(2).mean() / ACC).backward())
                if CUDA:
                    overall = max(overall, torch.cuda.max_memory_allocated() / 1e9)
            P_.run("critic_opt", lambda: f_opt.step())
        iso.update(critic_step_left_student_grads_empty=all(q.grad is None for q in S_TR),
                   critic_got_grads=any(q.grad is not None and q.grad.abs().sum() > 0 for q in crit_params),
                   real_score_never_has_grads=all(q.grad is None and not q.requires_grad for q in real_params))
        iso["ok"] = all(iso.values())
        row = {"cycle_s": round(time.time() - t_all, 3), "parts_s": {k: round(v, 3) for k, v in P_.t.items()},
               "peak_gb": {k: round(v, 2) for k, v in P_.peak.items()}, "overall_peak_gb": round(overall, 2) if CUDA else None,
               "warm": r < a.warm, "appends_last_window": cw.appends()[0], "gradient_isolation": iso}
        rows.append(row); print(f"S2_CYCLE {mode} rep {r}", row, flush=True)
    timed = [x for x in rows if not x["warm"]]
    mean = {"cycle_s": round(sum(x["cycle_s"] for x in timed) / len(timed), 3),
            "parts_s": {k: round(sum(x["parts_s"][k] for x in timed) / len(timed), 3) for k in timed[0]["parts_s"]}}
    cw.uninstall()
    return {"mode": mode, "per_generator_update": mean, "peak_gb": timed[-1]["peak_gb"], "overall_peak_gb": max((x["overall_peak_gb"] or 0) for x in timed) if CUDA else None,
            "rows": rows, "trainable_params_M": round(sum(q.numel() for q in S_TR) / 1e6, 3), "trainable_tensors": len(names),
            "gradient_isolation_ok": all(x["gradient_isolation"]["ok"] for x in rows)}


LEDGER.start()
try:
    student, geom, CK_SHA = build_student()
    student.train()
    out = {"device": torch.cuda.get_device_name() if CUDA else dev, "ckpt": a.ckpt or "tiny", "ckpt_sha16": CK_SHA, "planes": a.planes,
           "global_batch": a.global_batch, "micro": a.micro, "accumulation": ACC, "substeps": SUB, "t_commit": a.t_commit,
           "stop_at_exit": bool(a.stop_at_exit), "shared_exit": bool(a.shared_exit), "lead_in": a.lead_in, "wan": a.wan or None,
           "guidance": 1.0 if a.real_passes == 1 else "cond + uncond", "inputs": "hybrid (guide + tokens); guide-only not timed (cheaper)",
           "critic_steps": a.critic_steps, "critic_fresh": bool(a.critic_fresh), "real_passes": a.real_passes,
           "window": WK.WINDOW, "dtype": a.dtype, "plane_tokens": (geom[0] // 2) * (geom[1] // 2), "modes": {},
           "code_sha": {"wan_causal": sha("mrv/wan_causal.py"), "timing": sha(__file__)},
           "note": "PLACEHOLDER losses only (no S2 loss, warm start or critic detail chosen): cost / memory of the full cycle"}
    for mode in (["shared", "separate"] if a.roles == "both" else [a.roles]):
        try:
            out["modes"][mode] = run_mode(mode, student, geom)
        except torch.cuda.OutOfMemoryError as e:  # e.g. three full copies do not fit in 71 GB: recorded, not fatal
            out["modes"][mode] = {"mode": mode, "oom": str(e)[:300]}
        if CUDA:
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("WAN_S2_TIMING", json.dumps({m: {"cycle_s": v.get("per_generator_update", {}).get("cycle_s"), "overall_peak_gb": v.get("overall_peak_gb"),
                                           "gradient_isolation_ok": v.get("gradient_isolation_ok"), "oom": "oom" in v} for m, v in out["modes"].items()}), flush=True)
    if a.tiny and not all(v.get("gradient_isolation_ok") for v in out["modes"].values()):
        raise SystemExit("S2 timing self-test: student / critic / real-score gradients are not isolated")
    LEDGER.stop("end")
except BaseException:
    LEDGER.stop("failed")  # Neon 15:30 P1: never leave an unclosed beat
    raise
