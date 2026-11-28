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
own peak memory. Records per part: seconds per generator update, peak allocated AND reserved GB, plus the whole cycle.
Council 21:30 fixes (Neon W2 / M1b / S1, Fable 21:30 (a)4):
  - overall_peak_gb = the max over EVERY timed part (each part resets the CUDA peak, so the max of the per-part peaks is the
    cycle's peak); overall_reserved_gb likewise from max_memory_reserved;
  - each layout runs inside try / finally: the causal wrapper is uninstalled and the student's trainable tensors restored even if
    the layout dies (an OOM in one layout never breaks the next layout / configuration); OOM is recorded as a result, any other
    exception as an error (exit 4);
  - --configs "16:2:shared,8:2:shared,16:0:both,8:0:both" (global_batch:lead_in:roles) runs several configurations in ONE
    process (Wan built once), in the given order; the JSON is rewritten after EVERY layout, so a time-limit kill keeps every
    finished result (USR1 / TERM are caught: the record says "stopped"). The old single-config flags still work;
  - gradient check: besides presence, student gradients must be NONZERO on every rep >= 1 (the critic has stepped at least once,
    so the placeholder direction is no longer identically zero); a layout with fewer than 2 reps cannot exercise it and reads
    gradient_isolation_ok False.
Also recorded: process import seconds and model build seconds (the wall forecast's model-load measurement), per-layout wall.
Exit 0 = every layout ran or OOMed with gradients isolated; 4 = a layout raised a non-OOM error or failed the gradient check;
143 = stopped by a signal (finished layouts are in the JSON). --fault_inject (off-ledger only) reaches the OOM / error paths on purpose.
Ledger: --ledger (default runs/wan_s2_ledger.jsonl, the S2 budget, never the S1 ledger); --tiny 1 never writes a ledger.
  slurm/wan_s2_timing.sh (the billed job: one process, --configs, 1:00:00 limit)
  python scripts/wan_s2_step_timing.py --tiny 1 --device cpu --dtype fp32 --out /tmp/s2t.json      # CPU self-test, no ledger
"""
import time
_T_PROC0 = time.time()
import argparse, copy, gc, hashlib, json, os, random, signal, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    import torch
except ImportError:  # the pure helpers (parse_configs / overall_peak / mode_summary / layout_failed) are tested without torch
    torch = None

ROLES = ("shared", "separate", "both")


def parse_configs(s, micro=1):
    """'16:2:shared,8:0:both' -> [(16, 2, 'shared'), (8, 0, 'both')]; refuses anything malformed"""
    out = []
    for item in [x.strip() for x in s.split(",") if x.strip()]:
        parts = item.split(":")
        if len(parts) != 3 or not parts[0].isdigit() or not parts[1].isdigit() or parts[2] not in ROLES:
            raise SystemExit(f"--configs item {item!r} is not global_batch:lead_in:roles (roles one of {ROLES})")
        gb, li = int(parts[0]), int(parts[1])
        if gb < 1 or gb % micro:
            raise SystemExit(f"--configs item {item!r}: global batch must be a positive multiple of --micro {micro}")
        out.append((gb, li, parts[2]))
    if not out:
        raise SystemExit("--configs is empty")
    return out


def config_name(gb, li, roles):
    return f"b{gb}_lead{li}_{roles}"


def layouts_of(roles):
    return ["shared", "separate"] if roles == "both" else [roles]


class _Stop(BaseException):
    """a time-limit / cancel signal: finished layouts are kept, the rest is not run"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=""); p.add_argument("--out", required=True)
    p.add_argument("--planes", type=int, default=5)
    p.add_argument("--global_batch", type=int, default=8, help="windows per generator / critic update (single-config mode)")
    p.add_argument("--micro", type=int, default=1, help="windows per forward pass (accumulation = global_batch / micro)")
    p.add_argument("--substeps", default="1000,857,667,400"); p.add_argument("--t_commit", type=float, default=0.0)
    p.add_argument("--stop_at_exit", type=int, default=0)
    p.add_argument("--shared_exit", type=int, default=0, help="1 = ONE exit substep drawn per window, shared by its planes (council 16:39 Q4)")
    p.add_argument("--lead_in", type=int, default=0, help="gradient-free own planes (full substeps, committed clean, no loss) before the scored planes")
    p.add_argument("--configs", default="", help="several configurations in ONE process: 'global_batch:lead_in:roles,...' (overrides "
                                                 "--global_batch / --lead_in / --roles), run in the given order")
    p.add_argument("--wan", default="", help="Wan folder to build from (the job's staged /disk/scratch copy); default the checkpoint's recipe id")
    p.add_argument("--critic_steps", type=int, default=5); p.add_argument("--critic_fresh", type=int, default=1)
    p.add_argument("--real_passes", type=int, default=1, choices=[1, 2], help="2 = guidance (cond + uncond real-score forwards)")
    p.add_argument("--roles", default="both", choices=list(ROLES))
    p.add_argument("--reps", type=int, default=2); p.add_argument("--warm", type=int, default=1)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"]); p.add_argument("--device", default="cuda")
    p.add_argument("--ledger", default="runs/wan_s2_ledger.jsonl", help="'' = no ledger")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tiny", type=int, default=0, help="CPU self-test: tiny random WanCond, never writes a ledger")
    p.add_argument("--fault_inject", default="", help="REHEARSAL / tests only, refused with a ledger: 'oom:<config name>/<layout>' or "
                                                      "'error:<config name>/<layout>' (several joined by ';') raises inside that layout after its "
                                                      "first rollout, so the recover-and-continue path is reached on purpose (Fable 18:30 rule (iii))")
    a = p.parse_args()
    if torch is None:
        raise SystemExit("torch is required to time the S2 cycle")
    if a.global_batch % a.micro:
        raise SystemExit("--global_batch must be a multiple of --micro")
    CONFIGS = parse_configs(a.configs, a.micro) if a.configs else [(a.global_batch, a.lead_in, a.roles)]
    FAULT = {}   # "<config name>/<layout>" -> "oom" | "error"
    if a.fault_inject:
        if a.ledger and not a.tiny:
            raise SystemExit("--fault_inject is for off-ledger rehearsals / tests only: pass --ledger ''")
        for item_ in [x for x in a.fault_inject.split(";") if x]:
            kind_, _, where_ = item_.partition(":")
            if kind_ not in ("oom", "error") or "/" not in where_:
                raise SystemExit("--fault_inject items must be 'oom:<config name>/<layout>' or 'error:<config name>/<layout>'")
            FAULT[where_] = kind_
    from mrv import wan_cond as WC, wan_causal as WK, wan_plan as WP
    _T_IMPORTED = time.time()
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
    """seconds and peak allocated / reserved memory per named part of one generator update (each part resets the CUDA peak,
    so the cycle's peak is the max over the parts: Neon 21:30 W2)"""
    def __init__(s):
        s.t, s.peak, s.res = {}, {}, {}

    def run(s, name, fn):
        if CUDA:
            torch.cuda.reset_peak_memory_stats()
        sync(); t0 = time.time(); out = fn(); sync()
        s.t[name] = s.t.get(name, 0.0) + time.time() - t0
        if CUDA:
            s.peak[name] = max(s.peak.get(name, 0.0), torch.cuda.max_memory_allocated() / 1e9)
            s.res[name] = max(s.res.get(name, 0.0), torch.cuda.max_memory_reserved() / 1e9)
        return out


def overall_peak(peaks):
    """the true cycle peak: the max over ALL parts' peaks (never only the backward parts)"""
    return max(peaks.values(), default=0.0)


def mode_summary(rows, critic_steps):
    """mode-level gradient verdict: every row isolated AND the nonzero-gradient check exercised (a rep >= 1 after a critic step)"""
    nz_checked = any(x["gradient_isolation"].get("student_grads_nonzero") is True for x in rows)
    ok = bool(rows) and all(x["gradient_isolation"]["ok"] for x in rows) and nz_checked
    note = None if nz_checked else ("nonzero student gradients NOT exercised: needs >= 2 reps (warm + reps) and >= 1 critic step"
                                    if (len(rows) < 2 or critic_steps < 1) else "student gradients were zero on a rep after a critic step")
    return ok, nz_checked, note


def run_mode(mode, student, geom, gb, lead_in, reps, warm):
    """one layout of one configuration; try / finally: the causal wrapper is uninstalled, the trainable tensors restored and their
    grads dropped even if this layout dies (Neon 21:30: an OOM in 'shared' must not leave causal processors for 'separate')"""
    holder = {"cw": WK.CausalWan(student)}
    snap = {n: q.detach().clone() for n, q in student.named_parameters() if q.requires_grad}
    try:
        return _run_mode(mode, student, geom, gb, lead_in, reps, warm, holder)
    finally:
        holder["cw"].uninstall()
        holder["cw"].reset()
        with torch.no_grad():
            for n, q in student.named_parameters():
                if n in snap:
                    q.copy_(snap[n])
                q.grad = None
        snap = holder = None


def _run_mode(mode, student, geom, gb, lead_in, reps, warm, holder):
    HH, WW, S, V, P, D = geom
    B, PL = a.micro, a.planes
    ACC = gb // a.micro
    names = [n for n, q in student.named_parameters() if q.requires_grad]
    S_TR = [q for n, q in student.named_parameters() if q.requires_grad]
    s_opt = torch.optim.AdamW(S_TR, lr=1e-5)
    if mode == "shared":  # one trunk; per-role trainable tensors, substituted with functional_call
        real_p = {n: q.detach().clone() for n, q in student.named_parameters() if q.requires_grad}
        fake_p = {n: torch.nn.Parameter(q.detach().clone()) for n, q in student.named_parameters() if q.requires_grad}
        f_opt = torch.optim.AdamW(list(fake_p.values()), lr=1e-5)
        cw0 = holder["cw"]

        def real_fwd(*args):
            with cw0.bidirectional():
                return torch.func.functional_call(student, real_p, args)

        def fake_fwd(*args):
            with cw0.bidirectional():
                return torch.func.functional_call(student, fake_p, args)
    else:  # separate full copies (copied with the stock processors, before the causal wrapper is installed below)
        holder["cw"].uninstall()
        real_m = copy.deepcopy(student).requires_grad_(False)
        fake_m = copy.deepcopy(student)
        for (n, q), (_, q0) in zip(fake_m.named_parameters(), student.named_parameters()):
            q.requires_grad_(q0.requires_grad)
        f_opt = torch.optim.AdamW([q for q in fake_m.parameters() if q.requires_grad], lr=1e-5)
        holder["cw"] = WK.CausalWan(student)
        real_fwd, fake_fwd = real_m, fake_m
    cw = holder["cw"]

    LEAD = lead_in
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
    for r in range(warm + reps):
        g = torch.Generator().manual_seed(a.seed * 1000 + r)
        P_ = Parts(); t_all = time.time()
        # ---------------------------------------------------------------- generator update (accumulated to the global batch)
        s_opt.zero_grad(set_to_none=True); f_opt.zero_grad(set_to_none=True)  # isolation is checked from a clean start
        for _ in range(ACC):
            inp = inputs(g)
            x0w = P_.run("student_rollout_grad", lambda: rollout(inp, g, True))
            fk = FAULT.get(f"{config_name(gb, lead_in, ROLE_OF[0])}/{mode}")
            if fk:  # rehearsal / tests only (--fault_inject): raised while the causal processors are in use
                raise (torch.cuda.OutOfMemoryError if fk == "oom" else RuntimeError)(f"injected {fk} (--fault_inject)")
            xt, tt, _eps = renoise(x0w.detach(), g)
            with torch.no_grad():
                rv = P_.run("real_score_fwd", lambda: sum(bidir(real_fwd, xt, tt, scored(inp), uncond=(i == 1)) for i in range(a.real_passes)))
                fv = P_.run("fake_score_fwd_nograd", lambda: bidir(fake_fwd, xt, tt, scored(inp)))
            direction = (fv - rv).detach()
            # PLACEHOLDER (no S2 loss chosen): a scalar shaped like a score-difference step, only to drive the student backward
            P_.run("student_bwd", lambda x=x0w, d=direction: ((x.float() * d).mean() / ACC).backward())
            x0w = xt = rv = fv = direction = None
        crit_params = list(fake_p.values()) if mode == "shared" else [q for q in fake_m.parameters() if q.requires_grad]
        real_params = list(real_p.values()) if mode == "shared" else list(real_m.parameters())
        # Neon 21:30 M1b: at rep 0 the critic equals the real score, so the direction is exactly zero; from rep 1 on (the critic has
        # taken >= 1 AdamW step on fp32 trainables) the student gradients must be NONZERO, not only present
        nz = (any(q.grad is not None and bool(q.grad.abs().sum() > 0) for q in S_TR) if (r >= 1 and a.critic_steps >= 1) else None)
        iso = {"generator_step_left_critic_grads_empty": all(q.grad is None for q in crit_params),
               "student_grads_reached": any(q.grad is not None for q in S_TR),
               "student_grads_nonzero": nz}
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
            P_.run("critic_opt", lambda: f_opt.step())
        iso.update(critic_step_left_student_grads_empty=all(q.grad is None for q in S_TR),
                   critic_got_grads=any(q.grad is not None and q.grad.abs().sum() > 0 for q in crit_params),
                   real_score_never_has_grads=all(q.grad is None and not q.requires_grad for q in real_params))
        iso["ok"] = all(v for v in iso.values() if v is not None)
        row = {"rep": r, "cycle_s": round(time.time() - t_all, 3), "parts_s": {k: round(v, 3) for k, v in P_.t.items()},
               "peak_gb": {k: round(v, 2) for k, v in P_.peak.items()}, "reserved_gb": {k: round(v, 2) for k, v in P_.res.items()},
               "overall_peak_gb": round(overall_peak(P_.peak), 2) if CUDA else None,
               "overall_reserved_gb": round(overall_peak(P_.res), 2) if CUDA else None,
               "warm": r < warm, "appends_last_window": cw.appends()[0], "gradient_isolation": iso}
        rows.append(row); print(f"S2_CYCLE {mode} b{gb} lead{lead_in} rep {r}", row, flush=True)
    timed = [x for x in rows if not x["warm"]] or rows
    mean = {"cycle_s": round(sum(x["cycle_s"] for x in timed) / len(timed), 3),
            "parts_s": {k: round(sum(x["parts_s"].get(k, 0.0) for x in timed) / len(timed), 3) for k in timed[0]["parts_s"]}}
    iso_ok, nz_checked, note = mode_summary(rows, a.critic_steps)
    return {"mode": mode, "per_generator_update": mean, "peak_gb": timed[-1]["peak_gb"], "reserved_gb": timed[-1]["reserved_gb"],
            "overall_peak_gb": max((x["overall_peak_gb"] or 0) for x in rows) if CUDA else None,
            "overall_reserved_gb": max((x["overall_reserved_gb"] or 0) for x in rows) if CUDA else None,
            "rows": rows, "trainable_params_M": round(sum(q.numel() for q in S_TR) / 1e6, 3), "trainable_tensors": len(names),
            "gradient_isolation_ok": iso_ok, "student_grads_nonzero_checked": nz_checked, "gradient_note": note}


ROLE_OF = [None]   # the roles string of the configuration being run (names the --fault_inject target)


def processors_stock(student):
    """True when no causal processor is left installed on the student's transformer"""
    tf = student.tf if hasattr(student, "tf") else student
    return all(not isinstance(blk.attn1.processor, WK.CausalSelfAttnProcessor) for blk in tf.blocks)


def run_layout(mode, student, geom, gb, lead_in):
    """-> layout record; OOM is a result (recorded, not fatal), any other exception an error (recorded, exit 4); never raises
    except on a stop signal"""
    t0 = time.time()
    try:
        rec = run_mode(mode, student, geom, gb, lead_in, a.reps, a.warm)
    except torch.cuda.OutOfMemoryError as e:  # e.g. three full copies do not fit: recorded, not fatal
        rec = {"mode": mode, "oom": str(e)[:300]}
    except _Stop:
        raise
    except Exception as e:  # noqa: BLE001  (a crash in one layout must not stop the next; it fails the job at the end)
        rec = {"mode": mode, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    rec["processors_restored"] = processors_stock(student)   # the try / finally left the stock attention for the next layout
    if not rec["processors_restored"]:
        rec["error"] = (rec.get("error") or "") + " | causal processors left installed after the layout"
    rec["wall_s"] = round(time.time() - t0, 1)
    rec["setup_s"] = round(rec["wall_s"] - sum(x["cycle_s"] for x in rec.get("rows", [])), 1)
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()
    return rec


def layout_failed(v):
    """a layout that errored, or ran with gradients not isolated (OOM is a result, not a failure)"""
    return "error" in v or ("oom" not in v and not v.get("gradient_isolation_ok"))


def dump(out, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def _on_signal(signum, _frame):
    raise _Stop(signal.Signals(signum).name)


def main():
    for s_ in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s_, _on_signal)
    LEDGER.start()
    out = None
    try:
        t_b = time.time()
        student, geom, CK_SHA = build_student()
        student.train()
        build_s = time.time() - t_b
        out = {"device": torch.cuda.get_device_name() if CUDA else dev, "ckpt": a.ckpt or "tiny", "ckpt_sha16": CK_SHA, "planes": a.planes,
               "micro": a.micro, "substeps": SUB, "t_commit": a.t_commit,
               "stop_at_exit": bool(a.stop_at_exit), "shared_exit": bool(a.shared_exit), "wan": a.wan or None,
               "guidance": 1.0 if a.real_passes == 1 else "cond + uncond", "inputs": "hybrid (guide + tokens); guide-only not timed (cheaper)",
               "critic_steps": a.critic_steps, "critic_fresh": bool(a.critic_fresh), "real_passes": a.real_passes, "reps": a.reps, "warm": a.warm,
               "window": WK.WINDOW, "dtype": a.dtype, "plane_tokens": (geom[0] // 2) * (geom[1] // 2),
               "load": {"import_s": round(_T_IMPORTED - _T_PROC0, 1), "build_s": round(build_s, 1)},
               "config_order": [config_name(*c) for c in CONFIGS], "fault_inject": a.fault_inject or None, "configs": [], "complete": False, "stopped": None,
               "code_sha": {"wan_causal": sha("mrv/wan_causal.py"), "timing": sha(__file__)},
               "note": "PLACEHOLDER losses only (no S2 loss, warm start or critic detail chosen): cost / memory of the full cycle"}
        dump(out, a.out)   # the load measurement survives even a kill inside the first layout
        single = not a.configs
        for gb, li, roles in CONFIGS:
            c = {"name": config_name(gb, li, roles), "global_batch": gb, "lead_in": li, "roles": roles, "accumulation": gb // a.micro, "modes": {}}
            out["configs"].append(c)
            if single:  # backward-compatible top-level fields (one configuration)
                out.update(global_batch=gb, lead_in=li, accumulation=gb // a.micro, modes=c["modes"])
            ROLE_OF[0] = roles
            for mode in layouts_of(roles):
                print(f"== {time.strftime('%H:%M:%S', time.gmtime())} config {c['name']} layout {mode}", flush=True)
                c["modes"][mode] = run_layout(mode, student, geom, gb, li)
                dump(out, a.out)   # after EVERY layout: a time-limit kill keeps the finished results
        out["complete"] = True
        out["failed_layouts"] = [f"{c['name']}/{m}" for c in out["configs"] for m, v in c["modes"].items() if layout_failed(v)]
        dump(out, a.out)
        print("WAN_S2_TIMING", json.dumps({c["name"]: {m: {"cycle_s": v.get("per_generator_update", {}).get("cycle_s"), "overall_peak_gb": v.get("overall_peak_gb"),
                                                            "overall_reserved_gb": v.get("overall_reserved_gb"), "gradient_isolation_ok": v.get("gradient_isolation_ok"),
                                                            "oom": "oom" in v, "error": v.get("error")} for m, v in c["modes"].items()} for c in out["configs"]}), flush=True)
        LEDGER.stop("end")
        if out["failed_layouts"]:
            print(f"WAN_S2_TIMING FAILED layouts (error or gradients not isolated / nonzero check not passed): {out['failed_layouts']}", flush=True)
            return 4
        return 0
    except _Stop as e:
        if out is not None:
            out["stopped"] = f"signal {e} (time limit / cancel): the configurations listed are the finished ones"
            dump(out, a.out)
        print(f"WAN_S2_TIMING STOPPED by {e}; finished layouts kept in {a.out}", flush=True)
        LEDGER.stop("failed")
        return 143
    except BaseException:
        LEDGER.stop("failed")  # Neon 15:30 P1: never leave an unclosed beat
        raise


if __name__ == "__main__":
    sys.exit(main())
