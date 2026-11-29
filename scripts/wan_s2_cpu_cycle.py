"""S2 CPU cycle (Astra 17:30, council/review-20261128-1730-astra.md line 15: "First require a Neon-verified CPU cycle with real data,
losses and role isolation."). NEW file. No GPU, no ledger, no Wan weights.

Model: a TINY random-init diffusers WanTransformer3DModel (2 layers, width 24; the same class as Wan 1.3B) with a peft LoRA on the
S1 targets (mrv.wan_cond.LORA_TARGET_REGEX), wrapped by mrv.wan_cond.WanCond (guide channels + raw-view token cross-attention with
the REAL token width 384 and 6 views) and by mrv.wan_causal.CausalWan (block = one latent plane, 4-plane cache). The S1-trained
tensors (LoRA, guide conv, gates, projector) are randomised (seeded) to stand in for a trained S1 checkpoint, so the conditioning
is live (checked: the output moves when the real guide / tokens are removed).
Data: --data real = real S1 training windows (mrv.wan_s2data: train drives, every opened file hashed against the read-only
manifest, mid-stream windows of lead_in + planes latents, hybrid inputs), cropped to fit (latent window 8 x 16, a strided subset
of the 777 token patches); --data standin = fake drives written in the real file format to a temp folder and read by the SAME
loader (local logic test only: NOT evidence for Astra's condition).
Cycle (the code the billed timing runs: mrv.wan_dmd rollout / generator_loss / critic_loss / build_roles), per layout (shared and
separate, all three roles resident), own-history lead-in >= 1, 4 substeps, ONE exit per window shared by its planes, stop at the
exit, clean commit, guidance 1.0, then for cycle c in 0, 1:  1 generator update (DMD) -> 5 critic updates (each on a FRESH no-grad
rollout, flow matching). At cycle 0 the critic equals the real score, so the DMD direction is exactly zero (checked: a wiring
check); the nonzero student-gradient check is read at cycle 1 (after 5 critic AdamW steps). Asserted per layout:
  losses finite (every DMD and critic loss);
  after each generator step: student gradients present (cycle 1: NONZERO), critic gradients empty, real score gradients empty;
  after each critic update: critic gradients NONZERO, student gradients empty, real score gradients empty;
  critic parameters changed over the critic phase; real score parameters (incl. the frozen trunk) bit-identical from start to
  end; the student changed after the cycle-1 generator step; one append per plane per window (lead_in + planes);
  the causal processors restored after the layout.
Writes --out (JSON: every check, losses, data provenance with the file hashes, code sha256 of every file involved) and prints ONE
line "CPU_CYCLE PASS" or "CPU_CYCLE FAIL <failed checks>"; exit 0 / 1 (2 = could not run).
  python scripts/wan_s2_cpu_cycle.py --data standin --out /tmp/s2cycle.json                    # local logic test
  python scripts/wan_s2_cpu_cycle.py --smoke --out /tmp/s2smoke.json                           # S2 TRAINER smoke (smoke())
  sbatch --cpus-per-task=4 --mem=24G -J wan-s2cpu -o logs2/%x-%j.out slurm/wan_s2_cpu_cycle.sh   # real data, cluster CPU job
"""
import argparse, hashlib, json, math, os, platform, random, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

CODE = ("scripts/wan_s2_cpu_cycle.py", "mrv/wan_dmd.py", "mrv/wan_s2data.py", "mrv/wan_causal.py", "mrv/wan_cond.py", "mrv/wan_plan.py",
        "mrv/wan_stage.py", "scripts/wan_s2_step_timing.py", "slurm/wan_s2_cpu_cycle.sh")


def sha16(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.exists(p) else None


def build_tiny(seed, tok_slots=1, rank=4):
    """tiny WanCond: same classes and wrapping as WC.build (LoRA on the 10 S1 targets, extended patch conv, DualCrossAttn), real
    token width / views; the S1-trained tensors randomised (stand-in for a trained checkpoint), trainable in fp32"""
    from diffusers import WanTransformer3DModel
    from peft import LoraConfig
    from mrv import wan_cond as WC
    torch.manual_seed(seed)
    tf = WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
                               text_dim=WC.TEXT_DIM, freq_dim=32, ffn_dim=48, num_layers=2, cross_attn_norm=True,
                               qk_norm="rms_norm_across_heads", rope_max_seq_len=64)
    tf.requires_grad_(False)
    tf.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights=True, target_modules=WC.LORA_TARGET_REGEX))
    m = WC.WanCond(tf, tok_ticks={1: "last", 2: "ends", 4: "all"}[tok_slots], use_tokens=True, prompt=None)
    m.proj = WC.TokenProjector(tok_slots, d_tok=WC.TOK_DIM, d=16, d_out=WC.TEXT_DIM, n_views=WC.N_VIEWS)
    g = torch.Generator().manual_seed(seed + 1)
    for n, p in m.named_parameters():
        new = ("lora_" in n) or n.startswith("proj.") or ".patch_embedding.extra." in n or n.endswith(".attn2.gate")
        p.requires_grad_(new)
        if new:
            p.data = p.data.float()
            if "lora_B" in n or ".patch_embedding.extra." in n or n.endswith(".attn2.gate"):  # zero-init in S1: make them live
                p.data = 0.05 * torch.randn(p.shape, generator=g)
    n_lora = sum(1 for n, _ in m.named_parameters() if "lora_A" in n)
    return m, n_lora


def grads(params):
    """(any present, any nonzero, all empty)"""
    pres = [q.grad is not None for q in params]
    nz = any(q.grad is not None and bool(q.grad.abs().sum() > 0) for q in params)
    return any(pres), nz, not any(pres)


def run_layout(layout, student, pool, spec, a, WK, DMD, log):
    holder = {"cw": WK.CausalWan(student)}
    snap = {n: q.detach().clone() for n, q in student.named_parameters() if q.requires_grad}
    rec = {"layout": layout, "checks": {}, "losses": {"dmd": [], "critic": []}, "cycles": []}
    ck = rec["checks"]

    def put(name, ok):
        ck[name] = bool(ck.get(name, True) and ok)
    try:
        R = DMD.build_roles(student, holder, layout, WK)
        cw = holder["cw"]
        S_TR = [q for _, q in student.named_parameters() if q.requires_grad]
        s_opt = torch.optim.AdamW(S_TR, lr=a.lr)
        f_opt = torch.optim.AdamW(R["critic_params"], lr=a.lr_critic)
        real_sha0 = DMD.tensors_sha(R["real_named"])
        rng = random.Random(a.seed)
        dev = "cpu"
        # conditioning is live: the real guide / tokens change the real score's output (a dead input path would make "real data" moot)
        g0 = torch.Generator().manual_seed(a.seed + 7)
        inp0, _ = pool.batch(1, g0, dev)
        x0 = torch.randn(1, 16, spec.planes, *inp0[0].shape[3:], generator=g0)
        sg = torch.full((1,), 0.6)
        with torch.no_grad():
            v_full = DMD.score_v(R["real_fwd"], x0, sg, DMD.scored(inp0, spec.lead_in), spec)
            v_none = DMD.score_v(R["real_fwd"], x0, sg, DMD.scored(inp0, spec.lead_in), spec, uncond=True)
        rec["conditioning_effect"] = float((v_full - v_none).abs().mean())
        put("real_inputs_reach_the_model", rec["conditioning_effect"] > 1e-6)
        for c in range(2):
            g = torch.Generator().manual_seed(a.seed * 1000 + c)
            cyc = {"cycle": c}
            # ---------------- generator update
            s_opt.zero_grad(set_to_none=True); f_opt.zero_grad(set_to_none=True)
            inp, descs = pool.batch(a.batch, g, dev)
            x = DMD.rollout(cw, inp, spec, g, rng, True, dev)
            put("one_append_per_plane", cw.appends() == [spec.lead_in + spec.planes] * len(cw.appends()))
            put("rollout_has_graph", x.requires_grad)
            loss, st = DMD.generator_loss(x, DMD.scored(inp, spec.lead_in), R["real_fwd"], R["fake_fwd"], spec, g)
            loss.backward()
            rec["losses"]["dmd"].append(st["dmd_loss"]); cyc["generator"] = {**st, "windows": descs}
            put("losses_finite", DMD.finite(st["dmd_loss"]))
            s_pres, s_nz, _ = grads(S_TR)
            _, _, c_empty = grads(R["critic_params"])
            _, _, r_empty = grads(R["real_params"])
            put("gen_step_student_grads_present", s_pres)
            put("gen_step_critic_grads_empty", c_empty)
            put("gen_step_real_grads_empty", r_empty)
            if c == 0:
                put("cycle0_dmd_direction_exactly_zero_(critic_equals_real)", st["dmd_dir_zero"])
            else:
                put("gen_step_student_grads_nonzero", s_nz)
                before = {n: q.detach().clone() for n, q in student.named_parameters() if q.requires_grad}
            cyc["student_grads_nonzero"] = s_nz
            s_opt.step(); s_opt.zero_grad(set_to_none=True)
            if c == 1:
                put("student_changed_by_generator_step", any(not torch.equal(before[n], q) for n, q in student.named_parameters() if q.requires_grad))
            # ---------------- critic updates (fresh rollouts)
            crit0 = [q.detach().clone() for q in R["critic_params"]]
            cyc["critic"] = []
            for k in range(a.critic_steps):
                f_opt.zero_grad(set_to_none=True)
                inp, descs = pool.batch(a.batch, g, dev)
                with torch.no_grad():
                    xg = DMD.rollout(cw, inp, spec, g, rng, False, dev)
                put("critic_rollout_no_graph", not xg.requires_grad)
                lc, stc = DMD.critic_loss(xg, DMD.scored(inp, spec.lead_in), R["fake_fwd"], spec, g)
                lc.backward()
                rec["losses"]["critic"].append(float(lc.detach())); cyc["critic"].append({"loss": float(lc.detach()), **stc, "windows": descs})
                put("losses_finite", DMD.finite(float(lc.detach())))
                _, c_nz, _ = grads(R["critic_params"])
                _, _, s_empty = grads(S_TR)
                _, _, r_empty = grads(R["real_params"])
                put("critic_step_critic_grads_nonzero", c_nz)
                put("critic_step_student_grads_empty", s_empty)
                put("critic_step_real_grads_empty", r_empty)
                f_opt.step()
            put("critic_params_changed", any(not torch.equal(p0, q) for p0, q in zip(crit0, R["critic_params"])))
            rec["cycles"].append(cyc)
        put("real_score_params_unchanged", DMD.tensors_sha(R["real_named"]) == real_sha0)
        put("real_score_never_requires_grad", all(not q.requires_grad for q in R["real_params"]))
        rec["real_sha16"] = real_sha0
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        ck["ran_without_error"] = False
    finally:
        holder["cw"].uninstall(); holder["cw"].reset()
        with torch.no_grad():
            for n, q in student.named_parameters():
                if n in snap:
                    q.copy_(snap[n])
                q.grad = None
    tf = student.tf
    put("causal_processors_restored", all(not isinstance(b.attn1.processor, WK.CausalSelfAttnProcessor) for b in tf.blocks))
    rec["ok"] = all(ck.values())
    log(f"CPU_CYCLE layout {layout}: " + ("ok" if rec["ok"] else "FAILED " + str([k for k, v in ck.items() if not v])))
    return rec


# ------------------------------------------------------------------------------------------------ --smoke: the S2 TRAINER on CPU
def _same(x, y):
    """bitwise equality of nested checkpoint parts (tensors by dtype + bytes, dicts / lists recursively)"""
    if torch.is_tensor(x) or torch.is_tensor(y):
        return torch.is_tensor(x) and torch.is_tensor(y) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
    if isinstance(x, dict) and isinstance(y, dict):
        return set(x) == set(y) and all(_same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(_same(u, v) for u, v in zip(x, y))
    return x == y


SMOKE_PARTS = ("student", "ema", "critic", "opt_warm", "opt_student", "opt_critic", "step", "ema_updates")


def compare_critic_chunks(model, data):
    """Compare one 16-window critic update on the tiny model at fixed draws."""
    from scripts.train_wan_s2 import critic_rollouts
    from mrv import wan_causal as WK, wan_dmd as DMD

    spec = DMD.Spec(lead_in=1, planes=5)
    model.train()
    holder = {"cw": WK.CausalWan(model)}
    roles = DMD.build_roles(model, holder, "shared", WK)
    cw, params = holder["cw"], roles["critic_params"]
    acc = 16

    def run(chunk):
        g, rng = torch.Generator().manual_seed(42), random.Random(42)
        windows, exits, latents = [], [], []

        def draw():
            inp, _key, desc = data.batch(1, g, "cpu", spec.lead_in + spec.planes)
            windows.extend(desc)
            return inp

        for q in params:
            q.grad = None
        t0 = time.perf_counter()
        for inp, x, noise in critic_rollouts(cw, draw, spec, g, rng, "cpu", 1, acc, chunk, exits):
            loss, _ = DMD.critic_loss(x, DMD.scored(inp, spec.lead_in), roles["fake_fwd"], spec, g, noise=noise)
            (loss / acc).backward()
            latents.append(x)
        elapsed = time.perf_counter() - t0
        return windows, exits, torch.cat(latents), [q.grad for q in params], g.get_state(), rng.getstate(), elapsed

    # Warm the model first so neither timing includes its first pass.
    run(1)
    serial, batched = run(1), run(4)
    cw.uninstall()
    atol, rtol = 2e-6, 1e-5
    grad_pairs = [(x, y) for x, y in zip(serial[3], batched[3]) if x is not None and y is not None]
    checks = {
        "critic_chunk_windows_and_rng_match": serial[0] == batched[0] and torch.equal(serial[4], batched[4]) and serial[5] == batched[5],
        "critic_chunk_exits_match": serial[1] == batched[1] and len({tuple(e) for e in serial[1][:4]}) > 1,
        "critic_chunk_latents_match": torch.allclose(serial[2], batched[2], atol=atol, rtol=rtol),
        "critic_chunk_gradients_match": len(grad_pairs) == len(params) and any(x.count_nonzero().item() for x, _ in grad_pairs)
        and all(torch.allclose(x, y, atol=atol, rtol=rtol) for x, y in grad_pairs),
    }
    return {"atol": atol, "rtol": rtol, "batch": acc, "micro": 1, "exits": [e[0] for e in serial[1]],
            "max_latent_abs_diff": (serial[2] - batched[2]).abs().max().item(),
            "max_grad_abs_diff": max((x - y).abs().max().item() for x, y in grad_pairs) if grad_pairs else None,
            "serial_s": serial[-1], "chunk4_s": batched[-1], "checks": checks}


def smoke(a):
    """scripts/train_wan_s2.py end to end on CPU (tiny same-class Wan, stand-in data in the real file format, read through the
    trainer's own hashed loader): 3 warm-start updates + 3 DMD updates (lead-in from DMD update 1, critic 5:1, EMA), then
      (1) a straight run A; (1b) the same run on the staged data path (hash-on-copy stage folder) ends bit-identical to A;
      (2) the same run stopped by SIGUSR1 after update 4 (DMD phase) -> its ckpt.pt equals A's ckpt_4.pt part by part, and the
          --resume continuation ends bit-identical to A in student / EMA / critic / all optimizers / step;
      (3) the same in phase 1 (stop after update 2, resume);
      (4) negative controls: the step-4 checkpoint with ONE part perturbed (student, EMA, critic, student / critic optimizer,
          step; the warm optimizer on the step-2 file) resumes to a final state that differs from A -> the comparison in (2)
          really depends on every restored part;
      (5) NaN injected in update 5 (DMD) and in update 2 (warm start): exit 5, WAN_S2_NONFINITE, no checkpoint written for that
          update (ckpt.pt stays at the last good update);
      (6) roles: after phase 1 the critic still equals the S1 trainables and the student moved; real score unchanged at the end;
          the per-update log carries the loss terms, gradient norms, step time and memory fields.
    Prints SMOKE PASS / SMOKE FAIL <checks>; exit 0 / 1."""
    import shutil, subprocess
    from scripts.train_wan_s2 import load_data, parse
    from mrv import wan_s2data as SD
    torch.set_num_threads(1)
    t0 = time.time()
    td = tempfile.mkdtemp(prefix="s2smoke_")
    roots, lists, man = SD.make_standin(f"{td}/data", n_ticks=64, seed=a.seed)
    m, _ = build_tiny(a.seed, 1, 4)
    s1 = f"{td}/s1_tiny.pt"
    S1W = m.trainable_state()
    torch.save({"trainable": S1W, "step": 1234, "timing": False,
                "cfg": {"tiny": True, "rank": 4, "tok_ticks": "last", "use_tokens": True, "shift": 2.0, "prompt_embed": "", "wan": "tiny",
                        "seed": a.seed, "n_extra": 24}}, s1)
    trainer = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_wan_s2.py")
    base = [sys.executable, trainer, "--tiny", "1", "--device", "cpu", "--threads", "1", "--s1_ckpt", s1, "--manifest", man, "--lists", lists,
            "--cache", roots["cache"], "--tokens", roots["tokens"], "--guides", roots["guides"], "--enc", roots["enc"], "--stage_dir", "none",
            "--crop", "12,24,8,16", "--tok_patches", "48", "--warm_steps", "3", "--steps", "3", "--batch", "2", "--warm_batch", "2", "--micro", "1",
            "--planes", "2", "--lead_max", "2", "--lead_from", "1", "--critic_steps", "5", "--save_every", "1", "--save_at", "1,2,3,4,5,6",
            "--warmup", "2", "--lr", "1e-3", "--lr_critic", "1e-3", "--warm_lr", "1e-3", "--seed", str(a.seed)]
    out = {"what": "S2 trainer CPU smoke (scripts/train_wan_s2.py): tiny Wan, stand-in data, 3 + 3 updates, resume, signal, NaN stop",
           "dir": td, "runs": {}, "checks": {}}
    ck = out["checks"]

    def put(name, ok):
        ck[name] = bool(ck.get(name, True) and ok)

    def run(tag, out_dir, *extra):
        r = subprocess.run(base + ["--out", out_dir] + list(extra), capture_output=True, text=True, timeout=900)
        out["runs"][tag] = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-1500:]}
        print(f"SMOKE run {tag}: rc {r.returncode}", flush=True)
        return r

    def load(p):
        return torch.load(p, map_location="cpu", weights_only=False)

    def parts_equal(x, y):
        return {k: _same(x.get(k), y.get(k)) for k in SMOKE_PARTS}

    try:
        args = parse(base[2:] + ["--out", td])
        data, _, _ = load_data(args, True, "last", lambda _: None)
        out["critic_rollout_chunks"] = compare_critic_chunks(m, data)
        for name, ok in out["critic_rollout_chunks"]["checks"].items():
            put(name, ok)

        A = f"{td}/A"
        r = run("A_straight", A)
        put("A_runs_to_the_end", r.returncode == 0 and "WAN_S2_DONE update 6" in r.stdout)
        put("A_numbered_checkpoints_1_to_6", all(os.path.exists(f"{A}/ckpt_{k}.pt") for k in range(1, 7)))
        rows = [json.loads(l) for l in open(f"{A}/log.jsonl")]
        upd = [x for x in rows if "phase" in x]
        put("log_one_line_per_update", [x["step"] for x in upd] == list(range(6)))
        put("log_warm_fields", all(all(k in x for k in ("warm_loss", "gn_student", "lr", "step_s", "data_s", "peak_alloc_gb")) for x in upd[:3]))
        put("log_dmd_fields", all(all(k in x for k in ("dmd_loss", "critic_loss_mean", "critic_loss_last", "gn_student", "gn_critic_mean",
                                                        "lead_in", "exits", "sigma", "step_s", "data_s", "peak_alloc_gb")) for x in upd[3:]))
        put("losses_finite", all(math.isfinite(x.get("warm_loss", x.get("dmd_loss"))) for x in upd))
        put("real_score_unchanged", rows[-1].get("real_score_unchanged") is True)
        out["lead_in_drawn"] = [x.get("lead_in") for x in upd[3:]]
        c3, c6 = load(f"{A}/ckpt_3.pt"), load(f"{A}/ckpt_6.pt")
        put("critic_equals_S1_after_warm_start", _same(c3["critic"], S1W))
        put("student_moved_in_warm_start", not _same(c3["student"], S1W))
        put("no_EMA_during_warm_start", c3["ema"] is None)
        put("EMA_is_the_scored_weights", c6["ema"] is not None and _same(c6["trainable"], c6["ema"]) and not _same(c6["ema"], c6["student"]))
        put("EMA_updates_3", c6["ema_updates"] == 3)
        put("critic_moved_in_DMD", not _same(c6["critic"], S1W))
        put("ckpt_holds_S1_identity", c6["s1"]["sha256"] == hashlib.sha256(open(s1, "rb").read()).hexdigest() and c6["step"] == 6)

        # (1b) the production data path: stage (hash while copying, mrv.wan_stage) into a stage folder, read from there
        Sd = f"{td}/S"
        r = run("S_staged", Sd, "--stage_dir", f"{td}/mrv_stage_1")
        put("staged_run_ends_and_reports_staging", r.returncode == 0 and "stage-in:" in r.stdout and os.path.exists(f"{td}/mrv_stage_1/STAGED.json"))
        eq = parts_equal(load(f"{Sd}/ckpt.pt"), c6)
        out["S_staged_vs_A"] = eq
        put("staged_data_path_equals_in_place_hashed_path", all(eq.values()))

        # (2) signal stop in the DMD phase, then resume
        B = f"{td}/B"
        r = run("B_signal_after_4", B, "--signal_at", "4")
        put("B_signal_stop_orderly", r.returncode == 0 and "WAN_S2_SIGNAL_STOP SIGUSR1 at update 4" in r.stdout)
        b4 = load(f"{B}/ckpt.pt")
        eq = parts_equal(b4, load(f"{A}/ckpt_4.pt"))
        out["B_stop_vs_A4"] = eq
        put("B_saved_state_equals_A_at_4", all(eq.values()) and b4["step"] == 4)
        put("B_no_checkpoint_past_the_stop", not os.path.exists(f"{B}/ckpt_5.pt"))
        shutil.copy(f"{B}/ckpt.pt", f"{td}/b4.pt")
        r = run("B_resume", B, "--resume")
        put("B_resume_runs_to_the_end", r.returncode == 0 and "RESUMED" in r.stdout and "WAN_S2_DONE update 6" in r.stdout)
        eq = parts_equal(load(f"{B}/ckpt.pt"), c6)
        out["B_final_vs_A"] = eq
        put("resume_restores_student_ema_critic_opts_step (final == straight run)", all(eq.values()))
        r = run("B_resume_without_flag_refused", B)
        put("existing_run_without_resume_refused", r.returncode != 0 and "pass --resume" in (r.stdout + r.stderr))

        # (3) signal stop in phase 1
        Wd = f"{td}/W"
        r = run("W_signal_after_2", Wd, "--signal_at", "2")
        put("W_signal_stop_in_warm_start", r.returncode == 0 and "at update 2" in r.stdout and load(f"{Wd}/ckpt.pt")["step"] == 2)
        shutil.copy(f"{Wd}/ckpt.pt", f"{td}/w2.pt")
        r = run("W_resume", Wd, "--resume")
        eq = parts_equal(load(f"{Wd}/ckpt.pt"), c6)
        out["W_final_vs_A"] = eq
        put("warm_start_resume_equals_straight_run", r.returncode == 0 and all(eq.values()))

        # (4) negative controls: one perturbed part -> the resumed final differs from A
        def first_tensor_bump(dct):
            k0 = sorted(dct)[0]; dct[k0] = dct[k0] + 1e-2

        def opt_bump(sd):
            st = sd["state"][sorted(sd["state"])[0]]   # both moments: with the DMD betas (0.0, 0.999) exp_avg carries nothing over
            st["exp_avg"] = st["exp_avg"] * 1.5 + 1e-3; st["exp_avg_sq"] = st["exp_avg_sq"] * 4.0 + 1e-6
        ctrl = {"student": ("b4", lambda c: first_tensor_bump(c["student"])), "ema": ("b4", lambda c: first_tensor_bump(c["ema"])),
                "critic": ("b4", lambda c: first_tensor_bump(c["critic"])), "opt_student": ("b4", lambda c: opt_bump(c["opt_student"])),
                "opt_critic": ("b4", lambda c: opt_bump(c["opt_critic"])), "step": ("b4", lambda c: c.__setitem__("step", 3)),
                "opt_warm": ("w2", lambda c: opt_bump(c["opt_warm"]))}
        out["controls"] = {}
        for part, (src, fn) in ctrl.items():
            Cd = f"{td}/ctrl_{part}"; os.makedirs(Cd)
            c = load(f"{td}/{src}.pt"); fn(c); torch.save(c, f"{Cd}/ckpt.pt")
            r = run(f"control_{part}", Cd, "--resume")
            eq = parts_equal(load(f"{Cd}/ckpt.pt"), c6)
            out["controls"][part] = {"rc": r.returncode, "parts_equal_to_A": eq}
            put(f"control_perturbed_{part}_changes_the_final_state", r.returncode == 0 and not all(eq.values()))

        # (5) NaN stops
        for tag, idx, last in (("dmd", 4, 4), ("warm", 1, 1)):
            Nd = f"{td}/N_{tag}"
            r = run(f"nan_{tag}", Nd, "--inject_nan", str(idx))
            put(f"nan_in_{tag}_stops_exit5_with_message", r.returncode == 5 and "WAN_S2_NONFINITE" in r.stdout)
            put(f"nan_in_{tag}_no_checkpoint_for_that_update", load(f"{Nd}/ckpt.pt")["step"] == last and not os.path.exists(f"{Nd}/ckpt_{idx + 1}.pt"))
            put(f"nan_in_{tag}_logged", any("nonfinite" in json.loads(l) for l in open(f"{Nd}/log.jsonl")))
        # test hooks refused outside --tiny
        r = subprocess.run([sys.executable, trainer, "--s1_ckpt", s1, "--out", f"{td}/X", "--inject_nan", "1"], capture_output=True, text=True)
        put("test_hooks_refused_without_tiny", r.returncode != 0 and "test hooks" in (r.stdout + r.stderr))
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        ck["ran_without_error"] = False
    out["ok"] = bool(ck) and all(ck.values())
    out["failed_checks"] = [k for k, v in ck.items() if not v]
    out["wall_s"] = round(time.time() - t0, 1)
    out["code_sha16"] = {f: sha16(f) for f in ("scripts/train_wan_s2.py", "scripts/wan_s2_cpu_cycle.py", "mrv/wan_dmd.py", "mrv/wan_causal.py", "mrv/wan_s2data.py")}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
    print(("SMOKE PASS" if out["ok"] else f"SMOKE FAIL {out['failed_checks']}") + f" ({len(ck)} checks, {out['wall_s']} s) -> {a.out}", flush=True)
    if out["ok"]:
        shutil.rmtree(td, ignore_errors=True)
    return 0 if out["ok"] else 1


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="real", choices=["real", "standin"])
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", default="data/wan_manifest_v1.json"); p.add_argument("--lists", default="data/temporal_lists.json")
    p.add_argument("--cache", default="data/wan_cache_v1"); p.add_argument("--tokens", default="data/wan_tok_v1")
    p.add_argument("--guides", default="data/guides_v1"); p.add_argument("--enc", default="data/enc_tpv10")
    p.add_argument("--drives", type=int, default=2, help="train drives read (1-2: the first sorted train drives with a long enough window)")
    p.add_argument("--pool", type=int, default=4, help="real windows pre-assembled")
    p.add_argument("--crop", default="12,24,8,16", help="latent crop y0,x0,h,w of the 32 x 64 latent")
    p.add_argument("--tok_patches", type=int, default=48, help="strided subset of the 777 token patches (CPU size)")
    p.add_argument("--tok_ticks", default="last", choices=["last", "ends", "all"])
    p.add_argument("--planes", type=int, default=2); p.add_argument("--lead_in", type=int, default=1)
    p.add_argument("--substeps", default="1000,857,667,400"); p.add_argument("--t_commit", type=float, default=0.0)
    p.add_argument("--stop_at_exit", type=int, default=1); p.add_argument("--shared_exit", type=int, default=1)
    p.add_argument("--critic_steps", type=int, default=5); p.add_argument("--batch", type=int, default=1)
    p.add_argument("--guidance", type=float, default=1.0); p.add_argument("--real_passes", type=int, default=1, choices=[1, 2])
    p.add_argument("--dmd_tmin", type=float, default=0.02); p.add_argument("--dmd_tmax", type=float, default=0.98)
    p.add_argument("--dmd_shift", type=float, default=2.0, help="default = the S1 teacher's training shift (2.0)")
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--lr_critic", type=float, default=1e-3)
    p.add_argument("--layouts", default="shared,separate"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="CPU smoke of the S2 TRAINER (scripts/train_wan_s2.py), see smoke()")
    a = p.parse_args(argv)
    if a.smoke:
        return smoke(a)
    if a.lead_in < 1:
        raise SystemExit("--lead_in must be >= 1 (Astra: own-history lead-in)")
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    from mrv import wan_causal as WK, wan_dmd as DMD, wan_s2data as SD
    log = lambda m: print(m, flush=True)
    out = {"what": "S2 CPU cycle (Astra 17:30 precondition): tiny Wan, real S1 data, DMD + flow-matching critic, role isolation",
           "data": a.data, "args": vars(a), "host": platform.node(), "torch": torch.__version__, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "code_sha16": {f: sha16(f) for f in CODE}, "evidence": a.data == "real"}
    try:
        import diffusers, peft
        out["diffusers"], out["peft"] = diffusers.__version__, peft.__version__
        n = a.lead_in + a.planes
        crop = tuple(int(x) for x in a.crop.split(",")) if a.crop else None
        td = None
        if a.data == "standin":
            td = tempfile.mkdtemp(prefix="s2standin_")
            roots, lists, man = SD.make_standin(td, n_ticks=4 * n + 12, seed=a.seed)
            pool = SD.real_pool(n, a.tok_ticks, True, a.drives, a.pool, a.seed, roots=roots, lists=lists, manifest=man, crop=crop,
                                tok_patches=a.tok_patches, log=log)
        else:
            pool = SD.real_pool(n, a.tok_ticks, True, a.drives, a.pool, a.seed,
                                roots={"cache": a.cache, "tokens": a.tokens, "guides": a.guides, "enc": a.enc}, lists=a.lists,
                                manifest=a.manifest, crop=crop, tok_patches=a.tok_patches, log=log)
        out["data_info"] = pool.info
        student, n_lora = build_tiny(a.seed, {"last": 1, "ends": 2, "all": 4}[a.tok_ticks])
        student.train()
        out["model"] = {"class": type(student.tf).__name__, "layers": len(student.tf.blocks), "width": student.tf.config.num_attention_heads * student.tf.config.attention_head_dim,
                        "lora_tensors_A": n_lora, "trainable_M": round(sum(q.numel() for q in student.parameters() if q.requires_grad) / 1e6, 4)}
        spec = DMD.Spec([float(x) for x in a.substeps.split(",")], a.t_commit, a.stop_at_exit, a.shared_exit, a.lead_in, a.planes,
                        a.guidance, a.real_passes, a.dmd_tmin, a.dmd_tmax, a.dmd_shift, None, "cpu")
        out["spec"] = spec.record()
        out["layouts"] = {}
        for lay in [x for x in a.layouts.split(",") if x]:
            out["layouts"][lay] = run_layout(lay, student, pool, spec, a, WK, DMD, log)
        failed = [f"{l}:{k}" for l, r in out["layouts"].items() for k, v in r["checks"].items() if not v]
        out["ok"] = bool(out["layouts"]) and not failed
        out["failed_checks"] = failed
    except SystemExit as e:
        out["ok"], out["failed_checks"], out["error"] = False, ["could_not_run"], str(e)
    out["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out + ".tmp", "w"), indent=1); os.replace(a.out + ".tmp", a.out)
    tag = "" if a.data == "real" else f" (data={a.data}: logic test, not evidence)"
    if out.get("error"):
        print(f"CPU_CYCLE FAIL could not run: {out['error']}{tag}", flush=True)
        return 2
    print(("CPU_CYCLE PASS" if out["ok"] else f"CPU_CYCLE FAIL {out['failed_checks']}") + tag + f" -> {a.out}", flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
