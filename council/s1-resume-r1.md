# S1 resume test FAILED (3757188) — council round (brief written 16:31 UTC). Production is blocked in code until a resume PASS exists.
CORRECTION (Fable + Neon, after the brief was sent): the 20 failures are the checker's print cap (failing[:20]) — the true count is larger; not all LoRA-B (blocks.0.attn2.gate fails); Adam first moments DO fail (worst 15.52x) — 'adam_per_param_equal' compares step counts only; grad norms already differ at update 1 before any resume (2.1530 vs 2.1531). Ledger 4.6555 slice-h.
Evidence (logs2/wan-resume-3757188.out, RESUME_CHECK line; runs/wan_gates/gates.jsonl has resume_test FAIL for key 6a01139c7338c56b):
- Leg A (16 straight updates) vs leg B (8 + resume + 8): step [16,16]; batch chain equal; init equal; Adam step counts equal per
  parameter; adam_per_param_equal TRUE (no Adam-moment failures); 20 of 643 WEIGHT tensors exceed the frozen per-tensor tolerance
  (rel 1e-3 + abs 1e-6, scripts/wan_resume_check.py), ALL LoRA-B matrices; worst 18.1x tolerance on blocks.28.attn1.to_k.lora_B, then
  blocks.28.attn1.to_q.lora_B 16.5x, blocks.15.ffn.proj.lora_B 11.3x; e.g. max|diff| 3.57e-6 vs 1.03e-6 (block 0 to_k LoRA-B).
- The same block-28 attn1 to_k / to_q LoRA-B tensors were the only ones differing between micro settings in the re-time's
  matched-update check (3757153). Builder hypothesis (UNVERIFIED): bf16 GPU nondeterminism (e.g. attention / reduction backward order)
  in tensors with tiny gradients, amplified by Adam's normalised steps — not a resume defect. Two uninterrupted runs may differ alike.
- Cost so far: S1 ledger 4.64 slice-h; forecast 21,652 updates had ~8.4k updates of slack over 13,200.
- Train jobs 3757199 / 3757200 cancelled together (Neon rule). Frozen: trainer, resume checker, wan_plan (any edit = new gate key).

## Builder proposal (to be accepted / amended BEFORE any measurement)
1. Determinism control (~0.8 slice-h incl. staging, charged): in ONE job, two uninterrupted 16-update leg-A runs (A1, A2) with the
   identical frozen recipe, compared with the frozen checker (no --gates). Also compare A1 vs the existing leg B.
2. Reading: if A1 vs A2 fail on the same tensor family with worst ratio >= 0.5x of the A vs B worst (18.1x), the resume path is
   not the cause -> a NEW CPU-only adjudicator (pattern of council/FREEZE-s1.md's exit-6 adjudicator: Neon-verified, pinned) appends
   ONE resume_test PASS under the same gate key iff: chain / init / Adam-step equality hold; every tensor's A-vs-B max|diff| <=
   max(frozen tolerance, 2 x its A1-vs-A2 max|diff|); A1 vs A2 shows nondeterminism. If A1 vs A2 is bitwise equal or far below A vs B
   (worst < 0.5x), the resume path is suspect -> no PASS, diagnose.
3. Alternative (NOT proposed): enable deterministic kernels — edits the frozen trainer (new gate key -> re-time + overfit + resume).

## Question (each seat <= 15 lines): accept / amend / replace the proposal (incl. the 0.5x and 2x numbers), say what else could
cause LoRA-B-only drift with equal Adam moments (e.g. RNG / dropout state on resume, data order), and whether production may start on
an adjudicated PASS. Astra -> council/s1-resume-r1-astra.md, Fable -> council/s1-resume-r1-fable.md. Read-only; you may read the
cluster read-only (<= 3 ssh, < /dev/null). End with "PLAN: <ordered list>".
