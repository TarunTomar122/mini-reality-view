# S1 resume control verification — Neon (GUARD, commit 79a6885)
1. Frozen files: all 15 council/FREEZE-s1.md hashes match locally & on cluster (0 diffs); trainer & wan_resume_check.py used unchanged; EVIDENCE_FILES untouched.
2. Recipe & --save_at: A1/A2 run exact frozen resume_test recipe + --save_at 8,16 (F1..F4: --save_at 16 --resume); save_at is outside RECIPE and GATE_RECIPE_KEYS (gate_key 6a01139c7338c56b; passes trainer:475-486).
3. Restore check R: wan_restore_check.py builds model+AdamW as trainer:423-448, runs trainer:487,492 verbatim, checks step==8 & bitwise by name (643 fp32 weights, saved name order guarding to_k/to_q swaps, Adam exp_avg/exp_avg_sq/step, param_groups, 4 RNG states); failure exits 5 before forks. update9 checks F1..F4 batch_sha & lr vs each other, resB_3757188 (a2b76c77d5, 1.8e-6) and warm-up formula (note: slurm exits 0 even if update9 fails, benign since update9.json ok=false forces FAIL_RESTORE in verdict.py).
4. Fork copies: A1/A2 ckpt_8.pt hashed to step8.sha256; each F1..F4 resumes a fresh copy of A1/ckpt_8.pt verified == S8 (else exit 6).
5. Gate writes: zero --gates/gate_append outside verdict.py's single all-pass frozen-checker call (A1 vs F1); no adjudicated PASS anywhere.
6. Verdict table: matches s1-resume-r1-sign-astra.md — FAIL_RESTORE (restore/update9/structural/<4 forks/nonfinite), PASS only via frozen checker on 4/4 pass, else frozen FAIL stands with DIAGNOSE iff A1 is strict unique max of unrounded 4-pair mean d(i,j), ties/others -> INCONCLUSIVE; all 4 fork JSONs preserved; slurm & verdict refuse (exit 2) unless all 4 hashes are pinned.
7. Uncapped counts: family_counts checks all 643 tensors/family (weights/exp_avg/exp_avg_sq; real ckpt min numel=384 matching checker's >1 filter) with frozen tol 1e-3*max|a|+1e-6, no 20-row cap.
8. Allocation & tests: mem need --no_dev=170G (+ memcheck exit 9), MICRO=1 GRAD_CKPT=0 matches timing_3757153 (retime_pass=True), single /dev/shm stage-in reused w/ re-hash + EXIT cleanup, one outer heartbeat (alloc_resume_control, WAN_LEDGER_OUTER=1) before wan_tests.py; 8x569M ckpts fit 32G CPU verdict. Local & cluster (torch) wan_tests.py: WAN_TESTS FAILS=0.
Pin in council/FREEZE-s1.md (identical local & cluster):
  0d1961ffd37c0a36b3dfe07fb3bad8325da67b7a8cfd16e17a6749c85f586753  mrv/wan_resume_ctl.py
  7d94dd7fe85fda204c0aeab3065ad791df870a56c8201e5db0ab74f79b80f0c6  scripts/wan_restore_check.py
  8b40a20895c313eea4f5c69d19b4d340d17fdad207f51b96e7ccbcdc32540eca  scripts/wan_resume_summary.py
  926a0672afd2939c6ff6253f49de58110945d8f58a1c0edb59ec11dcdae9746f  scripts/wan_resume_control_verdict.py
VERIFIED: yes
