# S1 freeze (28 Nov 12:02 UTC): ten timing-evidence files, pinned through the 24 h decision and any extension (council/review-20261128-1130-swap-*.md)
Commit 233d5ec; Astra T3c SIGNED timing. Cluster copies identical and chmod a-w. Any edit voids the re-time (retime_gate) and needs council.
```
57bbdd24996a5b3a53b37de07da141868ba4157c80dcf072cb6b80a3281310f5  mrv/wan_cond.py
058c2b82784f24d7f72f557a1d72f21261c4481edefda26ee0abad72348e5fba  mrv/wan_plan.py
a453207e78c06632b2ec05284b0d471828b143bdb3816ffd354f68233ce2200f  mrv/wan_stage.py
02ff5bc41985999f6193025fcaba30e45b2b8be4d9d7bc4001c04d7b95f7a9b9  mrv/guide.py
ca845bef1b7e8e439bc6ce6905b674c6255202db0d70fc6bc31e0a0245ae52e0  slurm/wan_teacher.sh
552056e726bfc1700770f6d3a6cf0cbf24be8524d55ce426081366ce4867d27f  scripts/train_wan_teacher.py
162da69aa46f8ae67aed93e8a1845ae132fe4f8ef535a16e5a3419b9556e212b  scripts/wan_forecast.py
08f81f150d109dff59e223abb513c0fd3a3169638e21d9a27cce8f4236b4f929  scripts/wan_panel.py
aad231a331559902d9bba9b576eccfd32c0ef2b3d406753bffafff3a5f9fd138  scripts/wan_rollout.py
8cb72b5bef4c369db145ad9e35193ad374cf9177b2b212ca839506c5fc3bc57d  scripts/wan_token_check.py
```

## Scorer files (12:37 UTC): bound by the 2080 Ti parity record (runs/wroll/score_parity_2080.json), now also read-only on both sides (Neon 12:30)
```
a99309e3d39ae08f9bc8d567a3c318974f9b4bfd14638e2ccfeea52b714a6d7f  scripts/score_rgb.py
5c9186c0e54ea32b1da7f84307099a790dd4bb90f52e4f0797b9390a1281cd60  scripts/wan_score.py
1f69ffa69cbcaa4752e0506223515469043fd9a543eda68037c59384cbeb39a4  scripts/temporal_metrics.py
```

## Exit-6 adjudicator (13:52 UTC): signed by Astra (council/review-20261128-1330-swap2-astra.md) before the result; verified by Neon (council/adjudicator-verify-neon.md, adjudicator-verify2-neon.md: VERIFIED yes); pinned here before any use; read-only on both sides
```
fa6af9ae37619e796916cf641dcc4fda86675729aaed39a410024629cbe07fde  scripts/wan_gate_adjudicate.py
```

## Resume-test checker (14:35 UTC; Neon 14:30): used by MODE=resume_test, now frozen and read-only on both sides
```
4126c768e8b02909071aaa2c9fcf930a8c7700637b6115c54ce6cac258b7c2f4  scripts/wan_resume_check.py
```

## Resume control (17:03 UTC): signed design council/s1-resume-r1-swap-{astra,fable}.md + council/s1-resume-r1-sign-astra.md (no adjudicated PASS); verified by Neon (council/resume-control-verify-neon.md: VERIFIED yes); pinned before the job; read-only on both sides
```
0d1961ffd37c0a36b3dfe07fb3bad8325da67b7a8cfd16e17a6749c85f586753  mrv/wan_resume_ctl.py
7d94dd7fe85fda204c0aeab3065ad791df870a56c8201e5db0ab74f79b80f0c6  scripts/wan_restore_check.py
8b40a20895c313eea4f5c69d19b4d340d17fdad207f51b96e7ccbcdc32540eca  scripts/wan_resume_summary.py
926a0672afd2939c6ff6253f49de58110945d8f58a1c0edb59ec11dcdae9746f  scripts/wan_resume_control_verdict.py
```
