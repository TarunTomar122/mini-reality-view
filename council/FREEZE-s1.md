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

## Pinned 2026-11-29 02:22 UTC: S1 gate set (minus the adjudicator) + S2 timing set
On the guard stand-in's verdict (claude-opus-5-5: council/review-20261128-2330-guard.md, review-20261129-0030-guard.md, review-20261129-0130-guard.md) and Fable 00:30 / 01:30 (pin c0e16da). Re-present to Neon when its quota returns. Rehearsal records ok on these shas: replay runs/dryrun/185495f0….json (3758128), control runs/dryrun/adcf36f7….json (3758129), S2 runs/dryrun/fc8ede72….json (3758130); CPU test record runs/tests/ce178de8….json (3758127). NOT pinned: scripts/wan_resume_adjudicate2.py (Astra checks it herself, incl. --scope job1). council/S1-caps.md is not created (Astra signs it; its pin line is what gives it authority). Revoking a pin = deleting its line.
```
1295d1127976b61884a85847ca004d23dc383683484397056993d6e1df04c4ee  scripts/wan_det_compare.py
185495f035576301404b0b3612c24e49969baa9ae76af52999c670b25872c847  slurm/wan_det_resume.sh
3e8852902bb1783e1382bfc93b8d7e04f7d42105ae51d8b4781e7aa95dccfa95  mrv/wan_causal.py
4b5463622bac678da89dca511af2d0b9d5309c883e15c063c8307617fbe3da8f  scripts/wan_resume_reuse_check.py
4e5f43803b301f91244f3a141019cbe573372ab437968524676120763be40cf6  mrv/wan_s2data.py
5578a820968dce5ac3e074b4b6fc5ccf51442091ad7789ded50a3687c7a768da  scripts/wan_replay_forecast.py
5a160b3c77a954e1ed4e7f34f7ebefc28b692fdd22a8ea5660aa05685f5dbc48  scripts/wan_det_smoke_model.py
5f4ff64e391ec191a15cfb1bb7f5b3fd3df8077be9fe2a627f83fe09d69e472f  scripts/wan_restore_check2.py
62f017f0465e0f405c91dc24443a92c36f9f83162ea991820bc940225b820f58  scripts/wan_s2_wall_forecast.py
63f8849a11969ddbfefc26319dc1795cdbea4b6a4a4308a322d7294f3814a0c9  scripts/wan_tests.py
8536a20f2bcaac83f7ce04b4be66a15b0ebedcb0cbf74fb3149a999ed6cd66a5  scripts/wan_test_record.py
8872809862bd95b3e86f61f154059918eb60fbb0b66613648f40721149624df5  slurm/wan_cpu_tests.sh
90fc8ecf477091f67b0074e3192be087d93f86e4b4c3080062ae0c467ce9fd4b  scripts/wan_s2_step_timing.py
99157c9b8089176153ad44042e01d73b88c261e4824a5fbbb4590ecfae9bda94  scripts/wan_resume_control_verdict2.py
a0c2a205a20c906ed8cb64a9deca1cf28dc2602510c0ef56c3f815250b7ec5d1  scripts/wan_det_dryrun.py
a124869c1589dd9465f603c429fef5103fc2b87d3e1db38ecc2adcef3add8ce3  scripts/wan_det_launch.py
a84e2de81a344d5eabc05c0dead0f1372da366e55ff2f564a540ce688eb35556  slurm/wan_s1_submit.sh
a9dee87f3b24502fee6207c4b70e686188372ba0f9def8f81fad25c8009f1bad  scripts/wan_s2_forecast.py
0f09d8752dec76e5acc2ecca92b07d28c67b4d3728745e7e8659e965103c414e  scripts/wan_s1_guards.py
adcf36f748e63469abe562f1fdb7bfc60f5f0c52b2129d974a398d847a61d553  slurm/wan_resume_control.sh
b217523c5dea3a853725f2cdb52d7012b20c09f68ec8985ca13ff62fa91a9325  scripts/wan_resume_dryrun.py
b67a58e2f9dc12549e2be47f2763b5f1cdf244282f60ab8bd844c0729c86816d  scripts/wan_fork_copy.py
b8ea5c48f8191e90a8aca3349b128ea1c22992ebe95acc6775b4ad5b3ef36a02  scripts/wan_fork_forecast.py
bf4beb3307447adab32298fc997f327e79c13108bf7912687d3323462c2138ba  scripts/wan_s2_dryrun.py
dddea126b07a6f2e19fd48299c9c87a9b1ea341c64a82cdd1fb0a034862cb6a3  mrv/wan_scratch.py
e162ec880ef26b7d63fe6ddd364b67557e1c3ed94370ea475b40ece689330dfd  mrv/wan_hw.py
eb7fa2388f21367b2d5ee2776f81c8c1d4f8c7d82550de4ffcfb9ddcec8892d4  mrv/wan_dmd.py
fc8ede72b62113f0003c756dbd9ae4a5e27a6b41d834ecbe851dcbef839ef47e  slurm/wan_s2_timing.sh
```

## Owner sign-off 2026-11-29 05:46 UTC (relayed from the owner, overriding the council process): caps 8.2 / 1.9, option B
scripts/wan_s1_guards.py re-pinned above (now also accepts 'SIGNED: owner <date>'; the old ad5ca4f5 line deleted = revoked).
```
ab4d02811af250a959cde5b90552d3dad714960fa2b9ec0dcfedaa9292adf96e  scripts/wan_tests_r2.py
630393bd26266d69cd97458d6117d0ccbeb090a4054750b991bbbef9c9a92594  council/S1-caps.md
```
