# Train VACE with a chase-view control video (a)

On 0468 at tick 30 the six-view model draws the ego car but misses both nearby silver cars visible in the source and key. The native VAE round trip retained them. Camera tokens carry ray direction and origin, but a ray gives no surface depth. With a blank chase-grid control, attention must learn depth, visibility and destination pixel from the chase-image loss. A z-buffered guide supplies that correspondence before generation. [Project evidence](../PROGRESS.md) · [Six-view design](vace-sixview-input.md) · [DrivingForward](https://arxiv.org/abs/2409.12753)

The conditioning path is my leading hypothesis. Eight scenes and 88 overlapping windows also limit the layouts seen. Zero F1 at 100, 500 and 3,000 updates on two clips weakens the case for extra repeats alone. A@20k uses a different backbone and training regime, so its 0.442 cannot isolate the cause. [Matched scores](../PROGRESS.md)

**Expected gain in real-camera traffic placement, ranked**

1. **(a) Aligned RGB + coverage → game key.** Gives VACE a location for each observed surface and keeps the existing token fit as a matched comparison. [VACE](https://arxiv.org/abs/2503.07598)
2. **(d) Pair the actual DrivingForward controls from train-split real cameras with their synchronized game keys.** This directly trains on depth errors, opacity holes and real textures. Compare with (a) on the same drives to measure the sim-to-real penalty. [DrivingForward](https://arxiv.org/abs/2409.12753)
3. **(c) Masked hole-fill.** Worth measuring separately for uncovered cars. Difix finished at 0.211 versus 0.210 raw across five drives, although 0285 rose from 0.332 to 0.359. Masked inpainting is a separate test; plausible pavement alone earns no placement credit. [Matched repair scores](../PROGRESS.md)
4. **(b) Token scaling.** Prioritize additional independent scenes at fixed updates, then test additional updates at fixed scenes. This separates data diversity from optimization length.

**Recipe for (a)**

- Replay the same eight training scenes and 88 windows of 17 frames. Export synchronized metric depth from each source camera. Unproject its RGB pixels with the calibrated rig, then z-buffer all six into the exact 512×288 key camera. Set coverage C=1 at valid hits. Use the chase key only as the full-frame target.
- Set normalized RGB X to zero in holes and edit mask M=1−C. Build the 96 native control channels in stock order: 16 inactive VAE channels from X·(1−M), 16 reactive from X·M, then 64 packed mask channels. Use the pipeline mask packer. Decode the whole frame so covered real pixels can acquire game style. [VACE paper](https://arxiv.org/abs/2503.07598) · [Pipeline implementation](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/wan/pipeline_wan_vace.py)
- Start from pretrained VACE-1.3B. Fit the same rank-16 control LoRA with full-frame flow matching for 3,000 updates, matching window draws and checkpoint steps. At inference substitute DrivingForward RGB and C=(opacity ≥0.10), same pose and mask packing. Crop the top 32 rows only for scoring. [Pose and opacity checks](../PROGRESS.md)
- **Evidence of control:** score held-out sim clips with aligned and wrong-scene controls at fixed seed. Look for higher car F1 with aligned controls and inspect whether individual cars follow the supplied positions. **Evidence of transfer:** on the five real drives, beat raw 0.210 mean car F1 with higher tracked recall and no increase in ghosts on the same 173 placement ticks and 796 accepted frames. Report each drive and covered versus uncovered car counts. Beating 0.442 on that comparison would surpass A@20k.
