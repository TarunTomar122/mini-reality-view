# Plan: sharper real-look frames (3 Dec)

Owner: "how to bring in the sharpness". Diagnosis and ranked plan by Astra (xhigh, 3 A6000 test jobs), written up by Claude, for Neon's review. Evidence images are in council/sharpness/ (frames) and council/sharpness/astra/ (Astra's tests).

## What Astra's tests showed
1. **832×480 inference, same checkpoint, no retraining.**
   - The brick-street crosswalk got clearer, and the Singapore lane edges more even. See astra/scene-0396-0-8.png and astra/scene-0043-0-8.png: 512 on the left, 832 on the right.
   - Some road lettering faded; some vehicles changed appearance.
   - Cost: ~2.8× (6.9 s → 19.1 s per 17-frame clip).
   - This used the old control simply enlarged; native 832 controls are untested.
2. **Joined windows.**
   - Repeating one saved noise tensor in every window gives coloured blocks, so fresh noise for new slots is right.
   - Picking the prediction from the window nearer its centre (instead of averaging) strengthened the yellow line in one clip.
   - Foreground vehicles still smear. See astra/tick100.png and tick73.png.
3. **The VAE is not the bottleneck by day.**
   - Edge contrast after the encode–decode round trip: 94–97% on daytime clips, 72% at night.
   - See astra/vae-detail-*.png.
4. **The seed sweep changes *what* is drawn.** Seed 1 gave the clearest dark car and crossing lines at junction tick 90, but one frame is not enough to choose a seed (astra/seed-comparison.png).

## Ranked plan
1. **Sharper splat control + 832×480 inference** (training-free).
   - Re-rasterize the same Gaussians at 832×480: intrinsics scaled, same field of view and mask rule.
   - Compare against the enlarged 512 control at fixed noise.
   - If both smear the same car, try sampling colour from the original camera images on reliably reprojected surfaces.
2. **Noise + overlap rule** (training-free). Averaging vs centre-selection, with two saved full sets of per-window draws, stitched decode, on 4 drives. Check every 8-frame boundary for jumps.
3. **Better-aligned training pairs, then a short 832×480 fine-tune** (training).
   - Today's pairs allow 3–14 m of displacement, and moving objects get zero loss, so geometry error is plausible.
   - Test: continue checkpoint 3000 for 250 updates on better-aligned pairs vs the current pairs.
4. **Video super-resolution for the offline demo** (SeedVR2 / FlashVSR). Apply before the car sprite. Check that it doesn't invent lettering or flicker.
5. **Text prompt and modest CFG.**
   - Cache umT5 for "a natural photograph of an urban street, fine detail" and for "".
   - Try prompt only, then CFG 2 with the same control in both branches.
6. **Steps 24 → 36, then scheduler shift** (likely a small gain).
7. **Masked perceptual (LPIPS) loss** on decoded x̂0, at low–mid noise, on static crops only (training).
8. **DMD / adversarial distillation.** Mainly pays off for the live 2–4-step student (council/PLAN-realook-live.md).

## Decision gate
- Same ticks on 4 drives, same display size, labels hidden.
- Judge three things:
  - lane and crosswalk continuity;
  - vehicle contours through motion;
  - building detail.
- Score visible splat regions and filled holes separately.
- Pass: a visible win on ≥ 3 drives, vehicle silhouettes preserved, and no return of the 8-frame seam.
- A sharper *invented* road marking counts as a failure.

## Questions for Neon
1. Is this ranking right? Is 832×480 + native controls the first move?
2. 832 inference costs 2.8×, and the live plan targets 512×288. How do we reconcile the two? Offline showcase at 832, live at 512 + super-resolution?
3. For rank 3: the best way to tighten pair alignment cheaply. Smaller time shifts? Static-only masks? Depth-checked reprojection?
4. Anything with a bigger sharpness payoff that is missing?
