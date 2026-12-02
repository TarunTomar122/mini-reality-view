# Overnight goal (2-3 Dec): make the real-look chase videos as good as we can

Owner, 2 Dec ~19:40 UTC: "setup a goal and work on it overnight make the videos as good as we can".

## Goal
Real cameras in, a clean, sharp, temporally smooth, REAL-LOOKING chase view out (the 1 Dec FF-GS -> VACE-aligned-3k look
the owner loves), on the 5 dev drives (0043, 0234, 0285, 0396, 0468), with videos to show in the morning.

## Plan (Neon-reviewed recipe, built by me)
1. **Done: step 0, clean splat input.** scripts/ffgs_chase.py --clean: black background + un-premultiply, cull flying
   pixels, ego box, lens and the tailgater corridor. Same checkpoint on cleaned input is clearly better (runs/realook/eval-keep10).
2. **Now: real-photo fine-tune.**
   - Pairs: scripts/realook_pairs.py. CAM_FRONT at t_i is the target; splats are built at s_i = t_i + delta,
     4-8 m later. Moving users are masked.
   - Encode: scripts/realook_encode.py, with 50% chase-hole augmentation.
   - Train: scripts/train_vace_sim.py --photo-cache, from checkpoint-03000, LoRA r16, lr 1e-4, weighted flow loss.
   - Eval every 2k steps on the 5 dev drives (slurm/realook.sh eval).
3. **Then, ranked:**
   - (a) paste our car as a clean 3D model (fine-tuning on photos will drop the drawn red car);
   - (b) smooth window joins (overlapping windows, shared noise, latent blending);
   - (c) 832x480;
   - (d) ArtiFixer zero-shot probe;
   - (e) leave-one-camera-out pairs.

## How we judge
By eye (stills + side-by-side MP4s vs the 1 Dec videos), plus held-out proxy: same pair recipe on dev-val
scenes, PSNR/LPIPS vs real photos (to add).

## Rules
- Astra (gpt-6.2-astra, xhigh) reviews every code change (advisory, but act on real bugs).
- Neon reviews plans and unblocks.
- 45-minute on-track check (scheduled task).
- Every result goes to PROGRESS.md + the live site.
