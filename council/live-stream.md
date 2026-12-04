# Streaming version of the offline renderer (4 Dec)

**Question:** our offline renderer is photo-real and follows the splats, but it renders the whole drive at once. Can a streaming version keep the same look and run live at 10 Hz at 832x480?

**Short answer:**
- The look: yes. It is as photo-real as offline, cars are as sharp, it invents no cars, and lane lines stay continuous. There is a small extra shimmer at each 0.8 s step.
- The speed: no, not on an A6000 or a 1g slice. The best measured full-look setup takes 2.6 s for every 0.8 s of video, about 3x too slow, or about 3 new frames per second instead of 10.

## What the streaming version does
- The offline renderer (`scripts/live_egoctl.py`):
  - CausVid 3-step, our VACE LoRA (checkpoint-03000), our car in the control as KEEP, VACE x1.3, zero text, 832x480.
  - It cuts the drive into 17-frame windows that start every 8 frames.
  - It denoises **all windows together**, averaging the frames that neighbouring windows share. So it needs the whole drive first.
- The streaming version (`scripts/live_stream.py`) uses the same model, windows and noise, but works **one window at a time, in order**:
  - The first window (frames 0-16) is shown whole.
  - Each later window needs only 8 new camera frames.
  - Its first 8 frames are the ones already on screen. These are **frozen**: the model sees them but cannot change them.
  - Only its last 8 frames are new and get shown. We call this one **advance**.
  - The decoder runs one piece at a time and keeps its memory between advances. It gives exactly the offline decode (checked: 0 difference on both drives).
- Three ways to feed the frozen frames back in were tried:
  - **replay**: the frozen frames enter each step exactly as the previous window saw them. **Best; chosen.**
  - **renoise**: the frozen frames' final result enters, re-noised. A little worse than replay.
  - **keepout**: renoise, plus the frames already shown replace the splat control as KEEP pixels. **Rejected.** It drifts into a saturated, CG-looking scene and invents a white car (MAE vs offline 36-39).

## Timing per advance (8 new frames, 832x480)
- One advance must take **0.8 s or less** to keep up with a 10 Hz camera.
- Measured on scene-0234 over 21 advances. p50 = typical, p95 = slow case.
- "vs exact" = how much the picture changes against the plain path:
  - 35 dB = rounding-level, not visible;
  - 27 dB = the labelled tiny-decoder arm.

| setup (each adds to the row above unless noted) | A6000 p50 / p95 (ms) | 1g slice p50 / p95 (ms) | vs exact |
|---|---|---|---|
| plain path (encode 1.8 s, denoise 2.2 s, decode 0.7 s on A6000) | 4756 / 4783 | 8727 / 8732 | identical |
| + encode the always-empty "edit" half of the control once, not per window | 3871 / 3965 | 6696 / 6701 | identical |
| + cudnn autotune | 3862 / 3870 | 6697 / 6702 | identical |
| + CUDA graph of the model step | 3818 / 3824 | 6688 / 6693 | identical |
| + compiled model blocks | 3223 / 3229 | 5570 / 5576 | 35.8 / 34.5 dB |
| + compiled Wan encoder/decoder | 2655 / 2676 | 4310 / 4313 | 35.6 / 34.3 dB |
| + LoRA merged into the weights (**best full look**) | **2598 / 2612** | **4190 / 4193** | 34.5 / 33.4 dB |
| tiny decoder instead of compiled Wan decoder (labelled: changes the look slightly) | 2469 / 2475 | 3989 / 3992 | 26.9 / 26.8 dB |

- Where the best full-look 2.6 s goes on the A6000:
  - encode 0.57 s;
  - denoise 1.51 s (3 model passes over 5 latent frames, about 0.5 s each);
  - decode 0.49 s.
- Fastest combination, estimated by adding the best stage times (not run as one arm):
  - A6000: about 2.1 s (compiled encode + merged denoise + tiny decoder);
  - 1g slice: about 3.3 s.
- Memory: peak 9.4-12 GiB, so it fits a 1g slice (16 GiB). The streamed decode avoids the full-drive decode that ran out of memory there.
- The 1g slice is about 1.6x slower than the A6000 here. Its encode is the weak part: 1.3-2.0 s.

## Does it keep up at 10 Hz? Camera-to-screen delay
- **No.** Every setup is 3-5x over the 0.8 s budget.
- Even the denoise alone (1.5 s) is about 2x over budget, and frame-exact speed tricks cannot shrink it much more: the model pass is compute-bound (CUDA graphs saved under 2%).
- **Startup:** the first window needs 1.6 s of camera input (frames 0-16) plus its own compute (2.5-3.1 s on an A6000). So the first picture appears about **4.1-4.7 s** after the camera starts.
- **If an advance fit in 0.8 s:** the delay from camera to screen would be **0.7 s + the advance time**, at most about 1.5 s. The oldest of the 8 frames waits 0.7 s for the newest to arrive.
- **What actually happens:**
  - Played as a queue, the backlog grows by about 1.8 s for every 0.8 s of driving. By the end of scene-0234 (about 18 s) the picture is 41 s behind.
  - A live system would have to skip windows instead. It would show 8 fresh frames every 2.6 s (about 3 new frames per second), about 3.3 s behind the camera.

## Look vs offline (same GPU, same noise, seed 0)

| video | MAE vs offline | PSNR | flicker (frame-to-frame change) | change at the 0.8 s steps vs other frames | sharpness |
|---|---|---|---|---|---|
| offline 0234 | - | - | 11.3 | 1.15 | 13.2 |
| **streaming replay 0234** | 14.5 | 20.1 dB | 12.3 (+9%) | 1.20 | 12.9 |
| streaming renoise 0234 | 17.2 | 18.9 dB | 12.9 | 1.14 | 13.4 |
| offline 0043 | - | - | 11.7 | 1.12 | 13.9 |
| **streaming replay 0043** | 15.7 | 19.7 dB | 13.7 (+17%) | 1.25 | 13.8 |
| streaming renoise 0043 | 18.2 | 18.6 dB | 14.1 | 1.27 | 14.2 |

What I saw in the frames (stills, seam strips and 16-frame contact sheets around four advance boundaries):
- **Same look.** Streaming is as photo-real as offline: real-looking parked sedans, truck, crosswalk, barriers, buildings and trees. Sharpness is the same within 3%.
- **Same layout.** It follows the splats like offline: same road, crosswalk, parked cars and turn. The fine details differ (texture, exact car shapes), because the overlap is no longer averaged.
- **Seams:**
  - There is no jump or scene change at the 0.8 s steps.
  - The frame at each step changes a bit more than other frames: 14.5 vs 12.7 for offline at the same spot on 0234, and 17.0 vs 13.4 on 0043.
  - It shows as a mild shimmer of road markings and texture, not as a cut.
- **Cars:** no invented cars seen on either drive. Our red car and the parked cars stay as sharp as offline.
- **Lanes** stay continuous.
- **One oddity:** on 0043 at t55-57, streaming draws an orange line across the road that offline does not have. It fades by t57.

## Files
- Side-by-side MP4s ("Offline" left, "Streaming" right, big labels top-left of each half):
  - `pulled/realook/live_stream/a6000/compare/scene-0234_offline_vs_streaming_replay.mp4`
  - `pulled/realook/live_stream/a6000/compare/scene-0043_offline_vs_streaming_replay.mp4`
  - Also `..._renoise.mp4` and `..._keepout.mp4` for both drives.
- Stills (3 per drive, each on the first new frame of an advance, where a seam would show):
  - `scene-0234_offline_vs_streaming_replay_t049.jpg`, `_t089.jpg`, `_t137.jpg`
  - `scene-0043_offline_vs_streaming_replay_t025.jpg`, `_t057.jpg`, `_t081.jpg`
  - Seam strips (4 consecutive frames across one boundary): `*_seam_t087-090.jpg`, `*_seam_t055-058.jpg`
- Numbers:
  - `pulled/realook/live_stream/a6000/{timing.json,summary.md}`
  - `pulled/realook/live_stream/1g/{timing.json,summary.md}`
- Code: `scripts/live_stream.py`, `slurm/realook_stream.sh` (cluster copy in `scripts_stream/`). Jobs: 3773800 (A6000), 3773801 (1g).

## What is left / options
1. **This route cannot reach 10 Hz at 832 on our GPUs.** Options, none tried:
   - Fewer steps (2 instead of 3): about 1.0 s of denoise. Still over budget, and it changes the look.
   - Split the work over 2 GPUs (encode/decode on one, denoise on the other): limited by the 1.5 s denoise, so about 5 new fps.
   - A full H100/H200-class GPU: maybe 3-5x an A6000. Plausibly enough, but not measured, and full H200s are not ours to use now.
2. **As a "near-live" demo it works today:** about 3 new frames per second, about 3.3 s behind the camera, at the offline look.
3. **Untested idea for the seam shimmer:** let the frozen frames enter at lower noise in the last step (the CausVid steps sit at 90-100% noise, so the frozen frames give only a weak hint).
