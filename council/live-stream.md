# Streaming version of the offline renderer (4 Dec)

## UPDATE 4 Dec 18:00 UTC: the live step pipeline is built and keeps up at 10 Hz

**Result:**
- On **5 A6000s on one node** (landonia11, job 3774003), the streaming renderer runs live at 832x480 with the offline look.
- Each GPU does one job:
  - GPU 0 encodes the control;
  - GPUs 1-3 each do one of the 3 denoising steps;
  - GPU 4 runs the full Wan decoder.
- **Speed:** it can produce a new 8-frame advance every **544 ms (p50) / 567 ms (p95)**, against a budget of 800 ms. That is about **15 new frames per second**, so it keeps up with the 10 Hz camera with about 30% headroom.
- **Delay:** the oldest of each 8 frames reaches the screen **3.2 s after its camera exposure** (p50; p95 3.7-4.0 s). The newest takes 2.5 s.
- **Exactness:** the pictures are **bit-identical** to the same renderer run serially on one GPU.

**How it works (Astra checked it):**
- In the replay variant, a window's step s needs from the previous window only its step-s input.
- So step 1 of window k+2, step 2 of window k+1 and step 3 of window k run at the same time on three GPUs, like a conveyor belt.
- Code: `scripts/live_pipeline.py`, launcher `slurm/realook_pipeline.sh`.
- The stages pass data through bounded queues as plain bytes:
  - each message carries its drive and window number;
  - per advance: the 5.7 MiB context to each denoiser, 0.95 MiB between steps, and the latents to the decoder.
- The camera is replayed at 10 Hz from the saved controls, using the **real camera exposure times**:
  - a window starts when the last of the 6 cameras' exposures for its last frame exists;
  - on 0234, 15 of 22 window endpoints come later than the nominal tick, by up to 49.9 ms; on 0043, 9 of 13 (max 49.8 ms).
- **Delays are measured from those exposures.**

**Timing (A6000, 832x480; "capacity" = camera never waits, so it shows the slowest stage; "paced" = camera at 10 Hz):**

| arm | GPUs | capacity: one advance every p50 / p95 | paced: backlog start -> end | camera-to-screen, oldest of 8 (p50 / p95) | newest of 8 (p50 / p95) | first picture after camera start |
|---|---|---|---|---|---|---|
| **fast, Wan decoder (default)** | 5 | **544 / 567 ms** | 0234: 0.36 -> 0.00 s; 0043: 0.51 -> 0.16 s | **3.23 / 3.72 s** (0234), 3.25 / 3.96 s (0043) | 2.51 / 3.00 s | 5.2-5.5 s |
| fast, tiny decoder (labelled; slightly softer) | 5 | 564 / 567 ms | 0.38 -> 0.00 s; 0.35 -> 0.17 s | 2.85 / 3.02 s | 2.12 / 2.30 s | 4.3-4.5 s |
| lownoise (fast + frozen frames at half noise in step 3; labelled) | 5 | 570 / 585 ms | 0.40 -> 0.00 s; 0.35 -> 0.17 s | 3.30 / 3.84 s | 2.58 / 3.12 s | 5.3-5.4 s |
| eager (no speed levers) | 5 | 871 / 891 ms | 1.01 -> 2.65 s (**grows**) | 6.37 / 7.06 s | 5.72 / 6.41 s | 7.0 s |

- Each stage (fast arm, compute only, p50):
  - encode 556 ms;
  - step 1 487, step 2 486, step 3 475 ms;
  - Wan decode 474 ms (37-49 ms with the tiny decoder).
- **The queue between stages never held more than 1 window.** The backlog left by startup drains and does not grow.
- In paced runs the gap between advances varies 0.76-0.93 s. That is the camera itself: exposure times wobble by up to 50 ms around the 0.8 s rhythm, plus the drain after startup.
- **Readout caveat:** the on-screen "new fps" (10.4-11.6) is the average over the whole drive. It includes the 17-frame first window, so it reads above 10. Steady state is exactly the camera's 10 fps.
- Peak memory per GPU: encode 5.9 GiB, each denoiser 4.1 GiB, Wan decoder 11.8 GiB (tiny decoder 7.2 GiB).
- **Where the delay comes from:**
  - about 0.7 s waiting for the newest of the 8 frames;
  - plus about 2.5 s of pipeline: encode, 3 passes and decode, about 0.5 s each.
  - The splat front end is not included.
- **The eager path misses the budget:** its 0.88 s encode is the bottleneck. The compiled VAE is what makes it fit.

**Exactness gates (all PASS):**
- Pipeline vs the serial optimized replay on one GPU, with the same levers and the same decoder, on both drives:
  - every emitted latent is identical (22 windows on 0234, 13 on 0043);
  - every uint8 frame is identical (185 / 113 frames);
  - this holds for the eager, fast and tiny-decoder arms, including startup and the reset between drives.
- The eager pipeline also equals the earlier single-GPU replay render pixel for pixel.
- The fast arm differs from eager only by compile/merge rounding: 37.0 / 36.4 dB.
- Serial optimized replay on one A6000, for reference (this is the correct replay number; the earlier 2.6 s / 34.5 dB were measured on the renoise variant):
  - 2558 / 2581 ms per advance (p50 / p95) with the Wan decoder;
  - 2136 / 2144 ms with the tiny decoder;
  - 3808 / 3939 ms eager.

**Look (I looked at the stills, 3 per drive):**
- The live output is the replay look: photo-real, the same layout as offline, sharp parked cars, continuous lanes, no invented cars.
- **Boundary shimmer:** measured only at real advance boundaries (corrected statistic), the change at a boundary vs other frames is:
  - live fast 1.29 (0234) / 1.28 (0043);
  - offline 1.20 / 1.14.
- **The lownoise arm does not reduce it** (1.31 / 1.28), so it is not adopted.
- The tiny decoder is slightly softer: sharpness 11.2 vs 12.9, parked cars a little smeared.
- On 0043 around t57 the faint streak across the road is still visible (the same oddity as in the single-GPU replay).

**Files:**
- MP4s ("Offline" left, "Live pipeline" right, big labels, green delay/fps readout):
  - `pulled/realook/live_stream/pipeline/compare/scene-0234_offline_vs_live_fast.mp4`
  - `pulled/realook/live_stream/pipeline/compare/scene-0043_offline_vs_live_fast.mp4`
  - also `_fast_tae` and `_lownoise` versions of both.
- Stills: `scene-0234_offline_vs_live_fast_t049.jpg`, `_t089.jpg`, `_t137.jpg` and `scene-0043_offline_vs_live_fast_t025.jpg`, `_t057.jpg`, `_t081.jpg` (same names for the other arms).
- Numbers: `pulled/realook/live_stream/pipeline/{timing.json, serial_timing.json, summary.md}`.

**Not done / caveats:**
- A 1g-slice layout was not built. One Wan decoder there takes 0.97 s, over budget, so it would need the tiny decoder plus 2 encoders taking turns.
- No window skipping. If a live system ever drops a window, the saved frozen inputs and the decoder memory are wrong, so it must restart from a fresh window 0.
- The benchmark keeps every frame for the videos; a live viewer would release them.

---

# Earlier: streaming on ONE GPU (first part of today)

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

Note: these benchmark rows ran the **renoise** variant, so its "vs exact" numbers are renoise vs renoise. The compute per advance is the same for replay; the replay numbers are in the update above. The seam ratios further down use the old statistic, which also counted 2 transitions inside the first window. Corrected values at real advance boundaries only:
- offline 1.20 / 1.14;
- replay 1.30 / 1.28;
- renoise 1.24 / 1.27;
- keepout 1.27 / 1.26.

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

## What it would take to reach 0.8 s per advance
All numbers below are **estimates** built from the measured A6000 stage times: encode 0.57 s compiled, one model pass 0.50 s compiled + merged, decode 0.49 s Wan or 0.04 s tiny. Today's best is 2.6 s per advance (2.47 s with the tiny decoder).

| idea | est. time per advance (A6000) | reaches 0.8 s? | keeps today's look? |
|---|---|---|---|
| 2 steps instead of 3 | 0.57 + 1.0 + 0.04 = **~1.6 s** | no | no: CausVid is tuned for 3 steps, needs a look check |
| 1 step | 0.57 + 0.5 + 0.04 = **~1.1 s** | no | no: likely blurry |
| shorter window: 13 frames, 1 frozen latent instead of 2, still 8 new frames | ~0.45 + ~1.1 + 0.04 = **~1.6 s** | no | probably not: trained on 17-frame windows, and weaker continuity |
| cache the overlap: reuse the frozen frames' attention keys/values, compute only the 3 other slots | 0.57 + ~0.9 + 0.04 = **~1.5 s** | no | no: not exact in a two-way (bidirectional) model; turns it half-causal, which is what drifts in the causal track |
| encode only the 8 new frames (one streaming encoder over the drive) | saves ~0.3 s: **~2.2 s** | no | no: changes the control the model was trained on |
| 2 GPUs: encode + decode on one, denoise on the other | limited by the 1.5 s denoise: **~1.5 s** | no | yes |
| 1 step + 13-frame window together | ~0.45 + ~0.36 + 0.04 = **~0.85 s** | borderline | no: big look change |
| full H100/H200-class GPU (est. 2.5-3x an A6000) | **~0.8-1.0 s** | borderline | yes, but full H200s are HALO's until ~10 Dec |
| **step pipeline over GPUs (exact; replay variant)** | **~0.5-0.6 s per advance** | **yes** | **yes, frame-exact** |

**Step pipeline (the one route that keeps the look exactly):**
- In the replay variant, window k's step s needs only window k-1's step-s input. The other values from the previous window (its final result and its noise draws) only touch the frozen slots, which are overwritten at the next step or thrown away. Checked in `scripts/live_stream.py` `denoise_window`.
- So the 3 steps can run on 3 GPUs as a conveyor belt. GPU 1 does step 1 of window k+2 while GPU 2 does step 2 of window k+1 and GPU 3 does step 3 of window k.
- Each GPU does one 0.5 s pass per advance. A 4th GPU encodes (0.57 s) and decodes with the tiny decoder (0.04 s). With the Wan decoder, add a 5th GPU for the decode (0.49 s).
- Throughput: **about 0.6 s per advance (4 A6000s)**, under the 0.8 s budget with about 25% headroom.
- Delay: one window still takes encode + 3 passes + decode, about 2.1-2.6 s plus transfers (about 1 MB of latents per hop). So the delay from camera to screen is **about 2.8-3.3 s for the oldest of the 8 frames** (0.7 s waiting for the newest + the pipeline).
- On 1g slices:
  - a compiled + merged pass is about 0.63 s, under budget;
  - the 1.3 s encode needs 2 slices taking turns;
  - so about 6 slices in total.
- Effort: about 1 day (one process per GPU, latents passed over CUDA IPC/NCCL, on a 4-GPU A6000 node). This is an estimate; nothing here was run.

## What is left
1. **As a "near-live" demo it works today on one A6000:** about 3 new frames per second, about 3.3 s behind the camera, at the offline look.
2. **For real 10 Hz at 832 with this look:** build the step pipeline above (4-5 A6000s or about 6 1g slices).
3. **Untested idea for the seam shimmer:** let the frozen frames enter at lower noise in the last step (the CausVid steps sit at 90-100% noise, so the frozen frames give only a weak hint).
