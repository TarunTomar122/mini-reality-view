# Live video model speed at 832x480

4 Dec 2026. Code: `scripts/live_fast.py` (+ `scripts/taehv.py`, `slurm/realook_livefast.sh`), deployed on the cluster in
`scripts_livefast/`. Results: `runs/realook/live_fast/{a6000,1g,1g_levers,1g_diag}/` (pulled to `pulled/realook/live_fast/`).

## What was measured

The frame-by-frame ("live") renderer: CF++ causal backbone + our VACE LoRA, 2 denoise steps per chunk, a K/V cache of
1 sink frame + 8 latents, one chunk = 4 new video frames. Same drive for every arm (scene-0234, 97 frames), same
control, same saved noise, so the only difference between arms is the speed change. Times are for the steady state
(cache full), median over 15 chunks. "Chunk ms" comes from a run with one GPU sync per chunk (the real speed); the
per-stage columns come from a separate run with a sync after every stage, so they add up to a bit more.

Each chunk has four stages:
- **control**: encode the splat picture into the model's latent space (Wan VAE encoder)
- **denoise**: two passes of the 1.3B transformer
- **decode**: latent back to 4 RGB frames (Wan VAE decoder)
- **commit**: one more transformer pass on the clean result, to store it in the K/V cache, then drop the oldest frame

Target: 400 ms per chunk = 10 fps on one A6000. Start: 1328 ms = 3.0 fps.

## Result in one line

**On an A6000: 1328 -> 620 ms per chunk, 3.0 -> 6.5 fps at 832x480, with no visible loss in quality** (stack
`safe2_merge_ovl2`). 10 fps is not reached. **On an h200_1g slice: 5178 -> 1128 ms, 0.8 -> 3.5 fps** (stack `safe1g`:
the same levers but today's eager Wan encoder, because compiled it does not fit the slice's 16 GB well).

## A6000 table (RTX A6000, 48 GB)

Quality columns: "vs today" = difference from today's frames (MAE in 0-255 levels / PSNR). For scale, today's own path
with a different noise seed differs by **MAE 19.7 / 18.1 dB**, so anything well below that is "the same picture with
rounding-level differences". "Control MAE" = how far the output is from the splat picture on the pixels the splats
cover (lower = follows the control more closely; today 38.3). Sharpness 1.0 = as sharp as today. Flicker = mean
frame-to-frame change (today 5.79).

| arm | what changes | control | denoise | decode | commit | chunk ms | fps | peak GB | vs today | control MAE | sharp | flicker |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | today's path | 206 | 513 | 346 | 255 | 1328 | 3.0 | 16.6 | identical | 38.3 | 1.00 | 5.79 |
| graphs | static K/V cache + CUDA graphs | 205 | 396 | 347 | 278 | 1233 | 3.2 | 17.2 | **identical** | 38.3 | 1.00 | 5.79 |
| graphs_rot32 | + rotary tables in fp32 instead of fp64 | 204 | 393 | 346 | 276 | 1234 | 3.2 | 17.3 | **identical** | 38.3 | 1.00 | 5.79 |
| graphs_lowmem | graphs, rotated keys not stored (rotated on the fly) | 207 | 520 | 350 | 279 | 1355 | 3.0 | 15.2 | **identical** | 38.3 | 1.00 | 5.79 |
| graphs_ovl2 | graphs + decode and next encode on side streams | - | 393 | - | 277 | 1226 | 3.3 | 17.3 | **identical** | 38.3 | 1.00 | 5.79 |
| graphs_cevict | graphs + compiled cache eviction | 205 | 393 | 346 | 223 | 1181 | 3.4 | 17.3 | 2.05 / 31.5 dB | 38.1 | 1.00 | 5.83 |
| graphs_compile | graphs + torch.compile of all 45 blocks | 205 | 312 | 347 | 182 | 1059 | 3.8 | 17.3 | 2.67 / 30.9 dB | 38.1 | 1.01 | 5.85 |
| merge | LoRA merged into the weights | 208 | 467 | 349 | 230 | 1264 | 3.2 | 17.9 | 5.37 / 25.7 dB | 37.6 | 1.01 | 5.89 |
| enc_wanc | today's Wan encoder under torch.compile | 129 | 508 | 345 | 252 | 1242 | 3.2 | 16.9 | 7.24 / 23.8 dB | 39.0 | 1.00 | 5.79 |
| dec_wanc | today's Wan decoder under torch.compile | 204 | 508 | 237 | 253 | 1210 | 3.3 | 20.0 | 0.15 / 56.3 dB | 38.3 | 1.00 | 5.79 |
| dec_taew2_1 | tiny decoder taew2_1 (MIT) | 206 | 514 | 18 | 256 | 1001 | 4.0 | 13.2 | 4.02 / 32.0 dB | 38.4 | 0.97 | 5.97 |
| dec_lighttaew2_1_v2 | tiny decoder lighttaew2_1_v2 (Apache-2.0) | 206 | 513 | 18 | 257 | 1000 | 4.0 | 13.2 | 3.58 / 32.8 dB | 38.1 | 0.89 | 4.99 |
| enc_lightvae | LightVAE encoder (Apache-2.0) | 44 | 515 | 348 | 256 | 1169 | 3.4 | 15.8 | 9.06 / 23.3 dB | - | 0.98 | 5.72 |
| sage | graphs + SageAttention int8 | 206 | 414 | 348 | 288 | 1267 | 3.2 | 17.3 | **25.3 / 17.6 dB** | **30.5** | **0.80** | 5.38 |
| commit_last | no clean commit (K/V from the last step) | 206 | 534 | 347 | 0 | 1095 | 3.7 | 14.8 | **36.0 / 14.5 dB** | - | **0.78** | 7.41 |
| safe2 | graphs + compile + fp32 rotary + compiled Wan encoder + taew2_1 decoder | 128 | 312 | 18 | 182 | 642 | 6.2 | 17.6 | 9.09 / 23.0 dB | 38.9 | 0.97 | 6.22 |
| safe2_ovl2 | safe2 + overlap | - | 305 | - | 180 | 632 | 6.3 | 17.6 | 9.09 / 23.0 dB | 38.9 | 0.97 | 6.22 |
| **safe2_merge_ovl2** | **safe2 + overlap + merged LoRA** | - | 297 | - | 176 | **620** | **6.5** | 17.7 | 8.42 / 24.0 dB | **38.4** | 0.97 | 5.95 |
| safe2_merge_sage_ovl2 | + SageAttention int8 | - | 315 | - | 187 | 649 | 6.2 | 17.7 | 25.6 / 17.5 dB | 30.4 | 0.75 | 5.37 |
| stack_fast_compile | merge + graphs + compile + tiny encoder lighttaew2_1 + tiny decoder | 17 | 296 | 19 | 229 | 563 | 7.1 | 14.2 | 14.0 / 19.9 dB | - | 0.92 | 4.93 |
| stack_fastest | stack_fast_compile without the clean commit | 17 | 381 | 18 | 0 | 416 | 9.6 | 14.2 | **35.5 / 14.5 dB** | - | **0.67** | 6.49 |

("-" in control/decode for the overlap arms: those stages run on side streams at the same time as the commit, so they
have no separate time. "-" in control MAE: arm measured in the first run, before that metric existed.)

What each lever is worth on its own, on the A6000:
- **Tiny decoder: -330 ms** (346 -> 18). The biggest single win. The decoder does not feed back into the model, so it
  only changes the shown pixels (32 dB vs the full decoder). taew2_1 keeps more detail (sharpness 0.97) than
  lighttaew2_1_v2 (0.89, smoother, a bit less flicker); I picked taew2_1 for the stacks.
- **torch.compile of the transformer blocks: -200 ms** (denoise 396 -> 312, commit 278 -> 182). Rounding-level
  output change (MAE 2.7, control MAE unchanged).
- **CUDA graphs + static cache: -95 ms**, output bit-identical.
- **Compiled Wan encoder: -77 ms** (206 -> 129). Rounding-level change of the control latents; because the model feeds
  its own output back, the frames drift apart over time like any rounding change (MAE 7), but control MAE and
  sharpness stay the same.
- **Merged LoRA: -40 ms** on its own, about -12 ms on top of the compiled stack.
- **Compiled eviction: -55 ms** on its own; already included once the blocks are compiled.
- **Overlap (decode + next encode on side streams): -10 ms.** The GPU is already full; very little to overlap. The
  "ovl2" variant also needs the next chunk's frames at commit time, i.e. one chunk (0.4 s) more latency.
- **fp32 rotary: 0 ms** on the A6000 (bit-identical). Not worth it.
- **SageAttention int8: no speed-up, and clearly worse pictures** (sharpness 0.80, control MAE 30.5 = it ignores the
  splats more and smears). Rejected.
- **No clean commit: -250 ms but the picture collapses** (sharpness 0.67-0.78). Rejected unless the model is trained
  for it.
- **LightVAE / tiny encoders: -160 to -190 ms** but they change the control latents a lot (tiny encoders: latent
  error 14% of the signal), so the pictures differ more (MAE 9-14). Kept as labelled arms only, not in the safe stack.

## h200_1g.18gb slice (16 GB usable)

"vs today" on the slice: against today's frames on the slice (`slice_today` rows) or, in the diagnostic job, against
today's model output shown through the taew2_1 decoder (`slice_taedec`), because today's full Wan decode only fits the
slice with the new low-memory cache.

| arm | what | control | denoise | decode | commit | chunk ms | fps | peak GB | vs today | allocator retries |
|---|---|---|---|---|---|---|---|---|---|---|
| slice_today | today's exact frames (graphs + low-memory cache; bit-identical) | 1540* | 798 | 2385 | 426 | 5178 | 0.8 | 15.0 | identical | |
| slice_taedec | today's eager path + taew2_1 decoder | 475 | 692 | 30 | 319 | 1515 | 2.6 | 13.1 | (reference) | 0 |
| lm_tae | + graphs + low-memory cache | 475 | 798 | 31 | 426 | 1730 | 2.3 | 13.1 | **identical** | 0 |
| lm_tae_compile | + compiled blocks | 1540* | 412 | 31 | 233 | 2215* | 1.8 | 12.8 | 6.3 / 26.6 dB | |
| lm_tae_merge | + merged LoRA | 1540* | 770 | 31 | 412 | 2752* | 1.5 | 12.8 | 7.6 / 24.7 dB | |
| lm_tae_encwanc | + compiled Wan encoder | **1373** | 798 | 31 | 426 | 2626 | 1.5 | 15.4 | 5.3 / 25.9 dB | **93** |
| lm_tae_sage | + SageAttention int8 | 1540* | 1017 | 31 | 536 | 3122* | 1.3 | 12.8 | 7.9 / 24.6 dB | |
| lm_tae_cevict / rot32 / ovl1 / ovl2 | each alone | | | | | no gain | | 12.8 | | |
| safe2_merge_lowmem_ovl2 | the A6000 safe stack + low-memory cache | - | 397 | - | 226 | 2047 | 2.0 | 14.9 | 5.9 / 25.3 dB | **206** |
| **safe1g** | **graphs + low-memory cache + compile + merged LoRA + taew2_1, eager Wan encoder** | 475 | 397 | 31 | 226 | **1128** | **3.5** | 13.1 | 6.8 / 24.4 dB | 0 |
| safe1g_ovl2 | safe1g + overlap | - | 397 | - | 226 | 1141 | 3.5 | 13.1 | 6.8 / 24.4 dB | 0 |
| stack_fast_compile | tiny encoder + tiny decoder + merge + compile (OUTPUT-CHANGING encoder) | 35 | 366 | 31 | 225 | 656 | 6.1 | 12.7 | 14.7 / 19.7 dB | |

\* In the `1g_levers` job the eager Wan encoder took 1540 ms instead of 475 ms because that job ran today's full Wan
decode first (memory left near the 16 GB limit); the diagnostic job (`1g_diag`, 3773799/3773897) measured it cleanly
at 475 ms. Read the denoise/commit columns of those rows, not their chunk totals.

What the slice shows:
- The transformer is ~1.3x slower than on the A6000 (compiled denoise 397 vs 297 ms, commit 226 vs 176 ms).
- The full Wan VAE is the problem at 832 on 16 GB: today's eager path runs out of memory in the decode; the new
  **low-memory cache** (rotated keys are not stored but rotated on the fly with the same arithmetic: bit-identical on
  the slice and in the CPU self-test, 2.2 GB less) makes it fit, at 15 of 16 GB.
- **The compiled Wan encoder is 3x slower on the slice** (1373 vs 475 ms): it needs more memory, so the allocator keeps
  freeing and re-reserving (93-206 retries). On the slice the eager encoder is the right choice; on the A6000 the
  compiled one is (129 vs 206 ms).
- Compiled eviction, fp32 rotary and overlap give nothing on the slice; SageAttention makes it slower.
- **Best quality-safe on the slice: `safe1g`, 1128 ms per chunk = 3.5 fps** (from 5178 ms today). The slice is not a
  10 fps GPU at 832 with the full Wan encoder (475 ms on its own).

## Quality check (the fastest safe stack vs today)

Side by side, left "TODAY", right "FAST (safe2_merge_ovl2)", scene-0234, 6 s at 10 fps, same control and noise, A6000:
- `pulled/realook/live_fast/today_vs_fast_scene-0234.mp4`
- stills `pulled/realook/live_fast/today_vs_fast_scene-0234_t015.jpg`, `_t035.jpg`, `_t055.jpg`
- (all other arms: `pulled/realook/live_fast/a6000/compare/`)

What I saw:
- **t015**: practically the same picture; the white box truck and the black car behind it are as sharp as today. Our
  red car identical.
- **t035**: the layout, road, buildings and trees are the same. The white car on the left that today draws is a
  darker, softer car on the fast side; the truck is a bit softer.
- **t055**: both sides have a silver car at the left edge (different shape) and the fast side adds a dark car on the
  right that today does not draw.
- Frames 40-47 across a chunk boundary: no new seam or jump, motion as smooth as today; flicker 5.95 vs 5.79 (+3%,
  mostly from the tiny decoder).

Is the car difference caused by the speed changes? Not in a specific way: the cars that differ sit where the model is
unsure, and they come and go between ANY two runs that differ by rounding. Example at t055: the silver car is in
today, in the tiny-decoder-only run and in the merged-LoRA + tiny-decoder run (`stack_dec`), but missing in `safe2_ovl2` and `stack_fast_compile`,
and back in `safe2_merge_ovl2`. The fast stack is closer to today (MAE 8.4) than today is to itself with another noise
seed (MAE 19.7); control MAE (38.4 vs 38.3) and sharpness (0.97, the tiny decoder) are unchanged. **Verdict: quality
safe, with the honest caveat that the live model's uncertain cars are not reproducible run to run, today included.**
That instability belongs to the live model itself (see the Step 2.5 work), not to this speed work.

Output-changing arms are labelled in every table and video title; none of them is in the safe stack except the tiny
decoder (display only, 32 dB) and rounding-level changes (compile, merged LoRA, compiled Wan encoder).

## Licences

| part | licence | source |
|---|---|---|
| taew2_1 tiny decoder (used in the safe stack) | MIT | github.com/madebyollin/taehv @9055eee, sha256 d26151e7... |
| taehv.py (vendored, unchanged) | MIT | same repo |
| lighttaew2_1, lighttaew2_1_v2, lightvaew2_1 | Apache-2.0 | huggingface lightx2v/Autoencoders @043793f, sha256 pinned in live_fast.py |
| Wan 2.1 VAE (today's encoder/decoder) | Apache-2.0 | Wan 2.1 |
| SageAttention 1.0.6 (rejected arm) | BSD-3-Clause (its package metadata) | PyPI, installed only in scripts_livefast/pydeps |

## What is left to reach 10 fps (400 ms) at 832 on one A6000

The safe stack spends 620 ms: ~297 denoise (2 transformer passes), ~176 commit (1 pass + eviction), ~130 encoder
(partly hidden), ~18 decode. The transformer alone is 3 passes x ~150 ms = ~450 ms, which is already above 400 ms, and
the A6000 is close to its compute limit for these passes (no fp8 on this GPU; int8 attention hurt quality). So 10 fps
needs at least one of:
1. **Fold the commit into the next chunk's first pass** (one batched pass of 2 at different noise levels; same maths
   with a rotary shift): about -60 to -100 ms. Engineering only, no retraining. -> ~530 ms (7.5 fps).
2. **A trained tiny control encoder**: fine-tune LightVAE's encoder (44 ms, Apache-2.0) or taew2_1 (MIT) on our splat
   controls until its latents match the Wan encoder: -85 ms. -> ~450 ms (8.9 fps).
3. **A shorter cache window** (8 -> 4 latents) cuts attention by ~40% (~-60 ms); changes model behaviour, needs a look.
4. **Train the causal model to need fewer passes** (1-step, or a commit from the last step, which collapses today):
   -150 ms or more, but that is a training project (fits with the Step 2.5 fine-tune).
5. **A bigger GPU**: a full H200 (not available to us now) or an fp8-capable card should run the same stack under
   400 ms (not measured); a 1g slice does not.

Realistic without retraining: 1 + 3 gets ~470 ms (8.5 fps). 10 fps at 832 on one A6000 needs 1 + 2 + 3 or a
trained 1-pass model.

## Jobs

A6000: 3773337 (first run), 3773590 (round 3, finished 15:33 UTC). 1g: 3773343, 3773441, 3773528 (no-op, launcher
comma bug, fixed), 3773591, 3773639 (levers), 3773799 + 3773897 (diagnostic + safe1g). Launcher fix: sbatch `--export` splits on commas, so
arm lists travel as `a+b+c` and are restored inside the job.
