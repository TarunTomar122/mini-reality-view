# Live end to end at 832x480 (4 Dec)

**What this is:** the first run where everything is live:
- Six raw nuScenes camera JPEGs come in at 10 Hz.
- The fast splat front end turns them into the chase-view control.
- Our red car is pasted in (KEEP).
- The 5-A6000 streaming CausVid pipeline turns that into frames on screen.

Everything is paced like a real car, and the delay is measured from the real camera exposure times. Two drives: scene-0234 and scene-0043.

## Short answer

- **It runs end to end at the camera's 10 fps on 6 A6000s on one node.** No queue grows.
  - Every hand-over between model stages held at most 1 window.
  - The front end's shared-memory ring never held more than 1 tick.
- **Front end:** 85-87 ms per tick on its A6000 (p95 91-93 ms). From "the six images exist" to "splats ready" takes 125-132 ms (p50; p95 143-172 ms), decode included.
- **Camera-to-screen delay, fully live** (newest exposure per camera at each tick):
  - **3.43 s on 0234, 3.46 s on 0043** for the oldest of each 8 frames (p50; p95 about 4.0 s);
  - 2.73-2.76 s for the newest of the 8.
  - The same pipeline fed the saved controls: 3.25-3.34 s. **So the live front end adds about 0.1-0.2 s.**
- **First picture:** 5.4-5.5 s after the camera starts. The first window needs 1.6 s of camera input plus about 3.7 s of first-time compute and hand-overs.
- **The look holds** (I checked the stills and seam strips):
  - photo-real, sharp cars that follow the splat cars;
  - lanes and markings continuous;
  - our car kept;
  - no invented cars seen;
  - the same mild 0.8 s shimmer as the pipeline alone.
- **Exactness:**
  - The live path builds exactly the windows the pipeline used: every window byte-identical on both drives.
  - The front end's control matches the saved control to rounding: 0.07/255 mean RGB difference. It is not bit-identical: TF32 on the A6000 vs the 2080 Ti export, about 60 coverage pixels flip per frame.
  - The live output is **repeatable bit for bit**: the same input twice in one job, and across two jobs.
  - It is **not** bit-identical to the 18:00 pipeline job's output (39.8-40.1 dB, MAE 0.96), with identical inputs, from window 0 on. That job ran the "fast" setup after the eager setup in the same processes. The difference is that job's compiled-model state, not the live plumbing.

## How it runs

One Slurm job on landonia11 with 6 A6000s (`slurm/live_e2e.sh`, `scripts/live_e2e.py`, `scripts/live_e2e_frontend.py`).

| GPU | process | what it does |
|---|---|---|
| 0 | encode (main venv) | builds window k from control frames 8k..8k+16 the moment frame 8k+16 arrives; compiled Wan encoder |
| 1-3 | denoise step 1 / 2 / 3 | one CausVid step each, conveyor belt (unchanged from the 18:00 pipeline: same model, LoRA 03000, CausVid, levers "fast") |
| 4 | decode | full Wan decoder, streaming |
| 5 | splat front end (DrivingForward venv, torch 1.12) | 6 JPEGs -> DrivingForward-SF splats -> chase view 7.5 m behind, 2.4 m up (--clean culls) -> RGB + alpha |
| CPU | launcher | reads each tick from shared memory, coverage = alpha >= 0.10, pastes our car sprite, hands the frame to the encoder |

How the frames move:
- **Camera:** the JPEG bytes of the drive sit in memory, like a camera driver's buffer. A tick's six images are decoded only once they exist in real time.
- **Front end:** it decodes (OpenCV, 4 threads, checked identical to Pillow), runs the 90 ms splat path, and writes RGB + alpha into a 16-slot ring in `/dev/shm`. It announces each tick on a pipe.
- **Bounded queues:** a ring slot is reused only after the launcher has read it. Control frames go to the encoder through a queue of at most 24. Between model stages, the 18:00 queues of at most 6.
- **One clock** (CLOCK_MONOTONIC) is shared by all processes. Delay = time on screen minus the camera exposure time.

Two ways of picking the camera images (each drive ran both, plus the saved controls as a reference):
- **latest** (the real-car run, used for the videos): at each 10 Hz tick, each camera's newest exposure at or before the tick. The tick is ready at the tick itself.
  - The six images are up to about 80 ms apart (nuScenes cameras run at 12 Hz).
  - Delays are also given from the oldest of the six.
- **manifest:** the same six JPEGs the saved controls used (the nearest exposure, up to 50 ms after the tick). The tick is ready when the last of the six is exposed.
  - This is the one to compare with the saved controls.
- **saved:** the saved controls (`runs/realook/native832/ffgs-832x480`), released at the real exposure times through the same launcher. This is the reference.

The 6 ticks (0234) / 13 ticks (0043) that the offline renders also skip get a black control, as in the saved data.

## Timing, run 2 (job 3774520, 6 CPUs) — the main result

| drive / control | new fps | advance every p50 / p95 | camera->screen, oldest of 8 (p50 / p95) | newest of 8 | first picture | front end GPU per tick p50 / p95 | tick ready -> splats ready p50 / p95 | tick ready -> at the encoder p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| 0234 saved controls | 10.7 | 777 / 868 ms | 3.25 / 3.74 s | 2.53 / 3.03 s | 5.20 s | - | - | - |
| 0234 saved, repeat | 10.7 | 769 / 879 ms | 3.33 / 3.90 s | 2.60 / 3.18 s | 5.32 s | - | - | - |
| 0234 live, manifest JPEGs | 10.8 | 788 / 880 ms | 3.42 / 4.03 s | 2.73 / 3.31 s | 5.48 s | 85 / 93 ms | 132 / 172 ms | 146 / 184 ms |
| **0234 live, latest exposure** | **10.8** | 794 / 853 ms | **3.43 / 3.96 s** (from the oldest of the 6 exposures: 3.51 / 4.00) | 2.73 / 3.26 s | 5.40 s | 86 / 93 ms | 127 / 147 ms | 142 / 165 ms |
| 0043 saved controls | 11.2 | 762 / 890 ms | 3.34 / 3.91 s | 2.62 / 3.15 s | 5.42 s | - | - | - |
| 0043 live, manifest JPEGs | 11.2 | 778 / 873 ms | 3.51 / 4.05 s | 2.79 / 3.30 s | 5.57 s | 85 / 91 ms | 127 / 162 ms | 141 / 172 ms |
| **0043 live, latest exposure** | **11.2** | 791 / 830 ms | **3.46 / 4.03 s** (from the oldest exposure: 3.53 / 4.10) | 2.76 / 3.28 s | 5.52 s | 87 / 93 ms | 125 / 143 ms | 139 / 156 ms |

- **"new fps"** is the whole-drive average, including the 17-frame first window, so it reads above 10. In steady state it is the camera's 10 fps: one 8-frame advance every 0.8 s. The advance gaps above follow the camera's own exposure jitter.
- **Model stages** (compute only, p50): encode 556-572 ms; steps 472-498 ms each; Wan decode 473-483 ms. This is the same as the 18:00 pipeline alone, so the front end next door does not slow it.
- **Queues** (all bounded, none grew):
  - between model stages: 1 window at most;
  - front-end ring: 1 of 16 slots;
  - encoder input queue: at most 10-12 of 24 frames. Frames wait there for their window, which is normal.
  - The front end started each tick 25-28 ms after its images existed (p50; max 65 ms).
  - Sprite paste + coverage in the launcher: 11 ms per tick.
- **GPU memory per process** (peak, nvidia-smi, including the CUDA context and cache):

  | GPU | process | memory |
  |---|---|---|
  | 0 | encode | 7.1 GiB |
  | 1-3 | denoise steps | 5.7 GiB each |
  | 4 | Wan decoder | 14.6 GiB |
  | 5 | front end | 9.9 GiB (torch allocates 1.1 GiB; the rest is cuDNN workspaces, graph pool and context) |

  Torch's own peaks: encode 5.9, steps 4.1, decoder 11.8 GiB.
- **Where the 3.4 s goes** (live, oldest of 8):
  - about 0.7 s waiting for the newest of the 8 frames;
  - about 0.14 s front end + hand-over;
  - about 2.6 s pipeline (encode about 0.56 s + 3 steps about 0.49 s each + decode about 0.48 s, plus queue hand-overs).

## Timing, run 1 (job 3774500; only 2 CPUs free on the node, kept for the record)

| drive / control | new fps | advance every p50 / p95 | camera->screen, oldest of 8 (p50 / p95) | newest of 8 | first picture | front end GPU per tick p50 / p95 | tick ready -> splats ready p50 / p95 | tick ready -> at the encoder p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| 0234 saved | 10.8 | 771 / 881 ms | 3.37 / 3.93 s | 2.65 / 3.21 s | 5.34 s | - | - | - |
| 0234 live, manifest | 10.2 | 799 / 964 ms | 4.72 / 4.92 s | 3.99 / 4.22 s | 5.92 s | 96 / 112 ms | 526 / 581 ms | 665 / 1134 ms |
| **0234 live, latest** | **9.9** | 867 / 991 ms | **4.95 / 5.24 s** (from the oldest of 6 exposures: 5.00 / 5.29) | 4.26 / 4.54 s | 5.85 s | 105 / 122 ms | 555 / 627 ms | 663 / 798 ms |
| 0043 saved | 11.3 | 753 / 863 ms | 3.39 / 4.00 s | 2.66 / 3.24 s | 5.51 s | - | - | - |
| 0043 live, manifest | 11.3 | 757 / 931 ms | 3.93 / 4.52 s | 3.26 / 3.77 s | 6.02 s | 99 / 123 ms | 331 / 517 ms | 406 / 603 ms |
| **0043 live, latest** | **10.4** | 800 / 998 ms | **4.31 / 4.58 s** (from the oldest exposure: 4.37 / 4.68) | 3.62 / 3.96 s | 5.88 s | 104 / 118 ms | 335 / 561 ms | 591 / 1079 ms |

- **"new fps"** is the average over the whole drive, including the 17-frame first window, so it reads a little above 10. Steady state is the camera's 10 fps: one 8-frame advance every 0.8 s.
- **Model stages** (compute only, p50):
  - encode 578-624 ms (slower than the 556 ms at 18:00, because the CPUs were shared);
  - steps 473-495 ms each;
  - Wan decode 478-519 ms.
- **Queues:**
  - between model stages: at most 1 window (2 once, at the decoder);
  - front-end ring: at most 6 of 16 slots;
  - encoder input queue: at most 9-11 of 24 frames. It fills while frames wait for their window, then empties.
  - The front end's lag grew over the first ~5 s to about 0.45 s, then stayed flat. It is bounded by the 4 decode buffers, and nothing is dropped.
- **Why run 1 is slower:** the job got only 2 CPUs for 7 busy processes.
  - The splat pass took 96-105 ms per tick on the GPU, against 88 ms in the warm-up with the same code. That is right at the 100 ms tick budget, so a small backlog built up.
  - The launcher's sprite paste + coverage took 90 ms per tick on the starved CPU.
  - Run 2 has 6 CPUs and a sprite paste limited to the car's box (bit-identical, checked). Its output frames are bit-identical to run 1's; only the timing changed.
- **GPU memory per process** (peak, nvidia-smi, including the CUDA context and cache):
  - encode 7.1 GiB;
  - each denoiser 5.7 GiB;
  - Wan decoder 14.6 GiB;
  - front end 9.9 GiB (torch itself allocates only 1.1 GiB; the rest is cuDNN workspaces and the graph pool).
- **Where the delay comes from** (live, latest, 0234):
  - about 0.7 s waiting for the newest of the 8 frames;
  - about 0.55 s front end incl. its backlog;
  - about 0.1 s launcher + hand-over;
  - about 2.6 s pipeline (encode + 3 steps + decode, about 0.5-0.6 s each);
  - plus the advance gaps.
  - With the saved controls the front-end part is zero: 3.4 s.

## Controls: front end vs the saved ones (manifest JPEGs, accepted frames)

| drive | mean RGB difference | pixels that differ at all | pixels off by more than 8 | alpha mean / max difference | coverage pixels flipped (of 399,360) | identical frames |
|---|---|---|---|---|---|---|
| 0234 (179 frames) | 0.068 / 255 | 5.6% (22,199 per frame) | 59 per frame | 0.0005 / 0.98 | 61 per frame (max 115) | 0 |
| 0043 (96 frames) | 0.072 / 255 | 6.0% (23,963 per frame) | 51 per frame | 0.0005 / 0.98 | 56 per frame (max 138) | 0 |

- Why they differ:
  - The saved controls were rendered on a 2080 Ti, which has no TF32.
  - The live front end runs on an A6000 with TF32, as benchmarked in `fast-frontend.md`.
  - Most "different" pixels are off by 1 level. A few dozen pixels per frame flip where a splat crosses a cull or alpha threshold.
- So no window is bit-identical, and the output cannot equal the saved-control run exactly. It matches it at about 38-39 dB (MAE 1.0-1.1), which is not visible.
- The **latest** pick uses different JPEGs, up to 80 ms older per camera. Its output differs from the saved-control run at 20-21 dB (MAE 10-11). That is the usual "same street, different details" level, as with replay vs offline.

**Exactness of the live plumbing:**
- Inputs: `check-inputs` builds every window the way the live encoder does (per-tick sprite paste + stacking) from the saved controls. All 22 windows (0234) and 13 (0043) are byte-identical to what the 18:00 pipeline encoded.
- CPU self-test, tiny models, 5 processes + a stand-in front end: the live path's latents and frames equal the serial replay exactly, for both the saved and the front-end path.
- The live run is repeatable: the saved-control output is bit-identical run twice in one job (22 of 22 windows, 185 of 185 frames), and between run 1 and run 2 on both drives.
- Against the 18:00 job's frames: not bit-identical (39.8 / 40.1 dB, MAE 0.96 / 0.98, first difference in window 0), with the same inputs and the same code.
  - In that job the "fast" setup ran after the eager setup in the same processes (compile, LoRA merge). Its numbers are the odd ones out.
  - The difference is rounding level and not visible (the fast-vs-eager gap there was 37 dB).

## Look (I looked at 6 stills of the live "latest" run and seam strips from the MP4s; run 2's frames are bit-identical to run 1's)

- **scene-0234 t089:** crossing scene.
  - The model draws the crosswalk, the pedestrians at the corner, the parked dark sedan and the white trucks in the distance, all where the splats have them.
  - Curbs and markings are continuous.
- **scene-0234 t137:** straight road.
  - Double yellow line continuous.
  - Parked cars on both sides sharp and real-looking, the truck ahead, brick buildings.
  - Cars match the splat cars.
- **scene-0043 t057 / t081:** Singapore road.
  - Red/white barriers, turn arrows and road text drawn.
  - The dark car ahead stays dark and sharp, and the pedestrian bridge is there.
- **Our car:** stays sharp and unchanged in every frame.
- **No invented cars seen.**
- **Seams:**
  - The 0.8 s step shows as a mild texture shimmer.
  - 0043 around t55-57 still has the faint orange line across the road, the known streaming oddity.
  - 0234 near t89: a pole at the right edge ghosts for a frame.
  - No cuts or jumps.
- **Measured** (flicker / seam-over-other / sharpness):
  - live latest 12.28 / 1.31 / 12.89 (0234) and 13.83 / 1.22 / 13.62 (0043);
  - the 18:00 pipeline 12.24 / 1.29 / 12.89 and 13.76 / 1.28 / 13.75.
  - So the live front end does not add flicker.
- **scene-0043 t025:** yellow box junction and lanes drawn, dappled shade.
  - The car ahead is drawn as a grey SUV where the splats show a darker car. Same place and size, the colour is off.
- **The left panel** is the real CAM_FRONT image, centre-cropped. It is the driver's view, not the chase view, so the framing differs on purpose.

## Files

- MP4s (three panels with big labels: "Front camera (real)", "3D splats (live)", "Our model (live)", plus a green camera->screen / fps readout in the corner):
  - `pulled/realook/live_e2e/videos/scene-0234_fe_latest_3panel.mp4`
  - `pulled/realook/live_e2e/videos/scene-0043_fe_latest_3panel.mp4`
  - also `_fe_manifest_3panel.mp4` for both drives.
- Stills:
  - `pulled/realook/live_e2e/videos/scene-0234_fe_latest_t049.jpg`, `_t089.jpg`, `_t137.jpg`
  - `pulled/realook/live_e2e/videos/scene-0043_fe_latest_t025.jpg`, `_t057.jpg`, `_t081.jpg`
  - same names for `fe_manifest`.
- Numbers: `pulled/realook/live_e2e/{timing.json, summary.md, gpu_mem.csv, frontend.log}`. The input check is `check_inputs.json` on mlp.
- Run 1 (2 CPUs): `pulled/realook/live_e2e/cpu2_job3774500/`.
- Code: `scripts/live_e2e.py`, `scripts/live_e2e_frontend.py`, `slurm/live_e2e.sh`.
  - On mlp: `scripts_e2e/`, with copies of the 18:00 pipeline code and the fixed `scripts_fast5` front end.
  - Outputs: `runs/realook/live_e2e/`.
- Commands:
  - `bash slurm/live_e2e.sh setup | selftest | submit` (`E2E_CPUS=6` by default);
  - `python scripts/live_e2e.py check-inputs`.

## Caveats / what is left

- The front end has about 13% headroom at 832 (86 ms per 100 ms tick), but **it needs the CPUs**. With 2 CPUs (run 1) it slipped to 96-105 ms and the delay rose to 4.3-5.0 s.
  - fp16 (80 ms, small cull flips) would add headroom.
- Frames are pasted with our car and the coverage threshold on the CPU in the launcher. Bit-identical to the offline path, but not free.
- The ticks the offline data marks as bad are fed black, to match the saved controls. A real car would render them.
- Delay is about 3.4 s from camera to screen, almost all of it the 3-step model pipeline plus waiting for 8 frames. A shorter delay needs fewer frames per advance or fewer steps, not a faster front end.
