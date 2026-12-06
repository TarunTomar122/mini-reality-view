# Mini Reality View

**Follow it live: https://taruntomar122.github.io/mini-reality-view/**

A home-made version of Tesla's "Reality View": six ordinary car cameras in, a photo-real chase view of our car out,
seen from a camera floating behind it. Camera-only: no LiDAR, no HD map at run time.

[![3D Gaussian splats (left) vs our AI model (right). Click to watch the 17 s video](docs/figs/hero_splat_vs_model_0234.jpg)](docs/videos/x/splat_vs_model_0234.mp4)

***▶ [Watch the video (17 s)](docs/videos/x/splat_vs_model_0234.mp4)**: a real Boston junction. Left: what the 3D step
alone builds from the car's cameras. Right: the same moment after our model.*

## Best result: it runs live

![Live end to end: real front camera (left), 3D splats built live (middle), our live output (right)](docs/figs/report_live_e2e_0234.jpg)

**[▶ Live, end to end (Boston)](docs/videos/live_e2e_0234.mp4)** · [Singapore](docs/videos/live_e2e_0043.mp4) ·
[write-up](council/live-e2e.md). Six real camera images in at 10 Hz → live 3D splats → our model → the real-looking
chase view. 10 new frames a second, 3.4 s from camera to screen, 6 A6000 GPUs (1 for the 3D step at 0.09 s, 1 reads,
3 draw, 1 makes pixels), same look as the offline video above. Code: `scripts/live_stream.py` (model pipeline),
`scripts/ffgs_fast.py` (3D step); details in [council/live-stream.md](council/live-stream.md).

> **Side note, current work (paused 6 Dec):** a one-frame-at-a-time version that needs one GPU and no delay. It
> follows the street, works on drives it never trained on and draws our car's shadow. Its flaw is a fine dotted grain
> on parked cars and trees; our best version cuts it by about a third but the offline model is cleaner
> ([grain](council/live-sharp.md), [drift](council/live-drift.md)).

## How it works

![Pipeline: 6 cameras → 3D Gaussian splats → plus our car → our model output](docs/figs/pipeline.jpg)

| Step | What happens | Code |
|---|---|---|
| 1. 3D splats | DrivingForward turns the 6 camera images into 3D Gaussian splats in one pass | `scripts/ffgs_chase.py` (fast: `scripts/ffgs_fast.py`) |
| 2. Chase view | Splats rendered from a virtual camera 7.5 m behind, 2.4 m up, at 832×480; unseen parts stay black | `scripts/ffgs_chase.py --clean` |
| 3. Our car | Our car is placed into that picture and marked "keep" | `scripts/live_egoctl.py` |
| 4. Video model | CausVid (3-step Wan 2.1) + our trained VACE branch fills holes and makes it photo-real; overlapping clips are denoised together, so no jumps | `scripts/live_egoctl.py` |

## How it is trained (and why that works)

![Training: splats from the front camera's spot vs the real frame. Final use: splats from behind the car to our output](docs/figs/train_vs_use.jpg)

The model has one job: rough splat picture in, clean real-looking picture out, **from the same viewpoint**.

- **Training:** splats are built at one moment, then seen from where the **front camera** was ~1.7 s later. The answer
  is the real front-camera frame from that moment: nuScenes is a recording, so it is just a later frame of the same
  drive. Moving cars are left out of the score (red).
- **Final use:** the same splats are seen from the **chase camera** (7.5 m behind, 2.4 m up). No real photo exists
  there, so nothing is checked; we use the output.

The model never sees a chase view in training. It learns the clean-up skill on front-camera views and reuses it
behind the car. We train only a small add-on (LoRA on the VACE branch, 951 clips, 3,000 steps) and plug it into
CausVid, which draws crisp detail in 3 steps. Putting our own car into the input stops the model inventing one.

## Run it

On the cluster (`~/mini-reality-view`, Slurm). Code copies live in `scripts_live3/`; the launcher explains each mode.

```bash
# 1. 832×480 splat controls, then our car sprite (2080 Ti)
sbatch -J mrv-realook-832-ffgs   --gres=gpu:nvidia_geforce_rtx_2080_ti:1 slurm/realook_832.sh ffgs
sbatch -J mrv-realook-832-sprite --gres=gpu:nvidia_geforce_rtx_2080_ti:1 slurm/realook_832.sh sprite
# 2. Render drives with our model (seeds 0 and 1) plus a quality report
bash slurm/realook_live3.sh selftest
bash slurm/realook_live3.sh submit more scene-0396,scene-0285
```

| Piece | Where |
|---|---|
| Our trained VACE branch (LoRA) | `runs/realook/fit-warm3e5/checkpoint-03000.pt` (trained by `slurm/realook.sh train`) |
| Video model | Wan2.1-VACE-1.3B + CausVid bidirectional checkpoint 2 (in `hf/`) |
| Splat controls, 832×480 | `runs/realook/native832/ffgs-832x480/` |
| Fixed starting noise | `runs/realook/noise_seed0_832x480.pt` |
| Outputs | `runs/realook/live_egoctl_more/compare/` |

## Where we ended (6 Dec)

| Goal | Status |
|---|---|
| Real-looking cars | ✅ Done: photographic, no invented cars, checked on 4 drives (offline) and in the live run |
| Steady video | ✅ Done: no jumps between clips |
| Live at 10 fps | ✅ Done end to end on 6 GPUs: 10 frames a second, 3.4 s camera to screen ([write-up](council/live-e2e.md)) |
| Live on one GPU, no delay | ⏸ Paused: works and follows the input, but a fine grain on parked cars and trees remains ([write-up](council/live-sharp.md)) |

Known flaws of the live run: road markings shimmer a little every 0.8 s, a faint streak on one drive, neighbouring
parked cars sometimes merge, painted lettering turns to scribbles.

## More

- [Experiments we tried](docs/EXPERIMENTS.md): every earlier method and why we moved on
- [PROGRESS.md](PROGRESS.md): the full day-by-day log
- Licences: nuScenes and CausVid are non-commercial (research only)
