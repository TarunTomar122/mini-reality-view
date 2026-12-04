# Mini Reality View

**Follow it live: https://taruntomar122.github.io/mini-reality-view/**

A home-made version of Tesla's "Reality View": six ordinary car cameras in, a photo-real chase view of our car out,
seen from a camera floating behind it. Camera-only: no LiDAR, no HD map at run time.

![3D Gaussian splats vs our model](docs/figs/live3_more_0396.jpg)

*Top-left: the real front camera. Top-right: the 3D splat input with our car. Bottom: our output (two noise seeds).
Videos: [Boston junction](docs/videos/live3_egoctl_scene-0234.mp4) ·
[brick street](docs/videos/live3_more_0396.mp4) · [construction zone](docs/videos/live3_more_0285.mp4) ·
[splats vs ours, 17 s](docs/videos/x/splat_vs_model_0234.mp4)*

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

## Where we are (4 Dec)

| Goal | Status |
|---|---|
| Real-looking cars | ✅ Done: photographic, no invented cars, checked on 4 drives |
| Steady video | ✅ Done: no jumps between clips |
| Live at 10 fps (the only goal now) | 🔧 3D step now 90 ms/frame ([write-up](council/fast-frontend.md)). Frame-by-frame model: blur fixed, but it still drifts off the input after a few seconds (next recipe in review); now 0.62 s per 4 frames at 832 (was 1.33; live needs 0.4, [write-up](council/live-speed-832.md)). Backup route: streaming the offline model keeps the full look; 3-GPU pipeline being built for 10 fps ([write-up](council/live-stream.md)) |

Left to fix: neighbouring parked cars sometimes merge, painted lettering turns to scribbles, people get lost now and
then. Next training data: 8,778 clips from nuScenes (front and back cameras, night and rain), plan in
[council/DATA-more-training.md](council/DATA-more-training.md). Live plan: [council/PLAN-realook-live.md](council/PLAN-realook-live.md).

## More

- [Experiments we tried](docs/EXPERIMENTS.md): every earlier method and why we moved on
- [PROGRESS.md](PROGRESS.md): the full day-by-day log
- Licences: nuScenes and CausVid are non-commercial (research only)
