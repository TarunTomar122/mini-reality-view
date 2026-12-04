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

```
6 cameras ─► DrivingForward: one-pass 3D Gaussian splats            (scripts/ffgs_chase.py, fast: scripts/ffgs_fast.py)
          ─► render from a virtual chase camera, 832×480            (7.5 m behind, 2.4 m up; holes left black)
          ─► place OUR car into that picture and mark it "keep"     (stops the model inventing a car there)
          ─► CausVid (a 3-step distilled Wan 2.1) + our trained     (scripts/live_egoctl.py)
             VACE branch: keeps what the cameras saw, fills holes,
             makes it photo-real; overlapping clips denoised
             together so there are no jumps
```

Why it works: our VACE branch, trained on real photos, keeps the model on the real scene. The CausVid backbone draws
crisp, confident detail in only 3 steps. Putting our own car into the input removes the empty slot where the model
used to invent one.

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
| Live at 10 fps | 🔧 3D step now 90 ms/frame ([write-up](council/fast-frontend.md)). A frame-by-frame version is being trained; today it runs about 1 s/frame offline |

Left to fix: neighbouring parked cars sometimes merge, painted lettering turns to scribbles, people get lost now and
then. Next training data: 8,778 clips from nuScenes (front and back cameras, night and rain), plan in
[council/DATA-more-training.md](council/DATA-more-training.md). Live plan: [council/PLAN-realook-live.md](council/PLAN-realook-live.md).

## More

- [Experiments we tried](docs/EXPERIMENTS.md): every earlier method and why we moved on
- [PROGRESS.md](PROGRESS.md): the full day-by-day log
- Licences: nuScenes and CausVid are non-commercial (research only)
