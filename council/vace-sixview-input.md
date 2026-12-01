# Six-camera input for VACE 1.3B

- Encode each camera independently with the frozen Wan 2.1 VAE. Sim exports 448×252 per camera.
  Keep all pixels and replicate four bottom rows to 448×256 for stride-16 patch alignment.
  Real nuScenes starts at 1600×900 per camera and pads to 1600×912. The chase stays 512×288.
- Keep each camera ID, native intrinsics, camera-to-ego transform and capture timestamps with its clip.
  Sim uses the renderer's scaled first-sample rig and the exact replay clock (tick × 100 ms).
  For real data, use the selected sweep's calibration, exposure timestamp and ego pose to derive rays in tick ego.
- Pack every 2×2 latent patch into 64 features, with a six-value ego-frame ray, four source times in
  seconds relative to clip start and a six-value camera ID. Keep all patches and all five latent time steps.
  The first latent uses frame 0; subsequent latents use four successive frames.
- A learned 80→4096 projection appends camera tokens to the prompt states. Pass these directly as
  `encoder_hidden_states` to the stock transformer, where both VACE and base blocks cross-attend to them.
  Use a blank 96-channel control tensor on the chase latent grid. The adapter needs a fitted checkpoint.
- The stock video path stacks inactive/active VAE latents with a mask at the chase grid; refs add temporal
  slots at that same grid. VACE adds control tokens to chase tokens before attention. Cross-attention
  allows an independent camera sequence length and avoids the pixel loss of chase-sized tiles.

| 17-frame clip | Tokens per camera | All six | Chase queries | BF16 camera states¹ |
| --- | ---: | ---: | ---: | ---: |
| Sim | 5 × 16 × 28 = 2,240 | 13,440 | 2,880 | 0.11 + 0.04 + 0.08 GB |
| Real | 5 × 57 × 100 = 28,500 | 171,000 | 2,880 | 1.40 + 0.53 + 1.05 GB |

¹ Batch one, 4096-wide projected input + 1536-wide embedded input + one block's K/V.
Add ~4.2 GB BF16 transformer weights. These subtotals exclude VAE, other activations and allocator overhead.
Dense attention scores alone would add 0.93 GB (sim) or 11.82 GB (real) per block. Use memory-efficient SDPA.
H200 1g (18 GB) is the sim inference candidate and runs the serial VAE-only check.
H200 3g (71 GB) is the native real inference candidate. Actual peak and fit on either slice are unmeasured.

The check writes a camera-keyed token bundle, a size/PSNR report and lossless sheets at ticks 25, 30 and 35.
Use the sheets to check visible cars, pedestrians and crosswalks at the original pixel scale before fitting.

## Fit and evaluation

From the cluster mirror, run `sbatch slurm/vace_sixview_fit.sh` after checking the account job cap.
The fit uses the dense export's train-only archive and the frozen split. It stores the 80-feature
camera patches and chase latents by training window under `runs/vace_sixview/fit/cache/`.
The VACE block LoRA uses the pilot's rank and targets. The camera projection and LoRA share
the flow-matching objective. Both are saved with the optimizer and sampler states.
Resubmit the same launcher to resume from the latest complete checkpoint.

The fit renders updates 100, 500 and 3,000 with seed 0 on 0468 and 0043, ticks 22–38.
Run `sbatch slurm/vace_sixview_eval.sh 100` after the named checkpoint exists.
The evaluation job uses both fit previews when available, or renders the checkpoint.
It verifies the matched A@20k acceptance masks, scores all three methods with `score_rgb.py`,
and writes per-scene stills, MP4s and `summary.json` under `runs/vace_sixview/eval/step-00100/`.
The 0043 pilot comparison uses the original swap render's 0043 camera RGB and applies 0043's
scoring metadata.

[Diffusers VACE pipeline](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/wan/pipeline_wan_vace.py) · [VACE transformer](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_wan_vace.py) · [1.3B config](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers/blob/main/transformer/config.json) · [nuScenes sensor specs](https://arxiv.org/pdf/1903.11027)
