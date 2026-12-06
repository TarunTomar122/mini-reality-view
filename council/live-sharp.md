# Making the live model sharp

Goal: the one-frame-at-a-time live model (832×480, one A6000, no lookahead) should look as sharp and colourful as the
offline CausVid renderer, without losing what already works: it follows the splat input, it does not drift, and it
draws the shadow under our car.

Starting point: the scale run's main arm at update 150 ("main@150"). Every arm below continues it exactly (same
weights, optimizer state and random draws), so arms trained to the same update saw the same training drives in the
same order. The plain continuation ("cont") is the control for the 50-update arms; main@300 is the control for the
100-update arms. Code: `scripts/live_distill.py` (training terms), `scripts/live_sharp_eval.py` (sharpness, colour and
weave scores), `scripts/live_weave.py` (inference-only tests), `slurm/realook_live_sharp.sh`. Cluster copies in
`scripts_sharp/`; runs in `runs/realook/live_sharp/832x480/`; local copies in `pulled/realook/live_sharp/`.

## What was wrong

Measured on the 10 held-out drives (late third of each drive), main@150 against the offline model:

- **Colour.** Saturation 0.71× the offline model's on splat-covered areas and 0.53× in the gaps.
- **Edges.** Only 0.48 of the offline model's edge contrast survives at its strongest edges on covered areas, and 0.12
  in the gaps. Total fine detail is about the same as the offline model's, but it sits in the wrong places.
- **The weave.** This is what the owner called "grainy and noisy". It is a regular stipple over the parked cars and
  trees, clean on the road and our car. In a frequency spectrum it is a set of sharp peaks at 4, 8 and 16 px: the
  model's latent grid. Worst peak on scene-0234: 20.8 for main@150 against 3.9 for the offline model.

Tests run without training, to find where the weave comes from:

| Test | Result | Verdict |
|---|---|---|
| Same latents decoded by the streaming and the full Wan decoder | identical (0.16/255) | not the decoder |
| Copy of the splat input's grain? | the grain lines up with the control at only 0.04 | not copying |
| A third, lower-noise denoising step | grain energy up (7.8 → 8.3) | not leftover noise |
| 4 denoising steps instead of 2 | worse (worst peak 20.9 → 28.3) | not the step count |
| Final-step VACE hint 1.0 instead of 1.3 | small change; scale 0 destroys the picture | not mainly the hint |
| Before vs after the first cache eviction | stronger before | not the eviction |
| Update 0 (before any distillation) | already present | inherited from the warm start |

So the weave is in the latents the model predicts. Every training loss averages over 2×2 or 4×4 latent cells, so
nothing tells the model what each single cell should be.

## Arms

| Arm | From → to | What it adds | Verdict |
|---|---|---|---|
| cont | main@150 → 200 | nothing (control) | colour and edges a little better than main@150 |
| full | main@150 → 200 | per-cell teacher match on covered cells, final step | small, consistent gain over cont; weave barely moves |
| chroma | main@150 → 200 | decoded colour statistics vs teacher | small colour gain, no sharpness change |
| combo | full@200 → 300 | full + chroma at weight 1 | better colour; weave unchanged; **fails** the strict shadow gate |
| grain | full@200 → 300 | + latent roughness per block | removes the fine weave but makes a strong 16 px diagonal lattice: **rejected** |
| tex01 | main@150 → 200 | decoded texture loss, weight 0.1 | weave down, cars crisper, colour up; **passes all gates** |
| tex03 | main@150 → 200 | decoded texture loss, weight 0.3 | weave down more, cars crisper still; **fails** strict shadow on one drive (0101: 0.47 of the offline shadow, gate 0.50) |

The texture loss decodes the model's final-step estimate and the teacher latent with a small differentiable decoder.
Per image tile it then matches how much of the picture's fine detail sits at the 4, 8 and 16 px repeats, in every
direction. It does not ask for pixel alignment, so it cannot win by blurring. Astra found a bug in the first version:
that decoder ran without its memory of the previous frames, so it did not see exactly what the deployed decoder shows.
tex01 and tex03 ran with that bug; the fix is commit f80aa4b, not yet run.

## Numbers

Held-out (10 drives), late third:

| | main@150 | cont@200 | tex01@200 | tex03@200 |
|---|---|---|---|---|
| Edge contrast kept, covered / gaps | 0.48 / 0.12 | 0.53 / 0.16 | 0.63 / 0.20 | 0.66 / 0.21 |
| Saturation vs offline, covered / gaps | 0.71 / 0.53 | 0.77 / 0.58 | 0.82 / 0.74 | 0.87 / 0.83 |
| Swaps (40) | 40/40 | – | 40/40 | 40/40 |
| Swap preference margin | 17.5 | – | 18.6 | 19.0 |
| Contact shadow, mean (offline 65.5) | 50.8 | – | 59.1 | 59.6 |
| Weakest drive's shadow vs offline (gate 0.50) | 0.61 | – | 0.60 | **0.47** |
| Late covered MAE (offline 31.4) | 25.7 | – | 27.4 | 27.2 |

tex01 on scene-0234 / 0043 (two seeds): covered MAE 31.1 / 29.8 (gates 40.7 / 39.6), causality and control swaps pass,
contact shadow 94.0, 93.1 / 71.6, 65.7 (offline 90.8, 98.1 / 88.4, 68.2).

scene-0234 weave, late third (offline: worst 3.9, mean 1.7):

| | worst peak | mean | 16 px diagonals |
|---|---|---|---|
| main@150 | 20.8 | 6.5 | 6.3 / 8.1 |
| cont@200 | 16.2 | 5.7 | 5.5 / 7.8 |
| tex01@200 | 12.2 | 4.5 | 4.0 / 5.3 |
| tex03@200 | 13.0 | 4.0 | 2.8 / 3.1 |

Covered MAE rises a little as the picture moves toward the offline model, which itself scores 31.4 on this measure.

## Rescore with the reviewed scorer (correction)

Astra's review added a region rule to the weave search: tiles touching our car are left out, and covered and hole tiles
are searched separately. Rescored on the same late-third frames (10 held-out drives at seed 0):

| Held-out mean | cont@200 | tex01@200 | offline |
|---|---|---|---|
| Weave, mean of the 12 fixed peaks | 5.67 | 5.93 | 2.01 |
| Strongest repeat, covered tiles | 5.28 | 5.00 | 4.05 |
| Strongest repeat, hole tiles | 13.6 | 22.8 | 5.68 |
| Edge contrast kept, covered | 0.53 | 0.63 | – |
| Saturation vs offline, covered | 0.78 | 0.83 | – |

So tex01 is crisper and more colourful on covered areas and cars, but it made the weave in the gaps stronger, on 9 of
10 drives. The earlier scene-0234-only reading overstated it: **tex01 is not a grain fix.** The first texture loss
decoded each plane without the decoder's memory of the previous frames, which is the bug Astra found. The corrected
run (texhist005: weight 0.05, decoder with history, everything else as tex01) is training now.

## The corrected texture arm (texhist005)

main@150 → 200, texture weight 0.05, with the decoder's memory of previous frames (the bug fix), everything else as
tex01. Same held-out frames:

| Held-out mean | cont@200 | tex01@200 | texhist005@200 | offline |
|---|---|---|---|---|
| Weave, mean of the 12 fixed peaks | 5.67 | 5.93 | 6.66 | 2.01 |
| Strongest repeat, covered tiles | 5.28 | 5.00 | 5.38 | 4.05 |
| Strongest repeat, hole tiles | 13.6 | 22.8 | 42.8 | 5.68 |
| Edge contrast kept, covered | 0.53 | 0.63 | 0.63 | – |

**Verdict: fails, not extended.** It has more weave in the gaps than both cont and tex01 on every held-out drive; the
4.4 px repeat there has about 4× cont's power. The side cars look as crisp as tex01's. Likely reason: the small
decoder used inside the loss is not a faithful stand-in for the real one at these fine repeats (it shows a stronger
weave on the teacher's own pictures, 12.3 vs 7.8 on scene-0014), so matching its statistics pushes the model the wrong
way under the real decoder. Proposed next check: score the same latents through both decoders.

## Where the measured "gap weave" actually is

On held-out 0016 and 0104, 133 of the 134 gap tiles the reviewed search uses are the road band under the chase camera.
The gap score therefore mostly measures a faint 4.4 px repeat on that smooth road. The stipple the owner sees, on
trees and parked cars, sits in the upper covered or mixed tiles, where that search scores the live model about the
same as the offline model (3.6 vs 3.7). Only the fixed 4 px diagonal score on the side strips shows the defect clearly
(about 15-16 against the offline model's 2.8).

A gap-only filter that finds and subtracts the located repeats on the displayed frames (`scripts/live_gap_filter.py`)
cut the gap score from 22-33 to 8-14 with edges and flicker unchanged, but changed at most 7 levels and looked the
same: dropped.

## Demo checkpoint now (revised after Astra's review of c3367fd)

**tex01@200** stays the live-demo model. What can be claimed: **tex01 improves detail** (edge contrast kept on covered
areas 0.63 vs 0.53 for the plain continuation; plates, rear windows and tail lights separate more clearly). **No overall
stipple improvement has been demonstrated**: on the held-out side strips (worst of the 12 fixed weave peaks, paired over
the 10 drives) cont scores 18.02 and tex01 17.68 (difference -0.34, 95% interval -1.40 to +0.83: no real change), while
**texhist005 makes it worse** (25.66, difference +7.63, interval +3.43 to +11.64); the offline model scores 5.88.
cont@200 stays the control for weave experiments. The "133 of 134 gap tiles are road" count is from the two inspected
drives (0016, 0104) only.

Next measure (code ready, waiting for review before any job): the **primary viewer measure** (`scripts/live_viewer_tiles.py`).
32 px tiles in the outer 256 px of each side, rows 160-415, labelled foliage or parked vehicle on the offline
reference frames and frozen before any checkpoint is scored; the two 4 px diagonal repeats measured as absolute power
and as peak-to-neighbour ratio on identical tiles for every arm and the offline model, per drive, paired, equal weight
per drive. The two-decoder check (`scripts/live_decoder_pair.py`) now uses the deployed decode for the teacher too,
float tiny-decoder RGB with training's per-plane reduction, and keeps per-tile records.

The gap filter stays out of live use: it chooses its frequencies from the same drive's teacher and future frames, and
its feathering alters covered pixels.

## Pre-registration of the viewer measure (2026-12-06 01:12 UTC, before any checkpoint is scored)

Frozen tile list `runs/realook/live_sharp/832x480/viewer05/tiles.json` (sha256 9283a931...d652fb; freeze job 3776133,
code c0b9a86 from the hash-verified `scripts_sharp_viewer05`), taken from the offline teacher's late-third reference
frames on the ten held-out drives: 5,004 tiles, 747 foliage and 4,257 vehicle.

| Drive | Foliage | Vehicle |
|---|---|---|
| 0014 | 444 | 0 |
| 0099 | 45 | 1039 |
| 0016 | 174 | 23 |
| 0108 | 0 | 256 |
| 0102 | 8 | 683 |
| 0107 | 61 | 509 |
| 0103 | 0 | 321 |
| 0101 | 2 | 468 |
| 0105 | 0 | 591 |
| 0104 | 13 | 367 |

Contact sheets (12 random tiles per class): `pulled/realook/live_sharp/viewer05/contact-vehicle.png`, `contact-foliage.png`.
Vehicle labels look solid (cars, vans, a bus; about 10 of 12 clearly on a vehicle); about 4 of the 12 foliage samples
are mislabelled (car body, headlight area, pavement).

Decision, fixed now:
- **Primary class: vehicle** (9 drives, 4,257 tiles).
- **Secondary class: foliage**, reported twice: over all 7 drives that have foliage tiles, and with scene-0014
  (59% of the foliage tiles) left out. No conclusion is drawn from foliage if fewer than 3 drives with at least 20
  foliage tiles remain; that is then stated instead.
- Measures: absolute power and peak-to-neighbour ratio at both 4 px diagonal bins, equal weight per drive within each
  class, paired differences against cont@200, 95% paired Student-t interval over the drives.
- The offline reference itself shows some diagonal weave on a couple of car bodies (0107 t73, 0099 t75), so arms are
  compared with cont, not with an absolute level.
- Arms: cont@200 (with a bitwise rerun check), tex01@200, texhist005@200; main@300 optional. Then the paired
  tiny/Wan decoder check on scene-0014 (foliage only, it has no vehicle tiles) and scene-0104 (the vehicle pair result
  rests on this drive alone).

## Viewer measure result (2026-12-06 02:18 UTC)

Scores: jobs 3776153 (cont, bitwise rerun of scene-0014 identical: frames and latents), 3776168 (tex01), 3776191
(texhist005), 3776223 (main@300); all on the frozen 5,004 tiles, seed 0, code c0b9a86. Differences are arm minus
cont, mean over drives with a 95% paired Student-t interval; "power" is log10 of the absolute power at the 4 px
diagonal bin (-0.2 is about 37% less), "ratio" is the peak over its neighbours.

**Vehicle (primary, 9 drives, 4,257 tiles)**

| vs cont@200 | D1 power | D2 power | D1 ratio | D2 ratio |
|---|---|---|---|---|
| tex01@200 | -0.195 [-0.231, -0.159] | -0.177 [-0.201, -0.152] | +0.016 [-0.087, +0.119] | +0.121 [-0.024, +0.265] |
| texhist005@200 | -0.190 [-0.232, -0.147] | -0.130 [-0.186, -0.074] | +0.054 [-0.107, +0.214] | +0.068 [-0.070, +0.205] |
| main@300 | +0.014 [-0.013, +0.042] | -0.052 [-0.084, -0.021] | +0.119 [+0.019, +0.219] | +0.012 [-0.044, +0.069] |
| offline teacher | -0.277 [-0.448, -0.105] | -0.122 [-0.298, +0.053] | -0.222 [-0.358, -0.086] | -0.077 [-0.159, +0.004] |

Both texture arms lower the 4 px diagonal power on vehicles on every one of the 9 drives (D1 by 0.13-0.27 log10), but
the peak ratio does not fall: the repeat gets quieter together with its surroundings, it does not stand out less. The
offline model is lower on both. main@300 is slightly more peaked than cont.

**Foliage (secondary).** All 7 drives: tex01 D1 power -0.290 [-0.493, -0.086], ratios not distinguishable from cont;
texhist005 D1 power -0.235 [-0.527, +0.056], D2 power -0.124 [-0.205, -0.042]. Without scene-0014 (6 drives; 3 have at
least 20 foliage tiles, so the pre-registered minimum is just met): tex01 D1 power -0.311 [-0.556, -0.067]; texhist005
D2 power -0.107 [-0.196, -0.019]; no ratio difference is distinguishable for either arm.

**Two-decoder check** (job 3776235; scene-0014 foliage 444 tiles, scene-0104 vehicle 367 tiles; teacher and both
checkpoints decoded by the streaming Wan decoder and by the tiny decoder with history):

| texhist005 vs cont | 0014 Wan | 0014 tiny | 0104 Wan | 0104 tiny |
|---|---|---|---|---|
| training texture loss | 3.51 -> 2.55 | 4.36 -> 2.74 | 2.30 -> 2.08 | 2.80 -> 2.04 |
| D1 power | +0.42 -> +0.25 | -0.12 -> -0.26 | +0.44 -> +0.24 | +0.11 -> -0.15 |
| D1 ratio | 1.07 -> 1.41 | 0.88 -> 0.99 | 1.02 -> 1.32 | 0.92 -> 0.84 |

Decision key: on power, both decoders agree on both drives that texhist005 is lower, and the ten-drive Wan result
agrees. On the peak ratio the drives split: on 0014 both decoders show texhist005 more peaked despite a lower texture
loss (points to the objective), on 0104 the tiny decoder says less peaked and Wan says more (points to the decoder). So
by the pre-agreed key the diagnosis is **open**; a third vehicle-rich pair drive (0099 or 0105) would settle the
ratio question. Crop sheet: `pulled/realook/live_sharp/viewer05/crops-0104-vehicle-offline-cont-tex01-texhist005.jpg`
(the 0104 white van: cont shows strong wavy diagonal streaks; tex01 and texhist005 are cleaner and whiter but the
streaks remain; the offline model is clean).

## Final result (2026-12-06 02:32 UTC)

All numbers below come from the reviewed code (c0b9a86, hash-verified `scripts_sharp_viewer05`) on the frozen tiles
(`viewer05/tiles.json`, sha256 9283a931...d652fb), seed 0, with bitwise rerun checks passing in every job that ran one.
Vehicle is the pre-registered primary class. "Power" is log10 of the absolute luminance power at a 4 px diagonal
repeat in a 32 px tile (-0.2 is about 37% less); "ratio" is that power over its neighbouring frequencies (how much the
repeat stands out). D1 and D2 are the two diagonals.

### 1. Vehicle tiles (primary): 9 drives, 4,257 tiles

Mean over drives (cont@200 absolute; others as difference to cont, 95% paired Student-t, 9 drives, 4,257 tiles):

| | D1 power | D2 power | D1 ratio | D2 ratio |
|---|---|---|---|---|
| cont@200 (level) | +0.445 | -0.017 | 1.057 | 0.928 |
| tex01@200 | -0.195 [-0.231, -0.159] | -0.177 [-0.201, -0.152] | +0.016 [-0.087, +0.119] | +0.121 [-0.024, +0.265] |
| texhist005@200 | -0.190 [-0.232, -0.147] | -0.130 [-0.186, -0.074] | +0.054 [-0.107, +0.214] | +0.068 [-0.070, +0.205] |
| main@300 | +0.014 [-0.013, +0.042] | -0.052 [-0.084, -0.021] | +0.119 [+0.019, +0.219] | +0.012 [-0.044, +0.069] |
| offline | -0.277 [-0.448, -0.105] | -0.122 [-0.298, +0.053] | -0.222 [-0.358, -0.086] | -0.077 [-0.159, +0.004] |

Per drive (difference to cont@200; D1 power / D2 power ; D1 ratio / D2 ratio):

| drive | tiles | tex01@200 | texhist005@200 | main@300 | offline |
|---|---|---|---|---|---|
| 0016 | 23 | -0.20 / -0.16 ; +0.13 / +0.58 | -0.31 / +0.05 ; -0.31 / +0.51 | +0.06 / +0.01 ; -0.13 / +0.12 | -0.05 / +0.35 ; -0.43 / -0.03 |
| 0099 | 1039 | -0.20 / -0.17 ; +0.06 / +0.13 | -0.17 / -0.18 ; +0.37 / -0.01 | +0.01 / -0.06 ; +0.27 / +0.08 | -0.54 / -0.39 ; -0.12 / -0.05 |
| 0101 | 468 | -0.17 / -0.19 ; +0.10 / +0.11 | -0.12 / -0.18 ; +0.13 / +0.09 | +0.01 / -0.08 ; +0.27 / -0.02 | -0.50 / -0.31 ; -0.25 / -0.07 |
| 0102 | 683 | -0.22 / -0.17 ; -0.06 / +0.05 | -0.22 / -0.15 ; -0.11 / -0.02 | -0.03 / -0.10 ; +0.24 / -0.05 | -0.20 / -0.14 ; -0.40 / -0.10 |
| 0103 | 321 | -0.13 / -0.24 ; +0.07 / +0.01 | -0.21 / -0.18 ; -0.00 / +0.05 | -0.00 / -0.10 ; +0.08 / +0.00 | -0.11 / -0.09 ; +0.12 / +0.14 |
| 0104 | 367 | -0.27 / -0.21 ; -0.10 / +0.15 | -0.20 / -0.13 ; +0.31 / +0.12 | -0.03 / -0.08 ; +0.11 / +0.04 | -0.63 / -0.34 ; -0.23 / -0.08 |
| 0105 | 591 | -0.19 / -0.13 ; +0.18 / +0.11 | -0.17 / -0.13 ; +0.13 / -0.00 | +0.04 / -0.00 ; +0.12 / +0.01 | -0.04 / +0.08 ; -0.08 / -0.06 |
| 0107 | 509 | -0.13 / -0.17 ; +0.01 / -0.06 | -0.18 / -0.14 ; +0.01 / -0.05 | -0.01 / -0.05 ; +0.08 / -0.13 | -0.17 / -0.10 ; -0.23 / -0.22 |
| 0108 | 256 | -0.24 / -0.16 ; -0.25 / -0.01 | -0.12 / -0.13 ; -0.05 / -0.08 | +0.07 / -0.01 ; +0.02 / +0.05 | -0.25 / -0.15 ; -0.37 / -0.22 |

### 2. Paired tiny / Wan decoder check, three drives

`texhist005@200` against `cont@200`, both decoded from the same latents by the real streaming Wan decoder and by the
tiny decoder used inside the texture loss (jobs 3776235 and 3776246, bitwise reruns identical):

| drive, class (tiles) | decoder | texture loss | D1 power | D1 ratio | D2 power | D2 ratio |
|---|---|---|---|---|---|---|
| 0014 foliage (444) | Wan | 3.51 -> 2.55 | +0.42 -> +0.25 | 1.07 -> 1.41 | -0.01 -> -0.23 | 0.98 -> 1.06 |
| 0014 foliage (444) | tiny | 4.36 -> 2.74 | -0.12 -> -0.26 | 0.88 -> 0.99 | -0.33 -> -0.50 | 0.80 -> 0.83 |
| 0104 vehicle (367) | Wan | 2.30 -> 2.08 | +0.44 -> +0.24 | 1.02 -> 1.32 | -0.28 -> -0.41 | 0.93 -> 1.05 |
| 0104 vehicle (367) | tiny | 2.80 -> 2.04 | +0.11 -> -0.15 | 0.92 -> 0.84 | -0.26 -> -0.50 | 0.85 -> 0.82 |
| 0099 vehicle (1039) | Wan | 3.34 -> 2.59 | +0.30 -> +0.13 | 1.06 -> 1.43 | -0.08 -> -0.26 | 0.95 -> 0.94 |
| 0099 vehicle (1039) | tiny | 3.76 -> 2.62 | -0.09 -> -0.30 | 0.95 -> 0.91 | -0.17 -> -0.33 | 0.85 -> 0.80 |

Against Astra's decision key:
- **Power:** lower for texhist005 under both decoders on all three drives, and on all 9 drives in the ten-drive Wan
  result. Both decoders agree that the texture loss makes the 4 px repeat quieter.
- **Vehicles, peak ratio (the primary class, both vehicle drives):** the tiny decoder says texhist005 stands out less
  (D1 0.92 -> 0.84 and 0.95 -> 0.91), the Wan decoder says it stands out more (1.02 -> 1.32 and 1.06 -> 1.43). That is
  the "decoder mismatch" pattern on both vehicle drives: what the loss sees through the tiny decoder is not what the
  viewer sees through the real one. Per the key, a full-Wan texture-loss pilot comes back for review (not started).
- **Foliage (0014 only):** both decoders say texhist005 stands out more despite a lower loss, which points at the
  objective rather than the decoder. This is one drive of the secondary class, so it qualifies, not overturns, the
  vehicle finding.

### 3. What a viewer sees

On the live model, parked cars, vans and trees carry a fine diagonal stipple that the offline renderer does not have.
The texture-trained models (tex01, texhist005) make that stipple fainter and the car bodies cleaner and whiter: on the
held-out white van the warped, streaky look of the plain model is mostly gone. But the stipple is still there, just
quieter, and on cars it is about as regular as before; the offline renderer is both quieter and less regular. Training
longer without the texture loss (main@300) makes it slightly more regular. In short: clearer cars, same kind of grain,
not yet the offline look.

### 4. What we did not manage

- The grain is not gone. No arm reaches the offline model's regularity: vehicle D1 ratio cont 1.06, tex01 1.07,
  texhist005 1.11, offline 0.84 (teacher vs cont -0.22 [-0.36, -0.09]).
- The training term the evidence now points to (texture loss through the real Wan decoder) has not been tried; it
  needs a memory check with the backbone resident and Astra's review first.
- Foliage is too thin and too impure for a firm conclusion (7 drives, 59% of tiles on one drive, about a third of
  sampled tiles mislabelled).
- tex03 (stronger texture weight) failed the strict shadow gate on one drive; combo@300 (per-cell + colour) failed it
  too. The texture weight that keeps every gate (0.05-0.1) gives a modest effect.
- Several inference-only ideas did not help: an extra or lower-noise denoising step, 4 steps, a lower VACE hint at the
  last step, a gap-only filter (no visible change; also not valid for live use).
- The first texture loss decoded without decoder memory (a bug found in review) and early weave metrics measured the
  road under our car rather than the cars and trees; the conclusions above use only the corrected, frozen-tile measure.
- The owner video (tex01, scene-0234) was made but not sent, because the grain is not fixed.

## For the owner

Not sent yet; tex01 is the demo checkpoint but not a grain fix (see above). Side-by-side video of tex01 (left "Offline model",
right "Our live model", scene-0234 seed 0):
`pulled/realook/live_sharp/owner/offline_vs_live_tex01_0234.mp4`, with stills at ticks 90, 121 and 150 next to it
(`offline_vs_live_tex01_0234_t090.jpg`, `_t121.jpg`, `_t150.jpg`).

## Verdict so far

The decoded texture loss makes covered areas and parked cars visibly crisper and more colourful (on scene-0234 the
cars get their plates, tail lights and wheels back), but on the held-out drives, with the reviewed scorer, it
strengthened the weave in the gaps, so it is not yet a grain fix. tex01 passes every gate; tex03 (weight 0.3) loses
too much shadow on one drive. The decoder-history-corrected arm (texhist005) made the gap weave worse still, so the
texture loss through the small decoder is not the fix. Next: confirm the proxy mismatch (same latents, both decoders),
then either the same loss through the real Wan decoder or a distribution-level method. Crop sheet: `pulled/realook/live_sharp/crops-0234-cont-tex01-tex03.jpg`.
