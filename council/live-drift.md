# Live drift at 832×480

Update 0 of the causal CF++ renderer drops visible geometry after the first few seconds. At tick 88, the 0043 render loses the traffic, the orange-and-white barrier line and the marked lanes. On 0234 it loses intersection markings and vehicles. The bidirectional CausVid render retains them.

The original cft2 pilot trained plane 0 with an empty cache. The numbers below are mean absolute RGB errors on covered splat pixels outside the ego sprite, averaged over the two seeds in the late third of each drive. Lower is better.

| Previous pilot | 0234 | 0043 |
|---|---:|---:|
| CausVid reference | 36.07 | 32.78 |
| CF++ update 0 | 45.26 | 46.48 |
| cft2 update 150 | 44.22 | 48.54 |
| cft2 update 300 | 44.84 | 47.56 |
| New rollout target | ≤40.70 | ≤39.60 |

The screen uses 0043 seed 0 through tick 96. At plane 14 (ticks 53–56) and plane 23 (ticks 89–92), it replaces the prior committed KV history with aligned CausVid latents. The live controls, noise schedule, positions and decoder history match between runs. The other-drive test replaces just the four controls at the selected plane. Its errors use pixels covered by both drives, outside the ego sprite. Plane 23 has two scored chunks before tick 96.

Screen jobs are `3773723` (history oracle) and `3773724` (inference arms). Rollout training depends on the history oracle and the 20-sequence data audit.

## Inference screen

| Arm | Late covered MAE | Post-eviction covered MAE | Late frame-to-frame change | Early-to-late luminance | Chunk p95 | Look |
|---|---:|---:|---:|---:|---:|---|
| Update 0 | 43.37 | 40.38 | 7.33 | −30.11 | — | Barrier line and marked lanes absent by tick 36 |
| CausVid | 32.98 | 32.80 | 9.82 | −1.60 | — | Barrier line, lane markings and traffic through tick 96 |
| Sink 1, window 2 | 38.83 | 35.87 | 7.19 | −19.25 | 2,077 ms | Brighter, but the barrier line and marked lanes are absent by tick 36 |
| Sink 0, window 2 | 57.77 | 53.48 | 2.93 | −39.58 | 1,906 ms | Dark and green, with damaged ego detail and missing barrier line by tick 36 |
| Sink 0, window 8 | 67.84 | 59.67 | 1.72 | −63.95 | 4,947 ms | Darkest, with absent marked lanes and barrier line by tick 36 |
| Commit σ 0.05 | 47.72 | 46.78 | 4.86 | −25.94 | 2,301 ms | Dark, generic road with no lane arrows or barrier line by tick 36 |
| Commit σ 0.10 | 45.70 | 47.21 | 4.96 | −27.27 | 2,290 ms | Generic street. A car appears at the left late, with the marked lanes and barriers still missing |
| VACE scale 1.0 after startup | 42.67 | 41.37 | 10.55 | −12.09 | 2,283 ms | Brighter road with the wrong markings and stronger frame-to-frame change |
| Re-anchor every 8 planes | 35.93 | 35.62 | 7.92 | −25.38 | 6,660 ms | Restored the barrier line, lane arrows and several traffic positions. The scenery snaps into place at anchor boundaries |

Post-eviction windows start when each arm first displays a chunk after eviction. Use late MAE for the same-tick comparison. The 1/2 arm closed 44% of the screen gap on MAE and failed the look test. The original screen ran 0/8 as well, even though the 0/2 result showed that removing the sink hurt.

The first screen completed the three history-length arms and ran out of memory in the VAE decoder of the next arm on a slice reporting 16 GiB. The retry moves the cache commit ahead of decode on ordinary planes, releasing the rotated key cache before the decoder allocates its largest workspace. For re-anchoring, the composite uses opacity ≥0.5 on accepted control ticks and the ego sprite. The held-out chase render has opacity and validity masks available as a confidence proxy.

The first three side-by-side videos and stills are in `pulled/realook/live_drift/screen/`.

The oracle recovered the original stitched CausVid latent by rerunning the offline sampler on the same drive. Its decode matched the published CausVid RGB exactly on accepted 0043 frames (MAE 0.0000). The latent prefix is saved on the cluster under `runs/realook/live_drift/causvid-scene-0043-s0.pt`.

Re-anchoring closed 72% of the short-screen late-MAE gap. I selected it for the full-drive rerender. The 0043 screen still has a visible discontinuity at tick 65. In the comparison video the anchor panel changes by 13.35 RGB levels at that cut, versus 5.95 in the control. Video encoding and downsampling apply to both numbers.

The original history-oracle job also hit the slice memory ceiling. The memory-adjusted replay finished generating, then stopped at a 7.58 RGB MAE difference from the published A6000 replay. The subsequent oracle runs both interventions against the same live rollout on one GPU and independently checks the first 17 frames against the deployed sampler on that GPU. The published baseline remains the reference point for the full A6000 rerender.

The first data audit hit the CPU job's 25-minute limit during reads from saxa. The retry samples manifest candidates before opening their pair files and runs on a different teaching node.

The strict audit checked 1,357 rear-camera candidates and accepted three. Those three averaged 0.40% trusted cells at planes 21–24. The tightened sample size came from requiring continuous source exposures even though pairs2 picks a new source offset for each clip. The next audit keeps the target camera and timeline requirements, caps source-offset changes and source-pose jumps, and rejects joins that jump in covered RGB or coverage.

The revised audit passed (3773901). It checked 38 manifest candidates and selected 20 distinct rear-camera training sequences. Thirteen failed target timestamps and five failed the source-join limits. Trusted cells averaged 1.60%, 1.75%, 1.74% and 0.98% in the four training bands. Sixteen trajectories met the late supervision threshold and averaged 1.22% trusted cells at planes 21–24. The inputs come from raw pairs2 frames and are encoded as one causal stream. The independently encoded round-2 latent tensors remain outside the rollout.

The paired H200 replay matched the deployed sampler exactly for the first 17 frames. Its short-screen late covered MAE was 43.28, close to the published A6000 late MAE of 43.37, even though the individual RGB trajectories differed. The same-slice default chunk p95 was 2,275 ms.

## History oracle and rollout decision

All errors below use the first intervention chunk and the common covered pixels outside the ego sprite. The 0043 control is original and the 0234 control is swapped. Each cell is MAE against 0043 / 0234.

| Plane and ticks | Free history, original control | CausVid history, original control | Free history, swapped control | CausVid history, swapped control |
|---|---:|---:|---:|---:|
| 14, ticks 53–56 | 36.04 / 50.80 | 33.15 / 58.98 | 38.37 / 49.98 | 34.12 / 55.78 |
| 23, ticks 89–92 | 45.77 / 58.08 | 34.47 / 60.86 | 46.37 / 57.67 | 35.35 / 59.54 |

At plane 14 the original-control advantage from replacing history is about 2.9 MAE on the first chunk and 1.3 on the next. It is gone by the third chunk. At plane 23 the gains are 11.3 and 7.9 MAE on the two available chunks. The first plane-23 chunk shows the correct orange-and-white barriers, lane text and traffic. With the 0234 input substituted, it still shows that 0043 geometry. The 0234 truck in the plane-14 intervention and the 0234 intersection markings in the plane-23 intervention are both missing in the swap output. Current control had a small effect on the numbers and did not change the scene layout.

The 300-update rollout pilot was withheld because the current-control gate failed. There are no new updates 0, 150 or 300 or A6000 training memory measurements from this pilot. The existing update-0 scores and the proposed numerical gates are in the table above. The data audit passed and the rollout implementation passed the tiny-model optimizer and causal packing checks.

Oracle stills, clips and raw errors are in `pulled/realook/live_drift/oracle-plane14.png`, `oracle-plane14.mp4`, `oracle-plane23.png`, `oracle-plane23.mp4` and `oracle.json`. The next experiment should distill the current-control response of the CausVid teacher and use the same control swap as an early acceptance test.

## Full-drive re-anchor result

Job 3773896 ran all four controls on the A6000. Both drives cleared the numerical gate.

| Drive | Update 0 | CausVid | Re-anchor seed 0 | Re-anchor seed 1 | Re-anchor mean | Gap closed |
|---|---:|---:|---:|---:|---:|---:|
| 0234 | 45.26 | 36.07 | 33.70 | 32.92 | 33.31 | 130% |
| 0043 | 46.48 | 32.78 | 36.56 | 39.37 | 37.96 | 62% |

The look gate failed. The re-anchor renders recover intersection markings and some traffic on 0234 and the barrier line and lane layout on 0043. The cars in the late 0234 parking row remain wrong, and the geometry visibly snaps when an anchor takes effect. At tick 65 on 0043 the downsampled comparison video changes by 13.4 RGB levels for both re-anchor seeds, versus 6.0 for the control. Chunk p95 on the A6000 was about 1.6 seconds across the four renders.

Each seed's side-by-side MP4 and PNG are under `pulled/realook/live_drift/full/` with names `scene-{0234,0043}-seed{0,1}-anchor8-trusted`.

## Teacher distillation

The replacement pilot trains CF++ on its own 25-plane rollouts at 832×480. The teacher bank stores seed-0 latent trajectories from the original joined CausVid sampler. The main bank uses native fixed-rig chase renders at audited training ticks, with the ego sprite marked KEEP. For the photo term, a separate bank keeps the pairs2 rear-camera controls, teacher latents and trusted photos in the same camera pose. Its photo encoder remains continuous through the trajectory, including during prefix swaps.

The layout loss compares pooled teacher and student latents in covered cells. The pool spans four latent cells per axis. Photo flow is restricted to cells trusted across all four frames. The pilot draws photo-aligned updates with probability 20%. In the labelled mismatched-prefix updates (25% probability), the donor comes from a different training drive and the current controls switch at a scored late plane. The later supervision continues to use the teacher for the current drive.

The chase export (3773926) and teacher bank (3773936) are separate from the full re-anchor job. The A6000 trainer can start when the bank has four chase sequences and two photo sequences. It checks a complete rollout through plane 24 with an optimizer step before releasing the pilot.

The first rendered chase sample, scene-0251, shows the expected street and parked and moving vehicles with separate coverage holes. The sample is in `pulled/realook/live_distill/832x480/chase-sample.png`. The bank applies the ego sprite when constructing teacher and student feeds.

The chase job rendered 16 of the 20 audited windows. Four had a camera exposure older than the 190 ms limit. The pilot (3774019) was submitted with five chase labels and six photo labels ready. The teacher job continued to grow the bank after submission.

The teacher bank finished with 32 trajectories (16 native chase and 16 photo-aligned). Its receipt records bf16, VACE scale 1.3 and CausVid timesteps 1000/757/522. The bank finished during the A6000 queue wait, before the first student update.

The A6000 pilot started at 18:00:06 UTC on landonia11, ahead of the 18:37 queue estimate. Deployed trainer code is `56286f2ab57efc04ab5833c18139f9e6d69b35e1` on main. Slurm granted 4 CPUs and 64 GiB of host memory on the single A6000.

### Decision rule for the distillation evals

Use `scripts/live_distill_verdict.py` on the saved checkpoint reports. For each cut and each history, subtract the switched run's error against 0234 from the original-control run's error against the same 0234 pixels. Require a positive drop, at least two RGB levels more improvement than the matched A6000 update-0 drop, and lower error against 0234 than against 0043 after the swap. The visual check still requires the truck and the intersection markings from the swapped drive. Apply this alongside the full-drive MAE, future-control and look gates.

The pilot re-noises the clean target at t=833.33. Deployment re-noises the student's own first estimate. If transfer is weak, grade the second step from that actual student estimate in the next run. The signed layout loss pools across 4×4 latent cells and can cancel displaced edges and narrow markings. If those failures are visible, the next run should add a finer-scale visible-edge or object term. Scale to 128 distinct chase training drives and at least eight fresh eval drives with bidirectional swaps only if the paired swap, late MAE and look gates all pass.

The A6000 probe stepped the optimizer through all 25 planes with a switched photo prefix and backward passes at planes 4, 12, 18 and 24. It took 50.60 seconds and peaked at 17.70 GiB reserved (16.14 GiB allocated). The actual pilot advanced past the probe with the warm weights restored.

The first ten training updates averaged 34.63 seconds (32.01–38.39 s). Peak reserved GPU memory remained 17.70 GiB. All ten drew chase targets, and six drew switched histories. Update 11 drew a photo-aligned target and recorded trusted-photo flow losses at all four scored planes.

## Distillation pilot verdict: update 150

Job 3774019 reached update 150 at about 19:35 UTC and the update-0 eval finished at 19:53. The 2-hour slice ended at 20:00 during the update-150 eval. The trainer caught the stop signal, the launcher requeued the same job, and on restart it skipped training (checkpoint-150 present) and finished the 150 eval at about 20:15. Training to 300 continues in the same job without any setting changed. Reports, grids and MP4s are in `pulled/realook/live_distill/eval/00000/` and `00150/`. The scorer output is in `pulled/realook/live_distill/eval/verdict.json`.

**Late covered MAE** (two seeds, lower is better, gate 40.7 / 39.6):

| Drive | Update 0 | CausVid | Update 150 seed 0 / seed 1 | Update 150 mean | Gate |
|---|---:|---:|---:|---:|---|
| 0234 | 45.26 | 36.07 | 29.07 / 29.71 | **29.39** | pass |
| 0043 | 46.48 | 32.78 | 27.89 / 27.85 | **27.87** | pass |

The student now scores lower than the CausVid teacher on both drives. Part of that is because it follows the splat input more literally than CausVid does (see the look notes), so lower MAE here does not mean it looks better than CausVid.

**Paired control swap** (a5832f9 scorer, 0043 drive with 0234 controls swapped in, error against the 0234 pixels):

| Plane, history | Before swap | After swap | Drop | Update-0 drop | Extra drop | Prefers 0234 by | Pass |
|---|---:|---:|---:|---:|---:|---:|---|
| 14, oracle | 57.65 | 31.04 | 26.60 | 3.18 | 23.42 | 14.80 | yes |
| 14, free | 57.62 | 30.25 | 27.37 | 0.90 | 26.47 | 15.69 | yes |
| 23, oracle | 56.40 | 29.00 | 27.40 | 1.42 | 25.98 | 14.44 | yes |
| 23, free | 53.36 | 28.37 | 24.99 | 0.81 | 24.19 | 15.06 | yes |

Update 0 ignored the swapped control (drop 1-3, and it still preferred 0043 by 6-23 levels). Update 150 follows the new drive: it drops about 25 levels and prefers the 0234 drive by about 15. In `00150/swap-plane14.png` the 0234 white truck and parked row appear in both swap panels. In `swap-plane23.png` the 0234 zebra crossing and pedestrians appear. Faint ghosting of the old 0043 barriers is visible at the left edge of the plane-23 free-history swap. The future-control causality test still passes.

**Look test** (`00150/scene-0234-seed{0,1}.png`, `scene-0043-seed{0,1}.png`, `scene-0234.mp4`, `scene-0043.mp4`):
- 0234 keeps the white truck and trailer (t030, t060), the intersection and zebra markings (t090, t121), the yellow centre lines, and the parked and moving traffic through t184. Update 0 turned all of this into a dark, empty lot by t090.
- 0043 keeps the red-and-white barrier line, the lane arrows and the road text, the overpass and the traffic and pedestrians from t036 through t108 on both seeds.
- No invented traffic. No pops: the largest frame-to-frame jumps in the update-150 panels (16.7 on 0234, 16.9 on 0043) happen on the same frames as the control's own jumps (17.2, 17.9). Over the late third the update-150 frame change (7.2 / 5.9) is at or below the control's (8.7 / 6.9). Ticks 80-85 on 0043 move smoothly.
- Weaknesses: the picture is softer and less colourful than CausVid (late saturation 0.15-0.16 vs 0.19-0.21). Hole-side splat texture leaks through: the trees have streaky splat grain, and the nearest edge cars are smeared or half-transparent (0043 left car around t090-t108, 0234 left car at t175). The ego car has no ground shadow. There is no global blur like the old Step 2.5 collapse, but local smear on the edge cars is visible.

**Verdict at 150: passes all three gates** (paired swap, late MAE on both drives, look items: truck, markings, traffic, barrier line, road layout, no invented traffic, no pops), with the softness and edge-car smear noted above. This is the first live checkpoint that follows the current control instead of its history.
