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

## Distillation pilot verdict: update 300

The second 2-hour slice trained updates 151-300, ending about 21:50 UTC. The slice ended at 21:59 during the update-300 eval, and the job requeued itself again. On restart it ran only the 300 eval, and job 3774019 then finished COMPLETED. No setting was changed at any point. Files are in `pulled/realook/live_distill/eval/00300/` and the scorer output is in `pulled/realook/live_distill/eval/verdict.json`.

**Late covered MAE** (two seeds, gate 40.7 / 39.6):

| Drive | Update 0 | CausVid | Update 150 | Update 300 seed 0 / seed 1 | Update 300 mean | Gate |
|---|---:|---:|---:|---:|---:|---|
| 0234 | 45.26 | 36.07 | 29.39 | 32.34 / 32.77 | **32.55** | pass |
| 0043 | 46.48 | 32.78 | 27.87 | 30.41 / 30.77 | **30.59** | pass |

**Paired control swap** (a5832f9 scorer):

| Plane, history | Before | After | Drop | Update-0 drop | Extra drop | Prefers 0234 by | Pass |
|---|---:|---:|---:|---:|---:|---:|---|
| 14, oracle | 58.40 | 33.91 | 24.49 | 3.18 | 21.31 | 13.67 | yes |
| 14, free | 59.80 | 34.31 | 25.49 | 0.90 | 24.59 | 14.37 | yes |
| 23, oracle | 58.29 | 29.69 | 28.60 | 1.42 | 27.18 | 16.45 | yes |
| 23, free | 56.60 | 30.05 | 26.55 | 0.81 | 25.74 | 16.16 | yes |

The future-control causality test passes. The swap stills look the same as at 150: the 0234 truck appears at plane 14 and the 0234 zebra crossing and pedestrians at plane 23, with faint ghosts of the old 0043 barriers at the left edge.

**Look test** (`00300/scene-0234-seed{0,1}.png`, `scene-0043-seed{0,1}.png`, `scene-0234.mp4`, `scene-0043.mp4`):
- 0234 keeps the truck, the intersection and zebra markings, the yellow centre lines and the traffic through t184. 0043 keeps the barrier line, lane arrows, road text, overpass and traffic through t108. No invented traffic.
- No pops. The largest late frame jump (18.5 on 0234 at frame 79) is a smooth camera turn that matches the control's own maximum (18.4). The 0043 maximum (18.1) is below update 0's (21.0).
- Picture quality is about the same as 150: softer and less colourful than CausVid (saturation 0.165 vs about 0.20), splat grain in trees and at the vanishing point, and smeared nearest edge cars (0043 left car at t090-t108).
- On 0234 t121 (seed 0), update 300 draws a white zebra-like slab under and beside our car with a dark smear to its right. CausVid shows plain road there. Update 150 has a smaller version of the same white blocks.

**Ego shadow, checked explicitly** (crops of the area under our car, CausVid | 150 | 300: 0043 t055 and t090, 0234 t121 and t184): CausVid draws a soft contact shadow, tyres and the lower bumper. **Neither 150 nor 300 draws a shadow.** The road paint runs straight under the bumper, and only the high-alpha body of the sprite shows. At 150 the exhaust tips float as detached dark blobs. At 300 there is a faint dark smudge on some frames, offset from the car rather than under it. The car looks like it is floating, which is what the owner reported. Update 300 is not better than 150.

**Why the shadow is missing.** `live_egoctl.ego_control` pastes the sprite with its shadow, but marks only the KEEP pixels (alpha at or above SPRITE_KEEP) as covered. The pasted shadow, the tyres and the lower bumper all sit in the black, uncovered band under the chase camera. `pooled_layout_loss` weights each latent cell by its covered fraction, so that band carries zero weight. The student is never told what the teacher draws under the car. The 4×4 pooling would also average a thin contact shadow away even if the band had weight.

**Verdict at 300: passes all three gates** (paired swap, late MAE on both drives, look items), with the same caveats as 150 plus the missing shadow. Update 150 is slightly better than 300 on late MAE (by 2.7 to 3.2 levels) and looks the same. Doubling the updates on 16 drives did not help, so the next run should add more drives, not more updates on these 16.

## Recommended next run (not launched)

Astra's scale-up: 128 distinct chase drives × 300 updates, same recipe. Eval on at least 8 fresh drives with swaps in both directions, and keep the update-150 milestone eval, since 150 beat 300 here. Add one change for the floating car:

1. **Ego contact band.** Build a band mask per chase render: sprite alpha > 0, dilated by about 2 latent cells, plus the pasted-shadow footprint and about 3 latent cells below the sprite, minus the KEEP pixels. Add an unpooled per-cell latent L2 to the teacher on that band (no 4×4 pooling), weighted about equally to the layout term. The teacher already draws the shadow, tyres and bumper there.
2. **Optional companion change:** count the pasted shadow and tyre pixels as covered in the control, so the shadow becomes part of the input rather than something the model has to invent.
3. **Shadow gate for the next eval:** mean luminance in a band 0-24 px below the sprite should be at least 15 levels darker than the road 40-80 px below it on every eval drive, matching CausVid's contrast. Plus a crop sheet of that region in the look test.

Still-open suspects from Astra's review: the 2nd-step re-noising mismatch (training re-noises the clean target, deployment re-noises the student's own first estimate), and the 4×4 pooled layout loss. The pooled loss plausibly explains the soft look, the smeared edge cars and the spurious white markings in uncovered road. A finer visible-edge term on covered cells is the matching fix if those persist at scale.

## Next run (ready)

This implements "Recommended next run" above. Status: the code, data jobs and launcher are ready, and the scale run is **not submitted**. The pilot's A6000 is free. The run waits for the teacher bank to reach 128 chase + 64 photo trajectories (see Blockers).

**Data (new folder `runs/realook/live_distill2/832x480/`; the pilot's folder is untouched).**
- Audit `data_audit.json`: the pilot's audit rules and candidate order (`live_distill2_audit.py` reuses `live_roll.candidates / continuity_error / good_controls / trusted_cells`), run on to 240 drives instead of 20. The first 20 are the pilot's 20, in the same order (`pilot_prefix_identical: true`). 655 timelines checked: 310 failed the target-time check, the rest of the rejects were source joins or control jumps. The first attempt stopped at 180 drives, but 30% of drives fail the chase export's 190 ms camera-recency rule, so 180 would leave about 126 chase drives. The bank had only built held-out items at that point, so the 180 audit was moved to `old-audit-180/` and replaced before any training item was made.
- Chase controls `chase/`: the pilot's exporter rules (`target_tokens`, `causal_rigs`, DrivingForward pin), via work-stealing 2080 Ti workers (claims, so workers can be added at any time). Drives that fail the 190 ms rule get a `.skip` file. **Done: 167 drives exported, 54 skipped** (out of 221 checked; the rest of the 240 failed earlier audit-time checks). 128 are used and 39 are kept in reserve.
- Teacher bank `bank/`: identical teacher to the pilot (joined CausVid with our LoRA, ego KEEP, 832×480, noise 0, VACE scale 1.3, steps 1000/757/522; same `identity` fields). Work-stealing h200_1g.18gb workers. Order: held-out drives, the 128 densest exported chase drives, 64 photo-aligned drives (photo updates stay at 20%, about 60 of 300 updates, so a larger photo set would go unused; the pilot had 16), then the reserve chase drives. `live_distill2_bank.py --check-ready` passes only when the 128 chase + 64 photo and the held-out latents are final, and the scale submission refuses to run until it does.
- Held-out eval drives `heldout/`: fresh drives from the `decision` held-out list, minus the five old eval drives and the `final` test list. The pairs2 training index excludes every held-out list, so none of these has been in any training. Each gets a 97-tick timeline: the first run of 97 rear-camera frames on a 17-frame grid whose six-camera rigs pass the same 190 ms rule. The chase controls and the teacher latents are exported the same way as for training. 13 were exported (10 failed the timeline or rig rules). The eval uses the first 10 in the fixed candidate order: **scene-0014, 0099, 0016, 0108, 0102, 0107, 0103, 0101, 0105, 0104**. The swap pairs, run in both directions, are 0014↔0099, 0016↔0108, 0102↔0107, 0103↔0101 and 0105↔0104. All 13 have teacher latents. I looked at the 0014 and 0016 previews: the cars and the orange bus are sharp, the markings follow the control, there is no invented traffic, and a clear contact shadow sits under our car.

**Trainer flags (`scripts/live_distill.py`, all off by default; with no flag the pilot function runs unchanged).**
1. `--shadow-weight W` (with `--shadow-px 16 --shadow-down 48`): the ego contact band from the recommendation above. It is an unpooled per-latent-cell L2 to the teacher latent. The band covers:
   - every sprite pixel (alpha > 0: body, tyres, lower bumper, exhausts) and the pasted-shadow footprint, dilated by 16 px (2 latent cells);
   - the ground down to 48 px (6 cells) below the sprite;
   - minus the KEEP body.

   The ground reach is 48 px rather than the suggested 24 px because the held-out teacher previews (`previews/heldout-scene-0014.png`, `-0016.png`) draw the contact shadow down to about 45-50 px under the bumper. W = 1.0, the same coefficient as the layout term. It applies on chase updates only, because photo controls carry no sprite. Picture: `shadow_band.png` in the run folder. The covered-fraction weighting gives this band zero weight in the pilot.
   - Not done: the optional "count the pasted shadow and tyres as covered". Under the car the chase control is black (no splats), so the pasted shadow there is also black. Marking it covered would make VACE keep black pixels instead of a shadow (see the previews' control column).
2. `--fine-pool {1,2} --fine-weight W [--fine-edge-gain G]`: a finer layout term next to the 4×4 one, on the same covered non-photo cells, optionally weighted up on teacher-latent edges. Why: suspect (b). In the 4×4 pooled signed error, a narrow marking or a car edge displaced by one cell cancels. This may cause the edge-car smear and tree grain.
3. `--onpolicy`: the t=833.33 step is graded on the exact latent deployment feeds it: the student's own first estimate, re-noised with the deployment noise (`sample_plane_trace`, bit-equal to `live_drift.sample_plane`). The target is still the aligned teacher latent (photo cells: the velocity that lands on the photo). Why: suspect (a). The pilot re-noises the target at that step, so it never practises fixing its own first estimate. This costs nothing extra: the trace reuses the rollout's own forward passes.
4. `--max-chase 128 --min-chase 128 --min-photo 64`: train on the first 128 chase drives in audit order. `--root / --data-root / --audit` separate the run folder from the shared data.

CPU self-test (`live_distill.py self-test`, tiny 1×1×1-conv student, run on the mlp login node: PASS). It checks:
- flags off gives exactly the pilot function;
- the on-policy path, fed the off-policy noisy latent, reproduces the pilot gradients, and the traced first estimate and re-noise equal deployment;
- a 2×2 checkerboard and a one-cell-wide displaced marking cancel in the 4×4 pool but not at pool 1;
- edge gain weights teacher edges;
- the band is empty inside KEEP, covers the shadow and the ground below the car, and grades only band cells;
- the shadow strip and road regions do not overlap, and a 30-level synthetic shadow scores 30;
- all three terms fall with training on one plane;
- `--max-chase` picks by density, not by file name.

**Eval.** The standard eval (0234/0043 late MAE, causality, paired swap) runs at updates 0, **150** and 300. It also adds the **contact-shadow check** through an `after_drive` hook in `live_roll.evaluate`. The check is road luminance 40-80 px below the sprite's lowest pixel (clipped to rows 465-479) minus luminance in the strip 0-24 px below it (rows 425-448), over the sprite's column span, averaged over the late third of the drive. It writes a `shadow-<scene>-seed<k>.png` crop sheet (CausVid | update 0 | update N at four late ticks), and `live_distill_verdict.py` reports `shadow_pass` (≥ 15 levels) and `shadow_pass_strict` (≥ half of CausVid's own contrast on the same drive).

Calibration on the existing renders (late third, seed 0): CausVid 90.8 (0234) and 88.4 (0043). Update 0 scores 20.4 and 17.7, even though it draws no shadow: its under-car area is a dark green drift smear (`shadow-check-scene-0234.png`). So the absolute 15-level gate alone would pass a floating car, and the strict ratio plus the crop sheet are the real tests.

`scripts/live_distill2_eval.py` adds the held-out eval on the 10 fresh drives (seed 0):
- late covered MAE against each drive's own control, next to the joined-CausVid teacher;
- control swaps in both directions for each pair (d0↔d1, d2↔d3, …), at planes 14 and 23 with free and oracle history. Each swap is scored against the swapped-in drive's pixels and judged by `live_distill_verdict.paired_swap` against the same case at update 0.
- the same contact-shadow contrast for the student and the teacher, plus one `shadow-crops.png` sheet (one late tick per drive).

`--verdict` gives the mean late MAE vs update 0 and CausVid, the number of drives better than update 0, the swap pass fraction, the mean extra drop, the preference margin, and the shadow gate (absolute and strict). A held-out eval of the **pilot's** checkpoints 0/150/300 is queued (3774518, A6000, output `heldout_eval/pilot/`). It tests the eval end to end and gives the scale run its held-out baseline.

**Hyperparameters.** These stay as in the pilot: warm start from the cft2 update-0 LoRA, lr 3e-5 with 50 warmup updates, 300 updates, bands (1-4, 9-12, 14-18, 21-24), 25% mismatched-prefix updates, 20% photo updates, 4×4 pool, photo weight 0.20 and the CF++ schedules. Pilot loss scale for weighting: layout median 0.043 (p90 0.106) and photo flow median 0.147 per scored plane. The new terms are logged per plane (`fine`, `shadow`, `onpolicy`) in `updates.json`, so the first 10 updates show whether a weight dominates.

**Launcher.** `slurm/realook_live_distill2.sh` (cluster copy `scripts_distill2/`), A6000, 2 h slices, requeues itself on the stop signal. Order: train to 150, eval 0 and 150, train to 300, eval 300, then held-out eval 0/150/300 and its verdict. Arms share the data and train in `arm-<name>/`.

Submit commands (each refuses until `--check-ready` passes):

```bash
# main arm: scale + the three fixes
ssh mlp 'cd ~/mini-reality-view && MRV_ARM=main bash scripts_distill2/realook_live_distill2.sh submit scale --max-chase 128 --min-chase 128 --min-photo 64 --shadow-weight 1.0 --fine-pool 2 --fine-weight 0.5 --fine-edge-gain 1.0 --onpolicy' < /dev/null
# control arm (optional, needs a second A6000): the pilot recipe on the same 128 drives
ssh mlp 'cd ~/mini-reality-view && MRV_ARM=control bash scripts_distill2/realook_live_distill2.sh submit scale --max-chase 128 --min-chase 128 --min-photo 64' < /dev/null
```

Expected time per arm: about 300 × 35 s ≈ 2.9 h of training, plus about 1 h of standard evals and about 2 h of held-out evals, in 2 h slices.

**Blockers.**
- The teacher bank throughput. It needs h200_1g.18gb slices, which are mostly taken by HALO's priority jobs. A 2080 Ti worker ran out of memory: the joined-CausVid window needs a 7.7 GiB attention buffer on an 11 GiB card. At 22:45 the bank had 36 of 128 chase drives and 0 of 64 photo drives, with one slice running and 4 workers queued. One slice makes about 44 trajectories an hour, so the 156 missing trajectories take about 3.5 h on one slice and about 1 h on four.
- If the owner allows it, one bank worker on a free A6000 would finish sooner. It is not done here because the brief kept A6000s for training.

## Pilot on the 10 held-out drives (3774532)

`live_distill2_eval.py` was run on the pilot's checkpoints 0/150/300. The drives are scene-0014, 0099, 0016, 0108, 0102, 0107, 0103, 0101, 0105 and 0104, none of which has been in training, with seed 0 and late third of 97 ticks. Reports are in `runs/realook/live_distill2/832x480/heldout_eval/pilot/`, with local copies of the key sheets in `pulled/realook/live_distill2/heldout_eval/pilot/`.

| | Update 0 | Update 150 | Update 300 | CausVid |
|---|---:|---:|---:|---:|
| Late covered MAE, mean of 10 | 46.79 | **26.79** | 29.34 | 31.40 |
| Drives better than update 0 | – | 10/10 | 10/10 | – |
| Swap cases passing (5 pairs × 2 directions × planes 14/23 × free/oracle) | 0/40 | **40/40** | 40/40 | – |
| Mean extra drop vs update 0 / preference margin | – | 20.4 / 15.2 | 19.5 / 15.7 | – |
| Contact-shadow contrast, mean (gate 15; strict ≥ half of CausVid) | 9.4 | −4.0 | −0.5 | 65.5 |

The pilot generalises to fresh drives. Late MAE falls on every drive, and every swap in both directions follows the new drive. Update 150 is better than 300 here too, as on 0234/0043. It fails the shadow gate on every drive at both checkpoints.

What I saw in the pictures:
- `00150/scene-0016.png`: the street layout follows the control (yellow lines, arrows, kerbs, buildings). The picture is greyer and softer than CausVid, the trees are grainy, and the parked white car at t096 is a ghost.
- `00150/shadow-crops.png`: CausVid has a dark contact shadow and tyres on all 10 drives. Update 150 has none; the car floats, with the exhaust tips below it.
- `00150/swap-scene-0099-to-scene-0014.png`: after the swap the picture becomes 0014's road (orange bus, curved kerb, grass) with both histories. A faint dark ghost of 0099's lorry remains in the free-history swap.

These numbers are the held-out baseline for the scale arms.

**Scale run submitted** (05 Dec ~01:20 UTC, on the parent's go-ahead, with the commands above): main arm 3774732 and control arm 3774734 (A6000, 2 h slices). Both are pending at submission.

## Scale run, main arm at update 150

Main arm: 128 chase drives, with the shadow band, the finer 2×2 layout term and on-policy second step; 3774732 then 3774874, A6000. Run folder `runs/realook/live_distill2/832x480/arm-main/`, local copies in `pulled/realook/live_distill2/arm-main/150/`. Training ran at about 35 s/update with 17.5 GiB reserved, as in the pilot. In the first 10 updates the weighted shadow term was about 1.4× the layout term and the fine term about 0.6×. By update 150 they were layout 0.042, fine 0.061, shadow 0.10.

**Slurm.** The arms were queued with an estimated start of 05:59. Lowering the pending jobs to 55-minute slices with 2 CPUs and 32 GB (the pilot's peak was 19 GB, about 0.9 CPU on average) let main start at 01:59 and control at 02:52. Main's second slice ended as TIMEOUT during the update-0 eval's model load. The eval only checks the stop flag inside rollouts, and Slurm never requeues a TIMEOUT. Fixed in b71bb79: the signal now comes 180 s ahead, and a forced `scontrol requeue` follows 90 s after it. Main was resubmitted (3774874), and control was moved onto the fixed script after saving (3774875).

| Update 150 | Pilot (16 drives) | Main arm (128 drives + fixes) | CausVid |
|---|---:|---:|---:|
| Late MAE 0234 / 0043 (gate 40.7 / 39.6) | 29.39 / 27.87 | **29.48 / 27.28** | 36.07 / 32.78 |
| Paired swap, 0043→0234 (planes 14/23 × oracle/free) | 4/4, extra drop 23-26 | **4/4, extra drop 23-29**, prefers 0234 by 17-19 | – |
| Contact shadow 0234 / 0043, two seeds (strict ≥ ½ CausVid) | none (see update-300 crops) | **77.3, 78.1 / 54.1, 50.1**, min ratio 0.61, pass | 90.8, 98.1 / 88.4, 68.2 |
| Held-out late MAE, mean of 10 fresh drives | 26.79 | **25.68** (10/10 better than update 0) | 31.40 |
| Held-out swaps, both directions | 40/40, extra drop 20.4 | **40/40, extra drop 21.3**, margin 17.5 | – |
| Held-out contact shadow, mean (strict gate) | −4.0 (fail) | **50.8** (pass, min ratio 0.61) | 65.5 |
| Late saturation 0234 / 0043 | 0.15-0.16 | 0.17 / 0.15 | 0.19-0.21 |

**Look** (`eval/00150/scene-0234-seed0.png`, `scene-0043-seed0.png`, `shadow-scene-*.png`, `heldout_eval/00150/shadow-crops.png`, `scene-0016.png`, `swap-scene-0099-to-scene-0014.png`):
- Layout, as the pilot: 0234 keeps the truck and trailer, the zebra crossings, the yellow lines and the parked rows. 0043 keeps the barrier line, lane arrows, road text and overpass. On the held-out drives the street follows the control, and the swaps turn into the new drive.
- **The car no longer floats.** A soft contact shadow and dark tyres sit under our car on every 0234/0043 frame and on all 10 held-out drives. It is lighter than CausVid's (about 60-85% of its contrast). The pilot's floating exhaust tips are gone, and there is no white slab under the car on 0234 t121 (the pilot's update-300 artefact).
- Unchanged from the pilot: the picture is softer and greyer than CausVid, and the trees have splat grain. The nearest edge cars are still smeared ghosts: 0234 t121 left, 0043 t090-t108 left, held-out 0016 t096 white car. In the held-out free-history swap there is still a faint ghost of the old drive's lorry. The finer 2×2 term did not visibly fix the edge smear at 150.

**Verdict (main arm, 150): passes every gate**: late MAE on both drives, paired swap, causality, and the new contact-shadow gate (strict). It is slightly better than the pilot on held-out MAE and swaps. It fixes the floating car and is otherwise the same picture as the pilot. The remaining look problems are the edge-car smear, tree grain and low colour. The control arm (same 128 drives, pilot recipe) will separate the effect of more drives from the effect of the fixes.

## Scale run, control arm at update 150, and the comparison

Control arm: the same 128 chase + 64 photo drives with the pilot recipe and no new flags; 3774734 then 3774875. Run folder `runs/realook/live_distill2/832x480/arm-control/`, local copies in `pulled/realook/live_distill2/arm-control/150/`. The requeue fix worked here: its 05:13 slice ended in the update-0 eval and the job went back to PENDING instead of TIMEOUT.

| Update 150 | Pilot (16 drives) | Control (128 drives) | Main (128 drives + fixes) | CausVid |
|---|---:|---:|---:|---:|
| Late MAE 0234 / 0043 | 29.39 / 27.87 | 29.20 / 27.57 | 29.48 / 27.28 | 36.07 / 32.78 |
| Paired swap 0043→0234, extra drop | 4/4, 23-26 | 4/4, 24-27 | 4/4, 23-29 | – |
| Shadow 0234 s0/s1, 0043 s0/s1 | none | 13.5, 33.6, −0.7, −0.1 (**fail**) | 77.3, 78.1, 54.1, 50.1 (**pass**, strict) | 90.8, 98.1, 88.4, 68.2 |
| Held-out late MAE (10 drives) | 26.79 | 26.52 | **25.68** | 31.40 |
| Held-out swaps / extra drop / margin | 40/40, 20.4, 15.2 | 40/40, 20.8, 17.5 | 40/40, 21.3, 17.5 | – |
| Held-out shadow mean (strict) | −4.0 (fail) | −5.0 (fail) | **50.8 (pass)** | 65.5 |
| Late saturation 0234 / 0043 | 0.15-0.16 | 0.17 / 0.17 | 0.17 / 0.15 | 0.19-0.21 |

**Control look** (`eval/00150/scene-0043-seed0.png`, `shadow-scene-0234-seed0.png`, `heldout_eval/00150/shadow-crops.png`, `scene-0016.png`): the layout is the same as the pilot and main arm (0043 barrier line, arrows, road text, overpass; held-out streets and swaps follow the control). **The car floats.** Black exhaust tips hang under the bumper, and on 0234 t143 a faint shadow sits detached below the car. On the held-out sheet the car floats on all 10 drives. The edge-car smear (0043 t090-t108 left) and the tree grain are the same as in the other two.

**Verdict at 150.**
- **Control passes** late MAE, paired swap and causality, but **fails the contact-shadow gate** (as the pilot does). Going from 16 to 128 drives on its own changes little at 150: held-out MAE 26.5 vs 26.8, and the swap margin rises from 15 to 17.5.
- **Main passes everything, including the shadow gate.** The contact shadow comes from the shadow band (main vs control at the same data). Main is also best on held-out MAE (25.7). The finer layout term and the on-policy step cost nothing measurable on MAE or swaps. Neither visibly reduced the edge-car smear at 150.
- Recommendation: carry the main arm's recipe forward. The remaining look problems (edge-car smear, tree grain, low colour) are not fixed by more drives or by the 2×2 term. They need a different lever, for example a per-object or edge term on the nearest cars, or a stronger teacher match in holes next to covered objects. Both arms continue to 300 on their own (standard eval at 300, then held-out 0/150/300 in-job; held-out 150 already exists and is skipped).
