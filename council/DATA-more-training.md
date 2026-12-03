# More training data for the real-look model (3 Dec, 20:17 UTC)

Owner: "find more data to train on that is similar to what we did but better variations and quality, so we can improve."

Written by the research builder. It is based on a read-only look at mlp (`data/temporal_lists.json`,
`runs/realook/pairs`, `runs/realook/carft832`, the pair logs, the nuScenes metadata) and on web checks of each
dataset's specs and licence. Sources are at the bottom.

## The short answer

1. **Use nuScenes much more fully first.** We use about **a third of the non-overlapping clip windows** in our 694 training drives,
   and one camera out of six as the answer photo. Taking all non-overlapping windows, and adding CAM_BACK as a second answer
   camera, gives about **5,000 clips instead of 951 (≈5×)**, including **≈5× more night clips**. There is no download,
   no new rig and no DrivingForward retraining. It is a few hours of script work plus ~60 GPU-hours on the 2080 Ti / A6000 cards.
2. **Make each clip a better lesson.** Do this in the same re-run:
   - native 832×480 splat controls (today the 832 controls are 512 renders scaled up);
   - a lidar "can we trust this pixel" mask, so misaligned pixels stop teaching blur;
   - moving cars moved to where the photo has them, so they can get loss instead of weight 0;
   - over-sampling night, rain, turns and busy streets.
3. **Then add a second rig.**
   - Start with a cheap pilot on **PandaSet**: 6 cameras laid out like nuScenes, CC BY 4.0, small.
   - If DrivingForward's depth holds up against lidar there, scale to **Argoverse 2 Sensor**: 1,000 drives, 7 ring cameras at 20 Hz, boxes at 10 Hz, CC BY-NC-SA 4.0, ~1 TB, no sign-up.
   - Do not use NVIDIA's PhysicalAI-AV data or A2D2: their licences do not fit what we do.

---

## 1. Headroom inside nuScenes

### What we use today (measured on mlp)

| | Count |
|---|---|
| nuScenes drives (scenes) | 850: 700 train, 150 val |
| Held out by us (dev / decision / final / dev_features) | 60 (6 of them from train) |
| Eligible training drives | **694** |
| Drives that gave at least one pair clip | **463** (176 gave 3, 136 gave 2, 151 gave 1) |
| Eligible drives with **no** clip | **231** |
| Pair clips | **951** (17 frames each, ~1.4 s) |
| Car-lesson clips at 832×480 | 294 of the 951 |
| Average pair settings (1,119 logged pairs) | 6.0 m shift, 1.70 s time shift, 65% of the picture covered by splats, 12% marked moving |
| Time per pair clip (2080 Ti, 512×288) | 24.8 s median |

How `scripts/realook_pairs.py` picks clips:
- 17-frame windows that start every **30 frames**, in random order;
- it stops after **3 clips per drive** (`--clips-per-scene 3`);
- only **CAM_FRONT** photos are answers.

Each drive has ~235 CAM_FRONT frames (~20 s at 12 Hz), so it has room for ~13 non-overlapping windows. We use at most 3.

### Where the missing clips are

I re-ran the pair script's motion rules on the ego poses of every drive, without any rendering. The rules are: a 4–8 m shift reached
within 3 s, a time shift of at least 1.6 s, and a shift of 3–14 m on every frame. This is how many windows pass:

| Windows | Train drives (694) | Unused val drives (96) |
|---|---|---|
| Today's rule (every 30 frames) | 2,811 pass | 354 |
| Today's rule plus the 3-per-drive cap (prediction for today) | 1,602 | 215 |
| **Non-overlapping (every 17 frames, no cap)** | **4,771** | 607 |
| Half-overlapping (every 8 frames) | 10,073 | 1,280 |

- The real run kept 951 of the predicted 1,602 (**59%**). The rest were lost to camera sync (60 ms rule) and edge
  cases. Applying the same 59% to the non-overlapping row gives **≈2,800 CAM_FRONT clips**, about 3× today.
- Of the 231 drives with no clip, **112 are drives where the car barely moves** (median speed 0.08 m/s). They can never
  give pairs under this recipe; that is correct. The other **119 should give clips but gave none.**
  - **First check: why did these 119 fail** (sync? the 3 s limit at low speed? a shard that stopped early)?
  - If they can be recovered, the 59% is pessimistic.
- **Unused val drives:** 96 val drives are not in our held-out lists, worth about 360 more clips. I would leave them out:
  they are nuScenes' official validation set, and we may want them for clean numbers later.

### Night and rain (from the drive descriptions)

| | All 850 | Eligible train | With pairs today | Clips today | Possible (non-overlapping, ×0.59) |
|---|---|---|---|---|---|
| Night | 99 | 84 | 53 | 108 | **≈330** front (+≈300 back) |
| Rain | 165 | 137 | 96 | 212 | **≈570** front (+≈550 back) |
| Day, dry | 602 | 486 | 318 | ~630 | ≈1,900 front |

- Night drives are 12% of the eligible drives and 11% of our clips.
- Night is where the model is weakest. Astra measured the VAE keeping only 72% of edge contrast at night, against 94–97% by day.
  So night should be **over-sampled** (for example 2×) in the training mix, not just kept at its natural share.

### The other cameras as answer photos

The recipe puts the answer camera a few metres *behind itself* (opposite to where it looks) compared with the splat rig.
That is what makes it look like the chase camera.
- **CAM_FRONT:** the rig is taken later, at s = t + Δ (today).
- **CAM_BACK:** the mirror case. Take the rig *earlier*, at s = t − Δ. The car was further back, so the rear camera at time t is
  "behind" the rig in its own looking direction. It is the same geometry and the same filters, with a 1600×900 photo, so it should give
  **about as many clips as CAM_FRONT (≈2,500–2,800)**. It also brings new content: the road behind, following traffic, and
  oncoming headlights at night.
  - Caveat: CAM_BACK has a wider lens than CAM_FRONT. Render the control with CAM_BACK's own (cropped) intrinsics,
    as we already do for CAM_FRONT.
- **CAM_FRONT_LEFT / RIGHT and BACK_LEFT / RIGHT:** these look ~55–110° off the driving direction, so the shift is mostly
  *sideways* to them. They are still real "repair the splat" lessons, but less like the chase view. Add them later as a minority
  of the mix (≤20%), not as a main source.
- **Leak rule:** keep the current rule that a source rig never contains an answer photo of the same clip. With a rear
  answer and s = t − Δ, apply it to CAM_BACK tokens.

### More time shifts per window

- Each window can be built again with a second shift drawn from 4–8 m: same answer photos, different splat control.
- This is good augmentation, but it does **not** add new pictures to learn from, so count it as ×1.3–1.5 worth of data at best, not ×2.
- Do it only after the windows above are used.

### The "20 Hz sweeps" question

- nuScenes cameras run at **~12 Hz** (not 20 Hz; the lidar is the 20 Hz sensor). Annotated keyframes are at 2 Hz.
- **Our pairs already use the 12 Hz camera sweeps.** `series()` in `realook_pairs.py` walks every sample_data record,
  keyframes and sweeps alike. The data has 164k CAM_FRONT sweep images plus 34k keyframe images. So there is **no
  frame-rate headroom left** in the photos.
- What is still 2 Hz is the **boxes**. Off keyframes, the devkit interpolates each box linearly between the two
  keyframes. It also returns the later keyframe's attributes (carft already accounts for this).
  - For parked cars this is fine.
  - For moving cars that turn or brake within the 0.5 s gap, the box can be off by tens of centimetres.
  - The fix is a check against the nearest 20 Hz lidar sweep (do the box's points sit inside the interpolated box?) before
    trusting a moving box (see section 3).

### Total from nuScenes

| Source | Extra clips (est.) | Running total |
|---|---|---|
| Today | – | 951 |
| CAM_FRONT, all non-overlapping windows | +≈1,850 | ≈2,800 |
| CAM_BACK as a second answer camera | +≈2,500 | **≈5,300** |
| (optional) side cameras, 20% mix | +≈1,000 | ≈6,300 |
| (optional) second shift per window | augmentation | – |
| (optional) unused val drives | +≈360 per camera | – |

The car lesson today qualifies 294 of 951 clips at 832 (31%). At the same rate, ~5,300 clips give **≈1,600 car-lesson clips**.

---

## 2. Other datasets with 360° camera rigs

What the recipe needs:
- a calibrated camera ring around the car, with ego poses;
- lidar and 3D boxes for the moving mask and the car lesson;
- ≥10 Hz cameras;
- a licence that allows university research, model training and publishing results.

**The big catch:** DrivingForward-SF was trained only on nuScenes' 6-camera rig. Its depth network learned metric depth
from nuScenes' lens, image size and camera overlaps. On a new rig it may get the depth scale wrong. The splat control
would then look different from what we deploy, so the model would learn to fix *the wrong mistakes*.
- Every candidate below has lidar, so this is cheap to test. Run DrivingForward on 20 frames and compare its depth with lidar
  depth before generating any pairs.
- If the depth is off, DrivingForward is trained self-supervised (photometric loss, no labels), so it *can* be fine-tuned
  on the new rig. That takes a few GPU-days in its own PyTorch 1.12 / CUDA 11.3 environment.
- Resampling the new images to nuScenes-like focal length and aspect first makes the first test fairer.

| Dataset | Cameras vs nuScenes (6 × 1600×900, 12 Hz) | Lidar / boxes | Size | Weather / night | Licence | Access | DrivingForward fit |
|---|---|---|---|---|---|---|---|
| **PandaSet** (Hesai + Scale) | 6 cameras (5 wide + 1 long-focus; front, front-left/right, left, right, back), **1920×1080, 10 Hz** | 1 spinning + 1 forward lidar; 3D boxes per frame | 103 drives × 8 s (≈400 windows) | some night (check) | **CC BY 4.0, commercial use allowed** | Official form reported broken; mirrors on Hugging Face and Kaggle | **Best rig match.** Same 6-camera ring idea and close resolution. Ideal pilot for "does DF transfer?" |
| **Argoverse 2 Sensor** | **7 ring cameras, 2048×1550, 20 Hz** (front-centre is portrait 1550×2048), 360° | 2 lidars at 10 Hz; 26-class cuboids at 10 Hz | **1,000 drives × 15 s**, ~1 TB extracted | 6 US cities (some night and rain, check) | CC BY-NC-SA 4.0 + Argoverse terms (research OK) | **No sign-up**: public S3, `s5cmd --no-sign-request` | Good. Needs 7 → 6 cameras (drop or merge one side) and a crop of the portrait front. **Boxes at 10 Hz are much better for moving cars than nuScenes' 2 Hz.** |
| **Waymo Open Perception** | **5 cameras: front + sides, no rear** (1920×1280 front, 1920×886 sides), 10 Hz | 5 lidars; boxes at 10 Hz | 2,030 × 20 s | varied | **Non-commercial** Waymo licence | Google sign-up | Poor: no rear cameras, so the splats have a blind back half unlike our deploy rig. Front answers would work, but the controls won't match. |
| **nuPlan (sensor part)** | 8 cameras | 5 lidars; boxes are from an offline auto-labeller (check) | ~120–128 h of sensor data; the whole set is ~16 TB | Boston, Pittsburgh, Las Vegas, Singapore | Sources conflict: CC BY-NC-SA 4.0 + nuPlan terms vs "commercial" on AWS | nuplan.org sign-up | Different rig; known camera/ego sync issues. Huge volume, but the most engineering. Later, not now. |
| **Lyft Level 5 / Woven Perception** | 7 cameras + 3 lidars, two different car builds | 3D boxes; **nuScenes format** | ~55k labelled frames | – | CC BY-NC-SA 4.0 | Woven page still lists downloads; may be stale | **The loader is nearly free** (nuScenes devkit fork). The rig differs, and there are two rigs. Worth a look if the download still works. |
| **ONCE** | 7 cameras, 360°, 10 Hz (cameras downsampled to lidar) | 1 × 40-beam lidar; **boxes on only ~15–16k scenes** | 1 M scenes / 144 h; labelled ~50 GB, raw ~2 TB | varied (China) | CC BY-NC-SA 4.0 (aggregators; check the official page) | sign-up | Big raw volume, but boxes are sparse, so no moving mask on most frames. Only useful for the "repair splats" lesson. |
| **DDAD** (Toyota) | **6 cameras at 60° steps, 1936×1216, global shutter**, 10 Hz | Luminar lidar; **no 3D boxes** (depth benchmark) | ~200 drives (check) | US + Japan, mostly day | CC BY-NC-SA 4.0 (third-party listing; check the TRI repo) | GitHub / S3 | Ring very like nuScenes (surround-depth models train on both). But **no boxes**: moving masks would need a detector, and no car lesson. |
| **KITTI-360** | 2 front perspective (stereo) + 2 side 180° fisheyes, **no rear** | Velodyne + SICK; 3D boxes, but labelled for the whole map, not per frame | 73.7 km | day, Karlsruhe | CC BY-NC-SA 3.0 | sign-up with stated purpose | Poor: fisheyes and no rear. Skip. |
| **Zenseact ZOD** | Sequences / Drives: **one front 120° camera** | lidars; boxes on Frames | 1,473 × 20 s sequences + 29 drives | strong weather/night variety, 14 countries | **CC BY-SA 4.0, commercial OK** | Hugging Face / site | **Not a ring**, so no splats. Only usable as extra real photos for a "look real" prior. |
| **MAN TruckScenes** (2024) | 4 cameras, 1928×1208, 120°×73°, 10 Hz, on a **truck** | 6 lidars, 6 radars; 27-class boxes; **nuScenes format** | 740+ × 20 s | **rain, snow, night**: its selling point | CC BY-NC-SA 4.0 | AWS | Different rig: 4 wide cameras and a high mount. Easy loader, great weather. Second-rig candidate after AV2. |
| NVIDIA PhysicalAI-AV (2025) | 7 cameras, 1 lidar, cuboids | yes | 1,727 h, 310,895 clips, ~133 TB | 25 countries | **Restrictive**: internal AV development "using NVIDIA technology", no derivative works or hosting | HF gated | **Do not use** without a legal check; our pair clips are derivative works. |
| A2D2 (Audi) | 6 cameras, 360° | lidars; some 3D boxes | limited labelled sequences | – | **CC BY-ND 4.0 (no derivatives)** | AWS | Skip: our pairs are derivatives. |
| Watch list (new) | 4DLidarOpen (May 2026): surround cameras + several lidars, tracked boxes, **CC BY 4.0**, Beijing. OmniHD-Scenes (late 2024): 6 cameras + 128-beam lidar + 4D radar, 514k boxes, licence unclear. ROVR Open Dataset: 360° camera + lidar, CC BY-NC-SA 4.0, boxes unclear. | | | | | | Check specs before planning. |

**Does the CAM_FRONT-answer recipe work without retraining DrivingForward?**
- The recipe itself works on any rig: render the splats from where a real camera was, and the real photo is the answer.
- What may not carry over is **DrivingForward's depth**. My expectation:
  - PandaSet and DDAD (6-camera rings with similar spacing) have a fair chance as-is;
  - AV2 needs camera surgery (7 → 6, portrait crop) and probably a DF fine-tune;
  - Waymo and KITTI-360 lack a rear view and would need DF retraining *and* would still not look like our deploy controls.
- **Backup if DF won't transfer:** NVIDIA's **STORM** (ICLR 2025) is a feed-forward dynamic-Gaussian model trained on Waymo with
  public code. But it would make *different-looking* controls from the DrivingForward ones we deploy. Only consider it
  if we ever change the deploy splatter.

---

## 3. Quality and variety upgrades

1. **Sharper answers and controls.**
   - The nuScenes photos are 1600×900. Our 832×480 answers are a clean *down*-scale (crop to 1560×900, ×8/15), so there is no
     upscaling of the photos. Good.
   - But `realook_carft.py` builds the 832 *controls* by scaling up the 512×288 splat renders (see its
     `encode` docstring, ~line 1213). The re-run should rasterize the same Gaussians **natively at 832×480**, with intrinsics scaled
     as in `runs/realook/native832`. This is the sharpness plan's rank-1 move, applied to training data, not just inference.
2. **Better pair alignment, without giving up chase-like shifts.**
   - Today's 4–8 m shift matches the deploy camera (7.5 m back), so don't simply shrink it.
   - Instead, add a per-pixel **trust weight from lidar**. Project the nearest 20 Hz LIDAR_TOP sweep at the answer time into the answer
     camera, and compare it with the splat depth. Pixels that disagree by more than ~10% (or 0.5 m nearby) get low loss weight.
   - This removes the "geometry is wrong here, so learn to blur" signal Astra suspected. Cost: one more lidar read per frame, no GPU.
   - Optionally, draw a minority (~20%) of clips at 2–4 m shifts as an easier curriculum. Keep the 1.6 s minimum time
     shift (the leak rule).
3. **Moving-car supervision (box-warped controls).**
   - Today moving cars get loss weight 0, so the model never learns to keep them sharp. That matches the "passing car smears" in the evals.
   - For each moving box, take the splat points inside its box at the rig time s, move them rigidly to the box pose at the answer time t,
     and render. The control then shows the car where the photo has it, and those pixels can get normal loss.
   - Gate each box on the 20 Hz lidar check above. nuScenes boxes are interpolated from 2 Hz; AV2 boxes are 10 Hz, which is
     a second reason to add AV2.
4. **Harder cases on purpose.** Score each clip and over-sample the hard ones:
   - night and rain (from the drive description);
   - **turns** (ego heading change over the clip, from the poses);
   - **dense traffic** (number of boxes in view);
   - low splat coverage (bigger holes).
   - A simple rule: night ×2, rain ×1.5, top-quartile turn or traffic ×1.5.
   - Keep the 1:1 old/new mix idea from carft so the street look is not forgotten.

---

## 4. Recommendation

### Action 1: full nuScenes harvest at native 832×480 (do now)
- **What:**
  - add `--stride 17`, `--clips-per-scene 0` (no cap) and `--target-cam {CAM_FRONT,CAM_BACK}` to `realook_pairs.py`
    (CAM_BACK uses s = t − Δ);
  - add `--wh 832x480` with native 832 rasterization;
  - write into a new folder (`runs/realook/pairs2/`), so the 951 stay untouched and reusable;
  - log every rejected window with its reason.
- **Expected:** ≈2,800 CAM_FRONT + ≈2,500 CAM_BACK ≈ **5,300 clips (5.5×)**, of which night ≈630 and rain ≈1,100. At
  today's car-lesson rate, ≈1,600 car-lesson clips.
- **Effort:**
  - ~4–6 h of builder time (flags, rear-camera geometry, self-test on 3 drives, look at a contact sheet);
  - **~45 GPU-h on 2080 Tis** for pairs (≈30 s/clip at 832; ~4–5 h wall on 10 cards);
  - **~15 A6000 GPU-h** to encode;
  - ~100 GB of disk.
  - Then a normal fine-tune from the current checkpoint.
- **First step:** find out why the 119 movable drives gave no clips:
  `grep -L "^PAIR" logs/mrv-realook-pairs-*.out` plus per-drive rejection counts. Then run the new script on
  `scene-0061` (CAM_FRONT and CAM_BACK) and look at the contact sheet before any sharded run.

### Action 2: better lessons in the same re-run (lidar trust mask + moving cars + hard-case weights)
- **What:**
  - store the lidar-vs-splat depth agreement mask and the box-warped moving-car control next to each pair;
  - add sampling weights per clip;
  - train with trust-weighted loss, giving moving cars weight 1 where the lidar check passes.
- **Expected:** no new clips, but roughly **12% of all pixels (the moving mask) go from weight 0 to useful**, and misaligned
  pixels stop teaching blur. Judge it on the sharpness plan's decision gate (lanes, vehicle contours, building detail).
- **Effort:** ~1–1.5 days of builder time (the box warp is the fiddly part). GPU cost is a few extra GPU-h on top of
  Action 1 if it is built into the same job. That is the reason to do it before Action 1's big run, if the builder is quick.
- **First step:** a CPU script on 20 existing pairs that writes the lidar agreement mask as a contact sheet. Look at it.

### Action 3: second rig, PandaSet pilot, then Argoverse 2
- **What:**
  1. Download PandaSet (tens of GB) and convert one drive to DrivingForward's input format (6 cameras, intrinsics, poses).
  2. Run DF and compare its depth with lidar on 20 frames.
  3. If the median depth error is close to nuScenes', make PandaSet pairs (~300–400 clips) and look at them.
  4. If that works, do the same on Argoverse 2: 7 → 6 cameras, portrait crop, 20 Hz photos, 10 Hz boxes.
  5. If the depth is off, fine-tune DF self-supervised on the new rig first.
- **Expected:** PandaSet ≈300–400 clips. **AV2 ≈4,000–8,000 clips** (1,000 drives × 15 s at 20 Hz; ~10 non-overlapping 17-frame
  windows per drive at 10 Hz sampling, before filters). It brings new cities, better boxes and higher-resolution photos.
- **Effort:**
  - PandaSet pilot: ~1 day, ~2 GPU-h.
  - AV2: loader ~1–2 days; download ~1 TB (a few hours over S3); pairs ~40–70 GPU-h.
  - Add a few GPU-days if DF needs fine-tuning.
- **First step:** check that the PandaSet mirror is complete and its licence file says CC BY 4.0 (the Hugging Face card
  says so; the official form reportedly fails). Read our nuScenes → DF input path in `scripts/ffgs_chase.py`
  (`SingleFrame.batch`) to list exactly what a new rig must provide.

### Not recommended now
- Waymo and KITTI-360: no rear cameras, so the controls won't match deploy.
- ZOD: one camera.
- NVIDIA PhysicalAI-AV and A2D2: licence.
- nuPlan: biggest volume but the most engineering and unclear licence. Revisit after AV2.

---

## Sources
- nuScenes rates and licence: [nuScenes paper](https://arxiv.org/pdf/1903.11027v3), [nuScenes Revisited (2025)](https://arxiv.org/html/2512.02448v1), [py123d nuScenes page](https://autonomousvision.github.io/py123d/datasets/nuscenes)
- Argoverse 2: [paper](https://arxiv.org/abs/2301.00493), [sensor dataset guide](https://argoverse.github.io/user-guide/datasets/sensor.html), [overview](https://argoverse.org/av2.html)
- PandaSet: [Scale PandaSet page](https://scale.com/open-datasets/pandaset), [paper](https://arxiv.org/abs/2112.12610), [HF mirror README (CC BY 4.0)](https://huggingface.co/datasets/georghess/pandaset/blob/main/README.md), [devkit](https://github.com/scaleapi/pandaset-devkit), [Kaggle-mirror note](https://zenn.dev/kosukeumino/articles/e6ef557911f14e)
- Waymo: [Open Dataset about page](https://waymo.com/open/about/), [TFDS image shapes](https://www.tensorflow.org/datasets/catalog/waymo_open_dataset), [paper](https://arxiv.org/pdf/1912.04838)
- nuPlan: [Motional announcement](https://motional.com/news/nuplan), [py123d nuPlan page](https://autonomousvision.github.io/py123d/datasets/nuplan), [AWS registry](https://registry.opendata.aws/motional-nuplan/), [sensor-hours paper](https://arxiv.org/html/2403.04133v1)
- Lyft / Woven: [Woven perception dataset](https://woven.toyota/en/perception-dataset), [Lyft announcement](https://medium.com/lyftlevel5/unlocking-access-to-self-driving-research-the-lyft-level-5-dataset-and-competition-d487c27b1b6c)
- ONCE: [paper](https://arxiv.org/abs/2106.11037), [project page](https://once-for-auto-driving.github.io), [data format](https://once-for-auto-driving.github.io/documentation.html), [benchmark getting started (sizes)](https://github.com/PointsCoder/ONCE_Benchmark/blob/master/docs/GETTING_STARTED.md)
- DDAD: [PackNet paper](https://arxiv.org/pdf/1905.02693), [TIB record](https://service.tib.eu/ldmservice/dataset/ddad-dataset), [licence listing](https://www.sourcepulse.org/projects/1845099)
- KITTI-360: [site](https://www.cvlibs.net/datasets/kitti-360/), [paper](https://arxiv.org/pdf/2109.13410)
- ZOD: [paper](https://arxiv.org/abs/2305.02008), [ICCV version](https://openaccess.thecvf.com/content/ICCV2023/html/Alibeigi_Zenseact_Open_Dataset_A_Large-Scale_and_Diverse_Multimodal_Dataset_for_ICCV_2023_paper.html), [HF card](https://huggingface.co/datasets/Zenseact/ZOD/blob/main/README.md)
- MAN TruckScenes: [paper](https://arxiv.org/html/2407.07462v2), [AWS registry](https://registry.opendata.aws/man-truckscenes/)
- NVIDIA PhysicalAI-AV: [HF dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/blob/main/README.md), [NVIDIA FAQ (size)](https://perspectives.nvidia.com/nvidia-alpamayo/task/faq/largest-open-av-datasets-training-self-driving-models-2/), [licence question thread](https://forums.developer.nvidia.com/t/physicalai-av-dataset-license-clarification-for-academic-use-shared-hpc-storage-and-publishing-results/386658)
- A2D2: [AWS registry](https://registry.opendata.aws/aev-a2d2/)
- New: [4DLidarOpen](https://arxiv.org/abs/2605.18074), [OmniHD-Scenes](https://arxiv.org/abs/2412.10734), [ROVR Open Dataset](https://github.com/rovr-network/ROVR-Open-Dataset)
- Splatters: [DrivingForward](https://arxiv.org/abs/2409.12753), [STORM](https://arxiv.org/abs/2501.00602)

Facts marked "check" were not confirmed by an official page in this pass (PandaSet night share, AV2 weather share, nuPlan
box source, DDAD drive count and licence page, ONCE official licence page).
