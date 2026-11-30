# Mini Reality View

**Follow it live: https://taruntomar122.github.io/mini-reality-view/**

A home-made, open version of Tesla's FSD v15 "Reality View": six ordinary car cameras go in, and a picture of the car
and its surroundings, seen from a camera floating behind it, comes out. Drawn by a diffusion model, not a game engine.

![Top: three of the six real car cameras on a Boston street lined with parked cars. Bottom left: the game-style answer key for the same moment. Bottom right: what our model A draws from the six cameras, on a drive it never saw in training](docs/figs/unseen_drive_A.gif)

*Real cameras in (top). Bottom: the answer key, a game render of the same drive (left), and our best model so far, "A",
drawing from the six cameras (right), on a drive it never saw in training. 8 seconds at 10 frames a second. A draws
every frame on its own, with no memory, so cars can shift a little between frames. [Full MP4, two drives](docs/media/unseen_drives_A.mp4)*

## Where we are

| | Stage | Status |
|---|---|---|
| 1 | Make answer keys from real data (lidar points, then 3D reconstructions) and train a small renderer | done |
| 2 | Start from Stable Diffusion instead: photo-like pictures, cars roughly in place | done |
| 3 | Practise in a driving simulator first | done: a head start, not a better model |
| 4 | Real photos in, clean game-style chase view out (single-frame model "A") | **done: our best model** |
| 5 | Smooth video with a one-frame memory on top of A | closed: smoother, but drift and car mistakes grew |
| 6 | Live video by bolting small time layers onto the frozen image model | closed: see below |
| 7 | **Switch to a real pretrained video model (Wan 2.1, 1.3B), made live and camera-conditioned** | **video training paused while we test a camera adapter on still frames** |

**Now (29 Nov):** we stopped trying to turn an image model into a video model and switched to **Wan 2.1 (1.3B)**, an
open video model (Apache-2.0) that has already learned motion from millions of videos ([PLAN-video](council/PLAN-video.md)).
Two overnight runs had added pixel-locked time layers to frozen model A: with shared noise it got 58% jumpier than A;
with private noise it got smoother (15% fewer car jumps, 7% less wobble) but placed cars worse and left fake cars
lingering, so the agreed safety rule stopped it.

Where the new **Wan 2.1 (1.3B)** pipeline stands right now:

- The video codec preserves much of the scene geometry. Reconstructing six unseen drives from their answer keys gives car F1 **0.792** and road IoU **0.920**. On eight training clips the teacher reached car F1 **0.797**, against a codec reference of **0.807**.
- The teacher has trained past 10,000 updates. In the [10k preview](docs/videos/wan_s1_preview_u10000.mp4), both rows of construction barriers are visible on scene-0285. The near-left car is still missing at the junction on scene-0234. Its student starts from the teacher’s 4,000-update checkpoint and learns to draw the next part of the drive from camera inputs and its own earlier predictions.
- **First continuous render on an unseen drive.** We ran the teacher and the warm-up student on the same 109 camera frames with two noise seeds. Both used the student’s four-step sampler and started with empty history. At frame 50 the student draws the red ego car and a road with both seeds. Both miss the cars ahead. The teacher produces fields of colour under this sampler. Its usual preview uses 30 sampling steps. Across the 22 scored placement frames per seed, car F1 was **0.000** for both models. Road IoU was **0.653 / 0.641** for the student and **0.057 / 0.044** for the teacher. Neither model matched a traffic car across adjacent frames, so car smoothness could not be scored on this drive. [Watch all 109 frames](docs/videos/wan_s2_warm1000_scene0043.mp4).

![The reference at tick 50 beside the teacher and warm-up student for two noise seeds](docs/figs/wan_s2_warm1000_tick50.png)

On a second unseen drive, the warm-up student scored **0.086 and 0.000 car F1** across two seeds. Model A scored **0.822 and 0.810** on those same seeds. The student missed the close car on the left and drew increasingly corrupted frames in the middle of this drive. On the first drive, the 4,000-update teacher’s native 30-step sampler drew cars but scored **0.040 and 0.052**. The check tests the teacher’s ability to place cars before distillation. [Matched frames from both drives](docs/figs/wan_s2_traffic_diagnostics.jpg)

With the same 30-step sampler on the first drive, the 10,000-update teacher improved car F1 to **0.059 and 0.234**. Model A scored **0.271 and 0.281**. On the second drive, the newer teacher draws the close left car in the sampled frames and scores **0.187 and 0.194** across the drive, below Model A’s **0.822 and 0.810**. [Same frames at 10,000 updates](docs/figs/wan_teacher10k_placement.jpg) We ran the 4,000-update teacher with the same solver on the second drive and scored **0.043 and 0.073**. Both seeds improve by 10,000, with many traffic errors still visible. [Matched checkpoints on the second drive](docs/figs/wan_teacher_4k_10k_scene0468.jpg)

The **12,000-update preview** is mixed. The centreline looks clearer in one scene. The right construction barriers disappear in another, and the close left car at the junction is still missing. [Matched preview frames](docs/figs/wan_s1_10k_12k.jpg) · [Watch the 12k preview](docs/videos/wan_s1_preview_u12000.mp4)

At **14,086 updates**, the teacher scored **0.144 / 0.224** on scene 0043 and **0.317 / 0.212** on scene 0468, using the same frames and seeds as the 10k check. It still trails Model A on both drives. On 0468 seed 0, unmatched car detections fell from **2.91 to 2.09 per accepted frame**. They rose on the other three replays. The still-frame test starts from this checkpoint and uses A’s camera features and viewing rays. [Game reference beside both teacher checkpoints](docs/figs/wan_teacher_10k_14086.jpg)

The **1,000-update still-frame fork** used A’s DINOv2 camera features and viewing rays with the depth guide turned off. Its mean car F1 on two held-out drives and two seeds was **0.090**. The unchanged teacher scored **0.224** and Model A **0.546** on the same frames. The still fork dropped the close sedan and drew trucks at frame 50. The fork changed both the camera inputs and the video window. A separate replay tests the effect of restoring the camera-only depth guide. [Matched frame 50](docs/figs/wan_still_1000_frame50.jpg)

Restoring the **camera-only depth guide** to the same still checkpoint at inference raised car F1 on scene 0468 from **0.101 / 0.177** to **0.229 / 0.209** across two seeds. Recall rose on both seeds. Unmatched cars fell from **2.63 to 2.28** per placement frame on one seed and rose from **1.75 to 2.05** on the other. This check used identical camera features, rays, starting noise and 40 scored frames per seed. [Guide off and on at frame 50](docs/figs/wan_still_guide_frame50.jpg)

Training with the guide for **1,000 updates** raised average car F1 from **0.090 to 0.183** across the two drives and two seeds. Recall improved in every replay and extra detections fell in two of four. The unchanged teacher still averaged **0.224** and Model A **0.546**. On frame 50 the guided fork draws the crosswalk and still drops the near-left sedan. [Matched frame 50](docs/figs/wan_still_guided_1000_frame50.jpg)

At **2,000 updates**, the guided fork averaged **0.196 car F1** on the same four replays. F1 rose from **0.284 / 0.286** to **0.337 / 0.314** on scene 0468 and fell from **0.080 / 0.084** to **0.068 / 0.063** on scene 0043. It still misses the sedan at frame 50 and adds trucks. These scores measure independently rendered frames. The video test is still pending. [Game reference and all three Wan checkpoints at frame 50](docs/figs/wan_still_guided_2000_frame50.jpg)

The **untouched Wan teacher** breaks up when asked for one frame at a time with its original camera inputs. Car F1 and recall were **0.000** across both drives and both seeds, with the same starting noise and sampler as the guided still fork. Its usual video-window replay averaged **0.224** on the same frames and drew the close sedan at frame 50. The video replay also uses different noise and a guide encoded over multiple frames. [Original Wan in both modes beside the guided fork](docs/figs/wan_teacher_single_frame50.jpg)

Repeating **one camera instant across five latent planes** lifts the original model's average car F1 to **0.148** and recall to **0.200** across the same 124 frames. It produces **1.86 unmatched detections per frame** and trails the guided still fork at **0.196 F1**. At frame 100 the sedan on the left reappears, with extra traffic farther ahead. This setup generates each frame independently, using just the cameras for that instant. [Matched frame 100](docs/figs/wan_teacher_repeated5_frame100.jpg)

The **2,000-update guided fork with five planes** raises mean car F1 to **0.244** and reduces unmatched detections to **1.30 per frame**. It improves F1 on all four runs against original Wan in the same window. Mean recall falls from **0.200 to 0.194**, and Model A still leads at **0.546 F1** and **0.491 recall**. At frame 50 the guided model draws the nearby sedan and leaves out the crosswalk and right barrier row. [Matched frame 50](docs/figs/wan_guided_repeated5_frame50.jpg)

After **50 distillation updates**, the four-step student still misses the close left car at frame 50 on both seeds. At frame 155 both runs show heavy image corruption. On that drive, car F1 went from **0.086 to 0.050** on the first seed and stayed at **0.000** on the second. Road overlap fell on both seeds. This is an early check on one drive. [Warm-up and 50-update student side by side](docs/figs/wan_s2_ema50_scene0468.jpg)

On that same 200-frame drive, **switching off attention history reduces late image breakup**. We replayed the same checkpoint, camera inputs and noise twice and decoded both full sequences the same way. Over frames 150–169, image distance to the reference (LPIPS) fell by **0.220 and 0.195** for the two seeds. The road and ego car remain recognizable at frame 155. Traffic placement still has errors. [Matched history-on and history-off frames](docs/figs/wan_s2_ema50_attention_history.jpg)






![First motion from Wan 2.1 1.3B on four memorised training clips after 2,000 updates: model render from the six cameras (left) vs game answer key (right), 10 fps](docs/figs/wan_s1_overfit_clips.gif)

*First motion from **Wan 2.1 (1.3B)** after 2,000 updates on four **memorised training clips** (wiring check only—not
unseen drives). Model render from the six cameras (left) vs game answer key (right), 10 fps. [Full-size MP4](docs/videos/wan_s1_overfit_clips.mp4) · [Still grid](docs/figs/s1_overfit_gate.jpg)*

To pass S1/S2 it has to beat A on the same signed checks on unseen drives: car accuracy at least as good as A's, and
more than 9.4% smoother. The target is 10 frames per second with a fixed delay for four-frame groups. End-to-end live speed still needs measurement. A stays as the single-frame reference.

## The problem

A car's cameras sit 1.5 m off the ground and look outwards. Nobody films the car from behind and above, so there is no
"correct" picture to learn from. We have to make the answer key ourselves, and the model can only be as good as it.
Our fix: replay each real drive in a driving game (MetaDrive) and film it from a chase camera 7.5 m behind the car. The
inputs stay real photos; only the answer key is a game picture, which is clean and exact.

## The idea

What works today (model A, one frame at a time):

```
6 car photos ─► DINOv2 (frozen) ─► camera tokens + viewing rays ─► Stable Diffusion 1.5 + adapter ─► chase view
```

Tesla feeds its driving model's vision features to a ~1B diffusion model. We copy the shape at small scale: frozen
DINOv2 features from each camera replace Stable Diffusion's text prompt, and small trained layers teach it the task.

What we are building now (a video model that remembers and runs live):

```
6 car photos ─► depth estimate ─► photos painted into the chase camera ──┐
             └► raw camera tokens + viewing rays ──────────────────────┴► Wan 2.1 1.3B (frozen + small layers)
                                                                             ─► chase view, streamed 4 frames at a time
```

Geometry first: a small depth model (Depth Anything V2-Small) guesses how far away each pixel is, so the six photos can
be painted straight into the chase camera's view as a rough guide. The raw camera tokens are a second path for what the
guide misses. Wan then turns this into smooth video.

## What we got so far

![Two unseen drives. For each: three of the six real cameras, the game answer key, and model A's chase view](docs/figs/unseen_drives_A.jpg)

*Two drives it never saw in training. A gets the road, kerbs, crossings and the rows of parked cars mostly right, and
draws the people too, though not always in the right spot (bottom: the key has a spread-out group; A bunches them up).*

- **It reads the cameras.** On unseen drives, A draws the right road shape, crossings and parked rows, mostly in the
  right places (car score 0.446 against the answer key on our 6 check drives). In an early check, given another
  drive's cameras, its car score collapsed (0.28 to 0.02), so it is not just guessing a typical street.
- **Clean answer keys fixed the mess.** Real photos in, game picture out: no more smears copied from
  rough 3D reconstructions.
- **Starting from Stable Diffusion** gave photo-quality drawing from day one instead of blobs.
- **But it is not video yet.** A draws each frame on its own, so cars shift a little from frame to frame, and one
  frame takes about 3.4 s on our 2080 Ti GPUs. That is why we are moving to a video model.

## What we learned

- **The answer key is everything.** Every flaw in it (gaps, smears, black holes) shows up in the output; switching to
  clean game keys fixed that.
- **Pixel scores reward blur.** LPIPS and a car-placement judge track what you see; plain pixel error does not.
- **A video model must train on its own frames,** or small errors pile up over a drive.
- **Memory can buy smoothness by holding on to the past.** Both memory designs got smoother partly by keeping old
  cars around too long and placing cars worse. Our checks now count lingering fake cars and drift, not just jumpiness.
- **An image model is a poor start for video.** Bolted-on time layers have to learn motion from scratch from 4 hours
  of driving; a pretrained video model already knows how things move.
- **A driving game gives a head start, not a better model** (at equal training, real data caught up).

Details, numbers and pictures for all of this: [the full write-up](docs/results.md) and [lab notes](PROGRESS.md).

## What did not work

- Training on rough 3D-reconstruction answer keys (blur scored well, looked worse).
- Mixing game pictures into every training batch (almost no cars drawn).
- Distilling to one step too early (smoother but worse).
- A one-frame memory on top of A (smoother, but drift and car mistakes grew with training).
- Small time layers on the frozen A, with shared or private noise (jumpier, or smoother with worse cars and lingering
  fakes).

## Honest limits

- The answer key is a game replay of the real drive, not the real world: the game's cars and people stand in for the
  real ones, so scores measure agreement with that replay.
- nuScenes hand labels come only twice a second. Our cameras and game keys run at 10 frames a second, so positions
  between labels are filled in and can be slightly off.
- Small scale: about 4 hours of driving and models far smaller than Tesla's. A is not live; the video model is not
  trained yet.

## Follow along

- **[Live page](https://taruntomar122.github.io/mini-reality-view/):** status, latest checks and videos.
- **[docs/results.md](docs/results.md):** the full write-up, section by section.
- **[PROGRESS.md](PROGRESS.md):** lab notes, newest first: every run, number and decision.
- **[council/](council/):** the research plans behind each experiment (current: [PLAN-video](council/PLAN-video.md)).
- **[docs/explainer.html](docs/explainer.html):** what goes in and comes out at each stage (open in a browser).

## Code

`mrv/` models and geometry · `scripts/` data, training (`train_sd.py`), rendering, judging, simulator
(`sim_render.py`) · `slurm/` cluster jobs · `scripts/try_my_photos.py` six photos in, one picture out.

nuScenes is free for non-commercial use; this is a non-commercial learning project.
