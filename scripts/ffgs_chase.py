"""DrivingForward-SF inference on a sample or the signed A@20k seed-0 timeline.

Run with ext/DrivingForward/.venv/bin/python. Use --sample-token TOKEN or
--scene scene-0285 --tick 100 for a single rig; the default writes scorer RGB
for the five dev drives. --panels uses the project's .venv to decode A@20k.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mrv import carmap
from mrv.guide import CROP as CROP_TOP, EGO_BOX, KH, KW, K_CHASE, SceneIndex, chase_cam_to_ego, key_image
from mrv.nusc import CAMS, CHASES, chase_camera, ego_to_world, sensor_to_world
from stage1_preview import font, montage

DRIVES = ("scene-0285", "scene-0396", "scene-0234", "scene-0468", "scene-0043")
SOURCE_WH = (640, 352)
CHASE_WH = (KW, KH)
PIN = "5d0a2c7d6a6358f55318faac80e351cf75dff032"
BG = [1.0, 1.0, 1.0]
# --clean (real-look quality pass): render over black and un-premultiply, and drop splats that cannot belong in
# the chase view: inside our own car, at the chase lens, nearly transparent, or "flying pixels" whose depth sits
# between a foreground edge and the background (a big depth jump among 3x3 neighbours), which smear into streaks
# when seen from behind the car. DrivingForward caps every splat at 1 cm, so size-based culling does not apply.
CLEAN_BG = [0.0, 0.0, 0.0]
LENS_CLEARANCE_M = 1.8
# Above the road between the chase lens (x = -7.5) and our rear bumper: in the rain a car right behind us, seen by
# CAM_BACK 4-6 m away, becomes a grey sheet filling the bottom of the chase view (scene-0468). A car that close would
# sit where the chase camera is, so nothing there can be drawn sensibly.
TAIL_CORRIDOR = dict(x=(-7.5, -2.6), y=2.0, z=0.25)
FLYING_RELATIVE_SPREAD = 0.25
FAINT_OPACITY = 0.05
MANIFEST = ROOT / "data/temporal_manifest.json"
KEYS = ROOT / "data/sim/keys_tpv10"
BASE = ROOT / "runs/troll/A20k_indep_dev"


def chase_geometry(view):
    if view == "tpv":
        camera_to_ego = chase_cam_to_ego()
        k = K_CHASE.copy()
        k[1, 2] += CROP_TOP
        return k, np.linalg.inv(camera_to_ego), camera_to_ego[:3, 3]
    rotation, k = chase_camera(*CHASE_WH, "low")
    eye, _ = CHASES["low"]
    extr = np.eye(4)
    extr[:3, :3] = rotation
    extr[:3, 3] = -rotation @ eye
    return k, extr, eye


def camera_check(scene, tick, out):
    k, extr, _ = chase_geometry("tpv")
    # The same ego cuboid used to construct the signed scorer's own-car mask.
    corners = np.array([(x, y, z) for x in (-2.5, 2.5) for y in (-1.05, 1.05) for z in (0.0, 1.6)])
    camera = corners @ extr[:3, :3].T + extr[:3, 3]
    uv = (camera @ k.T)[:, :2] / camera[:, 2, None] - [0, CROP_TOP]
    judge_uv, _ = carmap.project(corners)
    error = np.abs(uv - judge_uv).max()
    assert error < 1e-6, f"TPV projection differs from the judge by {error:g} px"
    key = key_image(KEYS, scene, tick)
    overlay = key.copy()
    hull = [tuple(point) for point in uv[ConvexHull(uv).vertices]]
    ImageDraw.Draw(overlay).line(hull + hull[:1], fill=(20, 240, 255), width=2)
    image = sheet((key, overlay), ("Answer key", "Projected scorer ego hull"), f"{scene} | tick {tick:04d} | TPV")
    path = out / f"camera_check_{scene}_t{tick:04d}.png"
    image.save(path)
    print(f"CAMERA_CHECK max_error_px={error:.3g} {path}", flush=True)


class SingleFrame:
    def __init__(self, repo, weights, chase, clean=False):
        self.clean = clean
        self.chase_culls = True  # lens sphere and tail corridor are for the chase camera only
        self.cull_stats = {}
        sys.path[:0] = [str(repo / sub) for sub in ("", "external/packnet_sfm", "external/dgp")]
        from einops import rearrange
        from models import DrivingForwardModel
        from models.gaussian import focal2fov, getProjectionMatrix, pts2render
        from models.gaussian.gaussian_renderer import render
        from utils import get_config

        cfg = get_config(repo / "configs/nuscenes/main.yaml", mode="eval", novel_view_mode="SF")
        cfg["model"]["weights_init"] = False  # the release replaces the whole ResNet
        cfg["training"]["frame_ids"] = [0]  # upstream SF head computes only source Gaussians

        class InferenceModel(DrivingForwardModel):
            def __init__(self):
                self.read_config(cfg)
                self.depth_net = self.set_depthnet(cfg).eval()
                self.gs_net = self.set_gaussiannet(cfg).eval()
                for name, net in (("depth_net", self.depth_net), ("gs_net", self.gs_net)):
                    state = torch.load(weights / f"{name}.pth", map_location="cpu")
                    net.load_state_dict({k: state[k] for k in net.state_dict()})

        self.model = InferenceModel()
        self.rearrange = rearrange
        self.render_gaussians = render
        self.stock_render = pts2render
        self.fov = focal2fov
        self.projection = getProjectionMatrix
        self.order = cfg["data"]["cameras"]
        assert self.order[0] == "CAM_FRONT" and set(self.order) == set(CAMS)
        masks = []
        for name in self.order:
            with Image.open(repo / "dataset/nuscenes_mask" / f"{name}_mask.png") as image:
                masks.append(np.array(image.convert("L").resize(SOURCE_WH, Image.LANCZOS)))
        self.mask = torch.from_numpy(np.stack(masks))[None, :, None].cuda().float() / 255

        intrinsics, extr, eye = chase_geometry(chase)
        self.chase = self.target(intrinsics, extr, eye, CHASE_WH)

    def batch(self, dataroot, files, intrinsics, camera_to_ego):
        order = [CAMS.index(name) for name in self.order]
        images, scaled = [], []
        for i in order:
            with Image.open(dataroot / files[i]) as image:
                k = np.eye(4)
                k[:3, :3] = intrinsics[i]
                k[0] *= SOURCE_WH[0] / image.width
                k[1] *= SOURCE_WH[1] / image.height
                scaled.append(k)
                images.append(np.array(image.convert("RGB").resize(SOURCE_WH, Image.LANCZOS)))
        rgb = torch.from_numpy(np.stack(images))[None].permute(0, 1, 4, 2, 3).contiguous()
        rgb = rgb.cuda().float() / 255
        extr = torch.from_numpy(camera_to_ego[order]).float()[None].cuda()
        inputs = {("color", 0, 0): rgb, ("color_aug", 0, 0): rgb, "mask": self.mask,
                  "extrinsics": extr, "extrinsics_inv": torch.linalg.inv(extr)}
        for scale in range(self.model.fusion_level + 2):
            k = np.stack(scaled)
            k[:, :2] /= 2**scale
            inputs["K", scale] = torch.from_numpy(k).float()[None].cuda()
            inputs["inv_K", scale] = torch.from_numpy(np.linalg.inv(k)).float()[None].cuda()
        return inputs

    def predict(self, inputs):
        out = self.model.depth_net(inputs)
        self.model.compute_depth_maps(inputs, out)
        clouds = []
        for cam in range(self.model.num_cams):
            self.model.get_gaussian_data(inputs, out, cam)
            g = out["cam", cam]
            valid = g["pts_valid", 0, 0][0]
            if self.clean:
                valid = valid & ~flying_pixels(g["depth", 0, 0]).reshape(valid.shape)
            xyz = g["xyz", 0, 0][0]
            rotation = g["rot_maps", 0, 0][0].permute(1, 2, 0).reshape(-1, 4)
            scale = g["scale_maps", 0, 0][0].permute(1, 2, 0).reshape(-1, 3)
            opacity = g["opacity_maps", 0, 0][0].permute(1, 2, 0).reshape(-1, 1)
            sh = self.rearrange(g["sh_maps", 0, 0][0], "p s r rgb sh -> (p s r) sh rgb")
            clouds.append(tuple(field[valid] for field in (xyz, rotation, scale, opacity, sh)))
        fields = tuple(torch.cat(fields) for fields in zip(*clouds))
        return (self.cull(fields) if self.clean else fields), out

    def cull(self, fields):
        xyz, _, _, opacity, _ = fields
        x, y, z = xyz.unbind(-1)
        ego = (x > EGO_BOX["x"][0]) & (x < EGO_BOX["x"][1]) & (y.abs() < EGO_BOX["y"]) & (z < EGO_BOX["z"])
        eye = torch.as_tensor(self.chase[4], dtype=xyz.dtype, device=xyz.device)
        lens = (xyz - eye).norm(dim=-1) < LENS_CLEARANCE_M
        faint = opacity.reshape(-1) < FAINT_OPACITY
        c = TAIL_CORRIDOR
        tail = (x > c["x"][0]) & (x < c["x"][1]) & (y.abs() < c["y"]) & (z > c["z"])
        if not self.chase_culls:
            lens, tail = torch.zeros_like(lens), torch.zeros_like(tail)
        keep = ~(ego | lens | faint | tail)
        self.cull_stats = {name: int(mask.sum()) for name, mask in
                           (("kept", keep), ("ego", ego), ("lens", lens), ("faint", faint), ("tail", tail))}
        return tuple(field[keep] for field in fields)

    def target(self, k, extr, eye, wh):
        w, h = wh
        view = torch.as_tensor(extr, dtype=torch.float32, device="cuda").T.contiguous()
        proj = self.projection(0.01, self.model.max_depth, k, h, w).to(view).T
        center = torch.as_tensor(eye, dtype=view.dtype, device=view.device)
        return self.fov(k[0, 0], w), self.fov(k[1, 1], h), view, view @ proj, center

    def render(self, fields, target, wh):
        fx, fy, view, projection, center = target
        w, h = wh
        xyz, rotation, scale, opacity, sh = fields
        return self.render_gaussians(fx, fy, h, w, view, projection, center,
                                     xyz, None, rotation, scale, opacity, sh, CLEAN_BG if self.clean else BG)

    def coverage(self, fields, target, wh):
        fx, fy, view, projection, center = target
        w, h = wh
        xyz, rotation, scale, opacity, _ = fields
        # White splats on black accumulate exactly the rasterizer's opacity weights.
        white = torch.ones_like(xyz)
        return self.render_gaussians(fx, fy, h, w, view, projection, center,
                                     xyz, white, rotation, scale, opacity, None, [0.0, 0.0, 0.0])[0]

    def roundtrip(self, inputs, fields, outputs, path):
        k = inputs["K", 0][0, 0].cpu().numpy()
        extr = inputs["extrinsics_inv"][0, 0]
        eye = inputs["extrinsics"][0, 0, :3, 3]
        target = self.target(k, extr, eye, SOURCE_WH)
        image = self.render(fields, target, SOURCE_WH)
        cam = outputs["cam", 0]
        keys = ("FovX", "FovY", "world_view_transform", "full_proj_transform", "camera_center")
        for key, value in zip(keys, target):
            cam[key, 0, 0] = torch.as_tensor(value, device="cuda")[None]
        reference = self.stock_render(inputs, outputs, self.model.num_cams, 0, 0, BG, mode="SF")[0]
        assert torch.isfinite(image).all() and torch.std(image) > 0.01, "CAM_FRONT render is invalid"
        max_error = (image - reference).abs().max().item()
        assert max_error <= 1e-4, f"CAM_FRONT mismatch with upstream pts2render: {max_error}"
        real = inputs["color", 0, 0][0, 0]
        valid = inputs["mask"][0, 0, 0] > 0.5
        mse = (real[:, valid] - image[:, valid].clamp(0, 1)).square().mean().item()
        psnr = -10 * np.log10(mse) if mse > 0 else 100.0
        compare = sheet((rgb_image(u8(real)), rgb_image(u8(image))), ("CAM_FRONT input", "CAM_FRONT round trip"),
                        f"Source camera | {psnr:.2f} dB PSNR on unmasked pixels")
        compare.save(path)
        print(f"ROUNDTRIP_OK upstream_max_error={max_error:.7g} psnr={psnr:.2f} {path}", flush=True)
        return {"psnr_db": float(psnr), "upstream_max_abs_error": max_error}

    def chase_frame(self, inputs, coverage=False, crop_top=CROP_TOP):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fields, _ = self.predict(inputs)
        torch.cuda.synchronize()
        inferred = time.perf_counter()
        frame = self.render(fields, self.chase, CHASE_WH)[:, crop_top:, :]
        if self.clean:
            frame = unpremultiply(frame, self.coverage(fields, self.chase, CHASE_WH)[crop_top:])
        torch.cuda.synchronize()
        rendered = time.perf_counter()
        alpha = None
        if coverage:
            alpha = self.coverage(fields, self.chase, CHASE_WH)[crop_top:]
            assert torch.isfinite(alpha).all() and 0 <= alpha.min() <= alpha.max() <= 1.00001
            alpha = (alpha.half() if crop_top else alpha).cpu()
        return u8(frame), (inferred - start, rendered - start), alpha


def flying_pixels(depth):
    # Max minus min depth over each 3x3 neighbourhood, relative to the pixel's own depth.
    d = depth.reshape(depth.shape[-2:]).float()
    pad = torch.nn.functional.pad(d[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    h, w = d.shape
    near = torch.stack([pad[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)])
    return (near.amax(0) - near.amin(0)) / d.clamp(min=1e-3) > FLYING_RELATIVE_SPREAD


def unpremultiply(frame, alpha):
    # Splats drawn over black carry colour times opacity; dividing restores the true colour at soft edges.
    return torch.where(alpha > .02, frame / alpha.clamp(min=.02), torch.zeros_like(frame)).clamp(0, 1)


def u8(tensor):
    return (tensor.clamp(0, 1) * 255).round().byte().cpu()


def rgb_image(chw):
    return Image.fromarray(chw.permute(1, 2, 0).numpy())


def sheet(images, labels, title):
    w, h = images[1].size
    header = 22
    panel = Image.new("RGB", (w * 2, header + (h + header) * ((len(images) + 1) // 2)))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 3), title, fill="white", font=font(15))
    for i, (image, label) in enumerate(zip(images, labels)):
        x, y = (i % 2) * w, header + (i // 2) * (h + header)
        if image.width > w:
            image = image.resize((w, round(image.height * w / image.width)), Image.BILINEAR)
        panel.paste(image, (x + (w - image.width) // 2, y + header + (h - image.height) // 2))
        draw.text((x + 8, y + 3), label, fill=(255, 220, 120), font=font(13))
    return panel


def manifest_rows():
    return {scene: {r["tick"]: r for r in rows} for scene, rows in json.loads(MANIFEST.read_text()).items()
            if scene in DRIVES}


def sample_geometry(nusc, token):
    sample = nusc.get("sample", token)
    frames = [nusc.get("sample_data", sample["data"][cam]) for cam in CAMS]
    origin = np.linalg.inv(ego_to_world(nusc, frames[CAMS.index("CAM_FRONT")]))
    files = [sd["filename"] for sd in frames]
    k = [nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])["camera_intrinsic"] for sd in frames]
    c2e = [origin @ sensor_to_world(nusc, sd) for sd in frames]
    return files, np.stack(k), np.stack(c2e)


def tick_geometry(index, r):
    pose = index.tick_pose(r["tick"], t_us=r["t_us"])
    intrinsics, extrinsics, _, _ = index.cam_geom(r["files"], pose)
    return r["files"], intrinsics, extrinsics


@torch.inference_mode()
def infer(a):
    from nuscenes.nuscenes import NuScenes

    revision = subprocess.check_output(["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise ValueError(f"Expected DrivingForward {PIN}, found {revision}")
    weights = a.repo / "weights_SF"
    model = SingleFrame(a.repo, weights, a.chase)
    print(f"DEVICE {torch.cuda.get_device_name(0)} TORCH {torch.__version__}", flush=True)
    print("LOADING_NUSCENES", flush=True)
    nusc = NuScenes("v1.0-trainval", str(a.dataroot), verbose=False)

    def batch(geometry):
        return model.batch(a.dataroot, *geometry)

    if a.sample_token or a.scene:
        if a.sample_token:
            inputs = batch(sample_geometry(nusc, a.sample_token))
        else:
            data = json.loads(MANIFEST.read_text())
            row = next(r for r in data[a.scene] if r["tick"] == a.tick)
            inputs = batch(tick_geometry(SceneIndex(nusc, a.scene), row))
        fields, outputs = model.predict(inputs)
        model.roundtrip(inputs, fields, outputs, a.out / "source_front.png")
        if a.clean:
            # The round trip checks the stock renderer, so switch to the clean pass only after it.
            model.clean = True
            fields, outputs = model.predict(inputs)
            print(f"CULL {model.cull_stats}", flush=True)
        chase = model.render(fields, model.chase, CHASE_WH)[:, CROP_TOP:]
        if a.clean:
            chase = unpremultiply(chase, model.coverage(fields, model.chase, CHASE_WH)[CROP_TOP:])
        rgb_image(u8(chase)).save(a.out / "chase.png")
        if a.alpha:
            alpha = model.coverage(fields, model.chase, CHASE_WH)[CROP_TOP:]
            Image.fromarray(u8(alpha).numpy()).save(a.out / "alpha.png")
        _, (forward, chase), _ = model.chase_frame(inputs)
        print(f"TIMING forward_s={forward:.4f} with_raster_s={chase:.4f}", flush=True)
        return

    manifest = manifest_rows()
    s = DRIVES[0]
    index = SceneIndex(nusc, s)
    inputs = batch(sample_geometry(nusc, index.samples[len(index.samples) // 2]))
    fields, outputs = model.predict(inputs)
    smoke = model.roundtrip(inputs, fields, outputs, a.out / "source_front.png")
    del fields, outputs, inputs
    model.clean = a.clean  # after the stock-renderer round trip
    (a.out / "rgb").mkdir(exist_ok=a.full_alpha)
    crop_top = 0 if a.full_alpha else CROP_TOP
    timing = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "revision": revision,
              "weights_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (weights / "depth_net.pth", weights / "gs_net.pth")},
              "roundtrip": smoke, "chase": a.chase, "crop_top": crop_top, "drives": {},
              "clean": dict(background=CLEAN_BG, lens_clearance_m=LENS_CLEARANCE_M, tail_corridor=TAIL_CORRIDOR,
                            flying_relative_spread=FLYING_RELATIVE_SPREAD, faint_opacity=FAINT_OPACITY,
                            ego_box=EGO_BOX) if a.clean else None}
    for scene in DRIVES:
        path = BASE / f"{scene}_s0.pt"
        if scene in DRIVES[3:] and (not path.exists() or scene not in manifest):
            print(f"OPTIONAL_UNAVAILABLE {scene}", flush=True)
            continue
        ref = torch.load(path, map_location="cpu")
        ref.pop("lat")
        ticks = ref["ticks"].tolist()
        accepted = ref["ok"] & ~ref["hard"]
        assert ref.get("swap_from", -1) == -1
        assert ref.get("src_ticks", ref["ticks"]).tolist() == ticks
        index = SceneIndex(nusc, scene)
        frames = torch.zeros(len(ticks), 3, KH - crop_top, KW, dtype=torch.uint8)
        if a.alpha:
            ref["alpha"] = torch.zeros(len(ticks), KH - crop_top, KW,
                                       dtype=torch.float32 if a.full_alpha else torch.float16)
        elapsed = {}
        placements = []
        print(f"RENDER {scene} accepted={int(accepted.sum())}/{len(ticks)}", flush=True)
        for i, tick in enumerate(ticks):
            if not accepted[i]:
                continue
            key = KEYS / scene / f"t{tick:04d}.jpg"
            if not key.is_file():
                raise FileNotFoundError(f"Accepted tick has no scorer key: {key}")
            if tick % 5 == 0:
                placements.append(tick)
            inputs = batch(tick_geometry(index, manifest[scene][tick]))
            image, elapsed[tick], alpha = model.chase_frame(inputs, a.alpha, crop_top)
            if a.alpha:
                ref["alpha"][i] = alpha
            if a.clean and tick % 25 == 0:
                print(f"CULL {scene} t{tick:04d} {model.cull_stats}", flush=True)
            if scene == DRIVES[0] and len(elapsed) == 1:
                peak_gib = torch.cuda.max_memory_allocated() / 2**30
                print(f"CHASE_OK {scene} tick={tick} peak_allocated_gib={peak_gib:.2f}", flush=True)
            frames[i] = image
        assert placements and len(elapsed) == int(accepted.sum())
        ref.update(rgb=frames, method=f"DrivingForward-SF {a.chase}")
        dst = a.out / "rgb" / path.name
        torch.save(ref, dst.with_suffix(".tmp"))
        os.replace(dst.with_suffix(".tmp"), dst)
        forward, chase = zip(*elapsed.values())
        timing["drives"][scene] = {"frames": len(elapsed), "placement_ticks": placements,
                                   "forward_median_s": statistics.median(forward),
                                   "with_raster_median_s": statistics.median(chase),
                                   "seconds_by_tick": elapsed}
        (a.out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        print(f"RENDER_OK {scene} median_forward_s={statistics.median(forward):.4f} "
              f"median_with_raster_s={statistics.median(chase):.4f}", flush=True)


@torch.inference_mode()
def panels(a):
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", local_files_only=True).cuda().eval()
    manifest = manifest_rows()
    out = a.out / "panels"
    out.mkdir(exist_ok=True)
    chase = json.loads((a.out / "timing.json").read_text())["chase"]
    labels = ("Real cameras", f"FF-GS {'TPV' if chase == 'tpv' else 'low drone'}", "Game key (TPV)", "A@20k (TPV)")
    for path in sorted((a.out / "rgb").glob("*_s0.pt")):
        scene = path.stem.rsplit("_s", 1)[0]
        run = torch.load(path, map_location="cpu", weights_only=True)
        lat = torch.load(BASE / path.name, map_location="cpu", weights_only=True)["lat"]
        ticks = run["ticks"].tolist()
        accepted = (run["ok"] & ~run["hard"]).tolist()
        positions = [i for i in range(len(ticks)) if accepted[i]]
        # Keep the video on the 10 Hz timeline. Hold a panel through rejected ticks.
        center = min((i for i in positions if ticks[i] % 5 == 0), key=lambda i: abs(i - len(ticks) / 2))
        first = max(positions[0], center - 15)
        last = min(len(ticks), first + 30)
        stills = {center}
        for i in (first, last - 1):
            stills.add(min((j for j in positions if ticks[j] % 5 == 0), key=lambda j: abs(j - i)))
        wanted = sorted(stills | {i for i in range(first, last) if accepted[i]})
        frames = {}
        for i in wanted:
            tick = ticks[i]
            views = []
            for filename in manifest[scene][tick]["files"]:
                with Image.open(a.dataroot / filename) as image:
                    image.draft("RGB", (456, 256))
                    views.append(image.convert("RGB"))
            a20k = vae.decode(lat[i][None].cuda().float() / 0.18215).sample[0].clamp(-1, 1)
            key = key_image(KEYS, scene, tick)
            cells = (montage(views, font(13)), rgb_image(run["rgb"][i]), key, rgb_image(u8((a20k + 1) / 2)))
            frame = sheet(cells, labels, f"{scene} | tick {tick:04d}")
            frames[i] = frame
            if i in stills:
                frame.save(out / f"{scene}_t{tick:04d}.png")
        last_frame = frames[min(i for i in wanted if i >= first)]
        with subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{last_frame.width}x{last_frame.height}", "-r", "10", "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out / f"{scene}.mp4")],
            stdin=subprocess.PIPE,
        ) as video:
            for i in range(first, last):
                last_frame = frames.get(i, last_frame)
                video.stdin.write(last_frame.tobytes())
            video.stdin.close()
            if video.wait():
                raise RuntimeError(f"ffmpeg failed for {scene}")
        print(f"PANELS_OK {scene} {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT / "ext/DrivingForward")
    p.add_argument("--dataroot", type=Path, default=ROOT / "data/nuscenes_full")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sample-token")
    p.add_argument("--scene")
    p.add_argument("--tick", type=int)
    p.add_argument("--panels", action="store_true")
    p.add_argument("--alpha", action="store_true", help="Save accumulated opacity with the RGB")
    p.add_argument("--full-alpha", action="store_true", help="Export uncropped TPV RGB and opacity for VACE")
    p.add_argument("--chase", choices=("tpv", "low"), default="tpv")
    p.add_argument("--clean", action="store_true",
                   help="Render over black, un-premultiply, and cull ego / lens / faint / flying-pixel splats")
    p.add_argument("--camera-check", action="store_true", help="Save the TPV ego-hull overlay without running inference")
    a = p.parse_args()
    if a.full_alpha:
        if a.scene or a.sample_token or a.panels or a.camera_check or a.chase != "tpv":
            p.error("--full-alpha exports the five uncropped TPV drives")
        a.alpha = True
    if bool(a.scene) != (a.tick is not None) or (a.scene and a.sample_token):
        p.error("choose --sample-token or --scene with --tick")
    if a.panels and (a.scene or a.sample_token):
        p.error("--panels reads the scored-drive output")
    if a.camera_check and (not a.scene or a.chase != "tpv"):
        p.error("--camera-check requires --scene and --tick with the TPV chase")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.camera_check:
        camera_check(a.scene, a.tick, a.out)
    else:
        (panels if a.panels else infer)(a)


if __name__ == "__main__":
    main()
