"""Render uncropped ego-local TPV meshes from causal camera detections and road paint."""
import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

M1 = Path("runs/path3_m1")
SEALED = Path("runs/path3_s2/val-sealed")
RUN = Path(os.environ.get("PATH3_MESH_ROOT", "runs/path3_mesh_val"))
W, H = 512, 288
ASSET = {"car": "car", "truck": "truck", "trailer": "truck", "construction_vehicle": "truck",
         "bus": "bus", "pedestrian": "pedestrian", "bicycle": "bike", "motorcycle": "bike",
         "traffic_cone": "cone", "barrier": "barrier"}


@dataclass
class Observation:
    asset: str
    xy: np.ndarray
    yaw: float
    size: tuple
    velocity: np.ndarray


@dataclass
class Track:
    tick: int
    detection: Observation
    xy: np.ndarray
    yaw: float
    velocity: np.ndarray

    def predict(self, tick):
        return self.xy + self.velocity * ((tick - self.tick) / 10)

    def pose(self, xy=None):
        return [self.detection.asset, *(self.xy if xy is None else xy), self.yaw, *self.detection.size]


def smooth(ticks):
    """Associate in the moving ego frame, using observed relative motion after association."""
    tracks = []
    for tick, detections in ticks:
        tracks = [p for p in tracks if 0 < tick - p.tick <= 2]
        forecast = [p.predict(tick) for p in tracks]
        matches = {}
        if tracks and detections:
            cost = cdist(forecast, [d.xy for d in detections])
            gate = np.array([3.0 + (tick - p.tick - 1) * 1.2 for p in tracks])
            same_asset = np.equal.outer([p.detection.asset for p in tracks], [d.asset for d in detections])
            eligible = same_asset & (cost <= gate[:, None])
            for i, j in zip(*linear_sum_assignment(np.where(eligible, cost, 1e6))):
                if eligible[i, j]:
                    matches[j] = i
        current = []
        for j, d in enumerate(detections):
            if j in matches:
                i = matches[j]
                last = tracks[i]
                relative_velocity = (d.xy - last.detection.xy) * (10 / (tick - last.tick))
                speed = np.linalg.norm(relative_velocity)
                velocity = relative_velocity * min(1., 45 / max(speed, 1e-6))
                xy = .85 * d.xy + .15 * forecast[i]
                angle = (d.yaw - last.yaw + math.pi) % (2 * math.pi) - math.pi
                yaw = d.yaw if abs(angle) > math.pi / 2 else last.yaw + .8 * angle
            else:
                xy, yaw, velocity = d.xy, d.yaw, d.velocity
            current.append(Track(tick, d, xy, yaw, velocity))
        used = set(matches.values())
        held = [p for i, p in enumerate(tracks) if i not in used and tick == p.tick + 1]
        yield tick, [p.pose() for p in current] + [p.pose(p.predict(tick)) for p in held]
        tracks = current + held


def prepare(scene):
    from pyquaternion import Quaternion
    from mrv.carmap import box_corners_ego
    from path3_control import detections
    from path3_metrics import write_json

    rows = read(SEALED / "stage1_manifest.json")[scene]
    boxes = read(M1 / f"{scene}-boxes.json")

    def observations():
        for row in rows:
            t = row["tick"]
            frame = boxes[f"{scene}/t{t:04d}"]
            assert frame["t_us"] == row["t_us"]
            r, trans = frame["lidar2ego_r"], frame["lidar2ego_t"]
            rotation = Quaternion(r).rotation_matrix
            items = []
            for box, _, label in detections(frame):
                if label not in ASSET:
                    raise ValueError(f"Unknown BEVFormer class {label}")
                corners, yaw, _ = box_corners_ego(box, r, trans, conv=frame.get("yaw_conv", "mmdet3d"))
                velocity = (rotation @ np.r_[box[7:9], 0])[:2]
                speed = np.linalg.norm(velocity)
                velocity *= min(1., 40 / max(speed, 1e-6))
                items.append(Observation(ASSET[label], corners[:4, :2].mean(0), yaw, tuple(box[3:6]), velocity))
            yield t, items

    assert [r["tick"] for r in rows] == list(range(len(rows)))
    write_json(RUN / "poses" / f"{scene}.json", dict(smooth(observations())))


def read(path):
    return json.loads(path.read_text())


def self_test():
    def sample(x, yaw):
        return Observation("car", np.array([x, 0]), yaw, (2, 4, 1.5), np.array([10., 0.]))

    stream = [(0, [sample(31., 3.1)]), (1, [sample(32., -3.1)]), (2, []), (3, []), (4, [sample(35., 0.)])]
    result = dict(smooth(stream))
    assert result[1][0][1] == 32
    assert abs(result[1][0][3] - math.pi) < .05
    assert result[2][0][1] == 33 and not result[3]
    assert dict(smooth(stream[:3]))[2] == result[2]


def ground_card(parent, name, extent, z):
    from panda3d.core import CardMaker

    card = CardMaker(name)
    card.setFrame(-extent, extent, -extent, extent)
    node = parent.attachNewNode(card.generate())
    node.setP(-90)
    node.setZ(z)
    node.setTwoSided(True)
    return node


def load_models(engine):
    from direct.actor.Actor import Actor
    from metadrive.engine.asset_loader import AssetLoader
    from metadrive.component.vehicle.vehicle_type import DefaultVehicle, MVehicle, XLVehicle

    def asset(path):
        return AssetLoader.file_path("models", *path.split("/"))

    def vehicle(cls, *, ego=False):
        path, scale, offset, hpr = cls.path
        root = engine.render.attachNewNode(cls.__name__)
        body = engine.loader.loadModel(asset(path))
        body.reparentTo(root)
        body.setPos(*offset)
        body.setHpr(*hpr)
        body.setScale(*scale)
        for front, axle in ((True, cls.FRONT_WHEELBASE), (False, -cls.REAR_WHEELBASE)):
            end = "front" if front else "back"
            for side in (1, -1):
                wheel = engine.loader.loadModel(asset(f"{path.split('/')[0]}/right_tire_{end}.gltf"))
                wheel.reparentTo(root)
                wheel.setPos(side * cls.LATERAL_TIRE_TO_CENTER, axle, cls.TIRE_RADIUS)
                wheel.setSx(side * getattr(cls, "TIRE_MODEL_CORRECT", 1))
                wheel.setTwoSided(True)
        if ego:
            # The chase camera is attached to the chassis origin in the keys.
            body.setZ(offset[2] - cls.TIRE_RADIUS - cls.CHASSIS_TO_WHEEL_AXIS)
            for wheel in list(root.getChildren())[1:]:
                wheel.setZ(-cls.CHASSIS_TO_WHEEL_AXIS)
        else:
            low, _ = root.getTightBounds()
            for node in root.getChildren():
                node.setZ(node.getZ() - low.z)
        return root, (cls.DEFAULT_WIDTH, cls.DEFAULT_LENGTH, cls.DEFAULT_HEIGHT)

    car = vehicle(MVehicle)
    truck = vehicle(XLVehicle)
    ego, _ = vehicle(DefaultVehicle, ego=True)
    ego.setPos(0, 0, 0)

    def prop(path, scale, heading=0, actor=False):
        root = engine.render.attachNewNode(path)
        model = Actor(asset(path)) if actor else engine.loader.loadModel(asset(path))
        model.reparentTo(root)
        if actor and model.getAnimNames():
            model.pose(model.getAnimNames()[0], 0)
            model.update()
        model.setScale(*scale)
        model.setH(heading)
        low, _ = root.getTightBounds()
        model.setZ(-low.z)
        return root, None

    models = {
        "car": car, "truck": truck, "bus": truck,
        "pedestrian": prop("pedestrian/scene.gltf", (.01, .01, .01), 90, actor=True),
        "bike": prop("bicycle/scene.gltf", (.15, .15, .15)),
        "cone": prop("traffic_cone/scene.gltf", (.02, .02, .025)),
        "barrier": prop("barrier/scene.gltf", (.7, .7, .7), -90),
    }
    return models, ego


def render(scene, preview_tick):
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.engine.engine_utils import close_engine, get_engine, initialize_engine
    from metadrive.envs.scenario_env import ScenarioEnv
    from panda3d.core import BitMask32, Camera, Shader, Texture, loadPrcFileData
    from PIL import Image

    loadPrcFileData("", "load-display p3headlessgl")
    env = ScenarioEnv(dict(use_render=False, image_observation=True, norm_pixel=False,
                           sensors={"rgb": (RGBCamera, W, H)}, vehicle_config=dict(image_source="rgb"),
                           use_mesh_terrain=False, log_level=50))
    # Initialize the key renderer's engine and sensor without creating scenario managers or stepping physics.
    initialize_engine(env.config)
    engine = get_engine()
    try:
        camera = engine.get_sensor("rgb")
        camera.lens.setFov(60, 2 * math.degrees(math.atan(math.tan(math.radians(30)) * H / W)))
        camera.lens.setNear(.2)
        camera.track(engine.origin, [0, -7.5, 2.4], [0, -8, 0])

        terrain = engine.terrain
        # The road is flat throughout the detector range. Keep the installed terrain heightfield beyond it.
        axis = np.arange(terrain._heightmap_size) - terrain._heightmap_size // 2
        flat = np.hypot(axis[:, None], axis[None, :]) <= 100
        terrain.get_drivable_region = lambda _: flat[..., None]
        terrain.get_terrain_semantics = lambda _: bytes(terrain.semantic_tex.getExpectedRamImageSize())
        terrain.reset((0, 0))
        terrain.origin.setZ(terrain.origin.getZ() - .025)

        road = ground_card(engine.render, "SegFormer ground", 75, 0)
        tex = Texture("SegFormer ground RGB")
        tex.setup2dTexture(W, H, Texture.T_unsigned_byte, Texture.F_srgb_alpha)
        road.setShader(Shader.make(
            Shader.SL_GLSL,
            vertex="""#version 130
                uniform mat4 p3d_ModelViewProjectionMatrix;
                in vec4 p3d_Vertex;
                void main() { gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; }
            """,
            fragment="""#version 130
                uniform sampler2D road_rgb;
                out vec4 color;
                void main() {
                    vec4 sample_rgb = texelFetch(road_rgb, ivec2(gl_FragCoord.xy), 0);
                    if (sample_rgb.a < 0.5) discard;
                    color = vec4(sample_rgb.rgb, 1);
                }
            """), 10)
        road.setShaderInput("road_rgb", tex)
        models, ego = load_models(engine)
        # Preserve the key-relative bumper over the ground while depth-testing all ego parts.
        ego_mask = BitMask32.bit(20)
        for node in engine.render.getChildren():
            if node != ego:
                node.hide(ego_mask)
        ego.hide(camera.cam.node().getCameraMask())
        ego_camera = Camera("ego foreground")
        ego_camera.setLens(camera.lens)
        ego_camera.setScene(engine.render)
        ego_camera.setCameraMask(ego_mask)
        scene_region = camera.cam.node().getDisplayRegion(0)
        ego_region = scene_region.getWindow().makeDisplayRegion()
        ego_region.setSort(scene_region.getSort() + 1)
        ego_region.setClearDepthActive(True)
        ego_region.setClearDepth(1)
        ego_region.setCamera(camera.cam.attachNewNode(ego_camera))
        ego_region.setActive(True)
        instances = {asset: [] for asset in models}
        for model, _ in models.values():
            model.detachNode()

        poses = read(RUN / "poses" / f"{scene}.json")
        requested = [str(preview_tick)] if preview_tick is not None else list(poses)
        out = RUN / ("geometry" if preview_tick is not None else "controls") / scene
        out.mkdir(parents=True, exist_ok=True)
        for i, t in enumerate(requested):
            stem = f"t{int(t):04d}"
            for pool in instances.values():
                for node in pool:
                    node.hide()
            counts = dict.fromkeys(models, 0)
            for asset, x, y, yaw, width, length, height in poses[t]:
                index = counts[asset]
                counts[asset] += 1
                pool = instances[asset]
                model, size = models[asset]
                if index == len(pool):
                    pool.append(model.copyTo(engine.origin))
                node = pool[index]
                node.setPos(-y, x, 0)
                node.setH(math.degrees(yaw))
                if size is not None:
                    scale = np.array([width, length, height]) / size
                    node.setScale(*np.clip(scale, [.72, .72, .72], [1.4, 2.4, 1.5]))
                node.show()

            with Image.open(RUN / "road" / scene / f"{stem}.png") as canvas:
                rgb = np.asarray(canvas.convert("RGB"))
            assert rgb.shape == (H, W, 3)
            # The saved canvas uses fixed RGB sentinels for uncovered ground and sky.
            covered = ((rgb != (76, 78, 80)).any(axis=-1) & (rgb != (174, 194, 202)).any(axis=-1))
            rgba = np.dstack([rgb, covered.astype(np.uint8) * 255])
            tex.setRamImageAs(np.ascontiguousarray(rgba[::-1]).tobytes(), "RGBA")
            if i == 0:
                engine.graphicsEngine.renderFrame()
            image = camera.perceive(to_float=False, new_parent_node=engine.origin,
                                    position=[0, -7.5, 2.4], hpr=[0, -8, 0])
            path = out / f"{stem}.png"
            pending = path.with_suffix(".partial")
            Image.fromarray(np.ascontiguousarray(image[..., ::-1])).save(pending, format="PNG")
            pending.replace(path)
            if int(t) % 25 == 0 or preview_tick is not None:
                print(f"MESH {scene} {stem}", flush=True)
    finally:
        close_engine()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "render", "self-test"])
    parser.add_argument("scene", nargs="?")
    parser.add_argument("--tick", type=int)
    args = parser.parse_args()
    self_test()
    if args.mode == "prepare":
        (RUN / "poses").mkdir(parents=True, exist_ok=True)
        prepare(args.scene)
    elif args.mode == "render":
        render(args.scene, args.tick)
