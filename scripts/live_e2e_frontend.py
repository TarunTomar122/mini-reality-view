"""Live splat front end as a server process (end-to-end live run, scripts/live_e2e.py).

Runs in the DrivingForward venv (torch 1.12 / CUDA 11.3, python 3.8) on its own GPU. It plays a recorded drive like a
real car: the six camera JPEGs (held in memory as compressed bytes, as a camera driver would hand them over) become
available at their real exposure times; at each 10 Hz tick the six images are decoded (OpenCV, threads), uploaded and
pushed through ffgs_fast.FastFrontEnd (the 90 ms/tick path, = ffgs_chase.py --clean --full-alpha), and the chase-view
RGB (uint8 HxWx3) + alpha (float32 HxW) are written into a slot of a shared-memory ring that the pipeline reads.

Camera picks per tick (--pick in each run command):
  manifest  the six files data/temporal_manifest.json lists for the tick (the files the saved controls used; nearest
            exposure, up to ~50 ms after the tick). The tick is ready when the LAST of the six is exposed.
  latest    true live: for each camera the newest exposure at or before the nominal tick time. Ready at the tick.

Protocol (one JSON object per line). stdin: {"cmd": "prepare", ...}, {"cmd": "go", "t0": ...}, {"cmd": "ack",
"slot": s}, {"cmd": "quit"}. stdout: lines starting with "@@" + JSON (events); everything else goes to stderr.
The ring is bounded: a slot is reused only after the reader acks it (back-pressure; any wait is recorded).
Clock: time.monotonic (CLOCK_MONOTONIC, one clock for every process on the node).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))

OUT = sys.stdout
sys.stdout = sys.stderr   # every print of the imported modules goes to stderr; events use OUT
LOCK = threading.Lock()


def emit(**event):
    with LOCK:
        OUT.write("@@" + json.dumps(event) + "\n")
        OUT.flush()


def log(*args):
    print("FE", *args, file=sys.stderr, flush=True)


def stamp(name):
    return int(Path(name).stem.rsplit("__", 1)[1])


class Ring:
    """slots x (rgb uint8 [H, W, 3] + alpha float32 [H, W]) in one /dev/shm file; free slots handed out in order."""

    def __init__(self, path, slots, wh):
        w, h = wh
        self.rgb_bytes, self.alpha_bytes = h * w * 3, h * w * 4
        self.size = self.rgb_bytes + self.alpha_bytes
        self.mm = np.memmap(path, dtype=np.uint8, mode="r+", shape=(slots, self.size))
        self.rgb = [self.mm[i, :self.rgb_bytes].reshape(h, w, 3) for i in range(slots)]
        self.alpha = [self.mm[i, self.rgb_bytes:].view(np.float32).reshape(h, w) for i in range(slots)]
        self.free = queue.Queue()
        for i in range(slots):
            self.free.put(i)
        self.slots = slots


class Server:
    def __init__(self, a):
        from ffgs_chase import CameraTables, SingleFrame, manifest_rows, PIN
        import subprocess

        revision = subprocess.check_output(["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True).strip()
        if revision != PIN:
            raise ValueError("Expected DrivingForward %s, found %s" % (PIN, revision))
        if a.tf32 == "off":
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self.a = a
        self.wh = a.wh
        t = time.monotonic()
        self.sf = SingleFrame(a.repo, a.repo / "weights_SF", "tpv", clean=True, wh=a.wh)
        log("SingleFrame loaded %.1f s" % (time.monotonic() - t))
        t = time.monotonic()
        self.nusc = CameraTables(a.dataroot)
        self.by_file = {sd["filename"]: sd for sd in self.nusc.sample_data}
        self.manifest = manifest_rows()
        log("nuScenes tables loaded %.1f s" % (time.monotonic() - t))
        self.ring = Ring(a.shm, a.slots, a.wh)
        self.pool = ThreadPoolExecutor(max_workers=a.decode_threads)
        self.fast = None
        self.voxel_tf32 = None
        self.pinned = [torch.empty(6, 900, 1600, 3, dtype=torch.uint8).pin_memory() for _ in range(a.buffers)]
        self.buffer_free = queue.Queue()
        for i in range(a.buffers):
            self.buffer_free.put(i)
        self.cmds = queue.Queue()
        self.prepared = None

    # ---------------------------------------------------------------------------------------------- camera timeline
    def camera_records(self, scene):
        """every exposure of the six cameras in this scene: {cam: (timestamps sorted, filenames)}"""
        from ffgs_chase import CAMS

        token = next(x for x in self.nusc.scene if x["name"] == scene)["token"]
        samples = {s["token"] for s in self.nusc.index["sample"].values() if s.get("scene_token") == token}
        rows = {cam: [] for cam in CAMS}
        for sd in self.nusc.sample_data:
            if sd["sample_token"] in samples and sd["channel"] in rows:
                rows[sd["channel"]].append((sd["timestamp"], sd["filename"]))
        out = {}
        for cam in CAMS:
            r = sorted(rows[cam])
            out[cam] = (np.array([x[0] for x in r], np.int64), [x[1] for x in r])
        return out

    def plan(self, scene, ticks, pick):
        """-> per tick: six files (CAMS order), ready time (s after nominal tick 0), exposures (us)"""
        from ffgs_chase import CAMS

        rows = self.manifest[scene]
        t_first = rows[ticks[0]]["t_us"]
        out = []
        if pick == "latest":
            recs = self.camera_records(scene)
        for tick in ticks:
            r = rows[tick]
            if pick == "manifest":
                files = list(r["files"])
                exp = [stamp(f) for f in files]
                ready = (max(exp) - t_first) / 1e6
            else:
                files, exp = [], []
                for cam in CAMS:
                    ts, names = recs[cam]
                    j = int(np.searchsorted(ts, r["t_us"], side="right")) - 1
                    if j < 0:
                        j = 0   # no exposure yet before the first tick: the first one (only possible at tick 0)
                    files.append(names[j])
                    exp.append(int(ts[j]))
                ready = max((r["t_us"] - t_first) / 1e6, (max(exp) - t_first) / 1e6)
            out.append(dict(tick=tick, files=files, exposures_us=exp, ready=ready,
                            oldest=(min(exp) - t_first) / 1e6, newest=(max(exp) - t_first) / 1e6))
        return out, t_first

    # ---------------------------------------------------------------------------------------------- decode
    def decode_into(self, data, out):
        import cv2

        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != out.shape:
            raise ValueError("decode gave %s, expected %s" % (None if bgr is None else bgr.shape, out.shape))
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=out)

    def submit(self, blobs, slot):
        view = self.pinned[slot].numpy()
        return [self.pool.submit(self.decode_into, b, view[i]) for i, b in enumerate(blobs)]

    def check_decoder(self, files):
        """cv2.imdecode(bytes) == Pillow on one tick (the reference decoder of the saved controls)"""
        from PIL import Image

        for name in files:
            with Image.open(self.a.dataroot / name) as image:
                ref = np.asarray(image.convert("RGB"))
            out = np.empty_like(ref)
            self.decode_into((self.a.dataroot / name).read_bytes(), out)
            if not np.array_equal(out, ref):
                return False
        return True

    # ---------------------------------------------------------------------------------------------- run
    def prepare(self, cmd):
        from ffgs_chase import tick_geometry, rig_sha256
        from ffgs_fast import FastFrontEnd, calibrate_voxel_tf32, model_order_files

        t = time.monotonic()
        scene, ticks, accepted = cmd["scene"], cmd["ticks"], cmd["accepted"]
        plan, t_first = self.plan(scene, ticks, cmd["pick"])
        order = None
        geometry = None
        rigs = set()
        for p, ok in zip(plan, accepted):
            if not ok:
                continue
            # the rig: calibrated_sensor of these six files (camera-only, fixed per drive)
            g = tick_geometry(self.by_file, self.nusc, {"files": p["files"]})
            rigs.add(rig_sha256(g))
            geometry = geometry or g
        if len(rigs) != 1:
            raise ValueError("%s: rig changed within the drive (%d versions)" % (scene, len(rigs)))
        # model camera order + the compressed bytes ("the camera hands over JPEGs at exposure time")
        blobs = []
        for p in plan:
            files = model_order_files(self.sf, p["files"])
            p["model_files"] = files
            blobs.append([(self.a.dataroot / f).read_bytes() for f in files])
        first = next(p for p, ok in zip(plan, accepted) if ok)
        same = self.check_decoder(first["model_files"])
        if not same:
            raise RuntimeError("cv2 decode != Pillow on %s" % scene)
        if self.fast is None:
            from PIL import Image

            frames = torch.from_numpy(np.stack([np.asarray(Image.open(self.a.dataroot / f).convert("RGB"))
                                                for f in first["model_files"]])).cuda().permute(0, 3, 1, 2)
            self.voxel_tf32, errors = calibrate_voxel_tf32(self.sf, self.a.dataroot, geometry, frames)
            log("VOXEL_TF32 %s errors %s" % (self.voxel_tf32, errors))
            self.fast = FastFrontEnd(self.sf, fp16=False, graphs=True, benchmark=True, voxel_tf32=self.voxel_tf32)
            del frames
        self.fast.set_rig(geometry[1], geometry[2], (1600, 900))
        # warm-up on this drive's first accepted ticks (graph capture after a rig change, cudnn picks)
        for i in range(min(8, len(plan))):
            if accepted[i]:
                slot = self.buffer_free.get()
                for f in self.submit(blobs[i], slot):
                    f.result()
                rgb, alpha = self.fast.tick(self.fast.upload(self.pinned[slot]), self.sf.chase, self.sf.wh)
                rgb.cpu()
                self.buffer_free.put(slot)
        torch.cuda.synchronize()
        self.prepared = dict(cmd=cmd, plan=plan, blobs=blobs, accepted=accepted, t_first=t_first)
        emit(ev="prepared", run=cmd["name"], seconds=time.monotonic() - t, decoder_check=same,
             voxel_tf32=self.voxel_tf32, plan=[{k: p[k] for k in ("tick", "files", "exposures_us", "ready", "oldest",
                                                                  "newest")} for p in plan],
             peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)

    def go(self, t0):
        """paced replay: tick i is decoded from time t0 + ready[i] on; the GPU loop runs ticks in order"""
        prep = self.prepared
        cmd, plan, blobs, accepted = prep["cmd"], prep["plan"], prep["blobs"], prep["accepted"]
        paced = cmd.get("paced", True)
        todo = queue.Queue(maxsize=self.a.buffers)
        torch.cuda.reset_peak_memory_stats()

        def dispatcher():
            for i, p in enumerate(plan):
                due = t0 + p["ready"] if paced else 0.0
                while time.monotonic() < due:
                    time.sleep(min(0.002, max(due - time.monotonic(), 0)))
                avail = time.monotonic()
                if not accepted[i]:
                    todo.put((i, None, None, avail, avail))
                    continue
                slot = self.buffer_free.get()   # bounded: waits only if the GPU loop is `buffers` ticks behind
                got = time.monotonic()
                todo.put((i, slot, self.submit(blobs[i], slot), avail, got))
            todo.put(None)

        th = threading.Thread(target=dispatcher, daemon=True)
        th.start()
        while True:
            item = todo.get()
            if item is None:
                break
            i, slot, futures, avail, got = item
            if slot is None:
                ring_slot, w_ring = self.take_slot()
                self.ring.rgb[ring_slot][...] = 0
                self.ring.alpha[ring_slot][...] = 0
                now = time.monotonic()
                emit(ev="tick", run=cmd["name"], i=i, slot=ring_slot, accepted=False, avail=avail, start=now,
                     decoded=now, gpu_done=now, written=now, ring_wait=w_ring, buffer_wait=0.0, kept=0,
                     ring_used=self.ring.slots - self.ring.free.qsize())
                continue
            start = time.monotonic()
            for f in futures:
                f.result()
            decoded = time.monotonic()
            rgb, alpha = self.fast.tick(self.fast.upload(self.pinned[slot]), self.sf.chase, self.sf.wh)
            rgb = rgb.permute(1, 2, 0).contiguous().cpu().numpy()   # syncs
            alpha = alpha.float().cpu().numpy()
            gpu_done = time.monotonic()
            self.buffer_free.put(slot)
            ring_slot, w_ring = self.take_slot()
            self.ring.rgb[ring_slot][...] = rgb
            self.ring.alpha[ring_slot][...] = alpha
            written = time.monotonic()
            emit(ev="tick", run=cmd["name"], i=i, slot=ring_slot, accepted=True, avail=avail, start=start,
                 decoded=decoded, gpu_done=gpu_done, written=written, ring_wait=w_ring, buffer_wait=got - avail,
                 kept=int(self.fast.last["keep"].sum()) if "keep" in self.fast.last else -1,
                 ring_used=self.ring.slots - self.ring.free.qsize())
        th.join()
        emit(ev="run_done", run=cmd["name"], peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
             reserved_gib=torch.cuda.memory_reserved() / 2 ** 30)

    def take_slot(self):
        t = time.monotonic()
        slot = self.ring.free.get()
        return slot, time.monotonic() - t

    def reader(self):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            cmd = json.loads(line)
            if cmd["cmd"] == "ack":
                self.ring.free.put(int(cmd["slot"]))
            else:
                self.cmds.put(cmd)
        self.cmds.put({"cmd": "quit"})

    def serve(self):
        threading.Thread(target=self.reader, daemon=True).start()
        emit(ev="ready", gpu=torch.cuda.get_device_name(0), torch=torch.__version__, pid=os.getpid(),
             tf32=self.a.tf32, slots=self.ring.slots)
        while True:
            cmd = self.cmds.get()
            try:
                if cmd["cmd"] == "prepare":
                    self.prepare(cmd)
                elif cmd["cmd"] == "go":
                    self.go(float(cmd["t0"]))
                elif cmd["cmd"] == "quit":
                    break
            except Exception as error:  # report and stop: the launcher aborts the run
                import traceback

                emit(ev="error", text=traceback.format_exc())
                raise
        emit(ev="bye")


def main():
    from mrv.chase_wh import parse_wh

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", type=Path, default=ROOT / "ext/DrivingForward")
    p.add_argument("--dataroot", type=Path, default=ROOT / "data/nuscenes_full")
    p.add_argument("--shm", type=Path, required=True)
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--buffers", type=int, default=4)
    p.add_argument("--decode-threads", type=int, default=6)
    p.add_argument("--wh", default="832x480")
    p.add_argument("--tf32", choices=("on", "off"), default="on")
    a = p.parse_args()
    a.wh = parse_wh(a.wh)
    torch.set_num_threads(2)
    with torch.no_grad():
        Server(a).serve()


if __name__ == "__main__":
    main()
