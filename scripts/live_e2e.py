"""End-to-end live run of Mini Reality View at 832x480: six raw nuScenes camera JPEGs per 10 Hz tick -> fast 3D Gaussian
splat front end (scripts/live_e2e_frontend.py, DrivingForward venv, its own GPU) -> chase-view control + our car sprite
(KEEP) -> the 5-GPU streaming CausVid step pipeline (scripts/live_pipeline.py, arm "fast", unchanged) -> frames out.

Processes on ONE node (6 A6000s):
  GPU 0..4  the pipeline stages enc | d0 | d1 | d2 | dec (live_pipeline.Stage; same model path, levers and queues).
            Only the encoder's INPUT changes: instead of the precomputed windows it assembles window k from the
            per-tick controls as they arrive (frame 8k+16 is the last one it needs) and starts at once.
  GPU 5     the splat front end server (torch 1.12 venv). It writes each tick's chase RGB + alpha into a bounded
            shared-memory ring (/dev/shm) and announces it on a pipe; slots are reused only after an ack.
  CPU       this launcher process: reads each tick from the ring, coverage = alpha >= 0.10, pastes our car sprite
            (live_egoctl.ego_control's paste, keep = sprite alpha >= 0.5), hands the frame to the encoder through a
            bounded queue.

Control sources (one paced run each per drive):
  saved        the saved controls (runs/realook/native832/ffgs-832x480) released at the real exposure times through
               the same assembler -> must equal the pipeline's earlier output bit for bit (live_stream/pipeline).
  fe_manifest  live front end on the same six JPEGs the saved controls used (temporal_manifest; ready when the last
               of the six is exposed) -> controls compared with the saved ones pixel by pixel.
  fe_latest    live front end, each camera's newest exposure at or before the 10 Hz tick (ready at the tick): the
               real-car run; the three-panel videos come from it.

  python scripts/live_e2e.py run|report|self-test [--root ROOT] [--scenes a,b]       (slurm/live_e2e.sh)
"""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
for entry in (ROOT_DIR, ROOT_DIR / "scripts"):
    if str(entry) not in sys.path:
        sys.path.append(str(entry))

import live_pipeline as P  # noqa: E402

S = P.S
E, L = S.E, S.L
RUN = Path("runs/realook")
DEFAULT_ROOT = RUN / "live_e2e"
PIPE_FRAMES = RUN / "live_stream/pipeline/frames/fast_{scene}.pt"   # the 18:00 pipeline run (saved controls)
ARM = "fast"
STRIDE, FRAMES, FPS = P.STRIDE, P.FRAMES, P.FPS
SOURCES = ("saved", "fe_manifest", "fe_latest")
PRIMARY = "fe_latest"
TICK_QUEUE = 24        # launcher -> encoder, frames (bounded)
RING_SLOTS = 16        # front end -> launcher, frames (bounded)
GET_TIMEOUT = 600
FE_PY = "ext/DrivingForward/.venv/bin/python"
CAM_FRONT = 1          # index in mrv.nusc.CAMS order (the manifest's file order)


def now():
    return time.monotonic()


# ------------------------------------------------------------------------------------------------------------ stages
class E2EStage(P.Stage):
    def __init__(s, cfg, rank, roles, device, queues, res):
        super().__init__(dict(cfg, scenes=[]), rank, roles, device, queues, res)   # no precomputed windows loaded
        s.cfg = cfg

    def run_enc(s, run, t0):
        """window k = control frames 8k..8k+16 (the drive's last frame repeated past its end, as joined_inputs)"""
        scene, n = run["scene"], s.cfg["n"][run["scene"]]
        rgb_f, cov_f, recv = {}, {}, {}
        got, rows = 0, []
        for k in range(run["count"]):
            last = min(STRIDE * k + FRAMES - 1, n - 1)
            while got <= last:
                sc, i, rgb, cov = s.q["ticks"].get(timeout=GET_TIMEOUT)
                assert (sc, i) == (scene, got), (sc, i, scene, got)
                rgb_f[i], cov_f[i], recv[i] = rgb, cov, now()
                got += 1
            idx = [min(j, n - 1) for j in range(STRIDE * k, STRIDE * k + FRAMES)]
            rgb = np.stack([rgb_f[j] for j in idx])
            cov = np.stack([cov_f[j] for j in idx])
            arrive = recv[last]
            start = now()
            ctx = s.encoder(rgb, cov)
            L.sync()
            end = now()
            ctx = P.pack(ctx)
            for name in ("ctx0", "ctx1", "ctx2"):
                s.q[name].put((scene, k, ctx))
            rows.append(dict(k=k, arrive=arrive, start=start, end=end, put=now()))
            for j in [j for j in rgb_f if j < STRIDE * (k + 1)]:   # frames no later window needs
                del rgb_f[j], cov_f[j]
        return rows

    def run_dec(s, run, t0):
        rows, frames, latents = [], [], []
        s.decoder.reset()
        for k in range(run["count"]):
            w0 = now()
            sz, kz, zc = s.q["dec"].get(timeout=GET_TIMEOUT)
            assert (sz, kz) == (run["scene"], k), (sz, kz, run["scene"], k)
            zc = P.unpack(zc)
            if run["save"]:
                latents.append(zc)
            z = zc.to(s.device)
            L.sync()
            start = now()
            f = s.decoder(z).cpu().numpy()
            end = now()
            if run["save"]:
                frames.extend(list(f))
            rows.append(dict(k=k, wait=w0, start=start, end=end, ready=end, frames=len(f)))
        if run["save"]:
            path = Path(s.cfg["root"]) / "frames" / f"{run['name']}.pt"
            n, selected = s.cfg["n"][run["scene"]], np.asarray(s.cfg["selected"][run["scene"]], bool)
            S.save_frames(path, frames, n, selected, {"arm": run["arm"], "scene": run["scene"], "source": run["source"],
                                                      "pipeline": True, "layout": s.cfg["layout"]},
                          extra={"all_frames": torch.from_numpy(np.stack(frames)), "latents": latents})
        return rows


def worker(rank, cfg, queues, barrier, t0_box, results):
    try:
        if not cfg["selftest"]:
            os.environ["CUDA_VISIBLE_DEVICES"] = cfg["devices"][rank]
            L.DEVICE = "cuda"
            device = torch.device("cuda:0")
            torch.cuda.set_device(device)
        else:
            L.DEVICE = "cpu"
            device = torch.device("cpu")
        torch.set_num_threads(1)
        import signal

        signal.signal(signal.SIGUSR1, L.request_stop)
        roles = tuple(cfg["layout"][rank])
        stage = E2EStage(cfg, rank, roles, device, queues, results)
        results.put(("ready", rank, roles, stage.gpu))
        for run in cfg["runs"]:
            stage.configure(run["arm"])
            if L.on_gpu():
                torch.cuda.reset_peak_memory_stats(device)
            barrier.wait()
            barrier.wait()   # the launcher sets t0 in between
            t0 = t0_box.value
            out, errors = {}, []

            def go(role):
                try:
                    if role == "enc":
                        out[role] = stage.run_enc(run, t0)
                    elif role == "dec":
                        out[role] = stage.run_dec(run, t0)
                    else:
                        out[role] = stage.run_d(int(role[1]), run, t0)
                except Exception:  # noqa: BLE001
                    errors.append(traceback.format_exc())

            threads = [threading.Thread(target=go, args=(r,)) for r in roles]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            if errors:
                raise RuntimeError("\n".join(errors))
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if L.on_gpu() else 0.0
            reserved = torch.cuda.max_memory_reserved(device) / 2**30 if L.on_gpu() else 0.0
            results.put(("run", rank, run["name"], {"roles": roles, "t0": t0, "rows": out, "peak_gib": peak,
                                                    "reserved_gib": reserved,
                                                    "graph_check": dict(stage.fwd.graph_check) if stage.fwd else {}}))
        results.put(("done", rank, None, None))
    except Exception:  # noqa: BLE001
        results.put(("error", rank, traceback.format_exc(), None))
        raise


# ------------------------------------------------------------------------------------------------------------ front end
class FrontEnd:
    """the front end server process + its event stream + the shared-memory ring"""

    def __init__(s, cfg, log_path):
        w, h = E.WH
        s.rgb_bytes, s.size = h * w * 3, h * w * 3 + h * w * 4
        shm_dir = Path("/dev/shm") if os.access("/dev/shm", os.W_OK) else Path(os.environ.get("TMPDIR", "/tmp"))
        s.path = shm_dir / f"mrv-e2e-{os.environ.get('SLURM_JOB_ID', os.getpid())}.ring"
        s.mm = np.memmap(s.path, dtype=np.uint8, mode="w+", shape=(RING_SLOTS, s.size))
        s.events = queue.Queue()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=cfg["fe_device"], OMP_NUM_THREADS="2")
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)   # torch 1.12 rejects expandable_segments (the pipeline's setting)
        cmd = [cfg["fe_python"], "-u", str(Path(cfg["code"]) / "live_e2e_frontend.py"), "--shm", str(s.path),
               "--slots", str(RING_SLOTS), "--wh", f"{w}x{h}", "--tf32", cfg["tf32"],
               "--decode-threads", str(cfg["decode_threads"])]
        s.log = open(log_path, "a")
        s.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=s.log, text=True,
                                  bufsize=1, env=env)
        s.lock = threading.Lock()
        threading.Thread(target=s._read, daemon=True).start()
        s.info = s.expect("ready", timeout=900)
        print(f"FRONTEND ready {s.info}", flush=True)

    def _read(s):
        for line in s.proc.stdout:
            if line.startswith("@@"):
                s.events.put(json.loads(line[2:]))
        s.events.put({"ev": "eof"})

    def send(s, **cmd):
        with s.lock:
            s.proc.stdin.write(json.dumps(cmd) + "\n")
            s.proc.stdin.flush()

    def expect(s, kind, timeout=GET_TIMEOUT):
        ev = s.events.get(timeout=timeout)
        if ev["ev"] in ("error", "eof"):
            raise RuntimeError(f"front end: {ev.get('text', ev)}")
        if ev["ev"] != kind:
            raise RuntimeError(f"front end: expected {kind}, got {ev}")
        return ev

    def read_slot(s, slot):
        w, h = E.WH
        row = s.mm[slot]
        rgb = np.array(row[:s.rgb_bytes]).reshape(h, w, 3)
        alpha = np.array(row[s.rgb_bytes:]).view(np.float32).reshape(h, w)
        s.send(cmd="ack", slot=int(slot))
        return rgb, alpha

    def close(s):
        try:
            s.send(cmd="quit")
            s.proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            s.proc.kill()
        s.path.unlink(missing_ok=True)


class CpuFrontEnd:
    """self-test stand-in: serves the saved (tiny) controls through the same ring/event protocol, in-process"""

    def __init__(s, controls):
        s.controls, s.events, s.prep = controls, queue.Queue(), None
        s.info = {"gpu": "cpu"}

    def send(s, **cmd):
        if cmd["cmd"] == "prepare":
            s.prep = cmd
            n = len(cmd["ticks"])
            plan = [dict(tick=t, files=["x"] * 6, exposures_us=[0] * 6, ready=i / 50, oldest=i / 50, newest=i / 50)
                    for i, t in enumerate(cmd["ticks"])]
            s.events.put({"ev": "prepared", "run": cmd["name"], "plan": plan, "seconds": 0.0, "peak_gib": 0.0})
            s.n = n
        elif cmd["cmd"] == "go":
            def play():
                t0 = cmd["t0"]
                for i in range(s.n):
                    due = t0 + i / 50
                    while now() < due:
                        time.sleep(0.001)
                    t = now()
                    s.events.put({"ev": "tick", "run": s.prep["name"], "i": i, "slot": i, "accepted": True, "avail": t,
                                  "start": t, "decoded": t, "gpu_done": t, "written": t, "ring_wait": 0.0,
                                  "buffer_wait": 0.0, "kept": 1, "ring_used": 1})
                s.events.put({"ev": "run_done", "run": s.prep["name"], "peak_gib": 0.0, "reserved_gib": 0.0})
            threading.Thread(target=play, daemon=True).start()

    def expect(s, kind, timeout=GET_TIMEOUT):
        ev = s.events.get(timeout=timeout)
        assert ev["ev"] == kind, ev
        return ev

    def read_slot(s, slot):
        rgb, alpha = s.controls
        return rgb[slot].copy(), alpha[slot].copy()

    def close(s):
        pass


# ------------------------------------------------------------------------------------------------------------ launcher
def need_frames(n, count):
    return min(STRIDE * (count - 1) + FRAMES, n)


_BOX = {}


def sprite_box(sprite):
    """rows/cols where the sprite changes a frame (alpha or shadow > 0); outside it paste() gives the frame back exactly
    (x / 255 * 255 rounds back to x in float32), so pasting only this crop is bit-identical (check-inputs tests it)"""
    key = id(sprite)
    if key not in _BOX:
        ys, xs = np.nonzero((sprite["alpha"] > 0) | (sprite["shadow"] > 0))
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = {k: v[y0:y1, x0:x1] for k, v in sprite.items()}
        _BOX[key] = ((slice(y0, y1), slice(x0, x1)), crop)
    return _BOX[key]


def ego_frame(rgb, alpha, sprite, keep):
    """one control frame -> what the encoder gets: live_egoctl.ego_control on vace_aligned.real_coverage
    (sprite None: the CPU self-test, no car)"""
    from realook_composite import paste
    from vace_aligned import real_coverage

    cov = real_coverage(alpha[None])[0]
    if sprite is None:
        return rgb, cov
    box, crop = sprite_box(sprite)
    out = rgb.copy()
    f = out[box].astype(np.float32) / 255
    f *= 1 - crop["shadow"][..., None]
    a = crop["alpha"][..., None]
    out[box] = (np.clip(f * (1 - a) + crop["rgb"] * a, 0, 1) * 255).round().astype(np.uint8)
    return out, cov | keep


def feed(cfg, run, t0, fe, q, sprite, keep, saved):
    """one run's controls -> the encoder's tick queue; -> per-tick records + the raw controls (for checks / video)"""
    scene, n = run["scene"], cfg["n"][run["scene"]]
    need = need_frames(n, run["count"])
    rows, keep_rgb, keep_alpha = [], [], []
    capture = cfg["capture"][scene]
    if run["source"] == "saved":
        rgb_all, alpha_all = saved[scene]
        for i in range(need):
            due = t0 + capture[i] if run["paced"] else now()
            while now() < due:
                time.sleep(min(0.002, max(due - now(), 0)))
            avail = now()
            rgb, cov = ego_frame(rgb_all[i], alpha_all[i], sprite, keep)
            q.put((scene, i, rgb, cov))
            rows.append(dict(i=i, avail=avail, put=now(), qsize=q.qsize()))
        return rows, None
    for i in range(need):
        ev = fe.expect("tick")
        assert ev["i"] == i, (ev, i)
        got = now()
        rgb, alpha = fe.read_slot(ev["slot"])
        e_rgb, cov = ego_frame(rgb, alpha, sprite, keep)
        q.put((scene, i, e_rgb, cov))
        put = now()
        if run["save"]:
            keep_rgb.append(rgb)
            keep_alpha.append(alpha)
        rows.append({k: ev[k] for k in ("i", "accepted", "avail", "start", "decoded", "gpu_done", "written", "ring_wait",
                                        "buffer_wait", "kept", "ring_used")} | dict(got=got, put=put, qsize=q.qsize()))
    if run["source"].startswith("fe"):
        done = fe.expect("run_done")
        rows.append({"run_done": done})
    return rows, (np.stack(keep_rgb), np.stack(keep_alpha)) if run["save"] else None


def control_check(rgb, alpha, saved_rgb, saved_alpha, selected, sprite, keep):
    """front-end controls vs the saved ones, accepted frames: pixels, coverage flips, window inputs identical?"""
    from vace_aligned import real_coverage

    sel = np.flatnonzero(selected[:len(rgb)])
    d = np.abs(rgb[sel].astype(np.int16) - saved_rgb[sel].astype(np.int16)).max(-1)
    da = np.abs(alpha[sel] - saved_alpha[sel])
    cov, cov_s = real_coverage(alpha), real_coverage(saved_alpha[:len(alpha)])
    flips = (cov[sel] != cov_s[sel]).sum((1, 2))
    per_frame_rgb_px = (d > 0).sum((1, 2))
    identical = [bool(per_frame_rgb_px[j] == 0 and flips[j] == 0) for j in range(len(sel))]
    npx = d.shape[1] * d.shape[2]
    return {"frames": int(len(sel)), "pixels_per_frame": int(npx),
            "rgb_mae_u8": float(d.mean()), "rgb_max_u8": int(d.max()),
            "rgb_pixels_differing_mean": float(per_frame_rgb_px.mean()),
            "rgb_pixels_differing_max": int(per_frame_rgb_px.max()),
            "rgb_pixels_differing_frac_mean": float(per_frame_rgb_px.mean() / npx),
            "rgb_pixels_off_gt8_mean": float((d > 8).sum((1, 2)).mean()),
            "alpha_mae": float(da.mean()), "alpha_max": float(da.max()),
            "coverage_flips_mean": float(flips.mean()), "coverage_flips_max": int(flips.max()),
            "coverage_flip_frac_mean": float(flips.mean() / npx),
            "frames_identical": int(sum(identical)), "first_frames_identical": identical[:5]}


def make_cfg(a):
    scenes = list(a.scenes)
    sprite = E.load_sprite()
    counts, n, sel, capture, ticks, exposure = {}, {}, {}, {}, {}, {}
    for s in scenes:
        d = S.drive(s, sprite)
        counts[s], n[s], sel[s], ticks[s] = len(d["windows"]), d["n"], d["selected"].tolist(), d["ticks"]
        cap, off, src = P.exposure_times(s, d["ticks"])
        capture[s] = cap
        exposure[s] = {"source": src, "all_offset_ms_max": float(max(off))}
    runs = [dict(name="warm", arm=ARM, source="saved", scene=scenes[0], count=P.WARM_WINDOWS, paced=False, save=False),
            dict(name=f"warm_fe", arm=ARM, source="fe_latest", scene=scenes[0], count=P.WARM_WINDOWS, paced=True,
                 save=False)]
    for s in scenes:
        for src in a.sources:
            runs.append(dict(name=f"{src}_{s}", arm=ARM, source=src, scene=s, count=counts[s], paced=True, save=True))
        if s == scenes[0] and "saved" in a.sources:   # same job, same input again: is the pipeline repeatable?
            runs.append(dict(name=f"saved2_{s}", arm=ARM, source="saved", scene=s, count=counts[s], paced=True,
                             save=True))
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    layout = P.LAYOUTS[5]
    if len(devices) < 6:
        raise SystemExit(f"need 6 visible GPUs (5 pipeline + 1 front end), got {devices}")
    return dict(root=str(a.root), scenes=scenes, runs=runs, n=n, selected=sel, layout=layout, devices=devices[:5],
                fe_device=devices[5], selftest=False, capture=capture, exposure=exposure, ticks=ticks,
                code=str(Path(__file__).resolve().parent), fe_python=a.fe_python, tf32=a.tf32,
                decode_threads=a.decode_threads)


def launch(cfg, fe_factory, saved):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    names = ("ctx0", "ctx1", "ctx2", "x1", "x2", "dec")
    queues = {name: ctx.Queue(maxsize=P.QUEUE_MAX) for name in names}
    queues["ticks"] = ctx.Queue(maxsize=TICK_QUEUE)
    nproc = len(cfg["layout"])
    barrier, t0_box, results = ctx.Barrier(nproc + 1), ctx.Value("d", 0.0), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, cfg, queues, barrier, t0_box, results), daemon=True)
             for r in range(nproc)]
    for p in procs:
        p.start()
    fe = fe_factory()
    collected, ready, done_events, failure = {}, {}, {}, []

    def collect():
        done = 0
        while done < nproc:
            try:
                kind, rank, x, y = results.get(timeout=30)
            except Exception:  # noqa: BLE001
                dead = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
                if dead:
                    failure.append(f"a stage process died (exit codes {dead})")
                    barrier.abort()
                    return
                continue
            if kind == "ready":
                ready[rank] = {"roles": x, "gpu": y}
                print(f"READY rank {rank} {x} on {y}", flush=True)
            elif kind == "run":
                collected.setdefault(x, {})[rank] = y
                if len(collected[x]) == nproc:
                    print(f"RUN_DONE {x}", flush=True)
                    done_events.setdefault(x, threading.Event()).set()
            elif kind == "error":
                failure.append(f"rank {rank}:\n{x}")
                barrier.abort()
                return
            else:
                done += 1

    collector = threading.Thread(target=collect, daemon=True)
    collector.start()
    sprite = None if cfg["selftest"] else E.load_sprite()
    keep = None if cfg["selftest"] else E.sprite_keep(sprite)
    feeds, controls, prepared = {}, {}, {}
    try:
        for run in cfg["runs"]:
            name = run["name"]
            if run["source"].startswith("fe"):
                scene = run["scene"]
                n = cfg["n"][scene]
                need = need_frames(n, run["count"])
                fe.send(cmd="prepare", name=name, scene=scene, ticks=cfg["ticks"][scene][:need],
                        accepted=cfg["selected"][scene][:need], pick=run["source"][3:], paced=run["paced"])
                prepared[name] = fe.expect("prepared", timeout=1800)
                print(f"PREPARED {name} in {prepared[name]['seconds']:.1f} s", flush=True)
            barrier.wait(timeout=3600)
            t0 = now() + 0.5
            t0_box.value = t0
            barrier.wait(timeout=600)
            if run["source"].startswith("fe"):
                fe.send(cmd="go", t0=t0)
            rows, ctl = feed(cfg, run, t0, fe, queues["ticks"], sprite, keep, saved)
            feeds[name] = {"t0": t0, "rows": rows}
            if ctl is not None:
                controls[name] = ctl
            ev = done_events.setdefault(name, threading.Event())
            while not ev.wait(timeout=5):
                if failure:
                    raise RuntimeError(failure[0])
            print(f"FED {name}: {len(rows)} ticks", flush=True)
    except Exception:
        if failure:
            print("FAILURE", failure[0], flush=True)
        for p in procs:
            p.kill()
        fe.close()
        raise
    collector.join(timeout=120)
    for p in procs:
        p.join(timeout=60)
    fe.close()
    return collected, ready, feeds, controls, prepared, getattr(fe, "info", {})


def fe_metrics(rows, t0, plan):
    """front-end per-tick timing (accepted ticks): ms from tick available -> splats written / -> at the encoder queue"""
    ticks = [r for r in rows if "i" in r and r.get("accepted", True)]
    if not ticks or "gpu_done" not in ticks[0]:
        return None
    gpu = [1e3 * (r["gpu_done"] - r["decoded"]) for r in ticks]
    dec_wait = [1e3 * (r["decoded"] - r["start"]) for r in ticks]
    total = [1e3 * (r["written"] - r["avail"]) for r in ticks]
    to_enc = [1e3 * (r["put"] - r["avail"]) for r in ticks]
    late = [1e3 * (r["avail"] - (t0 + plan[r["i"]]["ready"])) for r in ticks]
    starts = [r["start"] for r in ticks]
    return {"gpu_ms": P.summarize(gpu), "decode_wait_ms": P.summarize(dec_wait),
            "tick_ready_to_splats_ms": P.summarize(total), "tick_ready_to_encoder_queue_ms": P.summarize(to_enc),
            "dispatch_late_ms": P.summarize(late),
            "tick_interval_ms": P.summarize(1e3 * np.diff(starts)) if len(starts) > 2 else None,
            "ring_used": {"max": max(r["ring_used"] for r in ticks), "last": ticks[-1]["ring_used"]},
            "ring_wait_ms_max": 1e3 * max(r["ring_wait"] for r in ticks),
            "buffer_wait_ms_max": 1e3 * max(r["buffer_wait"] for r in ticks),
            "encoder_queue": {"max": max(r["qsize"] for r in ticks), "last": ticks[-1]["qsize"]},
            "kept_splats_median": float(np.median([r["kept"] for r in ticks]))}


def run(a):
    cfg = make_cfg(a)
    a.root.mkdir(parents=True, exist_ok=True)
    print(f"EXPOSURES {json.dumps(cfg['exposure'])}", flush=True)
    saved = {}
    for s in cfg["scenes"]:
        from vace_aligned import real_inputs

        raw, rgb, cov, _, _ = real_inputs(E.CONTROL, s, E.WH, "native", camera_only=True)
        full = torch.load(E.CONTROL / "rgb" / f"{s}_s0.pt", map_location="cpu", weights_only=True)
        saved[s] = (rgb, full["alpha"].float().numpy())
        del full
    collected, ready, feeds, controls, prepared, fe_info = launch(
        cfg, lambda: FrontEnd(cfg, a.root / "frontend.log"), saved)
    timing = {"layout": [list(r) for r in cfg["layout"]] + [["frontend"]],
              "ranks": {str(k): v for k, v in ready.items()} | {"5": {"roles": ["frontend"], "gpu": fe_info.get("gpu")}},
              "frontend": fe_info, "tf32": a.tf32, "exposure": cfg["exposure"], "runs": {}}
    sprite = E.load_sprite()
    keep = E.sprite_keep(sprite)
    ctl_dir = a.root / "controls"
    ctl_dir.mkdir(parents=True, exist_ok=True)
    for spec in cfg["runs"]:
        name = spec["name"]
        if name not in collected:
            continue
        scene, n = spec["scene"], cfg["n"][spec["scene"]]
        per_rank = collected[name]
        f = feeds[name]
        plan = prepared[name]["plan"] if name in prepared else None
        capture = [p["ready"] for p in plan] if plan else cfg["capture"][scene]
        if len(capture) < n:
            capture = capture + cfg["capture"][scene][len(capture):]
        m = P.run_metrics(per_rank, capture, n)
        if plan:   # delays measured from the OLDEST of the six exposures each frame used
            oldest = [p["oldest"] for p in plan]
            mo = P.run_metrics(per_rank, oldest + cfg["capture"][scene][len(oldest):], n)
            m["from_oldest_exposure"] = {k: mo[k] for k in ("delay_oldest_s", "delay_newest_s", "first_picture_s")}
            m["plan_files"] = [p["files"] for p in plan]
            m["plan_exposure_spread_ms"] = P.summarize([1e3 * (p["newest"] - p["oldest"]) for p in plan])
            m["frontend_prepare_s"] = prepared[name]["seconds"]
        m |= {"capture": capture, "t0": f["t0"], "source": spec["source"], "scene": scene, "paced": spec["paced"], "count": spec["count"],
              "frontend": fe_metrics(f["rows"], f["t0"], plan) if plan else None,
              "feed": {"encoder_queue_max": max(r.get("qsize", 0) for r in f["rows"] if "i" in r)},
              "reserved_gib": {str(r): v["reserved_gib"] for r, v in per_rank.items()},
              "raw": {str(r): v["rows"] for r, v in per_rank.items()}, "feed_rows": f["rows"],
              "graph_check": {str(r): v["graph_check"] for r, v in per_rank.items() if v["graph_check"]}}
        done = [r["run_done"] for r in f["rows"] if "run_done" in r]
        if done:
            m["frontend_peak_gib"], m["frontend_reserved_gib"] = done[0]["peak_gib"], done[0]["reserved_gib"]
        if name in controls:
            rgb, alpha = controls[name]
            if spec["source"] == "fe_manifest":
                m["control_vs_saved"] = control_check(rgb, alpha, *saved[scene], np.asarray(cfg["selected"][scene]),
                                                      sprite, keep)
                print(f"CONTROL {name}: {json.dumps(m['control_vs_saved'])}", flush=True)
            from vace_aligned import real_coverage

            L.atomic_torch_save({"rgb": torch.from_numpy(rgb), "coverage": torch.from_numpy(real_coverage(alpha)),
                                 "source": spec["source"], "scene": scene}, ctl_dir / f"{name}.pt")
        timing["runs"][name] = m
        fm = m["frontend"]
        print(f"E2E {name}: {m['sustained_new_fps']:.2f} new fps; delay oldest p50 {m['delay_oldest_s']['p50']:.2f} "
              f"p95 {m['delay_oldest_s']['p95']:.2f} s; newest p50 {m['delay_newest_s']['p50']:.2f}; first picture "
              f"{m['first_picture_s']:.2f} s; queue {m['queue_depth']}; backlog {m['backlog_first_last_s']}"
              + (f"; front end gpu p50 {fm['gpu_ms']['p50']:.1f} p95 {fm['gpu_ms']['p95']:.1f} ms, ready->splats "
                 f"p50 {fm['tick_ready_to_splats_ms']['p50']:.1f} p95 {fm['tick_ready_to_splats_ms']['p95']:.1f} ms"
                 if fm else ""), flush=True)
    L.atomic_json(timing, a.root / "timing.json")
    print("E2E_RUN_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def panel_label(img, text, size=34):
    return S.label(img, text, size)


def readout_box(img, text, size=20):
    from PIL import ImageDraw
    from stage1_preview import font

    d = ImageDraw.Draw(img, "RGBA")
    f = font(size)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
    w, h = img.size
    bw, bh = (x1 - x0) + 20, (y1 - y0) + 14
    d.rectangle((w - bw - 10, h - bh - 10, w - 10, h - 10), fill=(0, 0, 0, 190))
    d.text((w - bw, h - bh - 3 - y0), text, fill=(140, 255, 160), font=f)
    return img


def front_image(path, wh):
    from PIL import Image

    w, h = wh
    with Image.open(path) as im:
        im = im.convert("RGB")
        scale = max(w / im.width, h / im.height)
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        x, y = (im.width - w) // 2, (im.height - h) // 2
        return im.crop((x, y, x + w, y + h))


def three(front, splats, model, title, info):
    from PIL import Image, ImageDraw
    from stage1_preview import font

    w, h = E.WH
    bar, gap = 36, 6
    out = Image.new("RGB", (3 * w + 2 * gap, h + bar), (0, 0, 0))
    ImageDraw.Draw(out).text((10, 6), title, fill=(235, 235, 235), font=font(20))
    out.paste(panel_label(front, "Front camera (real)"), (0, bar))
    out.paste(panel_label(Image.fromarray(splats), "3D splats (live)"), (w + gap, bar))
    out.paste(readout_box(panel_label(Image.fromarray(model), "Our model (live)"), info), (2 * (w + gap), bar))
    return out


def report(a):
    from realook_composite import paste

    root = a.root
    timing = json.loads((root / "timing.json").read_text())
    out = root / "videos"
    out.mkdir(parents=True, exist_ok=True)
    sprite = E.load_sprite()
    keep = E.sprite_keep(sprite)
    dataroot = Path("data/nuscenes_full")
    checks, looks = {}, {}
    for scene in a.scenes:
        d = S.drive(scene, sprite)
        selected, n = d["selected"], d["n"]
        ref = torch.load(str(PIPE_FRAMES).format(scene=scene), map_location="cpu", weights_only=True)
        ref_rgb = ref["rgb"].numpy()
        frames = {}
        for src in SOURCES:
            name = f"{src}_{scene}"
            p = root / "frames" / f"{name}.pt"
            if not p.exists():
                continue
            got = torch.load(p, map_location="cpu", weights_only=True)
            frames[src] = got["rgb"].numpy()
            if src == "saved":
                checks[name + "_vs_pipeline_1800"] = P.gate(got, ref)
            q = S.video_metrics(frames[src], selected, ref_rgb)
            looks[name] = q
        looks[f"pipeline_1800_{scene}"] = S.video_metrics(ref_rgb, selected)
        if "saved" in frames:
            saved_got = torch.load(root / "frames" / f"saved_{scene}.pt", map_location="cpu", weights_only=True)
            for tag, path in (("same_job_repeat", root / "frames" / f"saved2_{scene}.pt"),
                              ("previous_job", Path(a.previous) / "frames" / f"saved_{scene}.pt" if a.previous else None)):
                if path is not None and path.exists():
                    checks[f"saved_{scene}_vs_{tag}"] = P.gate(torch.load(path, map_location="cpu", weights_only=True),
                                                               saved_got)
        for src in ("fe_latest", "fe_manifest"):
            name = f"{src}_{scene}"
            if src not in frames or name not in timing["runs"]:
                continue
            m = timing["runs"][name]
            ctl = torch.load(root / "controls" / f"{name}.pt", map_location="cpu", weights_only=True)
            crgb, ccov = ctl["rgb"].numpy(), ctl["coverage"].numpy()
            per = {x["k"]: x for x in m["per_window"]}
            capture, plan_files, fps = m["capture"], m["plan_files"], m["sustained_new_fps"]

            def info(i):
                """frame i: when its window reached the screen - when its six camera images existed"""
                k = 0 if i < FRAMES else min((i - FRAMES) // STRIDE + 1, max(per))
                return f"camera->screen {per[k]['ready_s'] - capture[min(i, len(capture) - 1)]:.1f} s | {fps:.1f} new fps"

            def panel(i, j):
                front = front_image(dataroot / plan_files[j][CAM_FRONT], E.WH)
                sp = paste(crgb[j], sprite)
                sp = np.where((ccov[j] | keep)[..., None], sp, 0).astype(np.uint8)
                title = (f"{scene}  832x480  t{i:03d}  live end to end: 6 camera JPEGs at 10 Hz -> splats (1 A6000) -> "
                         f"model (5 A6000)  [{'newest exposure per camera at the tick' if src == 'fe_latest' else 'manifest JPEGs'}]")
                return three(front, sp, frames[src][j], title, info(j))

            L.write_mp4((panel(i, j) for i, j in L.held_indices(selected)), out / f"{scene}_{src}_3panel.mp4", fps=FPS)
            for q_ in (0.25, 0.5, 0.75):
                i = min(FRAMES + STRIDE * max(0, round((q_ * n - FRAMES) / STRIDE)), n - 1)
                if selected[i]:
                    panel(i, i).save(out / f"{scene}_{src}_t{i:03d}.jpg", quality=92)
            dd = frames[src][selected].astype(np.float32) - frames["saved"][selected].astype(np.float32) \
                if "saved" in frames else None
            if dd is not None:
                mse = float((dd ** 2).mean())
                looks[name]["vs_saved_controls_run"] = {"mae": float(np.abs(dd).mean()),
                                                        "psnr_db": float(10 * np.log10(255 ** 2 / mse)) if mse else None}
    timing |= {"exactness": checks, "quality": looks}
    L.atomic_json(timing, root / "timing.json")
    write_summary(root, timing)
    print("E2E_REPORT_DONE", flush=True)


def fmt(v, f="{:.0f}"):
    return "-" if v is None else f.format(v)


def write_summary(root, timing):
    lines = ["# Live end to end", "", f"Layout {timing['layout']}; GPUs {json.dumps(timing['ranks'])}; TF32 {timing['tf32']}",
             "", "## Exactness", ""]
    lines += [f"- {k}: {json.dumps(v)}" for k, v in timing.get("exactness", {}).items()]
    lines += ["", "## Controls (front end, manifest JPEGs) vs saved", ""]
    for name, m in timing["runs"].items():
        if "control_vs_saved" in m:
            lines.append(f"- {name}: {json.dumps(m['control_vs_saved'])}")
    lines += ["", "## Runs", "", "| run | new fps | advance p50/p95 ms | first picture s | delay oldest p50/p95 s | newest "
              "p50/p95 s | trend s | backlog first/last s | pipeline queue (max,last) | FE gpu p50/p95 ms | FE ready->splats "
              "p50/p95 | ready->encoder queue p50/p95 | FE ring max | encoder queue max | from oldest exposure: oldest p50/p95 "
              "| peak GiB per rank | FE peak GiB |", "|" + "---|" * 17]
    for name, m in timing["runs"].items():
        iv, fe, bl = m["advance_interval_ms"], m.get("frontend"), m["backlog_first_last_s"]
        qd = {k: (v["max"], v["last"]) for k, v in m["queue_depth"].items()}
        fo = m.get("from_oldest_exposure", {}).get("delay_oldest_s")
        lines.append(
            f"| {name} | {m['sustained_new_fps']:.2f} | {fmt(iv and iv['p50'])} / {fmt(iv and iv['p95'])} | "
            f"{m['first_picture_s']:.2f} | {m['delay_oldest_s']['p50']:.2f} / {m['delay_oldest_s']['p95']:.2f} | "
            f"{m['delay_newest_s']['p50']:.2f} / {m['delay_newest_s']['p95']:.2f} | {fmt(m['delay_trend_s'], '{:.2f}')} | "
            f"{fmt(bl[0], '{:.2f}')} / {fmt(bl[1], '{:.2f}')} | {qd} | "
            + (f"{fe['gpu_ms']['p50']:.1f} / {fe['gpu_ms']['p95']:.1f} | {fe['tick_ready_to_splats_ms']['p50']:.1f} / "
               f"{fe['tick_ready_to_splats_ms']['p95']:.1f} | {fe['tick_ready_to_encoder_queue_ms']['p50']:.1f} / "
               f"{fe['tick_ready_to_encoder_queue_ms']['p95']:.1f} | {fe['ring_used']['max']} | "
               f"{fe['encoder_queue']['max']} | " if fe else "- | - | - | - | " + f"{m['feed']['encoder_queue_max']} | ")
            + (f"{fo['p50']:.2f} / {fo['p95']:.2f} | " if fo else "- | ")
            + f"{json.dumps({k: round(v, 1) for k, v in m['peak_gib'].items()})} | {fmt(m.get('frontend_peak_gib'), '{:.2f}')} |")
    lines += ["", "## Stage compute p50/p95 ms", ""]
    for name, m in timing["runs"].items():
        lines.append(f"- {name}: " + "; ".join(f"{r} {v['p50']:.0f}/{v['p95']:.0f}" for r, v in m["stage_ms"].items() if v))
    lines += ["", "## Look", "", "| video | MAE vs pipeline 18:00 | PSNR | flicker | seam/other | sharpness | vs saved-controls run |",
              "|---|---|---|---|---|---|---|"]
    for name, q in timing.get("quality", {}).items():
        vs = q.get("vs_saved_controls_run")
        lines.append(f"| {name} | {fmt(q.get('mae_vs_offline'), '{:.2f}')} | {fmt(q.get('psnr_vs_offline_db'), '{:.1f}')} | "
                     f"{q['flicker']:.2f} | {fmt(q['seam_over_other'], '{:.2f}')} | {q['sharpness']:.2f} | "
                     f"{P.vs_text(vs) if vs else '-'} |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def check_inputs(a):
    """CPU: the live assembly (per-tick ego_frame + window stacking as E2EStage.run_enc) == live_stream.drive windows
    (what the 18:00 pipeline encoded), every window, both drives"""
    from vace_aligned import real_inputs

    sprite = E.load_sprite()
    keep = E.sprite_keep(sprite)
    out = {}
    for s in a.scenes:
        d = S.drive(s, sprite)
        _, rgb, _, _, _ = real_inputs(E.CONTROL, s, E.WH, "native", camera_only=True)
        alpha = torch.load(E.CONTROL / "rgb" / f"{s}_s0.pt", map_location="cpu", weights_only=True)["alpha"].float().numpy()
        n = d["n"]
        frames = [ego_frame(rgb[i], alpha[i], sprite, keep) for i in range(n)]
        bad = []
        for k, (wr, wc) in enumerate(d["windows"]):
            idx = [min(j, n - 1) for j in range(STRIDE * k, STRIDE * k + FRAMES)]
            r = np.stack([frames[j][0] for j in idx])
            c = np.stack([frames[j][1] for j in idx])
            if not (np.array_equal(r, wr) and np.array_equal(c, wc)):
                bad.append(k)
        out[s] = {"windows": len(d["windows"]), "unequal": bad}
        print(f"CHECK_INPUTS {s}: {len(d['windows'])} windows, unequal {bad}", flush=True)
    L.atomic_json(out, a.root / "check_inputs.json")


# ------------------------------------------------------------------------------------------------------------ self-test
def self_test(a):
    """CPU, tiny models, 5 stage processes + a stand-in front end: the live path (per-tick controls -> window assembly
    -> pipeline) == live_stream.stream_drive replay on the same controls, for the saved source and the front-end event
    path, two runs in a row; the metrics compute."""
    torch.set_num_threads(1)
    L.DEVICE = "cpu"
    windows, noise, selected = P.tiny_inputs()
    n, h, w = len(selected), 32, 48
    rng = np.random.default_rng(0)   # P.tiny_inputs' draws: the per-frame controls behind its windows
    rgb = (rng.random((n, h, w, 3)) * 255).astype(np.uint8)
    cov = rng.random((n, h, w)) > 0.3
    assert all(np.array_equal(r, x) and np.array_equal(c, y) for (r, c), (x, y) in zip(windows, E.joined_inputs(rgb, cov)))
    alpha = cov.astype(np.float32) * 0.5
    fwd = S.Forward.__new__(S.Forward)
    fwd.model, fwd.text, fwd.graph_on, fwd.merged = P.Tiny(), torch.zeros(1, 1, 4096), False, False
    fwd.scales = torch.full((2,), float(E.SCALE))
    fwd.tt = {int(t): torch.tensor([int(t)]) for t in L.CAUSVID_TIMESTEPS}
    vae = P.tiny_vae()
    enc = S.Encoder(vae)
    enc.cache_react = True
    ref, _, ref_lat = S.stream_drive(fwd, enc, S.WanStreamDecoder(vae), windows, noise, 0, "replay")
    ser = {"all_frames": torch.from_numpy(np.stack(ref)), "latents": [z.cpu() for z in ref_lat]}
    root = a.root / "selftest"
    runs = [dict(name="warm", arm="exact", source="saved", scene="tiny", count=3, paced=False, save=False),
            dict(name="saved_tiny", arm="exact", source="saved", scene="tiny", count=len(windows), paced=True,
                 save=True),
            dict(name="fe_manifest_tiny", arm="exact", source="fe_manifest", scene="tiny", count=len(windows),
                 paced=True, save=True)]
    cfg = dict(root=str(root), scenes=["tiny"], runs=runs, n={"tiny": n}, selected={"tiny": selected.tolist()},
               layout=P.LAYOUTS[5], devices=[], selftest=True, capture={"tiny": [i / 50 for i in range(n)]},
               ticks={"tiny": list(range(n))})
    collected, _, feeds, controls, prepared, _ = launch(cfg, lambda: CpuFrontEnd((rgb, alpha)),
                                                        {"tiny": (rgb, alpha)})
    for name in ("saved_tiny", "fe_manifest_tiny"):
        got = torch.load(root / "frames" / f"{name}.pt", weights_only=True)
        g = P.gate(got, ser)
        assert g["pass"], (name, g)
        capture = [p["ready"] for p in prepared[name]["plan"]] if name in prepared else cfg["capture"]["tiny"]
        m = P.run_metrics(collected[name], capture, n)
        fm = fe_metrics(feeds[name]["rows"], feeds[name]["t0"], prepared[name]["plan"]) if name in prepared else None
        print(f"SELFTEST {name}: latents + frames == serial replay; {m['sustained_new_fps']:.1f} new fps, queue "
              f"{m['queue_depth']}, delay {m['delay_oldest_s']['p50']:.2f} s, fe {fm and fm['ring_used']}", flush=True)
    c = control_check(*controls["fe_manifest_tiny"], rgb, alpha, selected, None, None)
    assert c["rgb_max_u8"] == 0 and c["coverage_flips_max"] == 0 and c["frames_identical"] == c["frames"], c
    print("SELFTEST_OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("run", "report", "self-test", "check-inputs"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--scenes", type=S.csv(None), default=list(S.SCENES))
    parser.add_argument("--sources", type=S.csv(SOURCES), default=list(SOURCES))
    parser.add_argument("--fe-python", default=FE_PY)
    parser.add_argument("--tf32", choices=("on", "off"), default="on")
    parser.add_argument("--decode-threads", type=int, default=4)
    parser.add_argument("--previous", default=None, help="an earlier run root: compare its saved-control frames")
    a = parser.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    {"run": run, "report": report, "self-test": self_test, "check-inputs": check_inputs}[a.stage](a)


if __name__ == "__main__":
    main()
