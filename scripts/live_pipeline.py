"""Live step pipeline: the streaming CausVid renderer (scripts/live_stream.py, REPLAY variant) with one GPU per stage,
fed by a camera replayed at 10 Hz. Frame-exact with the single-GPU replay render.

Why it is exact: in replay, window k's step s needs from window k-1 only its step-s INPUT at slots 3:5 (which becomes
window k's slots 1:3). Everything else window k-1 hands over (its final x0, its re-noise draws) lands only in slots 1:3,
which the next step overwrites and the last step throws away. So step s of window k can run as soon as step s of window
k-1 has started, on another GPU: a conveyor belt with one model pass per GPU per advance.

Stages (one process per GPU; one role per process, or enc + dec sharing GPU 0 as two threads in the 4-GPU layout):
  enc   waits for the camera (frame 8k+16 of window k at t0 + (8k+16)/10 s), encodes the 17-frame VACE context
  d0    step 1 (t=1000) on fresh noise, slots 1:3 = window k-1's step-1 input slots 3:5
  d1    step 2 (t=757), same rule      d2  step 3 (t=522) -> final x0 (all 5 slots for window 0, else slots 3:5)
  dec   streaming Wan decode (or tiny decoder), one latent at a time with the causal cache kept -> frames on screen
Every message carries (drive, window k). The camera clock: frame i exists once the LAST of its 6 camera exposures
is taken (nuScenes file timestamps in data/temporal_manifest.json; up to ~50 ms after the nominal 10 Hz tick), so window k
starts at the exposure of frame 8k+16 and delays are measured from exposures.
Gates (report): every emitted latent and every uint8 frame of the pipeline == the SERIAL replay reference
(live_stream.stream_drive, one GPU, same levers, same decoder) on both drives, startup and drive reset included; the
unpaced capacity run's advance interval p95 <= 800 ms; the paced runs' backlog does not grow.
Hand-over: bounded shared-memory queues (CPU tensors, ~7 MB per hop, a few ms); works on one node across A6000s or
across MIG slices. Levers per arm (live_stream.LEVERS names): exact = zr only (eager, the single-GPU render's path);
fast = zr + graphs + cdit + cvae + merge (no cudnn autotune: its timing-based kernel choice
could differ between processes and break bit-equality); fast_tae = fast with the tiny decoder (labelled); lownoise = fast + the
frozen slots enter the LAST step at sigma 0.5 from window k-1's final x0 (labelled, output-changing, seam test).

  python scripts/live_pipeline.py serial|run|report|self-test [--root ROOT] [--gpus 4|5] [--arms a,b] [--scenes a,b]
(slurm/realook_pipeline.sh)
"""
import argparse
import json
import os
from pathlib import Path
import signal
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

import live_stream as S  # noqa: E402

E, L = S.E, S.L
RUN = Path("runs/realook")
DEFAULT_ROOT = RUN / "live_stream/pipeline"
SINGLE_GPU_REPLAY = RUN / "live_stream/a6000/frames/replay_{scene}.pt"   # the eager single-GPU render (bonus check)
MANIFEST = Path("data/temporal_manifest.json")
OFFLINE = RUN / "live_stream/a6000/frames/offline_{scene}.pt"
FPS, STRIDE, FRAMES = 10, E.STRIDE, E.FRAMES
LOW_SIGMA = 0.5
WARM_WINDOWS = 3
FAST = S.lever(zr=True, graphs=True, cdit=True, cvae=True, merge=True)
ARMS = {   # order matters: merge is irreversible, so the exact arm runs first
    "exact": dict(spec=S.lever(zr=True), low=None, label="eager (the single-GPU render's path)"),
    "fast": dict(spec=FAST, low=None, label="fast levers, Wan decoder"),
    "fast_tae": dict(spec=FAST | {"dec": "tae"}, low=None, label="fast levers, TINY decoder"),
    "lownoise": dict(spec=FAST, low=LOW_SIGMA, label=f"fast + frozen frames at sigma {LOW_SIGMA} in step 3"),
}
SERIAL_ARMS = ("exact", "fast", "fast_tae")   # gated; lownoise is a labelled look experiment
LAYOUTS = {5: [("enc",), ("d0",), ("d1",), ("d2",), ("dec",)], 4: [("enc", "dec"), ("d0",), ("d1",), ("d2",)]}
QUEUE_MAX = 6
GET_TIMEOUT = 600


def pack(t):
    """tensor -> plain numpy payload (bf16 bits as int16): lossless, and no torch fd/socket sharing between processes"""
    t = t.detach().contiguous().cpu()
    return ("bf16", t.view(torch.int16).numpy()) if t.dtype == torch.bfloat16 else ("raw", t.numpy())


def unpack(payload):
    kind, arr = payload
    t = torch.from_numpy(arr)
    return t.view(torch.bfloat16) if kind == "bf16" else t


def now():
    return time.monotonic()   # CLOCK_MONOTONIC: one clock for every process on the node


# ------------------------------------------------------------------------------------------------------------ setup
class Tiny(torch.nn.Module):
    """self-test stand-in for the VACE transformer (live_stream.self_test's)"""
    config = argparse.Namespace(vace_layers=[0, 1], text_dim=4096)

    def forward(self, hidden_states, timestep, encoder_hidden_states, control_hidden_states,
                control_hidden_states_scale, return_dict):
        mixed = hidden_states.mean(2, keepdim=True)
        return (hidden_states * 0.3 + mixed * 0.2 + control_hidden_states[:, :16] * 0.1 - 0.05,)


def tiny_vae():
    from diffusers import AutoencoderKLWan

    torch.manual_seed(0)
    return AutoencoderKLWan(base_dim=8, z_dim=16).eval()


def tiny_inputs(n=41, h=32, w=48):
    rng = np.random.default_rng(0)
    rgb = (rng.random((n, h, w, 3)) * 255).astype(np.uint8)
    cov = rng.random((n, h, w)) > 0.3
    noise = torch.randn(1, 16, 5, h // 8, w // 8, generator=torch.Generator().manual_seed(4))
    return E.joined_inputs(rgb, cov), noise, np.ones(n, bool)


def load_stage(roles, device, cfg):
    """the models this process needs: vae (enc/dec), DiT (d*), the noise, the drives' windows (enc)"""
    out = {}
    if cfg["selftest"]:
        windows, noise, _ = tiny_inputs()
        out |= dict(noise=noise, dtype=torch.float32, windows={s: windows for s in cfg["scenes"]})
        if {"enc", "dec"} & set(roles):
            out["vae"] = tiny_vae()
        if any(r.startswith("d") for r in roles):
            out |= dict(model=Tiny(), text=torch.zeros(1, 1, 4096))
        return out
    import train_vace_sim

    dtype = torch.bfloat16
    noises, _ = E.load_noises()
    out |= dict(noise=noises[0], dtype=dtype)
    if {"enc", "dec"} & set(roles):
        out["vae"] = train_vace_sim.load_codec(device, dtype, disable_mmap=True)
    if "enc" in roles:
        sprite = E.load_sprite()
        out["windows"] = {s: S.drive(s, sprite)["windows"] for s in cfg["scenes"]}
    if any(r.startswith("d") for r in roles):
        ck = E.CHECKPOINTS["warm3e5-03000"]
        model, _ = L.load_vace_with_lora(device, dtype, path=ck["path"], size=ck["size"], step=ck["step"])
        state, _ = L.load_causvid(L.causvid_path(), cfg["root"])
        converted = L.convert_wan_state(state)
        L.check_swap_names(L.base_parameters(model), converted)
        before = L.vace_fingerprint(model)
        L.swap_backbone(model, converted)
        del state, converted
        if L.vace_fingerprint(model) != before:
            raise RuntimeError("the backbone swap changed the VACE branch")
        out |= dict(model=model, text=torch.zeros((1, 1, model.config.text_dim), dtype=dtype, device=device))
    return out


# ------------------------------------------------------------------------------------------------------------ stages
class Stage:
    def __init__(s, cfg, rank, roles, device, queues, res):
        s.cfg, s.rank, s.roles, s.device, s.q, s.res = cfg, rank, roles, device, queues, res
        s.m = load_stage(roles, device, cfg)
        s.gpu = L.gpu_label(device) if L.on_gpu() else "cpu"
        s.vae = s.m.get("vae")
        s.encoder = S.Encoder(s.vae) if "enc" in roles else None
        s.wan_dec = S.WanStreamDecoder(s.vae) if "dec" in roles else None
        s.tae_dec = None
        s.fwd = S.Forward(s.m["model"], s.m["text"], E.SCALE) if "model" in s.m else None
        if s.vae is not None:
            s.plain_vae = (s.vae.encoder._call_impl, s.vae.decoder._call_impl)
            s.compiled_vae = None

    def configure(s, arm):
        spec = ARMS[arm]["spec"]
        if L.on_gpu():
            torch.backends.cudnn.benchmark = spec["bench"]
        if s.encoder is not None:
            s.encoder.cache_react, s.encoder.react = spec["zr"], None
        if s.vae is not None:
            if spec["cvae"] and L.on_gpu():   # the CPU self-test runs the maths without compiling
                if s.compiled_vae is None:
                    s.compiled_vae = tuple(torch.compile(f, dynamic=False) for f in s.plain_vae)
                s.vae.encoder._compiled_call_impl, s.vae.decoder._compiled_call_impl = s.compiled_vae
            else:
                s.vae.encoder._compiled_call_impl = s.vae.decoder._compiled_call_impl = None
        if s.fwd is not None:
            if L.on_gpu():
                s.fwd.configure(spec)
            elif spec["merge"]:
                s.fwd.set_merge()
        s.decoder = None
        if "dec" in s.roles:
            if spec["dec"] == "tae":
                if s.tae_dec is None:
                    s.tae_dec = S.TaeStreamDecoder(s.device)
                s.decoder = s.tae_dec
            else:
                s.decoder = s.wan_dec

    # ---- roles: each returns its per-window records
    def run_enc(s, run, t0):
        rows = []
        scene, n = run["scene"], s.cfg["n"][run["scene"]]
        windows = s.m["windows"][scene][:run["count"]]
        capture = s.cfg["capture"][scene]
        for k, (rgb, cov) in enumerate(windows):
            # window k can start once the last exposure of its last real frame exists
            arrive = t0 + capture[min(STRIDE * k + FRAMES - 1, n - 1)] if run["paced"] else now()
            while now() < arrive:
                time.sleep(min(0.002, max(arrive - now(), 0)))
            start = now()
            ctx = s.encoder(rgb, cov)
            L.sync()
            end = now()
            ctx = pack(ctx)
            for name in ("ctx0", "ctx1", "ctx2"):
                s.q[name].put((scene, k, ctx))
            rows.append(dict(k=k, arrive=arrive, start=start, end=end, put=now()))
        return rows

    def run_d(s, step, run, t0):
        sched = list(L.CAUSVID_TIMESTEPS)
        t, sigma = sched[step], L.causvid_sigma(sched[step])
        nxt = L.causvid_sigma(sched[step + 1]) if step + 1 < len(sched) else None
        dtype = s.m["dtype"]
        noises = [S.window_noise(s.m["noise"], 0, k, s.device, dtype) for k in range(run["count"])]
        low = ARMS[run["arm"]]["low"]
        rows, prev_in, prev_final = [], None, None
        for k in range(run["count"]):
            w0 = now()
            sc, kc, ctx = s.q[f"ctx{step}"].get(timeout=GET_TIMEOUT)
            if step == 0:
                x = noises[k][0].clone()
            else:
                sx, kx, x = s.q[f"x{step}"].get(timeout=GET_TIMEOUT)
                assert (sx, kx) == (run["scene"], k), (sx, kx, run["scene"], k)
                x = unpack(x).to(s.device)
            assert (sc, kc) == (run["scene"], k), (sc, kc, run["scene"], k)
            ctx = unpack(ctx).to(s.device)
            L.sync()
            start = now()
            if k:
                x[:, :, 1:3] = prev_in
                if low is not None and nxt is None:   # lownoise arm: frozen frames at sigma `low` in the last step
                    x[:, :, 1:3] = ((1 - low) * prev_final.float() + low * noises[k][1][-1][:, :, 1:3].float()).to(x.dtype)
            prev_in = x[:, :, 3:5].clone()
            v = s.fwd(x, t, ctx)
            x0 = (x.double() - sigma * v.double()).to(v.dtype)
            if nxt is not None:
                e = noises[k][1][step]
                out = ((1 - nxt) * x0.float() + nxt * e.float()).to(e.dtype)
                name = f"x{step + 1}"
            else:
                prev_final = x0[:, :, 3:5].clone()
                out = x0 if k == 0 else x0[:, :, 3:5]
                name = "dec"
            L.sync()
            end = now()
            s.q[name].put((run["scene"], k, pack(out)))
            rows.append(dict(k=k, wait=w0, start=start, end=end, put=now()))
        return rows

    def run_dec(s, run, t0):
        rows, frames, latents = [], [], []
        s.decoder.reset()   # a new drive: fresh causal cache and first-chunk counter
        for k in range(run["count"]):
            w0 = now()
            sz, kz, zc = s.q["dec"].get(timeout=GET_TIMEOUT)
            assert (sz, kz) == (run["scene"], k), (sz, kz, run["scene"], k)
            zc = unpack(zc)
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
            path = Path(s.cfg["root"]) / "frames" / f"{run['arm']}_{run['scene']}.pt"
            n, selected = s.cfg["n"][run["scene"]], np.asarray(s.cfg["selected"][run["scene"]], bool)
            S.save_frames(path, frames, n, selected, {"arm": run["arm"], "scene": run["scene"], "pipeline": True,
                                                      "layout": s.cfg["layout"]},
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
        signal.signal(signal.SIGUSR1, L.request_stop)
        roles = tuple(cfg["layout"][rank])
        stage = Stage(cfg, rank, roles, device, queues, results)
        results.put(("ready", rank, roles, stage.gpu))
        for run in cfg["runs"]:
            stage.configure(run["arm"])
            if L.on_gpu():
                torch.cuda.reset_peak_memory_stats(device)
            barrier.wait()
            if rank == 0:
                t0_box.value = now() + 0.3
            barrier.wait()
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
            results.put(("run", rank, run["name"], {"roles": roles, "t0": t0, "rows": out, "peak_gib": peak,
                                                    "graph_check": dict(stage.fwd.graph_check) if stage.fwd else {}}))
        results.put(("done", rank, None, None))
    except Exception:  # noqa: BLE001
        results.put(("error", rank, traceback.format_exc(), None))
        raise


def launch(cfg):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    names = ("ctx0", "ctx1", "ctx2", "x1", "x2", "dec")
    queues = {name: ctx.Queue(maxsize=QUEUE_MAX) for name in names}
    barrier, t0_box, results = ctx.Barrier(len(cfg["layout"])), ctx.Value("d", 0.0), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(r, cfg, queues, barrier, t0_box, results), daemon=True)
             for r in range(len(cfg["layout"]))]
    for p in procs:
        p.start()
    collected, ready, done = {}, {}, 0
    while done < len(procs):
        try:
            kind, rank, a, b = results.get(timeout=30)
        except Exception:  # noqa: BLE001  (queue.Empty: check the processes are alive)
            dead = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
            if dead:
                for p in procs:
                    p.kill()
                raise RuntimeError(f"a stage process died (exit codes {dead})")
            continue
        if kind == "ready":
            ready[rank] = {"roles": a, "gpu": b}
            print(f"READY rank {rank} {a} on {b}", flush=True)
        elif kind == "run":
            collected.setdefault(a, {})[rank] = b
            if len(collected[a]) == len(procs):
                print(f"RUN_DONE {a}", flush=True)
        elif kind == "error":
            print(f"ERROR rank {rank}:\n{a}", flush=True)
            for p in procs:
                p.kill()
            raise RuntimeError(f"rank {rank} failed")
        else:
            done += 1
    for p in procs:
        p.join(timeout=60)
    return collected, ready


# ------------------------------------------------------------------------------------------------------------ metrics
def summarize(vals):
    vals = np.asarray(vals, float)
    return {"p50": float(np.percentile(vals, 50)), "p95": float(np.percentile(vals, 95)), "max": float(vals.max()),
            "n": int(len(vals))} if len(vals) else None


def run_metrics(per_rank, capture, n):
    """capture[i]: seconds after nominal tick 0 when frame i's last camera exposure exists"""
    rows = {}
    for r in per_rank.values():
        rows.update(r["rows"])
    enc, dec = rows["enc"], rows["dec"]
    t0 = next(iter(per_rank.values()))["t0"]
    out = {"stage_ms": {}}
    for role, rr in rows.items():
        steady = [x for x in rr if x["k"] >= 1]
        out["stage_ms"][role] = summarize([1e3 * (x["end"] - x["start"]) for x in steady])
        # cycle = time between this stage's consecutive hand-overs (compute + waiting + data movement)
        ends = [x.get("put", x.get("ready")) for x in rr]
        out.setdefault("cycle_ms", {})[role] = summarize(1e3 * np.diff(ends[1:])) if len(ends) > 2 else None
    order = [("enc", "d0"), ("d0", "d1"), ("d1", "d2"), ("d2", "dec")]
    depth = {}
    for up, down in order:   # windows handed to a stage but not yet started by it, sampled at every hand-over
        puts = [x["put"] for x in rows[up]]
        starts = [x["start"] for x in rows[down]]
        depth[down] = [sum(1 for p in puts if p <= t) - sum(1 for q in starts if q <= t) for t in puts]
    out["queue_depth"] = {k: {"max": max(v), "last": v[-1]} for k, v in depth.items()}
    out["camera_backlog_s"] = summarize([x["start"] - x["arrive"] for x in enc])
    out["backlog_first_last_s"] = [enc[1]["start"] - enc[1]["arrive"] if len(enc) > 1 else None,
                                   enc[-1]["start"] - enc[-1]["arrive"]]
    old, new, per = [], [], []
    for x in dec:
        k = x["k"]
        first = 0 if k == 0 else STRIDE * k + 9
        last = min(STRIDE * k + FRAMES - 1, n - 1)
        o, w = x["ready"] - (t0 + capture[first]), x["ready"] - (t0 + capture[last])
        per.append({"k": k, "ready_s": x["ready"] - t0, "oldest_delay_s": o, "newest_delay_s": w})
        if k:
            old.append(o)
            new.append(w)
    out["delay_oldest_s"], out["delay_newest_s"] = summarize(old), summarize(new)
    ready = [x["ready"] for x in dec]
    out["first_picture_s"] = ready[0] - t0                      # camera start -> first frames on screen
    out["first_window_input_s"] = capture[min(FRAMES - 1, n - 1)]
    out["sustained_new_fps"] = STRIDE * (len(ready) - 1) / (ready[-1] - ready[0]) if len(ready) > 1 else None
    out["advance_interval_ms"] = summarize(1e3 * np.diff(ready[1:])) if len(ready) > 2 else None
    out["delay_trend_s"] = (old[-1] - old[0]) if len(old) > 1 else None
    out["peak_gib"] = {str(r): v["peak_gib"] for r, v in per_rank.items()}
    out["per_window"] = per
    return out


# ------------------------------------------------------------------------------------------------------------ run
def exposure_times(scene, ticks):
    """-> (capture seconds per frame, offsets of the last exposure after each nominal tick in ms, source)"""
    def stamp(name):
        return int(Path(name).stem.rsplit("__", 1)[1])

    try:
        rows = {r["tick"]: r for r in json.loads(MANIFEST.read_text())[scene]}
        t_first = rows[ticks[0]]["t_us"]
        last = [max(stamp(f) for f in rows[t]["files"]) for t in ticks]
        capture = [(e - t_first) / 1e6 for e in last]
        offsets = [(e - rows[t]["t_us"]) / 1e3 for e, t in zip(last, ticks)]
        return capture, offsets, "nuScenes exposure timestamps (last of the 6 cameras)"
    except (OSError, KeyError, ValueError, IndexError) as exc:
        print(f"EXPOSURES unavailable for {scene} ({type(exc).__name__}: {exc}); using nominal 10 Hz ticks", flush=True)
        return [i / FPS for i in range(len(ticks))], [0.0] * len(ticks), "nominal ticks"


def make_cfg(a, selftest=False, check_devices=True):
    if selftest:
        windows, _, selected = tiny_inputs()
        scenes = ["tiny"]
        counts, n, sel = {"tiny": len(windows)}, {"tiny": len(selected)}, {"tiny": selected.tolist()}
        capture = {"tiny": [i / a.fps for i in range(len(selected))]}
        exposure = {}
    else:
        scenes = list(a.scenes)
        sprite = E.load_sprite()
        counts, n, sel, capture, exposure = {}, {}, {}, {}, {}
        for s in scenes:
            d = S.drive(s, sprite)
            counts[s], n[s], sel[s] = len(d["windows"]), d["n"], d["selected"].tolist()
            cap, off, src = exposure_times(s, d["ticks"])
            capture[s] = [c * FPS / a.fps for c in cap]
            ends = [min(STRIDE * k + FRAMES - 1, d["n"] - 1) for k in range(counts[s])]
            exposure[s] = {"source": src, "window_endpoints": len(ends),
                           "endpoints_late_ms_gt0": int(sum(off[e] > 0 for e in ends)),
                           "endpoint_offset_ms_max": float(max(off[e] for e in ends)),
                           "all_offset_ms_max": float(max(off))}
    runs = []
    for arm in a.arms:
        runs.append(dict(name=f"warm_{arm}", arm=arm, scene=scenes[0], count=min(WARM_WINDOWS, counts[scenes[0]]),
                         paced=False, save=False))
        if not selftest:   # capacity: the camera never waits, the queues stay full -> the bottleneck's cycle
            runs.append(dict(name=f"cap_{arm}_{scenes[0]}", arm=arm, scene=scenes[0], count=counts[scenes[0]],
                             paced=False, save=False))
        for s in scenes:
            runs.append(dict(name=f"{arm}_{s}", arm=arm, scene=s, count=counts[s], paced=True, save=True))
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    layout = LAYOUTS[a.gpus]
    if check_devices and not selftest and len(devices) < len(layout):
        raise SystemExit(f"need {len(layout)} visible GPUs, got {devices}")
    return dict(root=str(a.root), scenes=scenes, runs=runs, n=n, selected=sel, layout=layout, devices=devices,
                selftest=selftest, capture=capture, exposure=exposure)


def run(a):
    cfg = make_cfg(a)
    a.root.mkdir(parents=True, exist_ok=True)
    print(f"EXPOSURES {json.dumps(cfg['exposure'])}", flush=True)
    collected, ready = launch(cfg)
    timing_path = a.root / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    timing |= {"layout": [list(r) for r in cfg["layout"]], "ranks": {str(k): v for k, v in ready.items()},
               "fps": a.fps, "exposure": cfg["exposure"]}
    timing.setdefault("runs", {})
    for spec in cfg["runs"]:
        name = spec["name"]
        if name.startswith("warm_") or name not in collected:
            continue
        per_rank = collected[name]
        m = run_metrics(per_rank, cfg["capture"][spec["scene"]], cfg["n"][spec["scene"]])
        m |= {"paced": spec["paced"], "arm": spec["arm"], "scene": spec["scene"],
              "raw": {str(r): v["rows"] for r, v in per_rank.items()},
              "graph_check": {str(r): v["graph_check"] for r, v in per_rank.items() if v["graph_check"]}}
        timing["runs"][name] = m
        st, iv = m["stage_ms"], m["advance_interval_ms"]
        print(f"PIPE {name}: {m['sustained_new_fps']:.2f} new fps; advance interval p50 {iv['p50']:.0f} p95 {iv['p95']:.0f} ms;"
              f" delay oldest p50 {m['delay_oldest_s']['p50']:.2f} p95 {m['delay_oldest_s']['p95']:.2f} s; stages p50 "
              + " ".join(f"{r} {v['p50']:.0f}" for r, v in st.items() if v)
              + f" ms; queue {m['queue_depth']}; backlog first/last {m['backlog_first_last_s']}", flush=True)
    L.atomic_json(timing, timing_path)
    print("PIPELINE_DONE", flush=True)


def serial(a):
    """the SERIAL optimized-replay reference on one GPU: live_stream.stream_drive (variant replay) with each gated arm's
    levers and decoder; saves every emitted latent and frame + per-advance timing"""
    L.DEVICE = "cuda"
    device = torch.device("cuda:0")
    torch.set_num_threads(2)
    cfg = make_cfg(a, check_devices=False)
    m = load_stage(("enc", "d0", "dec"), device, cfg)
    fwd = S.Forward(m["model"], m["text"], E.SCALE)
    encoder, wan_dec, tae_dec = S.Encoder(m["vae"]), S.WanStreamDecoder(m["vae"]), None
    vae = m["vae"]
    plain, compiled = (vae.encoder._call_impl, vae.decoder._call_impl), None
    timing_path = a.root / "serial_timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    timing["gpu"] = L.gpu_label(device)
    for arm in [x for x in a.arms if x in SERIAL_ARMS]:
        spec = ARMS[arm]["spec"]
        torch.backends.cudnn.benchmark = spec["bench"]
        encoder.cache_react, encoder.react = spec["zr"], None
        if spec["cvae"]:
            compiled = compiled or tuple(torch.compile(f, dynamic=False) for f in plain)
            vae.encoder._compiled_call_impl, vae.decoder._compiled_call_impl = compiled
        else:
            vae.encoder._compiled_call_impl = vae.decoder._compiled_call_impl = None
        fwd.configure(spec)
        if spec["dec"] == "tae":
            tae_dec = tae_dec or S.TaeStreamDecoder(device)
        decoder = tae_dec if spec["dec"] == "tae" else wan_dec
        S.stream_drive(fwd, encoder, decoder, m["windows"][cfg["scenes"][0]], m["noise"], 0, "replay", limit=WARM_WINDOWS)
        for scene in cfg["scenes"]:
            shown, rows, latents = S.stream_drive(fwd, encoder, decoder, m["windows"][scene], m["noise"], 0, "replay")
            path = a.root / "serial" / f"{arm}_{scene}.pt"
            L.atomic_torch_save({"all_frames": torch.from_numpy(np.stack(shown)), "latents": [z.cpu() for z in latents],
                                 "arm": arm, "scene": scene}, path)
            timing[f"{arm}_{scene}"] = {"rows": rows} | S.timing_block(rows)
            t = timing[f"{arm}_{scene}"]
            print(f"SERIAL {arm} {scene}: advance p50 {t['total']['p50']:.0f} p95 {t['total']['p95']:.0f} ms (enc "
                  f"{t['encode']['p50']:.0f} denoise {t['denoise']['p50']:.0f} dec {t['decode']['p50']:.0f})", flush=True)
            L.atomic_json(timing, timing_path)
    print("SERIAL_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ report
def readout(m, capture):
    d = {x["k"]: x for x in m["per_window"]}
    fps = m["sustained_new_fps"]

    def text(i):
        k = 0 if i < FRAMES else min((i - FRAMES) // STRIDE + 1, max(d))
        delay = d[k]["ready_s"] - capture[min(i, len(capture) - 1)]
        return f"camera->screen {delay:.1f} s | {fps:.1f} new fps sustained"
    return text


def pair_live(left, right, title, right_label, info):
    from PIL import ImageDraw
    from stage1_preview import font

    img = S.pair(left, right, title, right_label)
    d = ImageDraw.Draw(img, "RGBA")
    w = left.shape[1]
    f = font(22)
    x0, y0, x1, y1 = d.textbbox((0, 0), info, font=f)
    top = 36 + 84
    d.rectangle((w + 16, top, w + 16 + (x1 - x0) + 20, top + (y1 - y0) + 14), fill=(0, 0, 0, 190))
    d.text((w + 26 - x0, top + 7 - y0), info, fill=(140, 255, 160), font=f)
    return img


def gate(pipe, ser):
    """every emitted latent and every uint8 frame equal"""
    lp, ls = pipe["latents"], ser["latents"]
    lat_eq = len(lp) == len(ls) and all(torch.equal(x, y) for x, y in zip(lp, ls))
    lat_max = max(float((x.float() - y.float()).abs().max()) for x, y in zip(lp, ls)) if len(lp) == len(ls) else None
    fp, fs = pipe["all_frames"].numpy(), ser["all_frames"].numpy()
    fr_eq = fp.shape == fs.shape and np.array_equal(fp, fs)
    fr_max = int(np.abs(fp.astype(int) - fs.astype(int)).max()) if fp.shape == fs.shape else None
    first_bad = next((k for k, (x, y) in enumerate(zip(lp, ls)) if not torch.equal(x, y)), None)
    return {"latents_equal": bool(lat_eq), "latent_max_abs": lat_max, "windows": len(lp), "first_unequal_window": first_bad,
            "frames_equal": bool(fr_eq), "frame_max_abs": fr_max, "frames": int(len(fp)), "pass": bool(lat_eq and fr_eq)}


def vs_text(vs):
    if not vs:
        return ""
    return f"{vs['mae']:.2f} / {vs['psnr_db']:.1f} dB" if vs["psnr_db"] else "identical"


def report(a):
    root = a.root
    timing_path = root / "timing.json"
    timing = json.loads(timing_path.read_text())
    serial_t = json.loads((root / "serial_timing.json").read_text()) if (root / "serial_timing.json").exists() else {}
    compare = root / "compare"
    compare.mkdir(parents=True, exist_ok=True)
    checks, looks = {}, {}
    sprite = E.load_sprite()
    for scene in a.scenes:
        d = S.drive(scene, sprite)
        capture, _, _ = exposure_times(scene, d["ticks"])
        off, selected = S.load_frames(Path(str(OFFLINE).format(scene=scene)))
        frames = {}
        for arm in ARMS:
            p = root / "frames" / f"{arm}_{scene}.pt"
            if not p.exists():
                continue
            pipe = torch.load(p, map_location="cpu", weights_only=True)
            frames[arm] = pipe["rgb"].numpy()
            sp = root / "serial" / f"{arm}_{scene}.pt"
            if sp.exists():
                checks[f"{arm}_{scene}"] = gate(pipe, torch.load(sp, map_location="cpu", weights_only=True))
        single = Path(str(SINGLE_GPU_REPLAY).format(scene=scene))
        if "exact" in frames and single.exists():
            ref, _ = S.load_frames(single)
            diff = np.abs(frames["exact"][selected].astype(int) - ref[selected].astype(int))
            checks[f"exact_{scene}_vs_earlier_single_gpu_render"] = {"identical": bool(diff.max() == 0),
                                                                     "max_abs": int(diff.max())}
        looks[f"offline_{scene}"] = S.video_metrics(off, selected)
        for arm, f in frames.items():
            q = S.video_metrics(f, selected, off)
            if arm != "exact" and "exact" in frames:
                dd = f[selected].astype(np.float32) - frames["exact"][selected].astype(np.float32)
                mse = float((dd ** 2).mean())
                q["vs_pipeline_exact"] = {"mae": float(np.abs(dd).mean()),
                                          "psnr_db": float(10 * np.log10(255 ** 2 / mse)) if mse else None}
            looks[f"{arm}_{scene}"] = q
        for arm in ("fast", "lownoise", "fast_tae"):
            if arm not in frames or f"{arm}_{scene}" not in timing["runs"]:
                continue
            info = readout(timing["runs"][f"{arm}_{scene}"], capture)
            st = frames[arm]
            label = "Live pipeline" if arm == "fast" else f"Live pipeline ({arm})"
            name = f"{scene}_offline_vs_live_{arm}"

            def title(i):
                return f"{scene}  832x480  seed 0  t{i:03d}  | right: live, 1 GPU per step, camera replayed at 10 Hz"

            L.write_mp4((pair_live(off[j], st[j], title(i), label, info(i)) for i, j in L.held_indices(selected)),
                        compare / f"{name}.mp4", fps=FPS)
            n = len(selected)
            for q_ in (0.25, 0.5, 0.75):
                i = min(FRAMES + STRIDE * max(0, round((q_ * n - FRAMES) / STRIDE)), n - 1)
                if selected[i]:
                    pair_live(off[i], st[i], title(i), label, info(i)).save(compare / f"{name}_t{i:03d}.jpg", quality=92)
    # the earlier single-GPU renders, re-scored with the corrected seam statistic (real advance boundaries only)
    old = {}
    for scene in a.scenes:
        p = Path(str(OFFLINE).format(scene=scene))
        if not p.exists():
            continue
        _, selected = S.load_frames(p)
        for v in ("offline", "renoise", "replay", "keepout"):
            q = Path(str(OFFLINE).replace("offline_", f"{v}_").format(scene=scene))
            if q.exists():
                f, _ = S.load_frames(q)
                mm = S.video_metrics(f, selected)
                old[f"{v}_{scene}"] = {k: mm[k] for k in ("flicker", "seam_change", "other_change", "seams", "seam_over_other")}
    timing |= {"exactness": checks, "quality": looks, "single_gpu_rescored": old}
    L.atomic_json(timing, timing_path)
    lines = [f"# Live step pipeline", "", f"Layout {timing.get('layout')}; GPUs {timing.get('ranks')}", "",
             f"Exposures: {json.dumps(timing.get('exposure'))}", "", "## Exactness (pipeline vs serial replay)", ""]
    lines += [f"- {k}: {json.dumps(v)}" for k, v in checks.items()]
    lines += ["", "## Runs", "", "| run | paced | new fps | advance interval p50/p95 ms | first picture s | delay oldest "
              "p50/p95 s | delay newest p50/p95 s | delay trend s | backlog first/last s | queue (max,last) | stage "
              "p50/p95 ms | peak GiB |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in timing["runs"].items():
        st = "; ".join(f"{r} {v['p50']:.0f}/{v['p95']:.0f}" for r, v in m["stage_ms"].items() if v)
        iv, qd = m["advance_interval_ms"], {k: (v["max"], v["last"]) for k, v in m["queue_depth"].items()}
        bl = m["backlog_first_last_s"]
        lines.append(f"| {name} | {m['paced']} | {m['sustained_new_fps']:.2f} | {iv['p50']:.0f} / {iv['p95']:.0f} | "
                     f"{m['first_picture_s']:.2f} | {m['delay_oldest_s']['p50']:.2f} / {m['delay_oldest_s']['p95']:.2f} | "
                     f"{m['delay_newest_s']['p50']:.2f} / {m['delay_newest_s']['p95']:.2f} | {m['delay_trend_s']:.2f} | "
                     f"{bl[0]:.2f} / {bl[1]:.2f} | {qd} | {st} | {max(m['peak_gib'].values()):.1f} |")
    lines += ["", "## Serial optimized-replay reference (one GPU)", "", "| arm/drive | advance p50/p95 ms | encode | denoise "
              "| decode |", "|---|---|---|---|---|"]
    for k, t in serial_t.items():
        if isinstance(t, dict) and "total" in t:
            lines.append(f"| {k} | {t['total']['p50']:.0f} / {t['total']['p95']:.0f} | {t['encode']['p50']:.0f} | "
                         f"{t['denoise']['p50']:.0f} | {t['decode']['p50']:.0f} |")
    lines += ["", "## Look", "", "| video | MAE vs offline | flicker | seam change / other change (ratio) | sharpness | "
              "vs pipeline exact |", "|---|---|---|---|---|---|"]
    for name, q in looks.items():
        vs = q.get("vs_pipeline_exact")
        lines.append(f"| {name} | {q.get('mae_vs_offline', 0):.2f} | {q['flicker']:.2f} | {q['seam_change']:.2f} / "
                     f"{q['other_change']:.2f} ({q['seam_over_other']:.2f}) | {q['sharpness']:.2f} | "
                     f"{vs_text(vs)} |")
    lines += ["", "## Earlier single-GPU renders, seam statistic at real advance boundaries only", ""]
    lines += [f"- {k}: seam {v['seam_change']:.2f} vs other {v['other_change']:.2f} (ratio {v['seam_over_other']:.2f}, "
              f"{v['seams']} seams), flicker {v['flicker']:.2f}" for k, v in old.items()]
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print("REPORT_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------------ self-test
def self_test(a):
    """CPU, tiny models, 5 processes: the pipeline's latents and frames == live_stream.stream_drive replay, for both
    layouts, two drives in a row (reset) and paced runs; the lownoise arm changes frames only after window 0."""
    torch.set_num_threads(1)
    L.DEVICE = "cpu"
    windows, noise, selected = tiny_inputs()
    fwd = S.Forward.__new__(S.Forward)
    fwd.model, fwd.text, fwd.graph_on, fwd.merged = Tiny(), torch.zeros(1, 1, 4096), False, False
    fwd.scales = torch.full((2,), float(E.SCALE))
    fwd.tt = {int(t): torch.tensor([int(t)]) for t in L.CAUSVID_TIMESTEPS}
    vae = tiny_vae()
    enc = S.Encoder(vae)
    enc.cache_react = True
    ref, _, ref_lat = S.stream_drive(fwd, enc, S.WanStreamDecoder(vae), windows, noise, 0, "replay")
    ser = {"all_frames": torch.from_numpy(np.stack(ref)), "latents": [z.cpu() for z in ref_lat]}
    tmp = a.root / "selftest"
    for gpus in (5, 4):
        b = argparse.Namespace(root=tmp, gpus=gpus, arms=["exact", "lownoise"], fps=50.0, scenes=["tiny"])
        cfg = make_cfg(b, selftest=True)
        tiny_run = dict(arm="exact", scene="tiny", count=len(windows), paced=True, save=True)
        cfg["runs"] = [dict(tiny_run, name="exact_a", save=False), dict(tiny_run, name="exact_tiny"),
                       dict(tiny_run, name="lownoise_tiny", arm="lownoise")]
        collected, _ = launch(cfg)
        pipe = torch.load(tmp / "frames" / "exact_tiny.pt", weights_only=True)
        g = gate(pipe, ser)
        assert g["pass"], g
        low, _ = S.load_frames(tmp / "frames" / "lownoise_tiny.pt")
        got, _ = S.load_frames(tmp / "frames" / "exact_tiny.pt")
        assert np.array_equal(low[:FRAMES], got[:FRAMES]) and not np.array_equal(low, got)
        m = run_metrics(collected["exact_tiny"], cfg["capture"]["tiny"], len(selected))
        assert m["sustained_new_fps"] > 0 and m["delay_oldest_s"]["p50"] > 0
        print(f"SELFTEST {gpus}-stage layout: latents + frames == serial replay after a previous drive (reset); "
              f"lownoise differs after window 0; {m['sustained_new_fps']:.1f} new fps, queue {m['queue_depth']}", flush=True)
    names = [f"samples/CAM_FRONT/n015__CAM_FRONT__{t}.jpg" for t in (1_000_000, 1_130_000, 1_249_900)]
    assert [int(Path(x).stem.rsplit("__", 1)[1]) for x in names] == [1_000_000, 1_130_000, 1_249_900]
    print("SELFTEST_OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("serial", "run", "report", "self-test"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gpus", type=int, choices=(4, 5), default=5)
    parser.add_argument("--arms", type=S.csv(ARMS), default=None)
    parser.add_argument("--scenes", type=S.csv(None), default=list(S.SCENES))
    parser.add_argument("--fps", type=float, default=float(FPS))
    a = parser.parse_args()
    if a.arms is None:   # 4 GPUs: enc + dec share GPU 0, so the Wan decoder (0.5 s) would not fit next to the encode
        a.arms = ["exact", "fast", "fast_tae", "lownoise"] if a.gpus == 5 else ["exact", "fast_tae"]
    a.root.mkdir(parents=True, exist_ok=True)
    {"serial": serial, "run": run, "report": report, "self-test": self_test}[a.stage](a)


if __name__ == "__main__":
    main()
