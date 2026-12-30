"""OpenBroadcast's own NVIDIA path, run by run_app.py inside Windows Python under Wine.

    python.exe app_probe.py --out <dir> [--cases hwtest,effects,pipeline,service] [--frames N]
                            [--audio-seconds S] [--input <image>]

What runs is the application's code, not a harness: the worker process (openbroadcast.nvidia.worker),
its client and proxies, the bindings (openbroadcast/nvidia/afx.py, vfx.py, ar.py), the video
runner, and the hardware test's own stages. NVIDIA's runtimes are the folders named by
OPENBROADCAST_NVIDIA_AFX, _VFX and _AR; the CUDA driver is whatever nvcuda.dll the worker finds
(run_app.py puts the executing mock driver beside python.exe).

Cases:
    hwtest     the hardware test's gpu, inference and combined stages (openbroadcast.validation.runner)
    performance  the hardware test's performance stage: what a user switches on, at 720p and 1080p
    matrix     the hardware test's matrix stage: each model with and without ZLUDA_WMMA, the same bytes
    audio      each audio model through its proxy: loaded, a second of noise processed, closed
    effects    every method of the video and AR proxies on a photo, each output saved as a PNG
    pipeline   the video runner in NVIDIA only mode with the effect sets a user can switch on, and
               the engine each effect reports

Writes <out>/probe.json and prints one JSON line a case. The exit code is 0 when every case did
what it should; a case that NVIDIA's runtime or the application failed is in the JSON with the
error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def launch_spec():
    from openbroadcast.nvidia.worker.client import LaunchSpec
    return LaunchSpec([sys.executable, "-m", "openbroadcast.nvidia.worker"], {}, None, via="offline")


def runtimes() -> dict:
    from openbroadcast.nvidia import afx_runtime_dir, ar_runtime_dir, vfx_runtime_dir
    return {"afx": afx_runtime_dir(None), "vfx": vfx_runtime_dir(None), "ar": ar_runtime_dir(None)}


def photo(path: str) -> np.ndarray:
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    return np.ascontiguousarray(img)


def save(folder: Path, name: str, a) -> None:
    import cv2
    folder.mkdir(parents=True, exist_ok=True)
    a = np.asarray(a)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(folder / f"{name}.png"), a)


def timed(fn, n: int) -> tuple:
    ms, res = [], None
    for _ in range(n):
        t = time.perf_counter()
        res = fn()
        ms.append(round((time.perf_counter() - t) * 1000, 1))
    return res, ms


def case_hwtest(out: Path, a) -> dict:
    from openbroadcast.validation import runner
    runner.FRAME_CALLS = max(2, a.frames)
    runner.AUDIO_SECONDS = a.audio_seconds
    run = runner.Run(out / "hwtest", {}, log=lambda m: print(f"# {m}", flush=True), launch=launch_spec)
    res = {}
    try:
        res["gpu"] = run._stage_gpu()
        res["inference"] = run._inference()
        res["combined"] = run._combined()
    finally:
        if run.client is not None:
            run.client.stop()
    (out / "hwtest" / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    bad = {k: v.get("summary") for k, v in res.items() if v.get("status") != "pass"}
    # and the export, as the application writes it (in a Windows Python: its paths, its tools)
    try:
        import zipfile
        runner.write_report(out / "hwtest", {"app": "offline", "started": "", "stages": res})
        said = []
        with zipfile.ZipFile(runner.export(out / "hwtest", progress=said.append)) as zf:
            names = zf.namelist()
        step = {"ok": names[:1] == ["report.md"], "files": len(names), "first": names[:4], "said": said}
    except Exception as e:  # noqa: BLE001
        step = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        bad["export"] = step["error"]
    print(json.dumps({"case": "hwtest", "step": "export", **step}), flush=True)
    from openbroadcast.core import sysinfo            # Windows' own calls, in a Windows Python
    m = sysinfo.memory()
    print(json.dumps({"case": "hwtest", "step": "memory", "ok": m.get("process_mb", 0) > 0 and "available_mb" in m,
                      "read": m}), flush=True)
    return {"ok": not bad, "summaries": {k: v.get("summary") for k, v in res.items()},
            "inference": {k: {x: v.get(x) for x in ("status", "why", "timing", "first_call_ms", "boxes", "mean")
                              if v.get(x) is not None}
                          for k, v in (res.get("inference", {}).get("details") or {}).items()},
            "combined": {k: {"status": v.get("status"), "engines": v.get("engines"), "timing": v.get("timing")}
                         for k, v in (res.get("combined", {}).get("details") or {}).items()}}


def case_performance(out: Path, a) -> dict:
    """The stage as the hardware test runs it. Its figures mean nothing here (no GPU); what is
    checked is that every case loads, runs on NVIDIA's engine and is accounted for by the worker."""
    from openbroadcast.validation import runner
    runner.PERFORMANCE_FRAMES = runner.PROFILE_FRAMES = max(3, a.frames)
    runner.WARM_SECONDS = 0.0                     # there are no clocks to wait for
    run = runner.Run(out / "performance", {}, log=lambda m: print(f"# {m}", flush=True), launch=launch_spec)
    try:
        res = run._performance()
    finally:
        if run.client is not None:
            run.client.stop()
    (out / "performance" / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    # the report as the application writes it, to read how the stage's tables come out
    runner.write_report(out / "performance", {"app": "offline", "started": "", "stages": {"performance": res}})
    d = res.get("details") or {}
    info = ("matrix_instructions",)              # written down, never the stage's result (no GPU here: skipped)
    for k, v in d.items():
        print(json.dumps({"case": "performance", "step": k, "ok": k in info or v.get("status") == "pass",
                          **{x: v.get(x) for x in ("status", "fps", "first_frame_ms", "worker_ms_per_frame", "why", "timing",
                                                   "launches_per_frame", "wait_ms_per_frame", "call_ms_per_frame", "shapes")
                             if v.get(x) is not None},
                          **({"longest": [f"{r['kernel'][:60]} x{r['launches']:g}" for r in v["kernels"][:3]]}
                             if v.get("kernels") else {})}), flush=True)
    return {"ok": bool(d) and all(v.get("status") == "pass" for k, v in d.items() if k not in info),
            "summary": res.get("summary")}


def case_matrix(out: Path, a) -> dict:
    """The hardware test's matrix stage: each model in a worker without ZLUDA_WMMA and in one with
    it, outputs compared byte for byte. Under the mock HIP runtime (compat/mockhip) the second
    worker's ZLUDA compiles NVIDIA's int8 modules with RDNA4's matrix instructions. The executing
    driver builds each module with the loading worker's ZLUDA_WMMA; run it with EXEC_IR=opt, or
    both workers run the linked IR, which the switch does not change."""
    from openbroadcast.validation import runner
    runner.MATRIX_CALLS = max(1, a.frames)
    runner.MATRIX_ROUNDS = 0                      # one pass each way: what is checked is the output
    runner.WARM_SECONDS = 0.0
    runner.ANSWER_PATIENCE = a.load_timeout       # a block of audio takes minutes on a CPU
    runner.MATRIX_AUDIO_SECONDS = a.audio_seconds
    run = runner.Run(out / "matrix", {}, log=lambda m: print(f"# {m}", flush=True), launch=launch_spec)
    res = run._matrix()
    (out / "matrix").mkdir(parents=True, exist_ok=True)
    (out / "matrix" / "results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    runner.write_report(out / "matrix", {"app": "offline", "started": "", "stages": {"matrix": res}})
    d = res.get("details") or {}
    for k, v in d.items():
        print(json.dumps({"case": "matrix", "step": k, "ok": v.get("status") == "pass",
                          **{x: v.get(x) for x in ("status", "same_output", "repeatable", "emulated", "matrix", "why")
                             if v.get(x) is not None}}), flush=True)
    return {"ok": bool(d) and all(v.get("status") == "pass" for v in d.values()), "summary": res.get("summary")}


def case_effects(out: Path, a) -> dict:
    """Each proxy method once and again (the second call is the steady state), on a photo."""
    from openbroadcast.nvidia.worker.client import ARProxy, VideoProxy, WorkerClient
    rts, frame, n = runtimes(), photo(a.input), max(2, a.frames)
    h, w = frame.shape[:2]
    res: dict = {}
    client = WorkerClient(launch_spec(), out / "effects-worker.log")
    client.start(timeout=600)
    pics = out / "effects"

    shown: dict = {}

    def one(name: str, fn, keep=None, same_as: str = ""):
        """`same_as`: the step whose picture this one must give, byte for byte."""
        if a.only and name not in a.only:
            return
        try:
            r, ms = timed(fn, n)
            info = {"ok": True, "ms": ms}
            shown[name] = np.asarray(r[0] if isinstance(r, tuple) else r) if not isinstance(r, list) else None
            if same_as and shown.get(same_as) is not None:
                info["same_as"] = same_as
                info["ok"] = info["equal"] = bool(np.array_equal(shown[name], shown[same_as]))
            if isinstance(r, list):
                info["value"] = [[round(float(x), 1) for x in b] for b in r]
            elif isinstance(r, tuple):
                info["shapes"] = [list(np.asarray(x).shape) for x in r if x is not None]
                save(pics, name, r[0])
                if r[1] is not None:
                    save(pics, name + "_matte", r[1])
            else:
                r = np.asarray(r)
                info.update(shape=list(r.shape), dtype=r.dtype.name, mean=round(float(r.mean()), 3))
                save(pics, name, r)
            if keep is not None:
                keep[name] = r
        except Exception as e:  # noqa: BLE001
            info = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        res[name] = info
        print(json.dumps({"case": "effects", "step": name, **info}), flush=True)

    try:
        if rts["vfx"]:
            v, kept = VideoProxy(client, str(rts["vfx"])), {}
            bg = np.zeros_like(frame)
            bg[..., 1] = np.linspace(40, 220, w, dtype=np.uint8)[None, :]
            one("matte", lambda: v.matte(frame), kept)
            m = kept.get("matte")
            if m is None:
                m = np.full((h, w), 0.5, np.float32)
            one("matte_performance", lambda: v.matte(frame, 1))
            one("blur", lambda: v.blur(frame, m, 0.8))
            one("blur_weaker", lambda: v.blur(frame, m, 0.3))
            one("composite", lambda: v.composite(frame, m, bg))
            one("remove", lambda: v.remove(frame, m, (0, 255, 0)))
            one("denoise", lambda: v.denoise(frame, 1.0))
            one("denoise_weak", lambda: v.denoise(frame, 0.0))
            one("chain_blur", lambda: v.chain(frame, [("matte", {"mode": 0}), ("blur", {"strength": 0.8})]))
            one("chain_replace", lambda: v.chain(frame, [("matte", {"mode": 0}), ("composite", {})], background=bg))
            one("chain_remove", lambda: v.chain(frame, [("matte", {"mode": 0}), ("remove", {"color": [0, 255, 0]})],
                                               want_matte=True))
            one("chain_denoise_blur", lambda: v.chain(frame, [("denoise", {"strength": 1.0}), ("matte", {"mode": 0}),
                                                               ("blur", {"strength": 0.8})]))
            # the matte NVIDIA's runtime keeps on the GPU (matte_u8), handed back to the calls after
            # it: the pictures must be those of the calls above, which were sent the matte
            def kept_then(fn):
                return lambda: fn(v.matte_u8(frame))
            one("matte_u8", lambda: v.matte_u8(frame), same_as="matte")
            one("blur_kept", kept_then(lambda m8: v.blur(frame, m8, 0.8)), same_as="blur")
            one("composite_kept", kept_then(lambda m8: v.composite(frame, m8, bg)), same_as="composite")
            one("remove_kept", kept_then(lambda m8: v.remove(frame, m8, (0, 255, 0))), same_as="remove")
            one("chain_blur_kept", kept_then(lambda m8: v.chain(
                frame, [("matte", {"mode": 0, "kept": True}), ("blur", {"strength": 0.8})], matte=m8)),
                same_as="chain_blur")
            if a.superres:
                small = np.ascontiguousarray(frame[::2, ::2])
                one("superres", lambda: v.superres(small, 2.0, 1))
                one("chain_blur_superres", lambda: v.chain(small, [("matte", {"mode": 0}), ("blur", {"strength": 0.8}),
                                                                   ("superres", {"scale": 2.0, "mode": 1})]))
            v.close()
        if rts["ar"]:
            r = ARProxy(client, str(rts["ar"]))
            one("face_boxes", lambda: r.face_boxes(frame))
            one("eye_contact", lambda: r.eye_contact(frame))
            r.close()
    finally:
        client.stop()
    res["ok"] = all(v.get("ok") for v in res.values() if isinstance(v, dict))
    return res


def case_audio(out: Path, a) -> dict:
    from openbroadcast.nvidia.worker.client import AudioProxy, WorkerClient
    rts = runtimes()
    if not rts["afx"]:
        return {"ok": False, "error": "no Audio Effects runtime (OPENBROADCAST_NVIDIA_AFX)"}
    res: dict = {}
    client = WorkerClient(launch_spec(), out / "audio-worker.log")
    client.start(timeout=600)
    rng = np.random.default_rng(4)
    blocks = max(8, int(a.audio_seconds * 100))
    try:
        for eid in ("noise_removal", "room_echo_removal", "noise_and_echo_removal"):
            if a.only and eid not in a.only:
                continue
            try:
                t0 = time.perf_counter()
                p = AudioProxy(client, eid, str(rts["afx"]))
                load = round(time.perf_counter() - t0, 1)
                p.configure({"strength": 1.0})
                ms, y = [], []
                for _ in range(blocks):
                    x = (rng.standard_normal(480) * 0.05).astype(np.float32)
                    t = time.perf_counter()
                    y.append(p.process(x))
                    ms.append((time.perf_counter() - t) * 1000)
                p.close()
                y = np.concatenate(y)
                r = {"ok": bool(np.isfinite(y).all()) and y.shape == (blocks * 480,), "model": p.model_name,
                     "load_s": load, "p50_ms": round(float(np.median(ms)), 2), "max_ms": round(float(max(ms)), 1),
                     "rms_out": round(float(np.sqrt((y ** 2).mean())), 5)}
            except Exception as e:  # noqa: BLE001
                r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            res[eid] = r
            print(json.dumps({"case": "audio", "step": eid, **r}), flush=True)
    finally:
        client.stop()
    res["ok"] = all(v.get("ok") for v in res.values() if isinstance(v, dict))
    return res


#: what a user can switch on together, in NVIDIA only mode: every one must report NVIDIA's engine
PIPELINES = {
    "blur": {"background_blur": {"strength": 0.7}},
    "replace_no_image": {"background_replace": {}},
    "remove": {"background_remove": {"fillColor": "#00ff00"}},
    "denoise": {"video_noise_removal": {"strength": 0.8}},
    "denoise_blur": {"video_noise_removal": {"strength": 0.8}, "background_blur": {"strength": 0.7}},
    "eye_contact": {"eye_contact": {}},
    "auto_frame": {"auto_frame": {}},
    "blur_eye_contact": {"background_blur": {"strength": 0.7}, "eye_contact": {}},
    # the key light is OpenBroadcast's own: it has the frame's matte made, changes the frame, and
    # the background effect after it takes NVIDIA's matte from where its runtime kept it
    "key_light_blur": {"virtual_key_light": {"strength": 0.8}, "background_blur": {"strength": 0.7}},
    "key_light_remove": {"virtual_key_light": {"strength": 0.8}, "background_remove": {"fillColor": "#00ff00"}},
}
#: effects NVIDIA has no model for: they run as OpenBroadcast's, in NVIDIA preferred mode
OWN = ("virtual_key_light",)


def case_pipeline(out: Path, a) -> dict:
    from openbroadcast.core import engines
    from openbroadcast.nvidia.worker.client import ARProxy, VideoProxy, WorkerClient
    from openbroadcast.video.pipeline import EffectRunner
    rts, frame, n = runtimes(), photo(a.input), max(2, a.frames)
    res: dict = {}
    client = WorkerClient(launch_spec(), out / "pipeline-worker.log")
    client.start(timeout=600)
    try:
        video = VideoProxy(client, str(rts["vfx"])) if rts["vfx"] else None
        ar = ARProxy(client, str(rts["ar"])) if rts["ar"] else None
        for name, enabled in PIPELINES.items():
            if a.only and name not in a.only:
                continue
            needs_ar = any(k in ("eye_contact", "auto_frame") for k in enabled)
            needs_vfx = any(k not in ("eye_contact", "auto_frame") for k in enabled)
            if (needs_ar and ar is None) or (needs_vfx and video is None):
                continue
            own = [k for k in enabled if k in OWN]
            runner = EffectRunner(realtime=True)
            hub = runner.hub
            hub.nvidia_requested = True
            hub.strict = not own                     # NVIDIA only, unless an effect of our own is in it
            hub.maxine, hub.maxine_ar = video, ar
            if own:
                hub.faces = lambda frame: []         # (the open face model is not what is run here)
            try:
                runner.update(enabled)
                (frame_out, _alpha), ms = timed(lambda: runner.process(frame.copy()), n)
                info = runner.engine_info()
                save(out / "pipeline", name, frame_out)
                changed = float(np.abs(frame_out.astype(np.int16) - frame.astype(np.int16)).mean()) \
                    if frame_out.shape == frame.shape else -1.0
                r = {"ok": all(v["engine"] == (engines.OPEN if k in OWN else engines.NVIDIA) for k, v in info.items()),
                     "ms": ms,
                     "engines": {k: {x: v.get(x) for x in ("engine", "detail", "error") if v.get(x)}
                                 for k, v in info.items()},
                     "mean_change": round(changed, 2), "errors": list(runner.errors)}
                if own:
                    # the same picture from the steps one at a time, the matte sent with the frame
                    alone = EffectRunner(realtime=True)
                    alone.hub.faces = hub.faces
                    alone.hub.nvidia_requested, alone.hub.maxine = True, video
                    alone.update({k: enabled[k] for k in own})
                    relit, _ = alone.process(frame.copy())
                    m = video.matte(frame)
                    want = video.remove(relit, m, (0, 255, 0)) if "background_remove" in enabled \
                        else video.blur(relit, m, enabled["background_blur"]["strength"])
                    alone.hub.maxine = None
                    r["equal_to_steps"] = bool(np.array_equal(frame_out, want))
                    r["passes"] = sorted(v.get("detail", "") for k, v in info.items() if k not in OWN)
                    r["ok"] = r["ok"] and r["equal_to_steps"] and all("one GPU pass" in d for d in r["passes"])
            except Exception as e:  # noqa: BLE001
                r = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-600:]}
            res[name] = r
            print(json.dumps({"case": "pipeline", "step": name, **r}), flush=True)
            # the hub drops an engine that failed: give the next set the proxies again
            hub.maxine, hub.maxine_ar = None, None
    finally:
        client.stop()
    res["ok"] = all(v.get("ok") for v in res.values() if isinstance(v, dict))
    return res


def case_service(out: Path, a) -> dict:
    """The application's own service: a worker process for each of NVIDIA's runtimes, asked for an
    audio model, a video model and an AR model at the same time, as a session that starts with its
    effects on asks. Three processes then use the driver, the translator's cache and ZLUDA's cache
    of compiled code at once. Each must load and answer, in a process of its own, and none may be
    lost; the microphone's blocks are counted while the other two load."""
    import threading
    from openbroadcast.nvidia.worker.client import Loading
    from openbroadcast.nvidia.worker.service import NvidiaService
    rts = {k: (str(v) if v else None) for k, v in runtimes().items()}
    frame = photo(a.input) if a.input else np.zeros((720, 1280, 3), np.uint8)
    svc = NvidiaService(launch_spec, lambda: rts, log_path=out / "service-worker.log")
    res: dict = {}
    limit = 3000.0

    def until(fn):
        end = time.monotonic() + limit
        while True:
            try:
                return fn()
            except Loading:
                if time.monotonic() > end:
                    raise
                time.sleep(0.2)
    try:
        t0 = time.perf_counter()
        svc.ensure_started()
        while svc.state not in ("ready", "failed") and time.perf_counter() - t0 < 600:
            time.sleep(0.1)
        pids = {k: (w.get("pid")) for k, w in svc.status()["workers"].items()}
        res["workers"] = {"ok": svc.state == "ready" and len(set(pids.values())) == len(pids) and all(pids.values()),
                          "state": svc.state, "detail": svc.detail, "pids": pids,
                          "seconds": round(time.perf_counter() - t0, 1)}
        print(json.dumps({"case": "service", "step": "workers", **res["workers"]}), flush=True)
        if not res["workers"]["ok"]:
            return {**res, "ok": False}
        done: dict = {}
        loading = threading.Event()
        loading.set()

        def job(name, fn):
            t = time.perf_counter()
            try:
                value = until(fn)
                done[name] = {"ok": True, "seconds": round(time.perf_counter() - t, 1), "value": value}
            except Exception as e:  # noqa: BLE001
                done[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

        def microphone():
            t = time.perf_counter()
            try:
                p = until(lambda: svc.audio("noise_removal"))
                loaded = round(time.perf_counter() - t, 1)
                x = np.zeros(480, np.float32)
                answered = late = 0
                slowest = 0.0
                while loading.is_set() or answered + late < 50:      # for as long as the others load
                    b = time.perf_counter()
                    try:
                        p.process(x)
                        answered += 1
                    except Loading:
                        late += 1
                    slowest = max(slowest, time.perf_counter() - b)
                    time.sleep(0.01)
                done["noise_removal"] = {"ok": answered > 0, "seconds": loaded, "blocks_answered": answered,
                                         "blocks_late": late, "slowest_ms": round(slowest * 1000, 1)}
            except Exception as e:  # noqa: BLE001
                done["noise_removal"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        jobs = []
        if rts["vfx"]:
            jobs.append(threading.Thread(target=job, args=("matte", lambda: svc.video().matte(frame).shape)))
        if rts["ar"]:
            jobs.append(threading.Thread(target=job, args=("face_boxes", lambda: len(svc.ar().face_boxes(frame)))))
        mic = threading.Thread(target=microphone) if rts["afx"] else None
        for t in jobs + ([mic] if mic else []):
            t.start()
        for t in jobs:
            t.join()
        loading.clear()
        if mic:
            mic.join()
        for name, r in done.items():
            if isinstance(r.get("value"), tuple):
                r["value"] = list(r["value"])
            res[name] = r
            print(json.dumps({"case": "service", "step": name, **r}), flush=True)
        ended = {k: bool(w.client is None or not w.client.alive() or w.client._stopped_why)
                 for k, w in svc.workers.items() if rts.get(k)}
        same = {k: (w.status().get("pid") == pids.get(k)) for k, w in svc.workers.items() if rts.get(k)}
        res["kept"] = {"ok": not any(ended.values()) and all(same.values()) and svc.state == "ready",
                       "ended": ended, "state": svc.state, "detail": svc.detail}
        print(json.dumps({"case": "service", "step": "kept", **res["kept"]}), flush=True)
    finally:
        svc.stop()
    res["ok"] = all(v.get("ok") for v in res.values() if isinstance(v, dict))
    return res


CASES = {"hwtest": case_hwtest, "performance": case_performance, "matrix": case_matrix, "audio": case_audio, "effects": case_effects,
         "pipeline": case_pipeline, "service": case_service}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="hwtest,effects,pipeline")
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--audio-seconds", type=float, default=1.5)
    ap.add_argument("--input", default="")
    ap.add_argument("--only", default="", help="steps of effects and sets of pipeline to run (default: all)")
    ap.add_argument("--superres", action="store_true", help="also SuperRes (slow on a CPU)")
    ap.add_argument("--load-timeout", type=float, default=6 * 3600.0,
                    help="seconds a call that loads a model may take: on a CPU its kernels are compiled for the "
                         "host first, and a frame's launches then take minutes")
    a = ap.parse_args()
    from openbroadcast.nvidia.worker import client as worker_client
    # nothing here is as fast as a GPU: no call is taken for a stuck worker
    worker_client.OPEN_TIMEOUT = worker_client.FRAME_TIMEOUT = worker_client.BLOCK_TIMEOUT = a.load_timeout
    worker_client.LIVE_FRAME_TIMEOUT = a.load_timeout
    worker_client.STUCK_AFTER = a.load_timeout   # a block of audio takes minutes here, with nothing loading
    a.only = set(filter(None, a.only.split(",")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results: dict = {"python": sys.version.split()[0], "runtimes": {k: str(v) if v else None for k, v in runtimes().items()}}
    ok = True
    for name in filter(None, a.cases.split(",")):
        if name in ("effects", "pipeline") and not a.input:
            raise SystemExit(f"{name} needs --input")
        t0 = time.time()
        try:
            r = CASES[name](out, a)
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        r["seconds"] = round(time.time() - t0, 1)
        results[name] = r
        ok = ok and bool(r.get("ok"))
        print(json.dumps({"case": name, "ok": r.get("ok"), "seconds": r["seconds"],
                          **({"error": r["error"]} if r.get("error") else {})}), flush=True)
        (out / "probe.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
