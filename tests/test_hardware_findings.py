"""What the first run on an AMD GPU (RX 9070 XT, OpenBroadcast 1.1.6) showed, kept from coming back:

- switching to an NVIDIA mode chose the video engine before the NVIDIA worker was started, so NVIDIA's
  Video Effects and AR were loaded in the application itself, without ZLUDA, and refused (NvCV -19);
- on a GPU that is not NVIDIA's, NVIDIA's runtimes must never be loaded in the application's process;
- a failing NVIDIA call was repeated on every frame (auto frame logged it twenty times a second);
- the worker's log said nothing about what it was loading, how long it took or why it failed or
  crashed, and NVIDIA's own Audio Effects log was off;
- there was no way to record the CUDA calls NVIDIA's loader makes, to see which one fails.
"""
from __future__ import annotations

import threading
import types
import zipfile
from multiprocessing import Pipe
from pathlib import Path

import numpy as np
import pytest

from openbroadcast import nvidia
from openbroadcast.core import engines, modes


def _frame():
    return np.full((48, 64, 3), 120, np.uint8)


# -- the worker before the video engine ---------------------------------------------------------

def test_switching_to_an_nvidia_mode_hands_the_video_engine_the_workers(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path))
    from openbroadcast.core.engine import Engine
    from openbroadcast.core.state import StateStore
    from openbroadcast.video.vision import VisionHub
    st = StateStore(tmp_path / "s.json", autosave=False)
    st.update_settings(inference_mode=modes.OPEN_ONLY)
    e = Engine(st, enable_audio=False, enable_video=False)
    monkeypatch.setattr(e.nvidia, "ensure_started", lambda: None)
    monkeypatch.setattr(e.nvidia, "stop", lambda: None)
    seen = []

    def load(kind):
        def f(engine, folder):
            seen.append((kind, engine, nvidia.video_factory() if kind == "vfx" else nvidia.ar_factory()))
            return None, "stand-in"
        return f
    monkeypatch.setattr(nvidia, "load_video_engine", load("vfx"))
    monkeypatch.setattr(nvidia, "load_ar_engine", load("ar"))
    e.start()
    e.video = types.SimpleNamespace(runner=types.SimpleNamespace(hub=VisionHub(), _effects={}),
                                    stop=lambda: None)
    try:
        st.update_settings(inference_mode=modes.NVIDIA_PREFERRED)
        chosen = [(k, f) for k, eng, f in seen if eng == "nvidia"]
        assert chosen and all(f is not None for _, f in chosen), seen      # the worker's, never None
    finally:
        e.video = None
        e.stop()
        nvidia.set_factories()


# -- never in the application's own process on another GPU ---------------------------------------

@pytest.fixture
def runtimes(tmp_path, monkeypatch):
    for name, env in (("afx", "OPENBROADCAST_NVIDIA_AFX"), ("vfx", "OPENBROADCAST_NVIDIA_VFX"),
                      ("ar", "OPENBROADCAST_NVIDIA_AR")):
        (tmp_path / name / "models").mkdir(parents=True)
        monkeypatch.setenv(env, str(tmp_path / name))
    nvidia.set_factories()
    built = []
    from openbroadcast.nvidia import afx, ar, vfx
    monkeypatch.setattr(vfx, "MaxineVideo", lambda *a, **k: built.append("vfx") or object())
    monkeypatch.setattr(ar, "MaxineAR", lambda *a, **k: built.append("ar") or object())
    monkeypatch.setattr(afx, "MaxineAudioEffect", lambda *a, **k: built.append("afx") or object())
    return built


@pytest.mark.parametrize("vendor", ["amd", "intel"])
def test_on_another_gpu_nvidias_runtimes_are_never_loaded_in_the_application(runtimes, monkeypatch, vendor):
    from openbroadcast.audio import effects
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", vendor)
    for got in (nvidia.load_video_engine("nvidia", None), nvidia.load_ar_engine("nvidia", None),
                effects._nvidia_effect("noise_removal", None)):
        assert got[0] is None and "only in the NVIDIA worker" in got[1], got
    assert runtimes == []


def test_on_an_nvidia_gpu_without_the_worker_the_runtime_may_still_load_here(runtimes, monkeypatch):
    from openbroadcast.audio import effects
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "nvidia")
    assert nvidia.load_video_engine("nvidia", None)[0] is not None
    assert nvidia.load_ar_engine("nvidia", None)[0] is not None
    assert effects._nvidia_effect("noise_removal", None)[0] is not None
    assert runtimes == ["vfx", "ar", "afx"]


# -- a failed NVIDIA call is not repeated on every frame ------------------------------------------

class _Failing:
    def __init__(self):
        self.calls = 0

    def _fail(self, *a, **k):
        self.calls += 1
        raise RuntimeError("NvAR_Create(FaceBoxDetection) failed: NvCV status -19")

    face_boxes = eye_contact = denoise = blur = composite = remove = _fail

    def close(self):
        pass


@pytest.mark.parametrize("effect_id,runtime", [("auto_frame", "ar"), ("eye_contact", "ar"),
                                                ("video_noise_removal", "vfx"), ("background_blur", "vfx")])
def test_a_failing_nvidia_call_is_made_once_not_on_every_frame(effect_id, runtime, monkeypatch):
    from openbroadcast.video import effects as fx
    from openbroadcast.video import vision
    from openbroadcast.video.vision import VisionHub
    hub = VisionHub()
    monkeypatch.setattr(hub, "faces", lambda frame: [])                  # no open face model needed
    monkeypatch.setattr(hub, "segment", lambda frame, mode=None: np.ones(frame.shape[:2], np.float32))
    monkeypatch.setattr(vision, "refine_mask", lambda frame, m: m)
    hub.nvidia_requested = True
    eff = fx.create_effect(effect_id)
    eff.configure({"strength": 0.5})
    broken = _Failing()
    (hub.set_maxine_ar if runtime == "ar" else hub.set_maxine)(broken)
    if runtime == "vfx":                                                 # the matte is not under test
        def nvidias(self, mode=None):                                    # (NVIDIA's blur is only given NVIDIA's matte)
            self.mask_from_nvidia = True
            return np.ones(self.frame.shape[:2], np.float32)
        monkeypatch.setattr(vision.VisionContext, "mask", nvidias)
        monkeypatch.setattr(vision.VisionContext, "matte8", lambda self, mode=None: None)
    for _ in range(10):
        f = _frame()
        eff.process(f, hub.context(f))
    assert broken.calls == 1
    info = eff.engine_info(hub)
    assert info["engine"] == engines.OPEN and "NvCV status -19" in info["fallback"]
    again = _Failing()                                                   # a new engine (worker restarted)
    (hub.set_maxine_ar if runtime == "ar" else hub.set_maxine)(again)
    f = _frame()
    eff.process(f, hub.context(f))
    assert again.calls == 1


def test_a_failing_nvidia_chain_is_tried_once_per_engine():
    from openbroadcast.video.pipeline import EffectRunner

    class Chain(_Failing):
        def chain(self, *a, **k):
            self.calls += 1
            raise RuntimeError("cuLaunchKernel failed")

        def denoise(self, frame, strength):
            return frame
    runner = EffectRunner(realtime=True)
    runner.hub.nvidia_requested = True
    m = Chain()
    runner.hub.set_maxine(m)
    from openbroadcast.video import effects as fx
    a, b = fx.create_effect("video_noise_removal"), fx.create_effect("video_super_resolution")
    a.configure({"strength": 0.5})
    b.configure({"scale": 2.0})
    group = [("video_noise_removal", a), ("video_super_resolution", b)]
    for _ in range(5):
        f = _frame()
        runner._run_chain(group, runner.hub.context(f))
    assert m.calls == 1


# -- the worker says what it does ----------------------------------------------------------------

def test_the_worker_logs_each_load_its_time_and_why_it_failed(monkeypatch, capsys):
    from openbroadcast.nvidia.worker import protocol, server
    monkeypatch.setenv(server.FAKE_ENV, "1")
    a, b = Pipe()
    t = threading.Thread(target=server.serve, args=(b,), daemon=True)
    t.start()

    def ask(msg):
        protocol.send(a, msg)
        return protocol.recv(a)
    assert ask({"op": "open", "kind": "afx", "params": {"effect_id": "noise_removal", "runtime": "x"}})["ok"]
    real = server._make

    def broken(kind, params):
        raise OSError("NvAFX_Load failed: FAILED")
    monkeypatch.setattr(server, "_make", broken)
    assert not ask({"op": "open", "kind": "afx", "params": {"effect_id": "noise_and_echo_removal"}})["ok"]
    monkeypatch.setattr(server, "_make", real)
    for _ in range(3):                                                    # once, not per frame
        assert not ask({"op": "call", "id": 1, "method": "no_such_method"})["ok"]
    a.close()
    t.join(5)
    err = capsys.readouterr().err
    assert "loading afx noise_removal" in err and "loaded afx noise_removal in" in err
    assert "loading afx noise_and_echo_removal failed after" in err and "NvAFX_Load failed" in err
    assert "Traceback" in err
    assert err.count("on object 1 failed") == 1


def test_nvidias_audio_effects_log_is_turned_on_once_for_the_worker(monkeypatch, tmp_path):
    from openbroadcast.nvidia import afx
    calls = []

    class Lib:
        @staticmethod
        def NvAFX_InitializeLogger(*args):  # noqa: N802
            calls.append(args)
            return 0
    monkeypatch.setattr(afx, "_logging", False)
    monkeypatch.delenv(afx.LOG_ENV, raising=False)
    assert afx.nvidia_log(Lib) is None and calls == []                  # only when the worker asks
    monkeypatch.setenv(afx.LOG_ENV, str(tmp_path / "logs" / "nvafx.log"))
    assert afx.nvidia_log(Lib) == 0
    assert afx.nvidia_log(Lib) is None                                   # once per process
    (level, target, name, cb, user), = calls
    assert (level, target, cb, user) == (3, 0, None, None)       # everything, to standard error and name.endswith(b"nvafx.log")
    assert (tmp_path / "logs").is_dir()                                  # NVIDIA's logger needs the folder
    monkeypatch.setattr(afx, "_logging", False)
    assert afx.nvidia_log(object()) is None                              # a runtime without the logger


def test_the_worker_is_launched_with_nvidias_log_and_optionally_zludas_trace(monkeypatch, tmp_path):
    import sys as _sys

    from openbroadcast.nvidia import runtime_env
    compat = tmp_path / "compat"
    (compat / "zluda").mkdir(parents=True)
    (compat / "zluda" / "zluda.exe").write_bytes(b"")
    monkeypatch.setattr(_sys, "platform", "win32")
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "amd")
    monkeypatch.setenv("OPENBROADCAST_COMPAT_DIR", str(compat))
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    spec = runtime_env.launch_spec({})
    assert spec.command[1] == "--" and "ZLUDA_LOG_DIR" not in spec.env
    assert "ZLUDA_CHECK_LAUNCHES" not in spec.env            # ordinary use is never slowed down
    assert spec.env["OPENBROADCAST_NVAFX_LOG"].endswith("nvafx.log")
    trace = tmp_path / "trace"
    spec = runtime_env.launch_spec({"zluda_trace": str(trace)})
    assert spec.command[1:3] == ["--zluda-trace", "--"] and spec.env["ZLUDA_LOG_DIR"] == str(trace)
    assert spec.env["ZLUDA_CHECK_LAUNCHES"] == "1"
    assert trace.is_dir()
    assert "ZLUDA_WMMA" not in spec.env                      # RDNA4's matrix instructions: off unless chosen
    spec = runtime_env.launch_spec({"zluda_rdna4_matrix": True})
    assert spec.env["ZLUDA_WMMA"] == "1"
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "nvidia")             # NVIDIA GPUs: no ZLUDA, still the log
    spec = runtime_env.launch_spec({"zluda_trace": str(trace), "zluda_rdna4_matrix": True})
    assert spec.via == "direct" and "OPENBROADCAST_NVAFX_LOG" in spec.env and "ZLUDA_WMMA" not in spec.env


# -- ZLUDA's trace, summarised for sharing --------------------------------------------------------

def _trace(folder: Path) -> None:
    folder.mkdir(parents=True)
    (folder / "log.txt").write_text(
        "cuInit(0) -> CUDA_SUCCESS\n" + "cuModuleLoadData(...) -> CUDA_SUCCESS\n" * 3
        + "cuLaunchKernel(...) -> CUDA_ERROR_LAUNCH_FAILED\nlast line\n", encoding="utf-8")
    (folder / "module_0001.ptx").write_text(".version 7.0\n.target sm_86\nSECRET_PTX_BODY\n", encoding="utf-8")
    (folder / "module_0002.elf").write_bytes(b"\x7fELF" + b"SECRET_SASS_BODY" * 4)


def test_the_trace_summary_counts_calls_and_errors_and_never_includes_nvidias_code(tmp_path):
    from openbroadcast.validation.zluda_trace import summarize
    _trace(tmp_path / "t")
    s = summarize(tmp_path / "t")
    assert "SECRET" not in s
    assert "GPU module (PTX)" in s and "GPU module (machine code)" in s
    assert "3 cuModuleLoadData" in s and "CUDA_ERROR_LAUNCH_FAILED" in s and "last line" in s
    assert "no ZLUDA trace" in summarize(tmp_path / "missing")


def test_the_export_adds_the_trace_summary_not_the_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    from openbroadcast.validation import runner
    root = runner.runs_dir() / "latest"
    root.mkdir(parents=True)
    (root / "report.md").write_text("# report\n", encoding="utf-8")
    _trace(runner.trace_dir())
    z = runner.export(root)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        assert "zluda-trace-summary.txt" in names
        assert not any("module_" in n for n in names)
        assert "CUDA_ERROR_LAUNCH_FAILED" in zf.read("zluda-trace-summary.txt").decode()
        assert all(b"SECRET" not in zf.read(n) for n in names)


# -- the hardware test: honest scores, and one worker per model ------------------------------------

def test_an_input_delayed_by_its_room_is_scored_aligned_like_the_output():
    """1.1.6 scored a reverberant input without aligning it, and so reported +37 dB for an output
    that was 1 dB better than its input. An output identical to its input must score ~0 dB."""
    from openbroadcast.validation import quality as q
    rng = np.random.default_rng(3)
    clean = rng.standard_normal(48000).astype(np.float32)
    delayed = np.concatenate([np.zeros(300, np.float32), clean])[:48000] + 0.05 * rng.standard_normal(48000).astype(np.float32)
    s = q.score(clean, delayed, delayed)
    assert abs(s["si_sdr_improvement_db"]) < 0.5, s
    assert s["input_lag_samples"] == s["lag_samples"] == 300


def test_each_model_check_gets_its_own_worker_so_one_crash_does_not_fail_the_rest(tmp_path, monkeypatch):
    """As on the RX 9070 XT: the combined noise and echo model takes its worker down; then the video
    checks' worker goes down too. Each later check still runs, on a worker of its own."""
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "nvidia")
    from openbroadcast.nvidia.worker import client as wc
    from openbroadcast.validation import runner
    rt = tmp_path / "home" / "runtimes"
    for k in ("afx", "vfx", "ar"):
        (rt / k / "models").mkdir(parents=True)
    root = Path(__file__).resolve().parents[1]

    def spec():
        return wc.LaunchSpec(wc.default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(root)},
                             str(root))

    def crash(c):
        c.proc.kill()
        c.proc.wait()
    used = []
    real_audio, real_video, real_ar = wc.AudioProxy, wc.VideoProxy, wc.ARProxy

    def audio(c, eid, folder, *a, **k):
        used.append(("afx", c))
        assert c.alive(), eid
        if eid == "noise_and_echo_removal":           # NVIDIA's code takes this worker down
            crash(c)
            raise wc.WorkerError("the NVIDIA worker stopped with exit code 3221225477 (0xC0000005)")
        return real_audio(c, eid, folder, *a, **k)

    def video(c, folder, *a, **k):
        used.append(("vfx", c))
        assert c.alive()
        v = real_video(c, folder, *a, **k)
        crash(c)                                       # and this one goes down after loading
        return v

    def ar(c, folder, *a, **k):
        used.append(("ar", c))
        assert c.alive()
        return real_ar(c, folder, *a, **k)
    monkeypatch.setattr(wc, "AudioProxy", audio)
    monkeypatch.setattr(wc, "VideoProxy", video)
    monkeypatch.setattr(wc, "ARProxy", ar)
    r = runner.Run(tmp_path / "run", {"nvidia_afx_dir": str(rt / "afx"), "nvidia_vfx_dir": str(rt / "vfx"),
                                     "nvidia_ar_dir": str(rt / "ar")}, lambda m: None, launch=spec)
    st = r.run(stages=("environment", "gpu", "inference"))
    inf = st["stages"]["inference"]["details"]
    assert inf["noise_removal"]["status"] == inf["room_echo_removal"]["status"] == "not_hardware"
    assert inf["noise_and_echo_removal"]["status"] == "fail"
    assert inf["video"]["status"] == "fail"                                 # its worker went down
    assert "ar" not in inf and inf["ar_face_boxes"]["status"] == "not_hardware"
    assert len({id(c) for _, c in used}) == len(used) == 5                # a worker for each


# -- second run (1.1.7): a stack overflow in NVIDIA's load, and an empty NVIDIA log ------------------

def test_a_crash_is_reported_by_its_cause_and_what_was_loading():
    from openbroadcast.nvidia.worker.client import crash_summary
    log = ["worker 6008 listening", "14:58:11 loaded afx room_echo_removal in 27.7 s",
           "14:58:11 loading afx noise_and_echo_removal", "Windows fatal exception: stack overflow", "",
           "Current thread 0x00001590 (most recent call first):", '  File "launcher.py", line 7 in <module>']
    assert crash_summary(log) == "stack overflow in NVIDIA's code while loading afx noise_and_echo_removal"
    assert crash_summary(["worker 1 listening"]) == ""


def test_threads_that_call_nvidias_runtimes_get_a_large_stack(monkeypatch):
    """They had the executable's 1.9 MiB; NVIDIA's combined model overflowed it on an RX 9070 XT."""
    import inspect

    from openbroadcast.nvidia.worker import server
    sizes = []
    monkeypatch.setattr(server.threading, "stack_size", lambda n=None: sizes.append(n))
    server.large_stacks()
    assert sizes == [server.STACK_BYTES] and 64 << 20 <= server.STACK_BYTES < 256 << 20   # CPython's Windows limit

    def refuse(n=None):
        sizes.append(n)
        if n > 64 << 20:
            raise ValueError("size not valid")
    sizes.clear()
    monkeypatch.setattr(server.threading, "stack_size", refuse)
    server.large_stacks()                                # a refused size falls back, never ends the worker
    assert sizes == [server.STACK_BYTES, 64 << 20]
    main = inspect.getsource(server.main)                # before the first serving thread is started
    assert main.index("large_stacks()") < main.index("target=serve")


def test_a_run_from_another_version_is_not_continued(tmp_path, monkeypatch):
    """After the upgrade to 1.1.7, Start "continued" the 1.1.6 run: every stage was "done in an
    earlier run" and the old report was made again."""
    import json

    from openbroadcast.validation import runner
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    root = tmp_path / "latest"
    root.mkdir()
    (root / "state.json").write_text(json.dumps({"app": "OpenBroadcast 1.1.6", "stages": {"gpu": {"status": "pass"}}}))
    said = []
    r = runner.Run(root, {}, said.append)
    assert r.state["stages"] == {} and not r.done("gpu")
    assert any("1.1.6" in m for m in said)
    assert (tmp_path / "latest-1.1.6" / "state.json").is_file()         # kept aside, not lost
    r._save()
    assert runner.Run(root, {}, said.append).state["app"] == r.state["app"]   # the same version resumes


def test_nvidias_blur_is_not_reported_over_a_matte_of_openbroadcasts(monkeypatch):
    """GreenScreen fails, and for a while the matte is OpenBroadcast's. NVIDIA's blur over that matte
    was reported as NVIDIA's "GreenScreen matte, BackgroundBlur": a frame an open model cut out,
    under NVIDIA's name. The whole frame is OpenBroadcast's now, and its card says why."""
    from openbroadcast.core import engines
    from openbroadcast.video import effects as fx
    from openbroadcast.video import vision
    from openbroadcast.video.vision import VisionHub

    class Maxine:
        blurs = 0

        def matte(self, f, mode=0):
            raise RuntimeError("NVCV_ERR_CUDA")

        def blur(self, f, m, s):
            self.blurs += 1
            return f

        composite = remove = blur

        def close(self):
            pass
    hub = VisionHub()
    monkeypatch.setattr(hub, "segment", lambda frame, mode=None: np.ones(frame.shape[:2], np.float32))
    monkeypatch.setattr(vision, "refine_mask", lambda frame, m: m)
    hub.nvidia_requested = True
    hub.set_maxine(Maxine())
    for effect_id in ("background_blur", "background_remove"):
        eff = fx.create_effect(effect_id)
        eff.configure({"strength": 0.5})
        f = _frame()
        eff.process(f, hub.context(f))
        info = eff.engine_info(hub)
        assert info["engine"] == engines.OPEN and "GreenScreen failed" in info["fallback"], info
    assert hub.maxine.blurs == 0
