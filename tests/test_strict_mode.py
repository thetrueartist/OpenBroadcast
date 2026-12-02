"""NVIDIA only mode is strict: no OpenBroadcast model runs in it, whatever fails (the packaged list of
NVIDIA's builds, runtime discovery, the worker's start, a call mid-stream). Every open-model entry
point is replaced here by a trap that fails the test if it is reached."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from openbroadcast import nvidia
from openbroadcast.audio import effects as afx
from openbroadcast.core import catalog, engines, modes
from openbroadcast.setup import components
from openbroadcast.setup import nvidia_runtimes as nvrt
from openbroadcast.video import effects as vfx
from openbroadcast.video import vision


class OpenModelRan(AssertionError):
    pass


RAN: list = []


def _trap(what):
    def trap(*a, **k):
        RAN.append(what)                       # recorded too: the effect runner catches exceptions
        raise OpenModelRan(f"an open model ran in NVIDIA only mode: {what}")
    return trap


@pytest.fixture
def traps(monkeypatch):
    """Every way an OpenBroadcast model can start, made to fail the test (checked after it)."""
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    RAN.clear()
    monkeypatch.setattr(afx, "_open_effect", _trap("audio effect"))
    for name in ("Segmenter", "FaceDetector", "FaceMesh"):
        monkeypatch.setattr(vision, name, _trap(name))
    monkeypatch.setattr(vfx, "AIUpscaler", _trap("AIUpscaler"))
    monkeypatch.setattr(vfx.FrameInterpolator, "interpolate", _trap("frame interpolation"))
    yield RAN
    nvidia.set_factories()
    assert RAN == [], f"open models ran in NVIDIA only mode: {RAN}"


class _FailingService:
    """The NVIDIA worker as the engine sees it when its start failed."""
    detail = "the bundled ZLUDA is missing (C:\\...\\zluda.exe); reinstall OpenBroadcast"

    def _fail(self, *a):
        from openbroadcast.nvidia.worker.client import WorkerError
        raise WorkerError(self.detail)

    audio = video = ar = _fail


class _BrokenMaxine:
    """NVIDIA's video and AR runtimes loaded, every call failing (a translation or ZLUDA fault)."""
    SUPERRES_SCALES = (4 / 3, 1.5, 2.0, 3.0, 4.0)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def call(*a, **k):
            raise RuntimeError(f"{name}: CUDA_ERROR_ILLEGAL_ADDRESS")
        return call

    def close(self):
        pass


def _frame():
    rng = np.random.default_rng(5)
    f = np.full((120, 160, 3), 100, np.uint8)
    f[30:90, 50:110] = rng.integers(40, 220, (60, 60, 3), dtype=np.uint8)
    return f


def _strict_runner(maxine=None, why="NVIDIA's runtimes are not set up"):
    from openbroadcast.video.pipeline import EffectRunner
    r = EffectRunner(realtime=True)
    r.hub.nvidia_requested = True
    r.hub.strict = True
    r.hub.maxine = maxine
    r.hub.maxine_ar = maxine
    r.hub.maxine_unavailable = r.hub.maxine_ar_unavailable = None if maxine else why
    return r


ALL_CAMERA = [e for e in catalog.CAMERA_PIPELINE_ORDER if e != "video_frame_generation"]


# -- the packaged list of NVIDIA's builds ------------------------------------------------------------
@pytest.fixture
def no_build_list(monkeypatch, tmp_path):
    monkeypatch.setattr(nvrt, "MANIFEST_PATH", tmp_path / "nvidia_runtimes.json")
    nvrt.manifest.cache_clear()
    yield
    nvrt.manifest.cache_clear()


def test_a_missing_build_list_is_reported_not_crashed(no_build_list, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(nvrt, "_user_folders", lambda: [])
    with pytest.raises(nvrt.ManifestMissing, match="reinstall OpenBroadcast"):
        nvrt.manifest()
    r = components.report({})
    assert r.manifest_error and "reinstall OpenBroadcast" in r.manifest_error
    assert r.manifest_error in r.problems and not any(r.runtimes.values())


def test_a_damaged_build_list_is_reported_too(no_build_list):
    nvrt.MANIFEST_PATH.write_text(json.dumps({"runtimes": {"afx": []}}), encoding="utf-8")
    with pytest.raises(nvrt.ManifestMissing):
        nvrt.manifest()


def test_the_self_test_reports_a_missing_build_list(no_build_list, capsys):
    from openbroadcast.__main__ import _selftest
    _selftest()
    rep = json.loads(capsys.readouterr().out)
    assert str(rep["compatibility_layer"]["nvidia_builds"]).startswith("failed: ManifestMissing")


def test_the_shipped_build_list_loads():
    nvrt.manifest.cache_clear()
    assert set(nvrt.manifest()) == {"afx", "vfx", "ar"}


# -- the worker failed to start ----------------------------------------------------------------------
def test_a_failed_worker_start_runs_no_open_model_for_audio(traps):
    svc = _FailingService()
    nvidia.set_factories(audio=svc.audio, video=svc.video, ar=svc.ar)
    for section in (catalog.MICROPHONE, catalog.SPEAKER):
        chain = afx.AudioChain(section, allow_download=False, engine="nvidia", strict=True)
        chain.update({s.id: {} for s in catalog.effects_for(section)})
        x = (0.1 * np.sin(np.arange(480) * 0.05)).astype(np.float32)
        assert np.array_equal(chain.process(x), x)
        for eid, i in chain.backend_info().items():
            assert i["engine"] == engines.FAILED, (eid, i)


def test_a_failed_worker_start_runs_no_open_model_for_video(traps):
    svc = _FailingService()
    nvidia.set_factories(audio=svc.audio, video=svc.video, ar=svc.ar)
    vfx_engine, why = nvidia.load_video_engine("nvidia", None)
    ar_engine, why_ar = nvidia.load_ar_engine("nvidia", None)
    assert vfx_engine is None and ar_engine is None and "bundled ZLUDA is missing" in why
    r = _strict_runner(None, why)
    r.update({e: {} for e in ALL_CAMERA})
    f = _frame()
    out, _ = r.process(f.copy())
    assert np.array_equal(out, f)
    info = r.engine_info()
    assert set(info) == set(ALL_CAMERA)
    assert all(i["engine"] == engines.FAILED for i in info.values()), info


def test_a_worker_that_fails_to_start_is_reported_as_failed():
    from openbroadcast.nvidia.worker.client import WorkerError
    from openbroadcast.nvidia.worker.service import NvidiaService

    def launch():
        raise WorkerError("the bundled ZLUDA is missing; reinstall OpenBroadcast")
    svc = NvidiaService(launch, lambda: {"afx": "C:/rt/afx", "vfx": None, "ar": None})
    svc.ensure_started()
    deadline = time.monotonic() + 10
    while svc.state == "starting" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert svc.state == "failed" and "bundled ZLUDA is missing" in svc.detail
    with pytest.raises(WorkerError):
        svc.audio("noise_removal")


# -- NVIDIA's runtime loaded but failing -------------------------------------------------------------
def test_every_camera_effect_refuses_rather_than_running_an_open_model(traps):
    """NVIDIA's runtimes loaded, every call failing: nothing falls back, the GreenScreen failure
    included (it used to bring in OpenBroadcast's segmentation)."""
    r = _strict_runner(_BrokenMaxine())
    r.update({e: {} for e in ALL_CAMERA})
    f = _frame()
    for _ in range(3):
        out, _ = r.process(f.copy())
        assert np.array_equal(out, f)
    info = r.engine_info()
    assert all(i["engine"] == engines.FAILED for i in info.values()), info


def test_the_vision_models_refuse_in_nvidia_only_mode(traps):
    hub = vision.VisionHub()
    hub.nvidia_requested = hub.strict = True
    f = _frame()
    for call in (lambda: hub.segment(f, "quality"), lambda: hub.faces(f),
                 lambda: hub.mesh(f, vision.Face(np.zeros(4, np.float32), np.zeros((5, 2), np.float32), 1.0))):
        with pytest.raises(engines.StrictRefusal):
            call()


def test_frame_generation_does_not_run_in_nvidia_only_mode(traps):
    from openbroadcast.video.pipeline import VideoPipeline
    p = VideoPipeline()
    p.runner.hub.nvidia_requested = True
    p.runner.hub.strict = True
    p.set_effects({"video_frame_generation": {"multiplier": 2, "model": "balanced"}})
    assert p.framegen is None
    info = p.framegen_engine_info()
    assert info["engine"] == engines.FAILED and "no frame generation runtime" in info["error"]
    p.runner.hub.strict = False                              # NVIDIA preferred: it runs, disclosed
    assert p.framegen and p.framegen_engine_info()["engine"] == engines.OPEN
    assert p.framegen_engine_info()["fallback"]


def test_files_are_not_processed_in_nvidia_only_mode(tmp_path):
    from types import SimpleNamespace
    from openbroadcast.files.processor import FileError, FileProcessor
    settings = {"inference_mode": modes.NVIDIA_ONLY}
    engine = SimpleNamespace(state=SimpleNamespace(settings=lambda: settings))
    fp = FileProcessor(engine)
    (tmp_path / "a.wav").write_bytes(b"RIFF")
    with pytest.raises(FileError) as e:
        fp.submit(str(tmp_path / "a.wav"), [{"effectId": "noise_removal"}])
    assert e.value.code == -33004 and "NVIDIA only mode" in str(e.value)


def test_nvidia_preferred_still_discloses_its_fallbacks(monkeypatch):
    """The traps above are specific to NVIDIA only: in NVIDIA preferred mode an open model may run,
    and says why."""
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    chain = afx.AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia", strict=False)
    chain.update({"noise_removal": {"strength": 1.0}})
    i = chain.backend_info()["noise_removal"]
    assert i["engine"] == engines.OPEN and i["fallback"]
