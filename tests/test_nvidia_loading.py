"""NVIDIA's models are loaded without the camera or the interface waiting for them, and a failure
of NVIDIA's engine is temporary.

On an RX 9070 XT, 1.1.19 stopped the camera for 37 to 52 s at the first use of each NVIDIA video
effect (the video thread made the call that loaded the model), made every effect run on
OpenBroadcast's models for the first two and a half minutes (three audio models were loaded before
anything else was available), and after one failed call used OpenBroadcast's segmentation for the
rest of the session. The worker here is the test stand-in: these tests are about who waits for what,
not about inference.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from openbroadcast.core import engines
from openbroadcast.nvidia.worker import client as wc
from openbroadcast.nvidia.worker.client import ARProxy, LaunchSpec, Loading, VideoProxy, WorkerClient, WorkerError, default_command
from openbroadcast.video import effects as vfx
from openbroadcast.video import vision
from openbroadcast.video.pipeline import EffectRunner

ROOT = Path(__file__).resolve().parents[1]
LOAD = 0.6            # seconds the stand-in takes to "load a model"


@pytest.fixture
def client(tmp_path):
    spec = LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT),
                                          "OPENBROADCAST_WORKER_FAKE_LOAD": str(LOAD)}, str(ROOT))
    c = WorkerClient(spec, tmp_path / "worker.log")
    c.start(timeout=60)
    yield c
    c.stop()


def _frame(h=72, w=128, seed=1):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def _until(fn, timeout=30.0):
    """fn()'s result once it stops saying Loading."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return fn()
        except Loading:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.02)


def test_a_live_call_does_not_wait_for_the_model(client):
    v = VideoProxy(client, "unused", wait_for_loads=False)
    f = _frame()
    t0 = time.perf_counter()
    with pytest.raises(Loading, match="GreenScreen"):
        v.matte(f)
    assert time.perf_counter() - t0 < LOAD / 3            # the load went on without the caller
    assert v.loading() == "GreenScreen"
    # while it loads, every call on the connection says so at once: nothing queues up behind the load
    t0 = time.perf_counter()
    for _ in range(5):
        with pytest.raises(Loading):
            v.denoise(f, 1.0)
    assert time.perf_counter() - t0 < LOAD / 3
    m = _until(lambda: v.matte(f))
    assert m.shape == f.shape[:2] and v.loading() is None
    t0 = time.perf_counter()
    v.matte(f)                                             # loaded: answered within a frame
    assert time.perf_counter() - t0 < LOAD / 3
    v.close()


def test_the_load_uses_its_own_copy_of_the_frame(client):
    """The caller's frame is the camera's buffer and changes under the load."""
    v = VideoProxy(client, "unused", wait_for_loads=False)
    f = _frame()
    with pytest.raises(Loading):
        v.denoise(f, 1.0)
    f[:] = 0                                               # the camera moves on
    out = _until(lambda: v.denoise(f, 1.0))
    assert np.array_equal(out, f // 2)
    v.close()


def test_a_setting_that_needs_another_model_loads_it_in_the_background_too(client):
    v = VideoProxy(client, "unused", wait_for_loads=False)
    f = _frame()
    _until(lambda: v.matte(f, 0))
    with pytest.raises(Loading):                           # the other GreenScreen model
        v.matte(f, 1)
    _until(lambda: v.matte(f, 1))
    t0 = time.perf_counter()
    v.matte(f, 0)
    v.matte(f, 1)                                          # both stay known: no load on going back
    assert time.perf_counter() - t0 < LOAD / 3
    with pytest.raises(Loading):                           # another frame size is another load
        v.matte(_frame(36, 64))
    v.close()


def test_a_chain_needs_every_model_of_its_steps(client):
    v = VideoProxy(client, "unused", wait_for_loads=False)
    f = _frame()
    steps = [("denoise", {"strength": 1.0}), ("matte", {"mode": 0}), ("blur", {"strength": 0.5})]
    with pytest.raises(Loading, match="Denoising, GreenScreen"):
        v.chain(f, steps)
    out, _ = _until(lambda: v.chain(f, steps))
    assert out.shape == f.shape
    # what the chain loaded, the single calls have too
    t0 = time.perf_counter()
    v.matte(f, 0)
    v.denoise(f, 1.0)
    assert time.perf_counter() - t0 < LOAD / 3
    v.close()


def test_a_caller_that_is_not_live_waits_for_the_load(client):
    """The hardware test and anything that is not the live camera: the call returns the result."""
    v = VideoProxy(client, "unused")
    f = _frame()
    t0 = time.perf_counter()
    assert v.matte(f).shape == f.shape[:2]
    assert time.perf_counter() - t0 >= LOAD * 0.9
    a = ARProxy(client, "unused")
    assert a.face_boxes(f) == [(10.0, 20.0, 30.0, 40.0)]
    v.close()
    a.close()


def test_a_load_that_fails_is_reported_and_tried_again_later(client, monkeypatch):
    v = VideoProxy(client, "unused", wait_for_loads=False)
    f = _frame()
    with pytest.raises(Loading):
        v.matte(f, 7)                                      # the stand-in has no model for mode 7
    deadline = time.monotonic() + 30
    while True:
        try:
            v.matte(f, 7)
        except Loading:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        except WorkerError as e:
            assert "no model for mode 7" in str(e)
            break
    for _ in range(3):                                     # not loaded again with every frame
        with pytest.raises(WorkerError, match="no model for mode 7"):
            v.matte(f, 7)
    assert v.loading() is None
    monkeypatch.setattr(wc, "RETRY_LOAD_AFTER", 0.0)       # ... but again after a while
    with pytest.raises(Loading):
        v.matte(f, 7)
    _until(lambda: v.matte(f, 0))                          # and the connection still works
    v.close()


def test_a_background_picture_is_sent_once(client):
    v = VideoProxy(client, "unused")
    f, bg = _frame(), _frame(seed=2)
    steps = [("matte", {"mode": 0}), ("composite", {})]
    sent = []
    real = v.ch.call

    def call(oid, method, arrays=(), *a, **k):
        sent.append(len(arrays))
        return real(oid, method, arrays, *a, **k)
    monkeypatch_call = pytest.MonkeyPatch()
    monkeypatch_call.setattr(v.ch, "call", call)
    try:
        for _ in range(3):
            out, _ = v.chain(f, steps, background=bg)
            assert np.array_equal(out, bg)                 # the stand-in's composite is the background
        assert sent == [2, 1, 1]                           # the picture went with the first frame only
        other = _frame(seed=3)
        out, _ = v.chain(f, steps, background=other)       # another picture is sent
        assert np.array_equal(out, other) and sent[-1] == 2
    finally:
        monkeypatch_call.undo()
    v.close()


def test_the_worker_accounts_for_its_frames(client):
    v = VideoProxy(client, "unused")
    f = _frame()
    for _ in range(4):
        v.denoise(f, 1.0)
    st = v.stats()
    assert st["frames"] == 4 and "upload" in st
    assert v.stats()["frames"] == 0
    v.close()


# -- the pipeline --------------------------------------------------------------------------------------

class _Maxine:
    """NVIDIA's video engine as the pipeline sees it: loading for the first `loading` calls, then
    working, or failing while `broken`."""
    SUPERRES_SCALES = (4 / 3, 1.5, 2.0, 3.0, 4.0)

    def __init__(self, loading=0):
        self.loading_calls = loading
        self.broken = False
        self.calls: list = []

    def _gate(self, name):
        self.calls.append(name)
        if self.broken:
            raise RuntimeError(f"{name}: CUDA_ERROR_LAUNCH_FAILED")
        if self.loading_calls > 0:
            self.loading_calls -= 1
            raise Loading("loading NVIDIA's GreenScreen (1 s)")

    def matte(self, frame, mode=0):
        self._gate("matte")
        return np.full(frame.shape[:2], 1.0, np.float32)

    def blur(self, frame, matte, strength):
        self._gate("blur")
        return np.full_like(frame, 7)

    def denoise(self, frame, strength):
        self._gate("denoise")
        return np.full_like(frame, 9)

    def chain(self, frame, steps, background=None, want_matte=False):
        self._gate("chain")
        return np.full_like(frame, 7), None

    def close(self):
        pass


def _runner(maxine, strict: bool, monkeypatch) -> EffectRunner:
    r = EffectRunner(realtime=True)
    r.hub.nvidia_requested, r.hub.strict = True, strict
    r.hub.maxine = maxine
    # OpenBroadcast's own segmentation, as a constant matte (no model files in the tests)
    monkeypatch.setattr(r.hub, "segment", lambda frame, mode: (_ for _ in ()).throw(engines.StrictRefusal("strict"))
                        if strict else np.full((18, 32), 0.5, np.float32))
    return r


def test_while_nvidias_model_loads_the_open_one_runs_and_then_nvidias_takes_over(monkeypatch):
    """NVIDIA preferred: the effect is on from the first frame, on OpenBroadcast's model, says that
    NVIDIA's is loading, and NVIDIA's runs once it is in. The engine is never dropped."""
    m = _Maxine(loading=6)
    r = _runner(m, False, monkeypatch)
    r.update({"background_blur": {"strength": 0.7}})
    f = _frame()
    out, _ = r.process(f.copy())
    info = r.engine_info()["background_blur"]
    assert info["engine"] == engines.OPEN and "GreenScreen" in info["loading"]
    assert engines.describe(info)[1] == "loading"
    assert not np.array_equal(out, f)                      # blurred by OpenBroadcast's meanwhile
    assert r.hub.maxine is m
    for _ in range(4):
        out, _ = r.process(f.copy())
    info = r.engine_info()["background_blur"]
    assert info["engine"] == engines.NVIDIA and not info.get("loading"), info
    assert np.all(out == 7)


def test_in_nvidia_only_mode_the_frame_passes_while_the_model_loads(monkeypatch):
    m = _Maxine(loading=4)
    r = _runner(m, True, monkeypatch)
    r.update({"background_blur": {"strength": 0.7}, "video_noise_removal": {"strength": 1.0}})
    f = _frame()
    out, _ = r.process(f.copy())
    assert np.array_equal(out, f)                          # nothing substitutes for NVIDIA's model
    info = r.engine_info()
    assert all(i["engine"] == engines.FAILED and i["loading"] for i in info.values()), info
    assert engines.describe(info["background_blur"])[1] == "loading"
    for _ in range(4):
        out, _ = r.process(f.copy())
    assert all(i["engine"] == engines.NVIDIA for i in r.engine_info().values()), r.engine_info()
    assert np.all(out == 7)


def test_a_failure_of_nvidias_engine_is_tried_again(monkeypatch):
    """One failed call does not put the effect on OpenBroadcast's model for the rest of the session."""
    m = _Maxine()
    r = _runner(m, False, monkeypatch)
    r.update({"background_blur": {"strength": 0.7}})
    f = _frame()
    r.process(f.copy())
    assert r.engine_info()["background_blur"]["engine"] == engines.NVIDIA
    m.broken = True
    out, _ = r.process(f.copy())
    info = r.engine_info()["background_blur"]
    assert info["engine"] == engines.OPEN and "CUDA_ERROR_LAUNCH_FAILED" in info["fallback"], info
    assert r.hub.maxine is m                               # still there
    n = len(m.calls)
    for _ in range(5):
        r.process(f.copy())
    assert len(m.calls) == n                               # and not hammered with every frame meanwhile
    m.broken = False
    monkeypatch.setattr(EffectRunner, "RETRY_AFTER", 0.0)
    monkeypatch.setattr(vfx.VideoEffect, "RETRY_AFTER", 0.0)
    out, _ = r.process(f.copy())
    assert r.engine_info()["background_blur"]["engine"] == engines.NVIDIA
    assert np.all(out == 7)


def test_the_matte_goes_back_to_nvidias_after_a_failure(monkeypatch):
    """The matte other effects share: after a failed GreenScreen call OpenBroadcast's segmentation
    stands in, NVIDIA's is left alone for a while, and is then asked again. 1.1.19 never asked
    again."""
    monkeypatch.setattr(vision.VisionHub, "RETRY_AFTER", 0.2)
    m = _Maxine()
    hub = vision.VisionHub()
    hub.nvidia_requested = True
    hub.maxine = m
    monkeypatch.setattr(hub, "segment", lambda frame, mode: np.full((18, 32), 0.5, np.float32))
    f = _frame()
    ctx = hub.context(f)
    assert np.all(ctx.mask() == 1.0) and ctx.mask_from_nvidia
    m.broken = True
    ctx = hub.context(f)
    assert not np.all(ctx.mask() == 1.0) and not ctx.mask_from_nvidia        # OpenBroadcast's, for now
    assert hub.maxine is m and "CUDA_ERROR_LAUNCH_FAILED" in hub.matte_failed
    m.broken = False
    n = len(m.calls)
    ctx = hub.context(f)
    ctx.mask()
    assert len(m.calls) == n and not ctx.mask_from_nvidia                    # not asked with every frame
    time.sleep(0.25)
    ctx = hub.context(f)
    assert np.all(ctx.mask() == 1.0) and ctx.mask_from_nvidia                # asked again, and back
    assert hub.matte_failed is None


def test_a_background_effect_alone_is_one_call(monkeypatch):
    """Blur on its own is a matte and a blur: one chain call, not a call for each with the frame
    uploaded twice."""
    m = _Maxine()
    r = _runner(m, True, monkeypatch)
    r.update({"background_blur": {"strength": 0.7}})
    f = _frame()
    for _ in range(3):
        r.process(f.copy())
    assert m.calls == ["chain"] * 3
    assert r.engine_info()["background_blur"]["engine"] == engines.NVIDIA


def test_noise_removal_alone_is_still_one_call(monkeypatch):
    m = _Maxine()
    r = _runner(m, True, monkeypatch)
    r.update({"video_noise_removal": {"strength": 1.0}})
    r.process(_frame())
    assert m.calls == ["denoise"]


# -- audio ---------------------------------------------------------------------------------------------

def test_while_the_combined_audio_model_loads_the_single_ones_are_not_loaded(monkeypatch):
    """Noise and echo removal together use NVIDIA's combined model. While it loads, the two effects
    wait for it: asking for the two single models as well would load three models to use one."""
    from openbroadcast import nvidia
    from openbroadcast.audio import effects as afx
    from openbroadcast.core import catalog
    asked: list = []

    def factory(effect_id):
        asked.append(effect_id)
        raise Loading(f"loading NVIDIA's {effect_id.replace('_', ' ')} model")
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    nvidia.set_factories(audio=factory)
    try:
        chain = afx.AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia", strict=True)
        chain.update({"noise_removal": {"strength": 1.0}, "room_echo_removal": {"strength": 1.0}})
        assert asked == ["noise_and_echo_removal"]
        info = chain.backend_info()
        assert set(info) == {"noise_removal", "room_echo_removal"}
        assert all(i["engine"] == engines.FAILED and "noise and echo" in i["loading"] for i in info.values()), info
        x = np.ones(480, np.float32)
        assert np.array_equal(chain.process(x), x)         # NVIDIA only: passes unchanged meanwhile
    finally:
        nvidia.set_factories()


def test_the_camera_loop_logs_its_timings_and_engines(monkeypatch, caplog):
    """A line in the application's log, which a hardware test export includes: the camera's mode,
    what it delivers and what the effects keep up with, each effect's time and engine, and the
    worker's account of its frames."""
    import logging
    from openbroadcast.video.pipeline import VideoPipeline

    class Maxine(_Maxine):
        def stats(self):
            return {"frames": 30, "upload": 0.4, "GreenScreen": 3.2, "download": 5.1}
    p = VideoPipeline()
    p.runner.hub.nvidia_requested = True
    p.runner.hub.maxine = Maxine()
    monkeypatch.setattr(p.runner.hub, "segment", lambda frame, mode: np.full((18, 32), 0.5, np.float32))
    p.runner.update({"background_blur": {"strength": 0.7}})
    p.runner.process(_frame())
    p.capture.width, p.capture.height, p.capture.fps, p.capture.measured_fps = 1280, 720, 30.0, 29.7
    p.stats.update(inFps=29.5, outFps=29.5, procMs=12.3)
    with caplog.at_level(logging.INFO, logger="openbroadcast.video.pipeline"):
        p._log_timings()
    line = caplog.records[-1].getMessage()
    assert "camera 1280x720@30: 29.7 fps delivered, 29.5 fps in, 29.5 fps out, 12.3 ms a frame" in line
    assert "background_blur" in line and "[nvidia-maxine]" in line
    assert "NVIDIA worker, ms a frame: video frames 30, upload 0.4, GreenScreen 3.2, download 5.1" in line
    p.bypass = True                                        # nothing to say with the effects off
    n = len(caplog.records)
    p._log_timings()
    assert len(caplog.records) == n


def test_closing_does_not_wait_for_a_model_that_is_loading(client):
    """Leaving the application, or changing engine, while a model loads: the proxy is closed at
    once, and the worker is still there for the next one."""
    v = VideoProxy(client, "unused", wait_for_loads=False)
    with pytest.raises(Loading):
        v.matte(_frame())
    t0 = time.perf_counter()
    v.close()
    assert time.perf_counter() - t0 < LOAD / 3
    w = VideoProxy(client, "unused")
    assert w.denoise(_frame(), 1.0).shape == (72, 128, 3)
    w.close()


# -- 1.1.20 on an RX 9070 XT: a call behind another effect's load ended the worker ------------------

@pytest.fixture
def busy_client(tmp_path):
    """A worker in which, as under ZLUDA on a GPU, a call waits while another connection loads."""
    spec = LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT),
                                          "OPENBROADCAST_WORKER_FAKE_LOAD": "1.5",
                                          "OPENBROADCAST_WORKER_FAKE_BUSY": "1"}, str(ROOT))
    c = WorkerClient(spec, tmp_path / "worker.log")
    c.start(timeout=60)
    yield c
    c.stop()


def test_a_call_behind_another_effects_load_does_not_end_the_worker(busy_client, monkeypatch):
    """Auto frame was running on NVIDIA's face detection; background blur was switched on and its
    model began to load; a face detection call waited behind it for more than the three seconds a
    frame may take, and the worker was ended with every model in it. A call that is behind a load
    is given up after a moment and asked again later; the worker is left alone."""
    monkeypatch.setattr(wc, "FRAME_TIMEOUT", 0.5)          # less than the load: 1.1.20 ended the worker here
    a = ARProxy(busy_client, "unused", wait_for_loads=False, frame_timeout=0.5)
    v = VideoProxy(busy_client, "unused", wait_for_loads=False, frame_timeout=0.5)
    f = _frame()
    assert _until(lambda: a.face_boxes(f)) == [(10.0, 20.0, 30.0, 40.0)]     # face detection is loaded
    pid = busy_client.proc.pid
    with pytest.raises(Loading):
        v.matte(f)                                         # blur's model starts loading: 1.5 s
    time.sleep(0.1)
    t0 = time.perf_counter()
    with pytest.raises(Loading):
        a.face_boxes(f)                                    # behind the load
    assert time.perf_counter() - t0 < 0.3                  # given up after a moment, not after the frame's limit
    t0 = time.perf_counter()
    for _ in range(5):                                     # and not asked again with every frame
        with pytest.raises(Loading):
            a.face_boxes(f)
    assert time.perf_counter() - t0 < 0.05
    assert busy_client.alive() and busy_client.loading()
    assert _until(lambda: v.matte(f)).shape == f.shape[:2]                   # the load finishes
    assert _until(lambda: a.face_boxes(f)) == [(10.0, 20.0, 30.0, 40.0)]     # and face detection answers again
    assert busy_client.alive() and busy_client.proc.pid == pid               # the same worker throughout
    a.close()
    v.close()


def test_a_worker_that_never_answers_is_ended_but_not_for_being_late(tmp_path, monkeypatch):
    """A call that is not answered within its time is late: it is given up and its answer dropped
    when it comes. A worker that has owed an answer for STUCK_AFTER with nothing loading is stuck,
    and that one is ended (here after a second; the application gives it thirty)."""
    monkeypatch.setattr(wc, "STUCK_AFTER", 1.0)
    spec = LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT)}, str(ROOT))
    c = WorkerClient(spec, tmp_path / "worker.log")
    c.start(timeout=60)
    lost = []
    c.on_lost = lost.append
    try:
        p = wc.AudioProxy(c, "noise_removal", "unused", call_timeout=0.3)
        time.sleep(2.1)                                    # its own load is over
        assert not c.loading()
        t0 = time.monotonic()
        with pytest.raises(Loading, match="has not answered within"):         # late: given up, the worker left alone
            p.ch.call(p.id, "configure", [], {"hang": True}, 0.3, busy_timeout=0.05)
        assert c.alive() and p.ch.owed and lost == []
        with pytest.raises(WorkerError, match="did not answer configure for") as e:
            while time.monotonic() - t0 < 10:
                try:
                    p.process(np.zeros(480, np.float32))
                except Loading:
                    assert c.alive() or time.monotonic() - t0 >= 1.0
                    time.sleep(0.05)
        assert not isinstance(e.value, Loading)
        assert 1.0 <= time.monotonic() - t0 < 5
        assert c.proc.wait(5) is not None
        assert lost == [c]                                 # whoever starts a new one is told, once
        assert c.failure().startswith("the NVIDIA worker was stopped: the NVIDIA worker did not answer configure for")
    finally:
        c.stop()


def test_a_worker_that_hangs_while_a_load_was_ending_is_ended_once_nothing_loads(tmp_path, monkeypatch):
    """A call given up as "behind a load" is not forgotten: when no load has been in progress for
    STUCK_AFTER and its answer still has not come, the worker is stuck."""
    monkeypatch.setattr(wc, "STUCK_AFTER", 1.0)
    spec = LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT)}, str(ROOT))
    c = WorkerClient(spec, tmp_path / "worker.log")
    c.start(timeout=60)
    try:
        p = wc.AudioProxy(c, "noise_removal", "unused", call_timeout=0.5)
        assert c.loading()                                 # its load ended a moment ago
        with pytest.raises(Loading):
            p.ch.call(p.id, "configure", [], {"hang": True}, 0.5, busy_timeout=0.05)
        assert c.alive() and p.ch.owed
        deadline = time.monotonic() + 10
        with pytest.raises(WorkerError, match="did not answer configure for") as e:
            while time.monotonic() < deadline:
                try:
                    p.process(np.zeros(480, np.float32))
                except Loading:
                    time.sleep(0.05)
        assert not isinstance(e.value, Loading)
        assert c.proc.wait(5) is not None
    finally:
        c.stop()


# -- 1.1.21 on an RX 9070 XT: a block of audio behind another effect's first frames ended the worker

@pytest.fixture
def warming_client(tmp_path):
    """A worker in which the first frame through a model that has just loaded takes 1.5 s, and
    every other call waits meanwhile: nothing is loading, and the worker is not stuck."""
    spec = LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT),
                                          "OPENBROADCAST_WORKER_FAKE_LOAD": "0.2",
                                          "OPENBROADCAST_WORKER_FAKE_BUSY": "1",
                                          "OPENBROADCAST_WORKER_FAKE_WARMUP": "1.5"}, str(ROOT))
    c = WorkerClient(spec, tmp_path / "worker.log")
    c.start(timeout=60)
    yield c
    c.stop()


def test_a_block_of_audio_behind_another_effects_first_frames_does_not_end_the_worker(warming_client):
    """Six times in a morning: an effect was switched on, its model loaded, and within two seconds
    "the NVIDIA worker did not answer process within 0.5 s; stopping the worker". The audio effect
    had waited half a second behind the new model's first frames. The worker was ended, started
    again, and every effect loaded its model again. The block is late, not lost."""
    c = warming_client
    audio = wc.AudioProxy(c, "noise_removal", "unused")              # the application's own limits
    v = VideoProxy(c, "unused")
    f, block = _frame(), np.ones(480, np.float32)
    assert np.allclose(audio.process(block), 0.5)
    assert v.matte(f).shape == f.shape[:2]                           # the model loads (0.2 s)
    time.sleep(2.1)                                                  # and nothing is loading any more
    assert not c.loading()
    pid = c.proc.pid
    first_frame = threading.Thread(target=v.matte, args=(f,))        # its first frame: 1.5 s on the GPU
    first_frame.start()
    time.sleep(0.2)
    t0 = time.perf_counter()
    with pytest.raises(Loading, match="has not answered within"):
        audio.process(block)                                         # waits its half second, and gives up
    assert 0.4 < time.perf_counter() - t0 < 1.0
    for _ in range(20):                                              # the next blocks do not wait at all
        t = time.perf_counter()
        with pytest.raises(Loading):
            audio.process(block)
        assert time.perf_counter() - t < 0.05
    assert c.alive() and c.proc.pid == pid and not c._stopped_why
    first_frame.join(10)
    assert np.allclose(_until(lambda: audio.process(block)), 0.5)    # answered again, by the same worker
    assert c.alive() and c.proc.pid == pid and not audio.ch.broken
    assert v.matte(f).shape == f.shape[:2] and v.loaded((v._needs_matte(f, 0),))   # nothing loaded again
    audio.close()
    v.close()


def test_a_model_asked_for_while_an_answer_is_owed_waits_for_it_and_loads(warming_client, caplog):
    """"NVIDIA's GreenScreen did not load after 0.0 s: NVIDIA's runtime is loading a model": a load
    that found an answer still owed on its connection failed on the spot, and the effect ran on
    OpenBroadcast's model for the next half minute. A load is in no hurry: it waits."""
    c = warming_client
    v = VideoProxy(c, "unused", wait_for_loads=False, frame_timeout=0.3)
    f = _frame()
    with pytest.raises(Loading):
        v.matte(f)                                                   # loads in the background
    deadline = time.monotonic() + 30
    while not v.loaded((v._needs_matte(f, 0),)) and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(2.1)                                                  # loaded, and nothing is loading
    with pytest.raises(Loading, match="has not answered within"):
        v.matte(f)                                                   # its first frame is late: owed
    assert v.ch.owed
    with caplog.at_level("WARNING"):
        out = _until(lambda: v.denoise(f, 1.0))                      # another model, on the same connection
    assert out.shape == f.shape
    assert v._failed == {} and not any("did not load" in r.getMessage() for r in caplog.records)
    assert c.alive() and not c._stopped_why
    v.close()


# -- found by review before 1.1.22 --------------------------------------------------------------------

def test_an_audio_effects_settings_made_while_an_answer_is_owed_are_kept_and_sent(warming_client):
    """Settings and a reset given to an audio effect whose connection still owes it an answer were
    told to come back later, as a block of audio is, and whoever configures an effect does not
    come back: they are kept, and go before the next block that gets through."""
    c = warming_client
    audio = wc.AudioProxy(c, "noise_removal", "unused")
    v = VideoProxy(c, "unused")
    f, block = _frame(), np.ones(480, np.float32)
    assert np.allclose(audio.process(block), 0.5)
    assert v.matte(f).shape == f.shape[:2]
    time.sleep(2.1)
    first_frame = threading.Thread(target=v.matte, args=(f,))        # 1.5 s during which nothing else is answered
    first_frame.start()
    time.sleep(0.2)
    with pytest.raises(Loading):
        audio.process(block)
    assert audio.ch.owed
    t0 = time.perf_counter()
    audio.configure({"strength": 0.4})                               # neither raises, neither waits
    audio.reset()
    assert time.perf_counter() - t0 < 0.2
    assert list(audio._unsent) == ["configure", "reset"] and audio.params == {"strength": 0.4}
    first_frame.join(10)
    assert np.allclose(_until(lambda: audio.process(block)), 0.2)    # the settings went before the block
    assert audio._unsent == {} and c.alive()
    audio.close()
    v.close()


def test_the_microphones_effect_survives_a_rebuild_while_its_answer_is_owed(tmp_path):
    """The microphone's noise removal ran on NVIDIA's model; another model began to load in the
    same process, and a block of audio was given up behind it. When the load ended the effects were
    rebuilt (as after every load): the effect's proxy went back to the service still owing that
    answer, was handed out again, and its settings were refused as "loading". The rebuild failed,
    the chain was left empty, and the microphone passed unprocessed while its card said NVIDIA."""
    from openbroadcast import nvidia
    from openbroadcast.audio import effects as afx
    from openbroadcast.core import catalog
    from openbroadcast.nvidia.worker.service import NvidiaService
    spec = lambda: LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT),   # noqa: E731
                                                  "OPENBROADCAST_WORKER_FAKE_LOAD": "1.5",
                                                  "OPENBROADCAST_WORKER_FAKE_BUSY": "1"}, str(ROOT))
    svc = NvidiaService(spec, lambda: {"afx": "unused", "vfx": "unused", "ar": None},
                        log_path=tmp_path / "worker.log", separate=False)
    enabled = {"noise_removal": {"strength": 1.0}}
    f, block = _frame(), np.ones(480, np.float32)
    chain = afx.AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia", strict=True)
    nvidia.set_factories(audio=svc.audio)
    try:
        svc.ensure_started()
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:                           # until NVIDIA's model is the effect
            chain.reload()
            chain.update(enabled)
            if chain.backend_info()["noise_removal"]["engine"] == engines.NVIDIA:
                break
            time.sleep(0.1)
        assert np.allclose(_until(lambda: chain._active[0].process(block)), 0.5)
        time.sleep(2.1)
        with pytest.raises(Loading):
            svc.video().matte(f)                                     # another model loads: 1.5 s
        time.sleep(0.2)
        assert np.allclose(chain.process(block), 1.0)                # given up behind it: the block passes
        proxy = chain._active[0]
        assert proxy.ch.owed
        chain.reload()                                               # the rebuild, with the answer still owed
        chain.update(enabled)                                        # raised Loading before
        assert chain.active_ids == ["noise_removal"] and chain._active[0] is proxy
        assert np.allclose(_until(lambda: chain._active[0].process(block)), 0.5)
        assert chain.backend_info()["noise_removal"]["engine"] == engines.NVIDIA
    finally:
        nvidia.set_factories()
        svc.stop()


def _slow_frames(tmp_path, seconds: str) -> WorkerClient:
    spec = LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT),
                                          "OPENBROADCAST_WORKER_FAKE_FRAME": seconds}, str(ROOT))
    c = WorkerClient(spec, tmp_path / "worker.log")
    c.start(timeout=60)
    return c


def test_a_frame_that_always_takes_a_little_longer_than_its_limit_is_waited_for(tmp_path, monkeypatch):
    """A model that takes 0.5 s a frame where a frame may take 0.3 s: every frame was given up,
    worked out by the GPU all the same and dropped, for as long as the effect was on, and the
    effect said NVIDIA's runtime was busy with another effect. The frame after a late one is given
    as long as the late one took, and a quarter more."""
    monkeypatch.setattr(wc, "BUSY_RETRY_AFTER", 0.2)
    c = _slow_frames(tmp_path, "0.5")
    try:
        v = VideoProxy(c, "unused", wait_for_loads=False, frame_timeout=0.3)
        f = _frame()
        with pytest.raises(Loading):
            v.matte(f)
        deadline = time.monotonic() + 30
        while not v.loaded((v._needs_matte(f, 0),)) and time.monotonic() < deadline:
            time.sleep(0.02)
        answered, end = 0, time.monotonic() + 5.0
        while time.monotonic() < end:
            try:
                v.matte(f)
                answered += 1
            except Loading:
                time.sleep(0.03)
        assert answered >= 5, answered                               # none, before
        assert c.alive() and not c._stopped_why
        v.close()
    finally:
        c.stop()


def test_a_frame_too_slow_to_wait_for_says_how_long_it_takes(tmp_path, monkeypatch):
    """Past SLOW_FRAME_LIMIT a frame is not waited for (the camera would stand still for it): the
    effect says how long NVIDIA's model takes here, not that the runtime is busy."""
    monkeypatch.setattr(wc, "BUSY_RETRY_AFTER", 0.2)
    monkeypatch.setattr(wc, "SLOW_FRAME_LIMIT", 0.4)
    c = _slow_frames(tmp_path, "0.6")
    try:
        v = VideoProxy(c, "unused", wait_for_loads=False, frame_timeout=0.3)
        f = _frame()
        with pytest.raises(Loading):
            v.matte(f)
        deadline = time.monotonic() + 30
        while not v.loaded((v._needs_matte(f, 0),)) and time.monotonic() < deadline:
            time.sleep(0.02)
        said, answered, end = set(), 0, time.monotonic() + 4.0
        while time.monotonic() < end:
            try:
                v.matte(f)
                answered += 1
            except Loading as e:
                said.add(str(e).split(" (")[0].split(" within")[0])
                time.sleep(0.03)
        assert answered == 0
        assert any("too slow for live video" in x and "takes 0." in x for x in said), said
        assert c.alive() and not c._stopped_why                      # slow is not stuck
        v.close()
    finally:
        c.stop()


def test_a_caller_that_is_not_live_waits_for_an_answer_that_is_owed(warming_client):
    """The hardware test's proxies wait for what they ask. After one late frame, every frame that
    followed came back at once as "busy" until the late answer had been read, and a case failed on
    frames NVIDIA's runtime was never given."""
    c = warming_client
    v = VideoProxy(c, "unused", frame_timeout=0.4)                   # waits for loads, as the hardware test's
    f = _frame()
    assert v.matte(f).shape == f.shape[:2]                           # loads the model
    time.sleep(2.1)
    with pytest.raises(Loading, match="has not answered within 0.4 s"):
        v.matte(f)                                                   # its first frame takes 1.5 s
    refused, t0 = 0, time.monotonic()
    while True:
        t = time.perf_counter()
        try:
            v.matte(f)
            break
        except Loading:
            refused += 1
            assert time.perf_counter() - t > 0.3                     # each waited its time for the owed answer
        assert time.monotonic() - t0 < 10
    assert refused <= 4                                              # 1.5 s of waiting, not hundreds of refusals
    assert c.alive() and not c._stopped_why
    v.close()


def test_a_load_does_not_wait_out_a_worker_that_hangs(tmp_path, monkeypatch):
    """A worker hangs in a call; the user changes a setting, which loads a model on the same
    connection. The load waited for the owed answer for as long as a load may take, a quarter of an
    hour, before the worker was ended. The thirty seconds apply while a load waits too."""
    monkeypatch.setattr(wc, "STUCK_AFTER", 1.0)
    spec = LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT)}, str(ROOT))
    c = WorkerClient(spec, tmp_path / "worker.log")
    c.start(timeout=60)
    try:
        p = wc.AudioProxy(c, "noise_removal", "unused", call_timeout=0.3)
        time.sleep(2.1)
        with pytest.raises(Loading):
            p.ch.call(p.id, "configure", [], {"hang": True}, 0.3, busy_timeout=0.05)
        t0 = time.monotonic()
        with pytest.raises(WorkerError, match="did not answer configure for") as e:
            p.ch.call(p.id, "process", [np.zeros(480, np.float32)], {}, 60.0, loading=True)
        assert not isinstance(e.value, Loading) and time.monotonic() - t0 < 6
        assert c.proc.wait(5) is not None
    finally:
        c.stop()


def test_what_was_loaded_at_another_size_is_loaded_again_as_a_load(client):
    """NVIDIA's runtime keeps one frame size of a model. Noise removal at a smaller size closed the
    model at the frame's own, and the proxy went on counting it as loaded: the next frame at that
    size was sent as an ordinary frame, the model was loaded again inside it, and the frame was
    given up after its three seconds with the camera standing still."""
    v = VideoProxy(client, "unused", wait_for_loads=False, frame_timeout=0.3)
    big, small = _frame(72, 128), _frame(36, 64)

    def loaded(frame) -> bool:
        return v.loaded((v._needs_denoise(frame, 1.0),))
    for frame in (big, small):
        with pytest.raises(Loading, match="loading NVIDIA's Denoising"):
            v.denoise(frame, 1.0)
        deadline = time.monotonic() + 30
        while not loaded(frame) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert v.denoise(frame, 1.0).shape == frame.shape
    assert loaded(small) and not loaded(big)                         # the worker has closed it
    with pytest.raises(Loading, match="loading NVIDIA's Denoising"):
        v.denoise(big, 1.0)                                          # a load in the background, not a frame
    assert v.loading() == "Denoising"
    v.close()


@pytest.mark.parametrize("again", [False, True])
def test_a_worker_stopped_while_it_starts_is_ended(tmp_path, monkeypatch, again):
    """The engine is switched off (another mode, leaving the application) while its workers are
    still starting: stop() found no worker to end, and each start then finished with a process
    nobody had. Stopped and started again at once, there were two processes for a runtime."""
    from openbroadcast.nvidia.worker import service as svc_mod
    made = []

    class Recorded(WorkerClient):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    monkeypatch.setattr(svc_mod, "WorkerClient", Recorded)
    spec = lambda: LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT)}, str(ROOT))   # noqa: E731
    svc = svc_mod.NvidiaService(spec, lambda: {"afx": "unused", "vfx": "unused", "ar": "unused"},
                                log_path=tmp_path / "worker.log")
    try:
        svc.ensure_started()
        starting = [w._thread for w in svc.workers.values()]
        svc.stop()
        if again:
            svc.ensure_started()
            starting += [w._thread for w in svc.workers.values()]
        for t in starting:
            t.join(60)
        assert not any(t.is_alive() for t in starting)
        alive = [c for c in made if c.alive()]
        if again:
            assert svc.state == "ready", svc.detail
            assert sorted(id(c) for c in alive) == sorted(id(w.client) for w in svc.workers.values())
        else:
            assert alive == [] and svc.state == "off"
            assert all(w.client is None and w.state == "off" for w in svc.workers.values())
    finally:
        svc.stop()
    assert not any(c.alive() for c in made)


def test_why_a_worker_stopped_is_read_from_its_own_part_of_the_log(tmp_path):
    """The log is appended to by every worker. 1.1.20 gave "stack overflow in NVIDIA's code while
    loading afx noise_and_echo_removal" as the reason for a worker it had ended itself: a line an
    earlier version's worker had written weeks before."""
    log_path = tmp_path / "worker.log"
    log_path.write_text("12:00:00 loading afx noise_and_echo_removal\nWindows fatal exception: stack overflow\n")
    spec = LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT)}, str(ROOT))
    c = WorkerClient(spec, log_path)
    c.start(timeout=60)
    try:
        p = wc.AudioProxy(c, "noise_removal", "unused")
        with pytest.raises(WorkerError) as e:
            p.configure({"crash": True})                   # the stand-in exits with code 3
        assert "exit code 3" in str(e.value) and "stack overflow" not in str(e.value)
        assert "stack overflow" not in c.failure()
    finally:
        c.stop()


def test_the_service_starts_a_new_worker_when_one_is_lost(tmp_path):
    """1.1.20: after the worker was gone the camera's effects kept its proxies, asked them again
    every 20 s and got the same error, until the application was started again."""
    from openbroadcast.nvidia.worker.service import NvidiaService
    changes = []
    spec = lambda: LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT)}, str(ROOT))
    svc = NvidiaService(spec, lambda: {"vfx": "unused", "ar": "unused", "afx": "unused"},
                        on_change=lambda: changes.append(svc.state), log_path=tmp_path / "worker.log")
    try:
        svc.ensure_started()
        deadline = time.monotonic() + 60
        while svc.state != "ready" and time.monotonic() < deadline:
            time.sleep(0.02)
        first, v = svc.client, svc.video()
        f = _frame()
        assert _until(lambda: v.matte(f)).shape == f.shape[:2]
        first.proc.kill()                                  # the worker dies under the camera
        with pytest.raises(WorkerError):
            for _ in range(200):
                v.matte(f)
                time.sleep(0.01)
        deadline = time.monotonic() + 60
        while (svc.client is first or svc.state != "ready") and time.monotonic() < deadline:
            time.sleep(0.02)
        assert svc.state == "ready" and svc.client is not first and svc.client.alive()
        assert "failed" in changes and changes[-1] == "ready"                 # the pipelines were told both times
        v2 = svc.video()
        assert v2 is not v and _until(lambda: v2.matte(f)).shape == f.shape[:2]
    finally:
        svc.stop()


@pytest.mark.parametrize("separate", [True, False])
def test_loading_a_video_model_does_not_hold_up_the_microphone(tmp_path, separate):
    """Super resolution was switched on and its model took a minute to load: for that minute the
    microphone's noise removal went through its stand-in, behind the load in the same process.
    With a worker process for each runtime the microphone's blocks are answered throughout. The
    second case is one process for everything, where they are not: what 1.1.21 did."""
    from openbroadcast.nvidia.worker.service import NvidiaService
    spec = lambda: LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT),   # noqa: E731
                                                  "OPENBROADCAST_WORKER_FAKE_LOAD": "2.0",
                                                  "OPENBROADCAST_WORKER_FAKE_BUSY": "1"}, str(ROOT))
    svc = NvidiaService(spec, lambda: {"afx": "unused", "vfx": "unused", "ar": None},
                        log_path=tmp_path / "worker.log", separate=separate)
    f, block = _frame(), np.ones(480, np.float32)
    try:
        svc.ensure_started()
        deadline = time.monotonic() + 60
        while svc.state != "ready" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert svc.state == "ready", svc.detail

        def audio():
            try:
                return svc.audio("noise_removal")
            except Loading:
                return None
        mic = None
        while mic is None and time.monotonic() < deadline:
            mic = audio()
            time.sleep(0.05)
        assert np.allclose(_until(lambda: mic.process(block)), 0.5)
        time.sleep(2.1)                                              # its own load is long over
        v = svc.video()
        with pytest.raises(Loading):
            v.matte(f)                                               # a video model starts loading: 2 s
        time.sleep(0.2)
        answered = late = 0
        slowest = 0.0
        end = time.monotonic() + 1.2                                 # all of it inside the load
        while time.monotonic() < end:
            t = time.perf_counter()
            try:
                mic.process(block)
                answered += 1
            except Loading:
                late += 1
            slowest = max(slowest, time.perf_counter() - t)
            time.sleep(0.01)
        assert v.loading()                                           # the video model is still loading
        if separate:
            assert late == 0 and answered > 50 and slowest < 0.2, (answered, late, slowest)
        else:
            assert late > answered, (answered, late)                 # one process: behind the load
        assert _until(lambda: v.matte(f)).shape == f.shape[:2]
    finally:
        svc.stop()


def test_an_audio_block_behind_a_load_goes_through_a_stand_in_and_the_model_is_kept():
    """A block of audio that NVIDIA's runtime does not answer in time, because it is loading a
    model for another effect, is not a failed effect: 1.1.20 would have replaced NVIDIA's effect by
    OpenBroadcast's for the rest of the session. The block goes through a stand-in, the effect
    reports that, and the next block NVIDIA's runtime answers is NVIDIA's again."""
    from openbroadcast.audio import effects as afx

    class Nvidia:
        backend, effect_id, latency, model_name = engines.NVIDIA, "noise_removal", 0, "denoiser_48k"
        params: dict = {}
        busy = False
        closed = False

        def process(self, x):
            if self.busy:
                raise Loading("NVIDIA's runtime is loading a model")
            return x * 0.5

        def close(self):
            self.closed = True

    chain = afx.AudioChain("microphone", allow_download=False, engine="nvidia", strict=True)
    nv = Nvidia()
    chain._effects, chain._active = {"noise_removal": nv}, [nv]
    x = np.ones(480, np.float32)
    assert np.allclose(chain.process(x), 0.5)
    assert chain.backend_info()["noise_removal"]["engine"] == engines.NVIDIA
    nv.busy = True
    assert np.allclose(chain.process(x), 1.0)              # NVIDIA only: nothing stands in, the block passes
    info = chain.backend_info()["noise_removal"]
    assert info["engine"] != engines.NVIDIA and info.get("loading")           # and it does not say NVIDIA ran
    assert chain._active == [nv] and not nv.closed         # the effect and its model are kept
    nv.busy = False
    assert np.allclose(chain.process(x), 0.5)              # answered again: NVIDIA's again
    chain._standins[id(nv)][1] -= 3.0                      # two seconds later
    assert chain.backend_info()["noise_removal"]["engine"] == engines.NVIDIA


def test_an_evening_with_the_camera_on(tmp_path):
    """The whole of what went wrong in 1.1.20, with a worker that behaves as NVIDIA's runtimes do
    on a GPU (a call waits while another connection loads a model): effects are switched on while
    others run, a model takes seconds to load, and the worker dies once. Throughout, no frame
    waits long, the worker is never ended by the application, and every effect ends on NVIDIA's
    engine without anything being restarted by hand."""
    from openbroadcast.nvidia.worker.service import NvidiaService
    spec = lambda: LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT),
                                                  "OPENBROADCAST_WORKER_FAKE_LOAD": "1.0",
                                                  "OPENBROADCAST_WORKER_FAKE_BUSY": "1",
                                                  # 1.1.21: and the first frame through a model takes
                                                  # longer than a block of audio waits
                                                  "OPENBROADCAST_WORKER_FAKE_WARMUP": "0.8"}, str(ROOT))
    runner = EffectRunner(realtime=True)
    runner.hub.nvidia_requested = runner.hub.strict = True       # NVIDIA only: nothing else may run

    def rebuilt():                                               # as the engine does on a change of the service
        for setter, get in ((runner.hub.set_maxine, svc.video), (runner.hub.set_maxine_ar, svc.ar)):
            try:
                setter(get())
            except WorkerError:
                setter(None)
    svc = NvidiaService(spec, lambda: {"vfx": "unused", "ar": "unused", "afx": "unused"}, on_change=rebuilt,
                        log_path=tmp_path / "worker.log")
    f = _frame()
    slowest = [0.0]
    microphone = {"proxy": None, "client": None, "blocks": 0, "answered": 0}
    block = np.ones(480, np.float32)

    def audio_block() -> None:
        """The microphone's noise removal, a block with every frame, through the same worker."""
        if microphone["proxy"] is None or microphone["client"] is not svc.client:
            try:
                microphone["proxy"], microphone["client"] = svc.audio("noise_removal"), svc.client
            except WorkerError:
                return
        microphone["blocks"] += 1
        try:
            microphone["proxy"].process(block)
            microphone["answered"] += 1
        except Loading as e:
            microphone["last"] = f"Loading: {e}"
        except WorkerError as e:
            microphone["last"] = f"WorkerError: {e}"
            microphone["proxy"] = None

    def frames(seconds: float, until=None) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            t = time.perf_counter()
            runner.process(f.copy())
            slowest[0] = max(slowest[0], time.perf_counter() - t)
            audio_block()
            if until is not None and until():
                return
            time.sleep(0.005)
        assert until is None, f"not reached within {seconds:g} s: {runner.engine_info()}"

    def on_nvidia(*ids) -> bool:
        info = runner.engine_info()
        return all(info.get(i, {}).get("engine") == engines.NVIDIA for i in ids)
    try:
        svc.ensure_started()
        runner.update({"auto_frame": {"zoom": 0.5}})
        frames(30, lambda: on_nvidia("auto_frame"))              # the worker starts, face detection loads
        first = svc.client
        runner.update({"auto_frame": {"zoom": 0.5}, "video_noise_removal": {"strength": 0.8}})
        frames(30, lambda: on_nvidia("auto_frame", "video_noise_removal"))    # a second model, while the first runs
        runner.update({"auto_frame": {"zoom": 0.5}, "video_noise_removal": {"strength": 0.8},
                       "background_blur": {"strength": 0.7}})
        frames(30, lambda: on_nvidia("auto_frame", "video_noise_removal", "background_blur"))
        frames(4)                                                # the loads are over: the camera runs on
        assert svc.client is first and first.alive() and not first._stopped_why    # nobody ended the worker
        # nor did the microphone: its blocks waited behind the loads and the first frames, went
        # through unanswered meanwhile, and are answered by the same worker now
        assert microphone["client"] is first and microphone["answered"] > 20, (
            microphone.get("last"), microphone["blocks"], microphone["answered"])
        first.proc.kill()                                        # and then it dies under the camera
        frames(60, lambda: svc.client is not first and on_nvidia("auto_frame", "video_noise_removal", "background_blur"))
        assert svc.client.alive()
        assert slowest[0] < 0.5, f"a frame took {slowest[0]:.2f} s"      # the camera never stood still
    finally:
        svc.stop()
