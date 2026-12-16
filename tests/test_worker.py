"""The NVIDIA worker process: transport, crash isolation, timeouts, authentication and restarts.

NVIDIA's runtimes are replaced by the worker's test stand-in (OPENBROADCAST_WORKER_FAKE=1), which
says in every reply that it is not NVIDIA. These tests check the process boundary, not inference.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

from openbroadcast.nvidia.worker import protocol
from openbroadcast.nvidia.worker.client import (ARProxy, AudioProxy, LaunchSpec, VideoProxy, WorkerClient,
                                                WorkerError, default_command)

ROOT = Path(__file__).resolve().parents[1]


def _spec() -> LaunchSpec:
    return LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT)}, str(ROOT))


@pytest.fixture
def client(tmp_path):
    c = WorkerClient(_spec(), tmp_path / "worker.log")
    c.start(timeout=60)
    yield c
    c.stop()


def test_hello_reports_the_process_and_that_it_is_a_stand_in(client):
    assert client.hello["ok"] and client.hello["fake"] is True
    assert client.hello["pid"] != os.getpid()


def test_audio_round_trip_through_shared_memory(client):
    p = AudioProxy(client, "noise_removal", "unused")
    assert "not NVIDIA" in p.model_name
    x = np.sin(np.arange(480, dtype=np.float32) * 0.05)
    assert np.allclose(p.process(x), x * 0.5)
    p.configure({"strength": 0.5})
    assert np.allclose(p.process(x), x * 0.25)
    t0 = time.perf_counter()
    for _ in range(200):
        p.process(x)
    per_block_ms = (time.perf_counter() - t0) / 200 * 1000
    assert per_block_ms < 5.0, per_block_ms              # a 10 ms block must not spend half its time in transport
    p.close()


def test_video_and_ar_round_trip(client):
    v = VideoProxy(client, "unused")
    f = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    assert np.array_equal(v.denoise(f, 0.6), f // 2)
    bg = np.zeros_like(f)
    assert np.array_equal(v.composite(f, np.ones(f.shape[:2], np.float32), bg), bg)
    assert v.matte(f).shape == f.shape[:2]
    big = np.zeros((1080, 1920, 3), np.uint8)             # the block grows for a larger frame
    assert v.denoise(big, 0.6).shape == big.shape
    a = ARProxy(client, "unused")
    assert a.face_boxes(f) == [(10.0, 20.0, 30.0, 40.0)]


def test_a_crash_in_the_worker_does_not_take_the_application_down(client):
    p = AudioProxy(client, "noise_removal", "unused")
    with pytest.raises(WorkerError, match="exit code 3"):
        p.configure({"crash": True})
    assert not client.alive()
    with pytest.raises(WorkerError):
        p.process(np.zeros(480, np.float32))


def test_a_hung_call_is_given_up_and_a_worker_that_stays_hung_is_stopped(client, monkeypatch):
    """A call that is not answered in its time is given up, and the worker is left alone: it may
    only be busy. One that still owes the answer after STUCK_AFTER, with nothing loading, is
    stopped (a second here; the application waits thirty)."""
    from openbroadcast.nvidia.worker import client as wc
    monkeypatch.setattr(wc, "STUCK_AFTER", 1.0)
    p = AudioProxy(client, "noise_removal", "unused")
    t0 = time.monotonic()
    with pytest.raises(wc.Loading):
        p.ch.call(p.id, "configure", [], {"hang": True}, timeout=0.3)
    assert time.monotonic() - t0 < 2 and client.alive()
    with pytest.raises(WorkerError, match="did not answer configure for") as stuck:
        while time.monotonic() - t0 < 10:
            try:
                p.process(np.zeros(480, np.float32))
            except wc.Loading:
                time.sleep(0.05)
    assert not isinstance(stuck.value, wc.Loading)
    deadline = time.monotonic() + 5
    while client.alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not client.alive()


def test_connections_need_the_key(client):
    from multiprocessing.connection import Client
    with pytest.raises(Exception):
        Client(client._address, client._family, authkey=b"wrong" * 6)
    assert client.alive()                                # the worker survives a bad client


def test_requests_are_checked(client):
    ch = client.channel()
    for bad in ({"op": "open", "kind": "shell"}, {"op": "call", "id": 99, "method": "process"},
                {"op": "nonsense"}):
        with pytest.raises(WorkerError):
            ch.request(bad, 10)
    oid, _ = ch.open("afx", {"effect_id": "noise_removal"}, 10)
    with pytest.raises(WorkerError, match="no method"):
        ch.request({"op": "call", "id": oid, "method": "__init__"}, 10)
    shm = ch._block(1024)
    with pytest.raises(WorkerError, match="outside the shared block"):
        ch.request({"op": "call", "id": oid, "method": "process", "shm": shm.name,
                    "arrays": [{"offset": 0, "shape": [1 << 20], "dtype": "float32"}]}, 10)
    assert client.alive()


def test_unpack_rejects_descriptions_outside_the_buffer():
    buf = memoryview(bytearray(64))
    for spec in ({"offset": 60, "shape": [2], "dtype": "float32"}, {"offset": -1, "shape": [1], "dtype": "uint8"},
                 {"offset": 0, "shape": [1], "dtype": "object"}, {"offset": 0, "shape": [-1], "dtype": "uint8"}):
        with pytest.raises(ValueError):
            protocol.unpack(buf, [spec])


def _audio_when_loaded(svc, effect_id: str, timeout: float = 60.0):
    """The service's proxy for an audio effect, asking as the pipelines do until its model is in."""
    from openbroadcast.nvidia.worker.client import Loading
    deadline = time.monotonic() + timeout
    while True:
        try:
            return svc.audio(effect_id)
        except Loading:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.02)


def test_service_loads_on_demand_and_restarts_after_a_crash(tmp_path):
    """The worker is ready as soon as it answers, with video available at once. An audio model is
    loaded when it is first asked for, in the background: the request says Loading, the service
    says when it is in, and a model given back stays loaded."""
    from openbroadcast.nvidia.worker.client import Loading
    from openbroadcast.nvidia.worker.service import NvidiaService
    changes = []
    svc = NvidiaService(_spec, lambda: {"afx": "unused", "vfx": "unused", "ar": None},
                        on_change=lambda: changes.append(1), log_path=tmp_path / "w.log")
    with pytest.raises(WorkerError):
        svc.audio("noise_removal")                       # not started: says so, does not block
    svc.ensure_started()
    deadline = time.monotonic() + 60
    while svc.state not in ("ready", "failed") and time.monotonic() < deadline:
        time.sleep(0.05)
    assert svc.state == "ready", svc.detail
    video = svc.video()                                  # there without waiting for any audio model
    assert video.wait_for_loads is False                 # and the live camera's proxy never waits for a load
    assert video.frame_timeout == 1.0                    # nor more than a second for a frame
    seen = len(changes)
    with pytest.raises(Loading, match="noise removal"):
        svc.audio("noise_removal")
    p = _audio_when_loaded(svc, "noise_removal")
    assert len(changes) > seen                           # the pipelines were told it is in
    assert np.allclose(p.process(np.ones(480, np.float32)), 0.5)
    p.close()                                            # switched off: back to the service, still loaded
    assert svc.audio("noise_removal") is p
    with pytest.raises(WorkerError, match="AR runtime is not set up"):
        svc.ar()
    # each runtime has a worker of its own: the video one dying is nothing to the audio one
    assert set(svc.clients) == {"afx", "vfx"} and svc.clients["afx"] is not svc.clients["vfx"]
    assert svc.clients["afx"].proc.pid != svc.clients["vfx"].proc.pid
    audio_worker = svc.clients["afx"]
    svc.clients["vfx"].proc.kill()
    svc.clients["vfx"].proc.wait(5)
    assert np.allclose(p.process(np.ones(480, np.float32)), 0.5) and audio_worker.alive()
    deadline = time.monotonic() + 60
    while (svc.state != "ready" or svc.clients.get("vfx") is None) and time.monotonic() < deadline:
        time.sleep(0.05)                                  # the video worker is started again by itself
    assert svc.state == "ready" and svc.clients["afx"] is audio_worker
    # and the audio worker dying is said by the audio effect, and mended the same way
    audio_worker.proc.kill()
    audio_worker.proc.wait(5)
    with pytest.raises(WorkerError, match="starting it again"):
        svc.audio("noise_removal")
    deadline = time.monotonic() + 60
    while svc.state != "ready" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert svc.state == "ready"
    q = _audio_when_loaded(svc, "room_echo_removal")
    assert np.allclose(q.process(np.ones(480, np.float32)), 0.5)
    svc.stop()
    assert changes


def test_one_process_for_every_runtime_is_still_possible(tmp_path):
    from openbroadcast.nvidia.worker.service import NvidiaService
    svc = NvidiaService(_spec, lambda: {"afx": "unused", "vfx": "unused", "ar": "unused"},
                        log_path=tmp_path / "w.log", separate=False)
    try:
        svc.ensure_started()
        deadline = time.monotonic() + 60
        while svc.state not in ("ready", "failed") and time.monotonic() < deadline:
            time.sleep(0.05)
        assert svc.state == "ready", svc.detail
        assert len({id(c) for c in svc.clients.values()}) == 1
        assert svc.video().ch.client is svc.ar().ch.client
    finally:
        svc.stop()


def test_the_engine_says_which_worker_failed_and_which_still_run(tmp_path):
    """The interface shows one NVIDIA engine. A runtime whose worker cannot start is named, with
    the ones that run beside it."""
    from openbroadcast.nvidia.worker.service import NvidiaService
    svc = NvidiaService(_spec, lambda: {"afx": "unused", "vfx": "unused", "ar": None}, log_path=tmp_path / "w.log")
    try:
        assert svc.state == "off" and {w["state"] for w in svc.status()["workers"].values()} == {"off"}
        svc.ensure_started()
        deadline = time.monotonic() + 60
        while svc.state not in ("ready", "failed") and time.monotonic() < deadline:
            time.sleep(0.05)
        assert svc.state == "ready"
        st = svc.status()
        assert set(st["workers"]) == {"afx", "vfx"} and st["device"] and st["pid"]
        assert all(w["state"] == "ready" for w in st["workers"].values())
        video = svc.workers["vfx"]
        video.state, video.detail = "failed", "it stopped"
        assert svc.state == "failed" and svc.detail == "video: it stopped (audio still running)"
        assert (tmp_path / "w-afx.log").is_file() and (tmp_path / "w-vfx.log").is_file()   # a log each
    finally:
        svc.stop()


def test_a_change_of_one_runtimes_worker_rebuilds_only_its_effects(tmp_path):
    """With a worker for each runtime, the video worker becoming ready (or being lost and started
    again) rebuilt the microphone's effects too, which resets their models' state mid-sentence.
    Whoever is told of a change is told whose it was; the engine rebuilds only that side."""
    from types import SimpleNamespace
    from openbroadcast.core import catalog
    from openbroadcast.core.engine import Engine
    from openbroadcast.nvidia.worker.service import NvidiaService
    told = []
    svc = NvidiaService(_spec, lambda: {"afx": "unused", "vfx": "unused", "ar": None},
                        on_change=lambda kind=None: told.append(kind), log_path=tmp_path / "w.log")
    try:
        svc.ensure_started()
        deadline = time.monotonic() + 60
        while len(told) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert sorted(told) == ["afx", "vfx"]
    finally:
        svc.stop()
    one = []
    svc = NvidiaService(_spec, lambda: {"afx": "unused", "vfx": "unused", "ar": None},
                        on_change=lambda kind=None: one.append(kind), log_path=tmp_path / "w.log", separate=False)
    try:
        svc.ensure_started()
        deadline = time.monotonic() + 60
        while not one and time.monotonic() < deadline:
            time.sleep(0.05)
        assert one == [None]                               # one process: everything changed
    finally:
        svc.stop()

    done = []
    chain = SimpleNamespace(reload=lambda *a, **k: done.append("audio reloaded"))
    eng = SimpleNamespace(emit=lambda *a: None, nvidia=SimpleNamespace(status=lambda: {}), started=True,
                          state=SimpleNamespace(settings=lambda: {}), mic_route=SimpleNamespace(chain=chain),
                          speaker_route=None, video=object(),
                          _apply_audio_effects=lambda section: done.append(("audio", section)),
                          _apply_video_engine=lambda: done.append("video"))
    Engine._on_nvidia_change(eng, "vfx")
    Engine._on_nvidia_change(eng, "ar")
    assert done == ["video", "video"]                      # the microphone's effects were left alone
    del done[:]
    Engine._on_nvidia_change(eng, "afx")
    assert done == ["audio reloaded", ("audio", catalog.MICROPHONE)]
    del done[:]
    Engine._on_nvidia_change(eng)
    assert done == ["audio reloaded", ("audio", catalog.MICROPHONE), "video"]


def test_every_effect_is_paused_for_the_hardware_test_and_says_so(tmp_path):
    """The hardware test times NVIDIA's models on this GPU, alone. In 1.1.22's test the
    application's NVIDIA effects took 40% of the GPU meanwhile. 1.1.24 ended their workers for
    the test, and the camera's effects went on, on OpenBroadcast's own models, which run on the
    same GPU: 13% of it. Nothing is processed while the test runs: the camera and the microphone
    pass through, every effect says why, and afterwards all of it comes back."""
    from types import SimpleNamespace
    from openbroadcast.audio.effects import AudioChain
    from openbroadcast.core import catalog, modes
    from openbroadcast.core.engine import Engine
    from openbroadcast.nvidia.worker.service import NvidiaService
    from openbroadcast.video.pipeline import EffectRunner
    svc = NvidiaService(_spec, lambda: {"afx": "unused", "vfx": "unused", "ar": None}, log_path=tmp_path / "w.log")
    chain = AudioChain(catalog.MICROPHONE, allow_download=False, engine="openbroadcast")
    chain.update({"noise_removal": {"strength": 1.0}})
    runner = EffectRunner(realtime=True)
    runner.update({"vignette": {}})
    x = (np.random.default_rng(1).standard_normal(480) * 0.1).astype(np.float32)
    frame = np.full((72, 128, 3), 200, np.uint8)
    assert not np.array_equal(chain.process(x), x) and not np.array_equal(runner.process(frame)[0], frame)
    changes, events = [], []
    eng = SimpleNamespace(nvidia=svc, started=True, _nvidia_paused="", emit=lambda *a: events.append(a[0]),
                          mic_route=SimpleNamespace(chain=chain), speaker_route=None,
                          video=SimpleNamespace(runner=runner),
                          state=SimpleNamespace(settings=lambda: {"inference_mode": modes.NVIDIA_PREFERRED}),
                          _on_nvidia_change=lambda kind=None: changes.append(svc.state))
    eng._apply_nvidia = lambda: Engine._apply_nvidia(eng)
    why = "paused while the hardware test runs"
    try:
        Engine._apply_nvidia(eng)
        deadline = time.monotonic() + 60
        while svc.state != "ready" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert svc.state == "ready"
        clients = list(svc.clients.values())
        Engine.pause_effects(eng, why)
        assert svc.state == "off" and svc.detail == why and events == ["nvidia"]
        assert not any(c.alive() for c in clients)
        # a call that was under way when they were ended is told that, not "stopped with exit code 1"
        assert all(c.failure() == f"the NVIDIA worker was stopped: {why}" for c in clients)
        with pytest.raises(WorkerError, match=why):
            svc.video()
        with pytest.raises(WorkerError, match=why):
            svc.audio("noise_removal")
        # and nothing stands in: the block and the frame pass as they came, and each effect says why
        assert chain.process(x) is x
        out, alpha = runner.process(frame)
        assert out is frame and alpha is None
        assert chain.backend_info()["noise_removal"]["loading"] == why
        assert runner.engine_info()["vignette"]["loading"] == why
        Engine._apply_nvidia(eng)                          # a setting changed meanwhile: still paused
        assert svc.state == "off"
        Engine.resume_effects(eng)
        while svc.state != "ready" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert svc.state == "ready" and svc.detail != why
        assert svc.video() is not None
        assert not np.array_equal(chain.process(x), x) and not np.array_equal(runner.process(frame)[0], frame)
        assert "loading" not in chain.backend_info()["noise_removal"] and "loading" not in runner.engine_info()["vignette"]
        n = len(changes)
        Engine.resume_effects(eng)                         # once is enough
        assert len(changes) == n
    finally:
        svc.stop()
    # open models only: no worker to end, and its effects are paused all the same (they are on the GPU too)
    off = SimpleNamespace(nvidia=SimpleNamespace(stop=lambda why="": 1 / 0, status=lambda: {}), _nvidia_paused="",
                          started=True, emit=lambda *a: None, mic_route=SimpleNamespace(chain=chain), speaker_route=None,
                          video=None, state=SimpleNamespace(settings=lambda: {"inference_mode": modes.OPEN_ONLY}),
                          _apply_nvidia=lambda: None, _on_nvidia_change=lambda kind=None: None)
    Engine.pause_effects(off, why)
    assert chain.process(x) is x
    Engine.resume_effects(off)
    assert chain.paused == "" and not np.array_equal(chain.process(x), x)


def test_the_translators_log_is_cut_when_it_has_grown(tmp_path):
    """ZLUDA's hook adds to it with every module it loads and nothing took anything away: 33 MB
    after a few days. Cut to its latest lines when the application starts."""
    from openbroadcast.core import engine as eng
    f = tmp_path / "translator.jsonl"
    lines = [f'{{"n": {i}}}' for i in range(2000)]
    f.write_text("\n".join(lines) + "\n")
    assert eng._trim_log(f) is False                       # nowhere near the limit
    assert eng._trim_log(f, limit=5000, keep=1000) is True
    kept = f.read_text().splitlines()
    assert kept[-1] == lines[-1] and kept[0] in lines and 50 < len(kept) < 120     # whole lines, the last ones
    assert eng._trim_log(f, limit=5000, keep=1000) is False
    assert eng._trim_log(tmp_path / "none.jsonl") is False
    assert eng.LOG_KEEP < eng.LOG_LIMIT


def test_a_session_that_did_not_end_is_said_in_the_log(tmp_path, monkeypatch, caplog):
    """The computer went down with the application running, and nothing the application wrote
    said so: the log of the next session simply began. A session leaves a note when it starts and
    takes it away when it ends; one found at the start belongs to a session that did not end."""
    import logging
    from types import SimpleNamespace
    from openbroadcast.core.engine import Engine
    note = tmp_path / "session.json"
    eng = SimpleNamespace(_session_file=lambda: note)
    with caplog.at_level(logging.WARNING, logger="openbroadcast.engine"):
        Engine._note_last_session(eng)                     # the first session: nothing to say
    assert note.is_file() and not caplog.records
    note.write_text('{"version": "0.9.0", "started": "2026-12-15 14:02:11", "pid": 4}')
    with caplog.at_level(logging.WARNING, logger="openbroadcast.engine"):
        Engine._note_last_session(eng)
    said = caplog.records[-1].getMessage()
    assert "0.9.0, started 2026-12-15 14:02:11) did not end" in said
    assert '"version"' in note.read_text() and "0.9.0" not in note.read_text()     # this session's note now
    note.write_text("not json")                            # a damaged note is no reason not to start
    Engine._note_last_session(eng)


def test_the_log_has_the_applications_and_the_computers_memory(caplog):
    """A line a minute: what the application has, what the computer has left. A warning once when
    either is past what is ordinary."""
    import logging
    from types import SimpleNamespace
    from openbroadcast.core import sysinfo
    from openbroadcast.core.engine import Engine
    m = sysinfo.memory()
    assert m["process_mb"] > 10 and 0 < m["available_mb"] <= m["total_mb"]
    assert sysinfo.line({"process_mb": 812, "available_mb": 20100, "total_mb": 32000, "commit_percent": 41}) == (
        "memory: the application 812 MB, the computer 20100 MB free of 32000, 41% of what it can commit in use")
    assert sysinfo.line({}) == ""
    readings = iter([{"process_mb": 800, "available_mb": 20000}, {"process_mb": 9000, "available_mb": 3000},
                     {"process_mb": 9500, "available_mb": 500}, {"process_mb": 700, "available_mb": 20000}])
    eng = SimpleNamespace(started=True, MEMORY_EVERY=0.0, MEMORY_WARN_PROCESS_MB=4096, MEMORY_WARN_AVAILABLE_MB=1024)

    def read():
        try:
            return next(readings)
        except StopIteration:
            eng.started = False
            return {}
    real, real_gpu = sysinfo.memory, sysinfo.gpu_memory
    sysinfo.memory = read
    # (Windows' own counters are not what is tested here: on a machine that has them the line
    # would have the GPU's memory too, and typeperf takes a second or two each time)
    gpu = [{}, {}, {}, {"gpu_dedicated_mb": 9120, "gpu_shared_mb": 410}, {}]
    sysinfo.gpu_memory = lambda: gpu.pop(0)
    try:
        with caplog.at_level(logging.INFO, logger="openbroadcast.engine"):
            Engine._watch_memory(eng)
    finally:
        sysinfo.memory, sysinfo.gpu_memory = real, real_gpu
    said = [r.getMessage() for r in caplog.records if "memory:" in r.getMessage()]
    levels = [(r.levelname, r.getMessage().split(",")[0]) for r in caplog.records if "memory:" in r.getMessage()]
    assert levels == [("INFO", "memory: the application 800 MB"), ("WARNING", "memory: the application 9000 MB"),
                      ("INFO", "memory: the application 9500 MB"), ("INFO", "memory: the application 700 MB")]
    assert said[3].endswith("the GPU 9120 MB of its own memory in use and 410 MB of the computer's")
    assert "GPU" not in said[0]


def test_service_without_runtimes_fails_with_the_reason():
    from openbroadcast.nvidia.worker.service import NvidiaService
    svc = NvidiaService(_spec, lambda: {"afx": None, "vfx": None, "ar": None})
    svc.ensure_started()
    deadline = time.monotonic() + 10
    while svc.state == "starting" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert svc.state == "failed" and "not set up" in svc.detail


def test_engine_routes_nvidia_effects_through_the_worker(tmp_path, monkeypatch):
    """In an NVIDIA mode the engine starts the worker itself; until NVIDIA's models are loaded an
    effect says so (and falls back), afterwards it runs in the worker. Open models only: no worker."""
    from openbroadcast import nvidia
    from openbroadcast.audio.effects import AudioChain
    from openbroadcast.core import catalog, engines
    from openbroadcast.core.engine import Engine
    from openbroadcast.core.state import StateStore
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    monkeypatch.setenv("OPENBROADCAST_WORKER_FAKE", "1")
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "nvidia")   # direct launch: this test is about routing
    afx_dir = tmp_path / "home" / "runtimes" / "afx"    # where the app accepts runtimes (trusted_location)
    (afx_dir / "models").mkdir(parents=True)
    st = StateStore(tmp_path / "s.json", autosave=False)
    st.update_settings(inference_mode="nvidia_preferred", nvidia_afx_dir=str(afx_dir))
    e = Engine(st, enable_audio=False, enable_video=False)
    try:
        e.start()
        early = AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia")
        early.update({"noise_removal": {"strength": 1.0}})
        info = early.backend_info()["noise_removal"]
        if info["engine"] == engines.OPEN:
            assert info["fallback"]                         # loading or starting, said so
        deadline = time.monotonic() + 60
        while e.nvidia.state not in ("ready", "failed") and time.monotonic() < deadline:
            time.sleep(0.05)
        assert e.nvidia.state == "ready", e.nvidia.detail
        assert e.nvidia.status()["via"] == "direct"
        # the model is loaded in the background: the effect says loading (and OpenBroadcast's runs),
        # then NVIDIA's runs
        deadline = time.monotonic() + 60
        while True:
            chain = AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia")
            chain.update({"noise_removal": {"strength": 1.0}})
            info = chain.backend_info()["noise_removal"]
            if info["engine"] == engines.NVIDIA or time.monotonic() > deadline:
                break
            assert info["engine"] == engines.OPEN and "noise removal" in info["loading"], info
            assert engines.describe(info)[1] == "loading"
            chain.reload()
            time.sleep(0.05)
        assert info["engine"] == engines.NVIDIA and "not NVIDIA" in info["detail"]   # the stand-in says so
        st.update_settings(inference_mode="open_only")
        e._on_state("settings", {"inference_mode": "open_only"})
        assert e.nvidia.state == "off" and nvidia.audio_factory() is None
    finally:
        e.stop()


def test_amd_without_the_bundled_zluda_says_so(monkeypatch, tmp_path):
    """On an AMD GPU the worker runs under the bundled ZLUDA; if that is missing the reason is
    named instead of a bare file-not-found."""
    import sys as _sys
    from openbroadcast.nvidia import runtime_env
    monkeypatch.setattr(_sys, "platform", "win32")
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "amd")
    monkeypatch.setenv("OPENBROADCAST_COMPAT_DIR", str(tmp_path / "nothing"))
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    with pytest.raises(WorkerError, match="bundled ZLUDA is missing"):
        runtime_env.launch_spec({})
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "intel")
    assert runtime_env.launch_spec({}).via == "direct"


def test_amd_launch_configures_zluda_and_the_translator(monkeypatch, tmp_path):
    """The worker's environment on an AMD GPU: ZLUDA as launcher, the bundled translator as its
    load-time hook, its cache and log in the user's folders, and the HIP runtime on PATH. None of
    these is set by the user."""
    import sys as _sys
    from openbroadcast.nvidia import runtime_env
    compat = tmp_path / "compat"
    (compat / "zluda").mkdir(parents=True)
    (compat / "zluda" / "zluda.exe").write_bytes(b"")
    hip = tmp_path / "hip"
    (hip / "bin").mkdir(parents=True)
    nvd = tmp_path / "nvdisasm.exe"
    nvd.write_bytes(b"")
    monkeypatch.setattr(_sys, "platform", "win32")
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "amd")
    monkeypatch.setenv("OPENBROADCAST_COMPAT_DIR", str(compat))
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    spec = runtime_env.launch_spec({"hip_dir": str(hip), "nvdisasm_path": str(nvd)})
    assert spec.via == "zluda" and spec.command[:2] == [str(compat / "zluda" / "zluda.exe"), "--"]
    e = spec.env
    assert e["ZLUDA_SASS_PYTHON"].endswith("sasslift.exe") and e["ZLUDA_SASS_TRANSLATOR"] == "translate"
    assert e["ZLUDA_CC"] == "8.6" and e["SASSLIFT_NVDISASM"] == str(nvd) and e["HIP_PATH"] == str(hip)
    assert e["SASSLIFT_CACHE_DIR"].startswith(str(tmp_path / "home"))
    assert e["PATH"].split(runtime_env.os.pathsep)[0] == str(hip / "bin")


def test_video_chain_is_one_round_trip(client):
    v = VideoProxy(client, "unused")
    f = np.random.default_rng(1).integers(0, 255, (180, 320, 3), dtype=np.uint8)
    out, m = v.chain(f, [("denoise", {"strength": 1.0}), ("matte", {"mode": 0}), ("blur", {"strength": 0.5}),
                         ("superres", {"scale": 2.0})], want_matte=True)
    # the matte crosses as GreenScreen makes it, a byte a pixel: it is for the preview
    assert out.shape == (360, 640, 3) and m.shape == f.shape[:2] and m.dtype == np.uint8
    assert np.all(m == 128)                                      # the stand-in's 0.5
    np.testing.assert_array_equal(out[::2, ::2], 255 - f // 2)   # the stand-in's denoise then blur
    bg = np.zeros_like(f)
    out, m = v.chain(f, [("matte", {}), ("composite", {})], background=bg)
    assert m is None and np.array_equal(out, bg)


def _sent(v, calls: list):
    """Record what each call to the worker carries: (method, the sizes of its arrays, its arguments)."""
    real = v.ch.call

    def call(oid, method, arrays=(), args=None, *a, **k):
        if method != "stats":
            calls.append((method, [np.asarray(x).nbytes for x in arrays], dict(args or {})))
        return real(oid, method, arrays, args, *a, **k)
    v.ch.call = call


def test_the_matte_crosses_once_as_bytes_and_stays_in_the_worker(client):
    """matte_u8: the matte comes back a byte a pixel, and the worker keeps it. The blur and the
    compositing that follow send the frame and the matte's tag. A matte the worker does not hold
    any more is sent after all: the call still gives its result."""
    from openbroadcast.nvidia.worker.client import MatteGone
    v = VideoProxy(client, "unused")
    f = np.random.default_rng(1).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    bg = np.full_like(f, 7)
    m = v.matte_u8(f)
    assert m.dtype == np.uint8 and m.shape == f.shape[:2]
    calls: list = []
    _sent(v, calls)
    np.testing.assert_array_equal(v.blur(f, m, 0.5), 255 - f)
    # the first blur loads the filter: a load is a call of its own, and carries the matte (as bytes)
    assert [(c[0], c[1]) for c in calls] == [("blur", [f.nbytes, m.nbytes])] and "kept" not in calls[0][2]
    calls.clear()
    np.testing.assert_array_equal(v.blur(f, m, 0.5), 255 - f)
    assert [(c[0], c[1]) for c in calls] == [("blur", [f.nbytes])] and "kept" in calls[0][2]
    v.composite(f, m, bg)                                                # (loads the compositing)
    assert v.stats()["kept_mattes"] == 1                                 # the second blur, so far
    calls.clear()
    np.testing.assert_array_equal(v.composite(f, m, bg), bg)
    assert np.all(v.remove(f, m, (0, 255, 0)) == (0, 255, 0))
    assert [(c[0], c[1]) for c in calls] == [("composite", [f.nbytes, bg.nbytes]), ("remove", [f.nbytes])]
    assert v.stats()["kept_mattes"] == 3
    # a matte that is not the kept array is sent: bytes as bytes, floats as floats
    calls.clear()
    v.blur(f, m.copy(), 0.5), v.blur(f, np.ones(f.shape[:2], np.float32), 0.5)
    assert [c[1] for c in calls] == [[f.nbytes, m.nbytes], [f.nbytes, 4 * m.nbytes]]
    # at another frame size it is not this frame's matte
    calls.clear()
    small = f[:45, :80].copy()
    v.blur(small, m[:45, :80].copy(), 0.5)
    v.blur(small, m, 0.5)                                                # (even the kept array itself)
    assert not any("kept" in c[2] for c in calls) and calls[1][1] == [small.nbytes, m.nbytes]
    v.blur(f, m.copy(), 0.5)                                             # (the filter, at this size again)
    # the worker made another matte behind this one (another thread of the application, a load):
    # the call that names the old one is answered MatteGone, and the matte is sent
    m = v.matte_u8(f)
    v.ch.call(v.id, "matte_u8", [f], {"mode": 0, "tag": 1}, 5.0, m.nbytes)
    calls.clear()
    np.testing.assert_array_equal(v.blur(f, m, 0.5), 255 - f)
    assert [(c[0], c[1], "kept" in c[2]) for c in calls] == [("blur", [f.nbytes], True),
                                                             ("blur", [f.nbytes, m.nbytes], False)]
    calls.clear()
    v.blur(f, m, 0.5)                                                    # and is not asked for again
    assert [c[1] for c in calls] == [[f.nbytes, m.nbytes]]
    assert "MatteGone" not in (client.log_path.read_text() if hasattr(client, "log_path") else "")
    # a chain: the kept matte in place of a GreenScreen run, and nothing to send back
    m = v.matte_u8(f)
    before = v.stats()
    out, got = v.chain(f, [("matte", {"mode": 0, "kept": True}), ("blur", {"strength": 0.5})],
                       want_matte=True, matte=m)
    np.testing.assert_array_equal(out, 255 - f)
    after = v.stats()
    assert got is None and after["mattes"] == before["mattes"] and after["kept_mattes"] == before["kept_mattes"] + 1
    with pytest.raises(MatteGone):                                       # not the kept array
        v.chain(f, [("matte", {"mode": 0, "kept": True}), ("blur", {"strength": 0.5})], matte=m.copy())
    with pytest.raises(MatteGone):                                       # SuperRes has to be loaded first
        v.chain(f, [("matte", {"mode": 0, "kept": True}), ("blur", {"strength": 0.5}),
                    ("superres", {"scale": 2.0})], matte=m)
    # a chain that runs GreenScreen replaces the kept matte, and the proxy knows
    v.chain(f, [("matte", {"mode": 0}), ("blur", {"strength": 0.5})])
    calls.clear()
    v.blur(f, m, 0.5)
    assert [c[1] for c in calls] == [[f.nbytes, m.nbytes]]
    v.close()


def test_key_light_then_blur_is_one_matte_and_two_lean_calls_a_frame(client, monkeypatch):
    """The camera's pipeline with the key light before a background effect, through the worker:
    a frame is one matte (bytes), and one chain that names it. Before, the matte crossed as floats
    and went back with the frame, and with a second effect in the pass GreenScreen ran twice."""
    from openbroadcast.core import engines
    from openbroadcast.video.pipeline import EffectRunner
    v = VideoProxy(client, "unused")
    runner = EffectRunner(realtime=True)
    monkeypatch.setattr(runner.hub, "faces", lambda frame: [])
    runner.hub.nvidia_requested = True
    runner.hub.maxine = v
    runner.update({"virtual_key_light": {"strength": 1.0}, "background_blur": {"strength": 0.5}})
    f = np.random.default_rng(1).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    runner.process(f.copy())                                             # (loads)
    calls: list = []
    _sent(v, calls)

    def made() -> tuple:                                                 # (the stand-in counts from its start)
        st = v.stats()
        return st["mattes"], st["kept_mattes"]
    m0, k0 = made()
    for _ in range(3):
        out, _ = runner.process(f.copy())
    assert [c[0] for c in calls] == ["matte_u8", "chain"] * 3
    assert all(c[1] == [f.nbytes] for c in calls)                        # the frame alone, both times
    assert all("kept" in dict(c[2]["steps"])["matte"] for c in calls if c[0] == "chain")
    assert made() == (m0 + 3, k0 + 3)
    info = runner.engine_info()
    assert info["background_blur"]["engine"] == engines.NVIDIA and "one GPU pass" in info["background_blur"]["detail"]
    relit = 255 - out                                                    # the stand-in's blur inverts
    assert not np.array_equal(relit, f) and np.abs(relit.astype(int) - f).max() > 3   # the key light ran before it
    # with super resolution after the blur the pass has two effects: still one matte a frame
    runner.update({"virtual_key_light": {"strength": 1.0}, "background_blur": {"strength": 0.5},
                   "video_super_resolution": {"outputHeight": 180}})
    runner.process(f.copy())
    calls.clear()
    m0, k0 = made()
    out, _ = runner.process(f.copy())
    assert [c[0] for c in calls] == ["matte_u8", "chain"] and out.shape[:2] == (180, 320)
    assert made() == (m0 + 1, k0 + 1)
    # the worker lost the matte between the two calls: GreenScreen runs in the pass, and the frame is NVIDIA's
    real = v.ch.call

    def lose(oid, method, arrays=(), args=None, *a, **k):
        if method == "chain" and any("kept" in p for op, p in args["steps"] if op == "matte"):
            real(v.id, "matte_u8", [f], {"mode": 0, "tag": 1}, 5.0, f.shape[0] * f.shape[1])
        return real(oid, method, arrays, args, *a, **k)
    v.ch.call = lose
    m0, k0 = made()
    out, _ = runner.process(f.copy())
    assert out.shape[:2] == (180, 320) and runner.engine_info()["background_blur"]["engine"] == engines.NVIDIA
    assert made() == (m0 + 3, k0)                                        # ours, the thief's, the pass's own
    v.close()


def test_the_memory_line_has_the_gpus_memory():
    """Windows' counters for the GPU's memory, as one typeperf sample prints them: the adapter
    using the most, its own memory and what it borrows of the computer's."""
    from openbroadcast.core import sysinfo
    text = ('\r\n"(PDH-CSV 4.0)","\\\\PC\\GPU Adapter Memory(luid_0x00000000_0x0001AB8C_phys_0)\\Dedicated Usage",'
            '"\\\\PC\\GPU Adapter Memory(luid_0x00000000_0x0001CEB1_phys_0)\\Dedicated Usage",'
            '"\\\\PC\\GPU Adapter Memory(luid_0x00000000_0x0001AB8C_phys_0)\\Shared Usage",'
            '"\\\\PC\\GPU Adapter Memory(luid_0x00000000_0x0001CEB1_phys_0)\\Shared Usage"\r\n'
            '"12/15/2026 23:42:32.123","10969088000.000000","0.000000","497025024.000000","1048576.000000"\r\n'
            'Exiting, please wait...\r\nThe command completed successfully.\r\n')
    assert sysinfo.parse_gpu_memory(text) == {"gpu_dedicated_mb": 10460, "gpu_shared_mb": 474}
    assert sysinfo.parse_gpu_memory("") == {} and sysinfo.parse_gpu_memory("Error: No valid counters.\r\n") == {}
    # a Windows whose region writes a decimal comma
    assert sysinfo.parse_gpu_memory(text.replace(".000000", ",000000")) == {"gpu_dedicated_mb": 10460, "gpu_shared_mb": 474}
    from openbroadcast.validation import gpu_monitor
    assert gpu_monitor._num("10969088000,500000") == 10969088000.5 and gpu_monitor._num(" ") is None
    assert sysinfo.parse_gpu_memory('"(PDH-CSV 4.0)","\\\\PC\\GPU Adapter Memory(a)\\Dedicated Usage"\r\n'
                                    '"12/15/2026 23:42:32.123"," "\r\n') == {}          # a sample with no value
    assert sysinfo.line({"process_mb": 812, "gpu_dedicated_mb": 10460, "gpu_shared_mb": 474}) == (
        "memory: the application 812 MB, the GPU 10460 MB of its own memory in use and 474 MB of the computer's")
    if os.name != "nt":
        assert sysinfo.gpu_memory() == {}


def test_the_workers_log_says_which_call_was_slow(tmp_path):
    """A call that takes seconds inside the worker (a model's load, its first frames) is a line in
    the worker's own log, with the frame's size: the application's log has only how long it waited,
    and 1.1.25's export could not say where the 54 s of an eye contact load went."""
    spec = LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT),
                                          "OPENBROADCAST_WORKER_FAKE_LOAD": "2.1"}, str(ROOT))
    c = WorkerClient(spec, tmp_path / "worker.log")
    c.start(timeout=60)
    try:
        v = VideoProxy(c, "unused")
        f = np.zeros((90, 160, 3), np.uint8)
        v.matte_u8(f)                                     # loads: 2.1 s in the stand-in
        v.matte_u8(f)                                     # loaded: at once, and not a line
        v.close()
    finally:
        c.stop()
    lines = [x for x in (tmp_path / "worker.log").read_text().splitlines() if " took " in x]
    assert len(lines) == 1 and "matte_u8 on vfx took 2." in lines[0] and "(160x90)" in lines[0], lines


def test_a_background_effect_on_performance_behind_the_key_light_loads_one_person_model(client, monkeypatch):
    """The frame has one matte, in the mode the background effect is set to, whichever effect asks
    first; and a chain that takes the kept matte needs no GreenScreen model at all. Before, the
    key light had the matte made in the quality mode, and the chain behind it loaded the
    performance model, which then never ran."""
    from openbroadcast.video.pipeline import EffectRunner
    v = VideoProxy(client, "unused")
    f = np.random.default_rng(1).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    assert v.chain_needs(f, [("matte", {"mode": 1, "kept": 5}), ("blur", {"strength": 0.5})]) == (
        ("BackgroundBlur", (90, 160)),)
    runner = EffectRunner(realtime=True)
    monkeypatch.setattr(runner.hub, "faces", lambda frame: [])
    runner.hub.nvidia_requested = True
    runner.hub.maxine = v
    runner.update({"virtual_key_light": {"strength": 1.0}, "background_blur": {"strength": 0.5, "mode": "performance"}})
    runner.process(f.copy())                                             # (loads)
    calls: list = []
    _sent(v, calls)
    runner.process(f.copy())
    assert [c[0] for c in calls] == ["matte_u8", "chain"] and calls[0][2]["mode"] == 1
    assert sorted(n for n in v._seen if n[0] == "GreenScreen") == [("GreenScreen", (90, 160), 1)]
    # a matte kept in another mode than the step names is the frame's matte all the same
    m = v.matte_u8(f, 0)
    calls.clear()
    v.chain(f, [("matte", {"mode": 1, "kept": True}), ("blur", {"strength": 0.5})], matte=m)
    assert [c[0] for c in calls] == ["chain"]
    v.close()
