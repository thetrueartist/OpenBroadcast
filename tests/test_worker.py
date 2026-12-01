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


def test_a_hung_call_times_out_and_the_worker_is_stopped(client):
    p = AudioProxy(client, "noise_removal", "unused")
    t0 = time.monotonic()
    with pytest.raises(WorkerError, match="did not answer"):
        p.ch.call(p.id, "configure", [], {"hang": True}, timeout=1.0)
    assert time.monotonic() - t0 < 5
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


def test_service_loads_ahead_and_restarts_after_a_crash(tmp_path):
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
    p = svc.audio("noise_removal")
    assert np.allclose(p.process(np.ones(480, np.float32)), 0.5)
    with pytest.raises(WorkerError, match="AR runtime is not set up"):
        svc.ar()
    svc.client.proc.kill()
    svc.client.proc.wait(5)
    with pytest.raises(WorkerError, match="starting it again"):
        svc.audio("noise_removal")
    deadline = time.monotonic() + 60
    while svc.state != "ready" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert svc.state == "ready"
    assert np.allclose(svc.audio("room_echo_removal").process(np.ones(480, np.float32)), 0.5)
    svc.stop()
    assert changes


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
    afx_dir = tmp_path / "afx"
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
        chain = AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia")
        chain.update({"noise_removal": {"strength": 1.0}})
        info = chain.backend_info()["noise_removal"]
        assert info["engine"] == engines.NVIDIA and "not NVIDIA" in info["detail"]   # the stand-in says so
        st.update_settings(inference_mode="open_only")
        e._on_state("settings", {"inference_mode": "open_only"})
        assert e.nvidia.state == "off" and nvidia.audio_factory() is None
    finally:
        e.stop()
