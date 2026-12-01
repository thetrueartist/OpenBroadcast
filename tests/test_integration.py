"""Integration checks across the state, the effect pipelines and the engine reporting, without
devices, GPU or NVIDIA runtimes."""
from __future__ import annotations

import numpy as np

from openbroadcast.core import catalog, engines


def _frame(h: int = 180, w: int = 320) -> np.ndarray:
    rng = np.random.default_rng(1)
    f = np.full((h, w, 3), 120, np.uint8)
    f[40:140, 120:200] = rng.integers(60, 200, (100, 80, 3), dtype=np.uint8)
    return f


def test_every_camera_effect_stacks_and_reports_its_engine(tmp_path, monkeypatch):
    """Every camera effect the conflict rules allow at once, through the state store and one runner,
    as the engine wires them: frames come out, and each effect names the engine that ran it."""
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    from openbroadcast.core.state import StateStore
    from openbroadcast.video.pipeline import EffectRunner
    st = StateStore(tmp_path / "s.json", autosave=False)
    for eid in catalog.CAMERA_PIPELINE_ORDER:
        if eid != "video_frame_generation":
            st.set_effect(eid, True)
    enabled = st.enabled_effects(catalog.CAMERA)
    backgrounds = [e for e in enabled if e.startswith("background_")]
    assert len(backgrounds) == 1                     # the conflict rules keep one background effect
    assert len(enabled) >= 6
    runner = EffectRunner(realtime=True)
    runner.update(enabled)
    f = _frame()
    for _ in range(3):
        out, _alpha = runner.process(f.copy())
        assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3
    info = runner.engine_info()
    assert set(info) == set(enabled)
    assert all(v["engine"] == engines.OPEN and v["fallback"] is None for v in info.values())
    # the user switches to NVIDIA's engine without a runtime: every effect still runs
    # OpenBroadcast's, and every one says why
    runner.hub.nvidia_requested = True
    runner.hub.maxine_unavailable = runner.hub.maxine_ar_unavailable = "no folder set"
    for eff in runner._effects.values():
        eff.last_engine = None
    runner.process(f.copy())
    info = runner.engine_info()
    assert all(v["engine"] == engines.OPEN and v["fallback"] for v in info.values()), info


def test_engine_and_device_choices_survive_a_restart(tmp_path):
    from openbroadcast.core.state import StateStore
    p = tmp_path / "s.json"
    st = StateStore(p, autosave=False)
    st.update_settings(audio_engine="nvidia", video_engine="nvidia", nvidia_afx_dir="C:/maxine/afx",
                       nvidia_vfx_dir="C:/maxine/vfx", nvidia_ar_dir="C:/maxine/ar")
    st.set_device(catalog.MICROPHONE, "mic-123")
    st.set_device(catalog.CAMERA, "cam-9")
    st.set_camera_resolution(1280, 720, 30)
    st.set_effect("noise_removal", True, {"strength": 0.4})
    st.save()
    again = StateStore(p, autosave=False)
    s = again.settings()
    assert (s["audio_engine"], s["video_engine"]) == ("nvidia", "nvidia")
    assert (s["nvidia_afx_dir"], s["nvidia_vfx_dir"], s["nvidia_ar_dir"]) == \
        ("C:/maxine/afx", "C:/maxine/vfx", "C:/maxine/ar")
    assert again.section(catalog.MICROPHONE)["device"] == "mic-123"
    assert again.section(catalog.CAMERA)["device"] == "cam-9"
    assert again.section(catalog.CAMERA)["resolution"] == {"width": 1280, "height": 720, "frameRate": 30.0}
    assert again.effect("noise_removal") == {"enabled": True, "strength": 0.4}


def test_a_failing_nvidia_effect_mid_stream_keeps_the_route_running(monkeypatch):
    """A live route whose NVIDIA effect starts failing keeps producing audio: the chain hands the
    effect to OpenBroadcast's model, and the route's status names the fallback and the reason."""
    import time
    from openbroadcast.audio import effects
    from openbroadcast.audio.engine import AudioRoute, BufferInjector, Recorder
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")

    class _NvidiaThatFails:
        backend = engines.NVIDIA
        effect_id = "noise_removal"
        model_name = "denoiser_48k"
        latency = 0
        calls = 0

        def configure(self, params):
            self.params = dict(params)

        def process(self, x):
            _NvidiaThatFails.calls += 1
            if _NvidiaThatFails.calls > 20:      # works for 200 ms, then the GPU call fails
                raise RuntimeError("CUDA_ERROR_LAUNCH_FAILED")
            return x * 0.5

        def reset(self):
            pass

        def close(self):
            pass

    chain = effects.AudioChain("microphone", allow_download=False)
    nv = _NvidiaThatFails()
    nv.configure({"strength": 1.0})
    chain._effects["noise_removal"] = nv
    chain._active = [nv]
    route = AudioRoute("microphone", chain)
    rec = Recorder(5)
    route.taps.append(rec.tap)
    rec.start()
    tone = (0.3 * np.sin(np.arange(48000) * 2 * np.pi * 300 / 48000)).astype(np.float32)
    route.injector = BufferInjector(tone)
    route.start(None, None)
    t0 = time.time()
    while route.injector is not None and time.time() - t0 < 10:
        time.sleep(0.05)
    route.stop()
    raw, proc = rec.stop()
    assert len(proc) == len(raw) >= 48000                  # never stopped producing audio
    info = route.status()["engines"]["noise_removal"]
    assert info["engine"] == engines.OPEN
    assert "CUDA_ERROR_LAUNCH_FAILED" in info["fallback"]


def test_a_model_changed_on_disk_is_not_loaded(tmp_path, monkeypatch):
    """A cached model is used only while it matches its pinned SHA-256, not just its size."""
    import hashlib
    from openbroadcast.core import models
    data = b"model bytes" * 100
    spec = models.ModelSpec("t", "t/m.onnx", "https://example.invalid/m.onnx",
                            hashlib.sha256(data).hexdigest(), len(data), "MIT", "test")
    monkeypatch.setitem(models.MODELS, "t", spec)
    monkeypatch.setattr(models, "models_dir", lambda: tmp_path)
    monkeypatch.setattr(models, "bundled_models_dir", lambda: tmp_path / "none")
    (tmp_path / "t").mkdir()
    f = tmp_path / "t" / "m.onnx"
    f.write_bytes(data)
    assert models.model_path("t") == f
    f.write_bytes(data[:-1] + b"X")                 # same size, different content
    import os
    os.utime(f, ns=(1, 1))
    assert models.model_path("t") is None
