"""The three inference modes: what runs each effect, what is reported, and that the mode is the
user's alone. No GPU or NVIDIA runtime: NVIDIA's effects are stand-ins with the same interface."""
from __future__ import annotations

import json

import numpy as np
import pytest

from openbroadcast import nvidia
from openbroadcast.audio import effects as afx
from openbroadcast.core import catalog, engines, modes


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    yield
    nvidia.set_factories()


class FakeNvidia:
    """Stands in for an NVIDIA audio effect (or the worker's proxy of one)."""
    backend = engines.NVIDIA
    latency = 0
    made: list = []

    def __init__(self, effect_id, fail_after=None):
        self.effect_id = effect_id
        self.model_name = {"noise_and_echo_removal": "dereverb_denoiser_48k"}.get(effect_id, effect_id + "_48k")
        self.fail_after = fail_after
        self.calls = 0
        self.closed = False
        FakeNvidia.made.append(effect_id)

    def configure(self, params):
        self.params = dict(params)

    def process(self, x):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("CUDA_ERROR_LAUNCH_FAILED")
        return x * 0.5

    def reset(self):
        pass

    def close(self):
        self.closed = True


def _hop():
    return (0.1 * np.sin(np.arange(480) * 0.07)).astype(np.float32)


# -- settings -------------------------------------------------------------------------------------

def test_profiles_from_1_0_are_migrated_without_choosing_for_the_user(tmp_path):
    from openbroadcast.core.state import StateStore
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"settings": {"audio_engine": "nvidia", "video_engine": "openbroadcast"}}))
    assert StateStore(p, autosave=False).setting("inference_mode") == modes.NVIDIA_PREFERRED
    p.write_text(json.dumps({"settings": {"audio_engine": "openbroadcast", "video_engine": "openbroadcast"}}))
    st = StateStore(p, autosave=False)
    assert st.setting("inference_mode") == "" and modes.mode(st.settings()) == ""
    p.write_text(json.dumps({"settings": {"inference_mode": "open_only", "audio_engine": "nvidia"}}))
    assert StateStore(p, autosave=False).setting("inference_mode") == modes.OPEN_ONLY


def test_a_new_profile_has_no_mode_and_runs_open_models(tmp_path):
    from openbroadcast.core.state import StateStore
    s = StateStore(tmp_path / "s.json", autosave=False).settings()
    assert modes.mode(s) == "" and modes.legacy_engine(modes.mode(s)) == "openbroadcast"
    assert s["setup_completed"] is False


def test_the_engine_never_changes_the_mode(tmp_path, monkeypatch):
    """A strict mode whose NVIDIA runtime is missing stays strict: failures are shown, not
    'fixed' by switching the user to another mode."""
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path))
    from openbroadcast.core.engine import Engine
    from openbroadcast.core.state import StateStore
    st = StateStore(tmp_path / "s.json", autosave=False)
    st.update_settings(inference_mode=modes.NVIDIA_ONLY)
    e = Engine(st, enable_audio=False, enable_video=False)
    e.start()
    e.stop()
    assert st.setting("inference_mode") == modes.NVIDIA_ONLY


# -- audio -----------------------------------------------------------------------------------------

def test_nvidia_only_never_substitutes_an_open_audio_model():
    chain = afx.AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia", strict=True)
    chain.update({"noise_removal": {"strength": 1.0}, "studio_voice": {}})
    x = _hop()
    assert np.array_equal(chain.process(x), x)            # nothing processed it
    info = chain.backend_info()
    assert info["noise_removal"]["engine"] == engines.FAILED and "not set up" in info["noise_removal"]["error"]
    assert info["studio_voice"]["engine"] == engines.FAILED
    assert "no model" in info["studio_voice"]["error"]


def test_nvidia_preferred_discloses_each_fallback():
    chain = afx.AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia", strict=False)
    chain.update({"noise_removal": {"strength": 1.0}})
    info = chain.backend_info()["noise_removal"]
    assert info["engine"] == engines.OPEN and "not set up" in info["fallback"]


def test_open_only_reports_no_fallback():
    chain = afx.AudioChain(catalog.MICROPHONE, allow_download=False, engine="openbroadcast")
    chain.update({"noise_removal": {"strength": 1.0}})
    info = chain.backend_info()["noise_removal"]
    assert info["engine"] == engines.OPEN and info["fallback"] is None and info["error"] is None


def test_a_strict_effect_failing_mid_stream_stops_and_says_why():
    FakeNvidia.made = []
    nvidia.set_factories(audio=lambda eid: FakeNvidia(eid, fail_after=2))
    chain = afx.AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia", strict=True)
    chain.update({"noise_removal": {"strength": 1.0}})
    x = _hop()
    assert np.allclose(chain.process(x), x * 0.5)
    chain.process(x)
    assert np.array_equal(chain.process(x), x)            # failed: passes through, no open model
    info = chain.backend_info()["noise_removal"]
    assert info["engine"] == engines.FAILED and "CUDA_ERROR_LAUNCH_FAILED" in info["error"]


def test_noise_and_echo_together_use_nvidias_combined_model():
    FakeNvidia.made = []
    nvidia.set_factories(audio=lambda eid: FakeNvidia(eid))
    chain = afx.AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia")
    chain.update({"noise_removal": {"strength": 0.8}, "room_echo_removal": {"strength": 0.5}})
    assert FakeNvidia.made == ["noise_and_echo_removal"]
    assert len(chain._active) == 1
    x = _hop()
    assert np.allclose(chain.process(x), x * 0.5)          # one pass, not two
    info = chain.backend_info()
    for eid in ("noise_removal", "room_echo_removal"):
        assert info[eid]["engine"] == engines.NVIDIA
        assert "dereverb_denoiser_48k" in info[eid]["detail"] and "one model" in info[eid]["detail"]
    chain.update({"noise_removal": {"strength": 0.8}})     # echo off: noise alone, its own model
    assert FakeNvidia.made[-1] == "noise_removal"
    assert chain.backend_info()["noise_removal"]["detail"] == "noise_removal_48k"


def test_a_failing_combined_model_splits_into_disclosed_fallbacks():
    FakeNvidia.made = []
    made = {}

    def factory(eid):
        made[eid] = FakeNvidia(eid, fail_after=0 if eid == "noise_and_echo_removal" else None)
        return made[eid]
    nvidia.set_factories(audio=factory)
    chain = afx.AudioChain(catalog.MICROPHONE, allow_download=False, engine="nvidia")
    chain.update({"noise_removal": {"strength": 0.8}, "room_echo_removal": {"strength": 0.5}})
    chain.process(_hop())
    info = chain.backend_info()
    for eid in ("noise_removal", "room_echo_removal"):
        assert info[eid]["engine"] == engines.OPEN and "CUDA_ERROR_LAUNCH_FAILED" in info[eid]["fallback"]
    assert made["noise_and_echo_removal"].closed


# -- video -----------------------------------------------------------------------------------------

def _frame():
    rng = np.random.default_rng(3)
    f = np.full((120, 160, 3), 110, np.uint8)
    f[30:90, 60:100] = rng.integers(60, 200, (60, 40, 3), dtype=np.uint8)
    return f


def test_nvidia_only_passes_video_through_and_reports_each_effect():
    from openbroadcast.video.pipeline import EffectRunner
    runner = EffectRunner(realtime=True)
    runner.hub.nvidia_requested = True
    runner.hub.strict = True
    runner.hub.maxine_unavailable = runner.hub.maxine_ar_unavailable = "not set up"
    runner.update({"video_noise_removal": {"strength": 0.6}, "background_blur": {"strength": 0.8},
                   "vignette": {"strength": 0.5}})
    f = _frame()
    out, _ = runner.process(f.copy())
    assert np.array_equal(out, f)
    info = runner.engine_info()
    assert all(v["engine"] == engines.FAILED for v in info.values()), info
    assert "no runtime model" in info["vignette"]["error"]
    assert info["background_blur"]["error"] == "not set up"


def test_nvidia_only_video_failure_mid_frame_is_reported_not_replaced():
    from openbroadcast.video.pipeline import EffectRunner

    class BrokenMaxine:
        def denoise(self, frame, strength):
            raise RuntimeError("cuLaunchKernel failed")

        def close(self):
            pass
    runner = EffectRunner(realtime=True)
    runner.hub.nvidia_requested = True
    runner.hub.strict = True
    runner.hub.maxine = BrokenMaxine()
    runner.update({"video_noise_removal": {"strength": 0.6}})
    f = _frame()
    out, _ = runner.process(f.copy())
    assert np.array_equal(out, f)
    info = runner.engine_info()["video_noise_removal"]
    assert info["engine"] == engines.FAILED and "cuLaunchKernel failed" in info["error"]
