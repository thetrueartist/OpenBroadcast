"""The NVIDIA Audio Effects engine (openbroadcast/nvidia) against a stand-in library.

NVIDIA's runtime is not available here, so a small C library implementing NvAFX's public API
(nvAudioEffects.h) stands in for it: it checks the call sequence NVIDIA's effects_demo sample uses
and scales each frame by the intensity ratio, so the marshalling of every argument is visible.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

STUB = r"""
#include <stdlib.h>
#include <string.h>
typedef struct { char effect[32]; char model[512]; float intensity; int loaded; unsigned frame; long runs; } fx;
static unsigned frame_size(void) { const char *e = getenv("STUB_FRAME"); return e ? (unsigned)atoi(e) : 480; }
int NvAFX_CreateEffect(const char *code, void **h) {
    if (strcmp(code, "denoiser") && strcmp(code, "dereverb") && strcmp(code, "dereverb_denoiser")) return 6;
    fx *f = calloc(1, sizeof(fx)); strncpy(f->effect, code, 31); f->intensity = 1.0f; *h = f; return 0; }
int NvAFX_DestroyEffect(void *h) { free(h); return 0; }
int NvAFX_SetString(void *h, const char *p, const char *v) {
    if (strcmp(p, "model_path")) return 3; strncpy(((fx *)h)->model, v, 511); return 0; }
int NvAFX_SetU32(void *h, const char *p, unsigned v) {
    (void)h; return (!strcmp(p, "num_streams") && v == 1) || (!strcmp(p, "use_default_gpu") && v == 1) ? 0 : 3; }
int NvAFX_SetFloat(void *h, const char *p, float v) {
    if (strcmp(p, "intensity_ratio") || v < 0 || v > 1) return 3; ((fx *)h)->intensity = v; return 0; }
int NvAFX_Load(void *h) {
    fx *f = h; const char *m = strrchr(f->model, '/'); m = m ? m + 1 : f->model;
    char want[64]; strcpy(want, f->effect); strcat(want, "_48k.trtpkg");
    if (strcmp(m, want)) return 8;
    f->frame = frame_size(); f->loaded = 1; return 0; }
int NvAFX_GetU32(void *h, const char *p, unsigned *v) {
    fx *f = h; if (!f->loaded) return 1;
    if (!strcmp(p, "input_sample_rate")) *v = 48000;
    else if (!strcmp(p, "num_input_samples_per_frame") || !strcmp(p, "num_output_samples_per_frame")) *v = f->frame;
    else if (!strcmp(p, "num_input_channels") || !strcmp(p, "num_output_channels")) *v = 1;
    else return 3;
    return 0; }
int NvAFX_Run(void *h, const float **in, float **out, unsigned n, unsigned ch) {
    fx *f = h; if (!f->loaded || n != f->frame || ch != 1) return 3;
    for (unsigned i = 0; i < n; ++i) out[0][i] = in[0][i] * f->intensity;
    f->runs++; return 0; }
int NvAFX_Reset(void *h) { ((fx *)h)->runs = 0; return 0; }
"""


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("afx-runtime")
    (d / "stub.c").write_text(STUB)
    subprocess.run([cc, "-shared", "-fPIC", "-O1", "-o", str(d / "libnv_audiofx.so"), str(d / "stub.c")],
                   check=True)
    (d / "models").mkdir()
    for stem in ("denoiser_48k", "dereverb_48k", "dereverb_denoiser_48k"):
        (d / "models" / f"{stem}.trtpkg").write_bytes(b"\0")
    return d


def test_runs_nvidia_model_frame_by_frame(runtime):
    from openbroadcast.nvidia.afx import MaxineAudioEffect
    eff = MaxineAudioEffect("noise_removal", runtime)
    assert eff.backend == "nvidia-maxine" and eff.latency == 0
    eff.configure({"strength": 0.25})
    x = np.random.default_rng(1).uniform(-1, 1, 480).astype(np.float32)
    np.testing.assert_array_equal(eff.process(x), x * np.float32(0.25))
    eff.close()


def test_other_frame_sizes_are_buffered(runtime, monkeypatch):
    from openbroadcast.nvidia.afx import MaxineAudioEffect
    monkeypatch.setenv("STUB_FRAME", "512")
    eff = MaxineAudioEffect("room_echo_removal", runtime)
    assert eff.latency == 512
    eff.configure({"strength": 0.5})
    x = np.random.default_rng(2).uniform(-1, 1, 480 * 20).astype(np.float32)
    y = np.concatenate([eff.process(x[i:i + 480]) for i in range(0, len(x), 480)])
    assert len(y) == len(x)
    np.testing.assert_array_equal(y[512:], x[:-512] * np.float32(0.5))
    assert not y[:512].any()
    eff.close()


def test_chain_selects_the_engine_and_falls_back(runtime, monkeypatch):
    from openbroadcast.audio import effects
    from openbroadcast.nvidia import afx
    monkeypatch.setattr(effects, "NoiseRemoval", _Open)
    monkeypatch.setattr(effects, "StudioVoice", lambda dl: _Open("studio_voice"))
    nv = effects.create_effect("noise_removal", False, "nvidia", str(runtime))
    assert isinstance(nv, afx.MaxineAudioEffect)
    nv.close()
    # no public NVIDIA model: OpenBroadcast's own, and it says so
    sv = effects.create_effect("studio_voice", False, "nvidia", str(runtime))
    assert getattr(sv, "backend", "") != "nvidia-maxine"
    # no runtime configured
    monkeypatch.delenv("OPENBROADCAST_NVIDIA_AFX", raising=False)
    nr = effects.create_effect("noise_removal", False, "nvidia", None)
    assert getattr(nr, "backend", "") != "nvidia-maxine"
    chain = effects.AudioChain("microphone", allow_download=False, engine="nvidia", nvidia_dir=str(runtime))
    chain.update({"noise_removal": {"strength": 1.0}})
    assert chain.backend_info() == {"noise_removal": "nvidia-maxine"}
    chain.reload(engine="openbroadcast")
    chain.update({"noise_removal": {"strength": 1.0}})
    assert chain.backend_info()["noise_removal"] != "nvidia-maxine"


def test_errors_name_the_status(runtime):
    from openbroadcast.nvidia.afx import NvAFX, NvAfxEffect, NvAFXError
    api = NvAFX(runtime)
    with pytest.raises(NvAFXError, match="EFFECT_NOT_AVAILABLE"):
        NvAfxEffect(api, b"aec", runtime / "models" / "denoiser_48k.trtpkg")
    with pytest.raises(NvAFXError, match="MODEL_LOAD_FAILED"):
        NvAfxEffect(api, b"denoiser", runtime / "models" / "dereverb_48k.trtpkg")


class _Open:
    """Stands in for OpenBroadcast's own effect, which would load ONNX models."""
    backend = "openbroadcast"
    latency = 0

    def __init__(self, eid, allow_download=False):
        self.effect_id = eid

    def configure(self, params):
        pass

    def process(self, x):
        return x

    def reset(self):
        pass


def test_command_line_processes_a_file_and_compares(runtime, tmp_path):
    import json
    import subprocess
    import sys
    import wave
    rng = np.random.default_rng(3)
    x = (rng.uniform(-0.5, 0.5, 48000) * 32767).astype("<i2")
    src = tmp_path / "in.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(x.tobytes())
    out1, out2 = tmp_path / "a.wav", tmp_path / "b.wav"
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "-m", "openbroadcast.nvidia.afx", "--runtime", str(runtime), "--input", str(src)]
    r1 = subprocess.run(cmd + ["--out", str(out1), "--strength", "0.5"], capture_output=True, text=True, cwd=root)
    rec = json.loads(r1.stdout.strip().splitlines()[-1])
    assert r1.returncode == 0 and rec["status"] == "ok" and rec["frames"] == 100, r1.stdout + r1.stderr
    r2 = subprocess.run(cmd + ["--out", str(out2), "--strength", "0.5", "--compare", str(out1)],
                        capture_output=True, text=True, cwd=root)
    assert json.loads(r2.stdout.strip().splitlines()[-1])["compare"]["identical"] is True
