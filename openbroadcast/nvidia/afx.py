r"""NVIDIA Audio Effects (NvAFX) through its public C API, with ctypes.

The declarations follow NVIDIA's MIT-licensed ``nvAudioEffects.h`` (Maxine AFX SDK), and the call
sequence follows its ``effects_demo`` sample: create the effect, set the model path, load, query
the frame size and channel counts, then run one frame at a time on planar float buffers.

The module needs only NumPy, so the hardware test can run it on its own:

    python -m openbroadcast.nvidia.afx --runtime C:\maxine\afx-ampere --effect noise_removal ^
        --input noisy_48k.wav --out cleaned.wav [--compare reference.wav]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import sys
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from . import ENGINE, prepare_dll_search

log = logging.getLogger("openbroadcast.nvidia.afx")

STATUS = {0: "SUCCESS", 1: "FAILED", 2: "INVALID_HANDLE", 3: "INVALID_PARAM", 4: "IMMUTABLE_PARAM",
          5: "INSUFFICIENT_DATA", 6: "EFFECT_NOT_AVAILABLE", 7: "OUTPUT_BUFFER_TOO_SMALL",
          8: "MODEL_LOAD_FAILED", 9: "32_SERVER_NOT_REGISTERED", 10: "32_COM_ERROR",
          11: "GPU_UNSUPPORTED", 12: "CUDA_CONTEXT_CREATION_FAILED"}

# effect and parameter selectors (nvAudioEffects.h)
EFFECT_DENOISER = b"denoiser"
EFFECT_DEREVERB = b"dereverb"
EFFECT_DEREVERB_DENOISER = b"dereverb_denoiser"
PARAM_MODEL_PATH = b"model_path"
PARAM_INTENSITY_RATIO = b"intensity_ratio"
PARAM_INPUT_SAMPLE_RATE = b"input_sample_rate"
PARAM_NUM_INPUT_CHANNELS = b"num_input_channels"
PARAM_NUM_OUTPUT_CHANNELS = b"num_output_channels"
PARAM_NUM_INPUT_SAMPLES_PER_FRAME = b"num_input_samples_per_frame"
PARAM_NUM_OUTPUT_SAMPLES_PER_FRAME = b"num_output_samples_per_frame"

#: OpenBroadcast effect id -> (NvAFX effect, model file stem). Studio Voice has no public model.
EFFECTS = {
    "noise_removal": (EFFECT_DENOISER, "denoiser_48k"),
    "speaker_noise_removal": (EFFECT_DENOISER, "denoiser_48k"),
    "room_echo_removal": (EFFECT_DEREVERB, "dereverb_48k"),
    "speaker_echo_removal": (EFFECT_DEREVERB, "dereverb_48k"),
    "noise_and_echo_removal": (EFFECT_DEREVERB_DENOISER, "dereverb_denoiser_48k"),
}


class NvAFXError(RuntimeError):
    pass


#: the file for NVIDIA's own Audio Effects log; the application sets it for the NVIDIA worker only
LOG_ENV = "OPENBROADCAST_NVAFX_LOG"
_logging = False


def nvidia_log(lib) -> Optional[int]:
    """Turn on NVIDIA's own log of what the runtime does (why a model does not load, say), once per
    process, when OPENBROADCAST_NVAFX_LOG is set. NvAFX_InitializeLogger(level, target, filename,
    callback, userdata): in the pinned 1.6 runtimes target 1 is a file (it created the named file on
    an RX 9070 XT, but left it empty when the worker crashed: a file is buffered), so target 0,
    standard error, is used: unbuffered, into the worker's log. Level 3 is everything. Returns
    NVIDIA's status, or None when not turned on."""
    global _logging
    path = os.environ.get(LOG_ENV)
    if _logging or not path or not hasattr(lib, "NvAFX_InitializeLogger"):
        return None
    fn = lib.NvAFX_InitializeLogger
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    name = path.encode("mbcs", "replace") if sys.platform == "win32" else os.fsencode(path)
    _logging = True
    rc = fn(3, 0, name, None, None)
    log.info("NVIDIA's Audio Effects log turned on (status %s)", rc)
    return rc


class NvAFX:
    """The runtime library, with every function this module uses declared."""

    LIBRARY = "NVAudioEffects.dll" if sys.platform == "win32" else "libnv_audiofx.so"

    def __init__(self, runtime_dir: Path, library: Optional[str] = None):
        path = Path(library) if library else Path(runtime_dir) / self.LIBRARY
        prepare_dll_search(path.parent)          # its dependencies (TensorRT, cuBLAS, cuFFT) sit beside it
        self.lib = ctypes.CDLL(str(path))
        nvidia_log(self.lib)
        H, S, U, F = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint, ctypes.c_float
        sig = {
            "NvAFX_CreateEffect": [S, ctypes.POINTER(H)],
            "NvAFX_DestroyEffect": [H],
            "NvAFX_SetU32": [H, S, U],
            "NvAFX_SetString": [H, S, S],
            "NvAFX_SetFloat": [H, S, F],
            "NvAFX_GetU32": [H, S, ctypes.POINTER(U)],
            "NvAFX_Load": [H],
            "NvAFX_Run": [H, ctypes.POINTER(ctypes.POINTER(F)), ctypes.POINTER(ctypes.POINTER(F)), U, U],
            "NvAFX_Reset": [H],
        }
        for name, args in sig.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = ctypes.c_int
            setattr(self, name[len("NvAFX_"):], fn)

    @staticmethod
    def check(status: int, what: str) -> None:
        if status != 0:
            raise NvAFXError(f"NvAFX_{what} failed: {STATUS.get(status, status)}")


class NvAfxEffect:
    """One loaded NvAFX effect on mono float audio."""

    def __init__(self, api: NvAFX, effect: bytes, model: Path, intensity: float = 1.0):
        self.api = api
        self.handle = ctypes.c_void_p()
        api.check(api.CreateEffect(effect, ctypes.byref(self.handle)), "CreateEffect")
        try:
            # as in NVIDIA's effects_demo: one stream (the default), and the runtime picks the GPU
            api.check(api.SetString(self.handle, PARAM_MODEL_PATH, str(model).encode()), "SetString(model_path)")
            api.check(api.SetFloat(self.handle, PARAM_INTENSITY_RATIO, float(intensity)), "SetFloat(intensity_ratio)")
            api.check(api.Load(self.handle), "Load")
            self.sample_rate = self._u32(PARAM_INPUT_SAMPLE_RATE)
            self.frame = self._u32(PARAM_NUM_INPUT_SAMPLES_PER_FRAME)
            self.out_frame = self._u32(PARAM_NUM_OUTPUT_SAMPLES_PER_FRAME)
            self.in_channels = self._u32(PARAM_NUM_INPUT_CHANNELS)
            self.out_channels = self._u32(PARAM_NUM_OUTPUT_CHANNELS)
        except Exception:
            api.DestroyEffect(self.handle)
            raise
        if self.in_channels != 1 or self.out_channels != 1 or self.out_frame != self.frame:
            raise NvAFXError(f"unexpected stream shape: {self.in_channels}->{self.out_channels} channels, "
                             f"{self.frame}->{self.out_frame} samples per frame")
        self._in = np.zeros(self.frame, np.float32)
        self._out = np.zeros(self.frame, np.float32)
        F = ctypes.POINTER(ctypes.c_float)
        self._in_ptrs = (F * 1)(self._in.ctypes.data_as(F))
        self._out_ptrs = (F * 1)(self._out.ctypes.data_as(F))

    def _u32(self, param: bytes) -> int:
        v = ctypes.c_uint()
        self.api.check(self.api.GetU32(self.handle, param, ctypes.byref(v)), f"GetU32({param.decode()})")
        return int(v.value)

    def set_intensity(self, ratio: float) -> None:
        self.api.check(self.api.SetFloat(self.handle, PARAM_INTENSITY_RATIO, float(ratio)),
                       "SetFloat(intensity_ratio)")

    def run_frame(self, x: np.ndarray) -> np.ndarray:
        self._in[:] = x
        self.api.check(self.api.Run(self.handle, self._in_ptrs, self._out_ptrs, self.frame, 1), "Run")
        return self._out.copy()

    def reset(self) -> None:
        self.api.check(self.api.Reset(self.handle), "Reset")

    def close(self) -> None:
        if self.handle:
            self.api.DestroyEffect(self.handle)
            self.handle = ctypes.c_void_p()


class MaxineAudioEffect:
    """An OpenBroadcast audio effect backed by NVIDIA's original model (same interface as
    openbroadcast.audio.effects.AudioEffect: configure, process, reset).

    OpenBroadcast processes 480-sample hops at 48 kHz; NvAFX's 48 kHz models take 10 ms frames
    too, and any other frame size is buffered (adding one frame of latency).
    """

    backend = ENGINE

    def __init__(self, effect_id: str, runtime_dir: Path, api: Optional[NvAFX] = None):
        if effect_id not in EFFECTS:
            raise KeyError(f"{effect_id}: no public NVIDIA model")
        self.effect_id = effect_id
        nv_effect, stem = EFFECTS[effect_id]
        self.model_name = stem
        model = Path(runtime_dir) / "models" / f"{stem}.trtpkg"
        if not model.is_file():
            raise FileNotFoundError(model)
        self.api = api or NvAFX(runtime_dir)
        self.fx = NvAfxEffect(self.api, nv_effect, model)
        if self.fx.sample_rate != 48000:
            raise NvAFXError(f"{stem} runs at {self.fx.sample_rate} Hz, not 48000")
        self.latency = 0 if self.fx.frame == 480 else self.fx.frame
        self._pending = np.zeros(0, np.float32)
        self._ready = np.zeros(self.latency, np.float32)
        log.info("%s: NVIDIA %s, %d samples per frame", effect_id, stem, self.fx.frame)

    def configure(self, params: dict) -> None:
        self.params = dict(params)
        self.fx.set_intensity(float(params.get("strength", 1.0)))

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if self.latency == 0 and len(x) == self.fx.frame:
            return self.fx.run_frame(x)
        self._pending = np.concatenate([self._pending, x])
        while len(self._pending) >= self.fx.frame:
            self._ready = np.concatenate([self._ready, self.fx.run_frame(self._pending[:self.fx.frame])])
            self._pending = self._pending[self.fx.frame:]
        out, self._ready = self._ready[:len(x)], self._ready[len(x):]
        return out

    def reset(self) -> None:
        self.fx.reset()
        self._pending = np.zeros(0, np.float32)
        self._ready = np.zeros(self.latency, np.float32)

    def close(self) -> None:
        self.fx.close()


# -- command line: one file through NVIDIA's model, for the hardware test -----------------------
def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"{path}: 16-bit PCM expected")
    x = np.frombuffer(raw, "<i2").astype(np.float32).reshape(-1, ch).mean(axis=1) / 32768
    return x, sr


def _write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run one file through NVIDIA's model the way OpenBroadcast does.")
    ap.add_argument("--runtime", required=True, help="folder with NVAudioEffects.dll and models/")
    ap.add_argument("--effect", default="noise_removal", choices=sorted(EFFECTS))
    ap.add_argument("--input", required=True, help="48 kHz 16-bit WAV")
    ap.add_argument("--out", required=True, help="output WAV")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--compare", default="", help="another output of the same model to compare with")
    a = ap.parse_args(argv)
    rec: dict = {"engine": ENGINE, "effect": a.effect}
    try:
        x, sr = _read_wav(Path(a.input))
        if sr != 48000:
            raise ValueError(f"{a.input}: {sr} Hz, 48000 expected")
        eff = MaxineAudioEffect(a.effect, Path(a.runtime))
        eff.configure({"strength": a.strength})
        hop, n = 480, len(x) // 480 * 480
        times, out = [], np.zeros(n, np.float32)
        for i in range(0, n, hop):
            t0 = time.perf_counter()
            out[i:i + hop] = eff.process(x[i:i + hop])
            times.append((time.perf_counter() - t0) * 1e3)
        eff.close()
        out = out[eff.latency:] if eff.latency else out
        _write_wav(Path(a.out), out, sr)
        rec.update(status="ok", frames=len(times), latency_samples=eff.latency,
                   ms_per_hop_median=float(np.median(times)), ms_per_hop_p99=float(np.percentile(times, 99)),
                   out_rms=float(np.sqrt(np.mean(out ** 2))), nan=bool(np.isnan(out).any()))
        if a.compare and Path(a.compare).exists():
            ref, _ = _read_wav(Path(a.compare))
            got, _ = _read_wav(Path(a.out))
            m = min(len(ref), len(got))
            d = np.abs(ref[:m] - got[:m])
            rec["compare"] = {"reference": a.compare, "samples": m, "max_abs_diff": float(d.max()) if m else None,
                              "identical": bool(m and not d.any())}
    except Exception as e:  # noqa: BLE001
        rec.update(status="failed", error=f"{type(e).__name__}: {e}")
    print(json.dumps(rec))
    return 0 if rec["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
