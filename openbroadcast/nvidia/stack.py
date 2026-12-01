"""NVIDIA's effects stacked as NVIDIA Broadcast stacks them, in one process.

Broadcast runs several effects on every camera frame, and the microphone and speaker routes at the
same time, with all their models loaded together. Run one at a time (vfx_harness, ar_harness,
``openbroadcast.nvidia.afx``), each effect can work and still fail in company: several TensorRT
engines in one CUDA context, the Video Effects and AR runtimes sharing one NVCVImage.dll per
process, work from different streams interleaved. This runs such stacks through OpenBroadcast's
bindings and checks that

* every stage runs on every frame, with each stage's time and the whole frame's time against the
  frame budget (33.3 ms at 30 fps for the camera, 10 ms per audio hop for both routes together);
* effects loaded together do not disturb each other: afterwards, each stage's recorded inputs are
  replayed into a fresh instance of that stage alone, and its outputs must be identical.

    python -m openbroadcast.nvidia.stack camera --vfx <VFX runtime> [--ar <AR runtime>] \\
        --input photo.ppm [--background blur|replace|remove] [--frames 10] [--out last.ppm]
    python -m openbroadcast.nvidia.stack audio --afx <AFX runtime> --input speech.wav \\
        [--speaker other.wav]

Prints one JSON object; exit code 0 when every stage ran and every replay was identical.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import ENGINE

CAMERA_BUDGET_MS = 1000.0 / 30
AUDIO_HOP = 480                     # 10 ms at 48 kHz, OpenBroadcast's hop
AUDIO_BUDGET_MS = 10.0
#: the microphone and speaker routes run together, as in Broadcast with both enabled
AUDIO_ROUTES = (("microphone", "noise_and_echo_removal"), ("speaker", "speaker_noise_removal"))


def _difference(a, b) -> dict:
    """How far two stage outputs are apart: images and audio by largest absolute difference,
    face boxes by count and largest coordinate difference."""
    if isinstance(a, np.ndarray):
        if a.shape != b.shape:
            return {"identical": False, "error": f"shapes {a.shape} and {b.shape}"}
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        return {"identical": bool(not d.any()), "max_abs_diff": float(d.max()) if d.size else 0.0}
    if len(a) != len(b):
        return {"identical": False, "error": f"{len(a)} and {len(b)} boxes"}
    d = max((abs(p - q) for x, y in zip(a, b) for p, q in zip(x, y)), default=0.0)
    return {"identical": d == 0, "max_abs_diff": float(d)}


class Recorder:
    """Times each stage of each frame and keeps its inputs and outputs for the replay."""

    def __init__(self):
        self.calls: dict[str, list[tuple[tuple, object]]] = {}
        self.ms: dict[str, list[float]] = {}

    def __call__(self, name: str, fn: Callable, *inputs):
        t0 = time.perf_counter()
        out = fn(*inputs)
        self.ms.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)
        self.calls.setdefault(name, []).append((tuple(np.copy(x) if isinstance(x, np.ndarray) else x
                                                      for x in inputs), out))
        return out

    def replay(self, name: str, make: Callable[[], tuple[object, Callable]]) -> dict:
        """Feed a fresh instance the stage's recorded inputs in order; compare with the stack's."""
        engine, fn = make()
        worst: dict = {"identical": True, "max_abs_diff": 0.0}
        try:
            for inputs, want in self.calls.get(name, []):
                d = _difference(want, fn(*inputs))
                if not d["identical"]:
                    worst["identical"] = False
                if "error" in d:
                    worst["error"] = d["error"]
                worst["max_abs_diff"] = max(worst["max_abs_diff"], d.get("max_abs_diff", 0.0))
        finally:
            engine.close()
        return worst

    def timing(self) -> dict:
        return {k: {"median_ms": round(float(np.median(v)), 3), "max_ms": round(float(np.max(v)), 3)}
                for k, v in self.ms.items()}


def camera_stack(vfx_dir: Path, ar_dir: Optional[Path], frame: np.ndarray, frames: int,
                 background: str = "blur") -> tuple[dict, np.ndarray]:
    """Video noise removal, eye contact, background (blur, replacement or removal) and auto
    frame's face detection on every frame, all loaded at once."""
    from .vfx import HARNESS_COLOR, MaxineVideo, NvVFX, harness_background
    vapi = NvVFX(vfx_dir)
    aapi = None
    if ar_dir is not None:
        from .ar import MaxineAR, NvAR
        aapi = NvAR(ar_dir)
    h, w = frame.shape[:2]
    bg = harness_background(w, h)
    funcs = {
        "denoise": lambda v, a: lambda x: v.denoise(x, 1.0),
        "eye_contact": lambda v, a: lambda x: a.eye_contact(x),
        "matte": lambda v, a: lambda x: v.matte(x, 0),
        "background": lambda v, a: {
            "blur": lambda x, m: v.blur(x, m, 0.5),
            "replace": lambda x, m: v.composite(x, m, bg),
            "remove": lambda x, m: v.remove(x, m, HARNESS_COLOR)}[background],
        "auto_frame": lambda v, a: lambda x: a.face_boxes(x),
    }

    def engines():
        return (MaxineVideo(vfx_dir, api=vapi),
                MaxineAR(ar_dir, api=aapi) if aapi is not None else None)

    video, ar = engines()
    fn = {k: make(video, ar) for k, make in funcs.items()}
    rec = Recorder()
    totals = []
    try:
        for _ in range(frames):
            t0 = time.perf_counter()
            x = rec("denoise", fn["denoise"], frame)
            if ar is not None:
                x = rec("eye_contact", fn["eye_contact"], x)
            m = rec("matte", fn["matte"], x)
            out = rec("background", fn["background"], x, m)
            if ar is not None:
                rec("auto_frame", fn["auto_frame"], x)
            totals.append((time.perf_counter() - t0) * 1e3)
    finally:
        video.close()
        if ar is not None:
            ar.close()

    def alone(stage: str):
        def make():
            v, a = engines()
            uses_ar = stage in ("eye_contact", "auto_frame")
            if uses_ar:
                v.close()
            elif a is not None:
                a.close()
            return (a if uses_ar else v), funcs[stage](v, a)
        return make

    replay = {stage: rec.replay(stage, alone(stage)) for stage in rec.calls}
    med = float(np.median(totals))
    return {"stack": "camera", "background": background, "frames": frames, "size": [w, h],
            "stages": list(rec.calls), "timing": rec.timing(),
            "frame_ms": {"median": round(med, 3), "max": round(float(np.max(totals)), 3)},
            "realtime_30fps": med <= CAMERA_BUDGET_MS, "replay": replay}, out


def audio_stack(afx_dir: Path, mic: np.ndarray, speaker: np.ndarray) -> tuple[dict, dict]:
    """The microphone and speaker routes' NVIDIA effects hop by hop in one process."""
    from .afx import MaxineAudioEffect, NvAFX
    api = NvAFX(afx_dir)
    fx = {route: MaxineAudioEffect(eid, afx_dir, api=api) for route, eid in AUDIO_ROUTES}
    n = min(len(mic), len(speaker)) // AUDIO_HOP * AUDIO_HOP
    signals = {"microphone": mic[:n], "speaker": speaker[:n]}
    rec = Recorder()
    totals = []
    try:
        for i in range(0, n, AUDIO_HOP):
            t0 = time.perf_counter()
            for route, _eid in AUDIO_ROUTES:
                rec(route, fx[route].process, signals[route][i:i + AUDIO_HOP])
            totals.append((time.perf_counter() - t0) * 1e3)
    finally:
        for f in fx.values():
            f.close()

    def alone(route: str):
        eid = dict(AUDIO_ROUTES)[route]

        def make():
            f = MaxineAudioEffect(eid, afx_dir, api=api)
            return f, f.process
        return make

    replay = {route: rec.replay(route, alone(route)) for route, _eid in AUDIO_ROUTES}
    outputs = {route: np.concatenate([o for _i, o in rec.calls[route]]) for route, _eid in AUDIO_ROUTES}
    p99 = float(np.percentile(totals, 99)) if totals else 0.0
    return {"stack": "audio", "routes": dict(AUDIO_ROUTES), "hops": len(totals), "timing": rec.timing(),
            "hop_ms": {"median": round(float(np.median(totals)), 3) if totals else None, "p99": round(p99, 3)},
            "realtime": p99 <= AUDIO_BUDGET_MS, "replay": replay}, outputs


def main(argv: Optional[list] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="stack", required=True)
    cam = sub.add_parser("camera")
    cam.add_argument("--vfx", required=True, help="Video Effects runtime folder")
    cam.add_argument("--ar", default="", help="AR runtime folder (adds eye contact and auto frame)")
    cam.add_argument("--input", required=True, help="binary PPM")
    cam.add_argument("--background", choices=["blur", "replace", "remove"], default="blur")
    cam.add_argument("--frames", type=int, default=10)
    cam.add_argument("--out", default="", help="write the last frame (PPM)")
    aud = sub.add_parser("audio")
    aud.add_argument("--afx", required=True, help="Audio Effects runtime folder")
    aud.add_argument("--input", required=True, help="48 kHz WAV for the microphone route")
    aud.add_argument("--speaker", default="", help="48 kHz WAV for the speaker route (default: the input, reversed)")
    a = ap.parse_args(argv)
    rec: dict = {"engine": ENGINE}
    try:
        if a.stack == "camera":
            from .vfx import _read_ppm, _write_pnm
            res, last = camera_stack(Path(a.vfx), Path(a.ar) if a.ar else None, _read_ppm(Path(a.input)),
                                     max(1, a.frames), a.background)
            if a.out:
                _write_pnm(Path(a.out), last)
        else:
            from .afx import _read_wav
            mic, sr = _read_wav(Path(a.input))
            spk, sr2 = _read_wav(Path(a.speaker)) if a.speaker else (mic[::-1].copy(), sr)
            if sr != 48000 or sr2 != 48000:
                raise ValueError(f"the routes run at 48 kHz, not {sr} / {sr2} Hz")
            res, _outs = audio_stack(Path(a.afx), mic, spk)
        rec.update(res)
        same = all(r.get("identical") for r in res["replay"].values())
        rec.update(status="ok" if same else "differs",
                   **({} if same else {"error": "a stage alone gave different output than in the stack"}))
    except Exception as e:  # noqa: BLE001
        rec.update(status="failed", error=f"{type(e).__name__}: {e}")
    print(json.dumps(rec))
    return 0 if rec["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
