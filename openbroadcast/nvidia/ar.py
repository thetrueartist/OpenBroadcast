"""NVIDIA Augmented Reality (NvAR) through its public C API, with ctypes.

Declarations follow NVIDIA's MIT-licensed ``nvAR.h`` and ``nvAR_defs.h`` (Maxine AR SDK); the
configuration follows this project's harness (compat/maxine_harness/ar_harness.c), which runs every
feature under the mock driver:

* FaceBoxDetection: the face boxes OpenBroadcast's auto frame follows.
* GazeRedirection: the eye-contact frame, with landmarks, box, gaze vector and head pose as the
  outputs the feature requires.
"""
from __future__ import annotations

import ctypes
import time
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from . import ENGINE, prepare_dll_search
from .vfx import NVCV_BGR, NVCV_CHUNKY, NVCV_CPU, NVCV_GPU, NVCV_U8, NvCVImage

log = logging.getLogger("openbroadcast.nvidia.ar")


def _p(kind: str, name: str) -> bytes:
    """NvAR_Parameter_Input/Output/Config(name) from nvAR_defs.h."""
    return f"NvAR_Parameter_{kind}_{name}".encode()


class NvAR_Rect(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("width", ctypes.c_float),
                ("height", ctypes.c_float)]


class NvAR_BBoxes(ctypes.Structure):
    _fields_ = [("boxes", ctypes.POINTER(NvAR_Rect)), ("num_boxes", ctypes.c_uint8),
                ("max_boxes", ctypes.c_uint8)]


class NvAR_Point2f(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float)]


class NvAR_Quaternion(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class NvARError(RuntimeError):
    pass


class NvAR:
    LIBS = (("NVCVImage.dll", "nvARPose.dll") if sys.platform == "win32"
            else ("libNVCVImage.so", "libnvARPose.so"))

    def __init__(self, runtime_dir: Path):
        runtime_dir = Path(runtime_dir)
        prepare_dll_search(runtime_dir)
        cv = ctypes.CDLL(str(runtime_dir / self.LIBS[0]))
        ar = ctypes.CDLL(str(runtime_dir / self.LIBS[1]))
        H, S, V = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p
        P = ctypes.POINTER(NvCVImage)
        sig = {
            (ar, "NvAR_Create"): [S, ctypes.POINTER(H)],
            (ar, "NvAR_Destroy"): [H],
            (ar, "NvAR_Load"): [H],
            (ar, "NvAR_Run"): [H],
            (ar, "NvAR_SetString"): [H, S, S],
            (ar, "NvAR_SetU32"): [H, S, ctypes.c_uint],
            (ar, "NvAR_SetS32"): [H, S, ctypes.c_int],
            (ar, "NvAR_GetU32"): [H, S, ctypes.POINTER(ctypes.c_uint)],
            (ar, "NvAR_SetObject"): [H, S, V, ctypes.c_ulong],
            (ar, "NvAR_SetF32Array"): [H, S, ctypes.POINTER(ctypes.c_float), ctypes.c_int],
            (ar, "NvAR_SetCudaStream"): [H, S, H],
            (ar, "NvAR_CudaStreamCreate"): [ctypes.POINTER(H)],
            (ar, "NvAR_CudaStreamDestroy"): [H],
            (cv, "NvCVImage_Init"): [P, ctypes.c_uint, ctypes.c_uint, ctypes.c_int, H, ctypes.c_int,
                                     ctypes.c_int, ctypes.c_uint, ctypes.c_uint],
            (cv, "NvCVImage_Alloc"): [P, ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_uint, ctypes.c_uint, ctypes.c_uint],
            (cv, "NvCVImage_Dealloc"): [P],
            (cv, "NvCVImage_Transfer"): [P, P, ctypes.c_float, H, P],
        }
        for (lib, name), args in sig.items():
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = None if name == "NvCVImage_Dealloc" else ctypes.c_int
            setattr(self, name, fn)

    @staticmethod
    def check(status: int, what: str) -> None:
        if status != 0:
            raise NvARError(f"{what} failed: NvCV status {status}")


class NvArFeature:
    """One loaded NvAR feature at a fixed frame size, with a GPU BGR input image."""

    def __init__(self, api: NvAR, feature: str, model_dir: Path, width: int, height: int):
        self.api, self.feature, self.width, self.height = api, feature, width, height
        self.handle, self.stream = ctypes.c_void_p(), ctypes.c_void_p()
        self.src, self.dst, self.tmp = NvCVImage(), NvCVImage(), NvCVImage()
        self._keep: list = []            # output buffers the runtime writes into
        c, h = api.check, None
        c(api.NvAR_CudaStreamCreate(ctypes.byref(self.stream)), "NvAR_CudaStreamCreate")
        c(api.NvAR_Create(feature.encode(), ctypes.byref(self.handle)), f"NvAR_Create({feature})")
        h = self.handle
        try:
            c(api.NvCVImage_Alloc(ctypes.byref(self.src), width, height, NVCV_BGR, NVCV_U8, NVCV_CHUNKY,
                                  NVCV_GPU, 1), "NvCVImage_Alloc")
            md = str(model_dir).encode()
            # runtime 0.8.7 takes ModelDir for the detectors too, though the header lists TRTModelDir
            if not (feature == "FaceBoxDetection" and api.NvAR_SetString(h, _p("Config", "TRTModelDir"), md) == 0):
                c(api.NvAR_SetString(h, _p("Config", "ModelDir"), md), "NvAR_SetString(ModelDir)")
            c(api.NvAR_SetCudaStream(h, _p("Config", "CUDAStream"), self.stream), "NvAR_SetCudaStream")
            # no temporal filtering, the configuration exercised under the mock driver; auto frame
            # smooths the box itself
            c(api.NvAR_SetU32(h, _p("Config", "Temporal"), 0), "NvAR_SetU32(Temporal)")
            if feature == "GazeRedirection":
                c(api.NvAR_SetU32(h, _p("Config", "Landmarks_Size"), 126), "NvAR_SetU32(Landmarks_Size)")
                c(api.NvAR_SetU32(h, _p("Config", "GazeRedirect"), 1), "NvAR_SetU32(GazeRedirect)")
            c(api.NvAR_Load(h), "NvAR_Load")
            c(api.NvAR_SetObject(h, _p("Input", "Image"), ctypes.byref(self.src), ctypes.sizeof(NvCVImage)),
              "NvAR_SetObject(Input Image)")
            self.rects = (NvAR_Rect * 25)()
            self.bboxes = NvAR_BBoxes(self.rects, 0, 25)
            if feature == "FaceBoxDetection":
                c(api.NvAR_SetObject(h, _p("Output", "BoundingBoxes"), ctypes.byref(self.bboxes),
                                     ctypes.sizeof(NvAR_BBoxes)), "NvAR_SetObject(BoundingBoxes)")
            elif feature == "GazeRedirection":
                self._gaze_outputs()
            else:
                raise NvARError(f"{feature}: not wired into OpenBroadcast")
        except Exception:
            self.close()
            raise

    def _gaze_outputs(self) -> None:
        api, h, c = self.api, self.handle, self.api.check
        n = ctypes.c_uint()
        c(api.NvAR_GetU32(h, _p("Config", "Landmarks_Size"), ctypes.byref(n)), "NvAR_GetU32(Landmarks_Size)")
        count = min(int(n.value), 512)
        self.points = (NvAR_Point2f * count)()
        self.conf = (ctypes.c_float * count)()
        self.gaze = (ctypes.c_float * 2)()
        self.head_t = (ctypes.c_float * 3)()
        self.pose = NvAR_Quaternion()
        self._keep += [self.points, self.conf, self.gaze, self.head_t, self.pose]
        c(api.NvAR_SetObject(h, _p("Output", "Landmarks"), self.points, ctypes.sizeof(NvAR_Point2f)),
          "NvAR_SetObject(Landmarks)")
        c(api.NvAR_SetF32Array(h, _p("Output", "LandmarksConfidence"), self.conf, count),
          "NvAR_SetF32Array(LandmarksConfidence)")
        c(api.NvAR_SetObject(h, _p("Output", "BoundingBoxes"), ctypes.byref(self.bboxes),
                             ctypes.sizeof(NvAR_BBoxes)), "NvAR_SetObject(BoundingBoxes)")
        c(api.NvAR_SetS32(h, _p("Input", "Width"), self.width), "NvAR_SetS32(Width)")
        c(api.NvAR_SetS32(h, _p("Input", "Height"), self.height), "NvAR_SetS32(Height)")
        c(api.NvCVImage_Alloc(ctypes.byref(self.dst), self.width, self.height, NVCV_BGR, NVCV_U8, NVCV_CHUNKY,
                              NVCV_GPU, 1), "NvCVImage_Alloc")
        c(api.NvAR_SetObject(h, _p("Output", "Image"), ctypes.byref(self.dst), ctypes.sizeof(NvCVImage)),
          "NvAR_SetObject(Output Image)")
        c(api.NvAR_SetF32Array(h, _p("Output", "OutputGazeVector"), self.gaze, 2), "NvAR_SetF32Array(Gaze)")
        c(api.NvAR_SetF32Array(h, _p("Output", "OutputHeadTranslation"), self.head_t, 3),
          "NvAR_SetF32Array(HeadTranslation)")
        c(api.NvAR_SetObject(h, _p("Output", "HeadPose"), ctypes.byref(self.pose),
                             ctypes.sizeof(NvAR_Quaternion)), "NvAR_SetObject(HeadPose)")

    def _wrap(self, arr: np.ndarray) -> NvCVImage:
        im = NvCVImage()
        self.api.check(self.api.NvCVImage_Init(ctypes.byref(im), arr.shape[1], arr.shape[0], arr.strides[0],
                                               arr.ctypes.data_as(ctypes.c_void_p), NVCV_BGR, NVCV_U8,
                                               NVCV_CHUNKY, NVCV_CPU), "NvCVImage_Init")
        return im

    def run(self, frame_bgr: np.ndarray) -> None:
        frame = np.ascontiguousarray(frame_bgr, np.uint8)
        src = self._wrap(frame)
        self.api.check(self.api.NvCVImage_Transfer(ctypes.byref(src), ctypes.byref(self.src), 1.0, self.stream,
                                                   ctypes.byref(self.tmp)), "NvCVImage_Transfer (upload)")
        self.bboxes.num_boxes = 0
        self.api.check(self.api.NvAR_Run(self.handle), f"NvAR_Run({self.feature})")

    def boxes(self) -> list[tuple[float, float, float, float]]:
        return [(r.x, r.y, r.width, r.height) for r in self.rects[:self.bboxes.num_boxes]]

    def output_image(self) -> np.ndarray:
        out = np.empty((self.height, self.width, 3), np.uint8)
        dst = self._wrap(out)
        self.api.check(self.api.NvCVImage_Transfer(ctypes.byref(self.dst), ctypes.byref(dst), 1.0, self.stream,
                                                   ctypes.byref(self.tmp)), "NvCVImage_Transfer (download)")
        return out

    def close(self) -> None:
        api = self.api
        if self.handle:
            api.NvAR_Destroy(self.handle)
            self.handle = ctypes.c_void_p()
        for im in (self.src, self.dst, self.tmp):
            api.NvCVImage_Dealloc(ctypes.byref(im))
        if self.stream:
            api.NvAR_CudaStreamDestroy(self.stream)
            self.stream = ctypes.c_void_p()


class MaxineAR:
    """NVIDIA's AR features for OpenBroadcast's auto frame and eye contact."""

    backend = ENGINE

    def __init__(self, runtime_dir: Path, api: Optional[NvAR] = None):
        self.model_dir = Path(runtime_dir) / "models"
        self.api = api or NvAR(Path(runtime_dir))
        self._f: dict[str, NvArFeature] = {}
        self._clock: dict = {}
        self._frames = 0

    def _timed(self, what: str, fn):
        t0 = time.perf_counter()
        r = fn()
        self._clock[what] = self._clock.get(what, 0.0) + time.perf_counter() - t0
        return r

    def stats(self) -> dict:
        """Milliseconds a frame since the last call, by feature (upload and run) and download."""
        clock, frames = self._clock, self._frames
        self._clock, self._frames = {}, 0
        return {"frames": frames, **{k: round(1000.0 * v / max(frames, 1), 3) for k, v in clock.items()}}

    def _feature(self, name: str, w: int, h: int) -> NvArFeature:
        f = self._f.get(name)
        if f is None or (f.width, f.height) != (w, h):
            if f is not None:
                f.close()
            t0 = time.perf_counter()
            f = self._f[name] = NvArFeature(self.api, name, self.model_dir, w, h)
            log.info("NVIDIA %s loaded at %dx%d in %.1f s", name, w, h, time.perf_counter() - t0)
        return f

    def face_boxes(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        f = self._feature("FaceBoxDetection", frame.shape[1], frame.shape[0])
        self._frames += 1
        self._timed("FaceBoxDetection", lambda: f.run(frame))
        return f.boxes()

    def eye_contact(self, frame: np.ndarray) -> np.ndarray:
        f = self._feature("GazeRedirection", frame.shape[1], frame.shape[0])
        self._frames += 1
        self._timed("GazeRedirection", lambda: f.run(frame))
        return self._timed("download", f.output_image)

    def close(self) -> None:
        for f in self._f.values():
            f.close()
        self._f = {}


# -- command line: the harness's runs through OpenBroadcast's binding, for the hardware test -------
def main(argv: Optional[list] = None) -> int:
    import argparse
    import json
    from .vfx import _read_ppm, _write_pnm
    ap = argparse.ArgumentParser(description="Run one AR feature on an image through OpenBroadcast's binding.")
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--feature", required=True, choices=["FaceBoxDetection", "GazeRedirection"])
    ap.add_argument("--input", required=True, help="binary PPM")
    ap.add_argument("--out", required=True, help="JSON (boxes) or PPM (gaze-redirected frame)")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--compare", default="", help="ar_harness's *_outputs.json or *_output.ppm")
    a = ap.parse_args(argv)
    rec: dict = {"engine": ENGINE, "feature": a.feature}
    try:
        frame = _read_ppm(Path(a.input))
        ar = MaxineAR(Path(a.runtime))
        for _ in range(max(1, a.frames)):
            out = ar.face_boxes(frame) if a.feature == "FaceBoxDetection" else ar.eye_contact(frame)
        ar.close()
        if a.feature == "FaceBoxDetection":
            Path(a.out).write_text(json.dumps({"boxes": [list(b) for b in out]}))
            rec.update(status="ok", boxes=len(out))
            if a.compare and Path(a.compare).exists():
                ref = json.loads(Path(a.compare).read_text()).get("boxes", [])
                same_n = len(ref) == len(out)
                diff = max((abs(x - y) for r, o in zip(ref, out) for x, y in zip(r, o)), default=0.0)
                rec["compare"] = {"reference": a.compare, "same_count": same_n, "max_abs_diff": diff,
                                  "identical": same_n and diff < 0.01}
        else:
            _write_pnm(Path(a.out), out)
            rec.update(status="ok")
            if a.compare and Path(a.compare).exists():
                ref = _read_ppm(Path(a.compare))
                same = ref.shape == out.shape
                d = np.abs(ref.astype(np.int16) - out.astype(np.int16)) if same else None
                rec["compare"] = {"reference": a.compare, "same_shape": same,
                                  "max_abs_diff": int(d.max()) if d is not None else None,
                                  "identical": bool(d is not None and not d.any())}
    except Exception as e:  # noqa: BLE001
        rec.update(status="failed", error=f"{type(e).__name__}: {e}")
    print(json.dumps(rec))
    return 0 if rec["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
