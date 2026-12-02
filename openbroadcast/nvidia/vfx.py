"""NVIDIA Video Effects (NvVFX) through its public C API, with ctypes.

Declarations follow NVIDIA's MIT-licensed ``nvVideoEffects.h`` and ``nvCVImage.h`` (Maxine VFX
SDK); the image formats and the call sequence follow this project's harness
(compat/maxine_harness/vfx_harness.c), which runs every effect under the mock driver:

* GreenScreen: BGR u8 frame in, alpha u8 matte out.
* BackgroundBlur: BGR u8 frame and alpha u8 matte in, BGR u8 frame out.
* Denoising: BGR f32 planar in and out (scaled by 1/255), with a state object for its temporal
  filter.
* Background replacement and removal: NVCVImage's own GPU compositing (NvCVImage_Composite over
  a picture, NvCVImage_CompositeOverConstant over a colour) with the GreenScreen matte. NVIDIA's
  CPU compositing computes round((frame * m + background * (255 - m)) / 255) exactly; the
  harness checks the GPU code against that.

Frames cross to and from the GPU with NvCVImage_Transfer from numpy buffers wrapped in place
(NvCVImage_Init), so there is one copy each way.
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from . import ENGINE

log = logging.getLogger("openbroadcast.nvidia.vfx")

# NvCVImage_PixelFormat / NvCVImage_ComponentType / layout / memory space (nvCVImage.h)
NVCV_A, NVCV_BGR = 2, 5
NVCV_U8, NVCV_F32 = 1, 7
NVCV_CHUNKY, NVCV_PLANAR = 0, 1
NVCV_CPU, NVCV_GPU = 0, 1


class NvCVImage(ctypes.Structure):
    _fields_ = [("width", ctypes.c_uint), ("height", ctypes.c_uint), ("pitch", ctypes.c_int),
                ("pixelFormat", ctypes.c_int), ("componentType", ctypes.c_int),
                ("pixelBytes", ctypes.c_ubyte), ("componentBytes", ctypes.c_ubyte),
                ("numComponents", ctypes.c_ubyte), ("planar", ctypes.c_ubyte), ("gpuMem", ctypes.c_ubyte),
                ("colorspace", ctypes.c_ubyte), ("reserved", ctypes.c_ubyte * 2),
                ("pixels", ctypes.c_void_p), ("deletePtr", ctypes.c_void_p), ("deleteProc", ctypes.c_void_p),
                ("bufferBytes", ctypes.c_ulonglong)]


assert ctypes.sizeof(NvCVImage) == 64, "NvCVImage layout differs from nvCVImage.h"


class NvVFXError(RuntimeError):
    pass


class NvVFX:
    """NVVideoEffects and NVCVImage, with every function this module uses declared."""

    LIBS = (("NVCVImage.dll", "NVVideoEffects.dll") if sys.platform == "win32"
            else ("libNVCVImage.so", "libNVVideoEffects.so"))

    def __init__(self, runtime_dir: Path):
        runtime_dir = Path(runtime_dir)
        if sys.platform == "win32":
            os.add_dll_directory(str(runtime_dir))
        cv = ctypes.CDLL(str(runtime_dir / self.LIBS[0]))
        vfx = ctypes.CDLL(str(runtime_dir / self.LIBS[1]))
        H, S, P = ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(NvCVImage)
        sig = {
            (vfx, "NvVFX_CreateEffect"): [S, ctypes.POINTER(H)],
            (vfx, "NvVFX_DestroyEffect"): [H],
            (vfx, "NvVFX_SetString"): [H, S, S],
            (vfx, "NvVFX_SetU32"): [H, S, ctypes.c_uint],
            (vfx, "NvVFX_SetF32"): [H, S, ctypes.c_float],
            (vfx, "NvVFX_SetImage"): [H, S, P],
            (vfx, "NvVFX_SetCudaStream"): [H, S, H],
            (vfx, "NvVFX_SetStateObjectHandleArray"): [H, S, ctypes.POINTER(H)],
            (vfx, "NvVFX_AllocateState"): [H, ctypes.POINTER(H)],
            (vfx, "NvVFX_DeallocateState"): [H, H],
            (vfx, "NvVFX_Load"): [H],
            (vfx, "NvVFX_Run"): [H, ctypes.c_int],
            (vfx, "NvVFX_CudaStreamCreate"): [ctypes.POINTER(H)],
            (vfx, "NvVFX_CudaStreamDestroy"): [H],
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
            fn.restype = None if name in ("NvVFX_DestroyEffect", "NvCVImage_Dealloc") else ctypes.c_int
            setattr(self, name.split("_", 1)[1] if lib is vfx else name, fn)
        # exported by the runtime though not declared in every header version
        self.sync = getattr(vfx, "NvVFX_CudaStreamSynchronize", None)
        if self.sync is not None:
            self.sync.argtypes, self.sync.restype = [H], ctypes.c_int
        for name, args in (("NvCVImage_Composite", [P, P, P, P, H]),
                           ("NvCVImage_CompositeOverConstant", [P, P, H, P, H])):
            fn = getattr(cv, name, None)
            if fn is not None:
                fn.argtypes, fn.restype = args, ctypes.c_int
            setattr(self, name, fn)

    @staticmethod
    def check(status: int, what: str) -> None:
        if status != 0:
            raise NvVFXError(f"{what} failed: NvCV status {status}")


class _GpuFrames:
    """GPU images at a fixed frame size on one CUDA stream, and copies to and from numpy."""

    def __init__(self, api: NvVFX, width: int, height: int):
        self.api, self.width, self.height = api, width, height
        self.stream = ctypes.c_void_p()
        self.tmp = NvCVImage()
        self._gpu: list[NvCVImage] = []
        api.check(api.CudaStreamCreate(ctypes.byref(self.stream)), "NvVFX_CudaStreamCreate")

    def _gpu_image(self, fmt: int, ctype: int, layout: int, size: Optional[tuple] = None) -> NvCVImage:
        im = NvCVImage()
        w, h = size or (self.width, self.height)
        self.api.check(self.api.NvCVImage_Alloc(ctypes.byref(im), w, h, fmt, ctype, layout, NVCV_GPU, 1),
                       "NvCVImage_Alloc")
        self._gpu.append(im)
        return im

    def _wrap(self, arr: np.ndarray, fmt: int) -> NvCVImage:
        """A CPU NvCVImage over a contiguous uint8 numpy image, without copying."""
        im = NvCVImage()
        self.api.check(self.api.NvCVImage_Init(ctypes.byref(im), arr.shape[1], arr.shape[0], arr.strides[0],
                                               arr.ctypes.data_as(ctypes.c_void_p), fmt, NVCV_U8, NVCV_CHUNKY,
                                               NVCV_CPU), "NvCVImage_Init")
        return im

    def _up(self, arr: np.ndarray, fmt: int, gpu: NvCVImage, scale: float = 1.0) -> None:
        src = self._wrap(arr, fmt)
        self.api.check(self.api.NvCVImage_Transfer(ctypes.byref(src), ctypes.byref(gpu), scale, self.stream,
                                                   ctypes.byref(self.tmp)), "NvCVImage_Transfer (upload)")

    def _down(self, gpu: NvCVImage, channels: int, scale: float = 1.0, size: Optional[tuple] = None) -> np.ndarray:
        w, h = size or (self.width, self.height)
        out = np.empty((h, w) if channels == 1 else (h, w, 3), np.uint8)
        dst = self._wrap(out, NVCV_A if channels == 1 else NVCV_BGR)
        self.api.check(self.api.NvCVImage_Transfer(ctypes.byref(gpu), ctypes.byref(dst), scale, self.stream,
                                                   ctypes.byref(self.tmp)), "NvCVImage_Transfer (download)")
        if self.api.sync is not None:
            self.api.check(self.api.sync(self.stream), "NvVFX_CudaStreamSynchronize")
        return out

    def _frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        frame = np.ascontiguousarray(frame_bgr, np.uint8)
        if frame.shape[:2] != (self.height, self.width):
            raise NvVFXError(f"frame {frame.shape[1]}x{frame.shape[0]}, loaded for {self.width}x{self.height}")
        return frame

    def close(self) -> None:
        for im in self._gpu + [self.tmp]:
            self.api.NvCVImage_Dealloc(ctypes.byref(im))
        self._gpu = []
        if self.stream:
            self.api.CudaStreamDestroy(self.stream)
            self.stream = ctypes.c_void_p()


class NvCompositor(_GpuFrames):
    """NVIDIA's own compositing on the GPU: a frame over a picture (NvCVImage_Composite) or over a
    colour (NvCVImage_CompositeOverConstant), through a matte."""

    def __init__(self, api: NvVFX, width: int, height: int):
        if api.NvCVImage_Composite is None or api.NvCVImage_CompositeOverConstant is None:
            raise NvVFXError("this NVCVImage has no compositing functions")
        super().__init__(api, width, height)
        try:
            self.fg = self._gpu_image(NVCV_BGR, NVCV_U8, NVCV_CHUNKY)
            self.bg = self._gpu_image(NVCV_BGR, NVCV_U8, NVCV_CHUNKY)
            self.mat = self._gpu_image(NVCV_A, NVCV_U8, NVCV_CHUNKY)
            self.dst = self._gpu_image(NVCV_BGR, NVCV_U8, NVCV_CHUNKY)
            # the constant colour is a 1x1 background and must be in GPU memory like the rest
            self.color = self._gpu_image(NVCV_BGR, NVCV_U8, NVCV_CHUNKY, size=(1, 1))
        except Exception:
            self.close()
            raise
        self._color: Optional[tuple] = None

    def run(self, frame_bgr: np.ndarray, matte_u8: np.ndarray, background: Optional[np.ndarray] = None,
            color_bgr: Optional[tuple] = None) -> np.ndarray:
        api = self.api
        self._up(self._frame(frame_bgr), NVCV_BGR, self.fg)
        self._up(np.ascontiguousarray(matte_u8, np.uint8), NVCV_A, self.mat)
        if background is not None:
            self._up(self._frame(background), NVCV_BGR, self.bg)
            api.check(api.NvCVImage_Composite(ctypes.byref(self.fg), ctypes.byref(self.bg), ctypes.byref(self.mat),
                                              ctypes.byref(self.dst), self.stream), "NvCVImage_Composite")
        else:
            color = tuple(int(c) for c in (color_bgr or (0, 0, 0)))
            if color != self._color:
                self._up(np.array([[color]], np.uint8), NVCV_BGR, self.color)
                self._color = color
            api.check(api.NvCVImage_CompositeOverConstant(ctypes.byref(self.fg), ctypes.byref(self.mat),
                                                          self.color.pixels, ctypes.byref(self.dst), self.stream),
                      "NvCVImage_CompositeOverConstant")
        return self._down(self.dst, 3)


class _Carrier(_GpuFrames):
    """The frame a chain of effects works on, in GPU memory."""

    def __init__(self, api: NvVFX, width: int, height: int):
        super().__init__(api, width, height)
        try:
            self.cur = self._gpu_image(NVCV_BGR, NVCV_U8, NVCV_CHUNKY)
        except Exception:
            self.close()
            raise


class NvVfxEffect(_GpuFrames):
    """One loaded NvVFX effect at a fixed frame size."""

    def __init__(self, api: NvVFX, effect: str, model_dir: Path, width: int, height: int,
                 mode: Optional[int] = None, strength: Optional[float] = None,
                 out_size: Optional[tuple] = None):
        super().__init__(api, width, height)
        self.effect = effect
        self.handle = ctypes.c_void_p()
        self.state = (ctypes.c_void_p * 1)()
        #: SuperRes writes a larger image than it reads
        self.out_size = out_size if effect == "SuperRes" else None
        c = api.check
        c(api.CreateEffect(effect.encode(), ctypes.byref(self.handle)), f"NvVFX_CreateEffect({effect})")
        try:
            self.planar_f32 = effect in ("Denoising", "SuperRes")
            if self.planar_f32:
                self.src = self._gpu_image(NVCV_BGR, NVCV_F32, NVCV_PLANAR)
                self.dst = self._gpu_image(NVCV_BGR, NVCV_F32, NVCV_PLANAR, size=self.out_size)
            elif effect == "GreenScreen":
                self.src = self._gpu_image(NVCV_BGR, NVCV_U8, NVCV_CHUNKY)
                self.dst = self._gpu_image(NVCV_A, NVCV_U8, NVCV_CHUNKY)
            elif effect == "BackgroundBlur":
                self.src = self._gpu_image(NVCV_BGR, NVCV_U8, NVCV_CHUNKY)
                self.mask = self._gpu_image(NVCV_A, NVCV_U8, NVCV_CHUNKY)
                self.dst = self._gpu_image(NVCV_BGR, NVCV_U8, NVCV_CHUNKY)
            else:
                raise NvVFXError(f"{effect}: not wired into OpenBroadcast")
            c(api.SetString(self.handle, b"ModelDir", str(model_dir).encode()), "NvVFX_SetString(ModelDir)")
            c(api.SetCudaStream(self.handle, b"CudaStream", self.stream), "NvVFX_SetCudaStream")
            c(api.SetImage(self.handle, b"SrcImage0", ctypes.byref(self.src)), "NvVFX_SetImage(SrcImage0)")
            if effect == "BackgroundBlur":
                c(api.SetImage(self.handle, b"SrcImage1", ctypes.byref(self.mask)), "NvVFX_SetImage(SrcImage1)")
            c(api.SetImage(self.handle, b"DstImage0", ctypes.byref(self.dst)), "NvVFX_SetImage(DstImage0)")
            if mode is not None:
                c(api.SetU32(self.handle, b"Mode", int(mode)), "NvVFX_SetU32(Mode)")
            if strength is not None:
                c(api.SetF32(self.handle, b"Strength", float(strength)), "NvVFX_SetF32(Strength)")
            c(api.Load(self.handle), "NvVFX_Load")
            if effect == "Denoising":                  # the one effect with state across frames
                c(api.AllocateState(self.handle, self.state), "NvVFX_AllocateState")
                c(api.SetStateObjectHandleArray(self.handle, b"State", self.state),
                  "NvVFX_SetStateObjectHandleArray(State)")
        except Exception:
            self.close()
            raise

    def run(self, frame_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        self._up(self._frame(frame_bgr), NVCV_BGR, self.src, 1.0 / 255.0 if self.planar_f32 else 1.0)
        if self.effect == "BackgroundBlur":
            self._up(np.ascontiguousarray(mask, np.uint8), NVCV_A, self.mask)
        self.api.check(self.api.Run(self.handle, 0), "NvVFX_Run")
        return self._down(self.dst, 1 if self.effect == "GreenScreen" else 3, 255.0 if self.planar_f32 else 1.0,
                          self.out_size)

    def run_gpu(self) -> None:
        """Run on whatever is already in the effect's GPU images (see MaxineVideo.chain)."""
        self.api.check(self.api.Run(self.handle, 0), "NvVFX_Run")
        if self.api.sync is not None:
            self.api.check(self.api.sync(self.stream), "NvVFX_CudaStreamSynchronize")

    def close(self) -> None:
        api = self.api
        if self.handle and self.state[0]:
            api.DeallocateState(self.handle, self.state[0])
            self.state[0] = None
        if self.handle:
            api.DestroyEffect(self.handle)
            self.handle = ctypes.c_void_p()
        super().close()


class MaxineVideo:
    """NVIDIA's video models for OpenBroadcast: a matte (GreenScreen), a blurred background
    (BackgroundBlur), video noise removal (Denoising), and NVIDIA's compositing for background
    replacement and removal. Effects are created for the frame size they first see and recreated
    when it changes."""

    backend = ENGINE

    def __init__(self, runtime_dir: Path, api: Optional[NvVFX] = None):
        self.runtime_dir = Path(runtime_dir)
        self.model_dir = self.runtime_dir / "models"
        self.api = api or NvVFX(self.runtime_dir)
        self._fx: dict[tuple, NvVfxEffect] = {}
        self._comp: Optional[NvCompositor] = None

    def _effect(self, name: str, w: int, h: int, **params) -> NvVfxEffect:
        key = (name, w, h, tuple(sorted(params.items())))
        fx = self._fx.get(key)
        if fx is None:
            for old in [k for k in self._fx if k[0] == name]:
                self._fx.pop(old).close()
            out = params.pop("out", None)
            fx = self._fx[key] = NvVfxEffect(self.api, name, self.model_dir, w, h, out_size=out, **params)
            log.info("NVIDIA %s loaded at %dx%d %s", name, w, h, params or "")
        return fx

    def matte(self, frame: np.ndarray, mode: int = 0) -> np.ndarray:
        """Person matte in [0, 1] at the frame's size (GreenScreen; mode 0 quality, 1 performance)."""
        h, w = frame.shape[:2]
        return self._effect("GreenScreen", w, h, mode=mode).run(frame).astype(np.float32) / 255.0

    def blur(self, frame: np.ndarray, matte: np.ndarray, strength: float) -> np.ndarray:
        h, w = frame.shape[:2]
        return self._effect("BackgroundBlur", w, h, strength=round(float(strength), 2)).run(frame, _matte_u8(matte))

    #: the upscaling factors NVIDIA's SuperRes model supports
    SUPERRES_SCALES = (4 / 3, 1.5, 2.0, 3.0, 4.0)

    def superres(self, frame: np.ndarray, scale: float, mode: int = 1) -> np.ndarray:
        """NVIDIA's SuperRes at one of its supported factors (mode 0 for compressed input, 1 for
        clean input); the result is round(w * scale) x round(h * scale)."""
        if not any(abs(scale - s) < 1e-3 for s in self.SUPERRES_SCALES):
            raise NvVFXError(f"SuperRes does not support a factor of {scale:g}")
        h, w = frame.shape[:2]
        out = (int(round(w * scale)), int(round(h * scale)))
        return self._effect("SuperRes", w, h, mode=int(mode), out=out).run(frame)

    def denoise(self, frame: np.ndarray, strength: float) -> np.ndarray:
        h, w = frame.shape[:2]
        # Denoising has two strengths, 0 (weak) and 1 (strong)
        return self._effect("Denoising", w, h, strength=1.0 if strength >= 0.5 else 0.0).run(frame)

    def _compositor(self, w: int, h: int) -> NvCompositor:
        comp = self._comp
        if comp is None or (comp.width, comp.height) != (w, h):
            if comp is not None:
                comp.close()
            comp = self._comp = NvCompositor(self.api, w, h)
        return comp

    def composite(self, frame: np.ndarray, matte: np.ndarray, background: np.ndarray) -> np.ndarray:
        """Background replacement: the frame over a picture of the same size, through the matte."""
        h, w = frame.shape[:2]
        return self._compositor(w, h).run(frame, _matte_u8(matte), background=background)

    def remove(self, frame: np.ndarray, matte: np.ndarray, color_bgr: tuple) -> np.ndarray:
        """Background removal: the frame over a constant colour, through the matte."""
        h, w = frame.shape[:2]
        return self._compositor(w, h).run(frame, _matte_u8(matte), color_bgr=color_bgr)

    # -- several effects in one pass, the frame staying on the GPU -------------------------------
    def _carrier(self, w: int, h: int) -> "_Carrier":
        car = getattr(self, "_car", None)
        if car is None or (car.width, car.height) != (w, h):
            if car is not None:
                car.close()
            car = self._car = _Carrier(self.api, w, h)
        return car

    def _gpu_copy(self, owner: _GpuFrames, src: NvCVImage, dst: NvCVImage, scale: float = 1.0) -> None:
        """GPU to GPU, converting the layout and component type as NvCVImage_Transfer does, on the
        owner's stream, which is then synchronised so the next effect sees the result."""
        api = self.api
        api.check(api.NvCVImage_Transfer(ctypes.byref(src), ctypes.byref(dst), scale, owner.stream,
                                         ctypes.byref(owner.tmp)), "NvCVImage_Transfer (GPU)")
        if api.sync is not None:
            api.check(api.sync(owner.stream), "NvVFX_CudaStreamSynchronize")

    def chain(self, frame: np.ndarray, steps: list, background: Optional[np.ndarray] = None,
              want_matte: bool = False) -> tuple:
        """Run NVIDIA effects one after another on one frame with a single upload and a single
        download: every intermediate image stays in GPU memory. steps, in pipeline order:

            ("denoise", {"strength"}), ("matte", {"mode"}), ("blur", {"strength"}),
            ("composite", {}), ("remove", {"color"}), ("superres", {"scale", "mode"})

        blur, composite and remove use the matte of an earlier "matte" step; superres must be last.
        Returns (frame, matte in [0, 1] or None)."""
        frame = np.ascontiguousarray(frame, np.uint8)
        h, w = frame.shape[:2]
        car = self._carrier(w, h)
        car._up(frame, NVCV_BGR, car.cur)
        matte: Optional[NvCVImage] = None
        matte_owner: Optional[_GpuFrames] = None
        result = None
        for i, (op, p) in enumerate(steps):
            if op == "denoise":
                fx = self._effect("Denoising", w, h, strength=1.0 if p.get("strength", 1.0) >= 0.5 else 0.0)
                self._gpu_copy(car, car.cur, fx.src, 1.0 / 255.0)
                fx.run_gpu()
                self._gpu_copy(fx, fx.dst, car.cur, 255.0)
            elif op == "matte":
                fx = self._effect("GreenScreen", w, h, mode=int(p.get("mode", 0)))
                self._gpu_copy(car, car.cur, fx.src)
                fx.run_gpu()
                matte, matte_owner = fx.dst, fx
            elif op in ("blur", "composite", "remove"):
                if matte is None:
                    raise NvVFXError(f"{op} needs a matte step before it")
                if op == "blur":
                    fx = self._effect("BackgroundBlur", w, h, strength=round(float(p.get("strength", 0.5)), 2))
                    self._gpu_copy(car, car.cur, fx.src)
                    self._gpu_copy(matte_owner, matte, fx.mask)
                    fx.run_gpu()
                    self._gpu_copy(fx, fx.dst, car.cur)
                else:
                    comp = self._compositor(w, h)
                    self._gpu_copy(car, car.cur, comp.fg)
                    self._gpu_copy(matte_owner, matte, comp.mat)
                    api = self.api
                    if op == "composite":
                        if background is None:
                            raise NvVFXError("composite needs a background")
                        comp._up(comp._frame(background), NVCV_BGR, comp.bg)
                        api.check(api.NvCVImage_Composite(ctypes.byref(comp.fg), ctypes.byref(comp.bg),
                                                          ctypes.byref(comp.mat), ctypes.byref(comp.dst),
                                                          comp.stream), "NvCVImage_Composite")
                    else:
                        color = tuple(int(c) for c in p.get("color", (0, 0, 0)))
                        if color != comp._color:
                            comp._up(np.array([[color]], np.uint8), NVCV_BGR, comp.color)
                            comp._color = color
                        api.check(api.NvCVImage_CompositeOverConstant(ctypes.byref(comp.fg), ctypes.byref(comp.mat),
                                                                      comp.color.pixels, ctypes.byref(comp.dst),
                                                                      comp.stream), "NvCVImage_CompositeOverConstant")
                    self._gpu_copy(comp, comp.dst, car.cur)
            elif op == "superres":
                if i != len(steps) - 1:
                    raise NvVFXError("superres must be the last step")
                scale = float(p["scale"])
                if not any(abs(scale - x) < 1e-3 for x in self.SUPERRES_SCALES):
                    raise NvVFXError(f"SuperRes does not support a factor of {scale:g}")
                out = (int(round(w * scale)), int(round(h * scale)))
                fx = self._effect("SuperRes", w, h, mode=int(p.get("mode", 1)), out=out)
                self._gpu_copy(car, car.cur, fx.src, 1.0 / 255.0)
                fx.run_gpu()
                result = fx._down(fx.dst, 3, 255.0, out)
            else:
                raise NvVFXError(f"unknown chain step {op!r}")
        if result is None:
            result = car._down(car.cur, 3)
        m = None
        if want_matte and matte is not None:
            m = matte_owner._down(matte, 1).astype(np.float32) / 255.0
        return result, m

    def close(self) -> None:
        for fx in self._fx.values():
            fx.close()
        self._fx = {}
        if self._comp is not None:
            self._comp.close()
            self._comp = None
        if getattr(self, "_car", None) is not None:
            self._car.close()
            self._car = None


def _matte_u8(matte: np.ndarray) -> np.ndarray:
    m = np.asarray(matte)
    return m if m.dtype == np.uint8 else np.clip(m * 255.0 + 0.5, 0, 255).astype(np.uint8)


# -- command line: the harness's runs through OpenBroadcast's binding, for the hardware test -------
def _read_ppm(path: Path) -> np.ndarray:
    data = Path(path).read_bytes()
    parts, pos = [], 0
    while len(parts) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        parts.append(data[pos:end])
        pos = end
    magic, w, h = parts[0], int(parts[1]), int(parts[2])
    pix = np.frombuffer(data, np.uint8, offset=pos + 1)
    if magic == b"P6":
        return pix[:w * h * 3].reshape(h, w, 3)[:, :, ::-1].copy()      # RGB file -> BGR
    if magic == b"P5":
        return pix[:w * h].reshape(h, w).copy()
    raise ValueError(f"{path}: not a binary PPM/PGM")


def _write_pnm(path: Path, img: np.ndarray) -> None:
    h, w = img.shape[:2]
    if img.ndim == 2:
        Path(path).write_bytes(f"P5\n{w} {h}\n255\n".encode() + img.tobytes())
    else:
        Path(path).write_bytes(f"P6\n{w} {h}\n255\n".encode() + img[:, :, ::-1].tobytes())


def harness_mask(w: int, h: int) -> np.ndarray:
    """The matte compat/maxine_harness/vfx_harness.c gives BackgroundBlur: an ellipse."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = (x - w * 0.5) / (w * 0.22), (y - h * 0.55) / (h * 0.38)
    return np.where(dx * dx + dy * dy < 1.0, 255, 0).astype(np.uint8)


#: the colour vfx_harness removes the background to (BGR)
HARNESS_COLOR = (64, 177, 0)


def harness_background(w: int, h: int) -> np.ndarray:
    """vfx_harness's background picture for replacement (synth_background), BGR."""
    y, x = np.mgrid[0:h, 0:w]
    out = np.empty((h, w, 3), np.uint8)
    out[..., 0] = np.where(((x + y) // 24) & 1, 230, 25)
    out[..., 1] = 40 + 170 * y // h
    out[..., 2] = 200 - 150 * x // w
    return out


def main(argv: Optional[list] = None) -> int:
    import argparse
    import json
    import time
    ap = argparse.ArgumentParser(description="Run one VFX effect on an image through OpenBroadcast's "
                                             "binding, as vfx_harness does.")
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--effect", required=True,
                    choices=["GreenScreen", "BackgroundBlur", "Denoising", "Composite", "Remove"],
                    help="Composite / Remove: GreenScreen's matte, then NVIDIA's compositing over the "
                         "harness's background picture or colour (vfx_harness --composite 1)")
    ap.add_argument("--input", required=True, help="binary PPM")
    ap.add_argument("--out", required=True, help="output PGM (GreenScreen) or PPM")
    ap.add_argument("--mode", type=int, default=None)
    ap.add_argument("--strength", type=float, default=None)
    ap.add_argument("--frames", type=int, default=5, help="runs on the same frame (Denoising is temporal)")
    ap.add_argument("--compare", default="", help="the harness's output for the same configuration")
    a = ap.parse_args(argv)
    rec: dict = {"engine": ENGINE, "effect": a.effect}
    try:
        frame = _read_ppm(Path(a.input))
        h, w = frame.shape[:2]
        api = NvVFX(Path(a.runtime))
        params = {}
        if a.mode is not None:
            params["mode"] = a.mode
        if a.strength is not None:
            params["strength"] = a.strength
        compose = a.effect in ("Composite", "Remove")
        fx = NvVfxEffect(api, "GreenScreen" if compose else a.effect, Path(a.runtime) / "models", w, h, **params)
        mask = harness_mask(w, h) if a.effect == "BackgroundBlur" else None
        times = []
        for _ in range(max(1, a.frames)):
            t0 = time.perf_counter()
            out = fx.run(frame, mask)
            times.append((time.perf_counter() - t0) * 1e3)
        fx.close()
        if compose:
            comp = NvCompositor(api, w, h)
            out = (comp.run(frame, out, background=harness_background(w, h)) if a.effect == "Composite"
                   else comp.run(frame, out, color_bgr=HARNESS_COLOR))
            comp.close()
        _write_pnm(Path(a.out), out)
        rec.update(status="ok", frames=len(times), ms_median=float(np.median(times)))
        if a.compare and Path(a.compare).exists():
            ref = _read_ppm(Path(a.compare))
            ref = ref if ref.ndim == out.ndim else ref
            same_shape = ref.shape == out.shape
            d = np.abs(ref.astype(np.int16) - out.astype(np.int16)) if same_shape else None
            rec["compare"] = {"reference": a.compare, "same_shape": same_shape,
                              "max_abs_diff": int(d.max()) if d is not None else None,
                              "identical": bool(d is not None and not d.any())}
    except Exception as e:  # noqa: BLE001
        rec.update(status="failed", error=f"{type(e).__name__}: {e}")
    print(json.dumps(rec))
    return 0 if rec["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
