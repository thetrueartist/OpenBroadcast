"""Shared vision models: face detection, face mesh with iris, person matting."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..core import engines, models
from ..core.inference import create_session
from ..core.log import get_logger

log = get_logger("video.vision")


# ------------------------------------------------------------------ utils
def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    """He et al. guided filter (grey guide), float32 in [0,1]."""
    I = guide.astype(np.float32)
    p = src.astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(I, -1, k)
    mean_p = cv2.boxFilter(p, -1, k)
    corr_Ip = cv2.boxFilter(I * p, -1, k)
    corr_II = cv2.boxFilter(I * I, -1, k)
    var_I = corr_II - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, -1, k)
    mean_b = cv2.boxFilter(b, -1, k)
    return mean_a * I + mean_b


def refine_mask(frame_bgr: np.ndarray, mask: np.ndarray, work_width: int = 640) -> np.ndarray:
    """Upsample a low-res alpha to frame size with edge-aware refinement."""
    h, w = frame_bgr.shape[:2]
    ww = min(work_width, w)
    wh = int(round(h * ww / w))
    small = cv2.resize(frame_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    m = cv2.resize(mask, (ww, wh), interpolation=cv2.INTER_LINEAR)
    r = max(2, ww // 160)
    m = guided_filter(g, m, radius=r, eps=2e-3)
    m = np.clip(m, 0.0, 1.0)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------- faces
@dataclass
class Face:
    box: np.ndarray  # x, y, w, h (pixels, full frame)
    landmarks5: np.ndarray  # 5x2: right eye, left eye, nose, mouth right, mouth left
    score: float
    mesh: Optional[np.ndarray] = None  # 478x3 in frame pixels (x, y, z)
    extra: dict = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.box
        return float(x + w / 2), float(y + h / 2)


class FaceDetector:
    """YuNet (OpenCV DNN) at reduced resolution."""

    def __init__(self, input_width: int = 320, score_threshold: float = 0.7):
        path = models.ensure("yunet", allow_download=False)
        self.ok = path is not None
        self.input_width = input_width
        self._det = None
        self._size = (0, 0)
        if self.ok:
            self._det = cv2.FaceDetectorYN.create(str(path), "", (input_width, input_width), score_threshold,
                                                   0.3, 10)

    def detect(self, frame_bgr: np.ndarray) -> list[Face]:
        if not self.ok:
            return []
        h, w = frame_bgr.shape[:2]
        s = self.input_width / w
        sw, sh = self.input_width, max(1, int(round(h * s)))
        if (sw, sh) != self._size:
            self._det.setInputSize((sw, sh))
            self._size = (sw, sh)
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        _, faces = self._det.detect(small)
        out = []
        if faces is not None:
            for f in faces:
                box = f[:4] / s
                lm = f[4:14].reshape(5, 2) / s
                out.append(Face(box=box.astype(np.float32), landmarks5=lm.astype(np.float32), score=float(f[14])))
        out.sort(key=lambda f: f.box[2] * f.box[3], reverse=True)
        return out


class FaceMesh:
    """MediaPipe 478-point face landmarker (with iris) on ONNX Runtime."""

    SIZE = 256

    def __init__(self):
        path = models.ensure("face_landmarks", allow_download=False)
        self.ok = path is not None
        self._s = None
        if self.ok:
            try:
                self._s = create_session(str(path), use_gpu=True)
                self._in = self._s.get_inputs()[0].name
                self._outs = [o.name for o in self._s.get_outputs()]
            except Exception as e:  # noqa: BLE001
                log.warning("face mesh unavailable: %s", e)
                self.ok = False

    def run(self, frame_bgr: np.ndarray, face: Face) -> Optional[np.ndarray]:
        if not self.ok:
            return None
        re, le = face.landmarks5[0], face.landmarks5[1]
        angle = np.degrees(np.arctan2(le[1] - re[1], le[0] - re[0]))
        cx, cy = face.center
        x, y, w, h = face.box
        size = max(w, h) * 1.5
        scale = self.SIZE / size
        M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
        M[0, 2] += self.SIZE / 2 - cx
        M[1, 2] += self.SIZE / 2 - cy
        crop = cv2.warpAffine(frame_bgr, M, (self.SIZE, self.SIZE), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT)
        inp = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255.0
        res = self._s.run(self._outs, {self._in: inp})
        lm = None
        presence = 1.0
        for r in res:
            r = np.asarray(r)
            if r.size == 1434:
                lm = r.reshape(478, 3)
            elif r.size == 1:
                presence = float(1 / (1 + np.exp(-r.reshape(-1)[0])))
        if lm is None or presence < 0.5:
            return None
        Minv = cv2.invertAffineTransform(M)
        pts = np.hstack([lm[:, :2], np.ones((478, 1), np.float32)]) @ Minv.T
        z = lm[:, 2:3] / scale
        face.extra["mesh_presence"] = presence
        return np.hstack([pts, z]).astype(np.float32)


# -------------------------------------------------------------- matting
class Segmenter:
    """Person matting. ``quality`` uses Robust Video Matting (recurrent),
    ``performance`` uses MODNet at low resolution with temporal smoothing."""

    def __init__(self, mode: str = "quality"):
        self.mode = mode
        self.backend = "none"
        self._lock = threading.Lock()
        self._s = None
        self._rec = None
        self._prev = None
        self._load(mode)

    def _load(self, mode: str) -> None:
        self.mode = mode
        self._prev = None
        self._rec = None
        if mode == "quality" and models.ensure("rvm", allow_download=False):
            try:
                self._s = create_session(str(models.model_path("rvm")), use_gpu=True)
                self.backend = "rvm"
                self._rec = [np.zeros((1, 1, 1, 1), np.float32)] * 4
                return
            except Exception as e:  # noqa: BLE001
                log.warning("RVM failed (%s), trying MODNet", e)
        if models.ensure("modnet", allow_download=False):
            try:
                self._s = create_session(str(models.model_path("modnet")), use_gpu=True)
                self.backend = "modnet"
                return
            except Exception as e:  # noqa: BLE001
                log.warning("MODNet failed: %s", e)
        self._s = None
        self.backend = "none"

    def set_mode(self, mode: str) -> None:
        if mode != self.mode:
            with self._lock:
                self._load(mode)

    def reset(self) -> None:
        self._prev = None
        if self.backend == "rvm":
            self._rec = [np.zeros((1, 1, 1, 1), np.float32)] * 4

    def _work_size(self, w: int, h: int) -> tuple[int, int]:
        if self.backend == "rvm":
            tw = 640 if self.mode == "quality" else 512
        else:
            tw = 512 if self.mode == "quality" else 320
        tw = min(tw, w)
        th = int(round(h * tw / w))
        return (tw // 32) * 32 or 32, max(32, (th // 32) * 32)

    def __call__(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Return a low-resolution float32 alpha (1 = person)."""
        if self._s is None:
            return None
        h, w = frame_bgr.shape[:2]
        tw, th = self._work_size(w, h)
        small = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        with self._lock:
            if self.backend == "rvm":
                ratio = np.array([0.5 if tw <= 512 else 0.4], np.float32)
                out = self._s.run(None, {"src": x, "r1i": self._rec[0], "r2i": self._rec[1],
                                         "r3i": self._rec[2], "r4i": self._rec[3], "downsample_ratio": ratio})
                pha = out[1][0, 0]
                self._rec = list(out[2:6])
            else:
                out = self._s.run(None, {"input": (x - 0.5) / 0.5})
                pha = out[0][0, 0]
                if self._prev is not None and self._prev.shape == pha.shape:
                    diff = np.abs(pha - self._prev)
                    k = np.clip(1.0 - diff * 4.0, 0.0, 0.7)
                    pha = k * self._prev + (1 - k) * pha
                self._prev = pha
        return np.clip(pha, 0.0, 1.0).astype(np.float32)


class VisionContext:
    """Per-frame lazy cache so several effects share one inference."""

    def __init__(self, hub: "VisionHub", frame: np.ndarray):
        self.hub = hub
        self.frame = frame
        self._mask = None
        self._mask_done = False
        #: NVIDIA's matte as its runtime made it (uint8, 0 to 255): `_mask` is then made from it
        #: only when an effect asks for the float one
        self._mask8 = None
        self._faces = None
        self._mesh_done = False
        #: set by background removal, for the preview: float 0 to 1, or uint8 0 to 255
        self.alpha: Optional[np.ndarray] = None
        #: whether this frame's matte is NVIDIA's (GreenScreen) or OpenBroadcast's segmentation
        self.mask_from_nvidia = False
        #: why NVIDIA's matte was not used for this frame while its model loads, if that is why
        self.mask_loading: Optional[str] = None
        #: NVIDIA only mode: why this frame has no matte, for every effect that asks for one
        self._mask_refused: Optional[Exception] = None
        #: the matte's mode ("quality", "performance") for an effect that has none of its own: the
        #: background effect's, when one is on. A frame has one matte, and the key light, which
        #: asks first, would otherwise have it made in a mode the user did not choose
        self.mode: Optional[str] = None

    def rebind(self, frame: np.ndarray) -> None:
        """The frame changed (e.g. after an effect); masks must be recomputed
        but face geometry stays valid unless remapped."""
        self.frame = frame
        self._mask = self._mask8 = None
        self._mask_done = False
        self._mask_refused = None

    def remap_faces(self, M: np.ndarray) -> None:
        """Apply a 2x3 affine (e.g. auto-frame crop) to cached face geometry."""
        self._mask = self._mask8 = None
        self._mask_done = False
        if self._faces is None:
            return
        A, t = M[:, :2], M[:, 2]
        for f in self._faces:
            x, y, w, h = f.box
            p0 = A @ np.array([x, y]) + t
            p1 = A @ np.array([x + w, y + h]) + t
            f.box = np.array([p0[0], p0[1], p1[0] - p0[0], p1[1] - p0[1]], np.float32)
            f.landmarks5 = (f.landmarks5 @ A.T + t).astype(np.float32)
            if f.mesh is not None:
                f.mesh[:, :2] = f.mesh[:, :2] @ A.T + t
        self._mesh_done = all(f.mesh is not None for f in self._faces[:1])

    def mask(self, mode: Optional[str] = None) -> Optional[np.ndarray]:
        """The person matte of this frame, float 0 to 1, made once for every effect that asks."""
        self._made(mode)
        if self._mask is None and self._mask8 is not None:
            self._mask = self._mask8.astype(np.float32) / 255.0
        return self._mask

    def matte8(self, mode: Optional[str] = None) -> Optional[np.ndarray]:
        """NVIDIA's matte of this frame as its runtime made it (uint8, 0 to 255), or None when the
        matte is OpenBroadcast's. An effect that can use it does: the float matte of a 1080p frame
        is 8 MB to make, and NVIDIA's blur and compositing take this very array back without a
        copy (its runtime still holds it on the GPU)."""
        self._made(mode)
        return self._mask8

    def has_matte8(self) -> bool:
        """Whether NVIDIA's matte of this frame has been made already (nothing is made to answer)."""
        return self._mask_done and self._mask8 is not None

    def _made(self, mode: Optional[str]) -> None:
        if self._mask_refused is not None:
            raise self._mask_refused
        try:
            self._make_mask(mode)
        except engines.StrictRefusal as e:
            self._mask_refused = e
            raise

    def _make_mask(self, mode: Optional[str]) -> None:
        if not self._mask_done:
            self._mask_done = True
            mode = mode or self.mode
            hub = self.hub
            maxine = hub.maxine if time.monotonic() >= hub.matte_retry_at else None
            if maxine is not None:
                try:   # NVIDIA's matte is full resolution and already refined
                    m = 1 if mode == "performance" else 0
                    if hasattr(maxine, "matte_u8"):
                        self._mask8 = maxine.matte_u8(self.frame, m)
                    else:
                        self._mask = maxine.matte(self.frame, m)
                    self.mask_from_nvidia = True
                    hub.matte_failed = None
                    return
                except engines.NotReady as e:        # its model is loading: not a failure
                    self.mask_loading = str(e)
                    if engines.strict(hub):
                        raise engines.StrictLoading(str(e)) from None
                except Exception as e:  # noqa: BLE001
                    # NVIDIA's engine stays: it is asked again after a while. 1.1.19 dropped it for
                    # the rest of the session at the first failure, whatever the failure was.
                    why = f"NVIDIA GreenScreen failed: {type(e).__name__}: {e}"
                    hub.matte_retry_at = time.monotonic() + hub.RETRY_AFTER
                    if why != hub.matte_failed:
                        log.warning("%s; %s, and trying NVIDIA's again in %d s", why,
                                    "NVIDIA only mode, so no matte" if engines.strict(hub)
                                    else "using OpenBroadcast's segmentation", hub.RETRY_AFTER)
                    hub.matte_failed = why
                    if engines.strict(hub):          # NVIDIA only: no open segmentation instead
                        raise engines.StrictRefusal(why) from None
            elif hub.maxine is not None and engines.strict(hub):
                raise engines.StrictRefusal(hub.matte_failed or "NVIDIA GreenScreen failed")
            low = hub.segment(self.frame, mode)
            self._mask = refine_mask(self.frame, low) if low is not None else None

    def faces(self) -> list[Face]:
        if self._faces is None:
            self._faces = self.hub.faces(self.frame)
        return self._faces

    def primary_face(self, with_mesh: bool = False) -> Optional[Face]:
        faces = self.faces()
        if not faces:
            return None
        f = faces[0]
        if with_mesh and not self._mesh_done:
            self._mesh_done = True
            f.mesh = self.hub.mesh(self.frame, f)
        return f


class VisionHub:
    """Owns the models; lazily created on first use."""

    def __init__(self):
        self._det: Optional[FaceDetector] = None
        self._mesh: Optional[FaceMesh] = None
        self._seg: Optional[Segmenter] = None
        self._lock = threading.Lock()
        self._face_cache: list[Face] = []
        self._face_age = 99
        self.face_interval = 2  # detect every N frames, track in between
        #: NVIDIA's original video models (openbroadcast.nvidia.vfx.MaxineVideo), when the user has
        #: chosen that engine; the matte then comes from NVIDIA's GreenScreen
        self.maxine = None
        #: NVIDIA's AR features (openbroadcast.nvidia.ar.MaxineAR): face boxes and eye contact
        self.maxine_ar = None
        #: whether the user chose NVIDIA's engine, and why each runtime is not loaded if so
        self.nvidia_requested = False
        #: NVIDIA only mode: effects NVIDIA cannot run do not process (no open model substitutes)
        self.strict = False
        self.maxine_unavailable: Optional[str] = None
        self.maxine_ar_unavailable: Optional[str] = None
        self._retired: list = []
        #: NVIDIA's matte after a failed call: why, and when it is asked again
        self.matte_failed: Optional[str] = None
        self.matte_retry_at = 0.0

    #: seconds until NVIDIA's engine is asked again after a call on it failed
    RETRY_AFTER = 20

    def set_maxine(self, maxine) -> None:
        """Swap the NVIDIA engine. The old one is closed by the pipeline thread at its next frame
        (context()), never while a frame may still be using it."""
        with self._lock:
            if self.maxine is not None and self.maxine is not maxine:
                self._retired.append(self.maxine)
            if self.maxine is not maxine:
                self.matte_failed, self.matte_retry_at = None, 0.0
            self.maxine = maxine

    def set_maxine_ar(self, maxine_ar) -> None:
        with self._lock:
            if self.maxine_ar is not None and self.maxine_ar is not maxine_ar:
                self._retired.append(self.maxine_ar)
            self.maxine_ar = maxine_ar

    @property
    def matte_backend(self) -> str:
        return "nvidia-maxine" if self.maxine is not None else self.segmenter_backend

    def context(self, frame: np.ndarray) -> VisionContext:
        with self._lock:
            retired, self._retired = self._retired, []
        for old in retired:
            old.close()
        return VisionContext(self, frame)

    def _refuse_in_strict(self, what: str) -> None:
        """OpenBroadcast's own models never run in NVIDIA only mode, whichever path asks for them."""
        if engines.strict(self):
            raise engines.StrictRefusal(f"NVIDIA only mode: OpenBroadcast's {what} does not run")

    def segment(self, frame: np.ndarray, mode: Optional[str]) -> Optional[np.ndarray]:
        self._refuse_in_strict("person segmentation")
        with self._lock:
            if self._seg is None:
                self._seg = Segmenter(mode or "quality")
            elif mode and mode != self._seg.mode:
                self._seg.set_mode(mode)
        return self._seg(frame)

    @property
    def segmenter_backend(self) -> str:
        return self._seg.backend if self._seg else "not loaded"

    def faces(self, frame: np.ndarray) -> list[Face]:
        self._refuse_in_strict("face detection")
        with self._lock:
            if self._det is None:
                self._det = FaceDetector()
        self._face_age += 1
        if self._face_age >= self.face_interval or not self._face_cache:
            self._face_cache = self._det.detect(frame)
            self._face_age = 0
        return [Face(f.box.copy(), f.landmarks5.copy(), f.score) for f in self._face_cache]

    def mesh(self, frame: np.ndarray, face: Face) -> Optional[np.ndarray]:
        self._refuse_in_strict("face landmarks")
        with self._lock:
            if self._mesh is None:
                self._mesh = FaceMesh()
        return self._mesh.run(frame, face)

    def reset(self) -> None:
        if self._seg:
            self._seg.reset()
        self._face_cache = []

    def reload(self) -> None:
        """Forget models that failed to load so they are retried (after downloads)."""
        with self._lock:
            if self._det is not None and not self._det.ok:
                self._det = None
            if self._mesh is not None and not self._mesh.ok:
                self._mesh = None
            if self._seg is not None and (self._seg.backend == "none" or
                                          (self._seg.mode == "quality" and self._seg.backend != "rvm")):
                self._seg = None
