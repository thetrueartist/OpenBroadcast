"""Camera effects. Every effect is ``process(frame_bgr, ctx) -> frame_bgr``."""
from __future__ import annotations

import math
import os
import threading
import time
from typing import Optional

import cv2
import numpy as np

from ..core import engines

from ..core.log import get_logger
from .vision import Face, VisionContext, guided_filter

log = get_logger("video.effects")

# sRGB <-> linear lookup tables
_SRGB_TO_LIN = np.array([((i / 255) / 12.92) if i / 255 <= 0.04045 else (((i / 255) + 0.055) / 1.055) ** 2.4
                         for i in range(256)], np.float32)
_LIN_LEVELS = 4096
_LIN_TO_SRGB = np.array([
    255 * ((x * 12.92) if x <= 0.0031308 else (1.055 * x ** (1 / 2.4) - 0.055))
    for x in np.linspace(0, 1, _LIN_LEVELS)], np.float32).clip(0, 255).astype(np.uint8)


def to_linear(img: np.ndarray) -> np.ndarray:
    return _SRGB_TO_LIN[img]


def to_srgb(lin: np.ndarray) -> np.ndarray:
    idx = np.clip(lin * (_LIN_LEVELS - 1), 0, _LIN_LEVELS - 1).astype(np.int32)
    return _LIN_TO_SRGB[idx]


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


StrictRefusal = engines.StrictRefusal          # NVIDIA only mode: an open model would have run


class VideoEffect:
    effect_id = ""
    #: what runs this effect when OpenBroadcast's own engine does
    open_detail = "OpenBroadcast's own processing"
    #: why NVIDIA's engine never runs this effect, or None when it can (openbroadcast/nvidia)
    nvidia_none: Optional[str] = "NVIDIA publishes no runtime model for this effect"
    #: which NVIDIA runtime the effect needs: "vfx" (hub.maxine) or "ar" (hub.maxine_ar)
    nvidia_runtime = "vfx"
    #: which engine processed the most recent frame (openbroadcast.core.engines)
    last_engine: Optional[dict] = None
    #: set by the runner in NVIDIA only mode
    _strict = False
    #: (NVIDIA engine object, error, when) once a call on it failed: that engine is not called on
    #: every frame again, and is asked once more after RETRY_AFTER seconds
    _nv_failed: Optional[tuple] = None
    RETRY_AFTER = 20.0
    #: what NVIDIA's engine is loading for this effect, for the frame being processed
    _nv_loading: Optional[str] = None

    def nvidia(self, rt):
        """`rt` (hub.maxine or hub.maxine_ar) if this effect should call it, else None. After a call
        failed, the same engine is left alone for a while and then tried again; a new engine (after
        the worker restarted or a setting changed) is tried at once."""
        self._nv_loading = None
        if rt is None:
            return None
        if self._nv_failed is not None and self._nv_failed[0] is rt:
            if time.monotonic() - self._nv_failed[2] < self.RETRY_AFTER:
                return None
            self._nv_failed = None
        return rt

    def nvidia_failed(self, rt, what: str, e: Exception) -> Exception:
        """A call on `rt` that did not give a result. While NVIDIA's model loads (NotReady) that is
        not a failure: the effect says so and asks again with the next frame. Anything else is
        logged, and the engine is asked again after RETRY_AFTER seconds."""
        if isinstance(e, engines.NotReady):
            self._nv_loading = str(e)
            return e
        first = self._nv_failed is None or str(self._nv_failed[1]) != str(e)
        self._nv_failed = (rt, e, time.monotonic())
        if first:
            log.warning("NVIDIA %s failed (%s); using OpenBroadcast's and trying NVIDIA's again in %d s",
                        what, e, self.RETRY_AFTER)
        return e

    def chain_steps(self, w: int, h: int) -> Optional[dict]:
        """This effect as steps of NVIDIA's GPU chain (MaxineVideo.chain), or None if it cannot
        be one: {"steps": [...], "detail": str, optional "background", "want_matte", "resize"}."""
        return None

    def strict_precheck(self, hub) -> Optional[str]:
        """In NVIDIA only mode, why this effect cannot run on NVIDIA's runtime at all (so that no
        open model is even started for it), or None if it can try."""
        if self.nvidia_none:
            return self.nvidia_none
        rt = getattr(hub, "maxine_ar" if self.nvidia_runtime == "ar" else "maxine", None)
        if rt is None:
            why = getattr(hub, "maxine_ar_unavailable" if self.nvidia_runtime == "ar" else "maxine_unavailable", None)
            return why or "NVIDIA's runtime is not loaded"
        return None

    def configure(self, params: dict) -> None:
        self.params = dict(params)

    def why_not_nvidia(self, hub, err: Optional[Exception] = None, ar: bool = False) -> Optional[str]:
        """Why OpenBroadcast's engine ran although NVIDIA's was chosen; None if it was not chosen."""
        if not getattr(hub, "nvidia_requested", False):
            return None
        if err is None and self._nv_failed is not None:
            rt = getattr(hub, "maxine_ar" if ar else "maxine", None)
            if rt is not None and self._nv_failed[0] is rt:
                err = self._nv_failed[1]
        if isinstance(err, engines.NotReady):
            return str(err)
        if err is not None:
            return f"NVIDIA call failed: {type(err).__name__}: {err}"
        if self.nvidia_none:
            return self.nvidia_none
        why = getattr(hub, "maxine_ar_unavailable" if ar else "maxine_unavailable", None)
        return why or "NVIDIA's runtime is not loaded"

    def used(self, engine: str, detail: str, fallback: Optional[str] = None) -> None:
        loading, self._nv_loading = self._nv_loading, None
        if engine == engines.OPEN and fallback and self._strict:
            raise (engines.StrictLoading(loading) if loading else StrictRefusal(fallback))
        self.last_engine = (engines.loading(loading, detail) if loading and engine == engines.OPEN
                            else engines.info(engine, detail, fallback))

    def engine_info(self, hub) -> dict:
        """The engine of the last frame, or, before the first frame, the one that would run."""
        if self.last_engine is not None:
            return self.last_engine
        if getattr(hub, "strict", False) and getattr(hub, "nvidia_requested", False):
            why = self.strict_precheck(hub)
            if why:
                return engines.failed(why)
        return engines.info(engines.OPEN, self.open_detail, self.why_not_nvidia(hub))

    def process(self, frame: np.ndarray, ctx: VisionContext) -> np.ndarray:  # pragma: no cover
        return frame

    def reset(self) -> None:
        pass


# ------------------------------------------------------------ video denoise
class VideoNoiseRemoval(VideoEffect):
    """Motion-adaptive temporal recursion + edge-preserving spatial filtering."""
    open_detail = "temporal and spatial filter"
    nvidia_none = None

    effect_id = "video_noise_removal"
    #: Live, when a frame of NVIDIA's Denoising takes longer than the camera gives it, SLOW_FRAMES
    #: running, the effect gives NVIDIA's model a smaller picture and resizes the result: on an
    #: RX 9070 XT the model takes 40 ms a 1280x720 frame and 89 ms a 1920x1080 one, 11 frames a
    #: second for the whole camera. How small is the user's choice (`detail`), because it shows:
    #: 1.1.22 to 1.1.24 went down to 640x360 of a 1080p camera, three times the size back up, and
    #: the picture looked worse with the effect than without.
    SLOW_FRAMES = 30
    HEIGHTS = (720, 540)
    #: the smallest picture each choice gives the model: None, always the frame's own
    FLOOR = {"full": None, "balanced": 720, "fast": 540}
    realtime = True
    #: what the camera gives a frame, ms: its own rate as it delivers it (the pipeline sets this; a
    #: webcam in low light sends 12 frames a second where it was opened at 30, and Denoising at
    #: the frame's own size keeps up with that)
    frame_budget_ms = 1000.0 / 30

    def __init__(self):
        self.prev: Optional[np.ndarray] = None
        self.strength = 0.0
        self.detail = "balanced"
        self.height = 0          # of the picture NVIDIA's model gets; 0: the frame's own
        self._sized = (0, 0)     # the frame size that height was chosen for
        self._slow = 0
        self._full = (0.0, 0, 0)  # what it took at the frame's own size: ms, width, height

    def configure(self, params: dict) -> None:
        self.strength = float(params.get("strength", 0.0))
        detail = str(params.get("detail", "balanced"))
        if detail not in self.FLOOR:
            detail = "balanced"
        if detail != self.detail:
            self.detail = detail
            self._sized = (0, 0)             # another choice: from the frame's own size again

    def reset(self) -> None:
        # The smaller picture is kept. What made the model too slow at this frame size is the model
        # and the GPU, and trying the frame's own size again each time the effect is switched on
        # costs two model loads (NVIDIA's runtime keeps one size of a model) around a second of
        # slow frames.
        self.prev = None
        self._slow = 0

    def _lines(self, w: int, h: int) -> int:
        """The height of the picture NVIDIA's model gets for a w x h frame; 0: the frame's own."""
        if self._sized != (w, h):
            self._sized, self.height, self._slow = (w, h), 0, 0
        return self.height if self.realtime and 0 < self.height < h else 0

    def chain_steps(self, w: int, h: int) -> Optional[dict]:
        if self._lines(w, h):
            return None             # on a smaller picture: on its own, resized here
        return {"steps": [("denoise", {"strength": self.strength})], "detail": "Denoising"}

    def took(self, ms: float, w: int, h: int) -> None:
        """How long NVIDIA's engine took for this effect's frame: its own call, or the GPU pass it
        shared with other effects. The time goes with the number of pixels."""
        floor = self.FLOOR.get(self.detail, 720)
        if not self.realtime or floor is None:
            return
        now = self._lines(w, h) or h
        budget = max(self.frame_budget_ms, 1.0)
        self._slow = self._slow + 1 if ms > budget else 0
        if self._slow < self.SLOW_FRAMES:
            return
        self._slow = 0
        smaller = [x for x in self.HEIGHTS if floor <= x < now]
        if not smaller:
            return
        fits = [x for x in smaller if ms * (x / now) ** 2 <= 0.9 * budget]
        if now == h:
            self._full = (ms, w, h)
        self.height = fits[0] if fits else smaller[-1]
        log.info("NVIDIA's Denoising takes %.0f ms a frame at %d lines, the camera gives it %.0f; giving it %d "
                 "lines for live video (%s)", ms, now, budget, self.height, self.detail)

    def process(self, frame, ctx):
        maxine = self.nvidia(getattr(ctx.hub, "maxine", None))
        err = None
        if maxine is not None:
            h, w = frame.shape[:2]
            try:
                lines = self._lines(w, h)
                if lines:
                    sw = int(round(w * lines / h / 2)) * 2
                    small = cv2.resize(frame, (sw, lines), interpolation=cv2.INTER_AREA)
                    t0 = time.perf_counter()
                    small = maxine.denoise(small, self.strength)
                    ms = (time.perf_counter() - t0) * 1000       # NVIDIA's call, not the resizes here
                    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
                    detail = (f"Denoising at {sw}x{lines}, resized by OpenBroadcast (it took "
                              f"{self._full[0]:.0f} ms a frame at {self._full[1]}x{self._full[2]})")
                else:
                    t0 = time.perf_counter()
                    out = maxine.denoise(frame, self.strength)
                    ms = (time.perf_counter() - t0) * 1000
                    detail = "Denoising"
                self.took(ms, w, h)
                self.used(engines.NVIDIA, detail)
                return out
            except Exception as e:  # noqa: BLE001
                err = self.nvidia_failed(maxine, "Denoising", e)
        self.used(engines.OPEN, self.open_detail, self.why_not_nvidia(ctx.hub, err))
        s = self.strength
        f = frame.astype(np.float32)
        if self.prev is None or self.prev.shape != f.shape:
            self.prev = f
        else:
            diff = cv2.cvtColor(cv2.absdiff(frame, self.prev.astype(np.uint8)), cv2.COLOR_BGR2GRAY)
            diff = cv2.GaussianBlur(diff, (5, 5), 0).astype(np.float32)
            thresh = 5.0 + 16.0 * s
            k = np.clip(1.0 - diff / thresh, 0.0, 1.0) * (0.45 + 0.4 * s)
            self.prev = cv2.blendLinear(self.prev, f, k, 1.0 - k)
            f = self.prev
        ycc = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2YCrCb)
        h, w = ycc.shape[:2]
        y = ycc[..., 0].astype(np.float32) * (1 / 255.0)
        # fast guided filter (He & Sun 2015): coefficients at half resolution
        sw, sh = w // 2, h // 2
        ys = cv2.resize(y, (sw, sh), interpolation=cv2.INTER_AREA)
        eps = 0.0004 + 0.003 * s
        kz = (3, 3)
        mean_I = cv2.boxFilter(ys, -1, kz)
        var_I = cv2.boxFilter(ys * ys, -1, kz) - mean_I * mean_I
        a = var_I / (var_I + eps)
        b = mean_I - a * mean_I
        a = cv2.resize(cv2.boxFilter(a, -1, kz), (w, h), interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(cv2.boxFilter(b, -1, kz), (w, h), interpolation=cv2.INTER_LINEAR)
        ycc[..., 0] = np.clip((a * y + b) * 255.0, 0, 255).astype(np.uint8)
        # chroma noise is the dominant low-light artefact: smooth it harder at half resolution
        for c in (1, 2):
            ch = cv2.resize(ycc[..., c], (sw, sh), interpolation=cv2.INTER_AREA)
            ch = cv2.bilateralFilter(ch, 5, 8 + 20 * s, 3)
            ycc[..., c] = cv2.resize(ch, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


# ---------------------------------------------------------------- auto frame
class AutoFrame(VideoEffect):
    nvidia_runtime = "ar"
    open_detail = "OpenBroadcast face detection and framing"
    nvidia_none = None
    effect_id = "auto_frame"

    def __init__(self):
        self.zoom = 0.5
        self.state: Optional[np.ndarray] = None  # cx, cy, crop_h
        self.last_seen = 0.0
        self.last_rect = None

    def configure(self, params: dict) -> None:
        self.zoom = float(params.get("zoom", 0.5))

    def reset(self) -> None:
        self.state = None

    def target(self, face: Optional[Face], w: int, h: int) -> np.ndarray:
        full = np.array([w / 2, h / 2, h], np.float32)
        if face is None:
            return full
        fx, fy, fw, fh = face.box
        # Face height as a fraction of the crop: 0.16 to 0.66 over the Zoom setting, 0.41 at its
        # middle. (To 1.1.20 it was 0.16 to 0.5, 0.33 at the middle: someone at a desk, whose face
        # is a quarter to a third of the picture's height, got a crop of 1.0 to 1.3 times.)
        frac = 0.16 + 0.50 * self.zoom
        crop_h = float(np.clip(fh / frac, h * 0.3, h))
        cx = fx + fw / 2
        cy = fy + fh / 2 + crop_h * 0.12  # keep head in the upper third
        return np.array([cx, cy, crop_h], np.float32)

    def doing(self, face: Optional[Face], h: int) -> str:
        """What the framing is doing, for the effect's card and the log: whether a face was found,
        and the crop being held, to the nearest tenth so that the text does not change every frame."""
        if face is None:
            return "no face found"
        crop = float(self.state[2]) if self.state is not None else float(h)
        return f"zoom {max(1.0, h / max(crop, 1.0)):.1f}x"

    def process(self, frame, ctx):
        h, w = frame.shape[:2]
        face = None
        ar = self.nvidia(getattr(ctx.hub, "maxine_ar", None))
        err = None
        if ar is not None:
            try:   # NVIDIA's FaceBoxDetection, largest face first
                boxes = sorted(ar.face_boxes(frame), key=lambda b: -b[2] * b[3])
                face = Face(np.array(boxes[0], np.float32), np.zeros((5, 2), np.float32), 1.0) if boxes else None
                self.used(engines.NVIDIA, f"FaceBoxDetection; framing by OpenBroadcast; {self.doing(face, h)}")
            except Exception as e:  # noqa: BLE001
                ar, err = None, self.nvidia_failed(ar, "FaceBoxDetection", e)
        if ar is None:
            faces = ctx.faces()
            face = faces[0] if faces else None
            self.used(engines.OPEN, f"{self.open_detail}; {self.doing(face, h)}",
                      self.why_not_nvidia(ctx.hub, err, ar=True))
        now = time.monotonic()
        if face is not None:
            self.last_seen = now
        tgt = self.target(face, w, h)
        if face is None and now - self.last_seen < 1.5 and self.state is not None:
            tgt = self.state.copy()  # hold position briefly when the face is lost
        if self.state is None:
            self.state = tgt
        else:
            d = np.abs(tgt - self.state)
            dead = np.array([0.04 * self.state[2], 0.04 * self.state[2], 0.06 * self.state[2]])
            move = np.where(d > dead, 1.0, 0.0)
            self.state = self.state + (tgt - self.state) * (0.08 * move + 0.01)
        cx, cy, ch = self.state
        ch = float(np.clip(ch, 32, h))
        cw = ch * w / h
        if cw > w:
            cw, ch = w, w * h / w
        x0 = float(np.clip(cx - cw / 2, 0, w - cw))
        y0 = float(np.clip(cy - ch / 2, 0, h - ch))
        self.last_rect = (x0, y0, cw, ch)
        if cw >= w - 1 and ch >= h - 1:
            return frame
        sx, sy = w / cw, h / ch
        M = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]], np.float32)
        out = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ctx.remap_faces(M)
        return out


# --------------------------------------------------------------- eye contact
RIGHT_EYE = dict(contour=[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
                 outer=33, inner=133, upper=159, lower=145, iris=468, ring=[469, 470, 471, 472])
LEFT_EYE = dict(contour=[263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
                outer=263, inner=362, upper=386, lower=374, iris=473, ring=[474, 475, 476, 477])


class EyeContact(VideoEffect):
    nvidia_runtime = "ar"
    """Geometric gaze redirection: moves each iris toward the eye's
    camera-facing position inside the eyelid aperture, refilling the sclera."""
    open_detail = "landmark-based eye redirection"
    nvidia_none = None

    effect_id = "eye_contact"

    def __init__(self):
        self.natural = True
        self.strength = 1.0
        self.smooth = None
        self.fade = 0.0
        self.last_debug = {}

    def configure(self, params: dict) -> None:
        self.natural = bool(params.get("naturalGaze", True))
        self.strength = float(params.get("strength", 1.0))

    def reset(self) -> None:
        self.smooth = None
        self.fade = 0.0

    @staticmethod
    def _eye_geom(mesh: np.ndarray, e: dict) -> dict:
        p = mesh[:, :2]
        outer, inner = p[e["outer"]], p[e["inner"]]
        width = float(np.linalg.norm(outer - inner))
        upper, lower = p[e["upper"]], p[e["lower"]]
        center = np.array([(outer[0] + inner[0]) / 2, (upper[1] + lower[1]) / 2], np.float32)
        iris = p[e["iris"]]
        radius = float(np.mean(np.linalg.norm(p[e["ring"]] - iris, axis=1)))
        opening = float(lower[1] - upper[1])
        return dict(width=width, center=center, iris=iris, radius=radius, opening=opening,
                    contour=p[e["contour"]].astype(np.float32))

    def _redirect(self, frame: np.ndarray, g: dict, shift: np.ndarray) -> None:
        h, w = frame.shape[:2]
        pad = int(g["width"] * 0.75) + 4
        x0 = int(max(0, g["center"][0] - pad))
        x1 = int(min(w, g["center"][0] + pad))
        y0 = int(max(0, g["center"][1] - pad))
        y1 = int(min(h, g["center"][1] + pad))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        off = np.array([x0, y0], np.float32)
        rh, rw = roi.shape[:2]
        yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        contour = g["contour"] - off
        ic = g["iris"] - off
        r = g["radius"] * 1.08

        # 1) eyelids follow vertical gaze: lift the upper lid when looking up
        lift = float(max(0.0, -shift[1]) * 0.85)
        if lift > 0.3:
            sx = g["width"] * 0.35
            bump_x = np.exp(-0.5 * ((xx - ic[0]) / sx) ** 2)
            lid_y = ic[1] - g["opening"] * 0.5
            below = smoothstep(ic[1] + r * 0.2, lid_y, yy)  # 0 at iris centre, 1 at the lid
            above = smoothstep(lid_y - g["opening"] * 2.2, lid_y, yy)  # fades toward the brow
            wy = np.where(yy < lid_y, above, below)
            map_y = yy + lift * bump_x * wy
            roi = cv2.remap(roi, xx, map_y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            # move the upper contour points (first half of the contour list) up
            upper_n = len(contour) // 2 + 1
            cb = np.exp(-0.5 * ((contour[:upper_n, 0] - ic[0]) / sx) ** 2)
            contour = contour.copy()
            contour[:upper_n, 1] -= lift * cb
            # the region of the iris that was under the lid becomes visible
            orig_contour = (g["contour"] - off)
        else:
            orig_contour = contour
        ap_orig = np.zeros((rh, rw), np.uint8)
        cv2.fillPoly(ap_orig, [orig_contour.astype(np.int32)], 255)
        ap_hard = np.zeros((rh, rw), np.uint8)
        cv2.fillPoly(ap_hard, [contour.astype(np.int32)], 255)
        ap = cv2.GaussianBlur(ap_hard.astype(np.float32) / 255.0, (0, 0), max(0.8, g["width"] / 40))

        disk = smoothstep(r + 1.0, r - 1.0, np.hypot(xx - ic[0], yy - ic[1]))
        src = frame[y0:y1, x0:x1].astype(np.float32)
        vis = (ap_orig > 0).astype(np.float32)
        # 2) reconstruct the hidden part of the iris by mirroring across its centre row
        mir_y = (2 * ic[1] - yy).astype(np.float32)
        mirrored = cv2.remap(src, xx, mir_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mir_vis = cv2.remap(vis, xx, mir_y, cv2.INTER_NEAREST, borderValue=0)
        iris_full = src * vis[..., None] + mirrored * ((1 - vis) * mir_vis)[..., None]
        full_alpha = disk * np.clip(vis + mir_vis, 0, 1)
        vis_alpha = disk * vis

        # 3) sclera colour for the vacated area
        ring = smoothstep(r + 3.0, r + 1.0, np.hypot(xx - ic[0], yy - ic[1]))
        sclera_mask = (ap_orig > 0) & (ring < 0.05)
        neutral = np.array([205, 208, 215], np.float32)
        if sclera_mask.sum() > 4:
            sc = src[sclera_mask]
            bright = sc[np.argsort(sc.sum(axis=1))[-max(3, len(sc) // 4):]]
            sclera_col = np.median(bright, axis=0)
            # shadowed / squinting eyes: pull toward a plausible sclera tone
            lum = float(sclera_col.mean())
            skin = float(src[ap_orig == 0].mean()) if (ap_orig == 0).any() else 150.0
            if lum < skin * 1.05:
                sclera_col = 0.5 * sclera_col + 0.5 * np.minimum(neutral, skin * 1.15)
        else:
            sclera_col = neutral
        min_l = float(sclera_col.mean()) * 0.75
        empty = roi.copy()
        rows = np.where((disk > 0.05).any(axis=1) | ((ap_hard > 0) & (ap_orig == 0)).any(axis=1))[0]
        for y in rows:
            inside = np.where(ap_hard[y] > 0)[0]
            if len(inside) < 2:
                continue
            ir = np.where((disk[y] > 0.05) | ((ap_hard[y] > 0) & (ap_orig[y] == 0)))[0]
            a, b = ir.min() - 2, ir.max() + 2
            left = inside[(inside < a) & (ap_orig[y, inside] > 0)]
            right = inside[(inside > b) & (ap_orig[y, inside] > 0)]
            lc = src[y, left[-3:]].mean(axis=0) if len(left) else sclera_col
            rc = src[y, right[:3]].mean(axis=0) if len(right) else sclera_col
            lc = lc if lc.mean() >= min_l else sclera_col
            rc = rc if rc.mean() >= min_l else sclera_col
            span = np.arange(max(a, 0), min(b, rw - 1) + 1)
            t = ((span - a) / max(b - a, 1))[:, None]
            empty[y, span] = (lc * (1 - t) + rc * t) * 0.85 + sclera_col * 0.15
        empty = cv2.GaussianBlur(empty, (3, 3), 0)

        # 4) move the (reconstructed) iris and composite inside the new aperture
        M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
        moved = cv2.warpAffine(iris_full, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        use_alpha = full_alpha if lift > 0.3 or shift[1] > 0 else vis_alpha
        moved_a = cv2.warpAffine(use_alpha.astype(np.float32), M, (rw, rh), flags=cv2.INTER_LINEAR)[..., None]
        eye = empty * (1 - moved_a) + moved * moved_a
        a3 = ap[..., None]
        out = roi * (1 - a3) + eye * a3
        frame[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)

    def process(self, frame, ctx):
        ar = self.nvidia(getattr(ctx.hub, "maxine_ar", None))
        err = None
        if ar is not None:
            try:   # NVIDIA's GazeRedirection returns the corrected frame
                out = ar.eye_contact(frame)
                ctx.rebind(out)
                self.used(engines.NVIDIA, "GazeRedirection")
                return out
            except Exception as e:  # noqa: BLE001
                err = self.nvidia_failed(ar, "GazeRedirection", e)
        self.used(engines.OPEN, self.open_detail, self.why_not_nvidia(ctx.hub, err, ar=True))
        face = ctx.primary_face(with_mesh=True)
        if face is None or face.mesh is None:
            self.fade = max(0.0, self.fade - 0.2)
            return frame
        mesh = face.mesh
        eyes = [self._eye_geom(mesh, RIGHT_EYE), self._eye_geom(mesh, LEFT_EYE)]
        widths = [e["width"] for e in eyes]
        if min(widths) < 12:  # too small to edit convincingly
            return frame
        # normalised gaze offset (iris relative to eye centre), averaged over both eyes
        offs = np.mean([(e["iris"] - e["center"]) / e["width"] for e in eyes], axis=0)
        openness = np.mean([e["opening"] / e["width"] for e in eyes])
        # head yaw proxy: nose tip vs. eye midpoint
        nose = mesh[1, :2]
        mid = (eyes[0]["center"] + eyes[1]["center"]) / 2
        yaw = (nose[0] - mid[0]) / (np.linalg.norm(eyes[0]["center"] - eyes[1]["center"]) + 1e-6)
        # neutral iris position when looking into the lens sits slightly above the lid midpoint
        target = np.array([0.0, -0.02], np.float32)
        err = offs - target
        if self.smooth is None:
            self.smooth = err.copy()
        self.smooth = 0.85 * self.smooth + 0.15 * err
        corr_src = self.smooth if self.natural else err
        corr = -corr_src * (0.75 if self.natural else 1.0) * self.strength
        looking_away = abs(err[0]) > 0.22 or abs(err[1]) > 0.18 or abs(yaw) > 0.35
        blinking = openness < 0.17
        want = 0.0 if (looking_away or blinking) else 1.0
        self.fade += (want - self.fade) * (0.5 if want < self.fade else 0.2)
        self.last_debug = dict(offset=offs.tolist(), openness=float(openness), yaw=float(yaw), fade=self.fade)
        if self.fade < 0.02:
            return frame
        out = frame.copy()
        for e in eyes:
            shift = corr * e["width"] * self.fade
            shift[0] = float(np.clip(shift[0], -0.18 * e["width"], 0.18 * e["width"]))
            shift[1] = float(np.clip(shift[1], -0.32 * e["opening"], 0.3 * e["opening"]))
            if np.hypot(*shift) < 0.3:
                continue
            self._redirect(out, e, shift)
        return out


# ---------------------------------------------------------------- key light
def kelvin_to_rgb(k: float) -> np.ndarray:
    """Tanner Helland approximation, returned as linear BGR gains (lum = 1)."""
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    rgb = np.clip(np.array([r, g, b]) / 255.0, 0, 1) ** 2.2
    lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    rgb = rgb / max(lum, 1e-6)
    return rgb[::-1].astype(np.float32)  # BGR


def sh9_basis(d: np.ndarray) -> np.ndarray:
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([0.282095 * np.ones_like(x), 0.488603 * y, 0.488603 * z, 0.488603 * x,
                     1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1),
                     1.092548 * x * z, 0.546274 * (x * x - y * y)], axis=-1)


_SH_A = np.array([math.pi, 2 * math.pi / 3, 2 * math.pi / 3, 2 * math.pi / 3, math.pi / 4, math.pi / 4,
                  math.pi / 4, math.pi / 4, math.pi / 4], np.float32)


def environment_sh(path: str) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Project an equirectangular environment onto 9 SH coefficients (BGR).

    Directions use camera space: x right, y down, z toward the viewer.
    Returns (coeffs[9,3], dominant light direction).
    """
    img = cv2.imread(path, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if img is None:
        return None
    if img.dtype == np.uint8:
        img = to_linear(img)
    elif img.dtype == np.uint16:
        img = (img.astype(np.float32) / 65535.0) ** 2.2
    img = cv2.resize(img.astype(np.float32), (128, 64), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = (v + 0.5) / h * math.pi  # 0 = up
    phi = (u + 0.5) / w * 2 * math.pi - math.pi  # 0 = in front of the subject (toward camera)
    d = np.stack([np.sin(theta) * np.sin(phi), -np.cos(theta), np.sin(theta) * np.cos(phi)], axis=-1)
    dw = (2 * math.pi / w) * (math.pi / h) * np.sin(theta)
    Y = sh9_basis(d)
    coeffs = np.einsum("hwk,hwc,hw->kc", Y, img, dw).astype(np.float32)
    lum = img @ np.array([0.0722, 0.7152, 0.2126], np.float32)
    i = int(np.argmax(cv2.GaussianBlur(lum, (0, 0), 3)))
    dom = d.reshape(-1, 3)[i]
    return coeffs, dom


def sh_irradiance(coeffs: np.ndarray, normals: np.ndarray) -> np.ndarray:
    Y = sh9_basis(normals)
    return np.einsum("...k,kc->...c", Y * _SH_A, coeffs)


class VirtualKeyLight(VideoEffect):
    """Relights the subject with a soft virtual key light.

    The subject's shape is approximated by a face ellipsoid blended into a
    body normal field derived from the person matte; shading comes from a
    warm/cool key + fill preset or a user-supplied HDRI (spherical harmonics).
    """
    open_detail = "face-aware relighting"
    nvidia_none = "NVIDIA publishes no runtime model for this effect"

    effect_id = "virtual_key_light"
    WORK_W = 320

    def __init__(self):
        self.warmth = 0.5
        self.strength = 0.7
        self.env_path = ""
        self._env = None
        self._face_s = None
        self._grids: Optional[tuple] = None

    def configure(self, params: dict) -> None:
        self.warmth = float(params.get("warmth", 0.5))
        self.strength = float(params.get("strength", 0.7))
        p = str(params.get("environmentPath", "") or "")
        if p.startswith(("\\\\", "//")) or (p and not os.path.isabs(p)):
            log.warning("virtual key light: ignoring environment %r (only local absolute paths)", p)
            p = ""
        if p != self.env_path:
            self.env_path = p
            self._env = environment_sh(p) if p and os.path.isfile(p) else None

    def _light_color(self) -> np.ndarray:
        k = 7200 - self.warmth * 4300  # 7200 K (cool) .. 2900 K (warm)
        return kelvin_to_rgb(k)

    def _grid(self, w: int, h: int) -> tuple:
        """Pixel coordinates of the working picture (made once for a size)."""
        g = self._grids
        if g is None or g[0] != (w, h):
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            g = self._grids = ((w, h), xx, yy)
        return g[1], g[2]

    def _normals(self, mask: np.ndarray, face: Optional[Face]) -> np.ndarray:
        h, w = mask.shape
        m = cv2.GaussianBlur(mask, (0, 0), w / 40)
        k = np.float32(w / 12.0)
        nx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3) * -k
        ny = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3) * -k
        nz = np.ones_like(m)
        if face is not None:
            fx, fy, fw, fh = face.box
            cx, cy = fx + fw / 2, fy + fh * 0.45
            a, b = fw * 0.62, fh * 0.7
            xx, yy = self._grid(w, h)
            u = (xx - cx) / a
            v = (yy - cy) / b
            rr = u * u + v * v
            wgt = smoothstep(1.15, 0.8, np.sqrt(rr))
            nx += (u - nx) * wgt
            ny += (v - ny) * wgt
            nz += (np.sqrt(np.clip(1 - rr, 0, 1)) * np.float32(1.2) - nz) * wgt
        inv = 1.0 / (np.sqrt(nx * nx + ny * ny + nz * nz) + np.float32(1e-6))
        return np.dstack([nx * inv, ny * inv, nz * inv])

    def process(self, frame, ctx):
        h, w = frame.shape[:2]
        sw = self.WORK_W
        sh = int(round(h * sw / w))
        s = sw / w
        # the matte is only needed small: NVIDIA's is taken as its runtime made it (bytes), so
        # that no float matte of the whole frame is made for this effect
        m8 = ctx.matte8()
        mask = ctx.mask() if m8 is None else None
        face = ctx.primary_face()
        if m8 is None and mask is None and face is None:
            return frame
        m_small = None
        if m8 is not None:
            m_small = cv2.resize(m8, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32) * np.float32(1 / 255)
        elif mask is not None:
            m_small = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA)
        sface = None
        if face is not None:
            sface = Face(face.box * s, face.landmarks5 * s, face.score)
        if m_small is None:
            m_small = np.zeros((sh, sw), np.float32)
            fx, fy, fw, fh = sface.box
            cv2.ellipse(m_small, (int(fx + fw / 2), int(fy + fh / 2)), (int(fw * 0.7), int(fh * 0.9)), 0, 0, 360, 1, -1)
            m_small = cv2.GaussianBlur(m_small, (0, 0), sw / 50)
        n = self._normals(m_small, sface)
        if self._env is not None:
            coeffs, dom = self._env
            irr = sh_irradiance(coeffs, n)
            irr_ref = sh_irradiance(coeffs, np.array([0, 0, 1], np.float32))
            shade = irr / (np.max(irr_ref) + 1e-6)
            color = np.ones(3, np.float32)
        else:
            L = np.array([-0.45, -0.4, 0.8], np.float32)
            L /= np.linalg.norm(L)
            lam = np.clip(n @ L, 0, 1)
            fill = 0.45 + 0.25 * n[..., 2]
            shade = (0.75 * lam + fill)[..., None] / 1.2
            color = self._light_color()
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
        lin = to_linear(small)
        # exposure: bring the face toward a well-lit level
        if sface is not None:
            fx, fy, fw, fh = sface.box.astype(int)
            roi = lin[max(fy, 0):max(fy + fh, 1), max(fx, 0):max(fx + fw, 1)]
            face_l = float(np.mean(roi)) if roi.size else 0.2
        else:
            face_l = float((lin.mean(axis=2) * m_small).sum() / (m_small.sum() + 1e-6))
        expo = float(np.clip((0.30 / max(face_l, 1e-3)) ** 0.6, 0.85, 2.2))
        gain = 1.0 + self.strength * (expo * shade * color[None, None, :] - 1.0)
        gain = 1.0 + (gain - 1.0) * m_small[..., None]
        # highlight shoulder: limit gain where the (relit) image would clip
        relit = lin * gain
        peak = np.maximum(np.maximum(relit[..., 0], relit[..., 1]), relit[..., 2])[..., None]
        knee = 0.8
        target = np.where(peak > knee, knee + (1 - knee) * (1 - np.exp(-(peak - knee) / (1 - knee))), peak)
        gain = gain * (target / np.maximum(peak, 1e-6))
        # apply in display space: srgb_out ~= srgb_in * gain^(1/2.2)
        g = np.power(np.maximum(gain, 1e-4), 1 / 2.2).astype(np.float32)
        g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
        # (one pass over the frame, rounded and saturated as the float product was: a float copy
        # of a 1080p frame and two more passes took 9 ms of this effect's 21)
        return cv2.multiply(frame, g, dtype=cv2.CV_8U)


# ------------------------------------------------------- virtual background
class Background(VideoEffect):
    """Blur / replace / remove using the shared person matte."""
    open_detail = "segmentation matte and compositing"
    nvidia_none = None

    def __init__(self, effect_id: str):
        self.effect_id = effect_id
        self.strength = 0.5
        self.mode = "quality"
        self.image_path = ""
        self.fill = (0, 0, 0)
        self._bg_img = None
        self._bg_cap = None
        self._bg_cache = None
        self._bg_lock = threading.Lock()
        self.last_alpha: Optional[np.ndarray] = None

    def configure(self, params: dict) -> None:
        self.strength = float(params.get("strength", 0.5))
        self.mode = str(params.get("mode", "quality"))
        p = str(params.get("imagePath", "") or "")
        if p != self.image_path:
            self.image_path = p
            self._load_background(p)
        col = str(params.get("fillColor", "#000000") or "#000000").lstrip("#")
        try:
            self.fill = (int(col[4:6], 16), int(col[2:4], 16), int(col[0:2], 16))
        except ValueError:
            self.fill = (0, 0, 0)

    def _load_background(self, path: str) -> None:
        with self._bg_lock:
            if self._bg_cap is not None:
                self._bg_cap.release()
            self._bg_img = None
            self._bg_cap = None
            self._bg_cache = None
            if not path or not os.path.isfile(path):
                return
            ext = os.path.splitext(path)[1].lower()
            if ext in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
                cap = cv2.VideoCapture(path)
                if cap.isOpened():
                    self._bg_cap = cap
            else:
                img = cv2.imread(path, cv2.IMREAD_COLOR)
                if img is not None:
                    self._bg_img = img

    @staticmethod
    def _cover(img: np.ndarray, w: int, h: int) -> np.ndarray:
        ih, iw = img.shape[:2]
        s = max(w / iw, h / ih)
        nw, nh = int(math.ceil(iw * s)), int(math.ceil(ih * s))
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        x0, y0 = (nw - w) // 2, (nh - h) // 2
        return r[y0:y0 + h, x0:x0 + w]

    def _background(self, w: int, h: int) -> Optional[np.ndarray]:
        with self._bg_lock:
            if self._bg_cap is not None:
                ok, fr = self._bg_cap.read()
                if not ok:
                    self._bg_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, fr = self._bg_cap.read()
                return self._cover(fr, w, h) if ok else None
            if self._bg_img is not None:
                if self._bg_cache is None or self._bg_cache.shape[:2] != (h, w):
                    self._bg_cache = self._cover(self._bg_img, w, h)
                return self._bg_cache
        return None

    def chain_steps(self, w: int, h: int) -> Optional[dict]:
        matte = ("matte", {"mode": 1 if self.mode == "performance" else 0})
        if self.effect_id == "background_blur":
            return {"steps": [matte, ("blur", {"strength": self.strength})], "detail": "GreenScreen matte, BackgroundBlur"}
        if self.effect_id == "background_replace":
            b = self._background(w, h)
            if b is None:
                return {"steps": [matte, ("blur", {"strength": self.strength})],
                        "detail": "GreenScreen matte, BackgroundBlur (no image chosen)"}
            return {"steps": [matte, ("composite", {})], "background": b,
                    "detail": "GreenScreen matte, NvCVImage_Composite"}
        return {"steps": [matte, ("remove", {"color": list(self.fill)})], "want_matte": True,
                "detail": "GreenScreen matte, NvCVImage_CompositeOverConstant"}

    def _blur(self, frame: np.ndarray, m: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        ds = 4
        sw, sh = max(1, w // ds), max(1, h // ds)
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        sigma = 1.0 + self.strength * 14.0 * (w / 1280)
        if self.mode == "quality":
            # blur the background only, so the person's colours don't bleed into it
            bgw = 1.0 - cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA)
            bgw = np.clip(bgw * 1.2 - 0.2, 0, 1)
            num = cv2.GaussianBlur(small * bgw[..., None], (0, 0), sigma)
            den = cv2.GaussianBlur(bgw, (0, 0), sigma)[..., None]
            fallback = cv2.GaussianBlur(small, (0, 0), sigma)
            blurred = np.where(den > 1e-3, num / np.maximum(den, 1e-3), fallback)
        else:
            blurred = cv2.GaussianBlur(small, (0, 0), sigma)
        return cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)

    def process(self, frame, ctx):
        # NVIDIA's matte as its runtime made it, when it is NVIDIA's: its blur and compositing take
        # that back as it is (the float matte is made only if OpenBroadcast composites)
        m = ctx.matte8(self.mode)
        if m is None:
            m = ctx.mask(self.mode)
        if m is None:
            return frame
        h, w = frame.shape[:2]
        self.last_alpha = m
        fg = frame
        maxine = self.nvidia(getattr(ctx.hub, "maxine", None))
        if ctx.mask_loading:                  # the matte's model is loading: NVIDIA's blur and
            self._nv_loading = ctx.mask_loading     # compositing wait for it with this frame
            maxine = None
        elif not ctx.mask_from_nvidia:
            # the matte is OpenBroadcast's (GreenScreen failed, and is asked again after a while):
            # NVIDIA's blur over it would be reported as NVIDIA's "GreenScreen matte, BackgroundBlur"
            # for a frame an open model cut out. The whole frame is OpenBroadcast's, and says why.
            maxine = None
        err = None
        if self.effect_id == "background_blur" and maxine is not None:
            try:   # NVIDIA's BackgroundBlur composites the frame itself
                out = maxine.blur(frame, m, self.strength)
                self.used(engines.NVIDIA, "GreenScreen matte, BackgroundBlur")
                return out
            except Exception as e:  # noqa: BLE001
                err = self.nvidia_failed(maxine, "BackgroundBlur", e)
                maxine = None
        if maxine is not None and self.effect_id != "background_blur":
            # NVIDIA's own compositing (NVCVImage) with NVIDIA's matte; no light wrap
            try:
                if self.effect_id == "background_replace":
                    b = self._background(w, h)
                    if b is not None:
                        out = maxine.composite(frame, m, b)
                        self.used(engines.NVIDIA, "GreenScreen matte, NvCVImage_Composite")
                        return out
                    out = maxine.blur(frame, m, self.strength)
                    self.used(engines.NVIDIA, "GreenScreen matte, BackgroundBlur (no image chosen)")
                    return out
                ctx.alpha = m
                out = maxine.remove(frame, m, self.fill)
                self.used(engines.NVIDIA, "GreenScreen matte, NvCVImage_CompositeOverConstant")
                return out
            except Exception as e:  # noqa: BLE001
                err = self.nvidia_failed(maxine, "compositing", e)
        seg = {"rvm": "RVM", "modnet": "MODNet"}.get(ctx.hub.segmenter_backend, ctx.hub.segmenter_backend)
        matte = "NVIDIA GreenScreen matte, " if ctx.mask_from_nvidia else f"{seg} matte, "
        self.used(engines.OPEN, matte + "OpenBroadcast compositing",
                  self._nv_loading or getattr(ctx.hub, "matte_failed", None) or self.why_not_nvidia(ctx.hub, err))
        m = ctx.mask(self.mode)
        a = np.ascontiguousarray(m, dtype=np.float32)
        inv = 1.0 - a
        if self.effect_id == "background_blur":
            bg = np.clip(self._blur(frame, m), 0, 255).astype(np.uint8)
        elif self.effect_id == "background_replace":
            b = self._background(w, h)
            if b is None:
                bg = np.clip(self._blur(frame, m), 0, 255).astype(np.uint8)
            else:
                bg = b
                if self.mode == "quality":
                    # light wrap: let a little of the new background spill over the edges
                    soft = self._soft_bg(bg)
                    edge = np.clip(a * inv * 2.0, 0, 1)
                    fg = cv2.blendLinear(frame, soft, 1.0 - edge, edge)
        else:
            bg = np.empty_like(frame)
            bg[:] = self.fill
            ctx.alpha = m
        return cv2.blendLinear(fg, bg, a, inv)

    def _soft_bg(self, bg: np.ndarray) -> np.ndarray:
        if self._bg_cap is None and getattr(self, "_soft_key", None) is bg:
            return self._soft
        h, w = bg.shape[:2]
        small = cv2.resize(bg, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2), (w, h), interpolation=cv2.INTER_LINEAR)
        self._soft_key, self._soft = bg, soft
        return soft


# ------------------------------------------------------------------ vignette
class Vignette(VideoEffect):
    open_detail = "vignette shader"
    nvidia_none = "NVIDIA publishes no runtime model for this effect"
    effect_id = "vignette"

    def __init__(self):
        self.strength = 0.5
        self.face_tracking = True
        self.center = None
        self._map = None
        self._key = None

    def configure(self, params: dict) -> None:
        self.strength = float(params.get("strength", 0.5))
        self.face_tracking = bool(params.get("faceTracking", True))

    def process(self, frame, ctx):
        h, w = frame.shape[:2]
        target = np.array([w / 2, h / 2], np.float32)
        if self.face_tracking:
            f = ctx.primary_face()
            if f is not None:
                target = np.array(f.center, np.float32)
        self.center = target if self.center is None else self.center + (target - self.center) * 0.15
        q = (int(self.center[0] / w * 200), int(self.center[1] / h * 200), round(self.strength, 2), w, h)
        if q != self._key:
            self._key = q
            sw, sh = 160, max(1, int(160 * h / w))
            yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
            cx, cy = self.center[0] / w * sw, self.center[1] / h * sh
            d = np.hypot((xx - cx) / (sw * 0.62), (yy - cy) / (sh * 0.62))
            v = 1.0 - (0.15 + 0.8 * self.strength) * smoothstep(0.45 - 0.2 * self.strength, 1.25, d)
            self._map = cv2.resize(v.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        return (frame * self._map).astype(np.uint8)


# ---------------------------------------------------------- super resolution
def contrast_adaptive_sharpen(img: np.ndarray, sharpness: float) -> np.ndarray:
    """AMD FidelityFX CAS-style sharpening on luma (float32 BGR in [0,255])."""
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y = ycc[..., 0] / 255.0
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    mn = cv2.erode(y, k)
    mx = cv2.dilate(y, k)
    amp = np.sqrt(np.clip(np.minimum(mn, 1.0 - mx) / (mx + 1e-5), 0, 1))
    peak = -1.0 / (8.0 - 3.0 * sharpness)
    wgt = amp * peak
    cross = cv2.filter2D(y, -1, np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32))
    ys = (y + wgt * cross) / (1 + 4 * wgt)
    ycc[..., 0] = np.clip(ys, 0, 1) * 255
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), 0, 255)


def vsr_output_size(w: int, h: int, out_w: int, out_h: int) -> Optional[tuple[int, int]]:
    """Validate/derive the VSR output size (keep aspect, upscale only, short edge <= 2160, <= 4096)."""
    aspect = w / h
    if out_w and not out_h:
        out_h = int(round(out_w / aspect))
    elif out_h and not out_w:
        if h <= w:
            out_w = int(round(out_h * aspect))
        else:  # portrait: height tiers name the short edge
            out_w = out_h
            out_h = int(round(out_w / aspect))
    if not out_w or not out_h:
        return None
    if abs(out_w / out_h - aspect) > 0.02 or out_w <= w or out_h <= h:
        return None
    if min(out_w, out_h) > 2160 or max(out_w, out_h) > 4096:
        return None
    return out_w - out_w % 2, out_h - out_h % 2


class AIUpscaler:
    """Real-ESRGAN general-x4v3 (BSD-3) run in overlapping tiles, each tile
    resized straight to the target scale so memory stays bounded."""

    TILE = 256
    PAD = 12

    def __init__(self):
        self.session = None
        self.ok = False
        self.ms = 0.0
        from ..core import models
        p = models.ensure("realesr_x4v3", allow_download=False)
        if p is not None:
            try:
                from ..core.inference import create_session
                self.session = create_session(str(p), use_gpu=True)
                self.inp = self.session.get_inputs()[0].name
                self.ok = True
            except Exception as e:  # noqa: BLE001
                log.warning("AI upscaler unavailable: %s", e)

    def _run(self, tile_bgr: np.ndarray) -> np.ndarray:
        x = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] * (1 / 255.0)
        y = self.session.run(None, {self.inp: np.ascontiguousarray(x)})[0][0]
        return cv2.cvtColor(np.clip(y.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    def upscale(self, frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        ow, oh = size
        sx, sy = ow / w, oh / h
        out = np.empty((oh, ow, 3), np.uint8)
        T, P = self.TILE, self.PAD
        for y0 in range(0, h, T):
            for x0 in range(0, w, T):
                y1, x1 = min(y0 + T, h), min(x0 + T, w)
                py0, px0 = max(0, y0 - P), max(0, x0 - P)
                py1, px1 = min(h, y1 + P), min(w, x1 + P)
                up = self._run(frame[py0:py1, px0:px1])
                th, tw = int(round((py1 - py0) * sy)), int(round((px1 - px0) * sx))
                up = cv2.resize(up, (tw, th), interpolation=cv2.INTER_AREA)
                oy0, ox0 = int(round(y0 * sy)), int(round(x0 * sx))
                oy1, ox1 = int(round(y1 * sy)), int(round(x1 * sx))
                cy, cx = oy0 - int(round(py0 * sy)), ox0 - int(round(px0 * sx))
                out[oy0:oy1, ox0:ox1] = up[cy:cy + (oy1 - oy0), cx:cx + (ox1 - ox0)]
        self.ms = 0.7 * self.ms + 0.3 * (time.perf_counter() - t0) * 1000 if self.ms else (time.perf_counter() - t0) * 1000
        return out


class SuperResolution(VideoEffect):
    """Quality: Real-ESRGAN detail blended with a Lanczos + CAS upscale (removes
    compression artefacts and sharpens without the 'waxy' look of pure GAN
    output). Performance, or when the GPU can't keep up live: Lanczos/cubic +
    contrast-adaptive sharpening."""
    open_detail = "OpenBroadcast upscaler"
    nvidia_none = None

    effect_id = "video_super_resolution"
    AI_WEIGHT = 0.45

    def __init__(self, realtime: bool = True):
        self.out_w = 0
        self.out_h = 1440
        self.mode = "quality"
        self.passthrough = False
        self.realtime = realtime
        self._ai: Optional[AIUpscaler] = None
        self.ai_disabled = False  # set when live AI upscaling is too slow
        self.using_ai = False

    def configure(self, params: dict) -> None:
        self.out_w = int(params.get("outputWidth", 0) or 0)
        self.out_h = int(params.get("outputHeight", 1440) or 0)
        self.mode = str(params.get("mode", "quality"))
        self.fast, self._open_slow = 0.0, 0

    def output_size(self, w: int, h: int) -> Optional[tuple[int, int]]:
        return vsr_output_size(w, h, self.out_w, self.out_h)

    budget_ms = 28.0
    _slow = 0

    def _ai_ready(self) -> Optional[AIUpscaler]:
        if self.ai_disabled:
            return None
        if self.realtime:
            from ..core.inference import gpu_provider
            if gpu_provider() is None:  # far too slow on CPU for live video
                self.ai_disabled = True
                return None
        if self._ai is None:
            self._ai = AIUpscaler()
        return self._ai if self._ai.ok else None

    def reset(self) -> None:
        if self._ai is not None and not self._ai.ok:
            self._ai = None  # retry after models are downloaded

    def chain_steps(self, w: int, h: int) -> Optional[dict]:
        size = self.output_size(w, h)
        if size is None:
            return {"steps": [], "detail": "unchanged size"}
        want = size[1] / h
        scales = (4 / 3, 1.5, 2.0, 3.0, 4.0)
        s = min((x for x in scales if x >= want - 1e-3), default=max(scales))
        out = (int(round(w * s)), int(round(h * s)))
        detail = f"SuperRes x{s:.3g}: {w}x{h} to {out[0]}x{out[1]}"
        res = {"steps": [("superres", {"scale": s, "mode": 1 if self.mode == "quality" else 0})], "detail": detail}
        if out != size:
            res["resize"] = size
            res["detail"] += f", resized to {size[0]}x{size[1]} by OpenBroadcast"
        return res

    def _nvidia(self, frame, size, maxine):
        """NVIDIA's SuperRes at its supported factor closest to the requested size (at least the
        requested size where one reaches it), then resized to exactly that size if needed."""
        h, w = frame.shape[:2]
        scales = getattr(maxine, "SUPERRES_SCALES", (4 / 3, 1.5, 2.0, 3.0, 4.0))
        want = size[1] / h
        s = min((x for x in scales if x >= want - 1e-3), default=max(scales))
        out = maxine.superres(frame, s, 1 if self.mode == "quality" else 0)
        detail = f"SuperRes x{s:.3g}: {w}x{h} to {out.shape[1]}x{out.shape[0]}"
        if (out.shape[1], out.shape[0]) != size:
            out = cv2.resize(out, size, interpolation=cv2.INTER_AREA if out.shape[0] > size[1] else cv2.INTER_LANCZOS4)
            detail += f", resized to {size[0]}x{size[1]} by OpenBroadcast"
        return out, detail

    def process(self, frame, ctx):
        h, w = frame.shape[:2]
        size = self.output_size(w, h)
        if size is None:
            self.passthrough = True
            return frame
        self.passthrough = False
        hub = getattr(ctx, "hub", None)
        maxine = self.nvidia(getattr(hub, "maxine", None))
        err = None
        if maxine is not None and hasattr(maxine, "superres"):
            try:
                out, detail = self._nvidia(frame, size, maxine)
                self.used(engines.NVIDIA, detail)
                return out
            except Exception as e:  # noqa: BLE001
                err = self.nvidia_failed(maxine, "SuperRes", e)
        if self.realtime and self.fast:
            # live, and the sharpened upscale below does not keep up at this size (147 ms a frame for
            # 3840x2160 on a fast processor): a plain resize, and the effect says so
            self.used(engines.OPEN, f"{self.open_detail}, plain resize (the sharpened one took "
                      f"{self.fast:.0f} ms a frame)", self.why_not_nvidia(hub, err))
            return cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        self.used(engines.OPEN, self.open_detail, self.why_not_nvidia(hub, err))
        t0 = time.perf_counter()
        out = self._open(frame, size)
        if self.realtime:
            ms = (time.perf_counter() - t0) * 1000
            self._open_slow = self._open_slow + 1 if ms > self.open_budget_ms else 0
            if self._open_slow >= 5:
                self.fast = ms
                log.info("OpenBroadcast's upscaler takes %.0f ms a frame at %dx%d; a plain resize for live video",
                         ms, size[0], size[1])
        return out

    #: what OpenBroadcast's own upscale of a live frame may take; over it five frames running, the
    #: effect resizes without sharpening (until it is configured again)
    open_budget_ms = 45.0
    _open_slow = 0
    fast = 0.0

    def _open(self, frame, size):
        interp = cv2.INTER_LANCZOS4 if self.mode == "quality" else cv2.INTER_CUBIC
        up = cv2.resize(frame, size, interpolation=interp)
        if self.mode == "quality":
            f = np.clip(contrast_adaptive_sharpen(up.astype(np.float32), 0.6), 0, 255).astype(np.uint8)
            ai = self._ai_ready()
            self.using_ai = ai is not None
            if ai is None:
                return f
            detail = ai.upscale(frame, size)
            if self.realtime and ai.ms > self.budget_ms:
                self._slow += 1 if ai.ms < 3 * self.budget_ms else 3
                if self._slow >= 3:
                    self.ai_disabled = True
                    log.info("AI upscaling takes %.0f ms/frame; falling back to CAS for live video", ai.ms)
            else:
                self._slow = 0
            return cv2.addWeighted(detail, self.AI_WEIGHT, f, 1 - self.AI_WEIGHT, 0)
        # performance: light unsharp mask on the upscaled image
        blur = cv2.GaussianBlur(up, (0, 0), 1.0)
        return cv2.addWeighted(up, 1.35, blur, -0.35, 0)


# ---------------------------------------------------------- frame generation
class FrameInterpolator:
    """Bidirectional DIS optical-flow interpolation with occlusion weighting."""

    PRESETS = {"performance": (cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST, 320),
               "balanced": (cv2.DISOPTICAL_FLOW_PRESET_FAST, 480),
               "quality": (cv2.DISOPTICAL_FLOW_PRESET_MEDIUM, 640)}

    def __init__(self, model: str = "balanced"):
        self.model = ""
        self.set_model(model)

    def set_model(self, model: str) -> None:
        if model == self.model:
            return
        self.model = model if model in self.PRESETS else "balanced"
        preset, self.work_w = self.PRESETS[self.model]
        self.dis = cv2.DISOpticalFlow_create(preset)

    def interpolate(self, f0: np.ndarray, f1: np.ndarray, ts: list[float]) -> list[np.ndarray]:
        h, w = f0.shape[:2]
        sw = min(self.work_w, w)
        sh = int(round(h * sw / w))
        g0 = cv2.cvtColor(cv2.resize(f0, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(cv2.resize(f1, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        f01 = self.dis.calc(g0, g1, None)
        f10 = self.dis.calc(g1, g0, None)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        # forward-backward consistency -> occlusion confidence
        f10_at = cv2.remap(f10, xx + f01[..., 0], yy + f01[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        f01_at = cv2.remap(f01, xx + f10[..., 0], yy + f10[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        c0 = np.exp(-np.linalg.norm(f01 + f10_at, axis=2) / 1.5)
        c1 = np.exp(-np.linalg.norm(f10 + f01_at, axis=2) / 1.5)
        scale = w / sw
        up = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)  # noqa: E731
        F01 = up(f01) * scale
        F10 = up(f10) * scale
        C0, C1 = up(c0), up(c1)
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        outs = []
        for t in ts:
            # backward warping with flow approximated at the target pixel
            w0 = cv2.remap(f0, X - t * F01[..., 0], Y - t * F01[..., 1], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            w1 = cv2.remap(f1, X - (1 - t) * F10[..., 0], Y - (1 - t) * F10[..., 1], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            a0 = (1 - t) * (C0 + 1e-3)
            a1 = t * (C1 + 1e-3)
            mix = (w0 * a0[..., None] + w1 * a1[..., None]) / (a0 + a1)[..., None]
            outs.append(np.clip(mix, 0, 255).astype(np.uint8))
        return outs


def create_effect(effect_id: str) -> VideoEffect:
    if effect_id == "video_noise_removal":
        return VideoNoiseRemoval()
    if effect_id == "auto_frame":
        return AutoFrame()
    if effect_id == "eye_contact":
        return EyeContact()
    if effect_id == "virtual_key_light":
        return VirtualKeyLight()
    if effect_id in ("background_blur", "background_replace", "background_remove"):
        return Background(effect_id)
    if effect_id == "vignette":
        return Vignette()
    if effect_id == "video_super_resolution":
        return SuperResolution()
    raise KeyError(effect_id)
