"""Virtual camera output (pyvirtualcam: OBS / Unity Capture on Windows,
v4l2loopback on Linux, OBS on macOS)."""
from __future__ import annotations

import sys
import threading
from typing import Optional

import numpy as np

from ..branding import VIRTUAL_CAMERA_NAME
from ..core.log import get_logger

log = get_logger("video.vcam")

try:
    import pyvirtualcam
except Exception:  # noqa: BLE001
    pyvirtualcam = None


def backends() -> list[str]:
    if sys.platform == "win32":
        return ["unitycapture", "obs"]
    if sys.platform.startswith("linux"):
        return ["v4l2loopback"]
    return ["obs"]


def _attempts(backend: str, device) -> list[tuple[str, object]]:
    """Ordered (backend, device) pairs to try."""
    if backend not in ("", "auto"):
        return [(backend, device)]
    if sys.platform == "win32":
        # our own named Unity Capture device first, then OBS, then any Unity Capture device
        return [("unitycapture", VIRTUAL_CAMERA_NAME), ("obs", None), ("unitycapture", None)]
    return [(b, device) for b in backends()]


class VirtualCamera:
    def __init__(self, backend: str = "auto", device: Optional[str] = None):
        self.backend = backend
        self.device = device
        self._cam = None
        self._size = (0, 0, 0.0)
        self._lock = threading.Lock()
        self.error = ""
        self.device_name = ""
        self.enabled = True
        self._fail_size = None

    @property
    def available(self) -> bool:
        return pyvirtualcam is not None

    def _open(self, w: int, h: int, fps: float) -> None:
        self.close()
        if pyvirtualcam is None:
            self.error = "pyvirtualcam is not installed"
            return
        last = None
        for b, dev in _attempts(self.backend, self.device):
            try:
                kw = {"backend": b}
                if dev:
                    kw["device"] = dev
                self._cam = pyvirtualcam.Camera(width=w, height=h, fps=fps, fmt=pyvirtualcam.PixelFormat.BGR,
                                                print_fps=False, **kw)
                self.device_name = self._cam.device
                self._size = (w, h, fps)
                self.error = ""
                log.info("Virtual camera '%s' (%s) %dx%d@%.0f", self.device_name, b, w, h, fps)
                return
            except Exception as e:  # noqa: BLE001
                last = e
        self.error = f"Virtual camera unavailable: {last}"
        self._fail_size = (w, h, fps)
        log.warning(self.error)

    def send(self, frame: np.ndarray, fps: float) -> None:
        if not self.enabled:
            return
        h, w = frame.shape[:2]
        key = (w, h, round(fps))
        with self._lock:
            if self._cam is None or (self._size[0], self._size[1], round(self._size[2])) != key:
                if self._fail_size == (w, h, fps):
                    return
                self._open(w, h, fps)
            if self._cam is not None:
                try:
                    self._cam.send(np.ascontiguousarray(frame))
                except Exception as e:  # noqa: BLE001
                    self.error = str(e)
                    self.close()

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:  # noqa: BLE001
                pass
        self._cam = None
