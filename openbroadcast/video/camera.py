"""Webcam enumeration and capture."""
from __future__ import annotations

import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..branding import APP_NAME
from ..core.log import get_logger
from ..i18n import N_

log = get_logger("video.camera")

VIRTUAL_CAMERA_HINTS = ["obs virtual", "unity video capture", "virtual cam", "v4l2loopback", "dummy video",
                        "nvidia broadcast", APP_NAME.lower(), "snap camera", "xsplit vcam", "manycam"]

STANDARD_MODES = [(640, 480), (1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]


def res_label(w: int, h: int) -> str:
    short = min(w, h)
    return {480: "480p", 720: "720p HD", 1080: "1080p", 1440: "1440p", 2160: "4K"}.get(short, f"{w}x{h}")


@dataclass
class CameraInfo:
    id: str
    name: str
    index: int
    backend: int
    path: str = ""
    resolutions: list = field(default_factory=list)  # [{width, height, frameRate, label}]
    probed: bool = False

    def public(self, active: bool = False, current: Optional[dict] = None) -> dict:
        return {"id": self.id, "name": self.name, "active": active, "currentResolution": current,
                "availableResolutions": list(self.resolutions)}


def _stable_id(name: str, path: str) -> str:
    h = hashlib.sha1(f"{name}|{path}".encode()).hexdigest()[:10]
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32]
    return f"camera-{slug}-{h}"


def is_virtual_camera(name: str) -> bool:
    n = name.lower()
    return any(h in n for h in VIRTUAL_CAMERA_HINTS)


def default_backend() -> int:
    if sys.platform == "win32":
        return cv2.CAP_DSHOW
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_V4L2


def _linux_cameras() -> list[CameraInfo]:
    out = []
    for dev in sorted(glob.glob("/dev/video*"), key=lambda p: int(re.sub(r"\D", "", p) or 0)):
        idx = int(re.sub(r"\D", "", dev) or 0)
        name_file = f"/sys/class/video4linux/video{idx}/name"
        try:
            name = open(name_file).read().strip()
        except OSError:
            name = dev
        # only capture nodes (index 0 of each physical device)
        idx_file = f"/sys/class/video4linux/video{idx}/index"
        try:
            if int(open(idx_file).read().strip()) != 0:
                continue
        except (OSError, ValueError):
            pass
        out.append(CameraInfo(_stable_id(name, dev), name, idx, cv2.CAP_V4L2, dev))
    return out


def _linux_modes(dev: str) -> list[dict]:
    exe = shutil.which("v4l2-ctl")
    if not exe:
        return []
    try:
        txt = subprocess.run([exe, "-d", dev, "--list-formats-ext"], capture_output=True, text=True,
                             timeout=5).stdout
    except Exception:  # noqa: BLE001
        return []
    modes = set()
    cur = None
    for line in txt.splitlines():
        m = re.search(r"Size: Discrete (\d+)x(\d+)", line)
        if m:
            cur = (int(m.group(1)), int(m.group(2)))
            continue
        m = re.search(r"\((\d+(?:\.\d+)?) fps\)", line)
        if m and cur:
            modes.add((cur[0], cur[1], round(float(m.group(1)))))
    return [{"width": w, "height": h, "frameRate": f, "label": res_label(w, h)}
            for w, h, f in sorted(modes, key=lambda x: (x[0] * x[1], x[2])) if f >= 15]


def list_cameras(include_virtual: bool = False) -> list[CameraInfo]:
    cams: list[CameraInfo] = []
    if sys.platform.startswith("linux"):
        cams = _linux_cameras()
    else:
        try:
            from cv2_enumerate_cameras import enumerate_cameras
            backend = default_backend()
            for c in enumerate_cameras(backend):
                cams.append(CameraInfo(_stable_id(c.name, c.path or str(c.index)), c.name, c.index, backend,
                                       c.path or ""))
        except Exception as e:  # noqa: BLE001
            log.debug("cv2_enumerate_cameras failed (%s); probing indices", e)
            for i in range(6):
                cap = cv2.VideoCapture(i, default_backend())
                if cap.isOpened():
                    cams.append(CameraInfo(_stable_id(f"Camera {i}", str(i)), f"Camera {i}", i, default_backend()))
                cap.release()
    if not include_virtual:
        cams = [c for c in cams if not is_virtual_camera(c.name)]
    fake = os.environ.get("OPENBROADCAST_FAKE_CAMERA")
    if fake and os.path.isfile(fake):
        cap = cv2.VideoCapture(fake)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        f = round(cap.get(cv2.CAP_PROP_FPS) or 30)
        cap.release()
        cams.insert(0, CameraInfo(_stable_id("Test video", fake), f"Test video ({os.path.basename(fake)})", -1,
                                  cv2.CAP_ANY, fake, [{"width": w, "height": h, "frameRate": f,
                                                       "label": res_label(w, h)}]))
    for c in cams:
        if not c.resolutions:
            modes = _linux_modes(c.path) if c.path.startswith("/dev/") else []
            c.resolutions = modes or [{"width": w, "height": h, "frameRate": f, "label": res_label(w, h)}
                                      for (w, h) in STANDARD_MODES[:3] for f in (30,)]
    return cams


class CameraCapture:
    """Background capture thread that always holds the newest frame."""

    def __init__(self):
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._ts = 0.0
        self.info: Optional[CameraInfo] = None
        self.width = 0
        self.height = 0
        self.fps = 30.0
        self.error = ""
        self.measured_fps = 0.0
        self._file = False
        self._orphans: list = []

    @property
    def is_open(self) -> bool:
        return self._cap is not None

    def open(self, info: CameraInfo, width: int = 1280, height: int = 720, fps: float = 30.0) -> bool:
        self.close()
        self.error = ""
        self._file = info.index < 0 and bool(info.path)
        cap = cv2.VideoCapture(info.path) if self._file else cv2.VideoCapture(info.index, info.backend)
        if not cap.isOpened():
            self.error = N_("Selected camera already in use or unavailable")
            log.warning("Cannot open camera %s", info.name)
            return False
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # noqa: BLE001
            pass
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            self.error = N_("Another application is currently using this camera. To use it here, first stop "
                            "using it in the other application, and then click \"Retry\".")
            return False
        self.width = frame.shape[1]
        self.height = frame.shape[0]
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or fps) or fps
        self.info = info
        self._cap = cap
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        log.info("Camera %s opened at %dx%d@%.0f", info.name, self.width, self.height, self.fps)
        return True

    def _loop(self):
        n = 0
        t0 = time.monotonic()
        stop = self._stop
        cap = self._cap
        while not stop.is_set():
            if cap is None:
                break
            ok, frame = cap.read()
            if self._file:
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(max(0.0, 1.0 / max(self.fps, 1.0) - 0.002))
            if not ok or frame is None:
                self.error = N_("Camera stopped delivering frames")
                time.sleep(0.05)
                continue
            if stop.is_set():
                break
            with self._cv:
                self._frame = frame
                self._seq += 1
                self._ts = time.monotonic()
                self._cv.notify_all()
            n += 1
            dt = time.monotonic() - t0
            if dt >= 1.0:
                self.measured_fps = n / dt
                n = 0
                t0 = time.monotonic()
        if cap is not None and cap in self._orphans:
            self._orphans.remove(cap)
            cap.release()

    def read(self, last_seq: int, timeout: float = 0.5) -> tuple[Optional[np.ndarray], int, float]:
        with self._cv:
            self._cv.wait_for(lambda: self._seq != last_seq or self._stop.is_set(), timeout)
            return self._frame, self._seq, self._ts

    def show_settings(self) -> bool:
        """Open the driver's property page (Windows DirectShow)."""
        if self._cap is None:
            return False
        try:
            return bool(self._cap.set(cv2.CAP_PROP_SETTINGS, 1))
        except Exception:  # noqa: BLE001
            return False

    def probe_resolutions(self) -> list[dict]:
        """Ask the open device which of the standard modes it really supports."""
        if self._cap is None or self.info is None:
            return []
        found = []
        cap = self._cap
        for (w, h) in STANDARD_MODES:
            for f in (30, 60):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                cap.set(cv2.CAP_PROP_FPS, f)
                aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                af = round(cap.get(cv2.CAP_PROP_FPS) or 0)
                if (aw, ah) == (w, h) and (af == f or af == 0):
                    found.append({"width": w, "height": h, "frameRate": f, "label": res_label(w, h)})
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        if found:
            self.info.resolutions = found
            self.info.probed = True
        return found

    def close(self) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        cap, thread = self._cap, self._thread
        self._cap = None
        self._thread = None
        self._frame = None
        if thread is not None:
            thread.join(timeout=3.0)
            if thread.is_alive():
                # reader is stuck in a driver call: let it release the device when it returns
                self._orphans.append(cap)
                return
        if cap is not None:
            cap.release()


class FileSource:
    """Plays a video file as if it were a camera (testing / demo mode)."""

    def __init__(self, path: str, loop: bool = True):
        self.path = path
        self.loop = loop

    def as_info(self) -> CameraInfo:
        return CameraInfo(_stable_id(os.path.basename(self.path), self.path), os.path.basename(self.path), -1,
                          cv2.CAP_ANY, self.path, [])


def placeholder_frame(w: int, h: int, text: str = N_("Camera output unavailable")) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (38, 32, 30)
    scale = max(0.6, w / 1280)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(img, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (200, 200, 200), 2,
                cv2.LINE_AA)
    sub = APP_NAME
    (sw, sh), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.6, 1)
    cv2.putText(img, sub, ((w - sw) // 2, (h + th) // 2 + int(40 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.6, (60, 50, 232), 1, cv2.LINE_AA)
    return img


def frame_to_dict(info: CameraInfo) -> dict:
    return asdict(info)
