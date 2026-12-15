"""Thread-safe bridge from engine callbacks (any thread) to Qt signals."""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QImage

from .widgets import bgr_to_qimage


class EngineBridge(QObject):
    event = Signal(str, object)
    frame = Signal(QImage, QImage)  # processed, raw (raw may be null); in the interface's thread
    _waiting = Signal()             # a frame is waiting for the interface's thread: no picture in it

    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.preview_width = 960
        self.want_raw = False
        self._last = 0.0
        self.max_fps = 30.0
        # The camera's thread makes a picture for the preview up to thirty times a second, and the
        # interface's thread shows it. Sent as a signal each, the pictures a busy interface had not
        # got to yet waited in its queue, 4 to 6 MB apiece and without limit: ten seconds of a held
        # up interface was a gigabyte or two, a minute of it all the memory the computer had. One
        # picture waits here, the latest; the queue gets a signal with nothing in it, and only when
        # none is on its way already.
        self._latest = None
        self._latest_lock = threading.Lock()
        self._told = False
        self._waiting.connect(self._deliver, Qt.QueuedConnection)
        engine.subscribe(self._on_event)
        if engine.files is not None:
            pass

    def _on_event(self, topic, payload):
        self.event.emit(topic, payload)

    def attach_video(self):
        v = self.engine.video
        if v is not None and self._on_frame not in v.preview_callbacks:
            v.preview_callbacks.append(self._on_frame)

    def _on_frame(self, frame, alpha, raw):
        """In the camera's thread."""
        now = time.monotonic()
        if now - self._last < 1.0 / self.max_fps:
            return
        self._last = now
        img = bgr_to_qimage(frame, self.preview_width, alpha)
        rimg = bgr_to_qimage(raw, self.preview_width) if (self.want_raw and raw is not None) else QImage()
        with self._latest_lock:
            self._latest = (img, rimg)             # in place of one the interface never got to
            tell, self._told = not self._told, True
        if tell:
            self._waiting.emit()

    def _deliver(self):
        """In the interface's thread: the latest picture, whatever came before it."""
        with self._latest_lock:
            latest, self._latest, self._told = self._latest, None, False
        if latest is not None:
            self.frame.emit(*latest)


def connect_queued(signal, slot):
    signal.connect(slot, Qt.QueuedConnection)
