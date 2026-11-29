"""Thread-safe bridge from engine callbacks (any thread) to Qt signals."""
from __future__ import annotations

import time

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QImage

from .widgets import bgr_to_qimage


class EngineBridge(QObject):
    event = Signal(str, object)
    frame = Signal(QImage, QImage)  # processed, raw (raw may be null)

    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.preview_width = 960
        self.want_raw = False
        self._last = 0.0
        self.max_fps = 30.0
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
        now = time.monotonic()
        if now - self._last < 1.0 / self.max_fps:
            return
        self._last = now
        img = bgr_to_qimage(frame, self.preview_width, alpha)
        rimg = bgr_to_qimage(raw, self.preview_width) if (self.want_raw and raw is not None) else QImage()
        self.frame.emit(img, rimg)


def connect_queued(signal, slot):
    signal.connect(slot, Qt.QueuedConnection)
