"""Mic test, speaker test, first-run walkthrough and model manager dialogs."""
from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton,
                               QStackedWidget, QVBoxLayout, QWidget)

from ..branding import APP_NAME, VIRTUAL_CAMERA_NAME
from ..core import catalog, models
from ..i18n import tr
from . import icons
from .widgets import ToggleSwitch, hline, label


def _speaker_device(engine):
    from ..audio import devices as ad
    return ad.find("output", engine.state.section(catalog.SPEAKER)["device"]) or ad.default_device("output")


class _ABPlayer:
    """Plays one of two aligned buffers and can switch between them mid-play."""

    def __init__(self, device):
        from ..audio.engine import Player
        self.player = Player()
        self.device = device
        self.a = np.zeros(0, np.float32)
        self.b = np.zeros(0, np.float32)
        self.use_b = True
        self.offset = 0
        self.started = 0.0

    def set(self, a, b):
        self.a, self.b = a, b

    @property
    def length(self) -> int:
        return len(self.a)

    @property
    def pos(self) -> int:
        if not self.player.playing:
            return self.offset
        return self.offset + int(self.player.position * 48000)

    def play(self, start: int = 0):
        buf = self.b if self.use_b else self.a
        self.offset = start
        self.player.play(buf[start:], self.device)

    def switch(self, use_b: bool):
        p = self.pos
        playing = self.player.playing
        self.use_b = use_b
        if playing:
            self.play(min(p, self.length))

    def stop(self):
        self.offset = self.pos if self.player.playing else 0
        self.player.stop()
        self.offset = 0


class MicTestDialog(QDialog):
    MAX_S = 30

    def __init__(self, engine, colors, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.c = colors
        self.setWindowTitle(tr("Test your microphone"))
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 20)
        lay.setSpacing(12)
        lay.addWidget(label("Test your microphone", "H2"))
        lay.addWidget(label(tr("Listen to yourself live, or record a sample and play it back, with and without "
                               "{app}'s effects. Speak normally.", app=APP_NAME), "Muted", wrap=True))
        self.time = label("00:00 / 00:30", "Faint")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        row = QHBoxLayout()
        self.rec = QPushButton("  " + tr("Record"))
        self.rec.setObjectName("Primary")
        self.rec.setIcon(icons.icon("record", "#ffffff", 14))
        self.rec.clicked.connect(self._toggle_record)
        self.play = QPushButton("  " + tr("Play"))
        self.play.setIcon(icons.icon("play", colors["text"], 14))
        self.play.setEnabled(False)
        self.play.clicked.connect(self._toggle_play)
        self.listen = QPushButton("  " + tr("Listen"))
        self.listen.setIcon(icons.icon("speaker", colors["text"], 14))
        self.listen.clicked.connect(self._toggle_listen)
        row.addWidget(self.rec)
        row.addWidget(self.play)
        row.addWidget(self.listen)
        row.addStretch(1)
        row.addWidget(label("Effects", "Muted"))
        self.fx = ToggleSwitch(accent=colors["accent"], track=colors["track"])
        self.fx.setChecked(True)
        self.fx.toggled.connect(self._effects_toggled)
        row.addWidget(self.fx)
        lay.addLayout(row)
        lay.addWidget(self.bar)
        lay.addWidget(self.time)
        self.listen_note = label("", "Faint", wrap=True)
        lay.addWidget(self.listen_note)
        self.active_fx = label("", "Faint", wrap=True)
        lay.addWidget(self.active_fx)
        lay.addWidget(hline())
        bottom = QHBoxLayout()
        self.save = QPushButton(tr("Save recorded audio samples"))
        self.save.setEnabled(False)
        self.save.clicked.connect(self._save)
        bottom.addWidget(self.save)
        bottom.addStretch(1)
        close = QPushButton(tr("Close"))
        close.clicked.connect(self.close)
        bottom.addWidget(close)
        lay.addLayout(bottom)
        self.ab = None
        self.raw = self.proc = None
        from ..audio.engine import LiveMonitor, Recorder
        self.recorder = Recorder(self.MAX_S)
        self.monitor = LiveMonitor()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(50)
        route = engine.mic_route
        if route is None or not route.running:
            self.rec.setEnabled(False)
            self.listen.setEnabled(False)
            self.active_fx.setText(tr("Unable to load microphone for testing audio."))
        else:
            route.taps.append(self.recorder.tap)
            route.taps.append(self.monitor.tap)
            ids = route.chain.active_ids
            self.active_fx.setText(tr("Active effects: {effects}", effects=(
                ", ".join(tr(catalog.BY_ID[i].label) for i in ids) if ids
                else tr("none — turn on a microphone effect"))))

    def _effects_toggled(self, on: bool) -> None:
        self.monitor.use_processed = on
        if self.ab:
            self.ab.switch(on)

    def _toggle_listen(self):
        """Hear the microphone live, with or without effects (the Effects switch)."""
        if self.monitor.active:
            self.monitor.stop()
        else:
            if self.ab:
                self.ab.stop()                       # one thing at a time on the speakers
            self.monitor.use_processed = self.fx.isChecked()
            try:
                self.monitor.start(_speaker_device(self.engine))
            except Exception as e:  # noqa: BLE001
                self.active_fx.setText(tr("Playback failed: {error}", error=e))
        on = self.monitor.active
        self.listen.setText("  " + (tr("Stop listening") if on else tr("Listen")))
        self.listen.setIcon(icons.icon("stop" if on else "speaker", self.c["text"], 14))
        self.listen_note.setText(tr("Listening live. Wear headphones: through speakers the microphone hears "
                                    "itself and feeds back.") if on else "")

    def _toggle_record(self):
        if self.recorder.active:
            self._stop_record()
        else:
            if self.ab:
                self.ab.stop()
            self.recorder.start()
            self.rec.setText("  " + tr("Stop recording"))
            self.rec.setIcon(icons.icon("stop", "#ffffff", 14))
            self.play.setEnabled(False)

    def _stop_record(self):
        self.raw, self.proc = self.recorder.stop()
        self.rec.setText("  " + tr("Record again"))
        self.rec.setIcon(icons.icon("record", "#ffffff", 14))
        lat = self.engine.mic_route.chain.latency if self.engine.mic_route else 0
        proc = np.concatenate([self.proc[lat:], np.zeros(lat, np.float32)]) if lat < len(self.proc) else self.proc
        self.proc = proc
        self.ab = _ABPlayer(_speaker_device(self.engine))
        self.ab.set(self.raw, self.proc)
        self.ab.use_b = self.fx.isChecked()
        self.play.setEnabled(len(self.raw) > 0)
        self.save.setEnabled(len(self.raw) > 0)

    def _toggle_play(self):
        if self.ab is None:
            return
        if self.ab.player.playing:
            self.ab.stop()
        else:
            if self.monitor.active:
                self._toggle_listen()                # stop listening before playing back
            try:
                self.ab.play(0)
            except Exception as e:  # noqa: BLE001
                self.active_fx.setText(tr("Playback failed: {error}", error=e))

    def _tick(self):
        if self.recorder.active:
            s = self.recorder.seconds
            self.bar.setValue(int(1000 * s / self.MAX_S))
            self.time.setText(f"00:{int(s):02d} / 00:{self.MAX_S:02d}")
            return
        if self.recorder.n and self.raw is None:
            self._stop_record()
        if self.ab and self.ab.length:
            p = self.ab.pos
            self.bar.setValue(int(1000 * p / self.ab.length))
            self.time.setText(f"00:{int(p / 48000):02d} / 00:{int(self.ab.length / 48000):02d}")
            playing = self.ab.player.playing
            self.play.setText("  " + (tr("Stop") if playing else tr("Play")))
            self.play.setIcon(icons.icon("stop" if playing else "play", self.c["text"], 14))

    def _save(self):
        import soundfile as sf
        folder = QFileDialog.getExistingDirectory(self, tr("Save recorded audio samples"),
                                                  str(self.engine.recordings_path()))
        if not folder:
            return
        stamp = time.strftime("%Y-%m-%d_%H_%M_%S")
        sf.write(os.path.join(folder, f"mic_test_{stamp}_original.wav"), self.raw, 48000)
        sf.write(os.path.join(folder, f"mic_test_{stamp}_processed.wav"), self.proc, 48000)
        self.engine.notify(tr("Saved audio samples to {folder}", folder=folder), "info")

    def _release(self) -> None:
        """Stop listening and recording and let go of the microphone, however the dialog ends: Esc
        and the dialog's own buttons end it through done() without a close event."""
        self.monitor.stop()
        if self.engine.mic_route:
            for tap in (self.recorder.tap, self.monitor.tap):
                if tap in self.engine.mic_route.taps:
                    self.engine.mic_route.taps.remove(tap)
        if self.ab:
            self.ab.stop()

    def done(self, r):  # noqa: D401
        self._release()
        super().done(r)

    def closeEvent(self, e):  # noqa: N802
        self._release()
        super().closeEvent(e)


class SpeakerTestDialog(QDialog):
    ready = Signal()

    def __init__(self, engine, colors, parent=None):
        super().__init__(parent)
        from ..audio.samples import SCENES
        self.engine = engine
        self.c = colors
        self.setWindowTitle(tr("Test your speakers"))
        self.setMinimumWidth(460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 20)
        lay.setSpacing(12)
        lay.addWidget(label("Test your speakers", "H2"))
        lay.addWidget(label(tr("Play samples to hear how {app} improves audio quality of what you hear.",
                               app=APP_NAME), "Muted", wrap=True))
        row = QHBoxLayout()
        self.scene = QComboBox()
        self.scenes = list(SCENES)
        self.scene.addItems([tr(x) for x in SCENES])
        self.scene.currentIndexChanged.connect(self._prepare)
        row.addWidget(self.scene, 1)
        self.play = QPushButton("  " + tr("Play"))
        self.play.setObjectName("Primary")
        self.play.setIcon(icons.icon("play", "#ffffff", 14))
        self.play.clicked.connect(self._toggle)
        row.addWidget(self.play)
        lay.addLayout(row)
        r2 = QHBoxLayout()
        r2.addWidget(label("Effects", "Muted"))
        r2.addStretch(1)
        self.fx = ToggleSwitch(accent=colors["accent"], track=colors["track"])
        self.fx.setChecked(True)
        self.fx.toggled.connect(lambda on: self.ab.switch(on))
        r2.addWidget(self.fx)
        lay.addLayout(r2)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar)
        self.info = label("", "Faint", wrap=True)
        lay.addWidget(self.info)
        close = QPushButton(tr("Close"))
        close.clicked.connect(self.close)
        lay.addWidget(close, 0, Qt.AlignRight)
        self.ab = _ABPlayer(_speaker_device(engine))
        self.ready.connect(self._ready)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(50)
        self._prepare()

    def _prepare(self):
        from ..audio.effects import process_offline
        from ..audio.samples import make_scene
        self.ab.stop()
        self.play.setEnabled(False)
        name = self.scenes[max(0, self.scene.currentIndex())]
        enabled = self.engine.state.enabled_effects(catalog.SPEAKER)
        if not enabled:
            enabled = {"speaker_noise_removal": {"strength": 1.0}, "speaker_echo_removal": {"strength": 0.8}}
            note = tr("No speaker effect is on, previewing with Noise removal + Room echo removal.")
        else:
            note = tr("Previewing with: {effects}", effects=", ".join(tr(catalog.BY_ID[e].label) for e in enabled))
        self.info.setText(tr("Preparing sample…"))

        def work():
            raw = make_scene(name)
            proc = process_offline(raw, enabled, catalog.SPEAKER)
            self.ab.set(raw, proc)
            self._note = note
            self.ready.emit()
        threading.Thread(target=work, daemon=True).start()

    def _ready(self):
        self.info.setText(self._note)
        self.play.setEnabled(True)

    def _toggle(self):
        if self.ab.player.playing:
            self.ab.stop()
        else:
            self.ab.use_b = self.fx.isChecked()
            try:
                self.ab.play(0)
            except Exception as e:  # noqa: BLE001
                self.info.setText(tr("Playback failed: {error}", error=e))

    def _tick(self):
        if self.ab.length:
            self.bar.setValue(int(1000 * self.ab.pos / self.ab.length))
        playing = self.ab.player.playing
        self.play.setText("  " + (tr("Stop") if playing else tr("Play")))
        self.play.setIcon(icons.icon("stop" if playing else "play", "#ffffff", 14))

    def closeEvent(self, e):  # noqa: N802
        self.ab.stop()
        super().closeEvent(e)


class WalkthroughDialog(QDialog):
    def __init__(self, engine, colors, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.setWindowTitle(tr("Welcome to {app}", app=APP_NAME))
        self.setMinimumSize(560, 380)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 24, 26, 20)
        self.stack = QStackedWidget()
        win = sys.platform == "win32"
        pages = [
            ("Welcome", tr("{app} brings NVIDIA Broadcast's effects to your camera, microphone and speakers: "
                           "noise and echo removal, virtual backgrounds, eye contact, auto frame and more. It runs "
                           "NVIDIA's own effect models (on AMD Radeon GPUs through its built-in compatibility "
                           "layer, experimental), or open models, as chosen in the setup. Each effect shows which "
                           "engine runs it.", app=APP_NAME)),
            ("1. Pick your devices", "Open the Camera, Microphone and Speakers tabs on the Live page and choose "
                                     "your real devices. Turn on the effects you like and adjust their strength."),
            ("2. Use it in your apps",
             tr("In Discord, Zoom, Teams, OBS or your browser, select:\n\n"
                "  • Camera: {camera} (or OBS Virtual Camera)\n"
                "  • Microphone: CABLE Output (VB-Audio Virtual Cable)\n"
                "  • Speakers: CABLE-B Input / Voicemeeter Input (for speaker effects)\n\n"
                "Virtual camera: installed with the app, or install OBS Studio once.\n"
                "Virtual microphone: install VB-Audio Virtual Cable (free).", camera=VIRTUAL_CAMERA_NAME)
             if win else
             tr("In your apps select:\n\n  • Camera: Camera ({app}) — load v4l2loopback once:\n"
                "      sudo modprobe v4l2loopback devices=1 card_label=\"Camera ({app})\" exclusive_caps=1\n"
                "  • Microphone: Microphone-({app})\n  • Speakers: Speakers-({app})\n\n"
                "The audio devices are created automatically through PipeWire/PulseAudio.", app=APP_NAME)),
            ("3. AI agents & files", "Process recordings on the Files page. AI agents (Claude, Copilot, …) can "
                                     "control effects through the built-in MCP server — see Settings › AI Agent "
                                     "resources."),
        ]
        for title, text in pages:
            w = QWidget()
            wl = QVBoxLayout(w)
            wl.setContentsMargins(0, 0, 0, 0)
            ic = QLabel()
            ic.setPixmap(icons.logo_pixmap(48))
            wl.addWidget(ic)
            wl.addWidget(label(title, "H1"))
            body = label(text, "Muted", wrap=True)
            body.setTextInteractionFlags(Qt.TextSelectableByMouse)
            wl.addWidget(body)
            wl.addStretch(1)
            self.stack.addWidget(w)
        lay.addWidget(self.stack, 1)
        row = QHBoxLayout()
        self.dots = label("", "Faint")
        row.addWidget(self.dots)
        row.addStretch(1)
        self.back = QPushButton(tr("Back"))
        self.back.clicked.connect(lambda: self._go(-1))
        self.next = QPushButton(tr("Next"))
        self.next.setObjectName("Primary")
        self.next.clicked.connect(lambda: self._go(1))
        row.addWidget(self.back)
        row.addWidget(self.next)
        lay.addLayout(row)
        self._go(0)

    def _go(self, d: int):
        i = self.stack.currentIndex() + d
        if i >= self.stack.count():
            self.engine.state.update_settings(show_walkthrough=False)
            self.accept()
            return
        i = max(0, i)
        self.stack.setCurrentIndex(i)
        self.back.setEnabled(i > 0)
        self.next.setText(tr("Get started") if i == self.stack.count() - 1 else tr("Next"))
        self.dots.setText("  ".join("●" if k == i else "○" for k in range(self.stack.count())))


class ModelsDialog(QDialog):
    progress = Signal(str, int, int)
    finished_one = Signal(str, bool)

    def __init__(self, colors, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("AI models"))
        self.setMinimumWidth(620)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 20)
        lay.setSpacing(10)
        lay.addWidget(label("AI models", "H2"))
        lay.addWidget(label("Open-licensed models are downloaded once from their original publishers and "
                            "verified by SHA-256.", "Muted", wrap=True))
        self.rows = {}
        for st in models.status():
            spec = models.MODELS[st.key]
            row = QHBoxLayout()
            col = QVBoxLayout()
            col.addWidget(label(spec.purpose, "H3"))
            col.addWidget(label(f"{spec.filename} · {spec.size / 1e6:.1f} MB · {spec.license}", "Faint", wrap=True))
            row.addLayout(col, 1)
            bar = QProgressBar()
            bar.setFixedWidth(120)
            bar.setRange(0, 100)
            bar.setValue(100 if st.available else 0)
            stat = label(tr("Ready") if st.available else (tr("Optional") if spec.optional else tr("Not downloaded")),
                         "Faint")
            stat.setFixedWidth(100)
            row.addWidget(bar)
            row.addWidget(stat)
            if spec.optional and not st.available:
                # optional models are never fetched by "Download all": only on this explicit request
                get = QPushButton(tr("Download"))
                get.clicked.connect(lambda _=False, k=st.key, b=get: self._download_one(k, b))
                row.addWidget(get)
            lay.addLayout(row)
            self.rows[st.key] = (bar, stat)
        btns = QHBoxLayout()
        btns.addStretch(1)
        self.dl = QPushButton(tr("Download all"))
        self.dl.setObjectName("Primary")
        self.dl.clicked.connect(self._download)
        close = QPushButton(tr("Close"))
        close.clicked.connect(self.close)
        btns.addWidget(self.dl)
        btns.addWidget(close)
        lay.addLayout(btns)
        self.progress.connect(self._on_progress)
        self.finished_one.connect(self._on_done)

    def _download(self):
        self.dl.setEnabled(False)

        def work():
            for k in models.DEFAULT_SET:
                p = models.ensure(k, progress=lambda key, d, t: self.progress.emit(key, d, t))
                self.finished_one.emit(k, p is not None)
        threading.Thread(target=work, daemon=True).start()

    def _download_one(self, key, button):
        button.setEnabled(False)

        def work():
            p = models.ensure(key, progress=lambda k, d, t: self.progress.emit(k, d, t))
            self.finished_one.emit(key, p is not None)
        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, key, done, total):
        bar, stat = self.rows[key]
        bar.setValue(int(100 * done / max(total, 1)))
        stat.setText(tr("Downloading…"))

    def _on_done(self, key, ok):
        bar, stat = self.rows[key]
        bar.setValue(100 if ok else 0)
        stat.setText(tr("Ready") if ok else tr("Failed"))
        if all(s.text() in (tr("Ready"), tr("Failed"), tr("Optional")) for _, s in self.rows.values()):
            self.dl.setEnabled(True)
