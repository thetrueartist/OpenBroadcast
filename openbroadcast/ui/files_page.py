"""Files page: batch-apply effects to recordings."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QProgressBar, QPushButton, QScrollArea, QToolButton, QVBoxLayout, QWidget)

from ..core import backgrounds, catalog
from ..files.processor import SUPPORTED_EXT, FileError, FileProcessor
from ..i18n import tr
from . import icons
from .widgets import BackgroundPicker, EffectCard, hline, label

STATUS_TEXT = {"queued": "Queued", "in_progress": "Processing", "completed": "Completed", "failed": "Failed",
               "cancelled": "Cancelled"}


def open_path(path: str) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(path))


def reveal(path: str) -> None:
    if sys.platform == "win32" and os.path.exists(path):
        subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
    else:
        open_path(str(Path(path).parent))


class JobRow(QFrame):
    def __init__(self, page, job: dict, colors: dict):
        super().__init__()
        self.page = page
        self.c = colors
        self.job_id = job["id"]
        self.setObjectName("Card")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 10, 10)
        lay.setSpacing(12)
        self.icon = QLabel()
        self.icon.setPixmap(icons.pixmap("camera" if job["mediaKind"] == "video" else "wave", colors["text2"], 24))
        lay.addWidget(self.icon)
        col = QVBoxLayout()
        col.setSpacing(4)
        self.name = label(os.path.basename(job["sourcePath"]), "H3")
        col.addWidget(self.name)
        fx = ", ".join(tr(catalog.BY_ID[e].label) for e in job["effects"])
        skipped = job.get("skippedEffects") or []
        if skipped:
            fx += "   (" + tr("skipped") + ": " + ", ".join(tr(catalog.BY_ID[e].label) for e in skipped) + ")"
        self.fx = label(fx, "Faint", wrap=True)
        col.addWidget(self.fx)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        col.addWidget(self.bar)
        self.status = label("", "Faint")
        col.addWidget(self.status)
        lay.addLayout(col, 1)
        self.btns = QHBoxLayout()
        self.b_open = self._btn("play", "Open output", lambda: open_path(self.page.fp.get(self.job_id).outputPath))
        self.b_folder = self._btn("folder", "Show in folder", lambda: reveal(self.page.fp.get(self.job_id).outputPath))
        self.b_cancel = self._btn("close", "Cancel", lambda: self.page.fp.cancel([self.job_id]))
        self.b_retry = self._btn("retry", "Retry", lambda: self.page.fp.retry([self.job_id]))
        self.b_remove = self._btn("trash", "Remove from list", lambda: self.page.remove_job(self.job_id))
        lay.addLayout(self.btns)
        self.update_job(job)

    def _btn(self, ic, tip, fn):
        b = QToolButton()
        b.setIcon(icons.icon(ic, self.c["text2"], 16))
        b.setIconSize(QSize(16, 16))
        b.setToolTip(tr(tip))
        b.setAutoRaise(True)
        b.clicked.connect(fn)
        self.btns.addWidget(b)
        return b

    def update_job(self, job: dict):
        st = job["status"]
        self.bar.setValue(int(job.get("progress", 0) * 1000))
        txt = tr(STATUS_TEXT.get(st, st))
        if st == "in_progress":
            txt += f" · {job.get('progress', 0) * 100:.0f}%"
        if st == "completed":
            txt += f" · {os.path.basename(job['outputPath'])}"
        if job.get("errorMessage"):
            txt += f" · {job['errorMessage'][:120]}"
        self.status.setText(txt)
        done = st == "completed"
        self.b_open.setVisible(done)
        self.b_folder.setVisible(done)
        self.b_cancel.setVisible(st in ("queued", "in_progress"))
        self.b_retry.setVisible(st in ("failed", "cancelled"))
        self.b_remove.setVisible(st != "in_progress")
        self.bar.setVisible(st in ("queued", "in_progress"))


class FilesPage(QWidget):
    def _update_engine_note(self) -> None:
        st = self.engine.state
        from ..core import modes
        m = modes.mode(st.settings())
        if m == modes.NVIDIA_ONLY:
            self.engine_note.setText(tr("NVIDIA only mode: files would be processed with OpenBroadcast's own models, "
                                        "so file processing does not run in this mode."))
            self.engine_note.setObjectName("EngineFailed")
        else:
            self.engine_note.setText(tr("Files are processed with OpenBroadcast's own models. NVIDIA's engine, "
                                        "chosen in Settings, applies to live effects only."))
            self.engine_note.setObjectName("EngineFallback")
        self.engine_note.style().unpolish(self.engine_note)
        self.engine_note.style().polish(self.engine_note)
        self.engine_note.setVisible(modes.wants_nvidia(m))

    def showEvent(self, e):  # noqa: N802
        self._update_engine_note()
        super().showEvent(e)

    def __init__(self, engine, bridge, colors: dict):
        super().__init__()
        self.setObjectName("Page")
        self.engine = engine
        self.c = colors
        if engine.files is None:
            engine._start_files()
        self.fp: FileProcessor = engine.files
        self.inputs: list[str] = []
        self.rows: dict[str, tuple[QListWidgetItem, JobRow]] = {}
        saved = engine.state.setting("file_effects", {}) or {}
        self.fx_state = {}
        for e in catalog.EFFECTS:
            if e.file_supported:
                v = {"enabled": False, **e.defaults()}
                v.update(saved.get(e.id, {}))
                self.fx_state[e.id] = v
        self.setAcceptDrops(True)

        root = QHBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(18)
        # --------------------------------------------------------- left
        left = QVBoxLayout()
        left.setSpacing(10)
        left.addWidget(label("Files", "H1"))
        left.addWidget(label(tr("Apply effects to recordings. Supported: {formats}",
                                formats=", ".join(sorted(SUPPORTED_EXT))), "Muted", wrap=True))
        # file processing always uses OpenBroadcast's models; say so when NVIDIA's are chosen for live
        self.engine_note = label(tr("Files are processed with OpenBroadcast's own models. NVIDIA's engine, "
                                    "chosen in Settings, applies to live effects only."), "EngineFallback", wrap=True)
        left.addWidget(self.engine_note)
        self._update_engine_note()
        drop = QFrame()
        drop.setObjectName("Card")
        drop.setMinimumHeight(120)
        dl = QVBoxLayout(drop)
        dl.setAlignment(Qt.AlignCenter)
        ic = QLabel()
        ic.setPixmap(icons.pixmap("files", colors["text2"], 30))
        ic.setAlignment(Qt.AlignCenter)
        dl.addWidget(ic)
        dl.addWidget(label("Drop media to import", "H3"), 0, Qt.AlignCenter)
        br = QHBoxLayout()
        br.setAlignment(Qt.AlignCenter)
        b1 = QPushButton(tr("Add files"))
        b1.clicked.connect(self._add_files)
        b2 = QPushButton(tr("Add folder"))
        b2.clicked.connect(self._add_folder)
        br.addWidget(b1)
        br.addWidget(b2)
        dl.addLayout(br)
        left.addWidget(drop)
        self.input_list = QListWidget()
        self.input_list.setMaximumHeight(110)
        left.addWidget(self.input_list)
        self.clear_in = QPushButton(tr("Clear input files"))
        self.clear_in.setObjectName("Ghost")
        self.clear_in.clicked.connect(self._clear_inputs)
        left.addWidget(self.clear_in, 0, Qt.AlignLeft)
        self.input_list.hide()
        self.clear_in.hide()
        # effects
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(0, 0, 6, 0)
        bl.setSpacing(8)
        bl.addWidget(label("Video effects", "H2"))
        self.cards = {}
        for e in catalog.EFFECTS:
            if not e.file_supported:
                continue
            if e.media == "audio" and "audio_header" not in self.cards:
                bl.addWidget(label("Audio effects", "H2"))
                self.cards["audio_header"] = None
            builders = {}
            if e.id == "background_replace":
                builders["imagePath"] = self._bg_builder
            if e.id == "video_super_resolution":
                builders["outputWidth"] = lambda card, p: None
            card = EffectCard(e, self.fx_state[e.id], colors, extra_builders=builders)
            card.toggled.connect(self._fx_toggled)
            card.paramsChanged.connect(self._fx_params)
            bl.addWidget(card)
            self.cards[e.id] = card
        bl.addStretch(1)
        scroll.setWidget(body)
        left.addWidget(scroll, 1)
        out_row = QHBoxLayout()
        out_row.addWidget(label("Output folder", "Muted"))
        self.out_label = label("", "Faint")
        self._set_out_label(str(FileProcessor.output_folder(engine)))
        out_row.addWidget(self.out_label, 1)
        ch = QPushButton(tr("Choose…"))
        ch.clicked.connect(self._choose_out)
        out_row.addWidget(ch)
        left.addLayout(out_row)
        self.process_btn = QPushButton(tr("Process"))
        self.process_btn.setObjectName("Primary")
        self.process_btn.clicked.connect(self._process)
        left.addWidget(self.process_btn)
        self.msg = label("", "Faint", wrap=True)
        left.addWidget(self.msg)
        lw = QWidget()
        lw.setLayout(left)
        lw.setFixedWidth(430)
        root.addWidget(lw)
        # -------------------------------------------------------- right
        panel = QFrame()
        panel.setObjectName("Panel")
        rl = QVBoxLayout(panel)
        rl.setContentsMargins(16, 14, 16, 14)
        head = QHBoxLayout()
        head.addWidget(label("Output files", "H2"))
        head.addStretch(1)
        self.pause_btn = QPushButton(tr("Pause queue"))
        self.pause_btn.clicked.connect(self._pause_toggle)
        head.addWidget(self.pause_btn)
        clr = QPushButton(tr("Clear finished"))
        clr.clicked.connect(self._clear_finished)
        head.addWidget(clr)
        rl.addLayout(head)
        rl.addWidget(hline())
        self.jobs_list = QListWidget()
        self.jobs_list.setSpacing(4)
        rl.addWidget(self.jobs_list, 1)
        self.empty = label("Processed files will appear here.", "Faint")
        self.empty.setAlignment(Qt.AlignCenter)
        rl.addWidget(self.empty)
        root.addWidget(panel, 1)
        bridge.event.connect(self._on_event)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(400)
        self._refresh()

    # ------------------------------------------------------------- inputs
    def _bg_builder(self, card, p):
        paths = backgrounds.builtin_paths() + self.engine.state.setting("background_images", [])
        picker = BackgroundPicker(paths, card.values.get("imagePath", ""), self.c)
        picker.picked.connect(lambda path: self._fx_params("background_replace", {"imagePath": path}))
        picker.added.connect(lambda path: picker.set_paths(paths + [path]))
        return picker

    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):  # noqa: N802
        for u in e.mimeData().urls():
            self._add_path(u.toLocalFile())

    def _add_path(self, path: str):
        p = Path(path)
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if f.suffix.lower() in SUPPORTED_EXT:
                    self._add_path(str(f))
            return
        if p.suffix.lower() not in SUPPORTED_EXT:
            self.msg.setText(tr("Unsupported file extension {ext}", ext=p.suffix))
            return
        if str(p) in self.inputs:
            self.msg.setText(tr("The file has already been added."))
            return
        self.inputs.append(str(p))
        self.input_list.addItem(p.name)
        self._inputs_visible()

    def _add_files(self):
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXT))
        files, _ = QFileDialog.getOpenFileNames(self, tr("Select media files"), "", tr("Media") + f" ({exts})")
        for f in files:
            self._add_path(f)

    def _add_folder(self):
        d = QFileDialog.getExistingDirectory(self, tr("Select a folder"))
        if d:
            self._add_path(d)

    def _clear_inputs(self):
        self.inputs.clear()
        self.input_list.clear()
        self._inputs_visible()

    def _inputs_visible(self):
        has = bool(self.inputs)
        self.input_list.setVisible(has)
        self.clear_in.setVisible(has)
        self.input_list.setFixedHeight(min(110, 8 + 26 * len(self.inputs)))

    def _set_out_label(self, path: str):
        fm = self.out_label.fontMetrics()
        self.out_label.setToolTip(path)
        self.out_label.setText(fm.elidedText(path, Qt.ElideMiddle, 230))

    def _choose_out(self):
        d = QFileDialog.getExistingDirectory(self, tr("Select output folder"), self.out_label.toolTip())
        if d:
            self.engine.state.update_settings(output_folder=d)
            self._set_out_label(d)

    # ------------------------------------------------------------ effects
    def _save_fx(self):
        self.engine.state.update_settings(file_effects=self.fx_state)

    def _fx_toggled(self, eid, on):
        self.fx_state[eid]["enabled"] = on
        if on:
            for c in catalog.conflicts_of(eid):
                if c in self.fx_state and self.fx_state[c]["enabled"]:
                    self.fx_state[c]["enabled"] = False
                    self.cards[c].set_values(self.fx_state[c])
        self._save_fx()

    def _fx_params(self, eid, params):
        self.fx_state[eid].update(params)
        self._save_fx()

    def _process(self):
        effects = [{"effectId": e, "params": {k: v for k, v in s.items() if k != "enabled"}}
                   for e, s in self.fx_state.items() if s.get("enabled")]
        if not self.inputs:
            self.msg.setText(tr("Add one or more files first."))
            return
        if not effects:
            self.msg.setText(tr("Select audio and video effects for these files."))
            return
        batch = None
        errors = []
        for path in list(self.inputs):
            try:
                job = self.fp.submit(path, effects, batch, str(FileProcessor.output_folder(self.engine)))
                batch = job.batchId
                self.inputs.remove(path)
            except FileError as e:
                errors.append(f"{os.path.basename(path)}: {e}")
        self.input_list.clear()
        for p in self.inputs:
            self.input_list.addItem(os.path.basename(p))
        self._inputs_visible()
        self.msg.setText("\n".join(errors) if errors else tr("Added to the processing queue."))
        self._refresh()

    # --------------------------------------------------------------- jobs
    def remove_job(self, job_id: str):
        self.fp.remove([job_id])
        if job_id in self.rows:
            item, _ = self.rows.pop(job_id)
            self.jobs_list.takeItem(self.jobs_list.row(item))

    def _clear_finished(self):
        ids = [j.id for j in self.fp.jobs.values() if j.status in ("completed", "cancelled", "failed")]
        for i in ids:
            self.remove_job(i)

    def _pause_toggle(self):
        if self.fp.paused:
            self.fp.resume()
        else:
            self.fp.pause()
        self._refresh()

    def _refresh(self):
        jobs, _ = self.fp.list(limit=500)
        for j in reversed(jobs):
            d = j.public()
            if j.id in self.rows:
                self.rows[j.id][1].update_job(d)
            else:
                row = JobRow(self, d, self.c)
                item = QListWidgetItem()
                item.setSizeHint(row.sizeHint())
                self.jobs_list.insertItem(0, item)
                self.jobs_list.setItemWidget(item, row)
                self.rows[j.id] = (item, row)
        self.empty.setVisible(not self.rows)
        self.pause_btn.setText(tr("Resume queue") if self.fp.paused else tr("Pause queue"))

    def _on_event(self, topic, payload):
        if topic.startswith("files:"):
            self._refresh()
