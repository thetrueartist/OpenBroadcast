"""Settings › Hardware test: runs openbroadcast/validation/runner.py on this GPU and shows the result."""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout

from ..i18n import tr
from ..validation import runner
from .widgets import label

LATEST = "latest"


class ValidationDialog(QDialog):
    line = Signal(str)
    finished_run = Signal()
    exported = Signal(str)

    def __init__(self, engine, colors, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.setWindowTitle(tr("Hardware test"))
        self.setMinimumSize(720, 520)
        self.root = runner.runs_dir() / LATEST
        self._cancel = False
        self._thread = None
        self._exporting = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 16)
        lay.addWidget(label("Hardware test", "H1"))
        lay.addWidget(label(tr("Runs NVIDIA's engine on this GPU: the GPU and CUDA driver as NVIDIA's runtimes see "
                               "them, the translator's test kernels, each installed NVIDIA model, and the app's own "
                               "audio and video pipelines in NVIDIA only mode. It measures latency, GPU load and "
                               "memory, and writes a report. Close other GPU-heavy programs first. An interrupted "
                               "run continues where it stopped. Every effect is paused while it runs (the "
                               "camera and the microphone pass through unchanged), so that it measures this "
                               "GPU with nothing else on it."), "Muted", wrap=True))
        self.trace = QCheckBox(tr("Record every CUDA call NVIDIA's runtimes make (ZLUDA trace): slower, for "
                                  "finding out why something fails. The export includes a summary of it, "
                                  "without NVIDIA's code."))
        self.trace.setToolTip(tr("Only on an AMD GPU. The trace itself stays on this computer."))
        lay.addWidget(self.trace)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        lay.addWidget(self.out, 1)
        row = QHBoxLayout()
        self.start = QPushButton(tr("Start"))
        self.start.setObjectName("Primary")
        self.start.clicked.connect(lambda: self._run(fresh=False))
        self.again = QPushButton(tr("Run everything again"))
        self.again.clicked.connect(lambda: self._run(fresh=True))
        self.report = QPushButton(tr("Open report"))
        self.report.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.root / "report.md"))))
        self.share = QPushButton(tr("Export for sharing"))
        self.share.setToolTip(tr("A zip of the report, the logs and the test's own pictures, and of what Windows "
                                 "recorded in the last week about the computer stopping, the display driver being "
                                 "reset and this application crashing. Your home folder, user name and computer "
                                 "name are removed."))
        self.share.clicked.connect(self._export)
        # the export is not opened in a window by itself: what happens after the last file is
        # written is then only what the user asked for
        self.show_export = QPushButton(tr("Show the export"))
        self.show_export.setEnabled(False)
        self.show_export.clicked.connect(self._show_export)
        for b in (self.start, self.again, self.report, self.share, self.show_export):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.line.connect(self.out.appendPlainText)
        self.finished_run.connect(self._done)
        self.exported.connect(self._exported)
        self._refresh()

    def _refresh(self) -> None:
        st = runner.Run(self.root, self.engine.state.settings(), log=lambda m: None).state
        done = st.get("stages", {})
        self.start.setText(tr("Continue") if done and len(done) < len(runner.STAGES) else tr("Start"))
        have = (self.root / "report.md").is_file()
        self.report.setEnabled(have)
        self.share.setEnabled(have)
        for name in runner.STAGES[:-1]:
            r = done.get(name)
            if r:
                self.out.appendPlainText(f"{name}: {runner.STATUS_TEXT.get(r['status'], r['status'])} - "
                                         f"{r.get('summary', '')}")

    def _run(self, fresh: bool) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._cancel = False
        for b in (self.start, self.again):
            b.setEnabled(False)
        import shutil
        if fresh and self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
        settings = self.engine.state.settings()
        # a trace belongs to the run that recorded it: an earlier one is removed (it can be large)
        shutil.rmtree(runner.trace_dir(), ignore_errors=True)
        if self.trace.isChecked():
            settings["zluda_trace"] = str(runner.trace_dir())

        # The application's effects are paused for the test and go on after it, NVIDIA's workers
        # ended and started again: their effects took 40% of the GPU during 1.1.22's test, and
        # OpenBroadcast's own models, standing in for them, 13% during 1.1.24's. The test's workers
        # are its own, so a crash in one leaves the application running.
        pause = getattr(self.engine, "pause_effects", None)
        if pause is not None:
            pause(tr("paused while the hardware test runs"))

        def work():
            try:
                runner.Run(self.root, settings, log=self.line.emit).run(cancelled=lambda: self._cancel)
            except Exception as e:  # noqa: BLE001
                self.line.emit(f"error: {type(e).__name__}: {e}")
            finally:
                resume = getattr(self.engine, "resume_effects", None)
                if resume is not None:
                    try:
                        resume()
                    except Exception as e:  # noqa: BLE001
                        self.line.emit(f"error: {type(e).__name__}: {e}")
            self.finished_run.emit()
        self._thread = threading.Thread(target=work, name="hardware-test", daemon=True)
        self._thread.start()

    def _done(self) -> None:
        for b in (self.start, self.again):
            b.setEnabled(True)
        self.out.appendPlainText(tr("Report: {path}", path=str(self.root / "report.md")))
        have = (self.root / "report.md").is_file()
        self.report.setEnabled(have)
        self.share.setEnabled(have)

    def _export(self) -> None:
        """Not in the interface's thread: the logs are tens of megabytes, and the window stood still
        while they were read."""
        if self._exporting:
            return
        self._exporting = True
        self.share.setEnabled(False)

        def work():
            path = ""
            try:
                path = str(runner.export(self.root, progress=lambda what: self.line.emit(
                    tr("Exporting: {what}", what=what))))
            except Exception as e:  # noqa: BLE001
                self.line.emit(f"error: {type(e).__name__}: {e}")
            self.exported.emit(path)
        threading.Thread(target=work, name="hardware-test-export", daemon=True).start()

    def _exported(self, path: str) -> None:
        self._exporting = False
        self.share.setEnabled((self.root / "report.md").is_file())
        if path:
            self._export_path = path
            self.out.appendPlainText(tr("Exported (home folder, user and computer names removed): {path}", path=path))
            self.show_export.setEnabled(True)

    def _show_export(self) -> None:
        path = getattr(self, "_export_path", "")
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))

    def reject(self) -> None:
        self._cancel = True                 # stops after the current stage; the run resumes next time
        super().reject()
