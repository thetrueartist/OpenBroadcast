"""Settings › Hardware test: runs openbroadcast/validation/runner.py on this GPU and shows the result."""
from __future__ import annotations

import threading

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

    def __init__(self, engine, colors, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.setWindowTitle(tr("Hardware test"))
        self.setMinimumSize(720, 520)
        self.root = runner.runs_dir() / LATEST
        self._cancel = False
        self._thread = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 16)
        lay.addWidget(label("Hardware test", "H1"))
        lay.addWidget(label(tr("Runs NVIDIA's engine on this GPU: the GPU and CUDA driver as NVIDIA's runtimes see "
                               "them, the translator's test kernels, each installed NVIDIA model, and the app's own "
                               "audio and video pipelines in NVIDIA only mode. It measures latency, GPU load and "
                               "memory, and writes a report. Close other GPU-heavy programs first. An interrupted "
                               "run continues where it stopped."), "Muted", wrap=True))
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
        self.share.clicked.connect(self._export)
        for b in (self.start, self.again, self.report, self.share):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.line.connect(self.out.appendPlainText)
        self.finished_run.connect(self._done)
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

        def work():
            # the app's own worker stays up; the test starts its own, so a crash here leaves the app running
            try:
                runner.Run(self.root, settings, log=self.line.emit).run(cancelled=lambda: self._cancel)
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
        z = runner.export(self.root)
        self.out.appendPlainText(tr("Exported (home folder, user and computer names removed): {path}", path=str(z)))
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(z.parent)))

    def reject(self) -> None:
        self._cancel = True                 # stops after the current stage; the run resumes next time
        super().reject()
