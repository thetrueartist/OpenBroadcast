"""The first-launch setup: one guided pass that prepares NVIDIA's engine on this computer.

1. This computer: GPU, driver, the bundled compatibility layer, what is already installed.
2. Engine mode: NVIDIA preferred (recommended, experimental), NVIDIA only (strict), open models.
3. Components: the permitted download (AMD's HIP runtime) with progress, and NVIDIA's runtimes and
   nvdisasm where they are already on this computer, with what their licences allow.
4. Check: starts the NVIDIA worker and loads NVIDIA's models, showing what runs.

The mode is saved only when the user finishes or picks it; closing the dialog changes nothing.
"""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QDialog, QFileDialog, QHBoxLayout, QLabel, QProgressBar,
                               QPushButton, QRadioButton, QStackedWidget, QVBoxLayout, QWidget)

from ..branding import APP_NAME
from ..core import modes
from ..i18n import tr
from ..setup import components
from .widgets import hline, label

OK, MISSING = "✔", "✖"


def text(s: str, obj: str = "", wrap: bool = True) -> QLabel:
    """A label for text that is already translated or is data (paths, names): not passed to tr()."""
    lb = QLabel(s)
    if obj:
        lb.setObjectName(obj)
    lb.setWordWrap(wrap)
    return lb


class SetupWizard(QDialog):
    progress = Signal(str, int, int)
    finished_task = Signal(str, str)        # task, error ("" when it succeeded)

    def __init__(self, engine, colors, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.c = colors
        self.setWindowTitle(tr("Set up NVIDIA's engine in {app}", app=APP_NAME))
        self.setMinimumSize(680, 520)
        self._cancel = False
        self._busy = False
        self.report = components.report(engine.state.settings())
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 22, 26, 18)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)
        self.stack.addWidget(self._page_system())
        self.stack.addWidget(self._page_mode())
        self.stack.addWidget(self._page_components())
        self.stack.addWidget(self._page_check())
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
        self.progress.connect(self._on_progress)
        self.finished_task.connect(self._on_task_done)
        self._go(0)

    # -- pages -------------------------------------------------------------------------------------
    def _page(self, title: str, intro: str) -> tuple[QWidget, QVBoxLayout]:
        w = QWidget()
        wl = QVBoxLayout(w)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.addWidget(label(title, "H1"))
        if intro:
            wl.addWidget(label(intro, "Muted", wrap=True))
        return w, wl

    def _line(self, wl, ok: bool, msg: str) -> None:
        lb = text(f"{OK if ok else MISSING}  {msg}", "EngineNvidia" if ok else "EngineFallback")
        lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
        wl.addWidget(lb)

    def _page_system(self) -> QWidget:
        r = self.report
        w, wl = self._page(tr("This computer"),
                           tr("{app} runs NVIDIA's own Broadcast effect models. On an AMD GPU it does that through "
                              "its built-in compatibility layer, which is experimental until it has been validated "
                              "on AMD hardware. Open models are the alternative.", app=APP_NAME))
        g = r.gpu or {}
        self._line(wl, r.path != "unsupported",
                   tr("GPU: {name} (driver {driver})", name=g.get("name") or tr("none found"),
                      driver=g.get("driver") or "?"))
        path = {"nvidia": tr("NVIDIA GPU: NVIDIA's runtimes run directly"),
                "amd": tr("AMD GPU: NVIDIA's runtimes run through the bundled ZLUDA and translator (experimental)"),
                "unsupported": tr("No NVIDIA or AMD GPU: only open models can run")}[r.path]
        wl.addWidget(text(path, "Muted"))
        if r.path == "amd":
            self._line(wl, r.zluda and r.translator, tr("Compatibility layer (ZLUDA, translator): bundled")
                       if r.zluda and r.translator else tr("Compatibility layer: missing from this installation"))
            self._line(wl, bool(r.hip), tr("AMD HIP runtime: {where}", where=r.hip or tr("not installed yet")))
        for kind, name in (("afx", "Audio Effects"), ("vfx", "Video Effects"), ("ar", "AR")):
            where = r.runtimes.get(kind)
            self._line(wl, bool(where), tr("NVIDIA {name} runtime: {where}", name=name,
                                           where=where or tr("not found")))
        wl.addWidget(text(tr("Free space: {gb} GB", gb=r.free_gb), "Faint"))
        wl.addStretch(1)
        return w

    def _page_mode(self) -> QWidget:
        w, wl = self._page(tr("Engine mode"), tr("You can change this at any time in Settings."))
        self.mode_group = QButtonGroup(self)
        cur = modes.mode(self.engine.state.settings()) or modes.NVIDIA_PREFERRED
        texts = {
            modes.NVIDIA_PREFERRED: tr("NVIDIA's original model for every effect NVIDIA provides. Effects NVIDIA "
                                       "does not provide, or that cannot run, use open models, and each effect "
                                       "says which engine runs it. Recommended."),
            modes.NVIDIA_ONLY: tr("For testing NVIDIA's engine: never an open model. An effect NVIDIA's runtime "
                                  "cannot run shows the failure and its details instead of processing."),
            modes.OPEN_ONLY: tr("OpenBroadcast's open models only; NVIDIA's runtime is not used."),
        }
        for m in modes.MODES:
            rb = QRadioButton(modes.label(m))
            rb.setProperty("mode", m)
            rb.setChecked(m == cur)
            self.mode_group.addButton(rb)
            wl.addWidget(rb)
            d = label(texts[m], "Faint", wrap=True)
            d.setContentsMargins(26, 0, 0, 8)
            wl.addWidget(d)
        wl.addStretch(1)
        return w

    def _page_components(self) -> QWidget:
        r = self.report
        w, wl = self._page(tr("Components"), "")
        if r.path == "amd":
            wl.addWidget(label(tr("AMD HIP runtime"), "H3"))
            wl.addWidget(label(tr("AMD's GPU runtime and libraries that ZLUDA runs on (TheRock build for RX 9000 "
                                  "and RX 7000, MIT licensed). About 3.2 GB, downloaded from AMD and checked "
                                  "against its pinned SHA-256."), "Faint", wrap=True))
            hr = QHBoxLayout()
            self.hip_status = text(r.hip or tr("Not installed"), "Muted")
            hr.addWidget(self.hip_status, 1)
            self.hip_btn = QPushButton(tr("Download and install"))
            self.hip_btn.setEnabled(not r.hip and bool(components.HIP_GFX120X.sha256))
            self.hip_btn.clicked.connect(self._install_hip)
            hr.addWidget(self.hip_btn)
            wl.addLayout(hr)
            self.bar = QProgressBar()
            self.bar.hide()
            wl.addWidget(self.bar)
            wl.addWidget(hline())
        wl.addWidget(label(tr("NVIDIA's runtimes"), "H3"))
        if r.path == "nvidia":
            note = tr("Install NVIDIA's Audio Effects, Video Effects and AR runtimes with NVIDIA's own installers "
                      "(from NVIDIA's Broadcast SDK download page); {app} finds them where they install.",
                      app=APP_NAME)
        else:
            note = tr("NVIDIA licenses its runtimes for systems with NVIDIA GPUs and does not allow them to be "
                      "redistributed, so {app} neither includes them nor downloads them for an AMD GPU. Running "
                      "them on an AMD GPU is outside NVIDIA's licence; whether you may do so depends on your own "
                      "licence and local law (see docs/licensing.md). If you have them on this computer, choose "
                      "their folders here.", app=APP_NAME)
        wl.addWidget(text(note, "Faint"))
        self.rt_labels = {}
        for kind, name in (("afx", "Audio Effects"), ("vfx", "Video Effects"), ("ar", "AR")):
            hr = QHBoxLayout()
            lb = text(f"NVIDIA {name}: " + (r.runtimes.get(kind) or tr("not found")), "Muted")
            self.rt_labels[kind] = lb
            hr.addWidget(lb, 1)
            b = QPushButton(tr("Choose folder…"))
            b.clicked.connect(lambda _=False, k=kind: self._choose_runtime(k))
            hr.addWidget(b)
            wl.addLayout(hr)
        if r.path == "amd":
            hr = QHBoxLayout()
            self.nvd_label = text(tr("nvdisasm (from a CUDA Toolkit on this computer): {where}",
                                     where=r.nvdisasm or tr("not found")), "Muted")
            hr.addWidget(self.nvd_label, 1)
            b = QPushButton(tr("Choose file…"))
            b.clicked.connect(self._choose_nvdisasm)
            hr.addWidget(b)
            wl.addLayout(hr)
            wl.addWidget(label(tr("The translator uses NVIDIA's nvdisasm to read GPU code that NVIDIA ships only "
                                  "as machine code. It is part of NVIDIA's CUDA Toolkit, which may not be "
                                  "redistributed; without it, those modules cannot be translated."),
                               "Faint", wrap=True))
        wl.addStretch(1)
        return w

    def _page_check(self) -> QWidget:
        w, wl = self._page(tr("Check"), tr("Starts NVIDIA's engine with what is set up and loads its models. "
                                          "The first start on an AMD GPU translates and compiles NVIDIA's GPU "
                                          "code, which can take several minutes; later starts use the cache."))
        self.check_lines = text("", "Muted")
        self.check_lines.setTextInteractionFlags(Qt.TextSelectableByMouse)
        wl.addWidget(self.check_lines)
        wl.addStretch(1)
        return w

    # -- actions -----------------------------------------------------------------------------------
    def _install_hip(self) -> None:
        self._cancel = False
        self._busy = True
        self.hip_btn.setEnabled(False)
        self.bar.show()

        def work():
            try:
                dest = components.install_hip(lambda what, n, t: self.progress.emit(what, n, t),
                                              lambda: self._cancel)
                self.engine.state.update_settings(hip_dir=str(dest))
                self.finished_task.emit("hip", "")
            except components.Cancelled:
                self.finished_task.emit("hip", tr("cancelled; it resumes where it stopped next time"))
            except Exception as e:  # noqa: BLE001
                self.finished_task.emit("hip", f"{type(e).__name__}: {e}")
        threading.Thread(target=work, name="setup-hip", daemon=True).start()

    def _on_progress(self, what: str, n: int, total: int) -> None:
        if total:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * n / total))
            self.hip_status.setText(f"{what}: {n / 1e9:.2f} / {total / 1e9:.2f} GB")
        else:
            self.bar.setRange(0, 0)
            self.hip_status.setText(f"{what}: {n}")

    def _on_task_done(self, task: str, error: str) -> None:
        self._busy = False
        if task == "hip":
            self.bar.hide()
            self.report = components.report(self.engine.state.settings())
            self.hip_status.setText(error or (self.report.hip or ""))
            self.hip_btn.setEnabled(bool(error))

    def _choose_runtime(self, kind: str) -> None:
        from .. import nvidia
        d = QFileDialog.getExistingDirectory(self, tr("Choose the folder"))
        if not d:
            return
        check = {"afx": nvidia.afx_runtime_dir, "vfx": nvidia.vfx_runtime_dir, "ar": nvidia.ar_runtime_dir}[kind]
        if check(d) is None:
            self.rt_labels[kind].setText(tr("That folder has no models folder; choose the runtime's own folder."))
            return
        self.engine.state.update_settings(**{f"nvidia_{kind}_dir": d})
        self.rt_labels[kind].setText(d)

    def _choose_nvdisasm(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, tr("Choose nvdisasm"), "", "nvdisasm (nvdisasm*)")
        if f:
            self.engine.state.update_settings(nvdisasm_path=f)
            self.nvd_label.setText(f)

    def _chosen_mode(self) -> str:
        b = self.mode_group.checkedButton()
        return b.property("mode") if b else modes.NVIDIA_PREFERRED

    def _start_check(self) -> None:
        """Save what was found, apply the mode and watch the worker come up."""
        s = {}
        for kind, path in self.report.runtimes.items():
            if path and not self.engine.state.setting(f"nvidia_{kind}_dir"):
                s[f"nvidia_{kind}_dir"] = path
        if self.report.nvdisasm and not self.engine.state.setting("nvdisasm_path"):
            s["nvdisasm_path"] = self.report.nvdisasm
        s["inference_mode"] = self._chosen_mode()
        self.engine.state.update_settings(**s)
        self._check_started = time.monotonic()
        self._poll_check()

    def _poll_check(self) -> None:
        if self.stack.currentIndex() != 3:
            return
        m = self._chosen_mode()
        if not modes.wants_nvidia(m):
            self.check_lines.setText(tr("Open models only: nothing to check."))
            return
        st = self.engine.nvidia.status()
        dev = st.get("device") or {}
        lines = [tr("NVIDIA engine: {state} ({detail})", state=st["state"], detail=st["detail"])]
        if st.get("via"):
            lines.append(tr("Started: {via}", via=st["via"]))
        if dev.get("name"):
            lines.append(tr("Device seen through CUDA: {name}, {mb} MB, compute capability {cc}",
                            name=dev["name"], mb=dev.get("memory_mb", "?"), cc=dev.get("compute_capability", "?")))
        elif dev.get("error"):
            lines.append(tr("CUDA driver: {error}", error=dev["error"]))
        if st["state"] == "ready":
            lines.append(tr("Ready. Turn on an effect: its card says which engine runs it. Settings › Hardware "
                            "test measures and checks everything on this GPU."))
        self.check_lines.setText("\n".join(lines))
        if st["state"] not in ("ready", "failed"):
            QTimer.singleShot(1000, self._poll_check)

    # -- navigation --------------------------------------------------------------------------------
    def _go(self, d: int) -> None:
        if self._busy and d:
            return
        i = self.stack.currentIndex() + d
        if d > 0 and self.stack.currentIndex() == 1 and self._chosen_mode() == modes.OPEN_ONLY:
            i = 3                                   # nothing to set up for open models
        if d < 0 and self.stack.currentIndex() == 3 and self._chosen_mode() == modes.OPEN_ONLY:
            i = 1
        if i >= self.stack.count():
            self.engine.state.update_settings(setup_completed=True)
            self.accept()
            return
        i = max(0, i)
        self.stack.setCurrentIndex(i)
        if i == 3:
            self._start_check()
        self.back.setEnabled(i > 0)
        self.next.setText(tr("Finish") if i == self.stack.count() - 1 else tr("Next"))
        self.dots.setText("  ".join("●" if k == i else "○" for k in range(self.stack.count())))

    def reject(self) -> None:          # closing mid-download stops it; nothing else is changed
        self._cancel = True
        super().reject()
