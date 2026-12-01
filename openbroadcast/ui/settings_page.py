"""Settings page."""
from __future__ import annotations

import json
import os
import sys

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QKeySequenceEdit,
                               QPushButton, QScrollArea, QVBoxLayout, QWidget)

from ..branding import APP_NAME, APP_VERSION, MCP_SERVER_NAME
from ..core import inference, models
from ..core.paths import bundled_dir, logs_dir
from ..platform import autostart, hotkeys
from ..i18n import tr
from . import icons
from .widgets import ToggleSwitch, hline, label


class Section(QFrame):
    def __init__(self, title: str, icon_name: str, colors: dict, subtitle: str = ""):
        super().__init__()
        self.setObjectName("Card")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(18, 16, 18, 16)
        self.lay.setSpacing(12)
        h = QHBoxLayout()
        ic = label("")
        ic.setPixmap(icons.pixmap(icon_name, colors["accent"], 20))
        h.addWidget(ic)
        h.addWidget(label(title, "H2"))
        h.addStretch(1)
        self.lay.addLayout(h)
        if subtitle:
            self.lay.addWidget(label(subtitle, "Muted", wrap=True))

    def row(self, title: str, widget: QWidget, desc: str = "") -> QWidget:
        w = QWidget()
        hl = QHBoxLayout(w)
        hl.setContentsMargins(0, 0, 0, 0)
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(label(title))
        if desc:
            col.addWidget(label(desc, "Faint", wrap=True))
        hl.addLayout(col, 1)
        hl.addWidget(widget)
        self.lay.addWidget(w)
        return w


class SettingsPage(QWidget):
    themeChanged = Signal(str)
    hotkeysChanged = Signal()
    showWalkthrough = Signal()
    showModels = Signal()
    showSetup = Signal()
    showValidation = Signal()

    def __init__(self, engine, colors: dict):
        super().__init__()
        self.setObjectName("Page")
        self.engine = engine
        self.c = colors
        s = engine.state.settings()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 0)
        outer.addWidget(label("Settings", "H1"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 8, 12, 24)
        lay.setSpacing(14)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        # ---------------------------------------------------------- general
        g = Section("General", "settings", colors)
        self.startup = self._switch(autostart.is_enabled() or s.get("launch_on_startup"), self._set_startup)
        g.row("Launch on startup", self.startup, tr("Start {app} minimized when you sign in.", app=APP_NAME))
        g.row("Close to system tray", self._switch(s.get("close_to_tray", True),
                                                   lambda on: engine.state.update_settings(close_to_tray=on)),
              "Keep effects running in the background when the window is closed.")
        theme = QComboBox()
        for k, t in (("dark", "Dark"), ("light", "Light"), ("system", "System")):
            theme.addItem(tr(t), k)
        theme.setCurrentIndex(max(0, theme.findData(s.get("theme", "dark"))))
        theme.currentIndexChanged.connect(lambda i: (engine.state.update_settings(theme=theme.itemData(i)),
                                                     self.themeChanged.emit(theme.itemData(i))))
        g.row("Theme", theme)
        from .. import i18n
        lang = QComboBox()
        lang.addItem(tr("System default"), "system")
        for code, name in i18n.available_languages().items():
            lang.addItem(name, code)
        lang.setCurrentIndex(max(0, lang.findData(s.get("language", "system"))))
        lang.currentIndexChanged.connect(lambda i: (engine.state.update_settings(language=lang.itemData(i)),
                                                    engine.notify(tr("Restart the app to apply the new language."),
                                                                  "info", "RESTART_REQUIRED")))
        g.row("Language", lang)
        wt = QPushButton(tr("Show"))
        wt.clicked.connect(self.showWalkthrough.emit)
        g.row("First time walkthrough", wt)
        lay.addWidget(g)

        # ------------------------------------------------------ effects engine
        from ..core import modes
        en = Section("Effects engine", "gpu", colors,
                     "OpenBroadcast runs NVIDIA's own Broadcast effect models on your GPU, on AMD GPUs through "
                     "its bundled compatibility layer. That path is experimental until it has been validated on "
                     "AMD hardware. Open models are the alternative.")
        mode_box = QComboBox()
        for m in modes.MODES:
            mode_box.addItem(modes.label(m), m)
        cur = modes.mode(s)
        if not cur:
            mode_box.insertItem(0, modes.label(""), "")
        mode_box.setCurrentIndex(max(0, mode_box.findData(cur)))
        mode_box.currentIndexChanged.connect(
            lambda i: mode_box.itemData(i) and engine.state.update_settings(inference_mode=mode_box.itemData(i)))
        en.row("Mode", mode_box, "NVIDIA preferred: NVIDIA's model for every effect NVIDIA provides; the others, "
                                 "and any NVIDIA cannot run, use open models and each effect says so. NVIDIA only: "
                                 "never an open model; an effect NVIDIA cannot run shows the failure instead. "
                                 "Open models only: never NVIDIA's.")
        su = QPushButton(tr("Run setup…"))
        su.clicked.connect(self.showSetup.emit)
        en.row("Compatibility setup", su, "Detects your GPU and drivers and prepares what NVIDIA's runtime needs.")
        tv = QPushButton(tr("Test on this GPU…"))
        tv.clicked.connect(self.showValidation.emit)
        en.row("Hardware test", tv, "Checks the compatibility layer, the translator and NVIDIA's models on this GPU, "
                                    "measures speed and memory, and writes a report you can share.")
        lay.addWidget(en)

        # -------------------------------------------------------- GPU / AI
        p = Section("AI processing", "gpu", colors,
                    "Effects run on ONNX Runtime. On Windows, DirectML drives any DirectX 12 GPU including every "
                    "Radeon RX 5000/6000/7000/9000 card and Radeon integrated graphics.")
        ep = QComboBox()
        ep.addItem(tr("Automatic (prefer GPU)"), "")
        for prov in inference.available_providers():
            ep.addItem(prov.replace("ExecutionProvider", ""), prov)
        ep.setCurrentIndex(max(0, ep.findData(s.get("gpu_provider", ""))))
        ep.currentIndexChanged.connect(lambda i: engine.state.update_settings(gpu_provider=ep.itemData(i) or ""))
        p.row("Execution provider", ep, tr("Currently: {backend}", backend=inference.describe_backend()))
        gpu = QComboBox()
        adapters = inference.list_dml_adapters()
        for i, name in enumerate(adapters or [tr("Default adapter")]):
            gpu.addItem(name, i)
        gpu.setCurrentIndex(max(0, gpu.findData(int(s.get("gpu_device_id", 0)))))
        gpu.currentIndexChanged.connect(lambda i: engine.state.update_settings(gpu_device_id=gpu.itemData(i)))
        p.row("GPU", gpu, "Pick the discrete Radeon if you also have integrated graphics.")
        p.row("Run audio models on GPU", self._switch(s.get("audio_on_gpu", False),
                                                      lambda on: engine.state.update_settings(audio_on_gpu=on)),
              "Audio runs in 10 ms steps; the CPU is usually lower latency. Applies after restart.")
        self.afx_btn = QPushButton(s.get("nvidia_afx_dir") or tr("Choose folder…"))
        self.afx_btn.clicked.connect(self._choose_afx)
        p.row("NVIDIA Audio Effects folder", self.afx_btn, "Set by the setup. To use a copy you have, pick the folder "
                                                         "holding NVAudioEffects.dll and its models folder.")
        self.vfx_btn = QPushButton(s.get("nvidia_vfx_dir") or tr("Choose folder…"))
        self.vfx_btn.clicked.connect(self._choose_vfx)
        p.row("NVIDIA Video Effects folder", self.vfx_btn, "Set by the setup. To use a copy you have, pick the folder "
                                                         "holding NVVideoEffects.dll, NVCVImage.dll and its models "
                                                         "folder.")
        self.ar_btn = QPushButton(s.get("nvidia_ar_dir") or tr("Choose folder…"))
        self.ar_btn.clicked.connect(self._choose_ar)
        p.row("NVIDIA AR folder", self.ar_btn, "Set by the setup. Auto frame and eye contact use NVIDIA's face box "
                                               "detection and gaze redirection from this folder (nvARPose.dll "
                                               "and its models folder).")
        mb = QPushButton(tr("Manage models…"))
        mb.clicked.connect(self.showModels.emit)
        ready = sum(1 for m in models.status() if m.available)
        p.row("AI models", mb, tr("{ready} of {total} downloaded", ready=ready, total=len(models.MODELS)))
        lay.addWidget(p)

        # ---------------------------------------------------------- devices
        from ..audio import devices as ad
        d = Section("Virtual devices", "speaker", colors, ad.setup_instructions())
        vm = QComboBox()
        vm.addItem(tr("Automatic"), "")
        for dev in ad.list_devices("output"):
            vm.addItem(dev.name, dev.id)
        vm.setCurrentIndex(max(0, vm.findData(s.get("virtual_mic_device", ""))))
        vm.currentIndexChanged.connect(lambda i: engine.state.update_settings(virtual_mic_device=vm.itemData(i)))
        d.row("Virtual microphone output", vm, "Where the processed microphone is sent (e.g. CABLE Input).")
        vs = QComboBox()
        vs.addItem(tr("Automatic"), "")
        for dev in ad.list_devices("input"):
            vs.addItem(dev.name, dev.id)
        vs.setCurrentIndex(max(0, vs.findData(s.get("virtual_speaker_device", ""))))
        vs.currentIndexChanged.connect(lambda i: engine.state.update_settings(virtual_speaker_device=vs.itemData(i)))
        d.row("Virtual speaker input", vs, "Apps play into this device; speaker effects process it (e.g. "
                                          "CABLE-B Output).")
        vc = QComboBox()
        from ..video.vcam import backends
        vc.addItem(tr("Automatic"), "auto")
        for b in backends():
            vc.addItem({"obs": "OBS Virtual Camera", "unitycapture": "Unity Capture",
                        "v4l2loopback": "v4l2loopback"}.get(b, b), b)
        vc.addItem(tr("Off"), "none")
        vc.setCurrentIndex(max(0, vc.findData(s.get("virtual_camera_backend", "auto"))))
        vc.currentIndexChanged.connect(lambda i: engine.state.update_settings(virtual_camera_backend=vc.itemData(i)))
        d.row("Virtual camera", vc, "OBS Studio's virtual camera driver works everywhere; install OBS once.")
        from ..platform import vcam_install
        if vcam_install.available():
            from ..branding import VIRTUAL_CAMERA_NAME
            ib = QPushButton(tr("Install \u201c{name}\u201d", name=VIRTUAL_CAMERA_NAME))
            ib.clicked.connect(lambda: engine.notify(
                tr("Virtual camera registered. Restart your video apps to see it.") if vcam_install.install()
                else tr("Virtual camera registration was cancelled."), "info"))
            d.row("Named virtual camera", ib, "Registers the bundled virtual camera driver (asks for administrator "
                                              "permission once). No OBS needed.")
        elif vcam_install.unavailable_reason():
            d.row("Named virtual camera", QWidget(),
                  tr("Not available: {reason}.", reason=vcam_install.unavailable_reason()))
        if sys.platform == "win32":
            links = QHBoxLayout()
            for text, url in (("Get VB-Audio Cable", "https://vb-audio.com/Cable/"),
                              ("Get OBS Studio", "https://obsproject.com/")):
                b = QPushButton(text)
                b.clicked.connect(lambda _=False, u=url: QDesktopServices.openUrl(QUrl(u)))
                links.addWidget(b)
            links.addStretch(1)
            d.lay.addLayout(links)
        lay.addWidget(d)

        # ---------------------------------------------------------- hotkeys
        k = Section("Keyboard shortcuts", "keyboard", colors,
                    "Global shortcuts work while other apps are focused (Windows). Avoid common shortcuts like "
                    "Ctrl + C.")
        self.hk_edits = {}
        hk = s.get("hotkeys", {})
        k.row("Enable shortcuts", self._switch(s.get("hotkeys_enabled", True),
                                               lambda on: (engine.state.update_settings(hotkeys_enabled=on),
                                                           self.hotkeysChanged.emit())))
        for action, title in (("toggle_camera", "Turn camera effects on/off"),
                              ("toggle_microphone", "Turn microphone effects on/off"),
                              ("toggle_speaker", "Turn speaker effects on/off"), ("snapshot", "Save snapshot")):
            ed = QKeySequenceEdit()
            ed.setMaximumSequenceLength(1) if hasattr(ed, "setMaximumSequenceLength") else None
            ed.setKeySequence(QKeySequence(_to_qt(hk.get(action, ""))))
            ed.setFixedWidth(200)
            ed.editingFinished.connect(lambda a=action, e=ed: self._hotkey_changed(a, e))
            self.hk_edits[action] = ed
            k.row(title, ed)
        self.hk_msg = label("", "Faint", wrap=True)
        k.lay.addWidget(self.hk_msg)
        reset = QPushButton(tr("Reset keys to default"))
        reset.clicked.connect(self._reset_hotkeys)
        k.lay.addWidget(reset, 0, Qt.AlignLeft)
        lay.addWidget(k)

        # ------------------------------------------------------------ files
        f = Section("File processing", "files", colors)
        self.out_btn = QPushButton(s.get("output_folder") or tr("Default (Videos)"))
        self.out_btn.clicked.connect(self._choose_out)
        f.row("Output folder", self.out_btn)
        br = QComboBox()
        for kb, t in ((0, "Automatic (high quality)"), (4000, "4 Mbps"), (8000, "8 Mbps"), (16000, "16 Mbps"),
                      (40000, "40 Mbps")):
            br.addItem(tr(t), kb)
        br.setCurrentIndex(max(0, br.findData(int((s.get("file_output") or {}).get("video_bitrate_kbps", 0)))))
        br.currentIndexChanged.connect(
            lambda i: engine.state.update_settings(file_output={"video_bitrate_kbps": br.itemData(i)}))
        f.row("Video bitrate", br)
        f.row("Pause live effects while processing files", self._switch(
            s.get("pause_live_during_files", False), lambda on: engine.state.update_settings(pause_live_during_files=on)),
            "Frees GPU time for faster file processing (live effects resume automatically).")
        lay.addWidget(f)

        # ----------------------------------------------------- AI agents
        a = Section("AI Agent resources", "agent", colors,
                    tr("Bring {app} capabilities to your AI agent. Agents connect through the Model Context "
                       "Protocol (MCP) on this computer only (loopback).", app=APP_NAME))
        a.row("Enable agent gateway", self._switch(s.get("gateway_enabled", False),
                                                    lambda on: engine.state.update_settings(gateway_enabled=on)))
        self.mcp_url = label(engine.gateway.url if engine.gateway else tr("Not running"), "Faint")
        self.mcp_url.setTextInteractionFlags(Qt.TextSelectableByMouse)
        cp = QPushButton(tr("Copy MCP server URL"))
        cp.clicked.connect(lambda: self._copy(engine.gateway.url if engine.gateway else ""))
        a.row("Streamable HTTP endpoint", cp)
        a.lay.addWidget(self.mcp_url)
        cs = QPushButton(tr("Copy MCP server command"))
        cs.clicked.connect(self._copy_stdio)
        a.row("stdio command (for clients without HTTP)", cs)
        cfg = QPushButton(tr("Copy client config (JSON)"))
        cfg.clicked.connect(lambda: self._copy(json.dumps(engine.gateway.client_config()["mcpServers"]
                                                          if engine.gateway else {}, indent=2)))
        a.row("Claude / VS Code / Cursor config", cfg)
        sk = QPushButton(tr("Open skills folder"))
        sk.clicked.connect(self._open_skills)
        a.row("Agent skill", sk, "A ready-made skill describing every tool and effect.")
        lay.addWidget(a)

        # ---------------------------------------------------------- support
        sup = Section("Logs & about", "info", colors)
        lb = QPushButton(tr("Get logs"))
        lb.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs_dir()))))
        sup.row("Detailed error logs", lb)
        sup.lay.addWidget(hline())
        sup.lay.addWidget(label(f"{APP_NAME} {APP_VERSION}", "H3"))
        sup.lay.addWidget(label("Broadcast effects for AMD Radeon GPUs: NVIDIA's own effect runtimes through a "
                                "compatibility layer (experimental, not yet validated on AMD hardware), and open models "
                                "as an alternative. Not affiliated with NVIDIA or AMD. Open model licenses: DeepFilterNet3 "
                                "(MIT/Apache-2.0), MediaPipe Face Landmarker (Apache-2.0), YuNet (MIT), MODNet "
                                "(Apache-2.0), Real-ESRGAN (BSD-3-Clause), Robust Video Matting (GPL-3.0, optional: "
                                "not bundled, downloaded only on request).", "Faint", wrap=True))
        lay.addWidget(sup)
        lay.addStretch(1)

    # ------------------------------------------------------------- helpers
    def _switch(self, on, fn) -> ToggleSwitch:
        sw = ToggleSwitch(accent=self.c["accent"], track=self.c["track"])
        sw.setChecked(bool(on))
        sw.toggled.connect(fn)
        return sw

    def _set_startup(self, on: bool):
        ok = autostart.set_enabled(on)
        self.engine.state.update_settings(launch_on_startup=on)
        if not ok:
            self.engine.notify(tr("Failed to update auto-launch state"), "warning")

    def _copy(self, text: str):
        QGuiApplication.clipboard().setText(text)
        self.engine.notify(tr("Copied to clipboard"), "info")

    def _copy_stdio(self):
        if not self.engine.gateway:
            return
        cfg = self.engine.gateway.client_config()["stdio"]["mcpServers"][MCP_SERVER_NAME]
        import subprocess
        self._copy(subprocess.list2cmdline([cfg["command"], *cfg["args"]]) if os.name == "nt"
                   else " ".join([cfg["command"], *cfg["args"]]))

    def _open_skills(self):
        path = bundled_dir() / "skills"
        if not path.exists():
            path = bundled_dir() / "openbroadcast" / ".." / "skills"
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))

    def _choose_afx(self):
        d = QFileDialog.getExistingDirectory(self, tr("Select the NVIDIA Audio Effects folder"))
        if d:
            from ..nvidia import afx_runtime_dir
            if afx_runtime_dir(d) is None:
                self.engine.notify(tr("That folder has no models folder; pick the folder that holds "
                                      "NVAudioEffects.dll and models."), "warning")
                return
            self.engine.state.update_settings(nvidia_afx_dir=d)
            self.afx_btn.setText(d)

    def _choose_vfx(self):
        d = QFileDialog.getExistingDirectory(self, tr("Select the NVIDIA Video Effects folder"))
        if d:
            from ..nvidia import vfx_runtime_dir
            if vfx_runtime_dir(d) is None:
                self.engine.notify(tr("That folder has no models folder; pick the folder that holds "
                                      "NVVideoEffects.dll and models."), "warning")
                return
            self.engine.state.update_settings(nvidia_vfx_dir=d)
            self.vfx_btn.setText(d)

    def _choose_ar(self):
        d = QFileDialog.getExistingDirectory(self, tr("Select the NVIDIA AR folder"))
        if d:
            from ..nvidia import ar_runtime_dir
            if ar_runtime_dir(d) is None:
                self.engine.notify(tr("That folder has no models folder; pick the folder that holds "
                                      "nvARPose.dll and models."), "warning")
                return
            self.engine.state.update_settings(nvidia_ar_dir=d)
            self.ar_btn.setText(d)

    def _choose_out(self):
        d = QFileDialog.getExistingDirectory(self, tr("Select output folder"))
        if d:
            self.engine.state.update_settings(output_folder=d)
            self.out_btn.setText(d)

    def _hotkey_changed(self, action: str, ed: QKeySequenceEdit):
        seq = _from_qt(ed.keySequence().toString())
        err = hotkeys.validate(seq)
        if err:
            self.hk_msg.setText(tr(err))
            ed.clear()
            return
        hk = self.engine.state.setting("hotkeys", {})
        for other, v in hk.items():
            if other != action and v and hotkeys.normalize(v) == hotkeys.normalize(seq):
                self.hk_msg.setText(tr("This shortcut is already assigned to {action}. Choose a different shortcut.",
                                       action=other.replace("_", " ")))
                ed.clear()
                return
        self.hk_msg.setText("")
        self.engine.state.update_settings(hotkeys={action: seq})
        self.hotkeysChanged.emit()

    def _reset_hotkeys(self):
        from ..core.state import DEFAULT_SETTINGS
        self.engine.state.update_settings(hotkeys=dict(DEFAULT_SETTINGS["hotkeys"]))
        for a, ed in self.hk_edits.items():
            ed.setKeySequence(QKeySequence(_to_qt(DEFAULT_SETTINGS["hotkeys"].get(a, ""))))
        self.hotkeysChanged.emit()

    def refresh(self):
        self.mcp_url.setText(self.engine.gateway.url if self.engine.gateway else tr("Not running"))


def _to_qt(seq: str) -> str:
    return "+".join(p.capitalize() if len(p) > 1 else p.upper() for p in seq.split("+")) if seq else ""


def _from_qt(seq: str) -> str:
    return seq.lower().replace("meta", "win")
