"""Main window, navigation rail, tray icon and notifications."""
from __future__ import annotations

import sys

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QMainWindow, QMenu, QStackedWidget,
                               QSystemTrayIcon, QToolButton, QVBoxLayout, QWidget)

from ..branding import APP_NAME
from ..core import catalog
from ..platform.hotkeys import GlobalHotkeys
from ..i18n import tr
from . import icons, theme
from .bridge import EngineBridge
from .dialogs import MicTestDialog, ModelsDialog, SpeakerTestDialog, WalkthroughDialog
from .files_page import FilesPage
from .live_page import LivePage
from .settings_page import SettingsPage
from .widgets import Notice, label


def resolve_theme(name: str) -> str:
    if name == "system":
        try:
            from PySide6.QtGui import QGuiApplication
            scheme = QGuiApplication.styleHints().colorScheme()
            return "light" if scheme == Qt.ColorScheme.Light else "dark"
        except Exception:  # noqa: BLE001
            return "dark"
    return name


class MainWindow(QMainWindow):
    def __init__(self, engine, start_minimized: bool = False):
        super().__init__()
        self.engine = engine
        self.quitting = False
        self.theme_name = resolve_theme(engine.state.setting("theme", "dark"))
        self.c = theme.palette(self.theme_name)
        QApplication.instance().setStyleSheet(theme.stylesheet(self.c))
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(icons.app_icon())
        self.resize(1360, 860)
        self.setMinimumSize(1080, 700)
        self.bridge = EngineBridge(engine)
        self.bridge.attach_video()

        root = QWidget()
        root.setObjectName("Root")
        hl = QHBoxLayout(root)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(0)
        nav = QFrame()
        nav.setObjectName("NavRail")
        nav.setFixedWidth(100)
        nl = QVBoxLayout(nav)
        nl.setContentsMargins(10, 16, 10, 16)
        nl.setSpacing(6)
        logo = QLabel()
        logo.setPixmap(icons.logo_pixmap(40))
        logo.setAlignment(Qt.AlignCenter)
        nl.addWidget(logo)
        nl.addSpacing(14)
        self.stack = QStackedWidget()
        self.live = LivePage(engine, self.bridge, self.c)
        self.files = FilesPage(engine, self.bridge, self.c)
        self.settings = SettingsPage(engine, self.c)
        self.nav_buttons = []
        for i, (page, text, ic) in enumerate(((self.live, "Live", "live"), (self.files, "Files", "files"),
                                               (self.settings, "Settings", "settings"))):
            self.stack.addWidget(page)
            b = QToolButton()
            b.setObjectName("NavButton")
            b.setText(tr(text))
            b.setCheckable(True)
            b.setIcon(icons.icon(ic, self.c["text2"], 22))
            b.setIconSize(QSize(22, 22))
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            b.setFixedSize(84, 58)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=i: self.go(k))
            nl.addWidget(b, 0, Qt.AlignHCenter)
            self.nav_buttons.append((b, ic))
        nl.addStretch(1)
        self.gpu_label = label("", "Faint")
        self.gpu_label.setAlignment(Qt.AlignCenter)
        self.gpu_label.setWordWrap(True)
        nl.addWidget(self.gpu_label)
        self.nvidia_label = QLabel("")
        self.nvidia_label.setObjectName("NvidiaOff")
        self.nvidia_label.setAlignment(Qt.AlignCenter)
        self.nvidia_label.setWordWrap(True)
        nl.addWidget(self.nvidia_label)
        hl.addWidget(nav)
        content = QVBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(0)
        content.addWidget(self.stack, 1)
        self.notice_area = QVBoxLayout()
        self.notice_area.setContentsMargins(20, 0, 20, 12)
        content.addLayout(self.notice_area)
        hl.addLayout(content, 1)
        self.setCentralWidget(root)
        self.go(0)

        self.live.openMicTest.connect(lambda: MicTestDialog(engine, self.c, self).exec())
        self.live.openSpeakerTest.connect(lambda: SpeakerTestDialog(engine, self.c, self).exec())
        self.settings.themeChanged.connect(self._theme_changed)
        self.settings.hotkeysChanged.connect(self._setup_hotkeys)
        self.settings.showWalkthrough.connect(lambda: WalkthroughDialog(engine, self.c, self).exec())
        self.settings.showModels.connect(lambda: ModelsDialog(self.c, self).exec())
        self.settings.showSetup.connect(self._open_setup)
        self.settings.showValidation.connect(self._open_validation)
        self.bridge.event.connect(self._on_event)

        self._setup_tray()
        self.hotkeys = GlobalHotkeys()
        self._qt_shortcuts: list[QShortcut] = []
        self._setup_hotkeys()
        for n in engine.notifications[-3:]:
            self._show_notice(n)
        from ..core import inference
        self.gpu_label.setText(inference.describe_backend())
        self._nvidia_timer = QTimer(self)
        self._nvidia_timer.timeout.connect(self._show_nvidia)
        self._nvidia_timer.start(1000)
        self._show_nvidia()
        if not start_minimized:
            self.show()
            QTimer.singleShot(400, self._first_run)

    def _show_nvidia(self) -> None:
        """The NVIDIA engine's state under the navigation, on every page."""
        from .widgets import nvidia_engine_status
        short, full, kind = nvidia_engine_status(self.engine)
        obj = {"ready": "NvidiaReady", "busy": "NvidiaBusy", "failed": "NvidiaFailed"}.get(kind, "NvidiaOff")
        if (short, obj) != getattr(self, "_nvidia_shown", None):
            self._nvidia_shown = (short, obj)
            self.nvidia_label.setText(short)
            self.nvidia_label.setObjectName(obj)
            self.nvidia_label.style().unpolish(self.nvidia_label)
            self.nvidia_label.style().polish(self.nvidia_label)
        self.nvidia_label.setToolTip(full)

    def _open_validation(self) -> None:
        from .validation_dialog import ValidationDialog
        ValidationDialog(self.engine, self.c, self).exec()

    def _open_setup(self) -> None:
        from .setup_wizard import SetupWizard
        SetupWizard(self.engine, self.c, self).exec()

    def _first_run(self) -> None:
        """The setup first (it prepares NVIDIA's engine and asks for the mode), then the tour. A setup
        finished by an older version that could not install what this one can is offered once more."""
        from .setup_wizard import SETUP_REVISION, needs_setup_again
        settings = self.engine.state.settings()
        if not settings.get("setup_completed", False):
            self._open_setup()
        elif needs_setup_again(settings):
            self.engine.state.update_settings(setup_revision=SETUP_REVISION)       # offered once
            self._open_setup()
        if self.engine.state.setting("show_walkthrough", True):
            WalkthroughDialog(self.engine, self.c, self).exec()

    # ------------------------------------------------------------ navigation
    def go(self, i: int):
        self.stack.setCurrentIndex(i)
        for k, (b, ic) in enumerate(self.nav_buttons):
            b.setChecked(k == i)
            b.setIcon(icons.icon(ic, self.c["accent"] if k == i else self.c["text2"], 22))
        if i == 2:
            self.settings.refresh()

    def _theme_changed(self, name: str):
        self.theme_name = resolve_theme(name)
        self.c = theme.palette(self.theme_name)
        QApplication.instance().setStyleSheet(theme.stylesheet(self.c))
        self._show_notice({"message": "Theme updated. Some colours refresh after restarting the app.",
                           "level": "info"})

    # ------------------------------------------------------------------ tray
    def _setup_tray(self):
        self.tray = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray = QSystemTrayIcon(icons.app_icon(), self)
        self.tray.setToolTip(APP_NAME)
        menu = QMenu()
        menu.addAction(tr("Open {app}", app=APP_NAME), self.show_normal)
        menu.addSeparator()
        self.tray_actions = {}
        for section, text in ((catalog.CAMERA, "Camera effects"), (catalog.MICROPHONE, "Microphone effects"),
                              (catalog.SPEAKER, "Speaker effects")):
            a = QAction(tr(text), menu)
            a.setCheckable(True)
            a.setChecked(self.engine.state.section(section).get("enabled", True))
            a.toggled.connect(lambda on, s=section: self.engine.state.set_section_enabled(s, on))
            menu.addAction(a)
            self.tray_actions[section] = a
        menu.addSeparator()
        menu.addAction(tr("Save snapshot"), self.engine.snapshot)
        menu.addSeparator()
        menu.addAction(tr("Quit"), self.quit)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(lambda r: self.show_normal() if r in (QSystemTrayIcon.Trigger,
                                                                          QSystemTrayIcon.DoubleClick) else None)
        self.tray.show()

    def show_normal(self):
        self.show()
        self.setWindowState(self.windowState() & ~Qt.WindowMinimized | Qt.WindowActive)
        self.raise_()
        self.activateWindow()

    def closeEvent(self, e):  # noqa: N802
        if not self.quitting and self.tray is not None and self.engine.state.setting("close_to_tray", True):
            e.ignore()
            self.hide()
            if not getattr(self, "_tray_hint", False):
                self._tray_hint = True
                self.tray.showMessage(APP_NAME, tr("Effects keep running in the background. Right-click the tray "
                                                "icon to quit."), QSystemTrayIcon.Information, 3000)
            return
        self.quit()

    def quit(self):
        self.quitting = True
        self.hotkeys.stop()
        if self.tray:
            self.tray.hide()
        self.engine.stop()
        QApplication.instance().quit()

    # --------------------------------------------------------------- hotkeys
    def _hotkey_actions(self):
        e = self.engine
        return {"toggle_camera": lambda: e.toggle_section(catalog.CAMERA),
                "toggle_microphone": lambda: e.toggle_section(catalog.MICROPHONE),
                "toggle_speaker": lambda: e.toggle_section(catalog.SPEAKER),
                "snapshot": e.snapshot}

    def _setup_hotkeys(self):
        for s in self._qt_shortcuts:
            s.setEnabled(False)
            s.deleteLater()
        self._qt_shortcuts = []
        self.hotkeys.stop()
        if not self.engine.state.setting("hotkeys_enabled", True):
            return
        hk = self.engine.state.setting("hotkeys", {})
        acts = self._hotkey_actions()
        bindings = {a: (hk.get(a, ""), fn) for a, fn in acts.items() if hk.get(a)}
        if self.hotkeys.supported:
            self.hotkeys.set_bindings(bindings)
        else:
            for a, (seq, fn) in bindings.items():
                qs = "+".join(p.capitalize() if len(p) > 1 else p.upper() for p in seq.split("+")).replace("Win", "Meta")
                sc = QShortcut(QKeySequence(qs), self)
                sc.setContext(Qt.ApplicationShortcut)
                sc.activated.connect(fn)
                self._qt_shortcuts.append(sc)

    # ---------------------------------------------------------------- events
    def _on_event(self, topic, payload):
        if topic == "notification" and payload:
            self._show_notice(payload)
        elif topic.startswith("section:") and self.tray is not None:
            s = topic.split(":", 1)[1]
            a = self.tray_actions.get(s)
            if a is not None:
                a.blockSignals(True)
                a.setChecked(bool(payload))
                a.blockSignals(False)
            if self.isHidden() and self.tray:
                names = {"camera": "Camera effects", "microphone": "Microphone effects", "speaker": "Speaker effects"}
                self.tray.showMessage(APP_NAME, f"{tr(names.get(s, s))}: {tr('On') if payload else tr('Off')}",
                                      QSystemTrayIcon.Information, 1500)

    def _show_notice(self, n: dict):
        while self.notice_area.count() >= 3:
            it = self.notice_area.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        w = Notice(n.get("message", ""), n.get("level", "info"))
        self.notice_area.addWidget(w)
        if n.get("level") != "warning":
            QTimer.singleShot(6000, w._close)
