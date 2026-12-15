"""Reusable widgets: toggle switch, effect cards, meters, preview surface."""
from __future__ import annotations

import os
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import (Property, QEasingCurve, QPointF, QPropertyAnimation, QRect, QRectF, QSize, Qt,
                            QTimer, Signal)
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractButton, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QMenu,
                               QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QToolButton,
                               QVBoxLayout, QWidget)

from ..core import catalog
from ..i18n import N_, tr
from . import icons


class ToggleSwitch(QAbstractButton):
    def __init__(self, parent=None, accent: str = "#e8323c", track: str = "#3a3e4a"):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(40, 22)
        self._offset = 0.0
        self.accent = QColor(accent)
        self.track = QColor(track)
        self._anim = QPropertyAnimation(self, b"offset", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.toggled.connect(self._animate)

    def _animate(self, on: bool):
        self._anim.stop()
        self._anim.setStartValue(self._offset)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def setChecked(self, on: bool):  # noqa: N802 - Qt API
        super().setChecked(on)
        self._offset = 1.0 if on else 0.0
        self.update()

    def get_offset(self) -> float:
        return self._offset

    def set_offset(self, v: float):
        self._offset = v
        self.update()

    offset = Property(float, get_offset, set_offset)

    def sizeHint(self):  # noqa: N802
        return QSize(40, 22)

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        col = QColor(self.track)
        if self._offset > 0:
            col = QColor(
                int(self.track.red() + (self.accent.red() - self.track.red()) * self._offset),
                int(self.track.green() + (self.accent.green() - self.track.green()) * self._offset),
                int(self.track.blue() + (self.accent.blue() - self.track.blue()) * self._offset))
        if not self.isEnabled():
            col.setAlpha(110)
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        d = r.height() - 6
        x = 3 + (r.width() - d - 6) * self._offset
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QRectF(x, 3, d, d))


def nvidia_engine_status(engine) -> tuple[str, str, str]:
    """(short text, full text, kind) of the NVIDIA engine for the interface; kind is "ready",
    "busy", "failed" or "off" (the style names NvidiaReady, NvidiaBusy, NvidiaFailed, NvidiaOff)."""
    from ..core import modes
    m = modes.mode(engine.state.settings())
    if not modes.wants_nvidia(m):
        return tr("NVIDIA engine: off"), tr("Open models only: NVIDIA's engine is not used."), "off"
    mode_text = tr("NVIDIA only") if m == modes.NVIDIA_ONLY else tr("NVIDIA preferred")
    st = engine.nvidia.status()
    state, detail = st.get("state"), st.get("detail") or ""
    if state == "ready":
        where = " · ".join(x for x in ({"zluda": "ZLUDA"}.get(st.get("via") or "", ""),
                                       (st.get("device") or {}).get("name") or "") if x)
        full = tr("NVIDIA engine running") + (f" ({where})" if where else "")
        return tr("NVIDIA engine: running"), f"{mode_text} · {full}", "ready"
    if state in ("starting", "loading"):
        return tr("NVIDIA engine: starting"), f"{mode_text} · {detail}", "busy"
    if state == "failed":
        return (tr("NVIDIA engine: failed"),
                f"{mode_text} · " + tr("NVIDIA engine failed: {reason}", reason=detail), "failed")
    return tr("NVIDIA engine: not running"), f"{mode_text} · {detail}", "failed"


def panel_combo() -> QComboBox:
    """A drop-down for a fixed-width panel: it never asks for more width than the panel has (a long
    device name is shortened in the box; the opened list shows it in full, see fit_combo_popup)."""
    c = QComboBox()
    c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(8)
    c.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return c


def fit_combo_popup(c: QComboBox, max_width: int = 640) -> None:
    """After filling: make the opened list wide enough to show every item in full."""
    v = c.view()
    want = v.sizeHintForColumn(0) + v.verticalScrollBar().sizeHint().width() + 16
    v.setMinimumWidth(min(max_width, max(c.width(), want)))
    for i in range(c.count()):
        c.setItemData(i, c.itemText(i), Qt.ToolTipRole)


def hline() -> QFrame:
    f = QFrame()
    f.setObjectName("Divider")
    f.setFrameShape(QFrame.NoFrame)
    return f


def label(text: str, obj: str = "", wrap: bool = False) -> QLabel:
    lb = QLabel(tr(text))
    if obj:
        lb.setObjectName(obj)
    lb.setWordWrap(wrap)
    return lb


class SliderRow(QWidget):
    valueChanged = Signal(float)  # 0..1, emitted on release / debounce

    def __init__(self, title: str, value: float, parent=None, percent: bool = True):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.title = label(title, "Muted")
        self.title.setMinimumWidth(72)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(int(round(value * 100)))
        self.value = label("", "Faint")
        self.value.setMinimumWidth(36)
        self.value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.percent = percent
        lay.addWidget(self.title)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.value)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(lambda: self.valueChanged.emit(self.slider.value() / 100))
        self.slider.valueChanged.connect(self._changed)
        self._update_label()

    def _changed(self, _):
        self._update_label()
        self._timer.start()

    def _update_label(self):
        self.value.setText(f"{self.slider.value()}%" if self.percent else str(self.slider.value()))

    def set_value(self, v: float):
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(v * 100)))
        self.slider.blockSignals(False)
        self._update_label()


class Segmented(QWidget):
    changed = Signal(str)

    def __init__(self, options: list[tuple[str, str]], current: str, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for i, (key, text) in enumerate(options):
            b = QPushButton(tr(text))
            b.setObjectName("Seg")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            if i == 0:
                b.setStyleSheet("border-top-left-radius: 8px; border-bottom-left-radius: 8px;")
            if i == len(options) - 1:
                b.setStyleSheet("border-top-right-radius: 8px; border-bottom-right-radius: 8px;")
            self.group.addButton(b)
            self.buttons[key] = b
            lay.addWidget(b, 1)
            b.clicked.connect(lambda _=False, k=key: self.changed.emit(k))
        self.set_current(current)

    def set_current(self, key: str):
        b = self.buttons.get(key)
        if b:
            b.setChecked(True)


class LevelMeter(QWidget):
    """Horizontal dB meter (-60..0 dBFS) with peak hold."""

    def __init__(self, parent=None, accent: str = "#3ecf8e", track: str = "#2c2f39"):
        super().__init__(parent)
        self.setFixedHeight(6)
        self.level = -120.0
        self.peak = -120.0
        self.accent = QColor(accent)
        self.track = QColor(track)

    def set_level(self, db: float, peak: Optional[float] = None):
        self.level = db
        self.peak = max(peak if peak is not None else db, self.peak - 1.2)
        self.update()

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        p.setPen(Qt.NoPen)
        p.setBrush(self.track)
        p.drawRoundedRect(r, 3, 3)
        frac = min(max((self.level + 60) / 60, 0), 1)
        if frac > 0:
            col = QColor("#f5a524") if self.level > -6 else self.accent
            p.setBrush(col)
            p.drawRoundedRect(QRectF(0, 0, r.width() * frac, r.height()), 3, 3)
        pk = min(max((self.peak + 60) / 60, 0), 1)
        if pk > 0.02:
            p.setBrush(QColor("#ffffff"))
            p.drawRect(QRectF(r.width() * pk - 2, 0, 2, r.height()))


class Notice(QFrame):
    closed = Signal()

    def __init__(self, text: str, level: str = "warning", parent=None, action: Optional[tuple] = None):
        super().__init__(parent)
        self.setObjectName("Notice")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 8, 8)
        ic = QLabel()
        ic.setPixmap(icons.pixmap("warning" if level == "warning" else "info",
                                  "#f5a524" if level == "warning" else "#a3a8b6", 18))
        lay.addWidget(ic)
        t = label(text, wrap=True)
        lay.addWidget(t, 1)
        if action:
            b = QPushButton(tr(action[0]))
            b.clicked.connect(action[1])
            lay.addWidget(b)
        x = QToolButton()
        x.setIcon(icons.icon("close", "#a3a8b6", 14))
        x.setAutoRaise(True)
        x.clicked.connect(self._close)
        lay.addWidget(x)

    def _close(self):
        self.closed.emit()
        self.deleteLater()


# --------------------------------------------------------------- effect card
class EffectCard(QFrame):
    """One effect: title, badges, description, toggle and parameter editors."""

    toggled = Signal(str, bool)
    paramsChanged = Signal(str, dict)

    def __init__(self, spec: catalog.EffectSpec, values: dict, colors: dict, parent=None,
                 show_toggle: bool = True, extra_builders: Optional[dict] = None, context: Optional[dict] = None):
        super().__init__(parent)
        self.spec = spec
        self.values = dict(values)
        self.c = colors
        self.context = context or {}
        self.setObjectName("Card")
        self.editors: dict[str, Callable] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        title = label(spec.label, "H3")
        head.addWidget(title)
        for b in spec.badges:
            head.addWidget(label(tr(b).upper() if len(b) < 6 else tr(b), "Badge"))
        # which engine runs the effect, always in view on the Live page (see set_engine)
        self.engine_badge = QLabel("")
        self.engine_badge.setObjectName("EngineBadgeOff")
        self.engine_badge.hide()
        head.addWidget(self.engine_badge)
        head.addStretch(1)
        self.switch = ToggleSwitch(accent=colors["accent"], track=colors["track"])
        self.switch.setChecked(bool(values.get("enabled")))
        self.switch.toggled.connect(lambda on: self._on_toggle(on))
        if show_toggle:
            head.addWidget(self.switch)
        else:
            self.switch.hide()
        lay.addLayout(head)
        desc = label(spec.description, "Muted", wrap=True)
        lay.addWidget(desc)
        if spec.guidance:
            g = label(spec.guidance, "Faint", wrap=True)
            lay.addWidget(g)
        # which engine produced the effect's output (set while it runs; see set_engine)
        self.engine_label = label("", "EngineOpen", wrap=True)
        self.engine_label.hide()
        lay.addWidget(self.engine_label)
        self._engine_key: object = "unset"
        self.params_box = QWidget()
        pl = QVBoxLayout(self.params_box)
        pl.setContentsMargins(0, 4, 0, 0)
        pl.setSpacing(8)
        builders = extra_builders or {}
        for p in spec.params:
            if not p.ui:
                continue
            if p.name in builders:
                w = builders[p.name](self, p)
                if w is not None:
                    pl.addWidget(w)
                continue
            w = self._build_param(p)
            if w is not None:
                pl.addWidget(w)
        lay.addWidget(self.params_box)
        self.params_box.setVisible(bool(values.get("enabled")) or not show_toggle)
        self._refresh_active()

    def set_engine(self, info: Optional[dict]) -> None:
        """Show which engine runs this effect: NVIDIA's original model, OpenBroadcast's, or
        OpenBroadcast's because NVIDIA's could not run (with the reason)."""
        from ..core import engines
        on = self.switch.isChecked()
        key = ("none", on) if not info else (info.get("engine"), info.get("detail"), info.get("fallback"),
                                             info.get("error"), info.get("loading"))
        if key == self._engine_key:
            return
        self._engine_key = key
        if not info:
            self._badge(tr("WAITING") if on else tr("OFF"), "EngineBadgeOff")
            self.engine_label.hide()
            return
        text, kind = engines.describe(info)
        self._badge({"nvidia": "NVIDIA", "failed": tr("NOT RUNNING"), "loading": tr("LOADING")}.get(kind, tr("OPEN MODEL")),
                    {"nvidia": "EngineBadgeNvidia", "failed": "EngineBadgeFailed",
                     "loading": "EngineBadgeOff"}.get(kind, "EngineBadgeOpen"))
        self.engine_label.setObjectName({"nvidia": "EngineNvidia", "fallback": "EngineFallback",
                                         "failed": "EngineFailed", "loading": "EngineFallback"}.get(kind, "EngineOpen"))
        self.engine_label.setText(text)
        self.engine_label.style().unpolish(self.engine_label)
        self.engine_label.style().polish(self.engine_label)
        self.engine_label.show()

    def _badge(self, text: str, obj: str) -> None:
        self.engine_badge.setText(text)
        self.engine_badge.setObjectName(obj)
        self.engine_badge.style().unpolish(self.engine_badge)
        self.engine_badge.style().polish(self.engine_badge)
        self.engine_badge.show()

    def _refresh_active(self):
        self.setProperty("active", "true" if self.switch.isChecked() else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def _on_toggle(self, on: bool):
        self.params_box.setVisible(on or self.switch.isHidden())
        self._refresh_active()
        self.toggled.emit(self.spec.id, on)

    def emit_param(self, name: str, value):
        self.values[name] = value
        self.paramsChanged.emit(self.spec.id, {name: value})

    def _build_param(self, p: catalog.ParamSpec) -> Optional[QWidget]:
        v = self.values.get(p.name, p.default)
        if p.type == "number" and p.levels:
            # the model takes only these values: offer them by name (a slider would promise more)
            wrap = QWidget()
            hl = QHBoxLayout(wrap)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.addWidget(label(p.label or p.name, "Muted"))
            # the nearest level; halfway goes to the higher one, as NVIDIA's model takes it (0.5 is strong)
            nearest = lambda val: min(p.levels, key=lambda lv: (abs(float(lv[0]) - float(val)), -float(lv[0])))[0]   # noqa: E731
            seg = Segmented([(str(value), tr(name)) for value, name in p.levels], str(nearest(v)))
            seg.changed.connect(lambda k, n=p.name: self.emit_param(n, float(k)))
            self.editors[p.name] = lambda val, s=seg: s.set_current(str(nearest(val)))
            hl.addWidget(seg, 1)
            return wrap
        if p.type == "number":
            row = SliderRow(p.label or p.name, float(v))
            row.valueChanged.connect(lambda val, n=p.name: self.emit_param(n, round(val, 3)))
            self.editors[p.name] = row.set_value
            return row
        if p.type in ("enum", "integer") and p.enum:
            wrap = QWidget()
            hl = QHBoxLayout(wrap)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.addWidget(label(p.label or p.name, "Muted"))
            if len(p.enum) <= 3:
                opts = [(str(e), (f"{e}x" if p.type == "integer" else str(e).capitalize())) for e in p.enum]
                seg = Segmented(opts, str(v))
                seg.changed.connect(lambda k, n=p.name, t=p.type: self.emit_param(n, int(k) if t == "integer" else k))
                self.editors[p.name] = lambda val, s=seg: s.set_current(str(val))
                hl.addWidget(seg, 1)
            else:
                cb = QComboBox()
                labels = catalog.STUDIO_VOICE_PROFILE_LABELS if p.name == "micProfile" else {}
                for e in p.enum:
                    cb.addItem(tr(labels.get(e, (str(e).capitalize(),))[0]), e)
                    if e in labels:
                        cb.setItemData(cb.count() - 1, tr(labels[e][1]), Qt.ToolTipRole)
                cb.setCurrentIndex(max(0, list(p.enum).index(v) if v in p.enum else 0))
                cb.currentIndexChanged.connect(lambda i, n=p.name, c=cb: self.emit_param(n, c.itemData(i)))
                self.editors[p.name] = lambda val, c=cb: c.setCurrentIndex(max(0, c.findData(val)))
                hl.addWidget(cb, 1)
            return wrap
        if p.type == "boolean":
            row = QWidget()
            hl = QHBoxLayout(row)
            hl.setContentsMargins(0, 0, 0, 0)
            t = label(p.label or p.name, "Muted")
            t.setToolTip(tr(p.description))
            hl.addWidget(t)
            hl.addStretch(1)
            sw = ToggleSwitch(accent=self.c["accent"], track=self.c["track"])
            sw.setChecked(bool(v))
            sw.toggled.connect(lambda on, n=p.name: self.emit_param(n, bool(on)))
            self.editors[p.name] = sw.setChecked
            hl.addWidget(sw)
            return row
        if p.type == "string" and p.name in ("environmentPath",):
            return FilePickRow(tr(p.label or p.name), str(v or ""), tr("HDRI / image") + " (*.hdr *.exr *.png *.jpg *.jpeg)",
                               lambda path, n=p.name: self.emit_param(n, path), optional=True)
        return None

    def set_values(self, values: dict):
        self.values.update(values)
        self.switch.blockSignals(True)
        self.switch.setChecked(bool(values.get("enabled")))
        self.switch.blockSignals(False)
        self.params_box.setVisible(bool(values.get("enabled")) or self.switch.isHidden())
        self._refresh_active()
        for k, fn in self.editors.items():
            if k in values:
                try:
                    fn(values[k])
                except Exception:  # noqa: BLE001
                    pass


class FilePickRow(QWidget):
    def __init__(self, title: str, path: str, filt: str, on_pick: Callable[[str], None], optional: bool = False):
        super().__init__()
        self.on_pick = on_pick
        self.filt = filt
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.chk = QCheckBox(tr(title) if optional else "")
        self.chk.setChecked(bool(path))
        self.chk.setVisible(optional)
        self.name = label(os.path.basename(path) if path else tr("None"), "Faint")
        self.name.setMinimumWidth(60)
        b = QPushButton(tr("Browse…"))
        b.clicked.connect(self._browse)
        if not optional:
            lay.addWidget(label(title, "Muted"))
        lay.addWidget(self.chk)
        lay.addWidget(self.name, 1)
        lay.addWidget(b)
        self.chk.toggled.connect(self._toggled)
        self._path = path

    def _toggled(self, on: bool):
        if not on:
            self.name.setText(tr("None"))
            self.on_pick("")
        elif not self._path:
            self._browse()
        else:
            self.on_pick(self._path)

    def _browse(self):
        p, _ = QFileDialog.getOpenFileName(self, tr("Select file"), "", self.filt)
        if p:
            self._path = p
            self.name.setText(os.path.basename(p))
            self.chk.blockSignals(True)
            self.chk.setChecked(True)
            self.chk.blockSignals(False)
            self.on_pick(p)


class BackgroundPicker(QWidget):
    """Thumbnail grid of backgrounds + 'Add image/video'. A background the user added can be taken
    off the list again from its right-click menu (the file itself is not touched); the built-in
    ones (`fixed`) cannot."""

    picked = Signal(str)
    added = Signal(str)
    removed = Signal(str)

    def __init__(self, paths: list[str], current: str, colors: dict, parent=None, fixed=()):
        super().__init__(parent)
        self.c = colors
        self.fixed = set(fixed)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(6)
        self.current = current
        self.set_paths(paths)

    def set_paths(self, paths: list[str]):
        while self.grid.count():
            it = self.grid.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.buttons = {}
        items = [p for p in paths if os.path.isfile(p)]
        cols = 4
        for i, p in enumerate(items):
            b = QToolButton()
            b.setCheckable(True)
            b.setFixedSize(78, 46)
            b.setIconSize(QSize(74, 42))
            b.setToolTip(os.path.basename(p))
            pm = _thumb(p, 148, 84)
            if pm is not None:
                b.setIcon(pm)
            b.setChecked(p == self.current)
            b.setStyleSheet(f"QToolButton{{border:2px solid transparent;border-radius:6px;background:{self.c['input']}}}"
                            f"QToolButton:checked{{border:2px solid {self.c['accent']}}}")
            b.clicked.connect(lambda _=False, path=p: self._pick(path))
            if p not in self.fixed:
                b.setToolTip(os.path.basename(p) + "\n" + tr("Right-click to remove from this list"))
                b.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                b.customContextMenuRequested.connect(lambda pos, path=p, btn=b: self._menu(path, btn, pos))
            self.grid.addWidget(b, i // cols, i % cols)
            self.buttons[p] = b
        add = QToolButton()
        add.setFixedSize(78, 46)
        add.setIcon(icons.icon("plus", self.c["text2"], 18))
        add.setToolTip(tr("Add image or video"))
        add.setStyleSheet(f"QToolButton{{border:1px dashed {self.c['text3']};border-radius:6px;background:transparent}}")
        add.clicked.connect(self._add)
        n = len(items)
        self.grid.addWidget(add, n // cols, n % cols)

    def _pick(self, path: str):
        self.current = path
        for p, b in self.buttons.items():
            b.setChecked(p == path)
        self.picked.emit(path)

    def _menu(self, path: str, button, pos):
        menu = QMenu(self)
        act = menu.addAction(tr("Remove from this list"))
        if menu.exec(button.mapToGlobal(pos)) is act:
            self.remove(path)

    def remove(self, path: str):
        """Take a background the user added off the list."""
        if path in self.fixed or path not in self.buttons:
            return
        self.removed.emit(path)

    def _add(self):
        p, _ = QFileDialog.getOpenFileName(self, tr("Add background"), "",
                                           tr("Images and videos") + " (*.png *.jpg *.jpeg *.bmp *.webp *.mp4 *.mov *.mkv)")
        if p:
            self.added.emit(p)
            self._pick(p)


_thumb_cache: dict = {}


def _thumb(path: str, w: int, h: int):
    from PySide6.QtGui import QIcon
    key = (path, w, h)
    if key in _thumb_cache:
        return _thumb_cache[key]
    import cv2
    img = None
    if path.lower().endswith((".mp4", ".mov", ".mkv", ".avi", ".webm")):
        cap = cv2.VideoCapture(path)
        ok, fr = cap.read()
        cap.release()
        img = fr if ok else None
    else:
        img = cv2.imread(path)
    if img is None:
        return None
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    img = cv2.resize(img, (max(w, int(iw * s)), max(h, int(ih * s))))
    y0 = (img.shape[0] - h) // 2
    x0 = (img.shape[1] - w) // 2
    img = np.ascontiguousarray(img[y0:y0 + h, x0:x0 + w])
    q = QImage(img.data, w, h, w * 3, QImage.Format_BGR888).copy()
    ic = QIcon(QPixmap.fromImage(q))
    _thumb_cache[key] = ic
    return ic


# ----------------------------------------------------------------- preview
class PreviewWidget(QWidget):
    """Letterboxed video surface with rounded corners and alpha checkerboard."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 180)
        self._img: Optional[QImage] = None
        self.mirror = True
        self.placeholder = N_("Starting camera…")
        self._checker = None

    def set_image(self, img: QImage):
        self._img = img
        self.update()

    def clear(self, text: str = ""):
        self._img = None
        self.placeholder = text or self.placeholder
        self.update()

    def target_rect(self) -> QRectF:
        if self._img is None:
            return QRectF(self.rect())
        iw, ih = self._img.width(), self._img.height()
        W, H = self.width(), self.height()
        s = min(W / iw, H / ih)
        w, h = iw * s, ih * s
        return QRectF((W - w) / 2, (H - h) / 2, w, h)

    def paintEvent(self, e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 12, 12)
        p.setClipPath(path)
        p.fillRect(self.rect(), QColor("#000000"))
        if self._img is None:
            p.setPen(QColor("#8a8f9c"))
            p.drawText(self.rect(), Qt.AlignCenter, tr(self.placeholder))
            return
        r = self.target_rect()
        if self._img.hasAlphaChannel():
            self._draw_checker(p, r)
        if self.mirror:
            p.save()
            p.translate(r.x() + r.width(), r.y())
            p.scale(-1, 1)
            p.drawImage(QRectF(0, 0, r.width(), r.height()), self._img)
            p.restore()
        else:
            p.drawImage(r, self._img)

    def _draw_checker(self, p: QPainter, r: QRectF):
        s = 12
        p.save()
        p.setClipRect(r)
        p.fillRect(r, QColor("#cfcfcf"))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#9a9a9a"))
        x0, y0 = int(r.x()), int(r.y())
        for y in range(y0, int(r.bottom()), s):
            for x in range(x0 + ((y - y0) // s % 2) * s, int(r.right()), 2 * s):
                p.drawRect(x, y, s, s)
        p.restore()


def bgr_to_qimage(frame: np.ndarray, max_w: int = 0, alpha: Optional[np.ndarray] = None) -> QImage:
    import cv2
    h, w = frame.shape[:2]
    if max_w and w > max_w:
        nh = int(h * max_w / w)
        frame = cv2.resize(frame, (max_w, nh), interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, (max_w, nh), interpolation=cv2.INTER_AREA)
        h, w = nh, max_w
    if alpha is not None:       # uint8 0 to 255 (NVIDIA's matte as it is) or float 0 to 1
        a = alpha if alpha.dtype == np.uint8 else np.clip(alpha * 255, 0, 255).astype(np.uint8)
        bgra = np.dstack([frame, a])
        rgba = np.ascontiguousarray(bgra[..., [2, 1, 0, 3]])
        return QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888).copy()
    f = np.ascontiguousarray(frame)
    return QImage(f.data, w, h, w * 3, QImage.Format_BGR888).copy()
