"""Live page: camera preview + Camera / Microphone / Speakers effect panels."""
from __future__ import annotations

import os

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
                               QStackedWidget, QToolButton, QVBoxLayout, QWidget)

from ..branding import APP_NAME
from ..core import backgrounds, catalog
from ..i18n import tr
from . import icons
from .widgets import (BackgroundPicker, EffectCard, LevelMeter, PreviewWidget, Segmented, ToggleSwitch,
                      fit_combo_popup, hline, label, nvidia_engine_status, panel_combo)

VB_MODES = [("off", "Off"), ("background_blur", "Blur"), ("background_replace", "Replace"),
            ("background_remove", "Remove")]


def frame_rate_problems(nominal: float, delivered: float, out_fps: float, multiplier: int = 1) -> set:
    """What holds the frame rate down: "effects" when they pass on clearly fewer frames than the
    camera hands over, "camera" when the camera itself sends clearly fewer than the rate it was
    opened at. `delivered` is the camera's measured rate (0 while it is not known), `multiplier`
    frame generation's. A webcam in a dark room lengthens its exposure and sends half its frames or
    fewer: 12.5 of 30 on the first hardware reports, with the effects taking 17 ms a frame, and the
    application blamed the effects every two minutes."""
    problems = set()
    nominal = float(nominal or 30.0)
    camera = float(delivered) if delivered and delivered > 0 else nominal
    if camera < 0.7 * nominal:
        problems.add("camera")
    if out_fps > 0 and out_fps < 0.75 * min(camera, nominal) * max(1, int(multiplier)):
        problems.add("effects")
    return problems


class SectionPanel(QWidget):
    """Scrollable column of a section's controls."""

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.lay = QVBoxLayout(self.body)
        self.lay.setContentsMargins(2, 2, 8, 12)
        self.lay.setSpacing(10)
        self.scroll.setWidget(self.body)
        outer.addWidget(self.scroll)

    def add(self, w):
        self.lay.addWidget(w)
        return w

    def finish(self):
        self.lay.addStretch(1)


class LivePage(QWidget):
    openMicTest = Signal()
    openSpeakerTest = Signal()

    def __init__(self, engine, bridge, colors: dict):
        super().__init__()
        self.setObjectName("Page")
        self.engine = engine
        self.bridge = bridge
        self.c = colors
        self.cards: dict[str, EffectCard] = {}
        self._building = False
        root = QHBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(18)

        # ---------------------------------------------------------- preview
        left = QVBoxLayout()
        left.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(label("Live", "H1"))
        top.addSpacing(12)
        self.nvidia_chip = QLabel("")
        self.nvidia_chip.setObjectName("NvidiaOff")
        top.addWidget(self.nvidia_chip)
        top.addStretch(1)
        self.status_chip = label("", "Faint")
        top.addWidget(self.status_chip)
        left.addLayout(top)
        self.preview_frame = QFrame()
        self.preview_frame.setObjectName("PreviewFrame")
        pf = QVBoxLayout(self.preview_frame)
        pf.setContentsMargins(0, 0, 0, 0)
        self.preview = PreviewWidget()
        self.preview.mirror = bool(engine.state.section(catalog.CAMERA).get("mirror_preview", True))
        pf.addWidget(self.preview)
        self.preview_holder = QWidget()
        ph = QVBoxLayout(self.preview_holder)
        ph.setContentsMargins(0, 0, 0, 0)
        ph.addWidget(self.preview_frame)
        ph.addSpacing(8)
        self._hint_slot = ph
        ph.addStretch(1)
        left.addWidget(self.preview_holder, 1)
        # overlay toolbar
        self.overlay = QWidget(self.preview_frame)
        ol = QHBoxLayout(self.overlay)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(6)
        self.btn_compare = self._overlay_btn("compare", "Hold to compare with the original camera image")
        self.btn_compare.pressed.connect(lambda: self._set_compare(True))
        self.btn_compare.released.connect(lambda: self._set_compare(False))
        self.btn_mirror = self._overlay_btn("mirror", "Flip preview", checkable=True)
        self.btn_mirror.setChecked(self.preview.mirror)
        self.btn_mirror.toggled.connect(self._mirror)
        self.btn_props = self._overlay_btn("tune", "Camera properties")
        self.btn_props.clicked.connect(self._camera_props)
        self.btn_snap = self._overlay_btn("snapshot", "Save snapshot")
        self.btn_snap.clicked.connect(lambda: self.engine.snapshot())
        for b in (self.btn_compare, self.btn_mirror, self.btn_props, self.btn_snap):
            ol.addWidget(b)
        self.info_chip = QLabel("", self.preview_frame)
        self.info_chip.setObjectName("Chip")
        self.compare = False
        hint = label(tr("Select “{camera}” as the camera and “{mic}” as the microphone in your video or "
                        "streaming app.", camera=self._vcam_hint(), mic=self._vmic_hint()), "Faint", wrap=True)
        ph.insertWidget(2, hint)
        root.addLayout(left, 1)

        # ------------------------------------------------------------ panel
        right = QFrame()
        right.setObjectName("Panel")
        right.setFixedWidth(440)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(14, 14, 6, 6)
        rl.setSpacing(10)
        tabs = QHBoxLayout()
        tabs.setSpacing(6)
        self.tab_buttons = {}
        self.stack = QStackedWidget()
        for key, text, ic in ((catalog.CAMERA, "Camera", "camera"), (catalog.MICROPHONE, "Microphone", "mic"),
                              (catalog.SPEAKER, "Speakers", "speaker")):
            b = QToolButton()
            b.setObjectName("NavButton")
            b.setCheckable(True)
            b.setText(tr(text))
            b.setIcon(icons.icon(ic, colors["text2"], 18))
            b.setIconSize(QSize(18, 18))
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.clicked.connect(lambda _=False, k=key: self.show_section(k))
            tabs.addWidget(b)
            self.tab_buttons[key] = b
        rl.addLayout(tabs)
        rl.addWidget(hline())
        rl.addWidget(self.stack, 1)
        root.addWidget(right)

        self.panels = {}
        self._build_camera()
        self._build_audio(catalog.MICROPHONE)
        self._build_audio(catalog.SPEAKER)
        self.show_section(catalog.CAMERA)

        bridge.frame.connect(self._on_frame)
        bridge.event.connect(self._on_event)
        self._meter_timer = QTimer(self)
        self._meter_timer.timeout.connect(self._tick)
        self._meter_timer.start(60)

    # ----------------------------------------------------------- helpers
    def _vcam_hint(self) -> str:
        v = self.engine.video.vcam.device_name if self.engine.video else ""
        return v or ("OBS Virtual Camera" if os.name == "nt" else f"Camera ({APP_NAME})")

    def _vmic_hint(self) -> str:
        return "CABLE Output (VB-Audio Virtual Cable)" if os.name == "nt" else f"Microphone ({APP_NAME})"

    def _overlay_btn(self, ic: str, tip: str, checkable: bool = False) -> QToolButton:
        b = QToolButton()
        b.setObjectName("Overlay")
        b.setIcon(icons.icon(ic, "#ffffff", 18))
        b.setIconSize(QSize(18, 18))
        b.setToolTip(tip)
        b.setCheckable(checkable)
        b.setCursor(Qt.PointingHandCursor)
        return b

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        QTimer.singleShot(0, self._place_overlay)

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        QTimer.singleShot(0, self._place_overlay)

    def _place_overlay(self):
        hw, hh = self.preview_holder.width(), self.preview_holder.height()
        self.preview_frame.setFixedHeight(int(max(180, min(hh, hw * 9 / 16))))
        f = self.preview_frame
        self.overlay.adjustSize()
        self.overlay.move(f.width() - self.overlay.width() - 12, 12)
        self.info_chip.adjustSize()
        self.info_chip.move(12, f.height() - self.info_chip.height() - 12)
        self.bridge.preview_width = max(320, min(1600, int(f.width() * self.devicePixelRatioF())))

    def show_section(self, key: str):
        for k, b in self.tab_buttons.items():
            b.setChecked(k == key)
            b.setIcon(icons.icon({"camera": "camera", "microphone": "mic", "speaker": "speaker"}[k],
                                 self.c["accent"] if k == key else self.c["text2"], 18))
        self.stack.setCurrentWidget(self.panels[key])

    def _section_header(self, panel: SectionPanel, section: str, title: str):
        row = QHBoxLayout()
        row.addWidget(label(title, "H2"))
        row.addStretch(1)
        row.addWidget(label("Effects", "Muted"))
        sw = ToggleSwitch(accent=self.c["accent"], track=self.c["track"])
        sw.setChecked(self.engine.state.section(section).get("enabled", True))
        sw.setToolTip(tr({"Camera": "Turn camera effects on/off", "Microphone": "Turn microphone effects on/off",
                          "Speakers": "Turn speaker effects on/off"}.get(title, title)))
        sw.toggled.connect(lambda on, s=section: self.engine.state.set_section_enabled(s, on))
        row.addWidget(sw)
        w = QWidget()
        w.setLayout(row)
        panel.add(w)
        return sw

    # ------------------------------------------------------------ camera
    def _build_camera(self):
        panel = SectionPanel()
        self.panels[catalog.CAMERA] = panel
        self.cam_master = self._section_header(panel, catalog.CAMERA, "Camera")
        self.cam_combo = panel_combo()
        self.cam_combo.currentIndexChanged.connect(self._cam_selected)
        self.res_combo = panel_combo()
        self.res_combo.currentIndexChanged.connect(self._res_selected)
        dev = QWidget()
        dl = QVBoxLayout(dev)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.addWidget(label("Source", "Muted"))
        cam_row = QHBoxLayout()
        cam_row.addWidget(self.cam_combo, 1)
        refresh = QToolButton()
        refresh.setIcon(icons.icon("retry", self.c["text2"], 16))
        refresh.setToolTip(tr("Refresh cameras / retry"))
        refresh.setAutoRaise(True)
        refresh.clicked.connect(self._retry_camera)
        cam_row.addWidget(refresh)
        dl.addLayout(cam_row)
        dl.addWidget(label("Resolution", "Muted"))
        dl.addWidget(self.res_combo)
        panel.add(dev)
        self.cam_notice = label("", "Faint", wrap=True)
        self.cam_notice.hide()
        panel.add(self.cam_notice)
        sec = self.engine.state.section(catalog.CAMERA)

        # virtual background group
        vb = QFrame()
        vb.setObjectName("Card")
        vl = QVBoxLayout(vb)
        vl.setContentsMargins(14, 12, 14, 12)
        vl.setSpacing(8)
        title, desc = catalog.GROUP_LABELS["virtual_background"]
        vl.addWidget(label(title, "H3"))
        vl.addWidget(label(desc, "Muted", wrap=True))
        cur = next((e for e in ("background_blur", "background_replace", "background_remove")
                    if sec["effects"][e].get("enabled")), "off")
        self.vb_seg = Segmented(VB_MODES, cur)
        self.vb_seg.changed.connect(self._vb_mode)
        vl.addWidget(self.vb_seg)
        self.vb_cards = {}
        for eid in ("background_blur", "background_replace", "background_remove"):
            builders = {}
            if eid == "background_replace":
                builders["imagePath"] = self._bg_picker_builder
            card = EffectCard(catalog.BY_ID[eid], {**sec["effects"][eid], "enabled": True}, self.c,
                              show_toggle=False, extra_builders=builders)
            card.setStyleSheet("QFrame#Card{border:none;background:transparent;padding:0}")
            card.layout().setContentsMargins(0, 0, 0, 0)
            card.paramsChanged.connect(self._param_changed)
            card.setVisible(eid == cur)
            # descriptions are shown by the segmented control instead
            vl.addWidget(card)
            self.vb_cards[eid] = card
        panel.add(vb)

        order = ["auto_frame", "eye_contact", "virtual_key_light", "vignette", "video_noise_removal",
                 "video_super_resolution", "video_frame_generation"]
        for eid in order:
            builders = {}
            if eid == "video_super_resolution":
                builders["outputWidth"] = lambda card, p: None
                builders["outputHeight"] = self._vsr_builder
            card = EffectCard(catalog.BY_ID[eid], sec["effects"][eid], self.c, extra_builders=builders)
            card.toggled.connect(self._toggled)
            card.paramsChanged.connect(self._param_changed)
            panel.add(card)
            self.cards[eid] = card
        panel.finish()
        self.stack.addWidget(panel)
        self._fill_cameras()

    def _bg_picker_builder(self, card, p):
        paths = backgrounds.builtin_paths() + [x for x in self.engine.state.setting("background_images", [])
                                                if os.path.isfile(x)]
        cur = card.values.get("imagePath", "")
        if cur and cur not in paths and os.path.isfile(cur):
            paths.append(cur)
        picker = BackgroundPicker(paths, cur, self.c, fixed=backgrounds.builtin_paths())
        picker.picked.connect(lambda path: self._param_changed("background_replace", {"imagePath": path}))

        def added(path):
            imgs = self.engine.state.setting("background_images", [])
            if path not in imgs:
                imgs.append(path)
                self.engine.state.update_settings(background_images=imgs)
                picker.set_paths(backgrounds.builtin_paths() + imgs)
        picker.added.connect(added)

        def removed(path):
            # off the list only: the file is the user's and stays where it is
            imgs = [x for x in self.engine.state.setting("background_images", []) if x != path]
            self.engine.state.update_settings(background_images=imgs)
            left = backgrounds.builtin_paths() + [x for x in imgs if os.path.isfile(x)]
            if picker.current == path:
                picker.current = left[0] if left else ""
                self._param_changed("background_replace", {"imagePath": picker.current})
            picker.set_paths(left)
        picker.removed.connect(removed)
        self.bg_picker = picker
        return picker

    def _vsr_builder(self, card, p):
        w = QWidget()
        hl = QHBoxLayout(w)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(label("Output resolution", "Muted"))
        self.vsr_combo = panel_combo()
        for h in (1080, 1440, 2160):
            self.vsr_combo.addItem({1080: "1080p", 1440: "1440p", 2160: "4K (2160p)"}[h], h)
        cur = int(card.values.get("outputHeight", 1440) or 1440)
        self.vsr_combo.setCurrentIndex(max(0, self.vsr_combo.findData(cur)))
        self.vsr_combo.currentIndexChanged.connect(
            lambda i: self._param_changed("video_super_resolution", {"outputHeight": self.vsr_combo.itemData(i),
                                                                     "outputWidth": 0}))
        hl.addWidget(self.vsr_combo, 1)
        return w

    def _fill_cameras(self):
        self._building = True
        self.cam_combo.clear()
        cams = self.engine.cameras(refresh=True) if self.engine.video else []
        sel = self.engine.state.section(catalog.CAMERA)["device"]
        if not cams:
            self.cam_combo.addItem(tr("No camera found"), None)
        for c in cams:
            self.cam_combo.addItem(c.name, c.id)
        idx = self.cam_combo.findData(sel)
        self.cam_combo.setCurrentIndex(max(0, idx))
        fit_combo_popup(self.cam_combo)
        self._building = False
        self._fill_resolutions()

    def _fill_resolutions(self):
        self._building = True
        self.res_combo.clear()
        info = self.engine._camera_info(self.cam_combo.currentData())
        res = self.engine.state.section(catalog.CAMERA).get("resolution") or {}
        rows = info.resolutions if info else []
        for r in rows:
            self.res_combo.addItem(f"{r['label']}  ·  {r['width']}×{r['height']} @ {r['frameRate']} fps",
                                   (r["width"], r["height"], r["frameRate"]))
        for i in range(self.res_combo.count()):
            w, h, f = self.res_combo.itemData(i)
            if res and (w, h) == (res.get("width"), res.get("height")) and \
                    (not res.get("frameRate") or abs(f - float(res["frameRate"])) < 1):
                self.res_combo.setCurrentIndex(i)
                break
        else:
            for i in range(self.res_combo.count()):
                if self.res_combo.itemData(i)[:2] == (1280, 720):
                    self.res_combo.setCurrentIndex(i)
        self._building = False

    def _retry_camera(self):
        import threading
        self._fill_cameras()
        threading.Thread(target=self.engine._restart_camera, args=(True,), daemon=True).start()

    def _cam_selected(self, i):
        if self._building:
            return
        cid = self.cam_combo.itemData(i)
        if cid:
            self.engine.set_active_device("camera", cid)
            self._fill_resolutions()

    def _res_selected(self, i):
        if self._building or i < 0:
            return
        w, h, f = self.res_combo.itemData(i)
        self.engine.set_camera_resolution(w, h, f)

    def _vb_mode(self, mode: str):
        for eid, card in self.vb_cards.items():
            card.setVisible(eid == mode)
        if mode == "off":
            for eid in self.vb_cards:
                if self.engine.state.effect(eid).get("enabled"):
                    self.engine.set_effect_ui(eid, False)
        else:
            if mode == "background_replace" and not self.engine.state.effect(mode).get("imagePath"):
                paths = backgrounds.builtin_paths()
                if paths:
                    self.engine.set_effect_ui(mode, True, {"imagePath": paths[0]})
                    if hasattr(self, "bg_picker"):
                        self.bg_picker._pick(paths[0])
                    return
            self.engine.set_effect_ui(mode, True)

    def _toggled(self, eid: str, on: bool):
        self.engine.set_effect_ui(eid, on)

    def _param_changed(self, eid: str, params: dict):
        # params are remembered even while the effect is off
        self.engine.state.set_effect(eid, None, params)

    def _mirror(self, on: bool):
        self.preview.mirror = on
        self.engine.state.set_camera_option("mirror_preview", on)
        self.preview.update()

    def _camera_props(self):
        if self.engine.video and not self.engine.video.capture.show_settings():
            self.engine.notify(tr("Camera properties are only available for DirectShow cameras on Windows."), "info")

    def _set_compare(self, on: bool):
        self.compare = on
        self.bridge.want_raw = on

    # ------------------------------------------------------------- audio
    def _build_audio(self, section: str):
        panel = SectionPanel()
        self.panels[section] = panel
        is_mic = section == catalog.MICROPHONE
        sw = self._section_header(panel, section, "Microphone" if is_mic else "Speakers")
        if is_mic:
            self.mic_master = sw
        else:
            self.spk_master = sw
        combo = panel_combo()
        combo.currentIndexChanged.connect(lambda i, s=section, c=combo: self._audio_selected(s, c))
        box = QWidget()
        bl = QVBoxLayout(box)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(label("Source" if is_mic else "Output", "Muted"))
        bl.addWidget(combo)
        if is_mic:
            self.mic_combo = combo
            self.meter_in = LevelMeter(accent=self.c["ok"], track=self.c["track"])
            self.meter_out = LevelMeter(accent=self.c["accent"], track=self.c["track"])
            bl.addWidget(label("Input level", "Faint"))
            bl.addWidget(self.meter_in)
            bl.addWidget(label("Output level (with effects)", "Faint"))
            bl.addWidget(self.meter_out)
            test = QPushButton("  " + tr("Test your microphone"))
            test.setIcon(icons.icon("record", self.c["accent"], 14))
            test.clicked.connect(self.openMicTest.emit)
        else:
            self.spk_combo = combo
            test = QPushButton("  " + tr("Test your speakers"))
            test.setIcon(icons.icon("play", self.c["text"], 14))
            test.clicked.connect(self.openSpeakerTest.emit)
        bl.addWidget(test)
        self.__dict__[f"{section}_route_label"] = label("", "Faint", wrap=True)
        bl.addWidget(self.__dict__[f"{section}_route_label"])
        panel.add(box)
        sec = self.engine.state.section(section)
        for spec in catalog.effects_for(section):
            card = EffectCard(spec, sec["effects"][spec.id], self.c)
            card.toggled.connect(self._toggled)
            card.paramsChanged.connect(self._param_changed)
            panel.add(card)
            self.cards[spec.id] = card
        panel.finish()
        self.stack.addWidget(panel)
        self._fill_audio(section)

    def _fill_audio(self, section: str):
        from ..audio import devices as ad
        combo = self.mic_combo if section == catalog.MICROPHONE else self.spk_combo
        self._building = True
        combo.clear()
        kind = "input" if section == catalog.MICROPHONE else "output"
        try:
            devs = [d for d in ad.list_devices(kind) if not d.is_virtual]
        except Exception:  # noqa: BLE001
            devs = []
        if not devs:
            combo.addItem(tr("No device found"), None)
        for d in devs:
            combo.addItem(d.name + (f"  ({tr('default')})" if d.is_default else ""), d.id)
        sel = self.engine.state.section(section)["device"]
        combo.setCurrentIndex(max(0, combo.findData(sel)))
        fit_combo_popup(combo)
        self._building = False

    def _audio_selected(self, section: str, combo: QComboBox):
        if self._building:
            return
        did = combo.currentData()
        if did:
            self.engine.set_active_device("microphone" if section == catalog.MICROPHONE else "speaker", did)

    # ------------------------------------------------------------ events
    def _on_frame(self, img: QImage, raw: QImage):
        if self.compare and not raw.isNull():
            self.preview.set_image(raw)
        else:
            self.preview.set_image(img)

    def _on_event(self, topic: str, payload):
        if topic.startswith("effects:"):
            section = topic.split(":", 1)[1]
            effs = payload or {}
            for eid, vals in effs.items():
                if eid in self.cards:
                    self.cards[eid].set_values(vals)
            if section == catalog.CAMERA:
                cur = next((e for e in ("background_blur", "background_replace", "background_remove")
                            if effs.get(e, {}).get("enabled")), "off")
                self.vb_seg.set_current(cur)
                for eid, card in self.vb_cards.items():
                    card.setVisible(eid == cur)
                    if eid in effs:
                        vals = dict(effs[eid])
                        vals["enabled"] = True
                        card.set_values(vals)
        elif topic.startswith("section:"):
            s = topic.split(":", 1)[1]
            sw = {catalog.CAMERA: self.cam_master, catalog.MICROPHONE: self.mic_master,
                  catalog.SPEAKER: self.spk_master}[s]
            sw.blockSignals(True)
            sw.setChecked(bool(payload))
            sw.blockSignals(False)
        elif topic == "device:microphone":
            self._fill_audio(catalog.MICROPHONE)
        elif topic == "device:speaker":
            self._fill_audio(catalog.SPEAKER)
        elif topic == "camera:opened":
            self._fill_resolutions()

    def refresh_devices(self):
        self._fill_cameras()
        self._fill_audio(catalog.MICROPHONE)
        self._fill_audio(catalog.SPEAKER)

    def _tick(self):
        e = self.engine
        if e.mic_route is not None:
            self.meter_in.set_level(e.mic_route.in_level, e.mic_route.in_peak)
            self.meter_out.set_level(e.mic_route.out_level)
            out = e.mic_route.output_device
            self.microphone_route_label.setText(
                tr("Processed audio → {device}", device=out.name) if out
                else tr("Virtual microphone not found — see Settings › Virtual devices"))
        if e.speaker_route is not None:
            inp = e.speaker_route.input_device
            self.speaker_route_label.setText(
                tr("Listening on {device}", device=inp.name) if inp
                else tr("No virtual speaker device — see Settings › Virtual devices"))
        if e.video is not None:
            st = e.video.stats
            cap = e.video.capture
            parts = []
            if cap.is_open:
                parts.append(f"{cap.width}×{cap.height}")
            parts.append(f"{st['outFps']:.0f} fps")
            parts.append(f"{st['procMs']:.0f} ms")
            self.info_chip.setText("  " + tr("·  ").join(parts))
            self.info_chip.adjustSize()
            if cap.error and not cap.is_open:
                self.preview.clear(tr(cap.error))
            # sustained frame drops -> suggest lighter settings (like the original's GPU load warning)
            import time as _t
            problems = frame_rate_problems(
                cap.fps or 30, cap.measured_fps, st["outFps"],
                int(e.video.framegen.get("multiplier", 2)) if e.video.framegen else 1) if cap.is_open else set()
            slow = "effects" in problems
            self._slow_ticks = (getattr(self, "_slow_ticks", 0) + 1) if slow else 0
            # the camera itself sending fewer frames than it was opened at: said once a session,
            # since nothing in the application changes it
            self._dim_ticks = (getattr(self, "_dim_ticks", 0) + 1) if "camera" in problems else 0
            if self._dim_ticks > 150 and not getattr(self, "_camera_rate_told", False):
                self._camera_rate_told = True
                e.notify(tr("The camera is sending {got:.0f} frames a second, not the {want:.0f} it was opened at. "
                            "Webcams slow down in low light: more light, or turning off low-light compensation "
                            "(automatic exposure) in the camera's own settings, brings the rate back. The effects "
                            "are not what limits it.", got=cap.measured_fps, want=cap.fps or 30),
                         "info", "CAMERA_RATE")
            if self._slow_ticks > 90 and _t.time() - getattr(self, "_last_perf_warn", 0) > 120:
                self._last_perf_warn = _t.time()
                self._slow_ticks = 0
                worst = max(e.video.runner.timings.items(), key=lambda kv: kv[1], default=(None, 0))[0]
                hint = (" " + tr("The heaviest effect right now is {effect}.", effect=tr(catalog.BY_ID[worst].label))
                        if worst in catalog.BY_ID else "")
                e.notify(tr("Possible quality loss: effects can't keep up with the camera. Consider disabling some "
                            "effects, using Performance mode or a lower resolution.") + hint, "warning", "PERF_WARNING")
            sr = e.video.runner._effects.get("video_super_resolution")
            if sr is not None and "video_super_resolution" in e.video.runner.enabled_ids and \
                    getattr(sr, "passthrough", False) and not getattr(self, "_vsr_warned", False):
                self._vsr_warned = True
                e.notify(tr("No higher resolution available: the camera already matches or exceeds the selected "
                            "Video super resolution output."), "info", "VSR_PASSTHROUGH")
        self._show_engines()
        self._show_nvidia()
        from ..core import inference
        self.status_chip.setText(tr("Open models: {backend}", backend=inference.describe_backend()))

    def _show_nvidia(self) -> None:
        """Whether NVIDIA's engine is running, in view at all times on this page."""
        short, full, kind = nvidia_engine_status(self.engine)
        text = full if len(full) <= 110 else full[:107] + "…"
        obj = {"ready": "NvidiaReady", "busy": "NvidiaBusy", "failed": "NvidiaFailed"}.get(kind, "NvidiaOff")
        if (text, obj) != getattr(self, "_nvidia_shown", None):
            self._nvidia_shown = (text, obj)
            self.nvidia_chip.setText(text)
            self.nvidia_chip.setToolTip(full)
            self.nvidia_chip.setObjectName(obj)
            self.nvidia_chip.style().unpolish(self.nvidia_chip)
            self.nvidia_chip.style().polish(self.nvidia_chip)

    def _show_engines(self):
        """Each enabled effect's card says which engine processed it (NVIDIA's original model or
        OpenBroadcast's, and why OpenBroadcast's if NVIDIA's was chosen)."""
        e = self.engine
        found: dict = {}
        for route in (e.mic_route, e.speaker_route):
            if route is not None:
                try:
                    active = set(route.chain.active_ids)
                    found.update({k: v for k, v in route.chain.backend_info().items() if k in active})
                except Exception:  # noqa: BLE001
                    pass
        if e.video is not None:
            try:
                found.update(e.video.runner.engine_info())
                fg = e.video.framegen_engine_info()
                if fg:
                    found["video_frame_generation"] = fg
            except Exception:  # noqa: BLE001
                pass
        for eid, card in list(self.cards.items()) + list(getattr(self, "vb_cards", {}).items()):
            card.set_engine(found.get(eid))
