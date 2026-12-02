import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    qapp = QApplication.instance() or QApplication([])
    yield qapp
    # Tear Qt down while Python is still fully alive. Left to interpreter shutdown, widgets are
    # destroyed after Python has begun finalising, which crashed the test process after every
    # test had passed (a bus error on Linux, a failed exit on Windows).
    for w in qapp.topLevelWidgets():
        w.close()
        w.deleteLater()
    qapp.processEvents()
    if hasattr(qapp, "shutdown"):
        qapp.shutdown()


@pytest.fixture
def engine(tmp_path):
    from openbroadcast.core.engine import Engine
    from openbroadcast.core.state import StateStore
    e = Engine(StateStore(tmp_path / "s.json", autosave=False), enable_audio=False, enable_video=False)
    yield e
    e.stop()


def test_main_window_builds(app, engine, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    from openbroadcast.ui.main_window import MainWindow
    e = engine
    e.state.update_settings(show_walkthrough=False, gateway_enabled=False, setup_completed=True)
    w = MainWindow(e, start_minimized=True)
    w.live._tick()
    for i in range(3):
        w.go(i)
    # toggling an effect card updates state, and state changes update the card
    w.live.cards["vignette"].switch.setChecked(True)
    w.live.cards["vignette"].switch.toggled.emit(True)
    assert e.state.effect("vignette")["enabled"]
    w.live._vb_mode("background_blur")
    assert e.state.effect("background_blur")["enabled"]
    w.live._vb_mode("off")
    assert not e.state.effect("background_blur")["enabled"]
    w.quitting = True
    w.hotkeys.stop()
    w.close()
    w.deleteLater()


def test_dialogs_build(app, engine):
    from openbroadcast.ui import theme
    from openbroadcast.ui.dialogs import ModelsDialog, WalkthroughDialog
    c = theme.palette("dark")
    walk = WalkthroughDialog(engine, c)
    walk._go(1)
    models = ModelsDialog(c)
    for d in (walk, models):
        d.close()
        d.deleteLater()


def test_setup_wizard_walks_through_and_saves_the_choice(app, engine, monkeypatch, tmp_path):
    """The setup shows this computer, asks for the mode, and records it only when finished."""
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "amd")
    monkeypatch.setenv("OPENBROADCAST_COMPAT_DIR", str(tmp_path / "compat"))
    from openbroadcast.core import modes
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    assert w.report.path == "amd"
    assert any("compatibility layer is missing" in p for p in w.report.problems)
    w._go(1)
    checked = w.mode_group.checkedButton().property("mode")
    assert checked == modes.NVIDIA_PREFERRED                # the recommended, primary choice
    w.mode_group.buttons()[2].setChecked(True)              # open models only
    w._go(1)
    assert w.stack.currentIndex() == 3                      # components skipped for open models
    assert engine.state.setting("inference_mode") == modes.OPEN_ONLY
    assert not engine.state.setting("setup_completed")
    w._go(1)
    assert engine.state.setting("setup_completed") is True


def test_closing_the_setup_changes_nothing(app, engine):
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    before = engine.state.settings()
    w = SetupWizard(engine, theme.palette("dark"))
    w._go(1)
    w.reject()
    assert engine.state.settings() == before


def test_validation_dialog_builds(app, engine, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path))
    from openbroadcast.ui import theme
    from openbroadcast.ui.validation_dialog import ValidationDialog
    d = ValidationDialog(engine, theme.palette("dark"))
    assert d.start.isEnabled() and not d.report.isEnabled()
    d.reject()


def _wait(app, cond, timeout=20.0):
    import time
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    assert cond()


def test_setup_components_verify_configure_and_set_up_in_one_pass(app, engine, monkeypatch, tmp_path):
    """On an AMD GPU the components page proves the runtime it finds and saves it, says why the
    Audio Effects installer is not offered, and one button installs the rest."""
    import hashlib
    from openbroadcast.setup import components
    from openbroadcast.setup import nvidia_runtimes as nvrt
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "amd")
    monkeypatch.setenv("OPENBROADCAST_COMPAT_DIR", str(tmp_path / "compat"))
    for v in ("HIP_PATH", "CUDA_PATH", "NVAFX_SDK_DIR", "NV_VIDEO_EFFECTS_PATH", "NV_AR_SDK_PATH",
              "OPENBROADCAST_NVIDIA_AFX", "OPENBROADCAST_NVIDIA_VFX", "OPENBROADCAST_NVIDIA_AR"):
        monkeypatch.delenv(v, raising=False)
    files = {"NVVideoEffects.dll": b"lib", "models/SR_2x_con_86.engine.trtpkg": b"model"}
    man = {k: [{"version": "0.7.6", "build": "Ampere", "main": main, "installer": {},
                "files": ({n: [hashlib.sha256(b).hexdigest(), len(b)] for n, b in files.items()}
                          if k == "vfx" else {})}]
           for k, main in (("afx", "NVAudioEffects.dll"), ("vfx", "NVVideoEffects.dll"), ("ar", "nvARPose.dll"))}
    monkeypatch.setattr(nvrt, "manifest", lambda: man)
    monkeypatch.setattr(nvrt, "_user_folders", lambda: [])
    monkeypatch.setattr(nvrt, "_drives", lambda: [tmp_path / "drive"])
    vfx = tmp_path / "drive" / "maxine" / "video" / "vfx"
    for n, b in files.items():
        (vfx / n).parent.mkdir(parents=True, exist_ok=True)
        (vfx / n).write_bytes(b)
    calls = []

    def fake_hip(progress=None, cancelled=None):
        calls.append("hip")
        d = tmp_path / "home" / "runtimes" / "hip"
        (d / "bin").mkdir(parents=True, exist_ok=True)
        return d

    def fake_nvdisasm(progress=None, cancelled=None):
        calls.append("nvdisasm")
        exe = tmp_path / "home" / "tools" / "nvdisasm" / "bin" / "nvdisasm.exe"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"MZ")
        return exe
    monkeypatch.setattr(components, "install_hip", fake_hip)
    monkeypatch.setattr(nvrt, "install_nvdisasm", fake_nvdisasm)
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    w._go(1)
    w._go(1)
    assert w.stack.currentIndex() == 2
    _wait(app, lambda: w._verified and not w._busy)
    # proven, then copied into this user's own folder (other users may change C:\maxine), and the
    # copy is what is saved and used
    private = nvrt.private_dir("vfx")
    assert Path(engine.state.setting("nvidia_vfx_dir")) == private.resolve()
    assert (private / "NVVideoEffects.dll").read_bytes() == b"lib"
    assert "every file verified" in w.comp_rows["vfx"].text()
    assert "RTX" in w.comp_rows["afx"].text()                                  # not offered, and why
    assert w._plan()[:2] == ["hip", "nvdisasm"] and "afx" not in w._plan()
    assert w.auto_btn.isEnabled()
    w._auto_setup()
    _wait(app, lambda: calls[:2] == ["hip", "nvdisasm"] and w._verified and not w._busy)
    assert engine.state.setting("hip_dir") and engine.state.setting("nvdisasm_path").endswith("nvdisasm.exe")
    w.reject()


def test_mic_test_listens_live_and_the_effects_switch_chooses_what_is_heard(app, engine, monkeypatch):
    from types import SimpleNamespace
    from openbroadcast.audio import engine as audio_engine
    from openbroadcast.ui import theme
    from openbroadcast.ui.dialogs import MicTestDialog
    opened = []

    class _Stream:
        def stop(self):
            opened.append("stopped")

        def close(self):
            pass
    monkeypatch.setattr(audio_engine, "open_stream", lambda kind, dev, cb, ch: opened.append(kind) or _Stream())
    route = SimpleNamespace(running=True, taps=[], chain=SimpleNamespace(active_ids=[], latency=0))
    monkeypatch.setattr(engine, "mic_route", route, raising=False)
    d = MicTestDialog(engine, theme.palette("dark"))
    assert d.listen.isEnabled() and d.monitor.tap in route.taps
    d._toggle_listen()
    assert opened == ["output"] and d.monitor.active and "headphones" in d.listen_note.text()
    d.fx.setChecked(False)
    assert d.monitor.use_processed is False
    d._toggle_listen()
    assert not d.monitor.active and d.listen_note.text() == ""
    d.close()
    assert d.monitor.tap not in route.taps and d.recorder.tap not in route.taps
    d.deleteLater()


def test_a_long_device_name_does_not_push_the_live_panel_off_screen(app, engine, monkeypatch):
    """A Windows device name such as "Speakers (Realtek(R) Audio) - Digital Output (...)" made the
    drop-down ask for more width than the fixed-width panel has, which cut off its right side (the
    Effects switch and every effect's toggle)."""
    from types import SimpleNamespace
    from openbroadcast.audio import devices as ad
    from openbroadcast.core import catalog
    long_name = "Speakers (Realtek(R) Audio) - Digital Output (High Definition Audio Device) " * 2
    dev = SimpleNamespace(name=long_name, is_virtual=False, is_default=True, id="dev1")
    monkeypatch.setattr(ad, "list_devices", lambda kind: [dev])
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    from openbroadcast.ui.main_window import MainWindow
    engine.state.update_settings(show_walkthrough=False, gateway_enabled=False, setup_completed=True)
    w = MainWindow(engine, start_minimized=True)
    try:
        for combo in (w.live.spk_combo, w.live.mic_combo):
            assert combo.minimumSizeHint().width() < 300
            assert combo.itemData(0, 3) == combo.itemText(0)            # the full name as a tooltip
        panel = w.live.panels[catalog.SPEAKER]
        assert panel.minimumSizeHint().width() <= 440
    finally:
        w.quitting = True
        w.hotkeys.stop()
        w.close()
        w.deleteLater()
