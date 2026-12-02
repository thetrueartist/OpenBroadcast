import os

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
