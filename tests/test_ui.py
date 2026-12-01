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
    e.state.update_settings(show_walkthrough=False, gateway_enabled=False)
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
