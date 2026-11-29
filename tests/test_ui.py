import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_main_window_builds(app, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    from openbroadcast.core.engine import Engine
    from openbroadcast.core.state import StateStore
    from openbroadcast.ui.main_window import MainWindow
    e = Engine(StateStore(tmp_path / "s.json", autosave=False), enable_audio=False, enable_video=False)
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


def test_dialogs_build(app, tmp_path):
    from openbroadcast.core.engine import Engine
    from openbroadcast.core.state import StateStore
    from openbroadcast.ui import theme
    from openbroadcast.ui.dialogs import ModelsDialog, WalkthroughDialog
    e = Engine(StateStore(tmp_path / "s.json", autosave=False), enable_audio=False, enable_video=False)
    c = theme.palette("dark")
    WalkthroughDialog(e, c)._go(1)
    ModelsDialog(c)
