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


def test_a_slow_camera_is_not_put_down_to_the_effects():
    """A webcam in a dark room sent 12.5 frames a second where it was opened at 30; the effects
    took 17 ms a frame and passed on every one, and the application said every two minutes that
    they could not keep up with the camera."""
    from openbroadcast.ui.live_page import frame_rate_problems as problems
    assert problems(30, 12.5, 12.4) == {"camera"}                 # the hardware reports' case
    assert problems(30, 30.0, 29.5) == set()
    assert problems(30, 25.0, 25.0) == set()                      # a 25 fps camera opened "at 30" is fine
    assert problems(30, 30.0, 12.0) == {"effects"}                # frames the camera sent are dropped
    assert problems(30, 12.5, 6.0) == {"camera", "effects"}
    assert problems(30, 0.0, 29.0) == set()                       # the camera's rate not measured yet
    assert problems(30, 0.0, 10.0) == {"effects"}
    assert problems(30, 30.0, 58.0, multiplier=2) == set()        # frame generation doubles what goes out
    assert problems(30, 30.0, 31.0, multiplier=2) == {"effects"}
    assert problems(30, 30.0, 0.0) == set()                       # nothing has gone out yet


def test_video_noise_removal_is_a_choice_of_two_not_a_slider(app):
    """NVIDIA's Denoising has a weak and a strong model and nothing between: the card offers Low
    and High, Low selected (NVIDIA's default), and a click sends the model's own value."""
    from openbroadcast.core import catalog
    from openbroadcast.ui import theme
    from openbroadcast.ui.widgets import EffectCard, Segmented, SliderRow
    colors = theme.palette("dark")
    spec = catalog.BY_ID["video_noise_removal"]
    card = EffectCard(spec, {"enabled": True, **spec.defaults()}, colors)
    assert not card.findChildren(SliderRow)
    seg = card.findChildren(Segmented)[0]
    chosen = lambda: [k for k, b in seg.buttons.items() if b.isChecked()]   # noqa: E731
    assert list(seg.buttons) == ["0.0", "1.0"] and [b.text() for b in seg.buttons.values()] == ["Low", "High"]
    assert chosen() == ["0.0"]
    sent = []
    card.paramsChanged.connect(lambda eid, params: sent.append((eid, params)))
    seg.buttons["1.0"].click()
    assert sent == [("video_noise_removal", {"strength": 1.0})]
    card.editors["strength"](0.2)
    assert chosen() == ["0.0"]
    card.editors["strength"](0.6)                      # a value saved by an earlier version: the nearer
    assert chosen() == ["1.0"]
    card.editors["strength"](0.5)                      # halfway is the strong model, as NVIDIA's runtime takes it
    assert chosen() == ["1.0"]
    card.editors["strength"](0.49)
    assert chosen() == ["0.0"]
    blur_spec = catalog.BY_ID["background_blur"]
    blur = EffectCard(blur_spec, {"enabled": True, **blur_spec.defaults()}, colors)
    assert blur.findChildren(SliderRow)                # a strength NVIDIA takes any value of stays a slider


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


def test_an_added_background_can_be_removed_from_the_list_but_a_built_in_one_cannot(app, engine, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    import numpy as np
    import cv2
    from openbroadcast.core import backgrounds
    from openbroadcast.ui.main_window import MainWindow
    mine = tmp_path / "mine.png"
    cv2.imwrite(str(mine), np.zeros((40, 60, 3), np.uint8))
    shipped = tmp_path / "shipped.png"                           # stands in for a built-in background
    cv2.imwrite(str(shipped), np.full((40, 60, 3), 90, np.uint8))
    monkeypatch.setattr(backgrounds, "builtin_paths", lambda: [str(shipped)])
    e = engine
    e.state.update_settings(show_walkthrough=False, gateway_enabled=False, setup_completed=True,
                            background_images=[str(mine)])
    w = MainWindow(e, start_minimized=True)
    picker = w.live.bg_picker
    builtin = backgrounds.builtin_paths()
    assert str(mine) in picker.buttons and builtin and builtin[0] in picker.buttons
    picker._pick(str(mine))
    assert e.state.effect("background_replace")["imagePath"] == str(mine)
    picker.remove(builtin[0])                                   # not removable
    assert builtin[0] in picker.buttons
    picker.remove(str(mine))
    assert str(mine) not in picker.buttons and e.state.setting("background_images", []) == []
    assert e.state.effect("background_replace")["imagePath"] == builtin[0]   # no longer the removed one
    assert mine.is_file()                                       # the file itself is the user's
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


def test_the_hardware_test_pauses_nvidias_effects_and_exports_in_the_background(app, engine, tmp_path, monkeypatch):
    """The test measures the GPU alone: the application's NVIDIA workers are ended for it and
    started again when it ends, however it ends. The export does not run in the interface's thread."""
    import threading
    import time
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path))
    from openbroadcast.ui import theme, validation_dialog
    from openbroadcast.ui.validation_dialog import ValidationDialog
    order = []
    monkeypatch.setattr(engine, "pause_effects", lambda why: order.append(("pause", why)), raising=False)
    monkeypatch.setattr(engine, "resume_effects", lambda: order.append(("resume",)), raising=False)

    class Run:
        state: dict = {}

        def __init__(self, root, settings, log=None, **k):
            self.root = root

        def run(self, cancelled=None):
            order.append(("test",))
            raise RuntimeError("the test itself went wrong")
    monkeypatch.setattr(validation_dialog.runner, "Run", Run)
    d = ValidationDialog(engine, theme.palette("dark"))
    done = []
    d.finished_run.connect(lambda: done.append(1))
    d._run(fresh=False)
    _wait(app, lambda: done)
    assert order == [("pause", "paused while the hardware test runs"), ("test",), ("resume",)]
    assert "the test itself went wrong" in d.out.toPlainText()

    d.root.mkdir(parents=True, exist_ok=True)
    (d.root / "report.md").write_text("# report")
    opened, threads = [], []
    release = threading.Event()

    def export(root, progress=None):
        threads.append(threading.current_thread().name)
        progress("the report and the application's logs")
        release.wait(10)
        return root / "hardware-test-export.zip"
    monkeypatch.setattr(validation_dialog.runner, "export", export)
    monkeypatch.setattr(validation_dialog.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    d.share.setEnabled(True)
    t0 = time.monotonic()
    d._export()
    assert time.monotonic() - t0 < 1.0 and not d.share.isEnabled()         # the window is not held up
    d._export()                                                            # a second click starts nothing
    _wait(app, lambda: "Exporting: the report" in d.out.toPlainText())
    assert not d.show_export.isEnabled()
    release.set()
    _wait(app, lambda: d.show_export.isEnabled())
    assert threads == ["hardware-test-export"] and d.share.isEnabled()
    assert "Exported (home folder, user and computer names removed)" in d.out.toPlainText()
    assert opened == []                                                    # no window opens by itself
    d.show_export.click()
    from pathlib import Path
    assert [Path(p) for p in opened] == [d.root]
    d.reject()


def test_preview_pictures_do_not_queue_up_behind_a_busy_interface(app):
    """The camera's thread sent the interface a picture for the preview as a signal each, thirty
    a second and 4 to 6 MB apiece. While the interface's thread was busy (1.1.22's export ran in
    it) they waited in its queue without limit: a minute of that was all the memory the computer
    had, and the computer went down. One picture waits, the latest."""
    import threading
    from types import SimpleNamespace
    import numpy as np
    from openbroadcast.ui.bridge import EngineBridge
    b = EngineBridge(SimpleNamespace(subscribe=lambda fn: None, files=None, video=None))
    b.max_fps = float("inf")                               # every frame: Windows' clock ticks 64 times a second
    shown = []
    b.frame.connect(lambda img, raw: shown.append(img.pixelColor(0, 0).red()))

    def camera(values):
        for v in values:
            b._on_frame(np.full((90, 160, 3), v, np.uint8), None, None)
    t = threading.Thread(target=camera, args=(range(200),))
    t.start()
    t.join()                                               # the interface's thread did nothing meanwhile
    assert shown == [] and b._latest is not None
    app.processEvents()
    assert shown == [199]                                  # one picture came of the two hundred: the last
    assert b._latest is None
    app.processEvents()
    assert shown == [199]                                  # and nothing was waiting behind it
    t = threading.Thread(target=camera, args=([7],))       # the preview goes on
    t.start()
    t.join()
    app.processEvents()
    assert shown == [199, 7]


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
    # the same on every platform: NVIDIA's installers are not offered here (this made-up build list
    # has none; they are test_setup_installs_video_effects_and_ar_with_no_click's subject)
    monkeypatch.setattr(nvrt, "installable", lambda kind, vendor: (False, "not in this test"))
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
    # what was still needed started by itself once the check finished (nothing to press), the
    # small download before the large one
    _wait(app, lambda: calls == ["nvdisasm", "hip"] and w._verified and not w._busy)
    assert engine.state.setting("hip_dir") and engine.state.setting("nvdisasm_path").endswith("nvdisasm.exe")
    assert w.status.text() == "Done."
    assert not w._plan() and not w.auto_btn.isEnabled()
    w.reject()


class _Log(list):
    def __init__(self):
        super().__init__()
        self.downloaders = []


def _video_runtimes(monkeypatch, tmp_path):
    """Made-up pinned Video Effects and AR builds, and stand-ins for NVIDIA's installers that put
    them where NVIDIA's installers do (Program Files). Returns the log of what happened, in order."""
    import hashlib
    import threading
    from openbroadcast.setup import components
    from openbroadcast.setup import nvidia_runtimes as nvrt
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "amd")
    monkeypatch.setenv("OPENBROADCAST_COMPAT_DIR", str(tmp_path / "compat"))
    for v in ("HIP_PATH", "CUDA_PATH", "ProgramFiles", "ProgramFiles(x86)", *nvrt.NVIDIA_ENV.values(),
              *nvrt.APP_ENV.values()):
        monkeypatch.delenv(v, raising=False)
    pf = tmp_path / "Program Files"
    monkeypatch.setenv("ProgramW6432", str(pf))
    files = {"vfx": {"NVVideoEffects.dll": b"vfx lib", "models/SR_2x_con_86.engine.trtpkg": b"vfx model"},
             "ar": {"nvARPose.dll": b"ar lib", "models/AR-con-86.engine.trtpkg": b"ar model"}}
    mains = {"afx": "NVAudioEffects.dll", "vfx": "NVVideoEffects.dll", "ar": "nvARPose.dll"}
    man = {k: [{"version": "1", "build": "Ampere", "main": mains[k], "installer": {},
                "files": {n: [hashlib.sha256(b).hexdigest(), len(b)] for n, b in files.get(k, {}).items()}}]
           for k in mains}
    monkeypatch.setattr(nvrt, "manifest", lambda: man)
    monkeypatch.setattr(nvrt, "_user_folders", lambda: [])
    monkeypatch.setattr(nvrt, "_drives", lambda: [tmp_path / "drive"])
    monkeypatch.setattr(nvrt, "_registry_dirs", lambda kind: [])
    # as on Windows: NVIDIA's Video Effects and AR installers install on any GPU, Audio Effects not
    monkeypatch.setattr(nvrt, "installable", lambda kind, vendor: (kind != "afx", "needs an NVIDIA RTX GPU"))
    import time
    log, lock, fetched = _Log(), threading.Lock(), set()
    downloaders = log.downloaders               # (installer, thread that downloaded it)

    def record(what):
        with lock:
            log.append(what)

    def fetch_installer(kind, progress=None, cancelled=lambda: False):
        exe = tmp_path / "dl" / f"{kind}.exe"
        if kind not in fetched:                      # later calls only check the SHA-256 again
            record(("download", kind))
            downloaders.append((kind, threading.current_thread().name))
            time.sleep(0.1)                          # a download takes a while
            exe.parent.mkdir(parents=True, exist_ok=True)
            exe.write_bytes(b"installer")
            fetched.add(kind)
        return exe

    def run_installer(path):                         # NVIDIA's installer, accepted by the user
        kind = path.stem
        record(("open", kind))
        for n, b in files[kind].items():
            f = pf / nvrt.PROGRAM_FILES[kind] / n
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b)
        return 0

    def install_hip(progress=None, cancelled=lambda: False):
        record(("download", "hip"))
        d = tmp_path / "home" / "runtimes" / "hip"
        (d / "bin").mkdir(parents=True, exist_ok=True)
        return d

    def install_nvdisasm(progress=None, cancelled=lambda: False):
        record(("download", "nvdisasm"))
        exe = tmp_path / "home" / "tools" / "nvdisasm" / "bin" / "nvdisasm.exe"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"MZ")
        return exe
    log.files = files
    monkeypatch.setattr(nvrt, "fetch_installer", fetch_installer)
    monkeypatch.setattr(nvrt, "run_installer", run_installer)
    monkeypatch.setattr(components, "install_hip", install_hip)
    monkeypatch.setattr(nvrt, "install_nvdisasm", install_nvdisasm)
    return log, pf


def test_setup_installs_video_effects_and_ar_with_no_click(app, engine, monkeypatch, tmp_path):
    """Video Effects and AR: downloaded, installed by NVIDIA's own installers, found, checked and
    saved, with nothing to do in OpenBroadcast but press Next; NVIDIA's installers are downloaded
    first and each opens as soon as it has downloaded, before the long downloads."""
    from openbroadcast.setup import nvidia_runtimes as nvrt
    log, pf = _video_runtimes(monkeypatch, tmp_path)
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    w._go(1)
    notes = " ".join(lb.text() for lb in w.stack.widget(1).findChildren(type(w.status)))
    assert "unpacks only the runtime files" in notes and "administrator" in notes   # said beforehand
    assert "outside NVIDIA's licence" in notes
    w._go(1)
    assert not w.next.isEnabled()                    # the page cannot be left while it works
    _wait(app, lambda: w._auto_started and not w._running and w._verified and not w._busy)
    downloads = [k for what, k in log if what == "download"]
    assert downloads == ["vfx", "ar", "nvdisasm", "hip"]
    # each installer downloaded once, by the download thread; opening it only checks it again
    assert log.downloaders == [("vfx", "setup-downloads"), ("ar", "setup-downloads")]
    assert [k for what, k in log if what == "open"] == ["vfx", "ar"]
    for k in ("vfx", "ar"):
        assert log.index(("open", k)) > log.index(("download", k))
        where = (pf / nvrt.PROGRAM_FILES[k]).resolve()
        assert Path(engine.state.setting(f"nvidia_{k}_dir")) == where           # used where installed
        assert "every file verified" in w.comp_rows[k].text()
        assert not (tmp_path / "dl" / f"{k}.exe").exists()                      # installed: not kept
    assert w.status.text() == "Done." and not w._plan() and w.next.isEnabled()
    assert "RTX" in w.comp_rows["afx"].text()
    w.reject()


def test_stop_ends_the_setup_and_it_does_not_restart_by_itself(app, engine, monkeypatch, tmp_path):
    from openbroadcast.setup import components
    from openbroadcast.setup import nvidia_runtimes as nvrt
    log, _ = _video_runtimes(monkeypatch, tmp_path)

    def slow_hip(progress=None, cancelled=lambda: False):
        log.append(("download", "hip"))
        while not cancelled():
            import time
            time.sleep(0.01)
        raise components.Cancelled()
    monkeypatch.setattr(components, "install_hip", slow_hip)
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    w._go(1)
    w._go(1)
    _wait(app, lambda: ("download", "hip") in log and ("open", "ar") in log)     # both installers ran
    assert w.auto_btn.text() == "Stop" and w.auto_btn.isEnabled()
    w.auto_btn.click()
    _wait(app, lambda: not w._running and w._verified and not w._busy)
    assert "stopped" in w.status.text()
    assert w._plan() == ["hip"] and w.auto_btn.text() == "Set up automatically" and w.auto_btn.isEnabled()
    assert engine.state.setting("nvidia_vfx_dir") and engine.state.setting("nvidia_ar_dir")
    assert log.count(("download", "hip")) == 1                  # not started again by itself
    # a later check is not stopped by that Stop (hashes not remembered, so they are computed again)
    nvrt._cache_file().unlink(missing_ok=True)
    w._verified = False
    w._verify_all()
    _wait(app, lambda: w._verified and not w._busy)
    assert all("every file verified" in w.comp_rows[k].text() for k in ("vfx", "ar")), w.comp_rows["vfx"].text()
    w.reject()


def test_a_declined_windows_prompt_is_said_plainly(app, engine, monkeypatch, tmp_path):
    from openbroadcast.setup import nvidia_runtimes as nvrt
    log, _ = _video_runtimes(monkeypatch, tmp_path)

    def declined(path):
        e = OSError(22, "The operation was canceled by the user")
        e.winerror = 1223
        raise e
    monkeypatch.setattr(nvrt, "run_installer", declined)
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    w._go(1)
    w._go(1)
    _wait(app, lambda: w._auto_started and not w._running and w._verified and not w._busy)
    assert "NVIDIA Video Effects: Windows' permission prompt was declined" in w.status.text()
    assert "NVIDIA AR: Windows' permission prompt was declined" in w.status.text()
    assert w._plan() == ["vfx", "ar"] and w.auto_btn.isEnabled()          # one press tries again
    assert not engine.state.setting("nvidia_vfx_dir")
    w.reject()


def test_a_setup_finished_by_an_older_version_is_offered_once_more(app, engine, monkeypatch):
    from openbroadcast.core import modes
    from openbroadcast.ui import setup_wizard
    old = {"setup_completed": True, "setup_revision": 0, "inference_mode": modes.NVIDIA_PREFERRED,
           "nvidia_vfx_dir": "", "nvidia_ar_dir": ""}
    assert setup_wizard.needs_setup_again(old)
    assert not setup_wizard.needs_setup_again({**old, "inference_mode": modes.OPEN_ONLY})
    assert not setup_wizard.needs_setup_again({**old, "setup_completed": False})   # first run instead
    assert not setup_wizard.needs_setup_again({**old, "nvidia_vfx_dir": "C:/a", "nvidia_ar_dir": "C:/b"})
    assert not setup_wizard.needs_setup_again({**old, "setup_revision": setup_wizard.SETUP_REVISION})
    from types import SimpleNamespace
    from openbroadcast.ui.main_window import MainWindow
    opened = []
    engine.state.update_settings(**old, show_walkthrough=False)
    mw = SimpleNamespace(engine=engine, _open_setup=lambda: opened.append(1))
    MainWindow._first_run(mw)
    MainWindow._first_run(mw)
    assert opened == [1]                                        # offered once, not at every start
    assert engine.state.setting("setup_revision") == setup_wizard.SETUP_REVISION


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


def test_the_mic_test_stops_listening_when_dismissed_with_escape(app, engine, monkeypatch):
    """Esc ends the dialog through reject(), which has no close event: the microphone must still
    stop playing on the speakers and be let go."""
    from types import SimpleNamespace
    from openbroadcast.audio import engine as audio_engine
    from openbroadcast.ui import theme
    from openbroadcast.ui.dialogs import MicTestDialog

    class _Stream:
        def stop(self):
            pass

        def close(self):
            pass
    monkeypatch.setattr(audio_engine, "open_stream", lambda kind, dev, cb, ch: _Stream())
    route = SimpleNamespace(running=True, taps=[], chain=SimpleNamespace(active_ids=[], latency=0))
    monkeypatch.setattr(engine, "mic_route", route, raising=False)
    d = MicTestDialog(engine, theme.palette("dark"))
    d._toggle_listen()
    assert d.monitor.active
    d.reject()                                       # what Esc does
    assert not d.monitor.active and route.taps == []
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


def _packages(monkeypatch, tmp_path):
    """As _video_runtimes, with NVIDIA's Video Effects and AR packages unpackable (stand-ins for
    nvidia_runtimes.licence and .extract; tests/test_packages.py covers the real ones)."""
    from openbroadcast.setup import nvidia_runtimes as nvrt
    log, pf = _video_runtimes(monkeypatch, tmp_path)
    man = nvrt.manifest()
    for k in ("vfx", "ar"):
        man[k][0]["package"] = {"stand-in": True}
    monkeypatch.setattr(nvrt, "run_installer", lambda path: pytest.fail(f"an installer ran: {path}"))
    licence_sha = "ab" * 32                       # the same licence in both packages, as NVIDIA ships them

    def licence(kind):
        assert ("download", kind) in log          # read from the downloaded package
        return "NVIDIA SOFTWARE LICENSE AGREEMENT\n1. LICENSE", licence_sha

    def extract(kind, progress=None, cancelled=lambda: False):
        log.append(("unpack", kind))
        nvrt.fetch_installer(kind)
        dest = nvrt.private_dir(kind)
        for n, b in log.files[kind].items():
            (dest / n).parent.mkdir(parents=True, exist_ok=True)
            (dest / n).write_bytes(b)
        return nvrt.verify(kind, dest)
    monkeypatch.setattr(nvrt, "licence", licence)
    monkeypatch.setattr(nvrt, "extract", extract)
    return log, licence_sha


def test_video_effects_and_ar_are_unpacked_after_one_licence_without_any_installer(app, engine, monkeypatch,
                                                                                   tmp_path):
    """No installer, no administrator rights: NVIDIA's licence is shown once (both packages carry the
    same one), then both runtimes are unpacked into this user's folder, checked and used."""
    from openbroadcast.setup import nvidia_runtimes as nvrt
    log, licence_sha = _packages(monkeypatch, tmp_path)
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    asked = []
    w.licence_prompt = lambda kind, text: asked.append((kind, text.splitlines()[0])) or True
    w._go(1)
    w._go(1)
    _wait(app, lambda: w._auto_started and not w._running and w._verified and not w._busy)
    assert asked == [("vfx", "NVIDIA SOFTWARE LICENSE AGREEMENT")]
    assert [k for what, k in log if what == "unpack"] == ["vfx", "ar"]
    for k in ("vfx", "ar"):
        assert Path(engine.state.setting(f"nvidia_{k}_dir")) == nvrt.private_dir(k).resolve()
        assert "every file verified" in w.comp_rows[k].text()
    assert licence_sha in engine.state.setting("nvidia_licences_accepted")
    assert w.status.text() == "Done." and not w._plan()
    w.reject()


def test_a_declined_licence_sets_nothing_up(app, engine, monkeypatch, tmp_path):
    log, _ = _packages(monkeypatch, tmp_path)
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    w.licence_prompt = lambda kind, text: False
    w._go(1)
    w._go(1)
    _wait(app, lambda: w._auto_started and not w._running and w._verified and not w._busy)
    assert not [k for what, k in log if what == "unpack"]
    assert "NVIDIA Video Effects: NVIDIA's licence was not accepted" in w.status.text()
    assert w._plan()[:2] == ["vfx", "ar"] and not engine.state.setting("nvidia_vfx_dir")
    assert not engine.state.setting("nvidia_licences_accepted")
    w.reject()


def _ngc_audio(monkeypatch, tmp_path):
    """As _packages, with NVIDIA's Audio Effects runtime available from NGC (stand-ins for the NGC
    steps; tests/test_ngc.py covers the real ones). The three runtimes carry the same licence."""
    import hashlib
    from openbroadcast.setup import nvidia_runtimes as nvrt
    log, licence_id = _packages(monkeypatch, tmp_path)
    afx_files = {"NVAudioEffects.dll": b"afx lib", "models/denoiser_48k.trtpkg": b"afx model"}
    log.files["afx"] = afx_files
    man = nvrt.manifest()
    man["afx"][0]["files"] = {n: [hashlib.sha256(b).hexdigest(), len(b)] for n, b in afx_files.items()}
    man["afx"][0]["ngc"] = {"stand-in": True}
    monkeypatch.setattr(nvrt, "ngc_available", lambda kind: kind == "afx")
    keys = log.keys = []

    def fetch_ngc_package(kind, key, progress=None, cancelled=lambda: False):
        keys.append(key)
        log.append(("download", kind))
        return tmp_path / "afx.zip"

    def ngc_licence(kind):
        return b"%PDF-1.5 NVIDIA SOFTWARE LICENSE AGREEMENT", licence_id

    def install_from_ngc(kind, key, progress=None, cancelled=lambda: False):
        keys.append(key)
        log.append(("unpack", kind))
        dest = nvrt.private_dir(kind)
        for n, b in afx_files.items():
            (dest / n).parent.mkdir(parents=True, exist_ok=True)
            (dest / n).write_bytes(b)
        return nvrt.verify(kind, dest)
    monkeypatch.setattr(nvrt, "fetch_ngc_package", fetch_ngc_package)
    monkeypatch.setattr(nvrt, "ngc_licence", ngc_licence)
    monkeypatch.setattr(nvrt, "install_from_ngc", install_from_ngc)
    return log


def test_audio_effects_come_from_ngc_with_one_key_and_one_licence(app, engine, monkeypatch, tmp_path):
    """No NVIDIA GPU, no installer: the NGC key is asked for once, before anything downloads; the
    licence (the same agreement in all three runtimes) once; Audio Effects is then set up from NGC
    and used. The key is not saved anywhere."""
    from openbroadcast.setup import nvidia_runtimes as nvrt
    log = _ngc_audio(monkeypatch, tmp_path)
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    asked_key, asked_licence = [], []

    def key_prompt():
        asked_key.append(len(log))                     # nothing downloaded yet when asked
        return "nvapi-secret"
    w.ngc_key_prompt = key_prompt
    w.licence_prompt = lambda kind, licence: asked_licence.append(kind) or True
    w._go(1)
    w._go(1)
    assert "afx" in w._plan() and "NGC catalog" in w._verdict_text("afx")        # what the row says
    _wait(app, lambda: w._auto_started and not w._running and w._verified and not w._busy)
    assert asked_key == [0] and len(asked_licence) == 1
    assert [k for what, k in log if what == "unpack"] == ["afx", "vfx", "ar"]
    assert set(log.keys) == {"nvapi-secret"}
    for k in ("afx", "vfx", "ar"):
        assert Path(engine.state.setting(f"nvidia_{k}_dir")) == nvrt.private_dir(k).resolve()
        assert "every file verified" in w.comp_rows[k].text()
    import json
    assert "nvapi-secret" not in json.dumps(engine.state.settings())         # never saved
    assert w.status.text() == "Done." and not w._plan()
    w.reject()


def test_without_an_ngc_key_audio_effects_is_left_out_and_said_so(app, engine, monkeypatch, tmp_path):
    log = _ngc_audio(monkeypatch, tmp_path)
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    w.ngc_key_prompt = lambda: ""
    w.licence_prompt = lambda kind, licence: True
    w._go(1)
    w._go(1)
    _wait(app, lambda: w._auto_started and not w._running and w._verified and not w._busy)
    assert ("download", "afx") not in log and not log.keys
    assert "NVIDIA Audio Effects: no NGC API key was given" in w.status.text()
    assert engine.state.setting("nvidia_vfx_dir") and engine.state.setting("nvidia_ar_dir")
    assert not engine.state.setting("nvidia_afx_dir") and w._plan() == ["afx"]
    w.reject()


def _hosted_audio(monkeypatch, tmp_path, unavailable: str = ""):
    """As _packages, with NVIDIA's Audio Effects runtime from OpenBroadcast's release (stand-ins for
    the release steps; tests/test_hosted.py covers the real ones), and NVIDIA's NGC catalog there as
    the fallback. `unavailable`: why our package cannot be downloaded ("" when it can)."""
    import hashlib
    from openbroadcast.setup import nvidia_runtimes as nvrt
    log, licence_id = _packages(monkeypatch, tmp_path)
    afx_files = {"NVAudioEffects.dll": b"afx lib", "models/denoiser_48k.trtpkg": b"afx model"}
    log.files["afx"] = afx_files
    man = nvrt.manifest()
    man["afx"][0]["files"] = {n: [hashlib.sha256(b).hexdigest(), len(b)] for n, b in afx_files.items()}
    man["afx"][0]["hosted"] = {"stand-in": True}
    monkeypatch.setattr(nvrt, "hosted_available", lambda kind: kind == "afx")
    monkeypatch.setattr(nvrt, "ngc_available", lambda kind: kind == "afx")
    keys = log.keys = []

    def put(kind):
        dest = nvrt.private_dir(kind)
        for n, b in afx_files.items():
            (dest / n).parent.mkdir(parents=True, exist_ok=True)
            (dest / n).write_bytes(b)
        return nvrt.verify(kind, dest)

    def fetch_hosted_package(kind, progress=None, cancelled=lambda: False):
        if unavailable:
            raise nvrt.HostedUnavailable(unavailable, 404)
        log.append(("download", kind))
        return tmp_path / "afx-hosted.zip"

    def hosted_licence(kind):
        assert ("download", kind) in log                 # read from the downloaded package
        return "NVIDIA SOFTWARE LICENSE AGREEMENT\n1. LICENSE", licence_id

    def install_from_hosted(kind, progress=None, cancelled=lambda: False):
        log.append(("unpack", kind))
        return put(kind)

    def fetch_ngc_package(kind, key, progress=None, cancelled=lambda: False):
        keys.append(key)
        log.append(("ngc download", kind))
        return tmp_path / "afx.zip"

    def install_from_ngc(kind, key, progress=None, cancelled=lambda: False):
        keys.append(key)
        log.append(("ngc unpack", kind))
        return put(kind)
    monkeypatch.setattr(nvrt, "fetch_hosted_package", fetch_hosted_package)
    monkeypatch.setattr(nvrt, "hosted_licence", hosted_licence)
    monkeypatch.setattr(nvrt, "install_from_hosted", install_from_hosted)
    monkeypatch.setattr(nvrt, "fetch_ngc_package", fetch_ngc_package)
    monkeypatch.setattr(nvrt, "ngc_licence", lambda kind: (b"%PDF-1.5 NVIDIA SOFTWARE LICENSE AGREEMENT", licence_id))
    monkeypatch.setattr(nvrt, "install_from_ngc", install_from_ngc)
    return log


def test_audio_effects_come_from_our_release_with_no_account_and_no_key(app, engine, monkeypatch, tmp_path):
    """The default on any GPU: NVIDIA's Audio Effects runtime from OpenBroadcast's release. No NGC key
    is asked for, nothing else is offered, NVIDIA's licence is shown once for all three runtimes, and
    all three are set up and used."""
    from openbroadcast.setup import nvidia_runtimes as nvrt
    log = _hosted_audio(monkeypatch, tmp_path)
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    asked_key, offered, asked_licence = [], [], []
    w.ngc_key_prompt = lambda: asked_key.append(1) or "nvapi-unwanted"
    w.hosted_fallback_prompt = lambda kind, why: offered.append(kind) or ("ngc", "nvapi-unwanted")
    w.licence_prompt = lambda kind, licence: asked_licence.append(kind) or True
    w._go(1)
    notes = " ".join(lb.text() for lb in w.stack.widget(1).findChildren(type(w.status)))
    assert "no NVIDIA account" in notes                                  # said beforehand
    w._go(1)
    assert "afx" in w._plan() and "releases" in w._verdict_text("afx") and "NGC" not in w._verdict_text("afx")
    _wait(app, lambda: w._auto_started and not w._running and w._verified and not w._busy)
    assert not asked_key and not offered and len(asked_licence) == 1
    assert [k for what, k in log if what == "unpack"] == ["afx", "vfx", "ar"]
    assert not log.keys and not [x for x in log if x[0].startswith("ngc")]          # NGC never used
    for k in ("afx", "vfx", "ar"):
        assert Path(engine.state.setting(f"nvidia_{k}_dir")) == nvrt.private_dir(k).resolve()
        assert "every file verified" in w.comp_rows[k].text()
    assert w.status.text() == "Done." and not w._plan()
    w.reject()


def test_when_our_package_cannot_be_had_ngc_is_offered_and_used_once_chosen(app, engine, monkeypatch, tmp_path):
    """Never silently: the user is told why our package could not be downloaded and chooses NGC (with
    their own key, asked for only then); the key is used for this setup and not saved."""
    from openbroadcast.setup import nvidia_runtimes as nvrt
    why = "openbroadcast-runtime-afx-1.6.1.2-ampere-r1.zip could not be downloaded (HTTP 404)"
    log = _hosted_audio(monkeypatch, tmp_path, unavailable=why)
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    asked_key, offered = [], []
    w.ngc_key_prompt = lambda: asked_key.append(1) or ""
    w.hosted_fallback_prompt = lambda kind, reason: offered.append((kind, reason)) or ("ngc", "nvapi-secret")
    w.licence_prompt = lambda kind, licence: True
    w._go(1)
    w._go(1)
    _wait(app, lambda: w._auto_started and not w._running and w._verified and not w._busy)
    assert offered == [("afx", why)] and not asked_key                  # asked once, only after it failed
    assert ("ngc unpack", "afx") in log and set(log.keys) == {"nvapi-secret"}
    assert Path(engine.state.setting("nvidia_afx_dir")) == nvrt.private_dir("afx").resolve()
    import json
    assert "nvapi-secret" not in json.dumps(engine.state.settings())         # never saved
    assert w.status.text() == "Done." and not w._plan()
    w.reject()


@pytest.mark.parametrize("answer", [("", ""), ("ngc", ""), ("installer", "")])
def test_declining_the_fallback_leaves_audio_effects_out_and_says_why(app, engine, monkeypatch, tmp_path, answer):
    """No key, or NVIDIA's installer on a GPU it refuses: nothing is set up from anywhere else, the
    reason is said, and the other runtimes are set up as usual."""
    log = _hosted_audio(monkeypatch, tmp_path, unavailable="the package could not be downloaded (HTTP 404)")
    from openbroadcast.ui import theme
    from openbroadcast.ui.setup_wizard import SetupWizard
    w = SetupWizard(engine, theme.palette("dark"))
    w.hosted_fallback_prompt = lambda kind, reason: answer
    w.licence_prompt = lambda kind, licence: True
    w._go(1)
    w._go(1)
    _wait(app, lambda: w._auto_started and not w._running and w._verified and not w._busy)
    assert not log.keys and not [x for x in log if x[0].startswith("ngc")]
    assert "NVIDIA Audio Effects: OpenBroadcast's package could not be downloaded" in w.status.text()
    assert "HTTP 404" in w.status.text()
    assert engine.state.setting("nvidia_vfx_dir") and engine.state.setting("nvidia_ar_dir")
    assert not engine.state.setting("nvidia_afx_dir") and w._plan() == ["afx"]
    w.reject()


def test_the_preview_takes_a_matte_of_bytes_or_of_floats():
    """Background removal's matte reaches the preview as NVIDIA made it (uint8) or as OpenBroadcast's
    segmentation gives it (float 0 to 1): the transparency shown is the same."""
    import numpy as np
    from openbroadcast.ui.widgets import bgr_to_qimage
    frame = np.full((4, 6, 3), 200, np.uint8)
    matte = np.zeros((4, 6), np.uint8)
    matte[:, 3:] = 255
    a = bgr_to_qimage(frame, 0, matte)
    b = bgr_to_qimage(frame, 0, matte.astype(np.float32) / 255.0)
    assert a == b
    assert a.pixelColor(0, 0).alpha() == 0 and a.pixelColor(5, 0).alpha() == 255
