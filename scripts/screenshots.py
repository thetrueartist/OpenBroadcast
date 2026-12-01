"""Photograph the real application for the README (Linux, offscreen Qt).

    python scripts/screenshots.py docs/screenshots

The app runs its real pipeline, with a throwaway profile and output folder in a temporary directory,
so the real app's settings and files are not touched. The camera is a test clip made from NASA's public-domain astronaut
portrait (scikit-image's `data.astronaut()`), played through OPENBROADCAST_FAKE_CAMERA. If
PulseAudio is running with a source whose name contains "usb_mic" and a sink "desk_speakers"
(`pactl load-module module-null-sink sink_name=desk_speakers` and
`pactl load-module module-virtual-source source_name=usb_mic master=desk_speakers.monitor`), the
microphone hears the VCTK speech sample in compat/testdata. Effects are switched on through the
engine, as the interface does. Banners about the machine taking the pictures (no GPU, no network)
are dismissed before each picture.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs" / "screenshots").resolve()
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("QT_SCALE_FACTOR", "2")
WORK = Path(tempfile.mkdtemp(prefix="ob-shots-"))
# a throwaway profile, so the run never reads or changes the real app's settings
os.environ["OPENBROADCAST_HOME"] = str(WORK / "home")


def demo_clip() -> Path:
    """Six seconds of 1280x720 at 30 fps, slowly panning across the portrait."""
    import cv2
    import numpy as np
    from skimage import data
    clip = WORK / "demo_cam.mp4"
    img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    big = cv2.resize(img, (1280, 1280), interpolation=cv2.INTER_CUBIC)
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for i in range(180):
        y = int(140 + 60 * np.sin(i / 180 * 2 * np.pi))
        out.write(big[y:y + 720])
    out.release()
    return clip


os.environ.setdefault("OPENBROADCAST_FAKE_CAMERA", str(demo_clip()))

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QApplication  # noqa: E402

from openbroadcast import i18n  # noqa: E402
from openbroadcast.branding import APP_NAME, ORG_NAME  # noqa: E402
from openbroadcast.core import backgrounds  # noqa: E402
from openbroadcast.core.engine import Engine  # noqa: E402

try:
    backgrounds.generate()
except Exception as e:  # noqa: BLE001
    print("backgrounds:", e)

videos = WORK / "Videos"               # everything this script writes stays under WORK
(videos / "OpenBroadcast").mkdir(parents=True, exist_ok=True)
engine = Engine()
engine.state.update_settings(show_walkthrough=False, output_folder=str(videos / "OpenBroadcast"),
                             theme=os.environ.get("SHOT_THEME", "dark"))
# SHOT_NVIDIA=1: NVIDIA preferred (here without its runtime, so the cards show the fallback)
engine.state.update_settings(inference_mode="nvidia_preferred" if os.environ.get("SHOT_NVIDIA") else "open_only",
                             setup_completed=True)
i18n.load("en")
app = QApplication(sys.argv)
app.setApplicationName(APP_NAME)
app.setOrganizationName(ORG_NAME)
app.setQuitOnLastWindowClosed(False)
engine.start()

from openbroadcast.ui.main_window import MainWindow  # noqa: E402

win = MainWindow(engine, start_minimized=False)
win.resize(int(os.environ.get("SHOT_W", "1180")), int(os.environ.get("SHOT_H", "800")))
win.show()
player = None


def pump(seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.03)


def close_notices() -> None:
    from openbroadcast.ui.widgets import Notice
    win._show_notice = lambda n: None
    for w in win.findChildren(Notice):
        w._close()
    while win.notice_area.count():
        it = win.notice_area.takeAt(0)
        if it.widget():
            it.widget().hide()
            it.widget().deleteLater()
    pump(0.6)


def click(text: str) -> bool:
    for b in win.findChildren(QAbstractButton):
        if (b.text() or "").strip() == text:
            b.click()
            pump(0.4)
            return True
    print("no button:", text)
    return False


def grab(tag: str) -> None:
    close_notices()
    pump(0.8)
    OUT.mkdir(parents=True, exist_ok=True)
    win.grab().save(str(OUT / f"{tag}.png"))
    print("shot:", OUT / f"{tag}.png", flush=True)


def run() -> None:
    global player
    try:
        devs = engine.list_devices("all")
        cams = devs.get("camera") or devs.get("cameras") or []
        mics = devs.get("microphone") or devs.get("microphones") or []
        cam = next((c for c in cams if "Test video" in (c.get("name") or "")), None)
        if cam:
            engine.set_active_device("camera", cam["id"])
        mic = next((m for m in mics if "usb" in (m.get("name") or "").lower()), None)
        if mic:
            engine.set_active_device("microphone", mic["id"])
        engine.set_effect_ui("background_blur", True, {"strength": 0.85})
        engine.set_effect_ui("noise_removal", True)
        if shutil.which("paplay") and mic:
            player = subprocess.Popen(
                ["sh", "-c", "while true; do paplay --device=desk_speakers "
                 f"'{ROOT / 'compat' / 'testdata' / 'vctk_clean_48k.wav'}'; done"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pump(14)                      # models load on the CPU, frames start flowing
        click("Live")
        click("Camera")
        pump(2)
        grab("live-camera")
        click("Microphone")
        pump(2.5)
        grab("live-microphone")
        clip = videos / "interview.mp4"
        shutil.copy(os.environ["OPENBROADCAST_FAKE_CAMERA"], clip)
        engine.files.submit(str(clip), [{"effectId": "background_blur", "params": {"strength": 0.85}}],
                            None, str(videos / "OpenBroadcast"))
        bg = next(iter(backgrounds.builtin_paths()), None)
        engine.files.submit(str(clip), [{"effectId": "background_replace",
                                         "params": {"imagePath": str(bg) if bg else ""}}],
                            None, str(videos / "OpenBroadcast"))
        click("Files")
        pump(float(os.environ.get("SHOT_FILES_WAIT", "25")))
        grab("files")
        click("Settings")
        grab("settings")
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    finally:
        if player:
            player.terminate()
            subprocess.run(["pkill", "-f", "paplay --device=desk_speakers"], check=False)
        try:
            engine.stop()
        except Exception:  # noqa: BLE001
            pass
        shutil.rmtree(WORK, ignore_errors=True)
        app.quit()


QTimer.singleShot(1500, run)
app.exec()
