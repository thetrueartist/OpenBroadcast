"""Render the app logo to installer/openbroadcast.ico and installer/logo.png (needs PySide6)."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtGui import QGuiApplication  # noqa: E402

from openbroadcast.ui.icons import logo_pixmap  # noqa: E402

app = QGuiApplication(sys.argv)
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "installer")
os.makedirs(out, exist_ok=True)
logo_pixmap(256, 1.0).save(os.path.join(out, "logo.png"))
ok = logo_pixmap(256, 1.0).save(os.path.join(out, "openbroadcast.ico"), "ICO")
print("icon written" if ok else "ICO writer unavailable; PNG written")
