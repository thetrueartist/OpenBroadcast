"""Inline SVG icon set (stroke icons, recoloured at runtime)."""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_P = {
    "live": '<path d="M4 8a10 10 0 0 1 16 0M7 11a6 6 0 0 1 10 0"/><circle cx="12" cy="15" r="2.2" fill="C"/>',
    "files": '<path d="M5 4h9l5 5v11H5z"/><path d="M14 4v5h5"/><path d="M9 14l2 2 4-4"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M2 12h3M19 12h3'
                'M4.9 19.1L7 17M17 7l2.1-2.1"/>',
    "camera": '<rect x="3" y="6" width="13" height="12" rx="2"/><path d="M16 10l5-3v10l-5-3z"/>',
    "mic": '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
    "speaker": '<path d="M4 9h4l5-4v14l-5-4H4z"/><path d="M16.5 8.5a5 5 0 0 1 0 7M19 6a8.5 8.5 0 0 1 0 12"/>',
    "snapshot": '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
    "mirror": '<path d="M12 3v18"/><path d="M9 7L4 12l5 5z"/><path d="M15 7l5 5-5 5z" fill="C"/>',
    "tune": '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/>'
            '<circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    "play": '<path d="M7 4l13 8-13 8z" fill="C"/>',
    "pause": '<path d="M7 5h3v14H7zM14 5h3v14h-3z" fill="C"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="1.5" fill="C"/>',
    "record": '<circle cx="12" cy="12" r="6" fill="C"/>',
    "folder": '<path d="M3 6h6l2 2h10v11H3z"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "close": '<path d="M6 6l12 12M18 6L6 18"/>',
    "retry": '<path d="M20 12a8 8 0 1 1-2.3-5.6"/><path d="M20 4v5h-5"/>',
    "trash": '<path d="M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>',
    "warning": '<path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18v.5"/>',
    "check": '<path d="M5 12l5 5 9-10"/>',
    "copy": '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V4H4v12h4"/>',
    "agent": '<rect x="5" y="7" width="14" height="11" rx="3"/><path d="M12 3v4M9 12h.01M15 12h.01M9 15h6"/>',
    "keyboard": '<rect x="3" y="6" width="18" height="12" rx="2"/><path d="M7 10h.01M11 10h.01M15 10h.01M7 14h10"/>',
    "gpu": '<rect x="3" y="7" width="18" height="10" rx="2"/><circle cx="9" cy="12" r="2.5"/><circle cx="16" cy="12" '
           'r="2.5"/><path d="M6 17v3M18 17v3"/>',
    "wave": '<path d="M3 12h2l2-6 3 12 3-9 2 6 2-3h4"/>',
    "power": '<path d="M12 3v9"/><path d="M6.3 7a8 8 0 1 0 11.4 0"/>',
    "compare": '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M12 5v14"/>',
    "eye": '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
}


@lru_cache(maxsize=256)
def _svg(name: str, color: str) -> bytes:
    body = _P.get(name, _P["info"]).replace('fill="C"', f'fill="{color}"')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{body}</svg>').encode()


def pixmap(name: str, color: str = "#eceef3", size: int = 20, dpr: float = 2.0) -> QPixmap:
    r = QSvgRenderer(QByteArray(_svg(name, color)))
    img = QImage(int(size * dpr), int(size * dpr), QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    r.render(p, QRectF(0, 0, size * dpr, size * dpr))
    p.end()
    pm = QPixmap.fromImage(img)
    pm.setDevicePixelRatio(dpr)
    return pm


def icon(name: str, color: str = "#eceef3", size: int = 20) -> QIcon:
    ic = QIcon()
    ic.addPixmap(pixmap(name, color, size))
    return ic


LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ff4b55"/>
<stop offset="1" stop-color="#b3121c"/></linearGradient></defs>
<rect x="2" y="2" width="60" height="60" rx="16" fill="url(#g)"/>
<path d="M16 26a22 22 0 0 1 32 0" stroke="#fff" stroke-width="4.5" fill="none" stroke-linecap="round"/>
<path d="M22.5 33a13 13 0 0 1 19 0" stroke="#fff" stroke-width="4.5" fill="none" stroke-linecap="round"/>
<circle cx="32" cy="42" r="5.5" fill="#fff"/></svg>"""


def logo_pixmap(size: int = 64, dpr: float = 2.0) -> QPixmap:
    r = QSvgRenderer(QByteArray(LOGO_SVG.encode()))
    img = QImage(int(size * dpr), int(size * dpr), QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    r.render(p, QRectF(0, 0, size * dpr, size * dpr))
    p.end()
    pm = QPixmap.fromImage(img)
    pm.setDevicePixelRatio(dpr)
    return pm


def app_icon() -> QIcon:
    ic = QIcon()
    for s in (16, 24, 32, 48, 64, 128, 256):
        ic.addPixmap(logo_pixmap(s, 1.0))
    return ic


def size(n: int) -> QSize:
    return QSize(n, n)
