"""Colour tokens and Qt stylesheet (dark + light)."""
from __future__ import annotations

from ..branding import ACCENT

DARK = {
    "bg": "#0f1013", "panel": "#17181d", "card": "#1e2027", "card_hover": "#242731", "border": "#2c2f39",
    "text": "#eceef3", "text2": "#a3a8b6", "text3": "#6d7383", "accent": ACCENT, "accent_hover": "#ff4b55",
    "accent_text": "#ffffff", "ok": "#3ecf8e", "warn": "#f5a524", "err": "#ff5c5c", "track": "#3a3e4a",
    "input": "#14151a", "nav": "#121317", "nav_active": "#25262e", "shadow": "#000000",
}
LIGHT = {
    "bg": "#f3f4f7", "panel": "#ffffff", "card": "#ffffff", "card_hover": "#f6f7fa", "border": "#dfe2e8",
    "text": "#16181d", "text2": "#525866", "text3": "#8a90a0", "accent": "#d71f2b", "accent_hover": "#ef2b37",
    "accent_text": "#ffffff", "ok": "#18a86b", "warn": "#c77c00", "err": "#d93636", "track": "#c9cdd6",
    "input": "#f7f8fa", "nav": "#ebedf2", "nav_active": "#ffffff", "shadow": "#9aa0ad",
}


def palette(name: str) -> dict:
    return LIGHT if name == "light" else DARK


def stylesheet(c: dict) -> str:
    return f"""
* {{ font-family: "Segoe UI Variable", "Segoe UI", "Inter", "Noto Sans", "Helvetica Neue", Arial, sans-serif;
     font-size: 13px; color: {c['text']}; }}
QMainWindow, #Root {{ background: {c['bg']}; }}
QWidget#Page {{ background: {c['bg']}; }}
QFrame#NavRail {{ background: {c['nav']}; border-right: 1px solid {c['border']}; }}
QToolButton#NavButton {{ background: transparent; border: none; border-radius: 10px; padding: 8px 4px;
     color: {c['text2']}; font-size: 11px; }}
QToolButton#NavButton:hover {{ background: {c['card_hover']}; color: {c['text']}; }}
QToolButton#NavButton:checked {{ background: {c['nav_active']}; color: {c['text']}; }}
QFrame#Panel {{ background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 14px; }}
QFrame#Card {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 12px; }}
QFrame#Card[active="true"] {{ border: 1px solid {c['accent']}; }}
QFrame#Card:hover {{ background: {c['card_hover']}; }}
QFrame#PreviewFrame {{ background: #000000; border: 1px solid {c['border']}; border-radius: 14px; }}
QLabel#H1 {{ font-size: 22px; font-weight: 600; }}
QLabel#H2 {{ font-size: 16px; font-weight: 600; }}
QLabel#H3 {{ font-size: 14px; font-weight: 600; }}
QLabel#Muted {{ color: {c['text2']}; }}
QLabel#Faint {{ color: {c['text3']}; font-size: 12px; }}
QLabel#EngineNvidia {{ color: {c['ok']}; font-size: 12px; font-weight: 600; }}
QLabel#EngineFallback {{ color: {c['warn']}; font-size: 12px; }}
QLabel#EngineFailed {{ color: {c['err']}; font-size: 12px; font-weight: 600; }}
QLabel#EngineOpen {{ color: {c['text3']}; font-size: 12px; }}
QLabel#EngineBadgeNvidia {{ background: {c['ok']}; color: #0b0d12; border-radius: 8px; padding: 2px 8px;
     font-size: 10px; font-weight: 700; }}
QLabel#EngineBadgeOpen {{ background: {c['warn']}; color: #0b0d12; border-radius: 8px; padding: 2px 8px;
     font-size: 10px; font-weight: 700; }}
QLabel#EngineBadgeFailed {{ background: {c['err']}; color: #ffffff; border-radius: 8px; padding: 2px 8px;
     font-size: 10px; font-weight: 700; }}
QLabel#EngineBadgeOff {{ background: {c['track']}; color: {c['text2']}; border-radius: 8px; padding: 2px 8px;
     font-size: 10px; font-weight: 600; }}
QLabel#NvidiaReady {{ border: 1px solid {c['ok']}; color: {c['ok']}; border-radius: 10px; padding: 3px 10px;
     font-weight: 600; }}
QLabel#NvidiaBusy {{ border: 1px solid {c['warn']}; color: {c['warn']}; border-radius: 10px; padding: 3px 10px;
     font-weight: 600; }}
QLabel#NvidiaFailed {{ border: 1px solid {c['err']}; color: {c['err']}; border-radius: 10px; padding: 3px 10px;
     font-weight: 600; }}
QLabel#NvidiaOff {{ border: 1px solid {c['border']}; color: {c['text2']}; border-radius: 10px; padding: 3px 10px; }}
QLabel#Badge {{ background: {c['track']}; color: {c['text']}; border-radius: 8px; padding: 1px 7px;
     font-size: 10px; font-weight: 600; }}
QLabel#BadgeAccent {{ background: {c['accent']}; color: {c['accent_text']}; border-radius: 8px; padding: 1px 7px;
     font-size: 10px; font-weight: 600; }}
QLabel#Chip {{ background: rgba(0,0,0,0.55); color: #ffffff; border-radius: 9px; padding: 3px 9px; font-size: 11px; }}
QPushButton {{ background: {c['card_hover']}; border: 1px solid {c['border']}; border-radius: 8px;
     padding: 7px 14px; }}
QPushButton:hover {{ border-color: {c['text3']}; }}
QPushButton:disabled {{ color: {c['text3']}; }}
QPushButton#Primary {{ background: {c['accent']}; border: none; color: {c['accent_text']}; font-weight: 600; }}
QPushButton#Primary:hover {{ background: {c['accent_hover']}; }}
QPushButton#Primary:disabled {{ background: {c['track']}; color: {c['text3']}; }}
QPushButton#Ghost {{ background: transparent; border: none; color: {c['text2']}; padding: 4px 8px; }}
QPushButton#Ghost:hover {{ color: {c['text']}; }}
QPushButton#Seg {{ border-radius: 0px; padding: 6px 10px; background: {c['input']}; }}
QPushButton#Seg:checked {{ background: {c['accent']}; color: {c['accent_text']}; border-color: {c['accent']}; }}
QToolButton#Overlay {{ background: rgba(0,0,0,0.55); border: none; border-radius: 16px; padding: 6px; }}
QToolButton#Overlay:hover {{ background: rgba(0,0,0,0.75); }}
QToolButton#Overlay:checked {{ background: {c['accent']}; }}
QComboBox, QLineEdit, QSpinBox, QKeySequenceEdit {{ background: {c['input']}; border: 1px solid {c['border']};
     border-radius: 8px; padding: 6px 10px; min-height: 18px; }}
QComboBox:hover, QLineEdit:hover {{ border-color: {c['text3']}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {c['panel']}; border: 1px solid {c['border']};
     selection-background-color: {c['accent']}; selection-color: {c['accent_text']}; outline: none; }}
QSlider::groove:horizontal {{ height: 4px; background: {c['track']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {c['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #ffffff; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
     border: 1px solid {c['border']}; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {c['text3']};
     background: {c['input']}; }}
QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {c['track']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0px; }}
QProgressBar {{ background: {c['track']}; border: none; border-radius: 3px; max-height: 6px; text-align: center; }}
QProgressBar::chunk {{ background: {c['accent']}; border-radius: 3px; }}
QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ border: none; }}
QListWidget::item:selected {{ background: transparent; }}
QToolTip {{ background: {c['panel']}; color: {c['text']}; border: 1px solid {c['border']}; padding: 6px; }}
QFrame#Notice {{ background: {c['card']}; border: 1px solid {c['warn']}; border-radius: 10px; }}
QFrame#Divider {{ background: {c['border']}; max-height: 1px; min-height: 1px; }}
QMenu {{ background: {c['panel']}; border: 1px solid {c['border']}; padding: 4px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 6px; }}
QMenu::item:selected {{ background: {c['accent']}; color: {c['accent_text']}; }}
QDialog {{ background: {c['bg']}; }}
QTabBar::tab {{ background: transparent; padding: 8px 14px; color: {c['text2']}; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {c['text']}; border-bottom: 2px solid {c['accent']}; }}
"""
