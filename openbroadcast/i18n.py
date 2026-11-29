"""Minimal translation layer.

Source strings are English; ``locales/<code>.json`` maps English -> translation.
Placeholders use ``{name}`` and are filled with ``tr(text, name=value)``.
Missing entries fall back to English, so partial translations are fine.
"""
from __future__ import annotations

import json
import locale
import os
from pathlib import Path

LANGUAGES = {
    "en": "English",
    "cs": "Čeština",
    "da": "Dansk",
    "de": "Deutsch",
    "es": "Español",
    "fi": "Suomi",
    "fr": "Français",
    "hu": "Magyar",
    "it": "Italiano",
    "ja": "日本語",
    "ko": "한국어",
    "nb": "Norsk bokmål",
    "nl": "Nederlands",
    "pl": "Polski",
    "pt-BR": "Português (Brasil)",
    "pt-PT": "Português (Portugal)",
    "ru": "Русский",
    "sk": "Slovenčina",
    "sl": "Slovenščina",
    "sv": "Svenska",
    "tr": "Türkçe",
    "uk": "Українська",
    "zh-CN": "简体中文",
    "zh-TW": "繁體中文",
}

LOCALES_DIR = Path(__file__).resolve().parent / "locales"

_table: dict[str, str] = {}
_current = "en"
_recorded: set[str] | None = set() if os.environ.get("OPENBROADCAST_I18N_RECORD") else None


def available_languages() -> dict[str, str]:
    """Languages that have a locale file (plus English)."""
    have = {"en"}
    if LOCALES_DIR.is_dir():
        have |= {p.stem for p in LOCALES_DIR.glob("*.json")}
    return {k: v for k, v in LANGUAGES.items() if k in have}


def system_language() -> str:
    env = os.environ.get("OPENBROADCAST_LANG")
    if env:
        return env
    try:
        from PySide6.QtCore import QLocale
        name = QLocale.system().name()  # e.g. de_DE, pt_BR, zh_CN
    except Exception:  # noqa: BLE001
        name = (locale.getlocale()[0] or "en_US")
    name = name.replace("_", "-")
    avail = available_languages()
    if name in avail:
        return name
    base = name.split("-")[0]
    if base == "no":
        base = "nb"
    if base == "pt":
        return "pt-BR" if "pt-BR" in avail else ("pt-PT" if "pt-PT" in avail else "en")
    if base == "zh":
        return "zh-TW" if name.endswith(("TW", "HK", "Hant")) and "zh-TW" in avail else "zh-CN"
    return base if base in avail else "en"


def load(code: str) -> str:
    """Activate a language ("system" resolves the OS language). Returns the code used."""
    global _table, _current
    if code in ("", "system", None):
        code = system_language()
    _table = {}
    _current = "en"
    if code != "en":
        p = LOCALES_DIR / f"{code}.json"
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            _table = {k: v for k, v in data.items() if isinstance(v, str) and v and not k.startswith("@")}
            _current = code
        except (OSError, ValueError):
            pass
    return _current


def current() -> str:
    return _current


def tr(text: str, **kw) -> str:
    if not isinstance(text, str):
        return text
    if _recorded is not None:
        _recorded.add(text)
    out = _table.get(text, text)
    if kw:
        try:
            out = out.format(**kw)
        except (KeyError, IndexError, ValueError):
            out = text.format(**kw)
    return out


def recorded() -> set[str]:
    return set(_recorded or ())


def N_(text: str) -> str:
    """Mark a string for extraction without translating it yet (gettext convention)."""
    return text
