"""System-wide hotkeys. Windows uses RegisterHotKey on a dedicated thread;
other platforms fall back to application-wide Qt shortcuts (set up by the UI)."""
from __future__ import annotations

import sys
import threading
from typing import Callable, Optional

from ..core.log import get_logger
from ..i18n import N_

log = get_logger("hotkeys")

MODS = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8, "meta": 0x8}
MOD_NOREPEAT = 0x4000
COMMON_RESERVED = {"ctrl+c", "ctrl+v", "ctrl+x", "ctrl+z", "ctrl+y", "ctrl+a", "ctrl+s", "alt+f4", "alt+tab",
                   "ctrl+alt+delete"}


def normalize(seq: str) -> str:
    parts = [p.strip().lower() for p in seq.replace(" ", "").split("+") if p.strip()]
    mods = [m for m in ("ctrl", "alt", "shift", "win") if m in parts or (m == "ctrl" and "control" in parts)
            or (m == "win" and "meta" in parts)]
    keys = [p for p in parts if p not in MODS]
    return "+".join(mods + keys)


def validate(seq: str) -> Optional[str]:
    """Return an error message, or None when the shortcut is acceptable."""
    if not seq:
        return None
    s = normalize(seq)
    parts = s.split("+")
    keys = [p for p in parts if p not in MODS]
    if not any(p in MODS for p in parts):
        return N_("Shortcut must include at least one modifier key (CTRL, ALT, SHIFT, or WIN).")
    if not keys:
        return N_("A shortcut must include a non-modifier key. Add a letter, digit, symbol or function key.")
    if len(keys) > 1:
        return N_("Multiple alphanumeric keys cannot be used for a shortcut.")
    if s in COMMON_RESERVED:
        return N_("Avoid common shortcuts (like Ctrl + C) as they will override system actions.")
    if _vk(keys[0]) is None:
        return f"Unsupported key '{keys[0]}'."
    return None


def _vk(key: str) -> Optional[int]:
    k = key.lower()
    if len(k) == 1 and (k.isalpha() or k.isdigit()):
        return ord(k.upper())
    if k.startswith("f") and k[1:].isdigit() and 1 <= int(k[1:]) <= 24:
        return 0x6F + int(k[1:])
    return {"space": 0x20, "home": 0x24, "end": 0x23, "insert": 0x2D, "delete": 0x2E, "pageup": 0x21,
            "pagedown": 0x22, "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28, ";": 0xBA, "=": 0xBB,
            ",": 0xBC, "-": 0xBD, ".": 0xBE, "/": 0xBF, "`": 0xC0, "[": 0xDB, "\\": 0xDC, "]": 0xDD,
            "'": 0xDE, "pause": 0x13, "scrolllock": 0x91}.get(k)


class GlobalHotkeys:
    def __init__(self):
        self._bindings: dict[str, tuple[str, Callable[[], None]]] = {}
        self._thread: Optional[threading.Thread] = None
        self._thread_id = 0
        self.failed: list[str] = []
        self.supported = sys.platform == "win32"

    def set_bindings(self, bindings: dict[str, tuple[str, Callable[[], None]]]) -> None:
        """``bindings`` maps action -> (sequence, callback)."""
        self.stop()
        self._bindings = {a: (normalize(s), cb) for a, (s, cb) in bindings.items() if s and not validate(s)}
        if self.supported and self._bindings:
            self._thread = threading.Thread(target=self._run, name="hotkeys", daemon=True)
            self._thread.start()

    def _run(self):
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = kernel32.GetCurrentThreadId()
        ids = {}
        self.failed = []
        for i, (action, (seq, cb)) in enumerate(self._bindings.items(), start=1):
            parts = seq.split("+")
            mods = MOD_NOREPEAT
            for p in parts[:-1]:
                mods |= MODS.get(p, 0)
            vk = _vk(parts[-1])
            if vk is None or not user32.RegisterHotKey(None, i, mods, vk):
                self.failed.append(action)
                log.warning("Could not register hotkey %s for %s", seq, action)
                continue
            ids[i] = cb
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312 and msg.wParam in ids:  # WM_HOTKEY
                try:
                    ids[msg.wParam]()
                except Exception:  # noqa: BLE001
                    log.exception("hotkey callback failed")
        for i in ids:
            user32.UnregisterHotKey(None, i)

    def stop(self):
        if self._thread is not None and self._thread_id:
            import ctypes
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, 0x0012, 0, 0)  # WM_QUIT
            self._thread.join(timeout=1.0)
        self._thread = None
        self._thread_id = 0
