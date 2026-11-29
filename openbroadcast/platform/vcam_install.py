"""Register the bundled Unity Capture (MIT) DirectShow filter under our own
name, so apps list "Camera (OpenBroadcast)" (Windows, needs admin once)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from ..branding import VIRTUAL_CAMERA_NAME
from ..core.paths import bundled_dir


def filter_dlls() -> list[Path]:
    d = bundled_dir() / "vcam"
    return [p for p in (d / "UnityCaptureFilter64.dll", d / "UnityCaptureFilter32.dll") if p.is_file()]


def available() -> bool:
    return sys.platform == "win32" and bool(filter_dlls())


def _regsvr(dll: Path, uninstall: bool) -> bool:
    import ctypes
    system = Path(os.environ.get("WINDIR", r"C:\Windows"))
    exe = system / ("SysWOW64" if dll.name.endswith("32.dll") and (system / "SysWOW64").exists() else "System32") \
        / "regsvr32.exe"
    args = f'/s /u "{dll}"' if uninstall else f'/s "/i:UnityCaptureName={VIRTUAL_CAMERA_NAME}" "{dll}"'
    rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", str(exe), args, None, 0)
    return rc > 32


def install() -> bool:
    return available() and all(_regsvr(d, False) for d in filter_dlls())


def uninstall() -> bool:
    return available() and all(_regsvr(d, True) for d in filter_dlls())
