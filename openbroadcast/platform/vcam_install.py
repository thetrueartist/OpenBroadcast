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


def protected_location(path: Path) -> bool:
    """Whether `path` is under Program Files, which only administrators can change. Registering a
    DirectShow filter loads it into every program that lists cameras, elevated ones and other users'
    included, so it must not come from a folder the user (or anything running as the user) can
    write to, such as a per-user install under %LOCALAPPDATA%."""
    roots = [os.environ.get(v) for v in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432")]
    try:
        p = path.resolve()
        return any(r and p.is_relative_to(Path(r).resolve()) for r in roots)
    except OSError:
        return False


def available() -> bool:
    """The bundled filter can be registered: Windows, the DLLs present, in a protected location."""
    dlls = filter_dlls()
    return sys.platform == "win32" and bool(dlls) and all(protected_location(d) for d in dlls)


def unavailable_reason() -> str:
    if sys.platform != "win32" or not filter_dlls():
        return ""
    from ..i18n import tr
    return tr("this copy of OpenBroadcast is not under Program Files; the virtual camera is installed only "
              "with an all-users install, because Windows loads it into every program that uses a camera")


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
