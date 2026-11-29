"""Launch on startup (Windows Run key, XDG autostart, macOS LaunchAgent)."""
from __future__ import annotations

import os
import plistlib
import shlex
import sys
from pathlib import Path

from ..branding import APP_ID, APP_NAME


def launch_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--minimized"]
    exe = sys.executable
    if sys.platform == "win32" and exe.lower().endswith("python.exe"):
        cand = exe[:-10] + "pythonw.exe"
        if os.path.exists(cand):
            exe = cand
    return [exe, "-m", "openbroadcast", "--minimized"]


def is_enabled() -> bool:
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as k:
                winreg.QueryValueEx(k, APP_NAME)
                return True
        if sys.platform == "darwin":
            return (Path.home() / "Library/LaunchAgents" / f"com.{APP_ID}.plist").exists()
        return (Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "autostart"
                / f"{APP_ID}.desktop").exists()
    except OSError:
        return False


def set_enabled(on: bool) -> bool:
    cmd = launch_command()
    try:
        if sys.platform == "win32":
            import subprocess
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run", 0,
                                winreg.KEY_SET_VALUE) as k:
                if on:
                    winreg.SetValueEx(k, APP_NAME, 0, winreg.REG_SZ, subprocess.list2cmdline(cmd))
                else:
                    try:
                        winreg.DeleteValue(k, APP_NAME)
                    except FileNotFoundError:
                        pass
            return True
        if sys.platform == "darwin":
            p = Path.home() / "Library/LaunchAgents" / f"com.{APP_ID}.plist"
            if on:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(plistlib.dumps({"Label": f"com.{APP_ID}", "ProgramArguments": cmd, "RunAtLoad": True}))
            elif p.exists():
                p.unlink()
            return True
        d = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "autostart"
        p = d / f"{APP_ID}.desktop"
        if on:
            d.mkdir(parents=True, exist_ok=True)
            p.write_text(f"[Desktop Entry]\nType=Application\nName={APP_NAME}\nExec={shlex.join(cmd)}\n"
                         "X-GNOME-Autostart-enabled=true\n")
        elif p.exists():
            p.unlink()
        return True
    except OSError:
        return False
