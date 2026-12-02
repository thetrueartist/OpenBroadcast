"""What identifies the user or this computer, removed from anything the hardware test exports."""
from __future__ import annotations

import os
import re
from pathlib import Path


def short_path(path: str) -> str:
    """Windows' 8.3 short form of a path (C:\\Users\\JOHNSM~1), which tools sometimes log."""
    if os.name != "nt":
        return ""
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(path, buf, len(buf))
        return buf.value if 0 < n < len(buf) else ""
    except Exception:  # noqa: BLE001
        return ""


def private_patterns(extra_paths: tuple = ()) -> list:
    """The home folder and any extra paths, in their long and 8.3 short forms however their
    separators are written, anywhere; and the user, computer and domain names as whole words only,
    so ordinary words that happen to contain them are left alone. Longest first."""
    pats = []
    paths = [str(Path.home())] + [str(p) for p in extra_paths if p]
    for path in list(paths):
        short = short_path(path)
        if short and short.lower() != path.lower():
            paths.append(short)
    for path in paths:
        if len(path) > 3:
            for form in {path, path.replace("\\", "/"), path.replace("\\", "\\\\")}:
                pats.append(re.compile(re.escape(form), re.I))
    for var in ("USERNAME", "USER", "COMPUTERNAME", "USERDOMAIN"):
        v = os.environ.get(var, "")
        if len(v) >= 3:
            pats.append(re.compile(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", re.I))
    return sorted(pats, key=lambda p: -len(p.pattern))


def redact(text: str, patterns: list) -> str:
    for p in patterns:
        text = p.sub("<redacted>", text)
    return text
