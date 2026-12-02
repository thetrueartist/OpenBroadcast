"""Setting up NVIDIA's Audio Effects runtime without the window: `OpenBroadcastCLI --setup-runtime afx`.

The same steps as the setup's default route: OpenBroadcast's package of NVIDIA's unmodified runtime
is downloaded from OpenBroadcast's release (an interrupted download resumes) and checked against its
pinned SHA-256; NVIDIA's licence is shown from it; once the user types "accept", every file is
unpacked against NVIDIA's pinned build into this user's folder, and the package is deleted. No NVIDIA
account, key, installer or administrator rights. It never turns to NGC or NVIDIA's installer by
itself: if the package cannot be had, it says why and stops.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Callable, Optional, TextIO

from . import components
from . import nvidia_runtimes as nvrt

OK, FAILED, UNAVAILABLE, DECLINED = 0, 1, 2, 3


def administrator() -> Optional[bool]:
    """Whether this process runs with administrator (root) rights; None if that cannot be told."""
    try:
        if sys.platform == "win32":
            import ctypes
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        return os.geteuid() == 0
    except Exception:  # noqa: BLE001
        return None


def _progress(say: Callable[[str], None]) -> nvrt.Progress:
    shown: dict[str, int] = {}

    def step(what: str, n: int, total: int) -> None:
        tenth = int(10 * n / total) if total else 0
        if shown.get(what) != tenth:
            shown[what] = tenth
            say(f"{what}: {10 * tenth}%")
    return step


def _use(kind: str, v: nvrt.Verdict, state) -> None:
    """Record the folder for the app, as the setup does (the resolved path of a protected folder)."""
    from ..nvidia import resolved_trusted
    p = resolved_trusted(v.path)
    if p is not None and state.setting(f"nvidia_{kind}_dir") != str(p):
        state.update_settings(**{f"nvidia_{kind}_dir": str(p)})
        state.save()


def setup_runtime(kind: str, state=None, stdin: Optional[TextIO] = None,
                  out: Optional[TextIO] = None) -> int:
    """Returns OK, FAILED, UNAVAILABLE (the package cannot be had here) or DECLINED (the licence was
    not accepted)."""
    stdin = stdin or sys.stdin
    if out is None:
        out = sys.stdout
        try:
            out.reconfigure(errors="replace")   # NVIDIA's licence, redirected to a file in any code page
        except (AttributeError, ValueError):
            pass

    def say(s: str = "") -> None:
        print(s, file=out, flush=True)

    if kind not in nvrt.NAMES:
        say(f"unknown runtime {kind!r}")
        return FAILED
    name = nvrt.NAMES[kind]
    if not nvrt.hosted_available(kind):
        say(f"NVIDIA {name}: there is no package of it for this computer"
            + ("" if sys.platform == "win32" else " (NVIDIA's runtimes are for Windows)"))
        return UNAVAILABLE
    admin = administrator()
    if admin is not None:
        say(f"administrator rights: {'yes (not needed)' if admin else 'no (none needed)'}")
    if state is None:
        from ..core.state import StateStore
        state = StateStore()
    dest = nvrt.private_dir(kind)
    if dest.is_dir():
        v = nvrt.verify(kind, dest)
        if v.usable:
            _use(kind, v, state)
            say(f"NVIDIA {name} {v.version} ({v.build}) is already set up in {v.path}")
            return OK
    d = nvrt.hosted_download(kind)
    say(f"downloading {d.name} ({d.size / 1e9:.2f} GB) from {d.url}")
    try:
        nvrt.fetch_hosted_package(kind, _progress(say))
    except nvrt.HostedUnavailable as e:
        say(f"NVIDIA {name}: {e}. Nothing was set up. The setup in the app can get it from NVIDIA's NGC "
            f"catalog with your own NGC API key instead, if you choose that there.")
        return UNAVAILABLE
    except components.Cancelled:
        say("stopped; the download resumes next time")
        return FAILED
    except OSError as e:
        say(f"NVIDIA {name}: {e}")
        return FAILED
    text, lic = nvrt.hosted_licence(kind)
    accepted = dict(state.setting("nvidia_licences_accepted") or {})
    if lic in accepted:
        say(f"NVIDIA's licence was accepted on {accepted[lic]}")
    else:
        say(text)
        say()
        say(f"Type accept to accept NVIDIA's licence above and set up NVIDIA {name}; anything else stops.")
        if stdin.readline().strip().lower() != "accept":
            say("NVIDIA's licence was not accepted, so nothing was set up")
            return DECLINED
        accepted[lic] = time.strftime("%Y-%m-%d")
        state.update_settings(nvidia_licences_accepted=accepted)
        state.save()
    v = nvrt.install_from_hosted(kind, _progress(say))
    if not v.usable:
        say(f"NVIDIA {name}: the unpacked runtime did not check out ({v.detail or v.status})")
        return FAILED
    _use(kind, v, state)
    say(f"NVIDIA {name} {v.version} ({v.build}) is set up in {v.path}: every file checked against "
        f"NVIDIA's pinned build; the package was deleted")
    return OK
