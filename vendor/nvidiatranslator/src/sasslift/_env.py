"""Environment for running this package's commands as subprocesses."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def tool_command(command: str) -> list[str]:
    """The command line that runs `sasslift <command>` in a subprocess: the self-contained
    executable runs commands itself (it has no `-m`); a Python install uses `python -m sasslift`."""
    if getattr(sys, "frozen", False):
        return [sys.executable, command]
    return [sys.executable, "-m", "sasslift", command]


def package_env(base: dict | None = None) -> dict:
    """os.environ with this package's parent directory on PYTHONPATH, so `-m sasslift.x` works
    from a source checkout as well as from an installed package."""
    env = dict(os.environ if base is None else base)
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env
