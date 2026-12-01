"""Environment for running sibling modules as `python -m sasslift.<module>`."""
from __future__ import annotations

import os
from pathlib import Path


def package_env(base: dict | None = None) -> dict:
    """os.environ with this package's parent directory on PYTHONPATH, so `-m sasslift.x` works
    from a source checkout as well as from an installed package."""
    env = dict(os.environ if base is None else base)
    root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env
