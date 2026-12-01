"""The pinned NvidiaTranslator for the compatibility tooling.

OpenBroadcast keeps no translator of its own: vendor/nvidiatranslator holds a pinned, unmodified
revision of the standalone NvidiaTranslator (see its PIN.json and scripts/vendor_translator.py).
Importing this module makes that revision importable as `sasslift`, here and in the subprocesses
these scripts start (PYTHONPATH), and names the paths ZLUDA's load-time hook needs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor" / "nvidiatranslator"
SRC = VENDOR / "src"
PKG = SRC / "sasslift"
#: the script ZLUDA's hook runs as `<python> <script> --stdin`
HOOK = PKG / "zluda_hook.py"
SELFTEST = PKG / "data" / "selftest_sm86.cubin"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
_pp = os.environ.get("PYTHONPATH", "")
if str(SRC) not in _pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), _pp]))


def hook_env(nvdisasm: Path, log: Path, python: str = sys.executable) -> dict[str, str]:
    """The variables that make the patched ZLUDA translate SASS-only modules at load time."""
    return {"ZLUDA_SASS_TRANSLATOR": str(HOOK), "ZLUDA_SASS_PYTHON": python,
            "SASSLIFT_NVDISASM": str(nvdisasm), "ZLUDA_SASS_TRANSLATOR_LOG": str(log),
            "PYTHONPATH": os.environ["PYTHONPATH"]}


def pin() -> str:
    import json
    return json.loads((VENDOR / "PIN.json").read_text(encoding="utf-8"))["commit"]
