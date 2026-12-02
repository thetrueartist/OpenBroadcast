"""The pinned NvidiaTranslator build for the developer tools in compat/.

OpenBroadcast consumes NvidiaTranslator (a private repository) as a pinned build artifact: the
self-contained executable its CI built at a gated commit, in translator/sasslift-win64.zip, with
translator/PIN.json recording the commit, the artifact's SHA-256 and the gate results. These
tools use that executable (unpacked under build/translator/<commit>); nothing here needs the
translator's source or any credential. scripts/pin_translator.py replaces the pin.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN_DIR = ROOT / "translator"
ZIP = PIN_DIR / "sasslift-win64.zip"


def pin() -> dict:
    return json.loads((PIN_DIR / "PIN.json").read_text(encoding="utf-8"))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unpacked() -> Path:
    """The pinned executable's folder, unpacked once from the checked zip."""
    p = pin()
    dest = ROOT / "build" / "translator" / p["commit"][:12]
    marker = dest / ".sha256"
    if marker.is_file() and marker.read_text().strip() == p["artifact"]["sha256"]:
        return dest
    got = _sha256(ZIP)
    if got != p["artifact"]["sha256"]:
        raise RuntimeError(f"{ZIP} has SHA-256 {got}, not the pinned {p['artifact']['sha256']}")
    with zipfile.ZipFile(ZIP) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise RuntimeError(f"unsafe path in {ZIP}: {m.filename}")
        z.extractall(dest)
    marker.write_text(p["artifact"]["sha256"])
    return dest


def executable() -> Path:
    """sasslift.exe (Windows; the pinned artifact is a Windows build)."""
    return unpacked() / "sasslift.exe"


def selftest_cubin() -> Path:
    return unpacked() / "_internal" / "sasslift" / "data" / "selftest_sm86.cubin"


def corpus() -> Path:
    return unpacked() / "_internal" / "sasslift" / "corpus.zip"


def hook_env(nvdisasm: Path, log: Path) -> dict[str, str]:
    """The variables that make the patched ZLUDA translate SASS-only modules at load time with the
    pinned executable (`<exe> translate --stdin`)."""
    return {"ZLUDA_SASS_PYTHON": str(executable()), "ZLUDA_SASS_TRANSLATOR": "translate",
            "SASSLIFT_NVDISASM": str(nvdisasm), "ZLUDA_SASS_TRANSLATOR_LOG": str(log)}


def fetch_nvdisasm(cache: Path | None = None, quiet: bool = True) -> Path:
    """NVIDIA's nvdisasm at the version the translator is validated with, downloaded from NVIDIA and
    checked by SHA-256 (it may not be redistributed). SASSLIFT_NVDISASM overrides it."""
    env = os.environ.get("SASSLIFT_NVDISASM")
    if env:
        return Path(env)
    sys.path.insert(0, str(ROOT))
    from openbroadcast.setup import components as c
    cache = Path(cache) if cache else ROOT / "build" / "nvdisasm"
    d = c.NVDISASM_WIN
    exe = cache / d.name.removesuffix(".zip") / "bin" / "nvdisasm.exe"
    if exe.is_file():
        return exe
    if not quiet:
        print("  downloading nvdisasm from NVIDIA", flush=True)
    archive = c.fetch(d, cache / d.name)
    with zipfile.ZipFile(archive) as z:
        z.extractall(cache)
    return exe
