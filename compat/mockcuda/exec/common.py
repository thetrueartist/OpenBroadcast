"""Shared by the executing driver's tools: where things are and how Wine is started."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOCK = HERE.parent
COMPAT = MOCK.parent
WINE = os.environ.get("WINE") or shutil.which("wine64") or shutil.which("wine") or "/usr/lib/wine/wine64"


def work_dir() -> Path:
    """Compiled kernels and the Wine prefix: outside the repository (they derive from NVIDIA's code)."""
    d = Path(os.environ.get("EXEC_HOME") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mockcuda-exec")
    d.mkdir(parents=True, exist_ok=True)
    return d


def sasslift_dir() -> Path:
    """The translator's package: these tools run where NvidiaTranslator's Python package is installed."""
    try:
        import sasslift
    except ImportError:
        sys.exit("needs NvidiaTranslator's Python package at the pinned commit (translator/PIN.json): "
                 "pip install it from the private repository")
    return Path(sasslift.__file__).resolve().parent


def zoc() -> str:
    z = os.environ.get("ZOC", "")
    if not z or not Path(z).is_file():
        sys.exit("set ZOC to the patched ZLUDA's offline compiler (cargo build --release -p compiler in the checkout "
                 "compat/build_zluda_windows.py patches)")
    return z


def wine_env(extra: dict | None = None) -> dict:
    # Wine 9 aborts at start-up with some inherited environments, and without /run/user/<uid>
    try:
        os.makedirs("/run/user/%d" % os.getuid(), mode=0o700, exist_ok=True)
    except OSError:
        pass
    env = {"HOME": os.environ.get("HOME", "/root"), "PATH": "/usr/bin:/bin", "WINEPREFIX": str(work_dir() / "prefix"),
           "WINEDEBUG": "-all", "MOCKCUDA_EXEC": "1", "MOCKCUDA_CC": "86"}
    env.update(extra or {})
    return env


def wine_prefix(env: dict) -> Path:
    prefix = Path(env["WINEPREFIX"])
    if not (prefix / "system.reg").exists():
        subprocess.run([WINE, "wineboot", "-i"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    return prefix


def install_nvapi(prefix: Path, nvapi: str | Path) -> None:
    """NVAPI into the prefix's System32, by replacing the file, not writing into it: another run that
    shares the prefix may have the old one loaded, and a DLL rewritten in place under a running
    process ends that process somewhere unrelated."""
    target = prefix / "drive_c" / "windows" / "system32" / "nvapi64.dll"
    tmp = target.with_name(f"nvapi64.{os.getpid()}.tmp")
    shutil.copy2(nvapi, tmp)
    os.replace(tmp, target)


def winpath(p: Path) -> str:
    return "Z:" + str(Path(p).resolve()).replace("/", "\\")


def build_driver(out: Path) -> Path:
    subprocess.run(["sh", str(MOCK / "build.sh"), str(out)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out / "nvcuda.dll"


def build_krun(out: Path) -> Path:
    subprocess.run(["x86_64-w64-mingw32-gcc", "-O2", "-o", str(out / "krun.exe"), str(HERE / "krun.c")], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out / "krun.exe"


def start_builder(dump: Path, driver: Path, log: Path | None = None) -> subprocess.Popen:
    for f in dump.glob("stop"):
        f.unlink()
    out = open(log, "w") if log else None
    return subprocess.Popen([sys.executable, str(HERE / "builder.py"), "serve", str(dump), str(driver)],
                            stdout=out, stderr=subprocess.STDOUT if out else None)


def stop_builder(dump: Path, builder: subprocess.Popen) -> None:
    (dump / "stop").write_text("")
    builder.wait(timeout=600)
