"""The compatibility environment the application manages for NVIDIA's runtimes.

What the installer bundles (under the application's folder):

    compat/zluda/      patched ZLUDA: zluda.exe and its CUDA-library replacements (MIT/Apache-2.0)
    compat/sasslift/   the translator as an executable (sasslift.exe): NvidiaTranslator's own CI
                       build at the commit pinned in translator/PIN.json

What the setup places in the user's data folder (components that may not be bundled, or are too
large to bundle; see docs/licensing.md):

    runtimes/hip/      AMD's HIP runtime and libraries for the GPU (TheRock build, MIT family)
    runtimes/afx, runtimes/vfx, runtimes/ar   NVIDIA's runtimes, if the user installs them
    tools/nvdisasm     NVIDIA's disassembler, if the user installs it
    cache/translation  translated GPU modules (sasslift's cache)

`launch_spec()` turns this into the command and environment of the NVIDIA worker: on an NVIDIA GPU
the worker starts directly; on an AMD GPU it starts under ZLUDA with the translator as ZLUDA's
load-time hook. The user never sets any of these variables.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..core.paths import bundled_dir, data_dir, logs_dir
from .worker.client import LaunchSpec, default_command


def compat_dir() -> Path:
    env = os.environ.get("OPENBROADCAST_COMPAT_DIR")
    return Path(env) if env else bundled_dir() / "compat"


def zluda_dir() -> Path:
    return compat_dir() / "zluda"


def translator_exe() -> Path:
    return compat_dir() / "sasslift" / ("sasslift.exe" if sys.platform == "win32" else "sasslift")


def runtimes_dir() -> Path:
    return data_dir() / "runtimes"


def translation_cache_dir() -> Path:
    return data_dir() / "cache" / "translation"


def hip_dir(settings: dict) -> Optional[Path]:
    """The HIP runtime: the setup's copy, else an installed HIP SDK (HIP_PATH)."""
    for cand in (settings.get("hip_dir"), runtimes_dir() / "hip", os.environ.get("HIP_PATH")):
        if cand and (Path(cand) / "bin").is_dir():
            return Path(cand)
    return None


def nvdisasm_path(settings: dict) -> Optional[Path]:
    exe = "nvdisasm.exe" if sys.platform == "win32" else "nvdisasm"
    for cand in (settings.get("nvdisasm_path"), data_dir() / "tools" / "nvdisasm" / "bin" / exe):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def gpu_vendor() -> str:
    """"nvidia", "amd", "intel" or "" for the GPU effects run on (the first DirectX adapter that is
    not a software one; OPENBROADCAST_GPU_VENDOR overrides it)."""
    forced = os.environ.get("OPENBROADCAST_GPU_VENDOR", "").lower()
    if forced:
        return forced
    try:
        from ..core.inference import list_dml_adapters
        names = list_dml_adapters()
    except Exception:  # noqa: BLE001
        names = []
    for n in names:
        low = n.lower()
        for vendor, marks in (("nvidia", ("nvidia", "geforce", "rtx", "quadro")),
                              ("amd", ("amd", "radeon")), ("intel", ("intel", "arc "))):
            if any(m in low for m in marks):
                return vendor
    return ""


@dataclass
class Readiness:
    """What the NVIDIA path has and lacks on this machine, for the worker, the wizard and the test."""
    vendor: str
    via: str                       # "direct", "zluda" or ""
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing


def readiness(settings: dict) -> Readiness:
    from . import afx_runtime_dir, ar_runtime_dir, vfx_runtime_dir
    vendor = gpu_vendor()
    r = Readiness(vendor, "zluda" if vendor == "amd" and sys.platform == "win32" else "direct")
    if not any((afx_runtime_dir(settings.get("nvidia_afx_dir") or None),
                vfx_runtime_dir(settings.get("nvidia_vfx_dir") or None),
                ar_runtime_dir(settings.get("nvidia_ar_dir") or None))):
        r.missing.append("NVIDIA's Audio Effects, Video Effects or AR runtime")
    if r.via == "zluda":
        if not (zluda_dir() / "zluda.exe").is_file():
            r.missing.append(f"the bundled ZLUDA ({zluda_dir()})")
        if not translator_exe().is_file():
            r.missing.append(f"the bundled translator ({translator_exe()})")
        if hip_dir(settings) is None:
            r.missing.append("AMD's HIP runtime")
        if nvdisasm_path(settings) is None:
            r.notes.append("without nvdisasm, NVIDIA modules that carry only machine code cannot be translated")
    return r


def launch_spec(settings: dict) -> LaunchSpec:
    """The worker's command and environment for this machine."""
    cmd = default_command()
    env: dict[str, str] = {}
    root = Path(__file__).resolve().parents[2]
    if not getattr(sys, "frozen", False):
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH", "")]))
    logs = logs_dir()
    env["OPENBROADCAST_NVAFX_LOG"] = str(logs / "nvafx.log")       # NVIDIA's own Audio Effects log
    vendor = gpu_vendor()
    if sys.platform != "win32" or vendor != "amd":
        # NVIDIA GPUs run the runtimes directly; ZLUDA is for AMD GPUs only
        return LaunchSpec(cmd, env, str(root), via="direct")
    zluda = zluda_dir() / "zluda.exe"
    if not zluda.is_file():
        from .worker.client import WorkerError
        raise WorkerError(f"the bundled ZLUDA is missing ({zluda}); reinstall OpenBroadcast")
    cache = translation_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    env.update({
        # the translator handles NVIDIA's Ampere (sm_86) machine code: have the runtimes pick it
        "ZLUDA_CC": "8.6",
        "ZLUDA_SASS_PYTHON": str(translator_exe()),
        "ZLUDA_SASS_TRANSLATOR": "translate",
        "ZLUDA_SASS_TRANSLATOR_LOG": str(logs / "translator.jsonl"),
        "SASSLIFT_CACHE_DIR": str(cache),
    })
    if settings.get("zluda_rdna4_matrix"):
        # RDNA4's matrix instructions for NVIDIA's int8 multiplies (patch 0014); ZLUDA ignores it on
        # other GPUs. Its compiled modules are kept apart from the others'.
        env["ZLUDA_WMMA"] = "1"
    nvd = nvdisasm_path(settings)
    if nvd is not None:
        env["SASSLIFT_NVDISASM"] = str(nvd)
    hip = hip_dir(settings)
    if hip is not None:
        env["HIP_PATH"] = str(hip)
        env["PATH"] = os.pathsep.join([str(hip / "bin"), os.environ.get("PATH", "")])
    trace = settings.get("zluda_trace")
    if trace:
        # ZLUDA's tracer records every CUDA call and its result (the hardware test's "record CUDA
        # calls"); its folder is summarised for the export, never shared as it is
        Path(trace).mkdir(parents=True, exist_ok=True)
        env["ZLUDA_LOG_DIR"] = str(trace)
        # and every kernel launch is named in the translator's log before it starts, waited for,
        # and its device error logged: a launch is asynchronous, so otherwise a fault, a hang or a
        # crash cannot be put down to a kernel. Slower; for this diagnostic run only.
        env["ZLUDA_CHECK_LAUNCHES"] = "1"
        return LaunchSpec([str(zluda), "--zluda-trace", "--", *cmd], env, str(root), via="zluda")
    return LaunchSpec([str(zluda), "--", *cmd], env, str(root), via="zluda")
