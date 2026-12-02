"""NVIDIA's original Maxine runtimes as an optional effect engine.

OpenBroadcast's own effects run on open models (see docs/FEATURE_PARITY.md). This package drives
NVIDIA's unmodified runtimes instead, through their public C APIs, from a folder the user supplies:
on an NVIDIA GPU directly, on an AMD GPU through ZLUDA and this project's translator
(docs/nvidia-runtime-parity.md). Effects produced this way report their engine as
``nvidia-maxine`` so the interface can say which engine made them. Nothing NVIDIA ships is part of
this repository.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

ENGINE = "nvidia-maxine"

#: Where NVIDIA effects come from when the worker process runs them (openbroadcast/nvidia/worker):
#: callables that build proxy effects. None: NVIDIA's runtime is loaded into this process instead.
_factories: dict = {"audio": None, "video": None, "ar": None}


#: Microsoft's C++ runtime, which NVIDIA's libraries import (NVAudioEffects, NVVideoEffects, nvARPose)
CPP_RUNTIME = ("msvcp140.dll",)


def cpp_runtime_to_load(system_dir: Path, bundle_dir: Optional[Path]) -> list[Path]:
    """The bundled copies of Microsoft's C++ runtime to load before NVIDIA's libraries: those
    Windows does not have (it has them when the Visual C++ Redistributable is installed). The
    installed app carries Microsoft's redistributable copy in its own folder, which is not on the
    search path NVIDIA's libraries are loaded with; loaded once by full path, the loader reuses it."""
    if bundle_dir is None:
        return []
    return [Path(bundle_dir) / n for n in CPP_RUNTIME
            if not (Path(system_dir) / n).is_file() and (Path(bundle_dir) / n).is_file()]


def prepare_dll_search(runtime_dir) -> None:
    """Before loading NVIDIA's libraries from runtime_dir (Windows): their dependencies beside them
    (TensorRT, cuBLAS, NPP...) and Microsoft's C++ runtime they import."""
    import sys
    if sys.platform != "win32":
        return
    import ctypes
    os.add_dll_directory(str(runtime_dir))
    system_dir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    bundle = getattr(sys, "_MEIPASS", None)
    for dll in cpp_runtime_to_load(system_dir, Path(bundle) if bundle else None):
        try:
            ctypes.WinDLL(str(dll))
            logging.getLogger("openbroadcast.nvidia").info(
                "loaded the bundled %s for NVIDIA's libraries (not installed in Windows)", dll.name)
        except OSError as e:
            logging.getLogger("openbroadcast.nvidia").warning("could not load the bundled %s: %s", dll, e)


def set_factories(audio=None, video=None, ar=None) -> None:
    _factories.update(audio=audio, video=video, ar=ar)


def audio_factory():
    return _factories["audio"]


def video_factory():
    return _factories["video"]


def ar_factory():
    return _factories["ar"]
ENV_DIR = "OPENBROADCAST_NVIDIA_AFX"
ENV_VFX_DIR = "OPENBROADCAST_NVIDIA_VFX"
ENV_AR_DIR = "OPENBROADCAST_NVIDIA_AR"


def _protected_roots() -> list:
    """Folders no other standard user of this computer can change: this user's OpenBroadcast data
    folder (in the user's own profile) and the folder NVIDIA's installers install into under Program
    Files (administrators only; not all of Program Files, where other software sometimes leaves
    folders every user can write to)."""
    from ..core.paths import data_dir
    roots = [data_dir()]
    for var in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(var):
            roots.append(Path(os.environ[var]) / "NVIDIA Corporation")
    return roots


def resolved_trusted(path, strict: bool = True) -> Optional[Path]:
    """The fully resolved form of `path` if it lies in a protected folder, else None. Load from the
    returned path, never from the one given: a junction or link in the given path (in a folder
    another user can change) could be re-pointed between this check and the load, but the resolved
    path lies entirely in folders only this user or an administrator can change."""
    try:
        p = Path(path).resolve(strict=strict)
    except (OSError, RuntimeError, ValueError):
        return None
    pn = os.path.normcase(str(p))
    for root in _protected_roots():
        try:
            r = os.path.normcase(str(Path(root).resolve()))
        except (OSError, RuntimeError, ValueError):
            continue
        if pn == r or pn.startswith(r.rstrip(os.sep) + os.sep):
            return p
    return None


def trusted_location(path) -> bool:
    """Whether NVIDIA's DLLs may be loaded from `path`. A folder another user can write to (a new
    folder at the root of a drive, for example, which every user may change by default) could hold
    a planted DLL that would then run as this user, so runtimes are loaded only from protected
    folders; the setup copies a checked runtime into the data folder when it is anywhere else."""
    return resolved_trusted(path, strict=False) is not None


def _runtime_dir(setting: Optional[str], env_name: str) -> Optional[Path]:
    """A configured folder, resolved, only if it is protected (resolved_trusted); a folder named in
    the environment, which only this user's own processes can set, as given."""
    if setting:
        p = resolved_trusted(setting)
        if p is not None and (p / "models").is_dir():
            return p
    env = os.environ.get(env_name)
    if env and (Path(env) / "models").is_dir():
        return Path(env)
    return None


def checked_runtime(kind: str, path: str) -> Path:
    """The folder the worker loads a runtime from: the resolved form of a protected folder, or
    exactly the folder named in the environment. Anything else is refused, whoever asked."""
    env = os.environ.get({"afx": ENV_DIR, "vfx": ENV_VFX_DIR, "ar": ENV_AR_DIR}[kind])
    if env and os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(env)):
        return Path(path)
    p = resolved_trusted(path)
    if p is None:
        raise ValueError(f"{path} is not a folder OpenBroadcast loads NVIDIA's runtimes from: another user of "
                         f"this computer could change it")
    return p


def runtime_problem(setting: Optional[str], name: str) -> str:
    """Why no runtime folder is used, for the effect's message."""
    if setting and (Path(setting) / "models").is_dir() and not trusted_location(setting):
        return (f"the NVIDIA {name} folder {setting} can be changed by other users of this computer, so its "
                f"DLLs are not loaded; run the setup again (Settings › Effects engine › Run setup…) to check "
                f"it and keep a private copy")
    return f"NVIDIA's {name} runtime is not set up (Settings › Effects engine › Run setup…)"


def afx_runtime_dir(setting: Optional[str] = None) -> Optional[Path]:
    """The Audio Effects runtime folder: NVAudioEffects.dll with a models/ folder beside it
    (`compat/afx_harness.py prepare` lays NVIDIA's redistributable out this way)."""
    return _runtime_dir(setting, ENV_DIR)


def vfx_runtime_dir(setting: Optional[str] = None) -> Optional[Path]:
    """The Video Effects runtime folder: NVVideoEffects.dll and NVCVImage.dll with models/."""
    return _runtime_dir(setting, ENV_VFX_DIR)


def in_process_refused(name: str) -> Optional[str]:
    """Why NVIDIA's runtime `name` must not be loaded in the application's own process, or None.
    On a GPU that is not NVIDIA's, NVIDIA's runtimes run only in the NVIDIA worker, under ZLUDA:
    loaded in the application they find no NVIDIA driver, and a crash there would end the app."""
    from .runtime_env import gpu_vendor
    vendor = gpu_vendor()
    if vendor and vendor != "nvidia":
        return f"NVIDIA's {name} runs only in the NVIDIA worker on this GPU, and the worker is not running"
    return None


def load_video_engine(setting_engine: str, setting_dir: Optional[str]) -> tuple:
    """(NVIDIA's video models, None) if chosen and loadable; (None, why not) if chosen but not
    loadable; (None, None) if OpenBroadcast's engine is chosen."""
    if setting_engine != "nvidia":
        return None, None
    if video_factory() is not None:               # NVIDIA's runtime in the worker process
        try:
            return video_factory()(), None
        except Exception as e:  # noqa: BLE001
            return None, str(e)
    why = in_process_refused("Video Effects")
    if why:
        return None, why
    runtime = vfx_runtime_dir(setting_dir)
    if runtime is None:
        why = runtime_problem(setting_dir, "Video Effects")
        logging.getLogger("openbroadcast.nvidia").warning("NVIDIA video engine: %s", why)
        return None, why
    try:
        from .vfx import MaxineVideo
        return MaxineVideo(runtime), None
    except Exception as e:  # noqa: BLE001
        logging.getLogger("openbroadcast.nvidia").warning("NVIDIA video engine unavailable (%s)", e)
        return None, f"NVIDIA Video Effects did not load: {type(e).__name__}: {e}"


def video_engine(setting_engine: str, setting_dir: Optional[str]):
    """NVIDIA's video models if chosen and loadable, else None (OpenBroadcast's own run)."""
    return load_video_engine(setting_engine, setting_dir)[0]


def ar_runtime_dir(setting: Optional[str] = None) -> Optional[Path]:
    """The AR runtime folder: nvARPose.dll and NVCVImage.dll with models/."""
    return _runtime_dir(setting, ENV_AR_DIR)


def load_ar_engine(setting_engine: str, setting_dir: Optional[str]) -> tuple:
    """As load_video_engine, for NVIDIA's AR features (auto frame, eye contact)."""
    if setting_engine != "nvidia":
        return None, None
    if ar_factory() is not None:
        try:
            return ar_factory()(), None
        except Exception as e:  # noqa: BLE001
            return None, str(e)
    why = in_process_refused("AR")
    if why:
        return None, why
    runtime = ar_runtime_dir(setting_dir)
    if runtime is None:
        return None, runtime_problem(setting_dir, "AR")
    try:
        from .ar import MaxineAR
        return MaxineAR(runtime), None
    except Exception as e:  # noqa: BLE001
        logging.getLogger("openbroadcast.nvidia").warning("NVIDIA AR engine unavailable (%s)", e)
        return None, f"NVIDIA AR did not load: {type(e).__name__}: {e}"


def ar_engine(setting_engine: str, setting_dir: Optional[str]):
    """NVIDIA's AR features (auto frame, eye contact) with the NVIDIA video engine, else None."""
    return load_ar_engine(setting_engine, setting_dir)[0]
