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


def afx_runtime_dir(setting: Optional[str] = None) -> Optional[Path]:
    """The Audio Effects runtime folder: NVAudioEffects.dll with a models/ folder beside it
    (`compat/afx_harness.py prepare` lays NVIDIA's redistributable out this way)."""
    for cand in (setting, os.environ.get(ENV_DIR)):
        if cand and (Path(cand) / "models").is_dir():
            return Path(cand)
    return None


def vfx_runtime_dir(setting: Optional[str] = None) -> Optional[Path]:
    """The Video Effects runtime folder: NVVideoEffects.dll and NVCVImage.dll with models/."""
    for cand in (setting, os.environ.get(ENV_VFX_DIR)):
        if cand and (Path(cand) / "models").is_dir():
            return Path(cand)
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
    runtime = vfx_runtime_dir(setting_dir)
    if runtime is None:
        why = "no NVIDIA Video Effects folder is set (Settings > AI processing)"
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
    for cand in (setting, os.environ.get(ENV_AR_DIR)):
        if cand and (Path(cand) / "models").is_dir():
            return Path(cand)
    return None


def load_ar_engine(setting_engine: str, setting_dir: Optional[str]) -> tuple:
    """As load_video_engine, for NVIDIA's AR features (auto frame, eye contact)."""
    if setting_engine != "nvidia":
        return None, None
    if ar_factory() is not None:
        try:
            return ar_factory()(), None
        except Exception as e:  # noqa: BLE001
            return None, str(e)
    runtime = ar_runtime_dir(setting_dir)
    if runtime is None:
        return None, "no NVIDIA AR folder is set (Settings > AI processing)"
    try:
        from .ar import MaxineAR
        return MaxineAR(runtime), None
    except Exception as e:  # noqa: BLE001
        logging.getLogger("openbroadcast.nvidia").warning("NVIDIA AR engine unavailable (%s)", e)
        return None, f"NVIDIA AR did not load: {type(e).__name__}: {e}"


def ar_engine(setting_engine: str, setting_dir: Optional[str]):
    """NVIDIA's AR features (auto frame, eye contact) with the NVIDIA video engine, else None."""
    return load_ar_engine(setting_engine, setting_dir)[0]
