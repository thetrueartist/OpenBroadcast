"""NVIDIA's original Maxine runtimes as an optional effect engine.

OpenBroadcast's own effects run on open models (see docs/FEATURE_PARITY.md). This package drives
NVIDIA's unmodified runtimes instead, through their public C APIs, from a folder the user supplies:
on an NVIDIA GPU directly, on an AMD GPU through ZLUDA and this project's translator
(docs/nvidia-runtime-parity.md). Effects produced this way report their engine as
``nvidia-maxine`` so the interface can say which engine made them. Nothing NVIDIA ships is part of
this repository.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

ENGINE = "nvidia-maxine"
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


def video_engine(setting_engine: str, setting_dir: Optional[str]):
    """NVIDIA's video models if chosen and loadable, else None (OpenBroadcast's own run)."""
    if setting_engine != "nvidia":
        return None
    runtime = vfx_runtime_dir(setting_dir)
    if runtime is None:
        import logging
        logging.getLogger("openbroadcast.nvidia").warning(
            "NVIDIA video engine selected but no Video Effects runtime is configured")
        return None
    try:
        from .vfx import MaxineVideo
        return MaxineVideo(runtime)
    except Exception as e:  # noqa: BLE001
        import logging
        logging.getLogger("openbroadcast.nvidia").warning("NVIDIA video engine unavailable (%s)", e)
        return None


def ar_runtime_dir(setting: Optional[str] = None) -> Optional[Path]:
    """The AR runtime folder: nvARPose.dll and NVCVImage.dll with models/."""
    for cand in (setting, os.environ.get(ENV_AR_DIR)):
        if cand and (Path(cand) / "models").is_dir():
            return Path(cand)
    return None


def ar_engine(setting_engine: str, setting_dir: Optional[str]):
    """NVIDIA's AR features (auto frame, eye contact) with the NVIDIA video engine, else None."""
    if setting_engine != "nvidia":
        return None
    runtime = ar_runtime_dir(setting_dir)
    if runtime is None:
        return None
    try:
        from .ar import MaxineAR
        return MaxineAR(runtime)
    except Exception as e:  # noqa: BLE001
        import logging
        logging.getLogger("openbroadcast.nvidia").warning("NVIDIA AR engine unavailable (%s)", e)
        return None
