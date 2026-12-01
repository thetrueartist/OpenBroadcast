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


def afx_runtime_dir(setting: Optional[str] = None) -> Optional[Path]:
    """The Audio Effects runtime folder: NVAudioEffects.dll with a models/ folder beside it
    (`compat/afx_harness.py prepare` lays NVIDIA's redistributable out this way)."""
    for cand in (setting, os.environ.get(ENV_DIR)):
        if cand and (Path(cand) / "models").is_dir():
            return Path(cand)
    return None
