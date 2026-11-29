"""Per-user data locations (config, models, logs, snapshots, file output)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from ..branding import APP_ID, APP_NAME


def _base_config_dir() -> Path:
    override = os.environ.get("OPENBROADCAST_HOME")
    if override:
        return Path(override)
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / APP_ID
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_ID
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / APP_ID


def _base_data_dir() -> Path:
    override = os.environ.get("OPENBROADCAST_HOME")
    if override:
        return Path(override)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / APP_ID
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_ID
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_ID


def config_dir() -> Path:
    p = _base_config_dir()
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir() -> Path:
    p = _base_data_dir()
    p.mkdir(parents=True, exist_ok=True)
    return p


def bundled_dir() -> Path:
    """Directory containing files shipped with the app (PyInstaller aware)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[2]


def models_dir() -> Path:
    override = os.environ.get("OPENBROADCAST_MODELS")
    p = Path(override) if override else data_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def bundled_models_dir() -> Path:
    return bundled_dir() / "models"


def logs_dir() -> Path:
    p = data_dir() / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def assets_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "assets"


def pictures_dir() -> Path:
    pics = Path.home() / "Pictures"
    target = pics / APP_NAME if pics.exists() else data_dir() / "snapshots"
    target.mkdir(parents=True, exist_ok=True)
    return target


def default_output_dir() -> Path:
    videos = Path.home() / "Videos"
    target = (videos if videos.exists() else data_dir()) / APP_NAME
    target.mkdir(parents=True, exist_ok=True)
    return target


def recordings_dir() -> Path:
    p = data_dir() / "recordings"
    p.mkdir(parents=True, exist_ok=True)
    return p
