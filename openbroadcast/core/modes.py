"""The inference mode: which engine runs the effects.

| mode | NVIDIA's runtime | open models |
|---|---|---|
| ``nvidia_preferred`` | for every effect NVIDIA provides | for the others, and when NVIDIA's cannot run (disclosed per effect, with the reason) |
| ``nvidia_only`` | for every effect NVIDIA provides | never: an effect NVIDIA cannot run is shown as failed, with diagnostics, and does not process |
| ``open_only`` | never | always |

The mode is the user's choice, made in the setup wizard or in Settings, and is never changed by the
application. Until it is chosen (a new install, or an upgrade from 1.0, which had per-engine
settings and no mode) ``mode()`` returns ``""`` and the open models run; the setup wizard asks.

NVIDIA's runtime on AMD hardware is experimental until it has been validated on hardware; the
interface labels it so.
"""
from __future__ import annotations

NVIDIA_PREFERRED = "nvidia_preferred"
NVIDIA_ONLY = "nvidia_only"
OPEN_ONLY = "open_only"
MODES = (NVIDIA_PREFERRED, NVIDIA_ONLY, OPEN_ONLY)


def mode(settings: dict) -> str:
    """The chosen mode, or "" if none has been chosen."""
    m = settings.get("inference_mode") or ""
    return m if m in MODES else ""


def migrate(settings: dict) -> dict:
    """Settings changes for a profile written before modes existed. A 1.0 user who had chosen
    NVIDIA's engine (for audio or video) keeps NVIDIA first, with fallback, as 1.0 behaved; anyone
    else has no mode yet and is asked by the setup wizard. Nothing is changed for a profile that
    already has a mode."""
    if "inference_mode" in settings:
        return {}
    if "nvidia" in (settings.get("audio_engine"), settings.get("video_engine")):
        return {"inference_mode": NVIDIA_PREFERRED}
    return {"inference_mode": ""}


def wants_nvidia(m: str) -> bool:
    return m in (NVIDIA_PREFERRED, NVIDIA_ONLY)


def allows_open(m: str) -> bool:
    """Whether an open model may run an effect (never in NVIDIA only)."""
    return m != NVIDIA_ONLY


def legacy_engine(m: str) -> str:
    """The engine name the effect factories take: "nvidia" or "openbroadcast"."""
    return "nvidia" if wants_nvidia(m) else "openbroadcast"


def label(m: str) -> str:
    from ..i18n import tr
    return {NVIDIA_PREFERRED: tr("NVIDIA preferred (experimental)"),
            NVIDIA_ONLY: tr("NVIDIA only (strict, experimental)"),
            OPEN_ONLY: tr("Open models only"),
            "": tr("Not chosen yet (open models run until setup is completed)")}[m]
