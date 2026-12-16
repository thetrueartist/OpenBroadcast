"""Which engine produced each effect's output, for the interface and the status API.

Every audio and video effect reports a dict:

    {"engine": "nvidia-maxine" | "openbroadcast" | "failed", "detail": str,
     "fallback": str | None, "error": str | None}

"nvidia-maxine" only when NVIDIA's own runtime processed the effect's most recent block or frame.
When NVIDIA's engine was chosen but OpenBroadcast's ran instead (NVIDIA preferred mode: no runtime,
the runtime failed to load, or a call failed), "fallback" says why, so a result from an open model is
never presented as NVIDIA's. "failed" (NVIDIA only mode) means no engine processed the effect: NVIDIA's
could not run, "error" says why, and the input passed through unchanged.

While NVIDIA's model for an effect is being loaded the dict also has "loading" (what is loading):
the engine is then what processed the frame meanwhile, OpenBroadcast's own (NVIDIA preferred) or
none (NVIDIA only), and NVIDIA's takes over when the load is done.
"""
from __future__ import annotations

from typing import Optional

NVIDIA = "nvidia-maxine"
OPEN = "openbroadcast"
FAILED = "failed"


class StrictRefusal(Exception):
    """NVIDIA only mode: an open model was about to run; it does not, and the effect reports this
    reason as its failure instead."""


class NotReady(Exception):
    """NVIDIA's model for a call is being loaded: the call works once it is. Not a failure, and
    not a reason to stop asking NVIDIA's engine."""


class MatteGone(Exception):
    """A call named the matte NVIDIA's runtime kept on the GPU for a frame, and it is not there any
    more (the worker started again, or another caller's matte replaced it). Not a failure of the
    effect: the caller makes the matte again, or sends its own copy."""


class StrictLoading(StrictRefusal):
    """NVIDIA only mode while NVIDIA's model is being loaded: nothing processes the frame yet."""


def strict(hub) -> bool:
    """Whether NVIDIA only mode is in force for a vision hub (or anything with the same flags)."""
    return bool(getattr(hub, "strict", False) and getattr(hub, "nvidia_requested", False))


def info(engine: str, detail: str = "", fallback: Optional[str] = None, error: Optional[str] = None) -> dict:
    return {"engine": engine, "detail": detail, "fallback": fallback or None, "error": error or None}


def failed(reason: str) -> dict:
    return info(FAILED, "", None, reason)


def loading(reason: str, open_detail: Optional[str] = None) -> dict:
    """NVIDIA's model is being loaded (`reason` says which). `open_detail`: what OpenBroadcast's own
    engine ran on this frame meanwhile; None when nothing did (NVIDIA only: the frame is unchanged)."""
    i = info(OPEN, open_detail, reason) if open_detail else failed(reason)
    i["loading"] = reason
    return i


def describe(i: Optional[dict]) -> tuple[str, str]:
    """(text, kind) for the interface; kind is "nvidia", "fallback", "failed", "loading" or "open"."""
    from ..i18n import tr
    if not i:
        return "", "open"
    detail = i.get("detail") or ""
    if i.get("loading"):
        if i.get("engine") == OPEN:
            return (tr("NVIDIA's model is loading ({reason}). Until it is ready: OpenBroadcast ({detail})",
                       reason=i["loading"], detail=detail), "loading")
        return (tr("NVIDIA's model is loading ({reason}). The effect starts when it is ready.",
                   reason=i["loading"]), "loading")
    if i.get("engine") == FAILED:
        return (tr("Not running (NVIDIA only mode): NVIDIA's model could not run: {reason}",
                   reason=i.get("error") or ""), "failed")
    if i.get("engine") == NVIDIA:
        return tr("Engine: NVIDIA Maxine, original model ({detail})", detail=detail), "nvidia"
    if i.get("fallback"):
        return (tr("Engine: OpenBroadcast ({detail}). NVIDIA's model was chosen but is not running: {reason}",
                   detail=detail, reason=i["fallback"]), "fallback")
    return tr("Engine: OpenBroadcast ({detail})", detail=detail), "open"
