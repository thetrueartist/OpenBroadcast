"""Persistent, observable application state (devices, effects, settings)."""
from __future__ import annotations

import copy
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from . import catalog
from .log import get_logger
from .paths import config_dir

log = get_logger("state")

DEFAULT_SETTINGS = {
    "theme": "dark",  # dark | light | system
    "language": "system",
    "launch_on_startup": False,
    "close_to_tray": True,
    "start_minimized": False,
    "show_walkthrough": True,
    "gpu_provider": "",  # "" = auto
    "gpu_device_id": 0,
    "audio_on_gpu": False,
    "virtual_camera_backend": "auto",  # auto | obs | unitycapture | v4l2loopback | none
    "virtual_mic_device": "",  # output device the processed mic is written to ("" = auto-detect)
    "virtual_speaker_device": "",  # input device apps play into for speaker effects ("" = auto-detect)
    "mic_monitor": False,
    "camera_output_fps": 30,
    "gateway_enabled": False,          # opt-in: a local MCP server other programs can drive
    "pause_live_during_files": False,
    "output_folder": "",
    "hotkeys": {
        "toggle_camera": "ctrl+alt+shift+c",
        "toggle_microphone": "ctrl+alt+shift+m",
        "toggle_speaker": "ctrl+alt+shift+s",
        "snapshot": "",
    },
    "hotkeys_enabled": True,
    "file_output": {"format": "auto", "video_bitrate_kbps": 0, "audio_bitrate_kbps": 192,
                    "audio_sample_rate": 48000},
    "background_images": [],
    # which engine runs the effects (core/modes.py): nvidia_preferred | nvidia_only | open_only, or
    # "" until the user chooses in the setup wizard or Settings
    "inference_mode": "",
    "setup_completed": False,
    # the setup revision last finished or offered (ui/setup_wizard.SETUP_REVISION)
    "setup_revision": 0,
    # NVIDIA licences the user accepted in the setup before a package was unpacked: {SHA-256 of the
    # licence text NVIDIA's installer shows: date}
    "nvidia_licences_accepted": {},
    # 1.0's per-engine choice, kept only to migrate it (core/modes.migrate)
    "audio_engine": "openbroadcast",
    "nvidia_afx_dir": "",
    # and the Video Effects runtime: background matte, background blur, video noise removal
    "video_engine": "openbroadcast",
    "nvidia_vfx_dir": "",
    # the AR runtime, used with the video engine for auto frame and eye contact
    "nvidia_ar_dir": "",
    # NVIDIA's audio, video and AR runtimes each run in a worker process of their own, so that
    # loading a model for one does not hold up the others. True puts them back in one process (the
    # arrangement up to 1.1.21); read when the application starts. Not in the interface.
    "nvidia_single_worker": False,
    # Radeon RX 9000 (RDNA4): NVIDIA's int8 tensor-core multiplies run on the GPU's own matrix
    # instructions instead of ZLUDA's emulation of them (ZLUDA_WMMA, compat/zluda-patches 0014).
    # Experimental; read when NVIDIA's workers start; no effect on other GPUs.
    "zluda_rdna4_matrix": False,
}


STATE_VERSION = 2
#: Defaults that changed to NVIDIA's own with version 2 of the saved state: (section, effect,
#: setting, the old default, the new). A saved value that is still the old default was never
#: chosen, and becomes the new one; any other value is the user's and stays.
_DEFAULTS_CHANGED = {
    2: ((catalog.CAMERA, "video_noise_removal", "strength", 0.6, 0.0),
        (catalog.MICROPHONE, "room_echo_removal", "strength", 0.8, 1.0),
        (catalog.SPEAKER, "speaker_echo_removal", "strength", 0.8, 1.0)),
}


def _new_defaults(raw: dict) -> dict:
    """A saved state brought to this version's defaults (see _DEFAULTS_CHANGED)."""
    try:
        saved = int(raw.get("version", 1))
    except (TypeError, ValueError):
        saved = 1
    for version in sorted(v for v in _DEFAULTS_CHANGED if v > saved):
        for section, effect, name, old, new in _DEFAULTS_CHANGED[version]:
            params = ((raw.get(section) or {}).get("effects") or {}).get(effect)
            if isinstance(params, dict) and isinstance(params.get(name), (int, float)) \
                    and abs(float(params[name]) - old) < 1e-9:
                params[name] = new
    raw["version"] = STATE_VERSION
    return raw


def _default_section(section: str) -> dict:
    effects = {}
    for e in catalog.effects_for(section):
        effects[e.id] = {"enabled": e.default_enabled, **e.defaults()}
    d: dict[str, Any] = {"device": None, "enabled": True, "effects": effects}
    if section == catalog.CAMERA:
        d.update({"resolution": None, "mirror_preview": True})
    return d


def default_state() -> dict:
    return {
        "version": STATE_VERSION,
        catalog.CAMERA: _default_section(catalog.CAMERA),
        catalog.MICROPHONE: _default_section(catalog.MICROPHONE),
        catalog.SPEAKER: _default_section(catalog.SPEAKER),
        "settings": copy.deepcopy(DEFAULT_SETTINGS),
    }


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


Listener = Callable[[str, Any], None]


class StateStore:
    """Thread-safe state with JSON persistence and change notifications.

    Listeners receive ``(topic, payload)`` where topic is one of
    ``effects:<section>``, ``device:<section>``, ``section:<section>``,
    ``settings``, ``camera:resolution``.
    """

    def __init__(self, path: Optional[Path] = None, autosave: bool = True):
        self.path = Path(path) if path else config_dir() / "state.json"
        self._lock = threading.RLock()
        self._listeners: list[Listener] = []
        self._autosave = autosave
        self._dirty = False
        self._save_timer: Optional[threading.Timer] = None
        self._data = default_state()
        self._live_snapshot: Optional[dict] = None
        self.load()

    # ----------------------------------------------------------- persistence
    def load(self) -> None:
        try:
            if self.path.is_file():
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                from .modes import migrate
                if isinstance(raw.get("settings"), dict):
                    raw["settings"].update(migrate(raw["settings"]))
                raw = _new_defaults(raw)
                with self._lock:
                    self._data = _merge(default_state(), raw)
                    # drop effects that no longer exist
                    for s in catalog.SECTIONS:
                        eff = self._data[s]["effects"]
                        for k in list(eff):
                            if k not in catalog.BY_ID:
                                eff.pop(k)
        except Exception as e:  # noqa: BLE001
            log.warning("Could not load state (%s); using defaults", e)

    def save(self) -> None:
        with self._lock:
            data = json.dumps(self._data, indent=2)
            self._dirty = False
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(data, encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as e:
            log.warning("Could not save state: %s", e)

    def _schedule_save(self) -> None:
        if not self._autosave:
            return
        self._dirty = True
        if self._save_timer is not None:
            self._save_timer.cancel()
        self._save_timer = threading.Timer(0.5, self.save)
        self._save_timer.daemon = True
        self._save_timer.start()

    def flush(self) -> None:
        if self._save_timer is not None:
            self._save_timer.cancel()
        if self._dirty:
            self.save()

    # ------------------------------------------------------------- listeners
    def subscribe(self, fn: Listener) -> Callable[[], None]:
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    def _emit(self, topic: str, payload: Any) -> None:
        for fn in list(self._listeners):
            try:
                fn(topic, payload)
            except Exception:  # noqa: BLE001
                log.exception("state listener failed for %s", topic)

    # --------------------------------------------------------------- getters
    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    def section(self, section: str) -> dict:
        with self._lock:
            return copy.deepcopy(self._data[section])

    def effect(self, effect_id: str) -> dict:
        spec = catalog.BY_ID[effect_id]
        with self._lock:
            return copy.deepcopy(self._data[spec.section]["effects"][effect_id])

    def enabled_effects(self, section: str) -> dict[str, dict]:
        with self._lock:
            sec = self._data[section]
            if not sec.get("enabled", True):
                return {}
            return {k: copy.deepcopy(v) for k, v in sec["effects"].items() if v.get("enabled")}

    def settings(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data["settings"])

    def setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return copy.deepcopy(self._data["settings"].get(key, default))

    # --------------------------------------------------------------- setters
    def set_effect(self, effect_id: str, enabled: Optional[bool] = None, params: Optional[dict] = None,
                   exclusive: bool = True) -> dict:
        """Update one effect.

        Returns ``{"applied": bool, "conflictsWith": [...], "disabled": [...]}``.
        With ``exclusive=True`` (UI behaviour) conflicting effects are turned
        off; with ``exclusive=False`` (agent behaviour) the change is skipped.
        """
        spec = catalog.BY_ID[effect_id]
        clean = catalog.validate_params(effect_id, params) if params else {}
        disabled: list[str] = []
        with self._lock:
            effects = self._data[spec.section]["effects"]
            cur = effects[effect_id]
            if enabled:
                active_conflicts = [c for c in catalog.conflicts_of(effect_id) if effects.get(c, {}).get("enabled")]
                if active_conflicts and not exclusive:
                    return {"applied": False, "conflictsWith": active_conflicts, "disabled": []}
                for c in active_conflicts:
                    effects[c]["enabled"] = False
                    disabled.append(c)
            if enabled is not None:
                cur["enabled"] = bool(enabled)
            if clean and (enabled is None or enabled):
                cur.update(clean)
            payload = copy.deepcopy(self._data[spec.section]["effects"])
        self._schedule_save()
        self._emit(f"effects:{spec.section}", payload)
        return {"applied": True, "conflictsWith": [], "disabled": disabled}

    def set_section_enabled(self, section: str, enabled: bool) -> None:
        with self._lock:
            self._data[section]["enabled"] = bool(enabled)
        self._schedule_save()
        self._emit(f"section:{section}", bool(enabled))
        self._emit(f"effects:{section}", self.section(section)["effects"])

    def set_device(self, section: str, device_id: Optional[str]) -> None:
        with self._lock:
            if self._data[section]["device"] == device_id:
                return
            self._data[section]["device"] = device_id
        self._schedule_save()
        self._emit(f"device:{section}", device_id)

    def set_camera_resolution(self, width: int, height: int, fps: Optional[float]) -> None:
        with self._lock:
            self._data[catalog.CAMERA]["resolution"] = {"width": int(width), "height": int(height),
                                                        "frameRate": float(fps) if fps else None}
        self._schedule_save()
        self._emit("camera:resolution", self._data[catalog.CAMERA]["resolution"])

    def set_camera_option(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[catalog.CAMERA][key] = value
        self._schedule_save()
        self._emit(f"camera:{key}", value)

    def update_settings(self, **kwargs: Any) -> None:
        with self._lock:
            for k, v in kwargs.items():
                if isinstance(v, dict) and isinstance(self._data["settings"].get(k), dict):
                    self._data["settings"][k].update(v)
                else:
                    self._data["settings"][k] = v
        self._schedule_save()
        self._emit("settings", kwargs)

    # ------------------------------------------- live snapshot (file mode)
    def suspend_live(self) -> None:
        """Remember live effect state while file processing owns the pipeline."""
        with self._lock:
            if self._live_snapshot is None:
                self._live_snapshot = {s: copy.deepcopy(self._data[s]) for s in catalog.SECTIONS}
                self._live_snapshot["_ts"] = time.time()

    def has_live_snapshot(self) -> bool:
        return self._live_snapshot is not None

    def restore_live(self) -> bool:
        with self._lock:
            snap = self._live_snapshot
            self._live_snapshot = None
            if snap is None:
                return False
            for s in catalog.SECTIONS:
                self._data[s] = snap[s]
        self._schedule_save()
        for s in catalog.SECTIONS:
            self._emit(f"effects:{s}", self.section(s)["effects"])
        return True
