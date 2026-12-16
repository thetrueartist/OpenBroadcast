"""Application engine: wires persistent state to the audio/video pipelines,
file processing and the agent gateway. UI-agnostic (used headless too)."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from . import catalog, inference, models, modes, sysinfo
from .log import get_logger
from .paths import data_dir, logs_dir, pictures_dir, recordings_dir
from .state import StateStore
from ..branding import APP_NAME, APP_VERSION
from ..i18n import N_, tr

log = get_logger("engine")

EventFn = Callable[[str, Any], None]

#: ZLUDA's hook adds a line to the translator's log for every module it loads, for good: 33 MB
#: after a few days of 1.1.21. Past LOG_LIMIT the file is cut to its last LOG_KEEP when the
#: application starts (no worker has it open then).
LOG_LIMIT = 24 << 20
LOG_KEEP = 4 << 20


def _trim_log(path: Path, limit: int = 0, keep: int = 0) -> bool:
    """Cut a log that has grown past `limit` to its last `keep` bytes, from the start of a line."""
    limit, keep = limit or LOG_LIMIT, keep or LOG_KEEP
    try:
        size = path.stat().st_size
        if size <= limit:
            return False
        with open(path, "rb") as f:
            f.seek(size - keep)
            f.readline()
            tail = f.read()
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(tail)
        os.replace(tmp, path)
        log.info("%s was %d MB: kept its last %d MB", path.name, size >> 20, len(tail) >> 20)
        return True
    except OSError:
        return False


class Engine:
    def __init__(self, state: Optional[StateStore] = None, enable_audio: bool = True, enable_video: bool = True):
        self.state = state or StateStore()
        s = self.state.settings()
        inference.configure(preferred=s.get("gpu_provider") or None, device_id=int(s.get("gpu_device_id", 0)))
        if s.get("audio_on_gpu"):
            os.environ["OPENBROADCAST_AUDIO_GPU"] = "1"
        self.enable_audio = enable_audio
        self.enable_video = enable_video
        self._listeners: list[EventFn] = []
        self._lock = threading.RLock()
        self.notifications: list[dict] = []
        self.mic_route = None
        self.speaker_route = None
        self.video = None
        self.files = None
        self.gateway = None
        self._cameras_cache: list = []
        self._cameras_ts = 0.0
        self._cam_lock = threading.Lock()
        self._mic_lock = threading.Lock()
        self._spk_lock = threading.Lock()
        self._cam_config = None
        self.started = False
        from ..nvidia.worker.service import NvidiaService
        from .paths import logs_dir
        self._nvidia_paused = ""
        self.nvidia = NvidiaService(self._nvidia_launch, self._nvidia_runtimes, self._on_nvidia_change,
                                    logs_dir() / "nvidia-worker.log",
                                    separate=not self.state.settings().get("nvidia_single_worker"))
        self.state.subscribe(self._on_state)

    # ----------------------------------------------------------------- events
    def subscribe(self, fn: EventFn) -> Callable[[], None]:
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    def emit(self, topic: str, payload: Any = None) -> None:
        for fn in list(self._listeners):
            try:
                fn(topic, payload)
            except Exception:  # noqa: BLE001
                log.exception("listener failed for %s", topic)

    def notify(self, message: str, level: str = "info", key: str = "") -> None:
        n = {"message": message, "level": level, "key": key, "ts": time.time()}
        self.notifications.append(n)
        self.notifications = self.notifications[-50:]
        log.log(30 if level == "warning" else 20, "notify: %s", message)
        self.emit("notification", n)

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self.started:
            return
        self.started = True
        self._note_last_session()
        _trim_log(logs_dir() / "translator.jsonl")
        threading.Thread(target=self._watch_memory, name="memory-log", daemon=True).start()
        self._apply_nvidia()
        if self.enable_audio:
            self._start_audio()
        if self.enable_video:
            self._start_video()
        self._start_files()
        if self.state.setting("gateway_enabled", False):
            self.start_gateway()
        threading.Thread(target=self._fetch_models, name="model-fetch", daemon=True).start()
        self.emit("engine:started")

    def _fetch_models(self) -> None:
        missing = [k for k in models.DEFAULT_SET if not models.is_available(k)]
        if not missing:
            return
        self.notify(tr("Downloading AI models in the background…"), "info", "MODELS_DOWNLOADING")
        last = {"t": 0.0}

        def prog(key, done, total):
            if time.time() - last["t"] > 0.5:
                last["t"] = time.time()
                self.emit("models:progress", {"key": key, "done": done, "total": total})
        ok = True
        for k in missing:
            ok &= models.ensure(k, progress=prog) is not None
        # rebuild audio chains so neural models replace the DSP fallbacks
        for route in (self.mic_route, self.speaker_route):
            if route is not None:
                route.chain.reload()
        self._apply_audio_effects(catalog.MICROPHONE)
        self._apply_audio_effects(catalog.SPEAKER)
        if self.video is not None:
            self.video.runner.hub.reload()
        self.emit("models:ready", ok)
        self.notify(tr("AI models ready.") if ok else tr("Some AI models could not be downloaded. Check your "
                                                         "connection and open Settings › AI processing › Manage "
                                                         "models."), "info" if ok else "warning", "MODELS_READY")

    def stop(self) -> None:
        for r in (self.mic_route, self.speaker_route):
            if r is not None:
                r.stop()
        if self.video is not None:
            self.video.stop()
        if self.files is not None:
            self.files.shutdown()
        if self.gateway is not None:
            self.gateway.stop()
        self.nvidia.stop()
        from .. import nvidia
        nvidia.set_factories()
        self.state.flush()
        self.started = False
        try:
            self._session_file().unlink(missing_ok=True)       # ended as it should
        except OSError:
            pass

    #: seconds between the log's lines about memory, and what is worth a warning: the application
    #: itself past this much (its preview once queued gigabytes of pictures), the computer with
    #: less than this left
    MEMORY_EVERY = 60.0
    MEMORY_WARN_PROCESS_MB = 4096
    MEMORY_WARN_AVAILABLE_MB = 1024

    def _watch_memory(self) -> None:
        """A line a minute in the log while the application runs: what it and the computer are
        using. In a hardware test's export it shows what led up to a computer that went down."""
        warned = False
        while self.started:
            m = sysinfo.memory()
            # every program's use of the GPU's memory: a model that takes a minute to load where it
            # took ten seconds (eye contact, 1.1.25) is explained by it or it is not
            m.update(sysinfo.gpu_memory())
            text = sysinfo.line(m)
            if text:
                low = (m.get("process_mb", 0) > self.MEMORY_WARN_PROCESS_MB
                       or m.get("available_mb", 1 << 30) < self.MEMORY_WARN_AVAILABLE_MB)
                if low and not warned:
                    log.warning("%s", text)
                else:
                    log.info("%s", text)
                warned = low
            end = time.monotonic() + self.MEMORY_EVERY
            while self.started and time.monotonic() < end:
                time.sleep(0.5)

    # ------------------------------------------------- how the last session ended
    def _session_file(self) -> Path:
        return data_dir() / "session.json"

    def _note_last_session(self) -> None:
        """A session leaves a note when it starts and takes it away when it ends. One that is still
        there was not ended: the application was killed or crashed, or the computer went down with
        it running. Said in the log, where a hardware test's export carries it."""
        f = self._session_file()
        try:
            if f.is_file():
                last = json.loads(f.read_text(encoding="utf-8"))
                log.warning("the last session (%s %s, started %s) did not end: the application or the computer "
                            "stopped while it was running", APP_NAME, last.get("version", "?"), last.get("started", "?"))
        except (OSError, ValueError):
            pass
        try:
            f.write_text(json.dumps({"version": APP_VERSION, "pid": os.getpid(),
                                     "started": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
        except OSError:
            pass

    # ----------------------------------------------------------------- NVIDIA
    def _nvidia_launch(self):
        from ..nvidia import runtime_env
        return runtime_env.launch_spec(self.state.settings())

    def _nvidia_runtimes(self) -> dict:
        from ..nvidia import afx_runtime_dir, ar_runtime_dir, vfx_runtime_dir
        s = self.state.settings()
        dirs = {"afx": afx_runtime_dir(s.get("nvidia_afx_dir") or None),
                "vfx": vfx_runtime_dir(s.get("nvidia_vfx_dir") or None),
                "ar": ar_runtime_dir(s.get("nvidia_ar_dir") or None)}
        return {k: str(v) if v else None for k, v in dirs.items()}

    def _apply_nvidia(self) -> None:
        """NVIDIA modes: NVIDIA's effects come from the worker process, which starts in the
        background; open models only: no worker."""
        from .. import nvidia
        if modes.wants_nvidia(modes.mode(self.state.settings())):
            nvidia.set_factories(audio=self.nvidia.audio, video=self.nvidia.video, ar=self.nvidia.ar)
            if not self._nvidia_paused:
                self.nvidia.ensure_started()
        else:
            nvidia.set_factories()
            self.nvidia.stop()

    def pause_effects(self, why: str) -> None:
        """Nothing of the application's on the GPU until resume_effects(): the hardware test
        measures this GPU alone. NVIDIA's workers are ended (in 1.1.22's test their effects took
        40% of the GPU, and their models a third of its memory), and no effect is processed in
        their place: in 1.1.24's test the workers were ended and the camera's effects went on,
        on OpenBroadcast's own models, which run on the same GPU. The camera and the microphone
        pass through unchanged meanwhile, and every effect says why."""
        self._nvidia_paused = why
        for route in (self.mic_route, self.speaker_route):
            if route is not None:
                route.chain.paused = why
        if self.video is not None:
            self.video.runner.paused = why
        if modes.wants_nvidia(modes.mode(self.state.settings())):
            self.nvidia.stop(why)
        self.emit("nvidia", self.nvidia.status())

    def resume_effects(self) -> None:
        if not self._nvidia_paused:
            return
        self._nvidia_paused = ""
        for route in (self.mic_route, self.speaker_route):
            if route is not None:
                route.chain.paused = ""
        if self.video is not None:
            self.video.runner.paused = ""
        if self.started:
            self._apply_nvidia()
            self._on_nvidia_change()

    def _on_nvidia_change(self, kind: Optional[str] = None) -> None:
        """A worker became ready, failed or restarted, or an audio model was loaded: rebuild the
        effects so each one runs, and reports, what is now available. `kind`: the runtime whose
        worker it was ("afx", "vfx", "ar"), or None for all of them (one process for everything).
        The microphone's and the speaker's effects are rebuilt, which resets their models' state,
        only for the audio worker; the camera's only for the video and AR workers."""
        self.emit("nvidia", self.nvidia.status())
        if not self.started:
            return
        s = self.state.settings()
        m = modes.mode(s)
        if kind in (None, "afx"):
            for section, route in ((catalog.MICROPHONE, self.mic_route), (catalog.SPEAKER, self.speaker_route)):
                if route is not None:
                    route.chain.reload(modes.legacy_engine(m), s.get("nvidia_afx_dir") or "",
                                       strict=m == modes.NVIDIA_ONLY)
                    self._apply_audio_effects(section)
        if kind in (None, "vfx", "ar") and self.video is not None:
            self._apply_video_engine()

    # ---------------------------------------------------------------- audio
    def _start_audio(self) -> None:
        from ..audio import devices as ad
        from ..audio.effects import AudioChain
        from ..audio.engine import AudioRoute
        if sys.platform.startswith("linux"):
            try:
                ad.ensure_linux_virtual_devices()
            except Exception as e:  # noqa: BLE001
                log.warning("virtual device setup failed: %s", e)
        s = self.state.settings()
        m = modes.mode(s)
        engine, nv_dir, strict = modes.legacy_engine(m), s.get("nvidia_afx_dir") or None, m == modes.NVIDIA_ONLY
        self.mic_route = AudioRoute("microphone", AudioChain(catalog.MICROPHONE, allow_download=False,
                                                             engine=engine, nvidia_dir=nv_dir, strict=strict))
        self.speaker_route = AudioRoute("speaker", AudioChain(catalog.SPEAKER, allow_download=False,
                                                              engine=engine, nvidia_dir=nv_dir, strict=strict),
                                        stereo=True)
        self._apply_audio_effects(catalog.MICROPHONE)
        self._apply_audio_effects(catalog.SPEAKER)
        threading.Thread(target=self._restart_mic, daemon=True).start()
        threading.Thread(target=self._restart_speaker, daemon=True).start()

    def _apply_audio_effects(self, section: str) -> None:
        route = self.mic_route if section == catalog.MICROPHONE else self.speaker_route
        if route is None:
            return
        try:
            route.chain.update(self.state.enabled_effects(section))
        except Exception as e:  # noqa: BLE001
            log.exception("audio effect update failed")
            self.notify(tr("Failed to update effect: {error}", error=e), "warning", "EFFECT_UPDATE_FAILED")

    def _restart_mic(self) -> None:
        with self._mic_lock:
            self._restart_mic_locked()

    def _restart_mic_locked(self) -> None:
        from ..audio import devices as ad
        if self.mic_route is None:
            return
        s = self.state.settings()
        sel = ad.find("input", self.state.section(catalog.MICROPHONE)["device"])
        vout = ad.virtual_mic_output(s.get("virtual_mic_device", ""))
        if sel is None:
            sel = ad.default_device("input")
            if sel is not None and self.state.section(catalog.MICROPHONE)["device"] is None:
                self.state.set_device(catalog.MICROPHONE, sel.id)
        if ad.would_self_loop(sel, vout) or (sel is not None and sel.is_virtual):
            alt = ad.default_device("input", physical=True)
            if alt is not None and alt.id != (sel and sel.id):
                self.notify(tr("To avoid a device self-loop, the microphone has been changed to {device}",
                               device=alt.name), "warning", "input-device-mic-endpoint-loop-msg")
                sel = alt
                self.state.set_device(catalog.MICROPHONE, alt.id)
        r = self.mic_route
        if r.running and r.input_device and sel and r.input_device.id == sel.id and \
                (r.output_device and r.output_device.id) == (vout and vout.id):
            return
        if vout is None and not getattr(self, "_vmic_warned", False):
            self._vmic_warned = True
            self.notify(tr("Virtual microphone not found.") + " " + ad.setup_instructions(), "warning",
                        "VIRTUAL_MICROPHONE_MISSING")
        self.mic_route.start(sel, vout)
        self.emit("audio:mic", self.mic_route.status())

    def _restart_speaker(self) -> None:
        with self._spk_lock:
            self._restart_speaker_locked()

    def _restart_speaker_locked(self) -> None:
        from ..audio import devices as ad
        if self.speaker_route is None:
            return
        s = self.state.settings()
        sel = ad.find("output", self.state.section(catalog.SPEAKER)["device"])
        if sel is None:
            sel = ad.default_device("output")
            if sel is not None and self.state.section(catalog.SPEAKER)["device"] is None:
                self.state.set_device(catalog.SPEAKER, sel.id)
        if sel is not None and sel.is_virtual:
            alt = ad.default_device("output", physical=True)
            if alt is not None:
                self.notify(tr("To avoid a device self-loop, the speaker has been changed to {device}",
                               device=alt.name), "warning", "speaker-endpoint-loop-msg")
                sel = alt
                self.state.set_device(catalog.SPEAKER, alt.id)
        vin = ad.virtual_speaker_input(s.get("virtual_speaker_device", ""), ad.virtual_mic_output(
            s.get("virtual_mic_device", "")))
        if vin is None:
            # nothing to process; keep the route idle but usable for the speaker test
            self.speaker_route.start(None, sel) if self.state.enabled_effects(catalog.SPEAKER) else None
            return
        r = self.speaker_route
        if r.running and r.input_device and r.input_device.id == vin.id and \
                (r.output_device and r.output_device.id) == (sel and sel.id):
            return
        self.speaker_route.start(vin, sel)
        self.emit("audio:speaker", self.speaker_route.status())

    # ---------------------------------------------------------------- video
    def _start_video(self) -> None:
        from ..video.pipeline import VideoPipeline
        from ..video.vcam import VirtualCamera
        s = self.state.settings()
        self.video = VideoPipeline(vcam=VirtualCamera(s.get("virtual_camera_backend", "auto")))
        self._apply_video_engine()
        self._apply_video_effects()
        self.video.start()
        threading.Thread(target=self._restart_camera, daemon=True).start()

    def _apply_video_engine(self) -> None:
        """NVIDIA's video models when the user chose them (Settings), else OpenBroadcast's."""
        if self.video is None:
            return
        from ..nvidia import load_ar_engine, load_video_engine
        s = self.state.settings()
        m = modes.mode(s)
        engine = modes.legacy_engine(m)
        hub = self.video.runner.hub
        vfx, why_vfx = load_video_engine(engine, s.get("nvidia_vfx_dir") or None)
        ar, why_ar = load_ar_engine(engine, s.get("nvidia_ar_dir") or None)
        hub.nvidia_requested = engine == "nvidia"
        hub.strict = m == modes.NVIDIA_ONLY
        hub.maxine_unavailable, hub.maxine_ar_unavailable = why_vfx, why_ar
        hub.set_maxine(vfx)
        hub.set_maxine_ar(ar)
        for eff in self.video.runner._effects.values():
            eff.last_engine = None      # report the new engine from the next frame on

    def cameras(self, refresh: bool = False) -> list:
        from ..video.camera import list_cameras
        if refresh or not self._cameras_cache or time.time() - self._cameras_ts > 10:
            try:
                self._cameras_cache = list_cameras()
            except Exception as e:  # noqa: BLE001
                log.warning("camera enumeration failed: %s", e)
                self._cameras_cache = []
            self._cameras_ts = time.time()
        return self._cameras_cache

    def _camera_info(self, device_id: Optional[str]):
        for c in self.cameras():
            if c.id == device_id:
                return c
        return None

    def _restart_camera(self, force: bool = False) -> None:
        with self._cam_lock:
            self._restart_camera_locked(force)

    def _restart_camera_locked(self, force: bool) -> None:
        if self.video is None:
            return
        sec = self.state.section(catalog.CAMERA)
        info = self._camera_info(sec["device"])
        if info is None:
            cams = self.cameras(refresh=True)
            info = cams[0] if cams else None
            if info is not None:
                self.state.set_device(catalog.CAMERA, info.id)
        res = sec.get("resolution") or {}
        w = int(res.get("width") or 1280)
        h = int(res.get("height") or 720)
        fps = float(res.get("frameRate") or 30)
        cfg = (info.id if info else None, w, h, fps, bool(self.video.framegen))
        if not force and cfg == self._cam_config and self.video.capture.is_open:
            return
        self._cam_config = cfg
        ok = self.video.open_camera(info, w, h, fps)
        if not ok:
            self._cam_config = None
        if info is not None and not ok:
            self.notify(tr(self.video.capture.error or N_("Camera unavailable")), "warning", "CAMERA_UNAVAILABLE")
        self.emit("camera:opened", self.video.status())

    def _apply_video_effects(self) -> None:
        if self.video is None:
            return
        sec = self.state.section(catalog.CAMERA)
        enabled = {k: v for k, v in sec["effects"].items() if v.get("enabled")}
        try:
            self.video.set_effects(enabled, sec.get("enabled", True))
        except Exception as e:  # noqa: BLE001
            log.exception("video effect update failed")
            self.notify(tr("Failed to update effect: {error}", error=e), "warning", "EFFECT_UPDATE_FAILED")

    # ---------------------------------------------------------------- files
    def _start_files(self) -> None:
        from ..files.processor import FileProcessor
        self.files = FileProcessor(self)

    # -------------------------------------------------------------- gateway
    def start_gateway(self) -> None:
        from ..gateway.server import GatewayServer
        if self.gateway is not None:
            return
        try:
            self.gateway = GatewayServer(self)
            self.gateway.start()
        except Exception as e:  # noqa: BLE001
            log.warning("agent gateway failed to start: %s", e)
            self.gateway = None

    def stop_gateway(self) -> None:
        if self.gateway is not None:
            self.gateway.stop()
            self.gateway = None

    # ------------------------------------------------------- state reactions
    def _on_state(self, topic: str, payload: Any) -> None:
        if topic in (f"effects:{catalog.MICROPHONE}", f"section:{catalog.MICROPHONE}"):
            self._apply_audio_effects(catalog.MICROPHONE)
        elif topic in (f"effects:{catalog.SPEAKER}", f"section:{catalog.SPEAKER}"):
            self._apply_audio_effects(catalog.SPEAKER)
            if self.speaker_route is not None and not self.speaker_route.running:
                threading.Thread(target=self._restart_speaker, daemon=True).start()
        elif topic in (f"effects:{catalog.CAMERA}", f"section:{catalog.CAMERA}"):
            prev_fg = bool(self.video and self.video.framegen)
            self._apply_video_effects()
            if self.video and bool(self.video.framegen) != prev_fg:
                threading.Thread(target=self._restart_camera, daemon=True).start()
        elif topic == f"device:{catalog.MICROPHONE}" and self.started:
            threading.Thread(target=self._restart_mic, daemon=True).start()
        elif topic == f"device:{catalog.SPEAKER}" and self.started:
            threading.Thread(target=self._restart_speaker, daemon=True).start()
        elif topic in (f"device:{catalog.CAMERA}", "camera:resolution") and self.started:
            threading.Thread(target=self._restart_camera, daemon=True).start()
        elif topic == "settings":
            p = payload or {}
            if "gpu_provider" in p or "gpu_device_id" in p:
                s = self.state.settings()
                inference.configure(preferred=s.get("gpu_provider") or "", device_id=int(s.get("gpu_device_id", 0)))
                self.notify(tr("GPU settings change applies after restarting the app."), "info", "RESTART_REQUIRED")
            if ("virtual_mic_device" in p or "virtual_speaker_device" in p) and self.started:
                threading.Thread(target=self._restart_mic, daemon=True).start()
                threading.Thread(target=self._restart_speaker, daemon=True).start()
            if "virtual_camera_backend" in p and self.video is not None:
                self.video.vcam.close()
                self.video.vcam.backend = p["virtual_camera_backend"]
                self.video.vcam.enabled = p["virtual_camera_backend"] != "none"
            # the worker's factories first: the video engine then comes from the worker (on an AMD
            # GPU NVIDIA's runtimes cannot run in this process)
            if any(k in p for k in ("inference_mode", "nvidia_afx_dir", "nvidia_vfx_dir", "nvidia_ar_dir",
                                    "hip_dir", "nvdisasm_path")):
                if any(k in p for k in ("nvidia_afx_dir", "nvidia_vfx_dir", "nvidia_ar_dir", "hip_dir",
                                        "nvdisasm_path")):
                    self.nvidia.stop()            # restart with the new runtimes
                self._apply_nvidia()
            if ("inference_mode" in p or "nvidia_vfx_dir" in p or "nvidia_ar_dir" in p) and self.video is not None:
                self._apply_video_engine()
            if "inference_mode" in p or "nvidia_afx_dir" in p:
                s = self.state.settings()
                for section, route in ((catalog.MICROPHONE, self.mic_route), (catalog.SPEAKER, self.speaker_route)):
                    if route is not None:
                        m = modes.mode(s)
                        route.chain.reload(modes.legacy_engine(m), s.get("nvidia_afx_dir") or "",
                                           strict=m == modes.NVIDIA_ONLY)
                        self._apply_audio_effects(section)
            if "gateway_enabled" in p:
                (self.start_gateway if p["gateway_enabled"] else self.stop_gateway)()
        self.emit(topic, payload)

    # ================================================== public API (UI + MCP)
    def list_devices(self, kind: str = "all") -> dict:
        from ..audio import devices as ad
        out: dict = {}
        if kind in ("all", "camera"):
            sel = self.state.section(catalog.CAMERA)
            cur = None
            if self.video is not None and self.video.capture.is_open:
                c = self.video.capture
                from ..video.camera import res_label
                cur = {"width": c.width, "height": c.height, "frameRate": round(c.fps), "label": res_label(c.width, c.height)}
            out["cameras"] = [c.public(c.id == sel["device"], cur if c.id == sel["device"] else None)
                              for c in self.cameras()]
        if kind in ("all", "microphone"):
            sel = self.state.section(catalog.MICROPHONE)["device"]
            out["microphones"] = [{"id": d.id, "name": d.name, "active": d.id == sel}
                                  for d in ad.list_devices("input") if not d.is_virtual]
        if kind in ("all", "speaker"):
            sel = self.state.section(catalog.SPEAKER)["device"]
            out["speakers"] = [{"id": d.id, "name": d.name, "active": d.id == sel}
                               for d in ad.list_devices("output") if not d.is_virtual]
        if not any(out.get(k) for k in out):
            out["note"] = "No devices detected yet. The app may still be initializing — retry in a moment."
        return out

    def device_selected(self, section: str) -> bool:
        dev = self.state.section(section)["device"]
        if not dev:
            return False
        if section == catalog.CAMERA:
            return any(c.id == dev for c in self.cameras())
        from ..audio import devices as ad
        return ad.find("input" if section == catalog.MICROPHONE else "output", dev) is not None

    def effect_state(self, section: Optional[str] = None) -> dict:
        sections = [section] if section and section != "all" else list(catalog.SECTIONS)
        out: dict = {}
        warnings = []
        for s in sections:
            sec = self.state.section(s)
            effs = {}
            for eid, v in sec["effects"].items():
                spec = catalog.BY_ID[eid]
                d = {"enabled": bool(v.get("enabled")) and sec.get("enabled", True)}
                for p in spec.params:
                    if p.name in v and not (p.type == "string" and not v[p.name] and p.name != "imagePath"):
                        d[p.name] = v[p.name]
                effs[eid] = d
            out[s] = effs
            enabled = [k for k, v in effs.items() if v["enabled"]]
            if enabled and not self.device_selected(s):
                warnings.append({"code": "device_not_selected", "deviceType": s, "affectedEffects": enabled,
                                 "message": f"No {s} is selected. The listed effects are configured as enabled "
                                            "but are not currently applied."})
        if warnings:
            out["warnings"] = warnings
        return out

    def set_effect_ui(self, effect_id: str, enabled: Optional[bool] = None, params: Optional[dict] = None) -> dict:
        """UI semantics: enabling an effect turns conflicting effects off."""
        if enabled and effect_id == "background_replace":
            p = (params or {}).get("imagePath") or self.state.effect(effect_id).get("imagePath")
            if p and not os.path.isfile(p):
                self.notify(tr("Selected image is not available on disk"), "warning", "BACKGROUND_MISSING")
        return self.state.set_effect(effect_id, enabled, params, exclusive=True)

    def available_effects(self) -> set[str]:
        return set(catalog.BY_ID)

    # -------------------------------------------------------------- devices
    def set_active_device(self, kind: str, device_id: str) -> Optional[str]:
        section = {"camera": catalog.CAMERA, "microphone": catalog.MICROPHONE, "speaker": catalog.SPEAKER}[kind]
        self.state.set_device(section, device_id)
        return device_id

    def set_camera_resolution(self, width: int, height: int, fps: Optional[float]) -> None:
        self.state.set_camera_resolution(width, height, fps)

    # --------------------------------------------------------------- extras
    def snapshot(self) -> Optional[str]:
        if self.video is None:
            return None
        path = pictures_dir() / f"snapshot_{datetime.now():%Y-%m-%d_%H_%M_%S}.png"
        if self.video.snapshot(str(path)):
            self.notify(tr("Saved snapshot at {path}", path=path), "info", "SNAPSHOT_SAVED")
            return str(path)
        self.notify(tr("Unable to save snapshot. Check permissions of the 'Pictures' user folder and that the "
                       "disk is not full."), "warning", "SNAPSHOT_FAILED")
        return None

    def toggle_section(self, section: str) -> bool:
        cur = self.state.section(section).get("enabled", True)
        self.state.set_section_enabled(section, not cur)
        return not cur

    def status(self) -> dict:
        return {
            "backend": inference.describe_backend(),
            "providers": inference.available_providers(),
            "microphone": self.mic_route.status() if self.mic_route else None,
            "speaker": self.speaker_route.status() if self.speaker_route else None,
            "camera": self.video.status() if self.video else None,
            "models": [m.__dict__ for m in models.status()],
            "gateway": self.gateway.url if self.gateway else None,
        }

    def recordings_path(self) -> Path:
        return recordings_dir()
