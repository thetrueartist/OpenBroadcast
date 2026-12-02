"""Runs the NVIDIA worker for the engine.

When the inference mode wants NVIDIA's engine, the service starts the worker, loads NVIDIA's models
in it in the background (the first load on an AMD GPU translates and compiles their GPU code, which
can take minutes), and then hands the pipelines ready proxies through the factories in
openbroadcast.nvidia. Until then a request for an NVIDIA effect raises with the current state, so
each effect reports "loading" (and falls back, or, in NVIDIA only mode, does not run) instead of
blocking the audio or video thread.

If the worker dies, requests raise with the reason; the service starts a new worker, at most three
times in five minutes, so a runtime that crashes on start does not loop.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

from ...core.log import get_logger
from .client import ARProxy, AudioProxy, LaunchSpec, VideoProxy, WorkerClient, WorkerError

log = get_logger("nvidia.service")

#: audio models loaded ahead of use, in this order
PREWARM_AUDIO = ("noise_removal", "room_echo_removal", "noise_and_echo_removal")


class NvidiaService:
    def __init__(self, launch: Callable[[], LaunchSpec], runtimes: Callable[[], dict],
                 on_change: Optional[Callable[[], None]] = None, log_path: Optional[Path] = None):
        self._launch = launch
        self._runtimes = runtimes
        self._on_change = on_change or (lambda: None)
        self._log_path = log_path
        self.client: Optional[WorkerClient] = None
        self.state = "off"           # off | starting | loading | ready | failed
        self.detail = ""
        self.hello: dict = {}
        self.via = ""
        self._audio: dict[str, list] = {}
        self._video: Optional[VideoProxy] = None
        self._ar: Optional[ARProxy] = None
        self._lock = threading.RLock()
        self._restarts: deque = deque(maxlen=3)
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle ---------------------------------------------------------------------------------
    def status(self) -> dict:
        return {"state": self.state, "detail": self.detail, "via": self.via,
                "device": (self.hello.get("cuda") or {}), "pid": self.hello.get("pid")}

    def ensure_started(self) -> None:
        with self._lock:
            if self.state in ("starting", "loading", "ready") and (self.client is None or self.client.alive()
                                                                   or self.state == "starting"):
                return
            now = time.monotonic()
            if len(self._restarts) == self._restarts.maxlen and now - self._restarts[0] < 300:
                self._set("failed", f"{self.detail} (not restarted again: it stopped three times in five minutes)")
                return
            self._restarts.append(now)
            self._set("starting", "starting the NVIDIA worker")
            self._thread = threading.Thread(target=self._start, name="nvidia-worker-start", daemon=True)
            self._thread.start()

    def _set(self, state: str, detail: str) -> None:
        self.state, self.detail = state, detail
        log.info("NVIDIA worker: %s (%s)", state, detail)

    def _start(self) -> None:
        try:
            runtimes = self._runtimes()
            if not any(runtimes.values()):
                self._set("failed", "NVIDIA's runtimes are not set up (run the setup in Settings)")
                return
            with self._lock:                      # a dead worker's proxies and buffers go first
                old, self.client = self.client, None
                stale = [p for lst in self._audio.values() for p in lst] + [self._video, self._ar]
                self._audio, self._video, self._ar = {}, None, None
            for p in stale:
                if p is not None:
                    p.close()
            if old is not None:
                old.stop()
            spec = self._launch()
            self.via = spec.via
            client = WorkerClient(spec, self._log_path)
            self.hello = client.start()
            log.info("NVIDIA worker started (%s): %s", spec.via, (self.hello or {}).get("cuda"))
            with self._lock:
                self.client = client
            self._set("loading", "loading NVIDIA's models (the first time on this GPU can take minutes)")
            self._on_change()
            if runtimes.get("afx"):
                for eid in PREWARM_AUDIO:
                    try:
                        self._audio.setdefault(eid, []).append(AudioProxy(client, eid, runtimes["afx"]))
                    except WorkerError as e:
                        log.warning("NVIDIA %s did not load: %s", eid, e)
                        self._audio.setdefault(eid, [])
                        self._audio_error = str(e)
                        if not client.alive():
                            raise
            if runtimes.get("vfx"):
                self._video = VideoProxy(client, runtimes["vfx"])
            if runtimes.get("ar"):
                self._ar = ARProxy(client, runtimes["ar"])
            self._set("ready", f"running ({spec.via})")
        except Exception as e:  # noqa: BLE001
            reason = str(e) if isinstance(e, WorkerError) else f"{type(e).__name__}: {e}"
            self._set("failed", reason)
        self._on_change()

    def stop(self) -> None:
        with self._lock:
            for lst in self._audio.values():
                for p in lst:
                    p.close()
            self._audio = {}
            for p in (self._video, self._ar):
                if p is not None:
                    p.close()
            self._video = self._ar = None
            if self.client is not None:
                self.client.stop()
            self.client = None
            self._set("off", "")

    # -- factories (openbroadcast.nvidia.set_factories) ------------------------------------------
    def _check(self) -> WorkerClient:
        if self.client is not None and not self.client.alive() and self.state == "ready":
            why = self.client.failure()
            self._set("failed", why)
            self.ensure_started()
            raise WorkerError(f"{why}; starting it again")
        if self.state != "ready" or self.client is None:
            raise WorkerError(self.detail or "the NVIDIA worker is not running")
        return self.client

    def audio(self, effect_id: str):
        client = self._check()
        with self._lock:
            pool = self._audio.get(effect_id)
            if pool:
                return pool.pop()
        runtime = self._runtimes().get("afx")
        if not runtime:
            raise WorkerError("NVIDIA's Audio Effects runtime is not set up (run the setup in Settings)")
        return AudioProxy(client, effect_id, runtime)

    def video(self):
        self._check()
        if self._video is None:
            raise WorkerError("NVIDIA's Video Effects runtime is not set up (run the setup in Settings)")
        return self._video

    def ar(self):
        self._check()
        if self._ar is None:
            raise WorkerError("NVIDIA's AR runtime is not set up (run the setup in Settings)")
        return self._ar
