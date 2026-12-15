"""Runs the NVIDIA worker for the engine.

When the inference mode wants NVIDIA's engine, the service starts the worker and hands the
pipelines proxies through the factories in openbroadcast.nvidia. The worker is ready as soon as it
answers: video and AR are then available, and each loads a model at its first use, in the
background (openbroadcast/nvidia/worker/client.py). An audio model is loaded when an effect first
asks for it, also in the background: the request raises Loading, the effect runs as its mode says
meanwhile (OpenBroadcast's model, or nothing in NVIDIA only mode), and the pipelines are rebuilt
when the model is in. A loaded audio model is kept when its effect is switched off, so switching
it on again is immediate. The first load of a model on an AMD GPU translates and compiles its GPU
code, which can take minutes; later loads take seconds.

1.1.19 loaded three audio models before anything else was available: two and a half minutes on an
RX 9070 XT during which every effect ran on OpenBroadcast's models, whatever was switched on.

Each of NVIDIA's runtimes has a worker process of its own: audio, video and AR (NvidiaService
below; _RuntimeWorker is one of them). In one process, loading a model holds NVIDIA's runtime and
the driver for seconds at a time and every other effect's calls wait behind it: on an RX 9070 XT
(1.1.21) switching on super resolution, whose model took a minute to load, put noise removal and
background blur on their stand-ins for that minute and the microphone's effects with them. A load
in one process does not hold up another process's calls.

If the worker dies, requests raise with the reason and the client tells the service (on_lost),
which starts a new worker, at most three times in five minutes, so a runtime that crashes on start
does not loop, and has the pipelines rebuilt around it. In 1.1.20 nothing did: a camera's effects
kept the dead worker's proxies and ran on OpenBroadcast's models until the application was started
again.
"""
from __future__ import annotations

import inspect
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

from ...core.log import get_logger
from . import client as _client
from .client import ARProxy, AudioProxy, LaunchSpec, Loading, VideoProxy, WorkerClient, WorkerError

log = get_logger("nvidia.service")

#: after an audio model failed to load, how long until it is tried again
RETRY_AUDIO_AFTER = 60.0


class _RuntimeWorker:
    """One worker process and what was loaded in it. `name` says whose it is in messages ("video");
    empty for a worker that serves every runtime."""

    def __init__(self, launch: Callable[[], LaunchSpec], runtimes: Callable[[], dict],
                 on_change: Optional[Callable[[], None]] = None, log_path: Optional[Path] = None,
                 name: str = ""):
        self.name = name
        self._worker = f"NVIDIA {name} worker" if name else "NVIDIA worker"
        self._launch = launch
        self._runtimes = runtimes
        self._on_change = on_change or (lambda: None)
        self._log_path = log_path
        self.client: Optional[WorkerClient] = None
        self.state = "off"           # off | starting | loading | ready | failed
        self.detail = ""
        self.hello: dict = {}
        self.via = ""
        self._audio: dict[str, list] = {}            # effect id -> loaded proxies nobody is using
        self._audio_loading: set = set()
        self._audio_failed: dict = {}                # effect id -> (why, when)
        self._video: Optional[VideoProxy] = None
        self._ar: Optional[ARProxy] = None
        self._lock = threading.RLock()
        self._restarts: deque = deque(maxlen=3)
        self._thread: Optional[threading.Thread] = None
        #: counts the starts and the stops: a start that finds it moved on was stopped, or
        #: replaced, while it ran, and ends the worker it has just started
        self._epoch = 0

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
            self._set("starting", f"starting the {self._worker}")
            self._epoch += 1
            self._thread = threading.Thread(target=self._start, args=(self._epoch,), name="nvidia-worker-start",
                                            daemon=True)
            self._thread.start()

    def _set(self, state: str, detail: str) -> None:
        self.state, self.detail = state, detail
        log.info("%s: %s (%s)", self._worker, state, detail)

    def _start(self, epoch: int) -> None:
        client = None
        try:
            runtimes = self._runtimes()
            if not any(runtimes.values()):
                with self._lock:
                    if self._epoch == epoch:
                        self._set("failed", "NVIDIA's runtimes are not set up (run the setup in Settings)")
                return
            with self._lock:                      # a dead worker's proxies and buffers go first
                if self._epoch != epoch:
                    return
                old, self.client = self.client, None
                stale = [p for lst in self._audio.values() for p in lst] + [self._video, self._ar]
                self._audio, self._video, self._ar = {}, None, None
                self._audio_loading, self._audio_failed = set(), {}
            for p in stale:
                if p is not None:
                    getattr(p, "destroy", p.close)()
            if old is not None:
                old.stop()
            spec = self._launch()
            client = WorkerClient(spec, self._log_path)
            client.on_lost = self._lost
            hello = client.start()
            log.info("%s started (%s): %s", self._worker, spec.via, (hello or {}).get("cuda"))
            # the live camera never waits for a model: its proxies load in the background
            video = ar = None
            if runtimes.get("vfx"):
                video = VideoProxy(client, runtimes["vfx"], wait_for_loads=False,
                                   frame_timeout=_client.LIVE_FRAME_TIMEOUT)
            if runtimes.get("ar"):
                ar = ARProxy(client, runtimes["ar"], wait_for_loads=False,
                             frame_timeout=_client.LIVE_FRAME_TIMEOUT)
            with self._lock:
                if self._epoch == epoch:
                    self.client, self.hello, self.via = client, hello, spec.via
                    self._video, self._ar = video, ar
                    self._set("ready", f"running ({spec.via})")
                    client = None
        except Exception as e:  # noqa: BLE001
            reason = str(e) if isinstance(e, WorkerError) else f"{type(e).__name__}: {e}"
            with self._lock:
                if self._epoch == epoch:
                    self._set("failed", reason)
        if client is not None:
            # stopped, or started again, while this start ran (it takes seconds): nobody has this
            # worker, and nobody would end it
            log.info("%s: stopped while it was starting; ending the process it started", self._worker)
            client.stop()
            return
        self._on_change()

    def _lost(self, client: WorkerClient) -> None:
        """The worker went away under a call (it crashed, or was ended because it did not answer).
        The effects' proxies are of no use any more and nothing would ask for new ones: start a
        worker again here, and have the pipelines rebuilt around it. Not in the caller's thread,
        which is the camera's or the microphone's."""
        def again() -> None:
            with self._lock:
                if self.client is not client or self.state != "ready":
                    return
                self._set("failed", client.failure(wait=2.0) or f"the {self._worker} stopped")
            self._on_change()                     # the effects say why, and run as their mode says
            self.ensure_started()
        threading.Thread(target=again, name="nvidia-worker-lost", daemon=True).start()

    def stop(self, why: str = "") -> None:
        """`why`: what its effects say while it is off (paused for the hardware test)."""
        with self._lock:
            for lst in self._audio.values():
                for p in lst:
                    p.destroy()
            self._audio = {}
            self._audio_loading, self._audio_failed = set(), {}
            for p in (self._video, self._ar):
                if p is not None:
                    p.close()
            self._video = self._ar = None
            if self.client is not None:
                # a call that was under way is told the worker was stopped, and why: not "the
                # worker stopped with exit code 1", which reads as a crash
                self.client._stopped_why = why or "the engine was switched off"
                self.client.stop()
            self.client = None
            self._epoch += 1                      # a start in progress ends what it starts
            self._set("off", why)

    # -- factories (openbroadcast.nvidia.set_factories) ------------------------------------------
    def _check(self) -> WorkerClient:
        if self.client is not None and not self.client.alive() and self.state == "ready":
            why = self.client.failure()
            self._set("failed", why)
            self.ensure_started()
            raise WorkerError(f"{why}; starting it again")
        if self.state != "ready" or self.client is None:
            raise WorkerError(self.detail or f"the {self._worker} is not running")
        return self.client

    def audio(self, effect_id: str):
        """A loaded proxy for the effect, or Loading while its model is loaded in the background
        (the pipelines are rebuilt through on_change when it is in)."""
        client = self._check()
        runtime = self._runtimes().get("afx")
        if not runtime:
            raise WorkerError("NVIDIA's Audio Effects runtime is not set up (run the setup in Settings)")
        with self._lock:
            pool = self._audio.get(effect_id)
            if pool:
                return pool.pop()
            failed = self._audio_failed.get(effect_id)
            if failed and time.monotonic() - failed[1] < RETRY_AUDIO_AFTER:
                raise WorkerError(failed[0])
            if effect_id not in self._audio_loading:
                self._audio_loading.add(effect_id)
                threading.Thread(target=self._load_audio, args=(client, effect_id, runtime),
                                 name=f"nvidia-load-{effect_id}", daemon=True).start()
        raise Loading(f"loading NVIDIA's {effect_id.replace('_', ' ')} model")

    def _load_audio(self, client: WorkerClient, effect_id: str, runtime: str) -> None:
        t0 = time.monotonic()
        try:
            proxy = AudioProxy(client, effect_id, runtime)
            proxy.release = self._give_back
            with self._lock:
                if self.client is client:
                    self._audio.setdefault(effect_id, []).append(proxy)
                    self._audio_failed.pop(effect_id, None)
                    proxy = None
            if proxy is not None:                  # the worker was replaced meanwhile
                proxy.destroy()
                return
            log.info("NVIDIA's %s model loaded in %.1f s", effect_id, time.monotonic() - t0)
        except Exception as e:  # noqa: BLE001
            why = str(e) if isinstance(e, WorkerError) else f"{type(e).__name__}: {e}"
            log.warning("NVIDIA's %s model did not load after %.1f s: %s", effect_id, time.monotonic() - t0, why)
            with self._lock:
                self._audio_failed[effect_id] = (why, time.monotonic())
        finally:
            with self._lock:
                self._audio_loading.discard(effect_id)
        self._on_change()

    def _give_back(self, proxy: AudioProxy) -> None:
        """An effect is done with its proxy: the model stays loaded for whoever asks next."""
        client = self.client
        if client is not None and proxy.ch.client is client and client.alive():
            try:
                proxy.reset()                     # or before its next block, if an answer is owed
            except WorkerError:
                proxy.destroy()
                return
            with self._lock:
                if self.client is client:
                    self._audio.setdefault(proxy.effect_id, []).append(proxy)
                    return
        proxy.destroy()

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


class NvidiaService:
    """NVIDIA's engine for the application: a worker process for each runtime that is set up,
    started together, each restarted by itself if it is lost. `separate` False keeps them all in
    one process, as before 1.1.22."""

    RUNTIMES = ("afx", "vfx", "ar")
    NAMES = {"afx": "audio", "vfx": "video", "ar": "AR"}
    NOT_SET_UP = {"afx": "NVIDIA's Audio Effects runtime is not set up (run the setup in Settings)",
                  "vfx": "NVIDIA's Video Effects runtime is not set up (run the setup in Settings)",
                  "ar": "NVIDIA's AR runtime is not set up (run the setup in Settings)"}

    def __init__(self, launch: Callable[[], LaunchSpec], runtimes: Callable[[], dict],
                 on_change: Optional[Callable[[], None]] = None, log_path: Optional[Path] = None,
                 separate: bool = True):
        self._runtimes = runtimes
        self._wanted = False
        self._off = ""                                 # why, when it was stopped for a reason

        def changed(kind: str) -> Optional[Callable[[], None]]:
            """`on_change` for one runtime's worker: told which runtime it was, if it takes that
            (so that a change of the video worker does not rebuild the microphone's effects)."""
            try:
                told = on_change is not None and len(inspect.signature(on_change).parameters) >= 1
            except (TypeError, ValueError):
                told = False
            return (lambda: on_change(kind)) if told else on_change
        if separate:
            def only(kind: str) -> Callable[[], dict]:
                return lambda: {kind: runtimes().get(kind)}

            def log_for(kind: str) -> Optional[Path]:
                # a file each: a worker's reason for stopping is read from what it wrote itself
                return log_path.with_name(f"{log_path.stem}-{kind}{log_path.suffix}") if log_path else None
            self.workers = {k: _RuntimeWorker(launch, only(k), changed(k), log_for(k), self.NAMES[k])
                            for k in self.RUNTIMES}
        else:
            one = _RuntimeWorker(launch, runtimes, on_change, log_path)
            self.workers = {k: one for k in self.RUNTIMES}

    def _set_up(self) -> list:
        """The workers whose runtime is set up, each once."""
        runtimes = self._runtimes()
        return list(dict.fromkeys(w for k, w in self.workers.items() if runtimes.get(k)))

    # -- lifecycle ---------------------------------------------------------------------------------
    def ensure_started(self) -> None:
        self._wanted = True
        self._off = ""
        for w in self._set_up():
            w.ensure_started()

    def stop(self, why: str = "") -> None:
        self._wanted = False
        self._off = why
        for w in dict.fromkeys(self.workers.values()):
            w.stop(why)

    # -- what the interface shows: one engine ------------------------------------------------------
    @property
    def state(self) -> str:
        return self._summary()[0]

    @property
    def detail(self) -> str:
        return self._summary()[1]

    def _summary(self) -> tuple:
        workers = self._set_up()
        if not self._wanted:
            return "off", self._off
        if not workers:
            return "failed", "NVIDIA's runtimes are not set up (run the setup in Settings)"
        failed = [w for w in workers if w.state == "failed"]
        if failed:
            running = [w.name for w in workers if w.state == "ready" and w.name]
            why = "; ".join(f"{w.name}: {w.detail}" if w.name else w.detail for w in failed)
            return "failed", why + (f" ({' and '.join(running)} still running)" if running else "")
        starting = [w for w in workers if w.state != "ready"]
        if starting:
            return "starting", starting[0].detail or "starting the NVIDIA worker"
        return "ready", workers[0].detail

    def _first(self) -> Optional[_RuntimeWorker]:
        workers = self._set_up()
        return next((w for w in workers if w.state == "ready"), workers[0] if workers else None)

    @property
    def hello(self) -> dict:
        w = self._first()
        return w.hello if w else {}

    @property
    def via(self) -> str:
        w = self._first()
        return w.via if w else ""

    @property
    def client(self) -> Optional[WorkerClient]:
        """A worker's client (the video one's where there is one): for whoever has to look at "the"
        worker. `clients` has each."""
        return self.clients.get("vfx") or next(iter(self.clients.values()), None)

    @property
    def clients(self) -> dict:
        return {k: w.client for k, w in self.workers.items() if w.client is not None}

    def status(self) -> dict:
        state, detail = self._summary()
        hello = self.hello
        return {"state": state, "detail": detail, "via": self.via, "device": (hello.get("cuda") or {}),
                "pid": hello.get("pid"),
                "workers": {k: w.status() for k, w in self.workers.items() if w in self._set_up()}}

    # -- factories (openbroadcast.nvidia.set_factories) ------------------------------------------
    def _for(self, kind: str) -> _RuntimeWorker:
        if not self._runtimes().get(kind):
            raise WorkerError(self.NOT_SET_UP[kind])
        return self.workers[kind]

    def audio(self, effect_id: str):
        return self._for("afx").audio(effect_id)

    def video(self):
        return self._for("vfx").video()

    def ar(self):
        return self._for("ar").ar()

