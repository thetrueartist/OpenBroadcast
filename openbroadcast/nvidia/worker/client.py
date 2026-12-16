"""The application's side of the NVIDIA worker: start it, talk to it, notice when it dies.

Proxies stand in for NVIDIA's effect objects with the same interface as the in-process bindings
(openbroadcast/nvidia/afx.py, vfx.py, ar.py), so the audio and video pipelines do not change. Each
proxy has its own connection, so a slow video call never delays audio. A call that times out or
finds the worker gone raises WorkerError; the pipelines treat that like any NVIDIA failure (fall
back and say why, or, in NVIDIA only mode, stop the effect and say why).

The first call that needs a model loads it, which takes seconds once its GPU code is cached and
minutes the first time on a GPU. The live camera does not wait for that (wait_for_loads False):
the load runs in the background, calls raise Loading until it is done, and the pipeline shows the
frame as it can meanwhile. On an RX 9070 XT the camera stood still for 37 to 52 s at the first use
of each effect, and again whenever a setting needed another model.
"""
from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from multiprocessing.connection import Client
from pathlib import Path
from typing import Optional

import numpy as np

from ...core import engines
from ...core.log import get_logger
from . import protocol

log = get_logger("nvidia.worker")


class WorkerError(RuntimeError):
    """The worker is gone, timed out, or refused a request."""


class Loading(WorkerError, engines.NotReady):
    """NVIDIA's runtime is loading what the call needs, or is busy loading something else on the
    same connection. Not a failure: the same call works once the load is done."""


class MatteGone(WorkerError, engines.MatteGone):
    """The worker does not hold the matte a call named any more (VideoProxy.matte_u8)."""


class _BehindALoad(Exception):
    """A call waited its short while and a model is being loaded in the worker."""


#: after a load failed, how long until it is tried again (a frame asks many times a second)
RETRY_LOAD_AFTER = 30.0
#: how long a call that loads a model may take: the first load on a GPU translates and compiles the
#: model's GPU code. (The offline runs on a CPU, compat/mockcuda, raise it.)
OPEN_TIMEOUT = 900.0
#: how long a frame of video and a block of audio wait for their answer once their models are
#: loaded. An answer that takes longer is late, not lost: the call is given up (Loading), the effect
#: carries on as its mode says, and the answer is dropped when it comes.
FRAME_TIMEOUT = 3.0
BLOCK_TIMEOUT = 0.5
#: and how long a frame of the live camera waits: the camera stands still for as long as its frame
#: does, and a second of that is already a camera that looks stuck
LIVE_FRAME_TIMEOUT = 1.0
#: A worker is taken to be stuck in a GPU call, and ended, when it has owed an answer for this long
#: and no model was loaded in that time. It is ended with every model in it, and loading them all
#: again takes a minute, so this is for a worker that is really stuck. On an RX 9070 XT (1.1.21) a
#: block of audio waited more than BLOCK_TIMEOUT behind another effect's first frames six times in
#: a morning, each just after that effect's model had loaded; the worker was ended each time, and
#: every effect loaded its model again.
STUCK_AFTER = 30.0
#: while a model is being loaded in the worker, how long a frame of video and a block of audio wait
#: for their answer before going on without it. Loading takes the driver's locks for seconds at a
#: time, and a call for another effect then waits behind it: that is not a stuck worker. On an
#: RX 9070 XT (1.1.20) such a call took 250 ms on average and sometimes more than FRAME_TIMEOUT,
#: after which the worker was ended, with every model in it.
BUSY_FRAME_TIMEOUT = 0.05
BUSY_BLOCK_TIMEOUT = 0.02
#: after a call was given up that way, how long until that connection asks again
BUSY_RETRY_AFTER = 1.0
#: A frame whose answer came late is given longer the next time, up to this. A model that takes a
#: little more than its limit for every frame would otherwise never show one: each frame given
#: up, worked out by the GPU all the same, and dropped. A frame that takes longer than this is too
#: slow to use live, and the effect says how long it took.
SLOW_FRAME_LIMIT = 3.0


@dataclass
class LaunchSpec:
    """How to start the worker: `command` gets the address arguments appended."""
    command: list[str]
    env: dict = field(default_factory=dict)
    cwd: Optional[str] = None
    #: shown in diagnostics: "direct" or "zluda"
    via: str = "direct"


def default_command() -> list[str]:
    """How to run the worker: the installed app's console executable (its output goes to the
    worker log; the windowed one has no standard streams), or this Python from a checkout."""
    if getattr(sys, "frozen", False):
        cli = Path(sys.executable).with_name("OpenBroadcastCLI.exe" if sys.platform == "win32" else "OpenBroadcastCLI")
        return [str(cli if cli.is_file() else sys.executable), "--nvidia-worker"]
    return [sys.executable, "-m", "openbroadcast.nvidia.worker"]


class Channel:
    """One authenticated connection, its shared-memory block, and a lock: requests on a channel
    are sequential."""

    def __init__(self, client: "WorkerClient", conn):
        self.client = client
        self.conn = conn
        self.lock = threading.Lock()
        self.shm: Optional[shared_memory.SharedMemory] = None
        self.broken: Optional[str] = None
        #: an answer the worker still owes to a call that was given up while a model was loading;
        #: it is read and dropped before the connection is used again
        self.owed = False
        self._quiet_until = 0.0
        self._owed_what = ""
        self._owed_since = 0.0
        #: how long the last call took, when that was longer than its limit and nothing was loading
        self._late = 0.0

    def request(self, msg: dict, timeout: float, wait: bool = True, before=None, loading: bool = False,
                busy_timeout: Optional[float] = None, patient: bool = False,
                stretch: Optional[float] = None) -> dict:
        """`wait` False: if another request is in progress on this connection (a model being
        loaded), raise Loading instead of waiting for it. `before` runs once the connection is
        this request's (it fills the shared block, which the request in progress was using).
        `loading`: this request may load a model, and is counted as a load while it runs.
        `busy_timeout`: how long this request waits while a load is in progress in the worker;
        after that it raises Loading and its answer is dropped when it comes (None: `timeout`).
        `patient`: the caller is not the live camera or the microphone, and waits for an answer
        the worker still owes on this connection before it asks (a live call is told to come back).
        `stretch`: after a call that came late, the limit this one's `timeout` may be raised to."""
        if not self.lock.acquire(blocking=wait):
            raise Loading("NVIDIA's runtime is loading a model")
        try:
            if self.broken:
                raise WorkerError(self.broken)
            if self.owed:
                # a call that loads a model waits for the answer that is owed (it is in no hurry,
                # and "busy" is not a reason for a load to fail), and so does a patient one; a
                # live one is told to come back
                self._settle(timeout if (loading or patient) else None, or_stuck=loading)
            if before is not None:
                msg = before() or msg
            limit = timeout
            if stretch and not loading and timeout < self._late < stretch:
                limit = min(self._late * 1.25, stretch)     # the last one took this long: wait for this one
            sent = time.monotonic()
            try:
                if loading:
                    with self.client.load():
                        protocol.send(self.conn, msg)
                        reply = protocol.recv(self.conn, timeout)
                else:
                    protocol.send(self.conn, msg)
                    reply = self._answer(limit, busy_timeout)
            except _BehindALoad:
                # not stuck: behind a load. The answer comes when the load lets it through.
                self._owe(msg, sent)
                raise Loading("NVIDIA's runtime is loading a model") from None
            except TimeoutError:
                if loading:
                    self.broken = (f"the NVIDIA worker did not answer {msg.get('method') or msg.get('op')} "
                                   f"within {timeout:g} s")
                    self.client.on_stall(self.broken)
                    raise WorkerError(self.broken) from None
                # late: behind another effect's work on the GPU (its first frames after a load take
                # seconds), or a model that is slow here. Not a reason to end the worker; _settle
                # ends one that never answers.
                self._owe(msg, sent)
                raise Loading(self._why_late(limit, stretch)) from None
            except (EOFError, OSError, ValueError) as e:
                self.broken = self.client.failure(wait=2.0) or f"lost the NVIDIA worker: {type(e).__name__}"
                self.client.lost()
                raise WorkerError(self.broken) from None
            if not loading:
                took = time.monotonic() - sent
                self._late = took if took > timeout else 0.0
            if not reply.get("ok"):
                error = str(reply.get("error", "the worker refused the request"))
                raise (MatteGone if error.startswith("MatteGone:") else WorkerError)(error)
            return self._result(reply) if before is not None else reply
        finally:
            self.lock.release()

    def _why_late(self, limit: float, stretch: Optional[float]) -> str:
        """What the effect says while its answer has not come and nothing is being loaded."""
        if stretch and self._late >= stretch:
            return f"NVIDIA's runtime takes {self._late:.1f} s for a frame here: too slow for live video"
        return f"NVIDIA's runtime has not answered within {limit:g} s"

    def _answer(self, timeout: float, busy_timeout: Optional[float]) -> dict:
        """The reply, within `timeout`; or, with `busy_timeout`, _BehindALoad once that long has
        passed and a model is being loaded in the worker (a load may begin while this waits)."""
        if busy_timeout is None:
            return protocol.recv(self.conn, timeout)
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if self.conn.poll(max(0.0, min(busy_timeout, left))):
                return protocol.recv(self.conn, 0)
            if self.client.loading():
                raise _BehindALoad()
            if left <= busy_timeout:
                raise TimeoutError(f"no reply within {timeout:g} s")

    def _owe(self, msg: dict, since: float) -> None:
        self.owed, self._quiet_until = True, time.monotonic() + BUSY_RETRY_AFTER
        self._owed_what, self._owed_since = str(msg.get("method") or msg.get("op")), since

    def _settle(self, wait: Optional[float] = None, or_stuck: bool = False) -> None:
        """Drop the answer to a call that was given up, or raise Loading while it has not come (or
        came a moment ago: the connection is left alone for BUSY_RETRY_AFTER after giving up).
        With `wait`, wait that long for it first; `or_stuck`: a worker that has not sent it by
        then is ended (the caller is a load, with a load's patience). At any time, a worker that
        has owed the answer for STUCK_AFTER, with no model loaded in that time, is stuck, and is
        ended: a load does not wait its quarter of an hour for a worker that hangs."""
        try:
            now = time.monotonic()
            if wait is None:
                if not (now >= self._quiet_until and self.conn.poll(0)):
                    self._still_owed(now)
            else:
                deadline = now + wait
                while not self.conn.poll(max(0.0, min(1.0, deadline - now))):
                    now = time.monotonic()
                    if now >= deadline:
                        if or_stuck:
                            self._stuck(now - self._owed_since)
                        self._still_owed(now)
                    self._end_if_stuck(now)
            protocol.recv(self.conn, 0)
            # how long it took, at most (it is read when the next call finds it), unless a model
            # was loaded meanwhile: then it was behind the load, and says nothing about itself
            took = time.monotonic() - self._owed_since
            self._late = took if self.client.idle_for() > took else 0.0
        except (EOFError, OSError, ValueError) as e:
            self.broken = self.client.failure(wait=2.0) or f"lost the NVIDIA worker: {type(e).__name__}"
            self.client.lost()
            raise WorkerError(self.broken) from None
        self.owed = False

    def _end_if_stuck(self, now: float) -> None:
        if now - self._owed_since > STUCK_AFTER and self.client.idle_for() > STUCK_AFTER:
            self._stuck(now - self._owed_since)

    def _still_owed(self, now: float) -> None:
        self._end_if_stuck(now)
        raise Loading("NVIDIA's runtime is loading a model" if self.client.idle_for() <= 2.0
                      else f"NVIDIA's runtime is busy (it has not answered {self._owed_what} "
                           f"for {now - self._owed_since:.0f} s)")

    def _stuck(self, seconds: float) -> None:
        self.broken = f"the NVIDIA worker did not answer {self._owed_what} for {seconds:.0f} s"
        self.client.on_stall(self.broken)
        raise WorkerError(self.broken)

    def _result(self, reply: dict) -> dict:
        """The arrays of a reply, copied out of the shared block while the connection is still
        this request's (the next request overwrites the block)."""
        if reply.get("arrays") and self.shm is not None:
            reply["_arrays"] = protocol.unpack(self.shm.buf, reply["arrays"])
        return reply

    def _block(self, size: int):
        if self.shm is None or self.shm.size < size:
            if self.shm is not None:
                self.shm.close()
                self.shm.unlink()
            self.shm = shared_memory.SharedMemory(create=True, size=max(size, 1 << 16))
        return self.shm

    def open(self, kind: str, params: dict, timeout: float) -> tuple[int, dict]:
        r = self.request({"op": "open", "kind": kind, "params": params}, timeout, loading=True)
        return int(r["id"]), r.get("info") or {}

    def call(self, oid: int, method: str, arrays=(), args=None, timeout: float = 5.0, out_bytes: int = 0,
             all_arrays: bool = False, wait: bool = True, loading: bool = False,
             busy_timeout: Optional[float] = None, patient: bool = False, stretch: Optional[float] = None):
        arrays = [np.asarray(a) for a in arrays]

        def fill() -> dict:                    # with the connection held: the block is this call's
            shm = self._block(max(protocol.need(arrays), out_bytes)) if (arrays or out_bytes) else None
            specs = protocol.pack(shm.buf, arrays) if shm is not None else []
            return {"op": "call", "id": oid, "method": method, "shm": shm.name if shm else "",
                    "arrays": specs, "args": args or {}}

        r = self.request({"op": "call", "method": method}, timeout, wait, before=fill, loading=loading,
                         busy_timeout=busy_timeout, patient=patient, stretch=stretch)
        got = r.get("_arrays")
        if got:
            return got if all_arrays else got[0]
        return [] if all_arrays else r.get("value")

    def close(self) -> None:
        try:
            self.conn.close()
        except OSError:
            pass
        if self.shm is not None:
            try:
                self.shm.close()
                self.shm.unlink()
            except (OSError, FileNotFoundError):
                pass
            self.shm = None


def crash_summary(lines: list) -> str:
    """From the worker's log: the fatal exception its crash handler recorded and what it was loading
    then ("stack overflow while loading afx noise_and_echo_removal"), or "" if it recorded none."""
    fatal = next((i for i in range(len(lines) - 1, -1, -1) if "fatal exception" in lines[i].lower()), None)
    if fatal is None:
        return ""
    what = lines[fatal].split(":", 1)[-1].strip()
    doing = next((ln.split(" ", 1)[-1] for ln in reversed(lines[:fatal]) if " loading " in f" {ln}"), "")
    return f"{what} in NVIDIA's code" + (f" while {doing}" if doing else "")


class WorkerClient:
    def __init__(self, launch: LaunchSpec, log_path: Optional[Path] = None):
        self.launch = launch
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen] = None
        self.hello: dict = {}
        self._address = self._family = None
        self._key = b""
        self._channels: list[Channel] = []
        self._lock = threading.Lock()
        self.started_at = 0.0
        self._loads = 0
        self._load_ended = 0.0
        self._count = threading.Lock()
        self._stopped_why = ""
        self._log_from = 0
        #: called once, from the thread that found out, when the worker is gone without having been
        #: asked to stop (the service starts a new one)
        self.on_lost = None
        self._lost_told = False

    # -- lifecycle ---------------------------------------------------------------------------------
    #: the processes of every worker this process has started (the hardware test tells its own
    #: workers from other programs on the GPU by them)
    started_pids: set = set()
    #: the same, in the order they were started and with repeats: Windows gives a process id out
    #: again, and "started since then" is a place in this list, not a difference of two sets
    started_log: list = []

    def start(self, timeout: float = 120.0) -> dict:
        """Start the worker and wait until it answers; its hello (process, CUDA device) is returned."""
        with self._lock:
            self._stop_locked()
            self._address, self._family = protocol.new_address()
            self._key = protocol.new_key()
            env = {**os.environ, **self.launch.env, protocol.KEY_ENV: self._key.hex()}
            cmd = [*self.launch.command, "--address", self._address, "--family", self._family,
                   "--parent", str(os.getpid())]
            out = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
            try:        # the log is appended to by every worker: this one's part starts here
                self._log_from = self.log_path.stat().st_size if self.log_path else 0
            except OSError:
                self._log_from = 0
            self._stopped_why, self._lost_told = "", False
            flags = 0x08000000 if sys.platform == "win32" else 0          # CREATE_NO_WINDOW
            log.info("starting the NVIDIA worker (%s): %s", self.launch.via, " ".join(cmd[:4]))
            self.proc = subprocess.Popen(cmd, env=env, cwd=self.launch.cwd, stdin=subprocess.DEVNULL,
                                         stdout=out, stderr=out, creationflags=flags)
            if out is not subprocess.DEVNULL:
                out.close()
            self.started_at = time.monotonic()
        control = self._connect(timeout)
        self.hello = control.request({"op": "hello"}, timeout)
        control.close()
        try:        # the launcher's process and the worker's own, which is the one the GPU's counters name
            pids = [int(x) for x in (self.proc.pid, self.hello.get("pid")) if x]
            WorkerClient.started_pids.update(pids)
            WorkerClient.started_log.extend(pids)
        except (TypeError, ValueError):
            pass
        return self.hello

    def _connect(self, timeout: float) -> Channel:
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            if self.proc is None or self.proc.poll() is not None:
                raise WorkerError(self.failure() or "the NVIDIA worker exited during start-up")
            try:
                conn = Client(self._address, self._family, authkey=self._key)
                ch = Channel(self, conn)
                self._channels.append(ch)
                return ch
            except (FileNotFoundError, ConnectionRefusedError, OSError) as e:
                last = e
                time.sleep(0.05)
        raise WorkerError(f"the NVIDIA worker did not start listening within {timeout:g} s ({last})")

    def channel(self, timeout: float = 30.0) -> Channel:
        if not self.alive():
            raise WorkerError(self.failure() or "the NVIDIA worker is not running")
        return self._connect(timeout)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    # -- loads --------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def load(self):
        """Around a request that may load a model."""
        with self._count:
            self._loads += 1
        try:
            yield
        finally:
            with self._count:
                self._loads -= 1
                self._load_ended = time.monotonic()

    def loading(self) -> bool:
        """Whether a model is being loaded in the worker, or was until a moment ago (what was
        queued behind the load is still being worked off then)."""
        return self._loads > 0 or time.monotonic() - self._load_ended < 2.0

    def idle_for(self) -> float:
        """Seconds since the last load ended; 0 while one is in progress."""
        return 0.0 if self._loads > 0 else time.monotonic() - self._load_ended

    def lost(self) -> None:
        """The worker is gone and nobody asked it to go: tell whoever starts a new one, once."""
        with self._count:
            if self._lost_told or self.on_lost is None:
                return
            self._lost_told = True
        try:
            self.on_lost(self)
        except Exception:  # noqa: BLE001
            log.exception("after the NVIDIA worker was lost")

    def failure(self, wait: float = 0.0) -> str:
        """Why the worker is gone, with the end of its log, or "" while it runs. `wait`: how long to
        give a process whose connection just closed to finish exiting."""
        if self.proc is None:
            return ""
        if self.proc.poll() is None and wait:
            try:
                self.proc.wait(wait)
            except subprocess.TimeoutExpired:
                pass
        if self.proc.poll() is None:
            return ""
        code = self.proc.returncode
        if self._stopped_why:               # ended here, not by a fault of its own
            return f"the NVIDIA worker was stopped: {self._stopped_why}"
        tail = ""
        if self.log_path and self.log_path.is_file():
            try:        # what this worker wrote: the file also holds every earlier worker's lines,
                with open(self.log_path, "rb") as f:        # a crash of last week's among them
                    f.seek(self._log_from)
                    lines = f.read().decode("utf-8", errors="replace").strip().splitlines()
                tail = crash_summary(lines) or " | ".join(lines[-3:])
            except OSError:
                pass
        hexcode = f" (0x{code & 0xFFFFFFFF:08X})" if code and code > 255 or (code or 0) < 0 else ""
        return f"the NVIDIA worker stopped with exit code {code}{hexcode}" + (f": {tail}" if tail else "")

    def on_stall(self, why: str) -> None:
        """A call timed out: the worker may be stuck inside a GPU call; end it so nothing waits on
        it, and let the next request start a new one."""
        log.warning("%s; stopping the worker", why)
        if self.proc is not None and self.proc.poll() is None:
            self._stopped_why = why
            self.proc.kill()
        self.lost()

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        for ch in self._channels:
            ch.close()
        self._channels = []
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(5)
        if self._family == "AF_UNIX" and self._address:
            try:
                Path(self._address).unlink(missing_ok=True)
                Path(self._address).parent.rmdir()
            except OSError:
                pass


# -- proxies --------------------------------------------------------------------------------------

class AudioProxy:
    """NVIDIA's audio effect in the worker (as openbroadcast.nvidia.afx.MaxineAudioEffect)."""

    backend = engines.NVIDIA
    FRAME = 480

    def __init__(self, client: WorkerClient, effect_id: str, runtime: str, open_timeout: Optional[float] = None,
                 call_timeout: Optional[float] = None):
        open_timeout = open_timeout or OPEN_TIMEOUT
        self.effect_id = effect_id
        self.ch = client.channel()
        self.call_timeout = call_timeout or BLOCK_TIMEOUT
        self.id, info = self.ch.open("afx", {"effect_id": effect_id, "runtime": runtime}, open_timeout)
        self.model_name = info.get("model_name", "")
        self.latency = int(info.get("latency", 0))
        self.params: dict = {}
        #: set by the service: called instead of closing, so a loaded model is kept for the next user
        self.release = None
        #: settings and a reset the worker has not been given yet: its answer to a block was still
        #: owed when they were made. They go before the next block that gets through.
        self._unsent: dict = {}
        self._unsent_lock = threading.Lock()
        # the first frame may load and translate GPU code: wait for it here, not in the audio thread
        self.ch.call(self.id, "process", [np.zeros(self.FRAME, np.float32)], {}, open_timeout, loading=True)

    def configure(self, params: dict) -> None:
        self.params = dict(params)
        self._later("configure", {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool))})

    def reset(self) -> None:
        self._later("reset", {})

    def _later(self, method: str, args: dict) -> None:
        """Now if the connection is free. While the worker owes it an answer (a block that came
        late, behind another effect's load or first frames) the call would only be told to come
        back, and whoever configures an effect is not asking a question: it is kept, and sent
        before the next block."""
        with self._unsent_lock:
            self._unsent.pop(method, None)
            self._unsent[method] = args              # in the order they were asked for
        try:
            self._send_unsent(2.0)
        except Loading:
            pass

    def _send_unsent(self, timeout: float) -> None:
        while True:
            with self._unsent_lock:
                item = next(iter(self._unsent.items()), None)
            if item is None:
                return
            method, args = item
            self.ch.call(self.id, method, [], args, timeout)
            with self._unsent_lock:
                if self._unsent.get(method) is args:     # not asked for again meanwhile
                    del self._unsent[method]

    def process(self, x: np.ndarray) -> np.ndarray:
        """Raises Loading when the worker is loading a model for another effect and does not answer
        in time for this block; the next blocks then raise it at once until the worker has answered."""
        if self._unsent:
            self._send_unsent(self.call_timeout)
        return self.ch.call(self.id, "process", [np.asarray(x, np.float32)], {}, self.call_timeout,
                            busy_timeout=BUSY_BLOCK_TIMEOUT)

    def close(self) -> None:
        """Done with the effect. A proxy the service handed out goes back to it with the model still
        loaded (loading one takes far longer than anything else here); otherwise it is destroyed."""
        if self.release is not None and not self.ch.broken:
            self.release(self)
            return
        self.destroy()

    def destroy(self) -> None:
        try:
            self.ch.request({"op": "close", "id": self.id}, 5.0)
        except WorkerError:
            pass
        self.ch.close()


class _FrameProxy:
    """Shared by the video and AR proxies. A call names what it needs loaded (`needs`: the effect,
    the frame size and the settings that select a model). What has been loaded is answered within
    the per-frame timeout. What has not is loaded by the call itself, which then takes as long as
    the load: the caller waits (wait_for_loads, the default: the hardware test, anything that is
    not live), or the load runs in the background and the call raises Loading until it is done."""

    kind = ""
    backend = engines.NVIDIA

    def __init__(self, client: WorkerClient, runtime: str, open_timeout: Optional[float] = None,
                 frame_timeout: Optional[float] = None, wait_for_loads: bool = True):
        self.ch = client.channel()
        self.open_timeout, self.frame_timeout = open_timeout or OPEN_TIMEOUT, frame_timeout or FRAME_TIMEOUT
        self.wait_for_loads = wait_for_loads
        self.id, info = self.ch.open(self.kind, {"runtime": runtime}, open_timeout)
        self.model_name = info.get("model_name", "")
        self._seen: set = set()
        self._state = threading.Lock()
        self._loading: Optional[tuple] = None           # (what, since)
        self._failed: dict = {}                         # needs -> (error, when)

    def loaded(self, needs: tuple) -> bool:
        return all(n in self._seen for n in needs)

    def _now_loaded(self, needs: tuple) -> None:
        """The worker keeps one size of an effect: loading it at another closes the first
        (MaxineVideo._effect, MaxineAR). So what was loaded at another size is not any more, and a
        frame at that size loads it again: as a load, not inside a frame's time limit."""
        sizes = {n[0]: n[1] for n in needs if len(n) > 1}
        self._seen = {s for s in self._seen if len(s) < 2 or sizes.get(s[0], s[1]) == s[1]} | set(needs)

    def _call(self, method: str, arrays, args=None, out_bytes: int = 0, needs: tuple = (),
              all_arrays: bool = False):
        args = args or {}
        if self.loaded(needs):
            return self.ch.call(self.id, method, arrays, args, self.frame_timeout, out_bytes, all_arrays,
                                wait=self.wait_for_loads,
                                busy_timeout=None if self.wait_for_loads else BUSY_FRAME_TIMEOUT,
                                patient=self.wait_for_loads, stretch=max(self.frame_timeout, SLOW_FRAME_LIMIT))
        if self.wait_for_loads:
            r = self.ch.call(self.id, method, arrays, args, self.open_timeout, out_bytes, all_arrays, loading=True)
            self._now_loaded(needs)
            return r
        missing = tuple(n for n in needs if n not in self._seen)
        what = ", ".join(dict.fromkeys(str(n[0]) for n in missing))
        with self._state:
            failed = self._failed.get(missing)
            if failed and time.monotonic() - failed[1] < RETRY_LOAD_AFTER:
                raise WorkerError(failed[0])
            if self._loading is None:
                self._loading = (what, time.monotonic())
                # the frame is the caller's and changes under it: the load gets its own copy
                copies = [np.array(a) for a in arrays]
                threading.Thread(target=self._load, name="nvidia-load", daemon=True,
                                 args=(missing, what, method, copies, dict(args), out_bytes, all_arrays)).start()
            what, since = self._loading
        raise Loading(f"loading NVIDIA's {what} ({time.monotonic() - since:.0f} s)")

    def _load(self, needs: tuple, what: str, method: str, arrays, args, out_bytes: int, all_arrays: bool) -> None:
        t0 = time.monotonic()
        error: Optional[str] = "the load was interrupted"
        try:
            self.ch.call(self.id, method, arrays, args, self.open_timeout, out_bytes, all_arrays, loading=True)
            error = None
        except WorkerError as e:
            error = str(e)
        except Exception as e:  # noqa: BLE001  (never let the thread die silently)
            error = f"{type(e).__name__}: {e}"
            log.exception("loading NVIDIA's %s", what)
        finally:
            # the outcome and the end of the load change together: a caller is told "loading" or the
            # outcome, never an outcome while loading() still names the model
            with self._state:
                if error is None:
                    self._now_loaded(needs)
                    self._failed.pop(needs, None)
                else:
                    self._failed[needs] = (error, time.monotonic())
                self._loading = None
        if error is None:
            log.info("NVIDIA's %s loaded in %.1f s", what, time.monotonic() - t0)
        else:
            log.warning("NVIDIA's %s did not load after %.1f s: %s", what, time.monotonic() - t0, error)

    def loading(self) -> Optional[str]:
        """What is being loaded in the background, if anything."""
        cur = self._loading
        return cur[0] if cur else None

    def stats(self) -> dict:
        """The worker's account of where the frames' time went since the last call ({} if it is
        busy or does not keep one)."""
        try:
            r = self.ch.call(self.id, "stats", [], {}, 2.0, wait=False)
        except WorkerError:
            return {}
        return r if isinstance(r, dict) else {}

    def close(self) -> None:
        """Without waiting for a model that is being loaded: closing the connection ends the
        worker's side of it, object included, when its current call returns."""
        try:
            self.ch.request({"op": "close", "id": self.id}, 5.0, wait=False)
        except WorkerError:
            pass
        self.ch.close()


def _size(frame) -> tuple:
    return tuple(np.asarray(frame).shape[:2])


class VideoProxy(_FrameProxy):
    """NVIDIA's video effects in the worker (as openbroadcast.nvidia.vfx.MaxineVideo)."""
    kind = "vfx"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._background = None                         # weak reference to the picture the worker holds
        #: the matte the worker keeps on the GPU: (weak reference to our copy, its tag, frame size)
        self._matte: Optional[tuple] = None
        self._tag = int.from_bytes(os.urandom(6), "little")

    # what each call needs loaded: (effect, frame size, the settings that select a model)
    @staticmethod
    def _needs_matte(frame, mode) -> tuple:
        return ("GreenScreen", _size(frame), int(mode))

    @staticmethod
    def _needs_denoise(frame, strength) -> tuple:
        return ("Denoising", _size(frame), float(strength) >= 0.5)

    def matte(self, frame, mode: int = 0):
        h, w = frame.shape[:2]
        self._matte = None
        return self._call("matte", [frame], {"mode": int(mode)}, h * w * 4, (self._needs_matte(frame, mode),))

    def matte_u8(self, frame, mode: int = 0):
        """The matte as GreenScreen made it (uint8, 0 to 255: a quarter of the float one to move,
        and nothing to convert), which the worker also keeps on the GPU. blur, composite, remove
        and chain given this very array send the frame and the matte's tag, not the matte."""
        h, w = frame.shape[:2]
        self._matte = None
        tag = self._tag = (self._tag + 1) % (1 << 52)
        m = self._call("matte_u8", [frame], {"mode": int(mode), "tag": tag}, h * w,
                       (self._needs_matte(frame, mode),))
        self._matte = (weakref.ref(m), tag, _size(frame))
        return m

    def _held(self, frame, matte) -> Optional[int]:
        """The tag of the matte the worker keeps, if `matte` is our copy of it and for this size."""
        k = self._matte
        return k[1] if k is not None and matte is not None and k[0]() is matte and k[2] == _size(frame) else None

    def _through_matte(self, method: str, frame, matte, rest: list, args: dict, needs: tuple):
        """blur, composite, remove: with the matte the worker kept when it is that one, and with
        the matte itself (as bytes when it is NVIDIA's) when it is not, or is not kept any more."""
        # (a model that has to be loaded is loaded by a call of its own, later: with the matte)
        tag = self._held(frame, matte) if self.loaded(needs) else None
        if tag is not None:
            try:
                return self._call(method, [frame, *rest], {**args, "kept": tag}, frame.nbytes, needs)
            except MatteGone:                       # the worker started again, or made another matte
                self._matte = None
        m = np.asarray(matte)
        return self._call(method, [frame, m if m.dtype == np.uint8 else np.asarray(m, np.float32), *rest],
                          args, frame.nbytes, needs)

    def blur(self, frame, matte, strength: float):
        return self._through_matte("blur", frame, matte, [], {"strength": float(strength)},
                                   (("BackgroundBlur", _size(frame)),))

    def denoise(self, frame, strength: float):
        return self._call("denoise", [frame], {"strength": float(strength)}, frame.nbytes,
                          (self._needs_denoise(frame, strength),))

    def composite(self, frame, matte, background):
        return self._through_matte("composite", frame, matte, [background], {}, (("compositing", _size(frame)),))

    def remove(self, frame, matte, color_bgr):
        return self._through_matte("remove", frame, matte, [], {"color_bgr": [int(c) for c in color_bgr]},
                                   (("compositing", _size(frame)),))

    SUPERRES_SCALES = (4 / 3, 1.5, 2.0, 3.0, 4.0)

    def chain_needs(self, frame, steps: list) -> tuple:
        needs = []
        for op, p in steps:
            if op == "matte" and p.get("kept") is not None:
                continue                # the worker holds it: GreenScreen does not run, in any mode
            if op == "matte":
                needs.append(self._needs_matte(frame, p.get("mode", 0)))
            elif op == "denoise":
                needs.append(self._needs_denoise(frame, p.get("strength", 1.0)))
            elif op == "blur":
                needs.append(("BackgroundBlur", _size(frame)))
            elif op in ("composite", "remove"):
                needs.append(("compositing", _size(frame)))
            elif op == "superres":
                needs.append(("SuperRes", _size(frame), round(float(p["scale"]), 3), int(p.get("mode", 1))))
        return tuple(dict.fromkeys(needs))

    def chain(self, frame, steps: list, background=None, want_matte: bool = False, matte=None):
        """Several NVIDIA effects in one call, the frame staying in GPU memory in the worker
        (MaxineVideo.chain): one round trip and one upload and download per frame. A background
        picture is sent when it changes, not with every frame: the worker keeps it on the GPU.
        The matte comes back as GreenScreen made it, uint8 0 to 255: it is for the preview, and a
        float copy of it cost more than the effect (20 ms of a 1080p frame, here without a GPU).

        A matte step with "kept" takes the matte of this frame that matte_u8 made (`matte`, the
        array it returned) instead of running GreenScreen again; MatteGone when the worker does
        not hold it, and the caller then runs the chain with an ordinary matte step."""
        h, w = frame.shape[:2]
        if any(op == "matte" and p.get("kept") is not None for op, p in steps):
            tag = self._held(frame, matte)
            # (a model that has to be loaded is loaded by a call of its own, later: that call
            # cannot name this frame's matte)
            if tag is None or not self.loaded(self.chain_needs(frame, steps)):
                raise MatteGone("MatteGone: this frame's matte is not one the worker can be asked for")
            steps = [(op, {**p, "kept": tag} if op == "matte" else p) for op, p in steps]
        elif any(op == "matte" for op, _ in steps):
            self._matte = None                      # GreenScreen runs: the kept matte is replaced
        scale = next((float(p["scale"]) for op, p in steps if op == "superres"), 1.0)
        out_bytes = int(round(h * scale)) * int(round(w * scale)) * 3 + h * w + 64
        needs = self.chain_needs(frame, steps)
        held, held_size = (self._background[0](), self._background[1]) if self._background else (None, None)
        keep = background is not None and held is background and held_size == _size(frame) and self.loaded(needs)
        arrays = [frame] + ([background] if background is not None and not keep else [])
        try:
            got = self._call("chain", arrays, {"steps": [[op, dict(p)] for op, p in steps],
                                               "want_matte": bool(want_matte), "keep_background": keep,
                                               "matte_u8": True},
                             out_bytes, needs, all_arrays=True)
        except Loading:
            raise
        except MatteGone:
            self._matte = None
            raise
        except WorkerError:
            self._background = None                     # whatever happened, send the picture again
            raise
        if background is not None and not keep:
            try:
                self._background = (weakref.ref(background), _size(frame))
            except TypeError:
                self._background = None
        return got[0], (got[1] if len(got) > 1 else None)

    def superres(self, frame, scale: float, mode: int = 1):
        h, w = frame.shape[:2]
        return self._call("superres", [frame], {"scale": float(scale), "mode": int(mode)},
                          int(round(h * scale)) * int(round(w * scale)) * 3,
                          (("SuperRes", _size(frame), round(float(scale), 3), int(mode)),))


class ARProxy(_FrameProxy):
    """NVIDIA's AR features in the worker (as openbroadcast.nvidia.ar.MaxineAR)."""
    kind = "ar"

    def face_boxes(self, frame):
        return [tuple(b) for b in (self._call("face_boxes", [frame], {}, 0, (("face detection", _size(frame)),)) or [])]

    def eye_contact(self, frame):
        return self._call("eye_contact", [frame], {}, frame.nbytes, (("eye contact", _size(frame)),))
