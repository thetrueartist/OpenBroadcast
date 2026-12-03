"""The application's side of the NVIDIA worker: start it, talk to it, notice when it dies.

Proxies stand in for NVIDIA's effect objects with the same interface as the in-process bindings
(openbroadcast/nvidia/afx.py, vfx.py, ar.py), so the audio and video pipelines do not change. Each
proxy has its own connection, so a slow video call never delays audio. A call that times out or
finds the worker gone raises WorkerError; the pipelines treat that like any NVIDIA failure (fall
back and say why, or, in NVIDIA only mode, stop the effect and say why).
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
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

    def request(self, msg: dict, timeout: float) -> dict:
        with self.lock:
            if self.broken:
                raise WorkerError(self.broken)
            try:
                protocol.send(self.conn, msg)
                reply = protocol.recv(self.conn, timeout)
            except TimeoutError:
                self.broken = (f"the NVIDIA worker did not answer {msg.get('method') or msg.get('op')} "
                               f"within {timeout:g} s")
                self.client.on_stall(self.broken)
                raise WorkerError(self.broken) from None
            except (EOFError, OSError, ValueError) as e:
                self.broken = self.client.failure(wait=2.0) or f"lost the NVIDIA worker: {type(e).__name__}"
                raise WorkerError(self.broken) from None
        if not reply.get("ok"):
            raise WorkerError(str(reply.get("error", "the worker refused the request")))
        return reply

    def _block(self, size: int):
        if self.shm is None or self.shm.size < size:
            if self.shm is not None:
                self.shm.close()
                self.shm.unlink()
            self.shm = shared_memory.SharedMemory(create=True, size=max(size, 1 << 16))
        return self.shm

    def open(self, kind: str, params: dict, timeout: float) -> tuple[int, dict]:
        r = self.request({"op": "open", "kind": kind, "params": params}, timeout)
        return int(r["id"]), r.get("info") or {}

    def call(self, oid: int, method: str, arrays=(), args=None, timeout: float = 5.0, out_bytes: int = 0,
             all_arrays: bool = False):
        arrays = [np.asarray(a) for a in arrays]
        shm = self._block(max(protocol.need(arrays), out_bytes)) if (arrays or out_bytes) else None
        specs = protocol.pack(shm.buf, arrays) if shm is not None else []
        r = self.request({"op": "call", "id": oid, "method": method, "shm": shm.name if shm else "",
                          "arrays": specs, "args": args or {}}, timeout)
        if r.get("arrays"):
            got = protocol.unpack(shm.buf, r["arrays"])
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

    # -- lifecycle ---------------------------------------------------------------------------------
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
        tail = ""
        if self.log_path and self.log_path.is_file():
            try:
                lines = self.log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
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
            self.proc.kill()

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

    def __init__(self, client: WorkerClient, effect_id: str, runtime: str, open_timeout: float = 900.0,
                 call_timeout: float = 0.5):
        self.effect_id = effect_id
        self.ch = client.channel()
        self.call_timeout = call_timeout
        self.id, info = self.ch.open("afx", {"effect_id": effect_id, "runtime": runtime}, open_timeout)
        self.model_name = info.get("model_name", "")
        self.latency = int(info.get("latency", 0))
        self.params: dict = {}
        # the first frame may load and translate GPU code: wait for it here, not in the audio thread
        self.ch.call(self.id, "process", [np.zeros(self.FRAME, np.float32)], {}, open_timeout)

    def configure(self, params: dict) -> None:
        self.params = dict(params)
        self.ch.call(self.id, "configure", [], {k: v for k, v in params.items()
                                                if isinstance(v, (int, float, str, bool))}, 5.0)

    def process(self, x: np.ndarray) -> np.ndarray:
        return self.ch.call(self.id, "process", [np.asarray(x, np.float32)], {}, self.call_timeout)

    def reset(self) -> None:
        self.ch.call(self.id, "reset", [], {}, 5.0)

    def close(self) -> None:
        try:
            self.ch.request({"op": "close", "id": self.id}, 5.0)
        except WorkerError:
            pass
        self.ch.close()


class _FrameProxy:
    """Shared by the video and AR proxies: the first call at a frame size may load models and
    translate GPU code, so it gets the long timeout; later calls get the per-frame one."""

    kind = ""
    backend = engines.NVIDIA

    def __init__(self, client: WorkerClient, runtime: str, open_timeout: float = 900.0,
                 frame_timeout: float = 3.0):
        self.ch = client.channel()
        self.open_timeout, self.frame_timeout = open_timeout, frame_timeout
        self.id, info = self.ch.open(self.kind, {"runtime": runtime}, open_timeout)
        self.model_name = info.get("model_name", "")
        self._seen: set = set()

    def _call(self, method: str, arrays, args=None, out_like: Optional[np.ndarray] = None):
        key = (method, tuple(np.asarray(arrays[0]).shape))
        timeout = self.frame_timeout if key in self._seen else self.open_timeout
        out_bytes = np.asarray(arrays[0]).nbytes * 2 if out_like is None else out_like.nbytes
        r = self.ch.call(self.id, method, arrays, args or {}, timeout, out_bytes)
        self._seen.add(key)
        return r

    def close(self) -> None:
        try:
            self.ch.request({"op": "close", "id": self.id}, 5.0)
        except WorkerError:
            pass
        self.ch.close()


class VideoProxy(_FrameProxy):
    """NVIDIA's video effects in the worker (as openbroadcast.nvidia.vfx.MaxineVideo)."""
    kind = "vfx"

    def matte(self, frame, mode: int = 0):
        h, w = frame.shape[:2]
        return self._call("matte", [frame], {"mode": int(mode)}, np.empty((h, w), np.float32))

    def blur(self, frame, matte, strength: float):
        return self._call("blur", [frame, np.asarray(matte, np.float32)], {"strength": float(strength)}, frame)

    def denoise(self, frame, strength: float):
        return self._call("denoise", [frame], {"strength": float(strength)}, frame)

    def composite(self, frame, matte, background):
        return self._call("composite", [frame, np.asarray(matte, np.float32), background], {}, frame)

    def remove(self, frame, matte, color_bgr):
        return self._call("remove", [frame, np.asarray(matte, np.float32)],
                          {"color_bgr": [int(c) for c in color_bgr]}, frame)


    SUPERRES_SCALES = (4 / 3, 1.5, 2.0, 3.0, 4.0)

    def chain(self, frame, steps: list, background=None, want_matte: bool = False):
        """Several NVIDIA effects in one call, the frame staying in GPU memory in the worker
        (MaxineVideo.chain): one round trip and one upload and download per frame."""
        h, w = frame.shape[:2]
        scale = next((float(p["scale"]) for op, p in steps if op == "superres"), 1.0)
        out_bytes = int(round(h * scale)) * int(round(w * scale)) * 3 + h * w * 4 + 64
        arrays = [frame] + ([background] if background is not None else [])
        key = ("chain", tuple(frame.shape), tuple(op for op, _ in steps))
        timeout = self.frame_timeout if key in self._seen else self.open_timeout
        got = self.ch.call(self.id, "chain", arrays, {"steps": [[op, dict(p)] for op, p in steps],
                                                       "want_matte": bool(want_matte)},
                           timeout, out_bytes, all_arrays=True)
        self._seen.add(key)
        return got[0], (got[1].astype(np.float32) if len(got) > 1 else None)

    def superres(self, frame, scale: float, mode: int = 1):
        h, w = frame.shape[:2]
        out = np.empty((int(round(h * scale)), int(round(w * scale)), 3), np.uint8)
        return self._call("superres", [frame], {"scale": float(scale), "mode": int(mode)}, out)


class ARProxy(_FrameProxy):
    """NVIDIA's AR features in the worker (as openbroadcast.nvidia.ar.MaxineAR)."""
    kind = "ar"

    def face_boxes(self, frame):
        return [tuple(b) for b in (self._call("face_boxes", [frame]) or [])]

    def eye_contact(self, frame):
        return self._call("eye_contact", [frame], {}, frame)
