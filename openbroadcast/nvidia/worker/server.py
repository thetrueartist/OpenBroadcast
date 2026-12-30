"""The NVIDIA worker process: hosts NVIDIA's runtimes for the application.

    <python or OpenBroadcast.exe> -m openbroadcast.nvidia.worker --address ADDR --family F --parent PID

On an AMD GPU the application starts it under ZLUDA (openbroadcast/nvidia/runtime_env.py), so the
CUDA calls NVIDIA's runtimes make reach the AMD GPU and their SASS-only modules go through the
translator. A crash, hang or driver fault here ends this process only; the application notices,
reports it per effect and can start a new one.

The process listens on ADDR (private to this user, authenticated with the key in
OPENBROADCAST_WORKER_KEY) and serves each connection on its own thread, so audio and video never
wait for each other. It exits when its parent does.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import sys
import threading
import time
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

from ...core import engines
from . import protocol

FAKE_ENV = "OPENBROADCAST_WORKER_FAKE"
#: stack of each thread that serves a connection (and so calls into NVIDIA's runtimes)
STACK_BYTES = 128 << 20          # Python on Windows accepts less than 256 MiB

#: what each kind of object may be asked to do
METHODS = {
    "afx": {"configure", "process", "reset"},
    "vfx": {"matte", "matte_u8", "blur", "denoise", "composite", "remove", "superres", "chain", "stats"},
    "ar": {"face_boxes", "eye_contact", "stats"},
}


def _fake_enabled() -> bool:
    """A stand-in for NVIDIA's runtimes, for testing the transport and crash handling only. It is
    reachable only through this environment variable, and every object it makes says so."""
    return os.environ.get(FAKE_ENV) == "1"


#: With OPENBROADCAST_WORKER_FAKE_BUSY=1 the stand-ins behave as NVIDIA's runtimes do under ZLUDA
#: on a GPU: while one connection loads a "model", calls on the others wait behind it.
_FAKE_BUSY = threading.Lock()


def _behind_a_load() -> None:
    if os.environ.get("OPENBROADCAST_WORKER_FAKE_BUSY") == "1":
        with _FAKE_BUSY:
            pass


def _fake_state() -> bool:
    """With OPENBROADCAST_WORKER_FAKE_STATE=1 the stand-ins for noise removal, of audio and video, carry
    something from call to call as NVIDIA's do: the same input again gives another output, and a model
    that was just loaded starts anew."""
    return os.environ.get("OPENBROADCAST_WORKER_FAKE_STATE") == "1"


class _FakeAudio:
    model_name = "FAKE (transport test, not NVIDIA)"
    latency = 0
    frame = 480

    def __init__(self, effect_id: str, runtime: str):
        self.effect_id = effect_id
        self.gain = 0.5
        # With OPENBROADCAST_WORKER_FAKE_AUDIO_WARMUP=<seconds>, the blocks after the one that
        # loads the model take that long, three of them: on a GPU an audio model's first blocks do
        self._slow_blocks = 4 if os.environ.get("OPENBROADCAST_WORKER_FAKE_AUDIO_WARMUP") else 0

    def configure(self, params):
        if params.get("crash"):
            os._exit(3)
        if params.get("hang"):
            time.sleep(3600)
        self.gain = 0.5 * float(params.get("strength", 1.0))

    def process(self, x):
        _behind_a_load()
        if self._slow_blocks:
            self._slow_blocks -= 1
            if self._slow_blocks < 3:                      # not the one that loads the model
                time.sleep(float(os.environ["OPENBROADCAST_WORKER_FAKE_AUDIO_WARMUP"]))
        self._blocks += 1
        return np.asarray(x, np.float32) * self.gain + (self._blocks * 1e-4 if _fake_state() else 0.0)

    _blocks = 0

    def reset(self):
        pass

    def close(self):
        pass


class _FakeVideo:
    """With OPENBROADCAST_WORKER_FAKE_LOAD=<seconds>, the first call that needs a "model" (a method
    at a frame size and mode) takes that long, as a load does; GreenScreen mode 7 never loads. As
    NVIDIA's runtimes, it keeps one frame size of a model: loading another closes the first. With
    OPENBROADCAST_WORKER_FAKE_FRAME=<seconds> every frame through a loaded model takes that long."""
    model_name = "FAKE (transport test, not NVIDIA)"
    _kept = None

    def __init__(self, runtime: str):
        self._loaded: set = set()
        self._warm: set = set()
        self._frames = 0

    _launches: dict = {}

    def _launched(self, kernel: str) -> None:
        """With ZLUDA_PROFILE_LAUNCHES set, a line as ZLUDA's launch profile writes it (the totals so
        far, a millisecond a launch), so that the hardware test's reading of it is tested."""
        log = os.environ.get("ZLUDA_SASS_TRANSLATOR_LOG")
        if not log or not os.environ.get("ZLUDA_PROFILE_LAUNCHES"):
            return
        n = self._launches
        n[kernel] = n.get(kernel, 0) + 1
        rows = [{"kernel": k, "grid": [4, 1, 1], "block": [64, 1, 1], "launches": v, "call_ms": v * 0.01,
                 "wait_ms": v * 1.0, "longest_ms": 1.01} for k, v in sorted(n.items(), key=lambda kv: -kv[1])]
        total = sum(n.values())
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"status": "launch_profile", "launches": total, "call_ms": total * 0.01,
                                "wait_ms": total * 1.0, "shapes": len(n), "captured": 0, "kernels": rows,
                                "others": {"launches": 0, "call_ms": 0.0, "wait_ms": 0.0}}) + "\n")

    def _load(self, *key) -> None:
        self._frames += 1
        self._launched(f"fake_{key[0]}")
        if key not in self._loaded:
            with _FAKE_BUSY:
                time.sleep(float(os.environ.get("OPENBROADCAST_WORKER_FAKE_LOAD", "0") or 0))
            if key[0] == "matte" and key[-1] == 7:
                raise RuntimeError("no model for mode 7")
            self._loaded = {k for k in self._loaded if k[0] != key[0] or k[1] == key[1]} | {key}
        elif key not in self._warm and os.environ.get("OPENBROADCAST_WORKER_FAKE_WARMUP"):
            # the first frame through a model that has just loaded: seconds on a GPU, during which
            # every other call waits (and nothing is "loading" any more)
            self._warm.add(key)
            with _FAKE_BUSY:
                time.sleep(float(os.environ["OPENBROADCAST_WORKER_FAKE_WARMUP"]))
        else:
            _behind_a_load()
            time.sleep(float(os.environ.get("OPENBROADCAST_WORKER_FAKE_FRAME", "0") or 0))

    def matte(self, frame, mode=0):
        self._load("matte", frame.shape[:2], int(mode))
        self._kept_matte = None
        return np.full(frame.shape[:2], 0.5, np.float32)

    #: (tag, frame size) of the matte matte_u8 made last, as MaxineVideo keeps it on the GPU
    _kept_matte = None
    #: how many mattes were made, and how many calls took the kept one (tests read them: stats)
    _mattes = _took_kept = 0

    def matte_u8(self, frame, mode=0, tag=None):
        self.matte(frame, mode)
        self._mattes += 1
        self._kept_matte = (None if tag is None else int(tag), tuple(frame.shape[:2]))
        return np.full(frame.shape[:2], 128, np.uint8)

    def _held(self, frame, matte, kept) -> None:
        """As MaxineVideo._held: a call that names a kept matte is refused when it is not held."""
        if kept is None and matte is not None:
            return
        if kept is None or self._kept_matte != (int(kept), tuple(frame.shape[:2])):
            raise engines.MatteGone("the matte this call names is not on the GPU any more")
        self._took_kept += 1

    def blur(self, frame, matte=None, strength=0.5, kept=None):
        self._held(frame, matte, kept)
        return (255 - frame).astype(np.uint8)

    def denoise(self, frame, strength):
        key = ("denoise", frame.shape[:2], float(strength) >= 0.5)
        self._seen = 1 if key not in self._loaded else self._seen + 1
        self._load(*key)
        return frame // 2 + (self._seen % 97 if _fake_state() else 0)

    _seen = 0

    def composite(self, frame, matte, background, kept=None):
        self._held(frame, matte, kept)
        return background.copy()

    def remove(self, frame, matte, color_bgr, kept=None):
        self._held(frame, matte, kept)
        out = np.empty_like(frame)
        out[:] = np.asarray(color_bgr, np.uint8)
        return out

    def superres(self, frame, scale, mode=1):
        import cv2
        h, w = frame.shape[:2]
        return cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_NEAREST)

    def stats(self):
        frames, self._frames = self._frames, 0
        return {"frames": frames, "upload": 0.0, "mattes": self._mattes, "kept_mattes": self._took_kept}

    def chain(self, frame, steps, background=None, want_matte=False, keep_background=False, matte_u8=False):
        if background is None and keep_background:
            background = self._kept
        else:                                    # its own copy: the caller's is in the shared block
            self._kept = background = None if background is None else np.array(background)
        out, m = frame, None
        kept = False
        for op, p in steps:
            if op == "denoise":
                out = self.denoise(out, p.get("strength", 1.0))
            elif op == "matte" and p.get("kept") is not None:
                self._held(out, None, p["kept"])
                m, kept = np.full(out.shape[:2], 0.5, np.float32), True
            elif op == "matte":
                m = self.matte(out, p.get("mode", 0))
                self._mattes += 1
            elif op == "blur":
                out = self.blur(out, m, p.get("strength", 0.5))
            elif op == "composite":
                out = self.composite(out, m, background)
            elif op == "remove":
                out = self.remove(out, m, p.get("color", (0, 0, 0)))
            elif op == "superres":
                out = self.superres(out, p["scale"])
        if m is not None and matte_u8:
            m = np.clip(m * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return out, (m if want_matte and not kept else None)

    def face_boxes(self, frame):
        self._load("face_boxes", frame.shape[:2])
        return [(10.0, 20.0, 30.0, 40.0)]

    def eye_contact(self, frame):
        self._frames += 1
        _behind_a_load()
        self._launched("fake_eye_contact")
        return frame.copy()

    def close(self):
        pass


def _make(kind: str, params: dict):
    runtime = str(params.get("runtime", ""))
    if _fake_enabled():
        if kind == "afx":
            return _FakeAudio(str(params.get("effect_id", "")), runtime)
        return _FakeVideo(runtime)
    if kind not in METHODS:
        raise ValueError(f"unknown object kind {kind!r}")
    from .. import checked_runtime                    # a protected folder, resolved, or refused
    folder = checked_runtime(kind, runtime)
    if kind == "afx":
        from ..afx import MaxineAudioEffect
        return MaxineAudioEffect(str(params["effect_id"]), folder)
    if kind == "vfx":
        from ..vfx import MaxineVideo
        return MaxineVideo(folder)
    from ..ar import MaxineAR
    return MaxineAR(folder)


def say(msg: str) -> None:
    """A line in the worker's log (nvidia-worker.log): what it was asked and how long it took."""
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


class _SayHandler(logging.Handler):
    """What NVIDIA's bindings log in this process (a model loaded, and how long it took), in the
    worker's own log with the time: the application's log has only how long its call waited."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            say(record.getMessage())
        except Exception:  # noqa: BLE001  (a log line is never a reason for a call to fail)
            pass


#: a call that takes this long is written down (seconds): the first frames through a model, a load
SLOW_CALL = 2.0


def _describe(kind: str, params: dict) -> str:
    return f"{kind} {params.get('effect_id', '')}".strip()


def _info(obj) -> dict:
    return {k: getattr(obj, k) for k in ("model_name", "latency") if isinstance(getattr(obj, k, None), (str, int))}


def cuda_probe() -> dict:
    """What the CUDA driver this process sees reports (ZLUDA's, under ZLUDA): for diagnostics."""
    out: dict = {}
    try:
        lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    except OSError as e:
        return {"error": f"no CUDA driver: {e}"}
    try:
        r = lib.cuInit(0)
        if r != 0:
            return {"error": f"cuInit returned {r}"}
        v, n = ctypes.c_int(), ctypes.c_int()
        lib.cuDriverGetVersion(ctypes.byref(v))
        lib.cuDeviceGetCount(ctypes.byref(n))
        out.update(driver_version=v.value, devices=n.value)
        if n.value:
            dev = ctypes.c_int()
            lib.cuDeviceGet(ctypes.byref(dev), 0)
            name = ctypes.create_string_buffer(256)
            lib.cuDeviceGetName(name, 256, dev)
            mem = ctypes.c_size_t()
            fn = getattr(lib, "cuDeviceTotalMem_v2", None) or lib.cuDeviceTotalMem
            fn(ctypes.byref(mem), dev)
            major, minor = ctypes.c_int(), ctypes.c_int()
            lib.cuDeviceGetAttribute(ctypes.byref(major), 75, dev)   # COMPUTE_CAPABILITY_MAJOR
            lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)   # COMPUTE_CAPABILITY_MINOR
            out.update(name=name.value.decode(errors="replace"), memory_mb=mem.value >> 20,
                       compute_capability=f"{major.value}.{minor.value}")
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def _hello() -> dict:
    return {"ok": True, "pid": os.getpid(), "python": sys.version.split()[0], "fake": _fake_enabled(),
            "zluda": bool(os.environ.get("ZLUDA_SASS_TRANSLATOR")),
            "cuda": {"error": "not probed (test stand-in)"} if _fake_enabled() else cuda_probe()}


def serve(conn) -> None:
    objs: dict[int, tuple[str, object]] = {}
    blocks: dict[str, object] = {}
    failed: set = set()
    next_id = 1
    arrays = res = outs = None
    while True:
        try:
            msg = protocol.recv(conn)
        except (EOFError, OSError):
            break
        except ValueError as e:
            protocol.send(conn, {"ok": False, "error": f"malformed request: {e}"})
            continue
        op = msg.get("op")
        try:
            if op == "hello":
                h = _hello()
                say(f"hello: {h.get('cuda')}")
                protocol.send(conn, h)
            elif op == "open":
                kind = msg.get("kind")
                if kind not in METHODS:
                    raise ValueError(f"unknown object kind {kind!r}")
                what = _describe(kind, msg.get("params") or {})
                say(f"loading {what}")
                t0 = time.perf_counter()
                try:
                    obj = _make(kind, msg.get("params") or {})
                except Exception as e:  # noqa: BLE001
                    say(f"loading {what} failed after {time.perf_counter() - t0:.1f} s: {type(e).__name__}: {e}\n"
                        + "".join(traceback.format_exception(e)).rstrip())
                    raise
                say(f"loaded {what} in {time.perf_counter() - t0:.1f} s")
                oid, next_id = next_id, next_id + 1
                objs[oid] = (kind, obj)
                protocol.send(conn, {"ok": True, "id": oid, "info": _info(obj)})
            elif op == "call":
                kind, obj = objs[int(msg["id"])]
                method = msg.get("method")
                if method not in METHODS[kind]:
                    raise ValueError(f"{kind} has no method {method!r}")
                name = str(msg.get("shm", ""))
                if name and name not in blocks:
                    for old in list(blocks):        # the channel replaced its block
                        blocks.pop(old).close()
                    blocks[name] = protocol.attach(name)
                buf = blocks[name].buf if name else memoryview(b"")
                # views of the shared block: the results are written to it only after the call
                arrays = protocol.unpack(buf, msg.get("arrays") or [], copy=False)
                args = msg.get("args") or {}
                if not isinstance(args, dict):
                    raise ValueError("args must be an object")
                began = time.perf_counter()
                if method == "configure":
                    getattr(obj, method)(args)
                    res = None
                elif method == "chain":
                    steps = [(str(op), dict(prm)) for op, prm in args.get("steps", [])]
                    res = obj.chain(arrays[0], steps, background=arrays[1] if len(arrays) > 1 else None,
                                    want_matte=bool(args.get("want_matte")),
                                    keep_background=bool(args.get("keep_background")),
                                    matte_u8=bool(args.get("matte_u8")))
                elif method in ("blur", "composite", "remove") and "kept" in args:
                    # the matte is the one the worker kept (matte_u8): it is not among the arrays
                    res = getattr(obj, method)(arrays[0], None, *arrays[1:], **args)
                else:
                    res = getattr(obj, method)(*arrays, **args)
                took = time.perf_counter() - began
                if took >= SLOW_CALL:                # in this process: not the wait for it outside
                    sizes = ", ".join("x".join(str(d) for d in a.shape[1::-1]) for a in arrays[:1] if a.ndim >= 2)
                    say(f"{method} on {kind} took {took:.1f} s" + (f" ({sizes})" if sizes else ""))
                if isinstance(res, tuple):           # several images (chain: frame, matte or None)
                    outs = [r for r in res if isinstance(r, np.ndarray)]
                    protocol.send(conn, {"ok": True, "arrays": protocol.pack(buf, outs)})
                elif isinstance(res, np.ndarray):
                    protocol.send(conn, {"ok": True, "arrays": protocol.pack(buf, [res])})
                elif isinstance(res, dict):          # stats: numbers by name
                    protocol.send(conn, {"ok": True, "value": {str(k): float(v) for k, v in res.items()}})
                else:
                    value = [list(map(float, b)) for b in res] if isinstance(res, list) else None
                    protocol.send(conn, {"ok": True, "value": value})
                # the arguments were views of the shared block, which cannot be closed while one is
                # alive (the channel replaces its block when a frame needs a larger one)
                arrays = res = outs = None
            elif op == "close":
                kind, obj = objs.pop(int(msg["id"]), (None, None))
                if obj is not None:
                    obj.close()
                protocol.send(conn, {"ok": True})
            elif op == "shutdown":
                protocol.send(conn, {"ok": True})
                os._exit(0)
            elif op == "crash" and _fake_enabled():
                os._exit(3)
            else:
                raise ValueError(f"unknown operation {op!r}")
        except Exception as e:  # noqa: BLE001
            arrays = res = outs = None
            tb = traceback.extract_tb(e.__traceback__)
            where = f" at {Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else ""
            if op == "call" and not isinstance(e, engines.MatteGone):   # (the caller sends its own)
                key = (msg.get("id"), f"{type(e).__name__}: {e}")          # once per object and error
                if key not in failed:
                    failed.add(key)
                    say(f"{msg.get('method')} on object {msg.get('id')} failed: {key[1]}{where}")
            try:
                protocol.send(conn, {"ok": False, "error": f"{type(e).__name__}: {e}{where}"})
            except OSError:
                break
    for _, obj in objs.values():
        try:
            obj.close()
        except Exception:  # noqa: BLE001
            pass
    for b in blocks.values():
        b.close()


def large_stacks() -> None:
    """Every thread started from now on gets STACK_BYTES of stack, or the most the platform accepts."""
    for size in (STACK_BYTES, 64 << 20, 16 << 20):
        try:
            threading.stack_size(size)
            return
        except (ValueError, RuntimeError):
            continue


def _watch_parent(pid: int) -> None:
    """Exit when the application exits, however it ends."""
    if sys.platform == "win32":
        k32 = ctypes.WinDLL("kernel32")
        h = k32.OpenProcess(0x00100000, False, pid)          # SYNCHRONIZE
        if h:
            k32.WaitForSingleObject(h, 0xFFFFFFFF)
            os._exit(0)
    while True:
        try:
            os.kill(pid, 0)
        except OSError:
            os._exit(0)
        time.sleep(1.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="openbroadcast-nvidia-worker")
    ap.add_argument("--address", required=True)
    ap.add_argument("--family", required=True, choices=["AF_PIPE", "AF_UNIX"])
    ap.add_argument("--parent", type=int, required=True)
    a = ap.parse_args(argv)
    key = os.environ.pop(protocol.KEY_ENV, "")
    if len(key) != 64:
        print("missing worker key", file=sys.stderr)
        return 2
    listener = Listener(a.address, a.family, authkey=bytes.fromhex(key))
    threading.Thread(target=_watch_parent, args=(a.parent,), daemon=True).start()
    try:     # a crash in NVIDIA's code (an access violation, say) leaves each thread's stack in the log
        import faulthandler
        faulthandler.enable(file=sys.stderr, all_threads=True)
    except Exception:  # noqa: BLE001
        pass
    # NVIDIA's loaders, and the compiler ZLUDA runs under them, recurse deeply: on the RX 9070 XT the
    # combined noise and echo model overflowed the 1.9 MiB stack these threads had. The address
    # space is only reserved; pages are committed as they are used.
    large_stacks()
    root = logging.getLogger("openbroadcast")
    root.addHandler(_SayHandler())
    root.setLevel(logging.INFO)
    root.propagate = False
    print(f"worker {os.getpid()} listening", file=sys.stderr, flush=True)
    while True:
        try:
            conn = listener.accept()
        except Exception as e:  # noqa: BLE001  (a client that failed authentication)
            print(f"rejected a connection: {type(e).__name__}", file=sys.stderr, flush=True)
            continue
        threading.Thread(target=serve, args=(conn,), daemon=True).start()
