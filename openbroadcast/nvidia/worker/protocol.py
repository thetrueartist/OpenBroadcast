"""Wire format between the application and the NVIDIA worker process.

Control messages are JSON over a `multiprocessing.connection` channel (a named pipe on Windows, a
Unix socket in a private folder elsewhere), authenticated with a random key the application gives
the worker in its environment. Nothing is pickled: the worker runs NVIDIA's code and translated GPU
code, so its replies are parsed as data only.

Bulk data (audio blocks, video frames) goes through a shared-memory block owned by each channel:
the request names the block and lists the arrays in it (offset, shape, dtype); the reply lists the
result arrays, written to the same block from offset 0.
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import tempfile
from multiprocessing import shared_memory
from pathlib import Path
from typing import Optional

import numpy as np

KEY_ENV = "OPENBROADCAST_WORKER_KEY"
DTYPES = {"uint8", "float32", "float64", "int32", "int64", "uint16"}
#: largest message accepted on a control channel (arrays never travel in it)
MAX_MESSAGE = 1 << 20


def new_address() -> tuple[str, str]:
    """(address, family) for a new worker listener, private to this user."""
    token = secrets.token_hex(8)
    if sys.platform == "win32":
        return rf"\\.\pipe\openbroadcast-nvidia-{os.getpid()}-{token}", "AF_PIPE"
    folder = Path(tempfile.mkdtemp(prefix="ob-nv-"))     # mode 0700
    return str(folder / f"w-{token}.sock"), "AF_UNIX"


def new_key() -> bytes:
    return secrets.token_bytes(32)


def send(conn, msg: dict) -> None:
    conn.send_bytes(json.dumps(msg, separators=(",", ":")).encode())


def recv(conn, timeout: Optional[float] = None) -> dict:
    if timeout is not None and not conn.poll(timeout):
        raise TimeoutError(f"no reply within {timeout:g} s")
    raw = conn.recv_bytes(MAX_MESSAGE)
    msg = json.loads(raw)
    if not isinstance(msg, dict):
        raise ValueError("malformed message")
    return msg


def attach(name: str) -> shared_memory.SharedMemory:
    """Open a block created by the other process without letting this process's resource tracker
    delete it at exit (the creator owns it)."""
    shm = shared_memory.SharedMemory(name=name)
    if sys.platform != "win32":
        try:
            from multiprocessing import resource_tracker
            resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    return shm


def pack(buf: memoryview, arrays: list[np.ndarray]) -> list[dict]:
    """Copy arrays into buf back to back (16-byte aligned); their descriptions for a message."""
    out, off = [], 0
    for a in arrays:
        a = np.ascontiguousarray(a)
        if a.dtype.name not in DTYPES:
            raise TypeError(f"unsupported dtype {a.dtype}")
        n = a.nbytes
        if off + n > len(buf):
            raise BufferError(f"{off + n} bytes needed, {len(buf)} available")
        buf[off:off + n] = a.reshape(-1).view(np.uint8).data
        out.append({"offset": off, "shape": list(a.shape), "dtype": a.dtype.name})
        off = (off + n + 15) & ~15
    return out


def need(arrays: list[np.ndarray]) -> int:
    return sum((np.asarray(a).nbytes + 15) & ~15 for a in arrays)


def unpack(buf: memoryview, specs: list, copy: bool = True) -> list[np.ndarray]:
    """Arrays described by specs, read from buf; every field is checked against the buffer."""
    out = []
    for sp in specs:
        if not isinstance(sp, dict) or sp.get("dtype") not in DTYPES:
            raise ValueError("bad array description")
        shape = [int(d) for d in sp.get("shape", [])]
        if any(d < 0 for d in shape) or len(shape) > 4:
            raise ValueError("bad array shape")
        dt = np.dtype(sp["dtype"])
        n = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        off = int(sp.get("offset", -1))
        if off < 0 or off + n > len(buf):
            raise ValueError("array outside the shared block")
        a = np.frombuffer(buf, dtype=dt, count=n // dt.itemsize if dt.itemsize else 0, offset=off).reshape(shape)
        out.append(a.copy() if copy else a)
    return out
