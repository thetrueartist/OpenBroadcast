"""Reading files out of a pinned NSIS package without running it.

NVIDIA publishes its Video Effects and AR runtimes as NSIS packages in non-solid mode: after a small
compressed header, every file NVIDIA put in the package is one data block, a 32-bit length word (top
bit set when the block is raw-deflate compressed) followed by the data. Where each runtime file's
block is, whether it is compressed and how long it is are recorded in nvidia_runtimes.json by
scripts/nvidia_manifest.py from the pinned package. Nothing here interprets the package's installer
script, and nothing in the package is ever run.

The package is untrusted input until it is checked, so every read is bounded: a block is read only
at its recorded offset, must begin with its recorded length word, is inflated to at most its recorded
size, must end exactly there, and must hash to the recorded SHA-256. Anything else raises
PackageError and nothing is used.
"""
from __future__ import annotations

import hashlib
import struct
import zlib
from typing import BinaryIO, Callable, Optional

COMPRESSED = 0x80000000
_CHUNK = 1 << 20


class PackageError(IOError):
    pass


def _word(f: BinaryIO, offset: int, compressed: bool, stored: int) -> None:
    if offset < 0 or stored <= 0 or stored >= COMPRESSED:
        raise PackageError(f"bad block record at {offset}")
    f.seek(offset)
    raw = f.read(4)
    if len(raw) != 4:
        raise PackageError(f"the package ends before the block at {offset}")
    (n,) = struct.unpack("<I", raw)
    if n != (stored | (COMPRESSED if compressed else 0)):
        raise PackageError(f"the block at {offset} is not the one recorded for this package")


def read_header(f: BinaryIO, offset: int, stored: int, size: int) -> bytes:
    """The package's compressed header block, inflated (at most `size` bytes, exactly)."""
    _word(f, offset, True, stored)
    data = f.read(stored)
    if len(data) != stored:
        raise PackageError("the package ends inside its header")
    d = zlib.decompressobj(-15)
    out = d.decompress(data, size + 1)
    if len(out) != size or not d.eof:
        raise PackageError("the package's header is not the one recorded for this package")
    return out


def copy_block(f: BinaryIO, offset: int, compressed: bool, stored: int, size: int, sha256: str,
               out: BinaryIO, cancelled: Callable[[], bool] = lambda: False,
               progress: Optional[Callable[[int], None]] = None) -> None:
    """Write the file in the block at `offset` to `out`, checking it as described above."""
    _word(f, offset, compressed, stored)
    h = hashlib.sha256()
    d = zlib.decompressobj(-15) if compressed else None
    left, written = stored, 0

    def emit(b: bytes) -> None:
        nonlocal written
        written += len(b)
        if written > size:
            raise PackageError(f"the block at {offset} unpacks to more than the recorded {size} bytes")
        h.update(b)
        out.write(b)

    while left:
        if cancelled():
            from .components import Cancelled
            raise Cancelled()
        chunk = f.read(min(left, _CHUNK))
        if not chunk:
            raise PackageError(f"the package ends inside the block at {offset}")
        left -= len(chunk)
        if d is None:
            emit(chunk)
        else:
            emit(d.decompress(chunk, size - written + 1))
            while d.unconsumed_tail:                      # bounded: never more than size + 1 at once
                emit(d.decompress(d.unconsumed_tail, size - written + 1))
        if progress:
            progress(stored - left)
    if d is not None:
        emit(d.flush())
        if not d.eof or d.unused_data:
            raise PackageError(f"the block at {offset} does not end where it is recorded to end")
    if written != size or h.hexdigest() != sha256:
        raise PackageError(f"the block at {offset} is not the file recorded for this package")
