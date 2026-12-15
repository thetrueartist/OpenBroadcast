#!/usr/bin/env python3
"""Read the files out of a hardware-test export that was cut short.

    python scripts/recover_export.py hardware-test-export.zip out_folder

An export is a zip, and a zip's list of contents is written last: if the computer goes down while
the export is being written, the file that is left has no list and no program opens it. Its
members are still in it one after another, each behind its own header, and every one that was
written completely can be read. (1.1.22's run on an RX 9070 XT ended that way.) The export is
somebody else's file: members are written only under the folder given, never by an absolute path
or one that climbs out of it.
"""
from __future__ import annotations

import struct
import sys
import zlib
from pathlib import Path


def recover(src: Path, out: Path) -> list:
    """[(name, bytes written, "ok" | "cut off" | why)] for every member found."""
    data = Path(src).read_bytes()
    out = Path(out).resolve()
    found, pos = [], 0
    while True:
        pos = data.find(b"PK\x03\x04", pos)
        if pos < 0 or pos + 30 > len(data):
            break
        _ver, flag, method, _t, _d, crc, csize, _usize, nlen, xlen = struct.unpack("<HHHHHIIIHH", data[pos + 4:pos + 30])
        name = data[pos + 30:pos + 30 + nlen].decode("utf-8", "replace")
        start = pos + 30 + nlen + xlen
        sized = not flag & 8                           # else the sizes follow the data
        raw = data[start:start + csize] if sized else data[start:]
        state, body = "ok", b""
        if method == 8:
            d = zlib.decompressobj(-15)
            try:
                body = d.decompress(raw)
                if not sized:
                    csize = len(raw) - len(d.unused_data)
                if not d.eof or (sized and len(raw) < csize):
                    state = "cut off"
            except zlib.error as e:
                state = f"damaged: {e}"
        elif method == 0:
            body = raw
            if sized and len(raw) < csize:
                state = "cut off"
        else:
            state = f"compression method {method} is not read"
        if state == "ok" and sized and zlib.crc32(body) & 0xFFFFFFFF != crc:
            state = "does not match its checksum"
        target = (out / name).resolve()
        if name.endswith("/") or (out != target and out not in target.parents):
            state = "not written: its path leaves the folder"
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
        found.append((name, len(body), state))
        pos = start + max(csize, 1)
    return found


def main(argv: list) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    found = recover(Path(argv[0]), Path(argv[1]))
    for name, size, state in found:
        print(f"{size:12d}  {state:8s} {name}")
    print(f"{len(found)} files, {sum(1 for f in found if f[2] == 'ok')} complete")
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
