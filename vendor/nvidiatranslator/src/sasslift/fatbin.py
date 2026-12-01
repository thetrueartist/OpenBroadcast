"""Count the CUDA GPU code embedded in a binary, by format and architecture.

CUDA binaries embed "fatbinary" containers (magic 0xBA55ED50). Each container
holds one or more entries: PTX (virtual ISA, JIT-compiled by the driver, and
the form ZLUDA translates) or SASS/cubin (native machine code for one NVIDIA
architecture). A container with no PTX entry can only run on the NVIDIA
architectures it has SASS for.

This reads headers only. It does not decompress, disassemble or extract code.

    python -m sasslift.fatbin nvinfer_10.dll [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import mmap
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

MAGIC = struct.pack("<I", 0xBA55ED50)
KIND = {1: "PTX", 2: "SASS", 4: "NVVM-IR"}
FLAG_COMPRESSED = 0x2000
FLAG_COMPRESSED_ZSTD = 0x8000


def parse_entries(buf, off: int, size: int):
    """Yield (kind, arch, payload_size, flags) for each entry of one container."""
    p, end = off + 16, off + 16 + size
    while p + 64 <= end:
        kind, _ver, hsize, psize = struct.unpack_from("<HHIQ", buf, p)
        if kind not in KIND or not 64 <= hsize <= 256 or psize > size:
            return
        arch = struct.unpack_from("<I", buf, p + 28)[0]
        flags = struct.unpack_from("<Q", buf, p + 40)[0]
        yield kind, arch, psize, flags
        p += hsize + psize


#: Largest decompressed entry accepted. The size comes from the (untrusted) entry header and is
#: allocated before decompression; real cubins are far smaller.
MAX_DECODED = 1 << 30


def decode_entry(buf, p: int, hsize: int, psize: int) -> bytes:
    """Payload of one fatbin entry, decompressed if needed (LZ4 block or zstd). Raises ValueError
    for an entry whose header is inconsistent with the buffer or declares an oversized payload."""
    if p < 0 or p + 64 > len(buf) or p + hsize + psize > len(buf):
        raise ValueError("fatbin entry extends past the end of the image")
    csz = struct.unpack_from("<I", buf, p + 16)[0]
    flags = struct.unpack_from("<Q", buf, p + 40)[0]
    dsz = struct.unpack_from("<Q", buf, p + 56)[0]
    payload = bytes(buf[p + hsize:p + hsize + psize])
    if flags & FLAG_COMPRESSED_ZSTD:
        # streamed, so a missing or false size in the header cannot make us allocate up front
        import io
        import zstandard
        cap = dsz if 0 < dsz <= MAX_DECODED else MAX_DECODED
        parts, total = [], 0
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(payload[:csz or psize])) as r:
            while chunk := r.read(1 << 20):
                total += len(chunk)
                if total > cap:
                    raise ValueError(f"fatbin entry decompresses to more than {cap} bytes")
                parts.append(chunk)
        return b"".join(parts)
    if flags & FLAG_COMPRESSED and not 0 < dsz <= MAX_DECODED:
        raise ValueError(f"fatbin entry declares a decompressed size of {dsz} bytes")
    if flags & FLAG_COMPRESSED:
        import lz4.block
        return lz4.block.decompress(payload[:csz or psize], uncompressed_size=dsz)
    return payload


def iter_containers(buf):
    """Yield (offset, [(kind_name, arch, entry_offset, header_size, payload_size), ...]) per container."""
    n = len(buf)
    i = 0
    while True:
        i = buf.find(MAGIC, i)
        if i < 0:
            return
        ver, hsz, fsz = struct.unpack_from("<HHQ", buf, i + 4)
        if ver != 1 or hsz != 16 or not 0 < fsz < n - i:
            i += 4
            continue
        ents, p, end = [], i + 16, i + 16 + fsz
        while p + 64 <= end:
            kind, _v, eh, ps = struct.unpack_from("<HHIQ", buf, p)
            if kind not in KIND or not 64 <= eh <= 256 or ps > fsz:
                break
            ents.append((KIND[kind], struct.unpack_from("<I", buf, p + 28)[0], p, eh, ps))
            p += eh + ps
        if ents:
            yield i, ents
            i = end
        else:
            i += 4


def census(path: Path) -> dict:
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        n = len(buf)
        entries = Counter()
        entry_bytes = Counter()
        containers = 0
        ptx_containers = 0
        sass_only_arch_sets = Counter()
        compressed = Counter()
        i = 0
        while True:
            i = buf.find(MAGIC, i)
            if i < 0:
                break
            ver, hsz, fsz = struct.unpack_from("<HHQ", buf, i + 4)
            if ver != 1 or hsz != 16 or not 0 < fsz < n - i:
                i += 4
                continue
            ents = list(parse_entries(buf, i, fsz))
            if not ents:
                i += 4
                continue
            containers += 1
            kinds_here = set()
            sass_archs = set()
            for kind, arch, psize, flags in ents:
                k = KIND[kind]
                kinds_here.add(k)
                entries[(k, arch)] += 1
                entry_bytes[(k, arch)] += psize
                if flags & FLAG_COMPRESSED_ZSTD:
                    compressed["zstd"] += 1
                elif flags & FLAG_COMPRESSED:
                    compressed["lz4-style"] += 1
                else:
                    compressed["none"] += 1
                if k == "SASS":
                    sass_archs.add(arch)
            if "PTX" in kinds_here:
                ptx_containers += 1
            else:
                sass_only_arch_sets[tuple(sorted(sass_archs))] += 1
            i += 16 + fsz
    by_arch = defaultdict(dict)
    for (k, arch), c in sorted(entries.items()):
        by_arch[k][f"sm_{arch}"] = {"entries": c, "bytes": entry_bytes[(k, arch)]}
    return {
        "file": str(path),
        "containers": containers,
        "containers_with_ptx": ptx_containers,
        "containers_sass_only": containers - ptx_containers,
        "entries_by_kind_and_arch": by_arch,
        "sass_only_arch_sets": {",".join(f"sm_{a}" for a in k) or "none": v
                                for k, v in sass_only_arch_sets.most_common(12)},
        "payload_compression": dict(compressed),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    results = [census(Path(f)) for f in args.files]
    for r in results:
        print(f"== {r['file']}")
        print(f"   fatbin containers: {r['containers']}  with PTX: {r['containers_with_ptx']}  "
              f"SASS only: {r['containers_sass_only']}")
        for k, archs in r["entries_by_kind_and_arch"].items():
            row = ", ".join(f"{a} x{v['entries']} ({v['bytes'] / 1e6:.1f} MB)" for a, v in archs.items())
            print(f"   {k}: {row}")
        print(f"   SASS-only containers by arch set: {r['sass_only_arch_sets']}")
        print(f"   payload compression: {r['payload_compression']}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
