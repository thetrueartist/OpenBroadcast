"""Index the GPU kernels shipped in NVIDIA's public CUDA libraries, then match what an engine uses.

ZLUDA translates PTX and ignores SASS. If NVIDIA's encrypted engine hands the driver
SASS-only modules, the question is whether NVIDIA ships the *same* kernels as PTX
elsewhere, e.g. in the public `nvinfer_builder_resource_10.dll` of the identical
TensorRT version. This tool answers that without touching the engine:

    # 1. index NVIDIA's public library (names and hashes only)
    python compat/kernel_index.py build nvinfer_builder_resource_10.dll nvinfer_10.dll --out trt104_index.json.gz

    # 2. match kernel names seen in a ZLUDA trace, and/or modules ZLUDA dumped, against the index
    python compat/kernel_index.py match trt104_index.json.gz --trace-dir runs/amd-trace/zluda
    python compat/kernel_index.py match trt104_index.json.gz --modules <dump dir>

For dumped modules only a SHA-256 is computed and compared; their contents are not
read further, copied or reported. The index holds kernel names, architectures and hashes,
never code.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import mmap
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fatbin_census import decode_entry, iter_containers  # noqa: E402

PTX_ENTRY = re.compile(rb"\.(?:visible\s+)?\.?entry\s+([A-Za-z_$][\w$]*)")


def elf_kernel_names(elf: bytes) -> list[str]:
    """Kernel names from a CUDA ELF: sections called `.text.<kernel>`."""
    if elf[:4] != b"\x7fELF" or elf[4] != 2:
        return []
    try:
        shoff = struct.unpack_from("<Q", elf, 0x28)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
        if not shoff or shentsize < 64 or shnum == 0 or shstrndx >= shnum:
            return []
        def sh(i):
            return struct.unpack_from("<IIQQQQ", elf, shoff + i * shentsize)
        _, _, _, _, str_off, str_size = sh(shstrndx)
        strtab = elf[str_off:str_off + str_size]
        names = []
        for i in range(shnum):
            name_off = sh(i)[0]
            end = strtab.find(b"\0", name_off)
            nm = strtab[name_off:end].decode("ascii", "replace")
            if nm.startswith(".text."):
                names.append(nm[6:])
        return names
    except struct.error:
        return []


def build(paths: list[str]) -> dict:
    kernels: dict[str, dict] = defaultdict(lambda: {"ptx": set(), "sass": set()})
    modules: dict[str, dict] = {}
    sources = []
    for path in paths:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        sources.append({"file": Path(path).name, "sha256": h.hexdigest()})
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            for _off, ents in iter_containers(buf):
                ptx_archs = sorted({a for k, a, *_ in ents if k == "PTX"})
                ptx_names: set[str] = set()
                sass = []
                for kind, arch, p, eh, ps in ents:
                    try:
                        data = decode_entry(buf, p, eh, ps)
                    except Exception:  # noqa: BLE001
                        continue
                    if kind == "PTX":
                        names = [m.decode() for m in PTX_ENTRY.findall(data)]
                        ptx_names.update(names)
                        for nm in names:
                            kernels[nm]["ptx"].add(arch)
                    elif kind == "SASS":
                        names = elf_kernel_names(data)
                        for nm in names:
                            kernels[nm]["sass"].add(arch)
                        sass.append((hashlib.sha256(data).hexdigest(), arch, names))
                for digest, arch, names in sass:
                    modules[digest] = {"arch": arch, "kernels": names[:8], "n_kernels": len(names),
                                       "ptx_sibling_archs": ptx_archs,
                                       "ptx_covers_all_kernels": bool(names) and set(names) <= ptx_names,
                                       "source": Path(path).name}
    return {"sources": sources,
            "kernels": {k: {"ptx": sorted(v["ptx"]), "sass": sorted(v["sass"])} for k, v in kernels.items()},
            "modules": modules}


def load_index(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def match(index: dict, names: set[str], module_dir: str | None) -> dict:
    kern = index["kernels"]
    found = {n: kern[n] for n in names if n in kern}
    rep = {"names_checked": len(names), "names_known": len(found),
           "known_with_ptx": sorted(n for n, v in found.items() if v["ptx"]),
           "known_sass_only": sorted(n for n, v in found.items() if not v["ptx"]),
           "unknown": sorted(names - set(found))[:500]}
    if module_dir:
        mods = index["modules"]
        hits, misses = [], 0
        for f in sorted(Path(module_dir).rglob("*")):
            if not f.is_file():
                continue
            with open(f, "rb") as fh:
                head = fh.read(4)
            if head != b"\x7fELF":
                continue
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            if digest in mods:
                m = mods[digest]
                hits.append({"file": f.name, "arch": m["arch"], "ptx_sibling_archs": m["ptx_sibling_archs"],
                             "ptx_covers_all_kernels": m["ptx_covers_all_kernels"], "kernels": m["kernels"]})
            else:
                misses += 1
        rep["dumped_sass_modules_matching_public_library"] = hits
        rep["dumped_sass_modules_not_in_index"] = misses
    return rep


def names_from_trace(trace_dir: str, index: dict) -> set[str]:
    """Identifier-like tokens in trace text files that are known kernel names, plus anything that
    looks like a mangled or TensorRT-style kernel name."""
    kern = index["kernels"]
    out: set[str] = set()
    tok = re.compile(r"[A-Za-z_$][\w$]{5,}")
    for f in Path(trace_dir).rglob("*"):
        if not f.is_file():
            continue
        with open(f, "rb") as fh:
            head = fh.read(512)
        if head[:4] == b"\x7fELF" or (b".version" in head and b".target" in head) or b"\x00" in head[:64]:
            continue  # GPU module dumps are never read here
        text = f.read_text(encoding="utf-8", errors="replace")
        for t in tok.findall(text):
            if t in kern or t.startswith("_Z") or re.match(r"(sm\d\d|cutlass|xmma|trt_|myelin|cask)", t):
                out.add(t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("dlls", nargs="+")
    b.add_argument("--out", required=True)
    m = sub.add_parser("match")
    m.add_argument("index")
    m.add_argument("--names", help="text file, one kernel name per line")
    m.add_argument("--trace-dir")
    m.add_argument("--modules", help="directory of modules dumped by ZLUDA (hashed only)")
    m.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "build":
        idx = build(a.dlls)
        with gzip.open(a.out, "wt", encoding="utf-8") as f:
            json.dump(idx, f)
        n_ptx = sum(1 for v in idx["kernels"].values() if v["ptx"])
        print(f"indexed {len(idx['kernels'])} kernels ({n_ptx} with PTX), {len(idx['modules'])} SASS modules -> {a.out}")
        return 0
    idx = load_index(a.index)
    names: set[str] = set()
    if a.names:
        names |= {ln.strip() for ln in Path(a.names).read_text().splitlines() if ln.strip()}
    if a.trace_dir:
        names |= names_from_trace(a.trace_dir, idx)
    rep = match(idx, names, a.modules)
    text = json.dumps(rep, indent=1)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
