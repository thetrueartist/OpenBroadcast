"""Read-only inventory of a local NVIDIA Broadcast installation.

Run this on a machine where you installed NVIDIA Broadcast yourself. It never
copies, modifies, decrypts or uploads anything: it walks the install and NGX
folders and reports, per file, size, SHA-256, the first 32 header bytes (hex,
for format identification), a format guess, byte entropy, and for Windows
binaries the imported DLLs and version strings. Share the resulting JSON/Markdown
report, not the files. Read it before sharing; it contains paths from your disk.

    python compat/inspect_install.py                      # auto-discover (Windows)
    python compat/inspect_install.py "D:\\some\\folder"    # inspect a specific folder
    python compat/inspect_install.py --out report         # writes report.json + report.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

INTERESTING_EXT = {".trtpkg", ".engine", ".plan", ".onnx", ".bin", ".dat", ".pkg", ".dll", ".exe", ".node", ".sys",
                   ".json", ".txt", ".cfg", ".nvi", ".ini", ".xml", ".hdr", ".png", ".model", ".wts"}
GPU_RUNTIME_HINTS = re.compile(rb"(nvinfer[\w.]*|tensorrt[\w.]*|tensorrt_rtx[\w.]*|cudart64_\d+|cublas\w*64_\d+|"
                               rb"cudnn\w*64_\d+|nvrtc\w*|npp\w+64_\d+|nvngx\w*|nvcuda|NVVideoEffects|NVAudioEffects|"
                               rb"NVCVImage|nvARPose|onnxruntime)", re.I)


def default_roots() -> list[Path]:
    env = os.environ
    cands = [
        Path(env.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVIDIA Broadcast",
        Path(env.get("ProgramData", r"C:\ProgramData")) / "NVIDIA Corporation" / "NVIDIA Broadcast",
        Path(env.get("ProgramData", r"C:\ProgramData")) / "NVIDIA" / "NGX",
        Path(env.get("LOCALAPPDATA", "")) / "NVIDIA Corporation" / "NVIDIA Broadcast" if env.get("LOCALAPPDATA") else None,
        Path(env.get("APPDATA", "")) / "nvidia-broadcast" if env.get("APPDATA") else None,
    ]
    return [p for p in cands if p and p.exists()]


def entropy(data: bytes) -> float:
    if not data:
        return 0.0
    c = Counter(data)
    n = len(data)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def guess_format(head: bytes, ent: float) -> str:
    sigs = [
        (b"MZ", "PE executable/DLL"), (b"\x7fELF", "ELF (e.g. CUDA cubin)"), (b"PK\x03\x04", "ZIP container"),
        (b"\x1f\x8b", "gzip"), (b"\x28\xb5\x2f\xfd", "zstd"), (b"\x04\x22\x4d\x18", "LZ4 frame"),
        (b"\xfd7zXZ", "xz"), (b"7z\xbc\xaf", "7-Zip"), (b"ptrt", "TensorRT serialized engine"),
        (b"ftrt", "TensorRT serialized engine (legacy)"), (b"\x89PNG", "PNG"), (b"#?RADIANCE", "Radiance HDR"),
        (b"{", "JSON/text"), (b"<?xml", "XML"), (b"\xef\xbb\xbf", "UTF-8 text (BOM)"), (b"//", "text/source"),
        (b".version", "PTX source"),
    ]
    for sig, name in sigs:
        if head.startswith(sig):
            return name
    if head[:1] == b"\x08" and len(head) > 2 and head[1] < 0x20:
        return "possibly ONNX/protobuf"
    if b"ptrt" in head[:64]:
        return "contains TensorRT engine magic near start (wrapped engine?)"
    if ent > 7.9:
        return "high-entropy, no known header (entropy alone cannot tell compression from encryption; run trtpkg_probe.py)"
    if all(32 <= b < 127 or b in (9, 10, 13) for b in head[:64]):
        return "plain text"
    return "unknown binary"


def pe_info(path: Path) -> dict:
    try:
        import pefile
    except ImportError:
        return {"note": "install 'pefile' for import/version details"}
    try:
        pe = pefile.PE(str(path), fast_load=True)
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY[d] for d in (
            "IMAGE_DIRECTORY_ENTRY_IMPORT", "IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT", "IMAGE_DIRECTORY_ENTRY_RESOURCE")])
        imports = []
        for attr in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
            for imp in getattr(pe, attr, []):
                imports.append(imp.dll.decode(errors="ignore"))
        ver = {}
        for fi in getattr(pe, "FileInfo", []) or []:
            for entry in fi:
                for st in getattr(entry, "StringTable", []) or []:
                    for k, v in st.entries.items():
                        if k in (b"FileVersion", b"ProductName", b"FileDescription", b"ProductVersion"):
                            ver[k.decode()] = v.decode(errors="ignore")
        machine = {0x8664: "x64", 0x14c: "x86", 0xaa64: "arm64"}.get(pe.FILE_HEADER.Machine, hex(pe.FILE_HEADER.Machine))
        return {"arch": machine, "imports": sorted(set(imports)), "version": ver}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def scan_file(path: Path, deep: bool) -> dict:
    size = path.stat().st_size
    h = hashlib.sha256()
    head = b""
    sample = b""
    runtime_refs: set[str] = set()
    has_ptx = has_cubin = False
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            if not head:
                head = chunk[:64]
                sample = chunk[:1 << 20]
            h.update(chunk)
            if deep:
                runtime_refs.update(m.decode(errors="ignore").lower() for m in GPU_RUNTIME_HINTS.findall(chunk))
                has_ptx |= b".visible .entry" in chunk or b".target sm_" in chunk
                has_cubin |= b".nv.info" in chunk
    ent = entropy(sample)
    info = {"path": str(path), "size": size, "sha256": h.hexdigest(), "head_hex": head[:32].hex(),
            "format": guess_format(head, ent), "entropy_first_mb": round(ent, 3)}
    if deep:
        info["gpu_runtime_refs"] = sorted(runtime_refs)[:40]
        info["embedded_ptx"] = has_ptx
        info["embedded_cubin_sections"] = has_cubin
    if head.startswith(b"MZ"):
        info["pe"] = pe_info(path)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="folders to inspect (default: known NVIDIA Broadcast/NGX locations)")
    ap.add_argument("--out", default="", help="write <out>.json and <out>.md")
    ap.add_argument("--all", action="store_true", help="include every file type, not just the interesting ones")
    args = ap.parse_args()
    roots = [Path(p) for p in args.paths] or default_roots()
    if not roots:
        print("No NVIDIA Broadcast / NGX folders found. Pass a folder path explicitly.", file=sys.stderr)
        return 1
    files = []
    for root in roots:
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            if args.all or ext in INTERESTING_EXT or ext == "":
                deep = ext in (".dll", ".exe", ".node", ".sys", ".trtpkg", ".engine", ".plan", ".bin", "")
                try:
                    files.append(scan_file(p, deep))
                except OSError as e:
                    files.append({"path": str(p), "error": str(e)})
    report = {"roots": [str(r) for r in roots], "file_count": len(files), "files": files}
    models = [f for f in files if f.get("path", "").lower().endswith((".trtpkg", ".engine", ".plan", ".onnx"))]
    summary = ["# NVIDIA Broadcast install inventory", "", f"Roots: {', '.join(report['roots'])}",
               f"Files inspected: {len(files)}", "", "## Model packages", "",
               "| file | size | format guess | entropy (bits/byte) |", "|---|---:|---|---:|"]
    for f in models:
        summary.append(f"| {Path(f['path']).name} | {f['size']:,} | {f['format']} | {f['entropy_first_mb']} |")
    summary += ["", "## Binaries and GPU runtime references", ""]
    for f in files:
        if f.get("pe"):
            refs = ", ".join(f.get("gpu_runtime_refs", [])[:12])
            summary.append(f"- `{Path(f['path']).name}` {f['pe'].get('version', {}).get('FileVersion', '')} "
                           f"— imports: {', '.join(x for x in f['pe'].get('imports', []) if 'api-ms' not in x)[:300]}"
                           + (f" — references: {refs}" if refs else ""))
    md = "\n".join(summary) + "\n"
    if args.out:
        Path(args.out + ".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        Path(args.out + ".md").write_text(md, encoding="utf-8")
        print(f"wrote {args.out}.json and {args.out}.md")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
