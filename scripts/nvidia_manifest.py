"""Make openbroadcast/setup/nvidia_runtimes.json: the SHA-256 and size of every library and model
NVIDIA's pinned runtime installers put on a computer, so the setup can tell a genuine, unmodified
runtime of a known version from anything else. Maintainer tool; only hashes go into the repository.

    python scripts/nvidia_manifest.py DIR

DIR holds the pinned installers (compat/pins.py), each unpacked beside it with 7-Zip as
"<installer>.x" (7z x -o<installer>.x <installer>). Audio Effects lists its installed files in its
own manifest (nv/AudioFXSDK.nvi); the Video Effects and AR installers install the files they carry,
as they carry them.

For the Video Effects and AR packages (NSIS, non-solid) it also records where each file's data block
is in the package (offset of its length word, compressed or not, stored length), the header block,
and where in the header the licence NVIDIA's installer shows is, with its SHA-256: what the setup
needs to unpack the runtime and show the licence without running the installer or using 7-Zip
(openbroadcast/setup/nsis.py). Every recorded block is matched to a file by SHA-256 and size.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "compat"))
import pins  # noqa: E402

OUT = ROOT / "openbroadcast" / "setup" / "nvidia_runtimes.json"

#: installer name -> (kind, version, GPU build, the library that identifies the runtime)
RUNTIMES = {
    "2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe": ("afx", "1.6.1.2", "Ampere", "NVAudioEffects.dll"),
    "nvidia_video_effects_sdk_installer_v0.7.6_ampere.exe": ("vfx", "0.7.6", "Ampere", "NVVideoEffects.dll"),
    "nvidia_ar_sdk_installer_v0.8.7_ampere.exe": ("ar", "0.8.7", "Ampere", "nvARPose.dll"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


LICENCE_DOCS = ("ThirdPartyLicenses.txt", "NVIDIA Maxine EULA.pdf")
#: the agreement, whichever form a package carries it in (accepted once for every runtime it covers)
LICENCE_ID = "nvidia-sla-2024-06-05+ai-product-terms-2024-06-13"
LICENCE_TITLE = ("NVIDIA Software License Agreement (v. June 5, 2024) with the Product-Specific Terms for "
                 "NVIDIA AI Products (v. June 13, 2024)")


def nsis_layout(exe: Path) -> tuple[dict, list[dict]]:
    """The firstheader's header block and every data block of a non-solid NSIS package."""
    with open(exe, "rb") as f:
        pos = 0
        while True:
            f.seek(pos)
            b = f.read(28)
            if len(b) < 28:
                sys.exit(f"{exe.name}: no NSIS header")
            if b[4:8] == struct.pack("<I", 0xDEADBEEF) and b[8:20] == b"NullsoftInst":
                break
            pos += 512
        _flags, _sig, _magic, hdr_len, total = struct.unpack("<II12sII", b)
        f.seek(pos + 28)
        (n,) = struct.unpack("<I", f.read(4))
        if not n & 0x80000000:
            sys.exit(f"{exe.name}: the header block is not compressed (not the layout this tool knows)")
        stored = n & 0x7FFFFFFF
        hdr = zlib.decompressobj(-15).decompress(f.read(stored))
        if len(hdr) != hdr_len:
            sys.exit(f"{exe.name}: header length mismatch")
        header = {"offset": pos + 28, "stored": stored, "size": hdr_len, "data": hdr}
        q, end, blocks = pos + 28 + 4 + stored, pos + total, []
        while q + 4 <= end:
            f.seek(q)
            (n,) = struct.unpack("<I", f.read(4))
            comp, size = bool(n & 0x80000000), n & 0x7FFFFFFF
            if size == 0 or q + 4 + size > end:
                break                                        # the CRC at the end
            h, out = hashlib.sha256(), 0
            d = zlib.decompressobj(-15) if comp else None
            left = size
            while left:
                chunk = f.read(min(left, 1 << 22))
                left -= len(chunk)
                u = d.decompress(chunk) if d else chunk
                h.update(u)
                out += len(u)
            if d:
                u = d.flush()
                h.update(u)
                out += len(u)
            blocks.append({"offset": q, "compressed": comp, "stored": size, "size": out, "sha256": h.hexdigest()})
            q += 4 + size
    return header, blocks


def package_plan(exe: Path, x: Path, files: dict[str, list]) -> dict:
    header, blocks = nsis_layout(exe)
    by = {}
    for b in blocks:
        by.setdefault((b["sha256"], b["size"]), b)
    plan = {"format": "nsis", "header": [header["offset"], header["stored"], header["size"]], "blocks": {}, "docs": {}}
    for name, (sha, size) in files.items():
        b = by.get((sha, size))
        if b is None:
            sys.exit(f"{exe.name}: no data block holds {name}")
        plan["blocks"][name] = [b["offset"], int(b["compressed"]), b["stored"]]
    for name in LICENCE_DOCS:
        p = x / name
        if p.is_file():
            sha, size = sha256(p), p.stat().st_size
            b = by.get((sha, size))
            if b is None:
                sys.exit(f"{exe.name}: no data block holds {name}")
            plan["docs"][name] = [sha, size, b["offset"], int(b["compressed"]), b["stored"]]
    hdr = header["data"]
    if hdr.count(b"{\\rtf") != 1:
        sys.exit(f"{exe.name}: expected exactly one licence document in the header")
    start = hdr.find(b"{\\rtf")
    end = hdr.find(b"\x00", start)
    plan["licence"] = {"id": LICENCE_ID, "title": LICENCE_TITLE, "start": start, "end": end,
                       "sha256": hashlib.sha256(hdr[start:end]).hexdigest()}
    return plan


def installed_files(x: Path) -> dict[str, Path]:
    """Installed name (relative to the install folder, '/'-separated) -> file in the unpacked
    installer. Only libraries and models: what the runtime loads."""
    nvi = x / "nv" / "AudioFXSDK.nvi"
    out: dict[str, Path] = {}
    if nvi.is_file():
        for target, source in re.findall(r'<copyFile target="\$\{\{InstallLocation\}\}\\([^"]+)" source="([^"]+)"',
                                         nvi.read_text(encoding="utf-8")):
            out[target.replace("\\", "/")] = x / "nv" / source.replace("\\", "/")
    else:
        for p in x.iterdir():
            if p.is_file() and p.suffix.lower() == ".dll":
                out[p.name] = p
        for p in (x / "models").iterdir():
            out[f"models/{p.name}"] = p
    return {k: v for k, v in out.items() if k.lower().endswith(".dll") or k.startswith("models/")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    a = ap.parse_args()
    d = Path(a.dir)
    data: dict = {"_note": "SHA-256 and size of the files NVIDIA's pinned runtime installers install "
                           "(scripts/nvidia_manifest.py). Hashes only; no NVIDIA file is in this repository.",
                  "runtimes": {}}
    for name, (kind, version, build, main_dll) in RUNTIMES.items():
        exe = d / name
        url, size, digest = pins.INSTALLERS[name]
        if exe.stat().st_size != size or sha256(exe) != digest:
            sys.exit(f"{name} is not the pinned installer")
        files = installed_files(d / f"{name}.x")
        if main_dll not in files:
            sys.exit(f"{name}: {main_dll} not found in the unpacked installer")
        entry = {
            "version": version, "build": build, "main": main_dll,
            "installer": {"name": name, "url": url, "size": size, "sha256": digest},
            "files": {k: [sha256(p), p.stat().st_size] for k, p in sorted(files.items())},
        }
        if not (d / f"{name}.x" / "nv").is_dir():            # NSIS (Video Effects, AR): unpackable
            entry["package"] = package_plan(exe, d / f"{name}.x", entry["files"])
        data["runtimes"].setdefault(kind, []).append(entry)
        print(f"{kind} {version} {build}: {len(files)} files" + (", package plan" if "package" in entry else ""))
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
