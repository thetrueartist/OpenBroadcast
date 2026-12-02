"""Make openbroadcast/setup/nvidia_runtimes.json: the SHA-256 and size of every library and model
NVIDIA's pinned runtime installers put on a computer, so the setup can tell a genuine, unmodified
runtime of a known version from anything else. Maintainer tool; only hashes go into the repository.

    python scripts/nvidia_manifest.py DIR

DIR holds the pinned installers (compat/pins.py), each unpacked beside it with 7-Zip as
"<installer>.x" (7z x -o<installer>.x <installer>). Audio Effects lists its installed files in its
own manifest (nv/AudioFXSDK.nvi); the Video Effects and AR installers install the files they carry,
as they carry them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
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
        data["runtimes"].setdefault(kind, []).append({
            "version": version, "build": build, "main": main_dll,
            "installer": {"name": name, "url": url, "size": size, "sha256": digest},
            "files": {k: [sha256(p), p.stat().st_size] for k, p in sorted(files.items())},
        })
        print(f"{kind} {version} {build}: {len(files)} files")
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
