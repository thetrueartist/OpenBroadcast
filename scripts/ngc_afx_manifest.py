"""Add the NGC build of NVIDIA's Audio Effects runtime (1.6.1.7, Ampere) to
openbroadcast/setup/nvidia_runtimes.json: what the setup needs to fetch it from NVIDIA's NGC catalog
with the user's own NGC API key and check every file. Maintainer tool; only hashes and NGC paths go
into the repository.

    python scripts/ngc_afx_manifest.py PACKAGE.zip MODELS_DIR

PACKAGE.zip is NGC's nvidia/maxine/maxine_windows_audio_effects_sdk version 1.6.1 file; MODELS_DIR
holds the Ampere 48 kHz model files downloaded from NGC's afx_win_<effect>/1.6.1-48k-ampere model
resources (their SHA-256 is also what NGC lists for them). The libraries and models of this build
are byte-identical to the 1.6.1.2 installer build except NVAudioEffects.dll; see docs/nvidia-runtimes.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "openbroadcast" / "setup" / "nvidia_runtimes.json"
RESOURCE = "/v2/org/nvidia/team/maxine/resources/maxine_windows_audio_effects_sdk/versions/1.6.1/files/"
PACKAGE = "2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.7-GA.zip"
#: installed name -> member of the package
LIBRARIES = {
    "NVAudioEffects.dll": "bin/NVAudioEffects.dll",
    "cublas64_12.dll": "bin/external/cuda/bin/cublas64_12.dll",
    "cublasLt64_12.dll": "bin/external/cuda/bin/cublasLt64_12.dll",
    "cufft64_11.dll": "bin/external/cuda/bin/cufft64_11.dll",
    "nvrtc64_120_0.dll": "bin/external/cuda/bin/nvrtc64_120_0.dll",
    "nvinfer_10.dll": "bin/external/nvtrt/bin/nvinfer_10.dll",
    "libcrypto-3-x64.dll": "bin/external/openssl/bin/libcrypto-3-x64.dll",
}
DOCS = {"NVAIE_license.pdf": "NVAIE_license.pdf", "ThirdPartyLicenses.txt": "bin/external/ThirdPartyLicenses.txt"}
#: the models OpenBroadcast uses -> NGC model resource holding them
MODELS = {
    "models/denoiser_48k.trtpkg": "/v2/org/nvidia/team/maxine/models/afx_win_denoiser/1.6.1-48k-ampere/files",
    "models/dereverb_48k.trtpkg": "/v2/org/nvidia/team/maxine/models/afx_win_dereverb/1.6.1-48k-ampere/files",
    "models/dereverb_denoiser_48k.trtpkg":
        "/v2/org/nvidia/team/maxine/models/afx_win_dereverb_denoiser/1.6.1-48k-ampere/files",
}
#: the same agreement the Video Effects and AR packages carry (scripts/nvidia_manifest.py)
LICENCE_ID = "nvidia-sla-2024-06-05+ai-product-terms-2024-06-13"
LICENCE_TITLE = ("NVIDIA Software License Agreement (v. June 5, 2024) with the Product-Specific Terms for "
                 "NVIDIA AI Products (v. June 13, 2024)")


def sha256_stream(f) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    while chunk := f.read(1 << 22):
        h.update(chunk)
        n += len(chunk)
    return h.hexdigest(), n


def main() -> int:
    pkg, models = Path(sys.argv[1]), Path(sys.argv[2])
    with open(pkg, "rb") as f:
        pkg_sha, pkg_size = sha256_stream(f)
    z = zipfile.ZipFile(pkg)
    files, members, docs = {}, {}, {}
    for name, member in LIBRARIES.items():
        with z.open(member) as f:
            files[name] = list(sha256_stream(f))
        members[name] = member
    for name, member in DOCS.items():
        with z.open(member) as f:
            sha, size = sha256_stream(f)
        docs[name] = [sha, size, member]
    for name in MODELS:
        with open(models / Path(name).name, "rb") as f:
            files[name] = list(sha256_stream(f))
    data = json.loads(OUT.read_text(encoding="utf-8"))
    builds = [b for b in data["runtimes"]["afx"] if b.get("version") != "1.6.1.7"]
    builds.append({
        "version": "1.6.1.7", "build": "Ampere", "main": "NVAudioEffects.dll",
        "files": dict(sorted(files.items())),
        "ngc": {"package": {"name": PACKAGE, "path": RESOURCE + PACKAGE, "size": pkg_size, "sha256": pkg_sha},
                "members": members, "docs": docs, "models": MODELS,
                "licence": {"id": LICENCE_ID, "file": "NVAIE_license.pdf", "sha256": docs["NVAIE_license.pdf"][0],
                            "title": LICENCE_TITLE}},
    })
    data["runtimes"]["afx"] = builds
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"afx 1.6.1.7 (NGC): {len(files)} files, package {pkg_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
