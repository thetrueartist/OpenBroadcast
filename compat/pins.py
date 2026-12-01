"""Every third-party file the hardware test downloads, pinned by version and SHA-256.

A download that does not match its pin is deleted and the run stops; files you supply yourself
(--nvidia-files) are checked the same way. Hashes were taken from NVIDIA's own index where it
publishes one (TensorRT) and otherwise from the files as NVIDIA serves them (installers, unchanged
since January 2025), or from the source repository at the pinned commit (the AFX sample).
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

NVIDIA_SDK = "https://international.download.nvidia.com/Windows/broadcast/sdk/"

#: NVIDIA's public runtime installers: name -> (url, size, sha256)
INSTALLERS = {
    "2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe": (
        NVIDIA_SDK + "AFX/2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe", 807453240,
        "731ec874965a5ffe8e1dd1336ffbee98f2d191f241ff63e219041ed9e4d76d7a"),
    "2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ada.exe": (
        NVIDIA_SDK + "AFX/2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ada.exe", 706540584,
        "7121f7c494318804812c61f60d93bac2f7bf723c616359b37a6d6f25ab752002"),
    "nvidia_video_effects_sdk_installer_v0.7.6_ampere.exe": (
        NVIDIA_SDK + "VFX/nvidia_video_effects_sdk_installer_v0.7.6_ampere.exe", 775486112,
        "93bdf4ffec7c393037936349678d1864897fef45d7ba2ab81d4b1563e1328512"),
    "nvidia_ar_sdk_installer_v0.8.7_ampere.exe": (
        NVIDIA_SDK + "AR/nvidia_ar_sdk_installer_v0.8.7_ampere.exe", 1344314200,
        "2d237da124116a7f4d7b9ed95623a26eaafb6a99b692a6e4c2b41e143f2fd633"),
}

#: TensorRT's libraries, only for the kernel-name index; hash as published on NVIDIA's index
TRT_WHEEL = ("tensorrt_cu12_libs-10.4.0-py2.py3-none-win_amd64.whl",
             "https://pypi.nvidia.com/tensorrt-cu12-libs/tensorrt_cu12_libs-10.4.0-py2.py3-none-win_amd64.whl",
             "c6924846ddf18b684c8b51a5e364b04c86faa4390bdb6292b5bc3c0dc89a2071")

#: NVIDIA's MIT-licensed AFX sample at a fixed commit, and the files of it the test uses. GitHub's
#: archive zips are not guaranteed byte-stable, so the files are checked, not the zip.
AFX_SAMPLE_COMMIT = "07125d7126d235091e3352e79dd50037a4af2e0a"
AFX_SAMPLE_ZIP = f"https://github.com/NVIDIA-Maxine/Maxine-AFX-SDK/archive/{AFX_SAMPLE_COMMIT}.zip"
AFX_SAMPLE_FILES = {
    "samples/effects_demo/effects_demo.exe": "7f2cb420faa822d29273474946b84ffa4455d1373d25ef165ffe029fd909ce8f",
    "samples/effects_demo/input_files/denoiser/48k/Fan_48k.wav":
        "33671c8d0c2d2170bbb91314bfe09ab7f02caf9525b302f62ccd949ed9a59ed2",
}

UA = {"User-Agent": "openbroadcast-hardware-test"}


class PinError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(path: Path, want: str, what: str = "") -> None:
    got = sha256(path)
    if got != want.lower():
        raise PinError(f"{what or path.name}: SHA-256 {got} does not match the pinned {want}")


def fetch(url: str, dest: Path, want: str, timeout: float = 300, log=print) -> Path:
    """Download url to dest unless a file with the pinned hash is already there; a mismatching
    download is deleted, so a retry starts clean."""
    if dest.exists() and dest.stat().st_size > 0:
        try:
            check(dest, want)
            return dest
        except PinError:
            log(f"  {dest.name} does not match its pin; downloading it again")
            dest.unlink()
    log(f"  downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r, \
            open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    try:
        check(tmp, want, dest.name)
    except PinError:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)
    return dest


def installer(name: str, download_dir: Path, supplied_dir: str = "", log=print) -> Path:
    """One of NVIDIA's installers: from supplied_dir if given (checked against its pin), else
    downloaded from NVIDIA."""
    url, _size, want = INSTALLERS[name]
    dest = download_dir / name
    if supplied_dir:
        src = Path(supplied_dir) / name
        if not src.is_file():
            raise PinError(f"{name} is not in {supplied_dir}")
        check(src, want, f"{src} (supplied)")
        log(f"  using supplied {name}")
        return src
    return fetch(url, dest, want, timeout=600, log=log)


def extracted(folder: Path, sentinel: str, installer_path: Path, name: str, unpack) -> Path:
    """`folder` unpacked from the pinned installer `name`. A folder left by an earlier run is reused
    only if its marker names this installer's pinned hash and `sentinel` is there; otherwise it is
    deleted and unpacked again with `unpack(folder)`."""
    want = INSTALLERS[name][2]
    marker = folder / ".openbroadcast-source"
    if (folder / sentinel).exists() and marker.is_file() and marker.read_text().split()[:1] == [want]:
        return folder
    if folder.exists():
        shutil.rmtree(folder)
    unpack(folder)
    if not (folder / sentinel).exists():
        raise PinError(f"{name} did not unpack to {folder / sentinel}")
    marker.write_text(f"{want}  {name}\n")
    return folder


def check_sample(root: Path) -> None:
    for rel, want in AFX_SAMPLE_FILES.items():
        p = root / rel
        if not p.is_file():
            raise PinError(f"the AFX sample at {root} lacks {rel}")
        check(p, want, rel)


def main() -> int:
    """List the pins (for the README and for checking them by hand)."""
    for name, (url, size, h) in INSTALLERS.items():
        print(f"{h}  {name}  ({size} bytes)  {url}")
    print(f"{TRT_WHEEL[2]}  {TRT_WHEEL[0]}  {TRT_WHEEL[1]}")
    for rel, h in AFX_SAMPLE_FILES.items():
        print(f"{h}  Maxine-AFX-SDK@{AFX_SAMPLE_COMMIT[:12]}/{rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
