"""Find, download or build the patched ZLUDA the hardware test runs through (Windows).

In order of preference:

  1. a folder given with --zluda (must contain zluda.exe and nvcuda.dll);
  2. a zip given with --zluda-zip: the release asset, or the artifact zip downloaded from the
     "ZLUDA for Windows (patched)" workflow run (which wraps the release asset);
  3. an earlier build or download under <dir>, if its _build.txt matches this checkout's patches;
  4. the release asset `zluda-openbroadcast-win64.zip` from this project's GitHub releases,
     checked against its .sha256 file and against this checkout's patch hashes;
  5. a local build with compat/build_zluda_windows.py (needs Git LFS, Rust, CMake and the
     Visual Studio C++ tools).

A build whose _build.txt does not match this checkout was made from other patches, and is not used
unless --accept-zluda-mismatch is given.

    python compat\\zluda_fetch.py --dir C:\\maxine          # prints the folder it settled on
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_zluda_windows import build_stamp  # noqa: E402

REPO = os.environ.get("OPENBROADCAST_REPO", "thetrueartist/OpenBroadcast")
ASSET = "zluda-openbroadcast-win64.zip"
NEEDED = ("zluda.exe", "nvcuda.dll")


class ZludaError(RuntimeError):
    pass


def _complete(folder: Path) -> bool:
    return all((folder / n).is_file() for n in NEEDED)


def _stamp(folder: Path) -> str | None:
    f = folder / "_build.txt"
    return f.read_text(encoding="utf-8") if f.is_file() else None


def _unpack(archive: Path, dest: Path) -> Path:
    """Unpack a release asset (or an artifact zip that contains one) and return the folder
    holding zluda.exe."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        inner = [n for n in z.namelist() if n.endswith(ASSET)]
        if inner:   # the workflow artifact wraps the release asset
            z.extract(inner[0], dest / "_outer")
            return _unpack(dest / "_outer" / inner[0], dest / "zluda")
        z.extractall(dest)
    exe = next(dest.rglob("zluda.exe"), None)
    if exe is None or not _complete(exe.parent):
        raise ZludaError(f"{archive} does not contain zluda.exe and nvcuda.dll")
    return exe.parent


def _get(url: str, timeout: float = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "openbroadcast-amd-validation",
                                               "Accept": "application/octet-stream"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download_release(root: Path, log=print) -> Path | None:
    """The newest release that carries the asset, verified by its .sha256. None if there is none."""
    try:
        releases = json.loads(_get(f"https://api.github.com/repos/{REPO}/releases?per_page=20"))
    except OSError as e:
        log(f"   could not list releases of {REPO}: {e}")
        return None
    for rel in releases:
        assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
        if ASSET not in assets or ASSET + ".sha256" not in assets:
            continue
        tag = rel.get("tag_name", "release")
        dest = root / "zluda-prebuilt" / tag
        archive = root / "zluda-prebuilt" / f"{tag}-{ASSET}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        want = _get(assets[ASSET + ".sha256"]).decode().split()[0].lower()
        if not (archive.is_file() and hashlib.sha256(archive.read_bytes()).hexdigest() == want):
            log(f"   downloading {ASSET} from release {tag}")
            data = _get(assets[ASSET], timeout=600)
            got = hashlib.sha256(data).hexdigest()
            if got != want:
                raise ZludaError(f"{ASSET} from {tag}: SHA-256 {got} does not match the published {want}")
            archive.write_bytes(data)
        return _unpack(archive, dest)
    log(f"   no release of {REPO} carries {ASSET} yet")
    return None


def locate(root: Path, zluda: str = "", zluda_zip: str = "", allow_build: bool = True,
           allow_download: bool = True, accept_mismatch: bool = False, build_log: Path | None = None,
           log=print) -> tuple[Path, str]:
    """(folder, how) for the patched ZLUDA to use. Raises ZludaError with what to do next."""
    want = build_stamp()

    def check(folder: Path, how: str) -> tuple[Path, str]:
        if not _complete(folder):
            raise ZludaError(f"{folder} lacks zluda.exe or nvcuda.dll")
        have = _stamp(folder)
        if have == want:
            return folder, how
        why = ("has no _build.txt" if have is None else "was built from other patches than this checkout's")
        if accept_mismatch:
            log(f"   WARNING: {folder} {why}; using it because --accept-zluda-mismatch was given")
            return folder, how + " (patches not verified)"
        raise ZludaError(f"{folder} {why}. Check out the release tag it came from, rebuild, or pass "
                         f"--accept-zluda-mismatch to use it anyway")

    if zluda:
        return check(Path(zluda), "given with --zluda")
    if zluda_zip:
        return check(_unpack(Path(zluda_zip), root / "zluda-given"), f"unpacked from {zluda_zip}")
    for folder, how in ((root / "zluda-build" / "zluda", "earlier local build"),
                        *((p, f"earlier download ({p.name})")
                          for p in sorted((root / "zluda-prebuilt").glob("*/")) if p.is_dir())):
        sub = next((e.parent for e in folder.rglob("zluda.exe")), None) if folder.is_dir() else None
        if sub is not None and _complete(sub) and _stamp(sub) == want:
            return sub, how
    if allow_download:
        try:
            got = download_release(root, log)
        except (OSError, zipfile.BadZipFile) as e:
            log(f"   download failed: {e}")
            got = None
        if got is not None:
            if _stamp(got) == want:
                return got, "downloaded release build"
            log("   the newest release build was made from other patches than this checkout's")
    if not allow_build:
        raise ZludaError("no matching ZLUDA build found, and building was turned off")
    log("   building ZLUDA locally (Git LFS, Rust, CMake and the Visual Studio C++ tools needed; "
        "an hour or more)")
    cmd = [sys.executable, str(HERE / "build_zluda_windows.py"), "--dir", str(root / "zluda-build")]
    if build_log:
        build_log.parent.mkdir(parents=True, exist_ok=True)
        with open(build_log, "w", encoding="utf-8", errors="replace") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    else:
        rc = subprocess.run(cmd).returncode
    if rc != 0:
        raise ZludaError(f"the local ZLUDA build failed (exit {rc})"
                         + (f"; see {build_log}" if build_log else ""))
    return check(root / "zluda-build" / "zluda", "built locally")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="C:\\maxine" if os.name == "nt" else "./amd-validation")
    ap.add_argument("--zluda", default="")
    ap.add_argument("--zluda-zip", default="")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--accept-zluda-mismatch", action="store_true")
    a = ap.parse_args()
    try:
        folder, how = locate(Path(a.dir).resolve(), a.zluda, a.zluda_zip, not a.no_build,
                             not a.no_download, a.accept_zluda_mismatch)
    except ZludaError as e:
        print(f"ZLUDA: {e}", file=sys.stderr)
        return 1
    print(f"{folder}  ({how})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
