"""NVIDIA's Audio Effects, Video Effects and AR runtimes on this computer: finding them, proving they
are NVIDIA's unmodified files, and getting them installed the way NVIDIA distributes them.

Finding: the folders NVIDIA's installers use (their registry entries, the variables they set, their
default folders), folders set for OpenBroadcast, folders the compatibility test tools lay out
(`<drive>:\\maxine\\afx-ampere`, `...\\video\\vfx`, `...\\video\\ar`), an installed folder copied to
the root of a drive (`<drive>:\\NVIDIA Audio Effects SDK`) and, a few levels deep, the user's
Downloads, Desktop and Documents and any USB drive (a runtime installed on a PC with an NVIDIA GPU and
brought over: docs/nvidia-runtimes.md).

Proving: every library and model is compared with the SHA-256 of the file NVIDIA's pinned installer
installs (nvidia_runtimes.json, made by scripts/nvidia_manifest.py; hashes only). Only a runtime
that matches a pinned build file by file is used. Another build is reported (with whether Windows
confirms NVIDIA's code signature on its main library) and not used: its other libraries cannot be
checked. Results are remembered per file (size and modification time), so a runtime is hashed once.

Securing: NVIDIA's DLLs are loaded only from folders no other standard user can change
(openbroadcast.nvidia.trusted_location: Program Files, or this user's OpenBroadcast data folder). A
verified runtime anywhere else (a folder at the root of a drive, which every user may change by
default, or the user's Downloads) is copied into the data folder, file by file from the pinned list
and hashed again as it is copied, and the copy is what OpenBroadcast uses. A file planted or swapped
in the original folder therefore never reaches the worker.

Unpacking (Video Effects, AR): NVIDIA's pinned package, downloaded from NVIDIA and checked against
its SHA-256, is not run. The setup shows the licence NVIDIA's installer shows (taken from the package
and checked against its pinned SHA-256); once the user accepts it, only the runtime's libraries and
models are read out of the package (nsis.py: each at its recorded place, bounded, hashed) into this
user's data folder, a protected folder. No administrator rights, nothing outside the user's
profile, and the package is deleted once the runtime is in place. NVIDIA's Video Effects and AR
packages make no hardware check, so nothing is worked around by not running them (docs/licensing.md).

From OpenBroadcast's releases (Audio Effects, any GPU; the default): NVIDIA's public Audio Effects
runtime (1.6.1.2), every library and model byte-identical to what NVIDIA's pinned installer
installs, packaged with NVIDIA's licence and notices (scripts/runtime_package.py) and published on
OpenBroadcast's GitHub releases. The setup downloads it over HTTPS with no account and no key,
checks the package against its pinned SHA-256, shows NVIDIA's licence from it (checked against its
pinned SHA-256), and once the user accepts, takes each file out of it against NVIDIA's pinned
SHA-256 into this user's data folder, then deletes the package. Nothing in it is run or changed,
and the route does not depend on the GPU.

From NGC (Audio Effects, the fallback, offered only when OpenBroadcast's package cannot be had):
NVIDIA also distributes the Audio Effects runtime in its NGC catalog, as a ZIP and model files, with
no installer and no GPU check, to anyone with an NGC account (ngc.py: the user's own API key, sent
only to NVIDIA's API). The setup downloads NVIDIA's 1.6.1.7 package, shows the licence it carries,
and once the user accepts, takes only the runtime's libraries out of it and the models from NGC's
model files, each against its pinned SHA-256, into this user's data folder. Its libraries and
models are byte-identical to the 1.6.1.2 build's, only NVAudioEffects.dll differs
(docs/nvidia-runtimes.md).

Installing (Audio Effects on an NVIDIA GPU): NVIDIA's own installer, downloaded and checked the same
way, then started so that NVIDIA's installer shows NVIDIA's licence and installs as it always does.
OpenBroadcast never accepts NVIDIA's licence for the user, never runs an installer silently, and
never unpacks an installer to get around a check it makes: the Audio Effects installer refuses GPUs
other than NVIDIA RTX ones, so on any other GPU it is not offered.
"""
from __future__ import annotations

import ctypes
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import zipfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Optional

from ..core.paths import data_dir
from ..nvidia import resolved_trusted
from . import components, ngc, nsis
from .rtf import rtf_to_text

Progress = Callable[[str, int, int], None]

KINDS = ("afx", "vfx", "ar")
NAMES = {"afx": "Audio Effects", "vfx": "Video Effects", "ar": "AR"}
#: the variable NVIDIA's installer sets, and OpenBroadcast's own override
NVIDIA_ENV = {"afx": "NVAFX_SDK_DIR", "vfx": "NV_VIDEO_EFFECTS_PATH", "ar": "NV_AR_SDK_PATH"}
APP_ENV = {"afx": "OPENBROADCAST_NVIDIA_AFX", "vfx": "OPENBROADCAST_NVIDIA_VFX", "ar": "OPENBROADCAST_NVIDIA_AR"}
#: NVIDIA's default install folder under Program Files (from each installer's own script)
PROGRAM_FILES = {"afx": "NVIDIA Corporation/NVIDIA Audio Effects SDK",
                 "vfx": "NVIDIA Corporation/NVIDIA Video Effects",
                 "ar": "NVIDIA Corporation/NVIDIA AR SDK"}
#: registry keys the Video Effects and AR installers write (Install_Dir, and their uninstall entry)
REGISTRY = {"vfx": (r"Software\NVIDIA Corporation\NVIDIA Video Effects", "NVIDIA Video Effects"),
            "ar": (r"Software\NVIDIA Corporation\NVIDIA AR SDK", "NVIDIA AR SDK")}
#: folders the compatibility test tools (compat/setup_amd_test.py, compat/video_matrix.py) lay out
TEST_LAYOUTS = {"afx": ("maxine/afx-ampere",), "vfx": ("maxine/video/vfx",), "ar": ("maxine/video/ar",)}
#: installers that refuse to install unless the GPU is an NVIDIA RTX GPU (checked in NVIDIA's own
#: installer extension, AudioFXSDKExt.dll: "An RTX enabled GPU is needed for this SDK to install")
GPU_GATED = {"afx"}

VERIFIED, SIGNED, MODIFIED, INCOMPLETE, UNKNOWN = "verified", "signed", "modified", "incomplete", "unknown"


#: the SHA-256 of every file of NVIDIA's pinned builds, shipped with the app (openbroadcast.spec)
MANIFEST_PATH = Path(__file__).with_name("nvidia_runtimes.json")


class ManifestMissing(RuntimeError):
    """The installation lacks the list of NVIDIA's builds, so no runtime can be checked."""


@functools.lru_cache(maxsize=1)
def manifest() -> dict:
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["runtimes"]
        if not all(data.get(k) for k in KINDS):
            raise ValueError("a runtime has no builds")
        return data
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ManifestMissing(f"OpenBroadcast's list of NVIDIA's runtime builds ({MANIFEST_PATH.name}) is missing "
                              f"or damaged, so NVIDIA's runtimes cannot be checked: reinstall OpenBroadcast "
                              f"({type(e).__name__})") from e


def main_library(kind: str) -> str:
    return manifest()[kind][0]["main"]


def pinned(kind: str) -> dict:
    """The pinned build the setup installs (the Ampere build: on an AMD GPU, ZLUDA presents the GPU
    as compute capability 8.6, which is what NVIDIA's Ampere models are built for)."""
    return manifest()[kind][0]


def installer_download(kind: str) -> components.Download:
    i = pinned(kind)["installer"]
    return components.Download(i["name"], i["url"], i["sha256"], i["size"], "NVIDIA Software License Agreement")


# -- finding ---------------------------------------------------------------------------------------

def _registry_dirs(kind: str) -> list[str]:
    if sys.platform != "win32" or kind not in REGISTRY:
        return []
    import winreg
    key, uninstall = REGISTRY[kind]
    out: list[str] = []
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            for sub, value in ((key, "Install_Dir"),
                               (rf"Software\Microsoft\Windows\CurrentVersion\Uninstall\{uninstall}", "UninstallString")):
                try:
                    with winreg.OpenKey(root, sub, 0, winreg.KEY_READ | view) as k:
                        v = str(winreg.QueryValueEx(k, value)[0]).strip().strip('"')
                except OSError:
                    continue
                out.append(str(Path(v).parent) if value == "UninstallString" else v)
    return out


def _drives() -> list[Path]:
    if sys.platform != "win32":
        return [Path("/")]
    k32 = ctypes.windll.kernel32
    mask = k32.GetLogicalDrives()
    roots = [f"{chr(65 + i)}:\\" for i in range(2, 26) if mask >> i & 1]
    return [Path(r) for r in roots if k32.GetDriveTypeW(r) == 3]      # local fixed disks only


def _removable_drives() -> list[Path]:
    """USB drives and memory cards that hold media."""
    if sys.platform != "win32":
        return []
    k32 = ctypes.windll.kernel32
    mask = k32.GetLogicalDrives()
    roots = [f"{chr(65 + i)}:\\" for i in range(2, 26) if mask >> i & 1]
    old = ctypes.c_uint()
    k32.SetThreadErrorMode(0x0001, ctypes.byref(old))      # an empty card reader: no "insert a disk" box
    try:
        return [Path(r) for r in roots if k32.GetDriveTypeW(r) == 2 and os.path.isdir(r)]
    finally:
        k32.SetThreadErrorMode(old.value, None)


def _user_folders() -> list[Path]:
    home = Path.home()
    return [home / n for n in ("Downloads", "Desktop", "Documents")]


def _walk(root: Path, name: str, depth: int, budget: list[int]) -> Iterable[Path]:
    """Folders under root (at most `depth` levels) that contain `name`, visiting at most budget[0]
    folders in all; hidden, system and very large trees are skipped."""
    stack = [(root, 0)]
    while stack and budget[0] > 0:
        d, lvl = stack.pop()
        budget[0] -= 1
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        if any(e.name.lower() == name.lower() and e.is_file(follow_symlinks=False) for e in entries):
            yield d
            continue
        if lvl < depth:
            for e in entries:
                if e.is_dir(follow_symlinks=False) and not e.name.startswith((".", "$")) \
                        and e.name.lower() not in ("node_modules", "appdata", "windows", "program files",
                                                   "program files (x86)", "programdata"):
                    stack.append((Path(e.path), lvl + 1))


def _linked(p: Path, root: Optional[Path] = None) -> bool:
    """Whether p, or a folder between root and p, is a symbolic link. Read with lstat, which does not
    follow the link: a link on a USB drive or at a drive root can point at a network share, and
    following it would connect to that share as this user (and hand it the user's login hash)."""
    try:
        while True:
            if os.path.islink(p):
                return True
            if root is None or p == root or p.parent == p:
                return False
            p = p.parent
    except OSError:
        return True


def candidates(kind: str, settings: Optional[dict] = None, search_user_folders: bool = True) -> list[Path]:
    """Folders that hold this runtime's main library and a models folder, best first, each once."""
    main = main_library(kind)
    raw: list[Optional[str]] = [(settings or {}).get(f"nvidia_{kind}_dir"), os.environ.get(APP_ENV[kind]),
                                os.environ.get(NVIDIA_ENV[kind])]
    raw += _registry_dirs(kind)
    for pf in (os.environ.get("ProgramW6432"), os.environ.get("ProgramFiles")):
        if pf:
            raw.append(str(Path(pf) / PROGRAM_FILES[kind]))
    raw.append(str(data_dir() / "runtimes" / kind))
    found: list[Path] = []
    seen: set[str] = set()

    def add(p: Path, root: Optional[Path] = None) -> None:
        """root: p was found in a folder anyone may write to (a drive root, a USB drive, the user's
        own folders): a link anywhere from root to the library is not followed."""
        if root is not None and (_linked(p, root) or _linked(p / main) or _linked(p / "models")):
            return
        try:
            key = str(p.resolve()).lower()
        except OSError:
            return
        if key not in seen and (p / main).is_file() and (p / "models").is_dir():
            seen.add(key)
            found.append(p)

    for c in raw:
        if c:
            add(Path(c))
    for drive in _drives():
        for rel in (*TEST_LAYOUTS[kind], Path(PROGRAM_FILES[kind]).name):   # test layouts, a copied folder
            add(drive / rel, drive)
    if search_user_folders:
        budget = [4000]
        for root in _user_folders():
            if root.is_dir() and not _linked(root):
                for d in _walk(root, main, 4, budget):
                    add(d, root)
        budget = [600]                                     # USB drives can be slow: a shallow look
        for root in _removable_drives():
            for d in _walk(root, main, 2, budget):
                add(d, root)
    return found


# -- proving ---------------------------------------------------------------------------------------

@dataclass
class Verdict:
    kind: str
    path: str
    status: str                       # VERIFIED, SIGNED, MODIFIED, INCOMPLETE or UNKNOWN
    version: str = ""
    build: str = ""
    detail: str = ""
    missing: list[str] = field(default_factory=list)          # libraries
    missing_models: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        """Only a runtime proven file by file against a pinned build."""
        return self.status == VERIFIED

    def to_dict(self) -> dict:
        return asdict(self) | {"usable": self.usable}


def _cache_file() -> Path:
    return data_dir() / "runtimes" / "verified.json"


def _stat_key(p: Path) -> Optional[list]:
    try:
        st = p.stat()
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns]


def _load_cache() -> dict:
    try:
        return json.loads(_cache_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _hash(p: Path, known: dict, progress: Optional[Progress], cancelled: Callable[[], bool], label: str) -> str:
    """SHA-256 of p, from the cache when p's size and modification time are unchanged."""
    key = str(p)
    st = _stat_key(p)
    hit = known.get(key)
    if hit and st and hit[:2] == st:
        return hit[2]
    h = hashlib.sha256()
    size, done = (st or [0])[0], 0
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            if cancelled():
                raise components.Cancelled()
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(label, done, size)
    digest = h.hexdigest()
    if st:
        known[key] = [*st, digest]
    return digest


def _nvidia_signed(p: Path) -> tuple[bool, str]:
    """Whether Windows reports a valid Authenticode signature by NVIDIA Corporation on p."""
    if sys.platform != "win32":
        return False, "code signatures can only be checked on Windows"
    cmd = ("$s = Get-AuthenticodeSignature -LiteralPath $env:OB_SIGNED_FILE; "
           "[pscustomobject]@{Status=[string]$s.Status; Subject=[string]$s.SignerCertificate.Subject} | "
           "ConvertTo-Json -Compress")
    try:
        r = subprocess.run([components.powershell(), "-NoProfile", "-NonInteractive", "-Command", cmd],
                           capture_output=True, text=True, timeout=60, creationflags=0x08000000,
                           env={**os.environ, "OB_SIGNED_FILE": str(p)})
        d = json.loads(r.stdout or "{}")
    except Exception as e:  # noqa: BLE001
        return False, f"signature check failed: {type(e).__name__}"
    subject = str(d.get("Subject") or "")
    ok = d.get("Status") == "Valid" and "O=NVIDIA Corporation" in subject
    return ok, f"signature {d.get('Status') or 'missing'}" + (f" ({subject.split(',')[0]})" if subject else "")


def _file_version(p: Path) -> str:
    if sys.platform != "win32":
        return ""
    try:
        ver = ctypes.windll.version
        size = ver.GetFileVersionInfoSizeW(str(p), None)
        buf = ctypes.create_string_buffer(size)
        ver.GetFileVersionInfoW(str(p), 0, size, buf)
        ptr, n = ctypes.c_void_p(), ctypes.c_uint()
        ver.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(n))
        ms, ls = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32 * 4)).contents[2:4]
        return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}"
    except Exception:  # noqa: BLE001
        return ""


def verify(kind: str, folder: Path | str, progress: Optional[Progress] = None,
           cancelled: Callable[[], bool] = lambda: False) -> Verdict:
    folder = Path(folder)
    main = main_library(kind)
    if _linked(folder / main):
        return Verdict(kind, str(folder), UNKNOWN, detail=f"{main} is a link, not NVIDIA's file")
    if not (folder / main).is_file():
        return Verdict(kind, str(folder), INCOMPLETE, detail=f"{main} is not in this folder", missing=[main])
    known = _load_cache()
    label = f"checking NVIDIA {NAMES[kind]}"
    try:
        digest = _hash(folder / main, known, progress, cancelled, label)
        build = next((b for b in manifest()[kind] if b["files"][main][0] == digest), None)
        if build is None:
            signed, how = _nvidia_signed(folder / main)
            return Verdict(kind, str(folder), SIGNED if signed else UNKNOWN, version=_file_version(folder / main),
                           detail=("signed by NVIDIA, but not one of the NVIDIA builds OpenBroadcast checks "
                                   "file by file" if signed else
                                   f"not a pinned NVIDIA build and not confirmed as NVIDIA's ({how})"))
        v = Verdict(kind, str(folder), VERIFIED, version=build["version"], build=build["build"])
        for name, (sha, size) in build["files"].items():
            p = folder / name
            if _linked(p):                              # never followed: not NVIDIA's file as shipped
                v.mismatched.append(name)
                continue
            if not p.is_file():
                if name.startswith("models/"):
                    if name.endswith(".trtpkg"):
                        v.missing_models.append(name[7:])
                else:
                    v.missing.append(name)
                continue
            if p.stat().st_size != size or _hash(p, known, progress, cancelled, label) != sha:
                v.mismatched.append(name)
    finally:
        try:
            _cache_file().parent.mkdir(parents=True, exist_ok=True)
            _cache_file().write_text(json.dumps(known), encoding="utf-8")
        except OSError:
            pass
    if v.mismatched:
        v.status = MODIFIED
        v.detail = f"{len(v.mismatched)} file(s) differ from NVIDIA's {v.version} build: " + ", ".join(v.mismatched[:4])
    elif v.missing:
        v.status = INCOMPLETE
        v.detail = "missing " + ", ".join(v.missing[:4])
    else:
        v.detail = f"NVIDIA {NAMES[kind]} {v.version} ({v.build}), every file as NVIDIA ships it"
        if v.missing_models:
            v.detail += f"; {len(v.missing_models)} model(s) absent"
    return v


def best(kind: str, settings: Optional[dict] = None, progress: Optional[Progress] = None,
         cancelled: Callable[[], bool] = lambda: False, search_user_folders: bool = True) -> Optional[Verdict]:
    """The best runtime found: a verified one, else the first one found (not usable, so that the
    setup can say why), preferring an NVIDIA-signed one for that message."""
    verdicts = [verify(kind, c, progress, cancelled) for c in candidates(kind, settings, search_user_folders)]
    for status in (VERIFIED, SIGNED):
        for v in verdicts:
            if v.status == status:
                return v
    return verdicts[0] if verdicts else None


# -- securing --------------------------------------------------------------------------------------

#: NVIDIA's licence documents, copied with a runtime when present (never loaded or executed)
LICENCE_FILES = ("ThirdPartyLicenses.txt", "EULA.txt", "NVIDIA Maxine EULA.pdf",
                 "NVIDIA-Software-License-Agreement-2024.06.05.pdf",
                 "Product-Specific-Terms-for-AI-Product-2024.06.13.pdf")


LICENCE_LIMIT = 16 << 20


def private_dir(kind: str) -> Path:
    return data_dir() / "runtimes" / kind


def secure(kind: str, v: Verdict, progress: Optional[Progress] = None,
           cancelled: Callable[[], bool] = lambda: False) -> Verdict:
    """A verified runtime in a folder no other standard user can change: `v` itself when it is in
    one already, otherwise a copy in this user's data folder of exactly the files of NVIDIA's pinned
    build, each hashed again while it is copied (so nothing changed or added in the original folder
    after it was checked is ever copied). Returns the verdict for the folder to use."""
    if not v.usable:
        return v
    protected = resolved_trusted(v.path)
    if protected is not None:                       # used where it is, under its resolved name
        return v if str(protected) == v.path else replace(v, path=str(protected))
    build = next(b for b in manifest()[kind] if b["version"] == v.version and b["build"] == v.build)
    src = Path(v.path)
    present = {n: (sha, size) for n, (sha, size) in build["files"].items() if (src / n).is_file()}
    need = sum(size for _, size in present.values())
    dest = private_dir(kind)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < need + (256 << 20):
        raise IOError(f"copying NVIDIA {NAMES[kind]} into OpenBroadcast's folder needs {need / 1e9:.1f} GB free "
                      f"on that drive")
    staging = dest.with_name(dest.name + ".copying")
    if staging.exists():
        shutil.rmtree(staging)
    label = f"copying NVIDIA {NAMES[kind]} to a private folder"
    done, digests = 0, {}
    try:
        for name, (sha, size) in present.items():
            out = staging / name
            out.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with open(src / name, "rb") as fin, open(out, "wb") as fout:
                left = size                             # never more than the pinned size is copied
                while left and (chunk := fin.read(min(left, 1 << 22))):
                    if cancelled():
                        raise components.Cancelled()
                    h.update(chunk)
                    fout.write(chunk)
                    left -= len(chunk)
                    done += len(chunk)
                    if progress:
                        progress(label, done, need)
                grew = bool(fin.read(1))
            if grew or h.hexdigest() != sha or out.stat().st_size != size:
                raise IOError(f"{name} in {src} changed after it was checked; nothing was copied")
            digests[name] = sha
        for name in LICENCE_FILES:                      # documents only: small, not links
            doc = src / name
            if not _linked(doc) and doc.is_file() and doc.stat().st_size <= LICENCE_LIMIT:
                with open(doc, "rb") as fin, open(staging / name, "wb") as fout:
                    fout.write(fin.read(LICENCE_LIMIT))
        _commit(staging, dest, digests, {"version": v.version, "build": v.build, "copied_from": str(src)})
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return verify(kind, dest)


def _commit(staging: Path, dest: Path, digests: dict, source: dict) -> None:
    """Put a checked staging folder in place of dest (one rename on the same drive) and remember the
    hashes of what is in it, so it is not hashed again."""
    (staging / ".openbroadcast-source").write_text(json.dumps(source), encoding="utf-8")
    if dest.exists():
        shutil.rmtree(dest)
    os.replace(staging, dest)
    known = _load_cache()
    for name, sha in digests.items():
        st = _stat_key(dest / name)
        if st:
            known[str(dest / name)] = [*st, sha]
    try:
        _cache_file().write_text(json.dumps(known), encoding="utf-8")
    except OSError:
        pass


# -- unpacking -------------------------------------------------------------------------------------

def extractable(kind: str) -> bool:
    """Whether the pinned build's package can be unpacked instead of run (its file places are known)."""
    try:
        return "package" in pinned(kind)
    except (KeyError, StopIteration, ManifestMissing):
        return False


def package_path(kind: str) -> Path:
    return components.downloads_dir() / installer_download(kind).name


def _inside(root: Path, name: str) -> Path:
    """root/name for a name from the pinned list: relative, '/'-separated, no '..', no drive."""
    parts = name.split("/")
    if not name or name.startswith("/") or "\\" in name or ":" in name or any(p in ("", ".", "..") for p in parts):
        raise nsis.PackageError(f"refusing the file name {name!r}")
    return root.joinpath(*parts)


def licence(kind: str) -> tuple[str, str]:
    """(text, licence id) of the licence NVIDIA's installer in the downloaded package shows, checked
    against the pinned hash before it is shown. The id names the agreement (the same one may come as
    RTF in one package and as PDF in another), so it is accepted once."""
    pkg = pinned(kind)["package"]
    lic = pkg["licence"]
    with open(package_path(kind), "rb") as f:
        hdr = nsis.read_header(f, *pkg["header"])
    raw = hdr[lic["start"]:lic["end"]]
    if hashlib.sha256(raw).hexdigest() != lic["sha256"]:
        raise nsis.PackageError("the licence in the package is not the one recorded for it")
    return rtf_to_text(raw), lic.get("id") or lic["sha256"]


def extract(kind: str, progress: Optional[Progress] = None,
            cancelled: Callable[[], bool] = lambda: False) -> Verdict:
    """Unpack the pinned build's libraries, models and licence documents from NVIDIA's downloaded
    package into this user's data folder, check every file, and delete the package. The caller has
    shown NVIDIA's licence (licence()) and the user has accepted it."""
    build = pinned(kind)
    pkg = build["package"]
    exe = fetch_installer(kind, progress, cancelled)         # the exact pinned package, hashed again
    items = [(n, sha, size, *pkg["blocks"][n]) for n, (sha, size) in build["files"].items()]
    items += [(n, sha, size, off, comp, stored) for n, (sha, size, off, comp, stored) in pkg.get("docs", {}).items()]
    need = sum(i[2] for i in items)
    dest = private_dir(kind)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < need + (256 << 20):
        raise IOError(f"unpacking NVIDIA {NAMES[kind]} needs {need / 1e9:.1f} GB free on that drive")
    staging = dest.with_name(dest.name + ".unpacking")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    label = f"unpacking NVIDIA {NAMES[kind]}"
    done = 0
    digests = {}
    try:
        with open(exe, "rb") as f:
            for name, sha, size, off, comp, stored in items:
                target = _inside(staging, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                base = done
                with open(target, "wb") as out:
                    nsis.copy_block(f, off, bool(comp), stored, size, sha, out, cancelled,
                                    (lambda n, b=base, st=stored, sz=size: progress(label, b + n * sz // st, need))
                                    if progress else None)
                done += size
                if name in build["files"]:
                    digests[name] = sha
        _commit(staging, dest, digests, {"version": build["version"], "build": build["build"],
                                         "unpacked_from": exe.name, "sha256": installer_download(kind).sha256})
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    v = verify(kind, dest)
    if v.usable:
        exe.unlink(missing_ok=True)                  # the runtime is in place: the package is not kept
    return v


# -- from NGC (Audio Effects) ---------------------------------------------------------------------

def ngc_build(kind: str) -> Optional[dict]:
    """The pinned build NVIDIA distributes through NGC, if there is one."""
    try:
        return next((b for b in manifest()[kind] if "ngc" in b), None)
    except (KeyError, ManifestMissing):
        return None


def ngc_package_path(kind: str) -> Path:
    return components.downloads_dir() / ngc_build(kind)["ngc"]["package"]["name"]


def fetch_ngc_package(kind: str, key: str, progress: Optional[Progress] = None,
                      cancelled: Callable[[], bool] = lambda: False) -> Path:
    pkg = ngc_build(kind)["ngc"]["package"]
    return ngc.fetch_file(pkg["path"], key, ngc_package_path(kind), pkg["size"], pkg["sha256"],
                          f"downloading {pkg['name']}", progress, cancelled)


def _zip_member(z: zipfile.ZipFile, member: str, size: int, sha: str, out_path: Path,
                cancelled: Callable[[], bool] = lambda: False) -> None:
    """One file out of a checked package: at most `size` bytes, and exactly the pinned ones."""
    try:
        info = z.getinfo(member)
    except KeyError:
        raise nsis.PackageError(f"{member} is not in the package") from None
    if info.file_size != size:
        raise nsis.PackageError(f"{member} in the package is not the pinned file")
    h, n = hashlib.sha256(), 0
    with z.open(info) as src, open(out_path, "wb") as out:
        while chunk := src.read(min(1 << 22, size + 1 - n)):
            if cancelled():
                raise components.Cancelled()
            n += len(chunk)
            if n > size:
                raise nsis.PackageError(f"{member} unpacks to more than its pinned size")
            h.update(chunk)
            out.write(chunk)
    if n != size or h.hexdigest() != sha:
        raise nsis.PackageError(f"{member} in the package is not the pinned file")


def ngc_available(kind: str) -> bool:
    """Whether the setup can get this runtime from NGC (with the user's NGC key) on this computer."""
    return sys.platform == "win32" and ngc_build(kind) is not None


def ngc_licence(kind: str) -> tuple[bytes, str]:
    """(PDF, licence id) of the licence in the downloaded NGC package, checked before it is shown."""
    build = ngc_build(kind)
    lic, docs = build["ngc"]["licence"], build["ngc"]["docs"]
    sha, size, member = docs[lic["file"]]
    with zipfile.ZipFile(ngc_package_path(kind)) as z:
        info = z.getinfo(member)
        if info.file_size != size:
            raise nsis.PackageError("the licence in the package is not the pinned one")
        with z.open(info) as f:
            data = f.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise nsis.PackageError("the licence in the package is not the pinned one")
    return data, lic.get("id") or sha


def install_from_ngc(kind: str, key: str, progress: Optional[Progress] = None,
                     cancelled: Callable[[], bool] = lambda: False) -> Verdict:
    """After the user accepted the package's licence: the runtime's libraries from the downloaded
    package and its models from NGC, each checked, into this user's data folder; then the package
    is deleted. The key is used for NGC's model listings only."""
    build = ngc_build(kind)
    spec = build["ngc"]
    exe = fetch_ngc_package(kind, key, progress, cancelled)      # the pinned package, hashed again
    need = sum(size for _, size in build["files"].values())
    dest = private_dir(kind)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < need + (256 << 20):
        raise IOError(f"setting up NVIDIA {NAMES[kind]} needs {need / 1e9:.1f} GB free on that drive")
    staging = dest.with_name(dest.name + ".unpacking")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    digests = {}
    try:
        with zipfile.ZipFile(exe) as z:
            for name, member in spec["members"].items():
                sha, size = build["files"][name]
                target = _inside(staging, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                if progress:
                    progress(f"unpacking {name}", 0, 0)
                _zip_member(z, member, size, sha, target, cancelled)
                digests[name] = sha
            for name, (sha, size, member) in spec["docs"].items():
                _zip_member(z, member, size, sha, _inside(staging, name), cancelled)
        listings: dict[str, dict] = {}
        for name, path in spec["models"].items():
            sha, size = build["files"][name]
            files = listings.get(path) or listings.setdefault(path, ngc.model_files(path, key))
            base = name.rsplit("/", 1)[-1]
            if base not in files:
                raise ngc.NgcError(f"NGC no longer lists {base}")
            url, listed = files[base]
            if listed != sha:
                raise ngc.NgcError(f"NGC lists a different {base} than the pinned one")
            target = _inside(staging, name)
            ngc.fetch(url, target, size, sha, f"downloading {base}", progress, cancelled)
            digests[name] = sha
        _commit(staging, dest, digests, {"version": build["version"], "build": build["build"],
                                         "from": "NGC", "package": spec["package"]["name"],
                                         "sha256": spec["package"]["sha256"]})
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    v = verify(kind, dest)
    if v.usable:
        exe.unlink(missing_ok=True)                  # the runtime is in place: the package is not kept
    return v


# -- from OpenBroadcast's releases (Audio Effects) ------------------------------------------------

class HostedUnavailable(IOError):
    """OpenBroadcast's package could not be downloaded (not published, or the server not reached).
    status: the HTTP status (0 for other failures)."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


def hosted_build(kind: str) -> Optional[dict]:
    """The pinned build OpenBroadcast publishes as its own package, if there is one."""
    try:
        return next((b for b in manifest()[kind] if "hosted" in b), None)
    except (KeyError, ManifestMissing):
        return None


def hosted_available(kind: str) -> bool:
    """Whether the setup can download this runtime from OpenBroadcast's releases (Windows libraries:
    on Windows only, whatever the GPU)."""
    return sys.platform == "win32" and hosted_build(kind) is not None


def _release_url(url: str) -> str:
    """Only an HTTPS link is used (the package is checked against its pin whatever the link)."""
    u = urllib.parse.urlparse(url)
    if u.scheme != "https" or not u.hostname:
        raise HostedUnavailable(f"not an HTTPS link: {url}")
    return url


def hosted_download(kind: str) -> components.Download:
    h = hosted_build(kind)["hosted"]
    return components.Download(h["name"], _release_url(h["url"]), h["sha256"], h["size"],
                               h["licence"].get("title") or "NVIDIA Software License Agreement")


def hosted_package_path(kind: str) -> Path:
    return components.downloads_dir() / hosted_build(kind)["hosted"]["name"]


def fetch_hosted_package(kind: str, progress: Optional[Progress] = None,
                         cancelled: Callable[[], bool] = lambda: False) -> Path:
    """Download OpenBroadcast's package (resuming an interrupted download) and check its SHA-256. A
    package that cannot be had raises HostedUnavailable; one that is not the pinned file is deleted
    and raises IOError."""
    d = hosted_download(kind)
    try:
        return components.fetch(d, hosted_package_path(kind), progress, cancelled)
    except urllib.error.HTTPError as e:
        raise HostedUnavailable(f"{d.name} could not be downloaded (HTTP {e.code})", e.code) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        why = getattr(e, "reason", None) or e
        raise HostedUnavailable(f"{d.name} could not be downloaded ({why})") from None


def hosted_licence(kind: str) -> tuple[str, str]:
    """(text, licence id) of NVIDIA's licence in the downloaded package (the text NVIDIA's installer
    shows), checked against its pinned SHA-256 before it is shown."""
    h = hosted_build(kind)["hosted"]
    lic = h["licence"]
    sha, size = h["docs"][lic["file"]]
    with zipfile.ZipFile(hosted_package_path(kind)) as z:
        try:
            info = z.getinfo(lic["file"])
        except KeyError:
            raise nsis.PackageError("the licence is not in the package") from None
        if info.file_size != size:
            raise nsis.PackageError("the licence in the package is not the pinned one")
        with z.open(info) as f:
            data = f.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha or sha != lic["sha256"]:
        raise nsis.PackageError("the licence in the package is not the pinned one")
    return data.decode("utf-8-sig").replace("\r\n", "\n"), lic.get("id") or sha


def install_from_hosted(kind: str, progress: Optional[Progress] = None,
                        cancelled: Callable[[], bool] = lambda: False) -> Verdict:
    """After the user accepted NVIDIA's licence: every library and model of the pinned build, and
    NVIDIA's licence documents, out of the downloaded package into this user's data folder, each
    checked against its pinned SHA-256 and size; then the package is deleted."""
    build = hosted_build(kind)
    h = build["hosted"]
    pkg = fetch_hosted_package(kind, progress, cancelled)       # the pinned package, hashed again
    items = [(n, sha, size) for n, (sha, size) in build["files"].items()]
    items += [(n, sha, size) for n, (sha, size) in h["docs"].items() if n in LICENCE_FILES]
    need = sum(i[2] for i in items)
    dest = private_dir(kind)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < need + (256 << 20):
        raise IOError(f"setting up NVIDIA {NAMES[kind]} needs {need / 1e9:.1f} GB free on that drive")
    staging = dest.with_name(dest.name + ".unpacking")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    label = f"unpacking NVIDIA {NAMES[kind]}"
    done, digests = 0, {}
    try:
        with zipfile.ZipFile(pkg) as z:
            for name, sha, size in items:
                target = _inside(staging, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                _zip_member(z, name, size, sha, target, cancelled)
                done += size
                if progress:
                    progress(label, done, need)
                if name in build["files"]:
                    digests[name] = sha
        _commit(staging, dest, digests, {"version": build["version"], "build": build["build"],
                                         "from": "OpenBroadcast release", "package": h["name"],
                                         "url": h["url"], "sha256": h["sha256"]})
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    v = verify(kind, dest)
    if v.usable:
        pkg.unlink(missing_ok=True)                  # the runtime is in place: the package is not kept
    return v


# -- installing ------------------------------------------------------------------------------------

def installable(kind: str, gpu_vendor: str) -> tuple[bool, str]:
    """Whether NVIDIA's installer for this runtime can install on this computer, and if not, why."""
    if sys.platform != "win32":
        return False, "NVIDIA's runtime installers are for Windows"
    if kind in GPU_GATED and gpu_vendor != "nvidia":
        return False, ("NVIDIA's Audio Effects installer checks for an NVIDIA RTX GPU and stops on any other "
                       "GPU; OpenBroadcast does not work around that check")
    return True, ""


def fetch_installer(kind: str, progress: Optional[Progress] = None,
                    cancelled: Callable[[], bool] = lambda: False) -> Path:
    d = installer_download(kind)
    return components.fetch(d, components.downloads_dir() / d.name, progress, cancelled)


def run_installer(path: Path) -> int:
    """Start NVIDIA's installer as NVIDIA ships it (it shows NVIDIA's licence and asks Windows for
    permission to install) and wait for it to close. Returns its exit code."""
    if sys.platform != "win32":
        raise OSError("NVIDIA's runtime installers run on Windows only")
    from ctypes import wintypes

    class SEI(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("fMask", ctypes.c_ulong), ("hwnd", wintypes.HWND),
                    ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
                    ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE),
                    ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
                    ("dwHotKey", wintypes.DWORD), ("hIcon", wintypes.HANDLE), ("hProcess", wintypes.HANDLE)]

    sei = SEI(cbSize=ctypes.sizeof(SEI), fMask=0x40, lpVerb="open", lpFile=str(path),
              lpDirectory=str(path.parent), nShow=1)            # SEE_MASK_NOCLOSEPROCESS, SW_SHOWNORMAL
    if not ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(sei)):
        raise ctypes.WinError()
    k32 = ctypes.windll.kernel32
    k32.WaitForSingleObject(sei.hProcess, 0xFFFFFFFF)
    code = wintypes.DWORD()
    k32.GetExitCodeProcess(sei.hProcess, ctypes.byref(code))
    k32.CloseHandle(sei.hProcess)
    return code.value


def install(kind: str, gpu_vendor: str, progress: Optional[Progress] = None,
            cancelled: Callable[[], bool] = lambda: False) -> Optional[Verdict]:
    """Download NVIDIA's installer, start it, and find what it installed."""
    ok, why = installable(kind, gpu_vendor)
    if not ok:
        raise RuntimeError(why)
    exe = fetch_installer(kind, progress, cancelled)
    if progress:
        progress(f"NVIDIA's {NAMES[kind]} installer is open", 0, 0)
    run_installer(exe)
    v = best(kind, None, progress, cancelled, search_user_folders=False)
    if v is not None and v.usable:
        v = secure(kind, v, progress, cancelled)
        exe.unlink(missing_ok=True)               # keep it only if the install did not succeed
    return v


# -- nvdisasm --------------------------------------------------------------------------------------

def nvdisasm_dir() -> Path:
    return data_dir() / "tools" / "nvdisasm"


def install_nvdisasm(progress: Optional[Progress] = None, cancelled: Callable[[], bool] = lambda: False,
                     d: components.Download = components.NVDISASM_WIN) -> Path:
    """NVIDIA's nvdisasm at the version the translator is validated with: the archive NVIDIA serves
    publicly, checked against its pinned SHA-256, and only nvdisasm and its licence taken out of it."""
    dest = nvdisasm_dir()
    exe_name = "nvdisasm.exe"                       # the pinned archive is NVIDIA's Windows build
    marker = dest / ".openbroadcast-source"
    if marker.is_file() and marker.read_text().split()[:1] == [d.sha256] and (dest / "bin" / exe_name).is_file():
        return dest / "bin" / exe_name
    archive = components.fetch(d, components.downloads_dir() / d.name, progress, cancelled)
    staging = dest.with_name(dest.name + ".unpacking")
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "bin").mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if len(parts) == 2 and parts[1] == "LICENSE":
                target = staging / "LICENSE"
            elif len(parts) == 3 and parts[1:] == ["bin", "nvdisasm.exe"]:
                target = staging / "bin" / "nvdisasm.exe"
            else:
                continue
            with z.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
    if not (staging / "bin" / "nvdisasm.exe").is_file():
        shutil.rmtree(staging, ignore_errors=True)
        raise IOError(f"{d.name} did not contain bin/nvdisasm.exe")
    (staging / ".openbroadcast-source").write_text(f"{d.sha256}  {d.name}\n")
    if dest.exists():
        shutil.rmtree(dest)
    os.replace(staging, dest)
    archive.unlink(missing_ok=True)
    return dest / "bin" / "nvdisasm.exe"
