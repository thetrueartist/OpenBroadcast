"""What the NVIDIA engine needs on this computer: detection, the permitted downloads, and the
pinned versions. No user interface here (openbroadcast/ui/setup_wizard.py shows it; NVIDIA's runtimes
are found, verified and installed by nvidia_runtimes.py).

| Component | How it gets here | Why |
|---|---|---|
| Patched ZLUDA, translator executable | in the installer | redistributable (docs/licensing.md) |
| AMD GPU driver | the user's (AMD Software: Adrenalin) | AMD's driver, not ours to ship |
| HIP runtime (AMD GPUs) | downloaded here from AMD's TheRock builds, pinned by SHA-256 | MIT family, ~3 GB, so downloaded rather than bundled |
| NVIDIA Video Effects and AR runtimes | NVIDIA's installer, downloaded from NVIDIA (pinned SHA-256) and started for the user | NVIDIA does not allow redistribution; its installer shows its licence |
| NVIDIA Audio Effects runtime | OpenBroadcast's own package of NVIDIA's unmodified public runtime, from its GitHub releases (pinned SHA-256, every file checked against NVIDIA's pinned build); NVIDIA's NGC catalog with the user's key only as an explicit fallback | NVIDIA's installer refuses GPUs other than RTX ones, and that check is not worked around |
| nvdisasm (AMD GPUs) | NVIDIA's public archive, pinned by SHA-256; only nvdisasm and its licence are kept | not redistributable |

Downloads resume after an interruption, are checked against their pinned SHA-256 before anything
is unpacked, and are unpacked with path checks: no archive tool, no environment variables and no
terminal on the user's side.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from ..core.paths import data_dir

Progress = Callable[[str, int, int], None]


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Download:
    name: str
    url: str
    sha256: str
    size: int
    licence: str


#: AMD's HIP runtime and libraries for RDNA4/RDNA3 (gfx120X), from AMD's TheRock nightly builds,
#: which ZLUDA's documentation recommends for these GPUs. MIT (TheRock), with components under MIT,
#: Apache-2.0 and NCSA; the archive carries their licences.
HIP_GFX120X = Download(
    "therock-dist-windows-gfx120X-all-7.14.0a20260612.tar.gz",
    "https://therock-nightly-tarball.s3.amazonaws.com/therock-dist-windows-gfx120X-all-7.14.0a20260612.tar.gz",
    "ee44a4d3fee17f55350ef87f0bdfbaf48590e4ec638ce423e4bcc06b670e75a8", 3168469253,
    "MIT (TheRock); components MIT, Apache-2.0, NCSA")

#: NVIDIA's disassembler from its public CUDA "redist" index, the version the translator is validated
#: with. Published by NVIDIA under the CUDA EULA, which does not allow redistributing it (so it is
#: downloaded from NVIDIA on the user's machine, never shipped) and restricts using it to translate
#: NVIDIA-compiled code for other platforms (docs/licensing.md).
NVDISASM_WIN = Download(
    "cuda_nvdisasm-windows-x86_64-12.6.77-archive.zip",
    "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvdisasm/windows-x86_64/"
    "cuda_nvdisasm-windows-x86_64-12.6.77-archive.zip",
    "f3e52fc4cb3bab0e097c7f5d1ee19ff90bf40f3304aef02281dfde989b5d008c", 50158269,
    "NVIDIA CUDA Toolkit EULA")

def downloads_dir() -> Path:
    return data_dir() / "downloads"


# -- detection --------------------------------------------------------------------------------------

@dataclass
class Gpu:
    name: str
    vendor: str
    driver: str = ""


def powershell() -> str:
    """Windows PowerShell by its full path, so that no powershell.exe in the working folder is run."""
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    return str(exe) if exe.is_file() else "powershell"


def gpus() -> list[Gpu]:
    """Display adapters with their driver versions (Windows: CIM; elsewhere: the DirectML list or
    nothing). Software adapters are left out."""
    out: list[Gpu] = []
    if sys.platform == "win32":
        try:
            r = subprocess.run([powershell(), "-NoProfile", "-Command",
                                "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | "
                                "ConvertTo-Json -Compress"], capture_output=True, text=True, timeout=30,
                               creationflags=0x08000000)
            data = json.loads(r.stdout or "[]")
            for d in data if isinstance(data, list) else [data]:
                name = str(d.get("Name") or "")
                if name and "basic" not in name.lower():
                    out.append(Gpu(name, _vendor(name), str(d.get("DriverVersion") or "")))
        except Exception:  # noqa: BLE001
            pass
    if not out:
        try:
            from ..core.inference import list_dml_adapters
            out = [Gpu(n, _vendor(n)) for n in list_dml_adapters() if "basic" not in n.lower()]
        except Exception:  # noqa: BLE001
            pass
    return out


def _vendor(name: str) -> str:
    low = name.lower()
    for vendor, marks in (("nvidia", ("nvidia", "geforce", "rtx", "quadro")),
                          ("amd", ("amd", "radeon")), ("intel", ("intel", "arc "))):
        if any(m in low for m in marks):
            return vendor
    return ""


def primary_gpu() -> Optional[Gpu]:
    """The discrete GPU effects should run on: NVIDIA or AMD before integrated graphics."""
    found = gpus()
    for vendor in ("nvidia", "amd", "intel", ""):
        for g in found:
            if g.vendor == vendor and not ("graphics" in g.name.lower() and vendor in ("amd", "intel")
                                           and len(found) > 1):
                return g
    return found[0] if found else None


def find_nvdisasm() -> Optional[Path]:
    """nvdisasm the setup installed, else one from a CUDA Toolkit installed on this computer."""
    exe = "nvdisasm.exe" if sys.platform == "win32" else "nvdisasm"
    if (data_dir() / "tools" / "nvdisasm" / "bin" / exe).is_file():
        return data_dir() / "tools" / "nvdisasm" / "bin" / exe
    cands = [os.environ.get("CUDA_PATH")]
    cands += [v for k, v in sorted(os.environ.items(), reverse=True) if k.startswith("CUDA_PATH_V")]
    for c in cands:
        if c and (Path(c) / "bin" / exe).is_file():
            return Path(c) / "bin" / exe
    w = shutil.which(exe)
    return Path(w) if w else None


@dataclass
class Report:
    """The setup's view of this computer."""
    gpu: Optional[dict]
    gpus: list[dict]
    path: str                        # "nvidia" (direct), "amd" (ZLUDA) or "unsupported"
    zluda: bool
    translator: bool
    hip: Optional[str]
    runtimes: dict                   # kind -> the first folder found (not yet verified) or None
    nvdisasm: Optional[str]
    free_gb: float
    problems: list[str] = field(default_factory=list)
    #: why NVIDIA's runtimes cannot be checked at all (the installation lacks the list of builds)
    manifest_error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


def report(settings: dict) -> Report:
    from ..nvidia import runtime_env
    from . import nvidia_runtimes
    g = primary_gpu()
    vendor = os.environ.get("OPENBROADCAST_GPU_VENDOR", "").lower() or (g.vendor if g else "")
    path = {"nvidia": "nvidia", "amd": "amd"}.get(vendor, "unsupported")
    runtimes, missing_list = {}, None
    for kind in nvidia_runtimes.KINDS:
        try:
            found = nvidia_runtimes.candidates(kind, settings, search_user_folders=False)   # quick
        except nvidia_runtimes.ManifestMissing as e:      # a broken installation: say so, do not crash
            found, missing_list = [], str(e)
        runtimes[kind] = str(found[0]) if found else None
    hip = runtime_env.hip_dir(settings)
    nvd = runtime_env.nvdisasm_path(settings) or find_nvdisasm()
    try:
        free = shutil.disk_usage(data_dir() if data_dir().exists() else Path.home()).free / 1e9
    except OSError:
        free = 0.0
    r = Report(asdict(g) if g else None, [asdict(x) for x in gpus()], path,
               (runtime_env.zluda_dir() / "zluda.exe").is_file(), runtime_env.translator_exe().is_file(),
               str(hip) if hip else None, runtimes, str(nvd) if nvd else None, round(free, 1))
    if path == "unsupported":
        r.problems.append("no NVIDIA or AMD GPU found: NVIDIA's engine cannot run; open models can")
    if path == "amd":
        if not r.zluda or not r.translator:
            r.problems.append("the compatibility layer is missing from this installation; reinstall OpenBroadcast")
        if not r.hip:
            r.problems.append("AMD's HIP runtime is not installed yet (the setup downloads it)")
    if missing_list:
        r.manifest_error = missing_list
        r.problems.append(missing_list)
    elif not any(runtimes.values()):
        r.problems.append("no NVIDIA effect runtime found")
    return r


# -- downloads --------------------------------------------------------------------------------------

def fetch(d: Download, dest: Path, progress: Optional[Progress] = None,
          cancelled: Callable[[], bool] = lambda: False) -> Path:
    """Download d to dest, resuming a partial download, and check its SHA-256. Never more than the
    pinned size is written, and a finished file that does not match is deleted. Returns dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and _sha256(dest, d, progress, cancelled) == d.sha256:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if d.size and have >= d.size:                     # finished before, not yet checked: no request
        if have == d.size and _sha256(part, d, progress, cancelled) == d.sha256:
            os.replace(part, dest)
            return dest
        part.unlink(missing_ok=True)
        have = 0
    req = urllib.request.Request(d.url, headers={"User-Agent": "openbroadcast-setup"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with _opener().open(req, timeout=120) as r:
        if have and r.status != 206:                  # the server ignored the range: start again
            have = 0
        total = d.size or (have + int(r.headers.get("Content-Length") or 0))
        with open(part, "ab" if have else "wb") as f:
            done = have
            while chunk := r.read(1 << 20):
                if cancelled():
                    raise Cancelled()
                done += len(chunk)
                if d.size and done > d.size:
                    f.close()
                    part.unlink(missing_ok=True)
                    raise IOError(f"{d.name} is larger than the pinned {d.size} bytes")
                f.write(chunk)
                if progress:
                    progress(f"downloading {d.name}", done, total)
    got = _sha256(part, d, progress, cancelled)
    if got != d.sha256:
        part.unlink(missing_ok=True)
        raise IOError(f"{d.name}: SHA-256 {got} does not match the pinned {d.sha256}")
    os.replace(part, dest)
    return dest


class _NoDowngrade(urllib.request.HTTPRedirectHandler):
    """Redirects are followed (release downloads redirect to a file server), but never from HTTPS
    to plain HTTP."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if req.full_url.lower().startswith("https:") and not newurl.lower().startswith("https:"):
            raise urllib.error.HTTPError(newurl, code, "redirect from HTTPS to a non-HTTPS link refused",
                                         headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_NoDowngrade)


def _sha256(p: Path, d: Download, progress, cancelled) -> str:
    h = hashlib.sha256()
    size, done = p.stat().st_size, 0
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            if cancelled():
                raise Cancelled()
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(f"checking {d.name}", done, size)
    return h.hexdigest()


def unpack_tar(archive: Path, dest: Path, progress: Optional[Progress] = None,
               cancelled: Callable[[], bool] = lambda: False) -> Path:
    """Unpack into a staging folder beside dest and move it into place, so an interrupted unpack
    never leaves a half-filled dest. A single top-level folder in the archive is flattened."""
    staging = dest.with_name(dest.name + ".unpacking")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    with tarfile.open(archive, "r:*") as t:
        n = 0
        for m in t:
            if cancelled():
                raise Cancelled()
            t.extract(m, staging, filter="data")
            n += 1
            if progress and n % 200 == 0:
                progress(f"unpacking {archive.name}", n, 0)
    entries = list(staging.iterdir())
    root = entries[0] if len(entries) == 1 and entries[0].is_dir() else staging
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(root), str(dest))
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    return dest


def install_hip(progress: Optional[Progress] = None, cancelled: Callable[[], bool] = lambda: False,
                d: Download = HIP_GFX120X) -> Path:
    """Download, check and unpack AMD's HIP runtime into the user's data folder."""
    if not d.sha256:
        raise RuntimeError("no pinned HIP runtime for this build")
    dest = data_dir() / "runtimes" / "hip"
    marker = dest / ".openbroadcast-source"
    if marker.is_file() and marker.read_text().split()[:1] == [d.sha256] and (dest / "bin").is_dir():
        return dest
    archive = fetch(d, downloads_dir() / d.name, progress, cancelled)
    unpack_tar(archive, dest, progress, cancelled)
    if not (dest / "bin").is_dir():
        raise IOError(f"{d.name} did not contain a bin folder")
    marker.write_text(f"{d.sha256}  {d.name}\n")
    archive.unlink(missing_ok=True)               # 3 GB the user does not need to keep
    return dest
