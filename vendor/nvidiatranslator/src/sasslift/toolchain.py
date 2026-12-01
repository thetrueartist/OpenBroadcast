"""Public NVIDIA tools used to produce test material for the lifter, and the metadata reader.

Everything here uses public CUDA components downloaded from NVIDIA's own "redist" index at
pinned versions and verified by SHA-256, under NVIDIA's CUDA EULA. That licence does not list
nvdisasm among the files that may be redistributed, so it is fetched where it is used, never
shipped with this package:

  * nvrtc     .cu  -> PTX   (compiles OUR OWN kernels; also gives NVIDIA's reference PTX)
  * ptxas     PTX  -> cubin (produces the SASS we lift)
  * nvdisasm  cubin -> SASS text
  * cuobjdump (optional) for cross-checking ELF contents

The lifter itself needs none of them at run time: it consumes SASS text and a parameter layout.
They exist so the project can generate self-authored test kernels and validate against NVIDIA's
own PTX for the same source, which is the only available ground truth for SASS semantics.

    python -m sasslift.toolchain --cache <dir>        # fetch and verify
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
# Pinned components: (archive path, sha256, directory name once extracted)
COMPONENTS = {
    "nvcc": ("cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.6.85-archive.tar.xz",
             "840deff234d9bef20d6856439c49881cb4f29423b214f9ecd2fa59b7ac323817",
             "cuda_nvcc-linux-x86_64-12.6.85-archive"),
    "nvrtc": ("cuda_nvrtc/linux-x86_64/cuda_nvrtc-linux-x86_64-12.6.85-archive.tar.xz",
              "a4289ba86f0deeccf4e1d94c58559eae4c8184fcb6eaade8fcab45584e6cf402",
              "cuda_nvrtc-linux-x86_64-12.6.85-archive"),
    # cudart is fetched for its headers only (cuda_fp16.h and friends), which nvrtc needs on
    # the include path to compile half-precision kernels.
    "cudart": ("cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.6.77-archive.tar.xz",
               "f74689258a60fd9c5bdfa7679458527a55e22442691ba678dcfaeffbf4391ef9",
               "cuda_cudart-linux-x86_64-12.6.77-archive"),
    "nvdisasm": ("cuda_nvdisasm/linux-x86_64/cuda_nvdisasm-linux-x86_64-12.6.77-archive.tar.xz",
                 "aeae4d2bdeaaa0b9149f1c6f486d40b248e8f4f5f1fccba42de5ab69337f7252",
                 "cuda_nvdisasm-linux-x86_64-12.6.77-archive"),
}
DEFAULT_ARCH = "sm_86"

#: The one NVIDIA tool translation needs at run time, per platform. Same version on both, so a
#: module disassembles to the same text, and so lifts to the same PTX, on Linux and Windows.
NVDISASM_BY_PLATFORM = {
    "linux": COMPONENTS["nvdisasm"],
    "win32": ("cuda_nvdisasm/windows-x86_64/cuda_nvdisasm-windows-x86_64-12.6.77-archive.zip",
              "f3e52fc4cb3bab0e097c7f5d1ee19ff90bf40f3304aef02281dfde989b5d008c",
              "cuda_nvdisasm-windows-x86_64-12.6.77-archive"),
}


def default_cache() -> Path:
    env = os.environ.get("SASSLIFT_CACHE")
    if env:
        return Path(env)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "sasslift"


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(cache: Path | None = None, quiet: bool = False) -> Path:
    """Download and verify the pinned components; returns the cache directory."""
    cache = Path(cache) if cache else default_cache()
    cache.mkdir(parents=True, exist_ok=True)
    for name, (rel, digest, outdir) in COMPONENTS.items():
        if (cache / outdir).is_dir():
            continue
        archive = cache / Path(rel).name
        if not archive.exists() or _sha256(archive) != digest:
            if not quiet:
                print(f"  downloading {name}", flush=True)
            tmp = archive.with_suffix(archive.suffix + ".part")
            with urllib.request.urlopen(REDIST + rel, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(archive)
        got = _sha256(archive)
        if got != digest:
            raise SystemExit(f"{name}: sha256 mismatch\n  expected {digest}\n  got      {got}")
        with tarfile.open(archive) as t:
            t.extractall(cache, filter="data")
    return cache


def fetch_nvdisasm(cache: Path | None = None, download: bool = True, quiet: bool = True) -> Path:
    """Path to the pinned nvdisasm for this platform, downloading and verifying it if needed.

    SASSLIFT_NVDISASM overrides the location (for an nvdisasm from an installed CUDA toolkit).
    """
    env = os.environ.get("SASSLIFT_NVDISASM")
    if env:
        return Path(env)
    plat = "win32" if sys.platform.startswith("win") else "linux"
    rel, digest, outdir = NVDISASM_BY_PLATFORM[plat]
    cache = Path(cache) if cache else default_cache()
    exe = cache / outdir / "bin" / ("nvdisasm.exe" if plat == "win32" else "nvdisasm")
    if exe.exists():
        return exe
    if not download:
        raise FileNotFoundError(f"nvdisasm not found at {exe}")
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / Path(rel).name
    if not archive.exists() or _sha256(archive) != digest:
        if not quiet:
            print("  downloading nvdisasm", flush=True)
        tmp = archive.with_suffix(archive.suffix + ".part")
        with urllib.request.urlopen(REDIST + rel, timeout=300) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        tmp.replace(archive)
    got = _sha256(archive)
    if got != digest:
        raise RuntimeError(f"nvdisasm: sha256 mismatch\n  expected {digest}\n  got      {got}")
    if archive.suffix == ".zip":
        import zipfile
        with zipfile.ZipFile(archive) as z:
            z.extractall(cache)
    else:
        with tarfile.open(archive) as t:
            t.extractall(cache, filter="data")
    return exe


#: Limits for one nvdisasm run over an untrusted image. A corrupted 5 KB cubin was seen to make
#: nvdisasm 12.6 allocate over 13 GB; real modules need a small fraction of these.
NVDISASM_TIMEOUT_S = float(os.environ.get("SASSLIFT_NVDISASM_TIMEOUT", "300"))
NVDISASM_MAX_MEMORY = int(os.environ.get("SASSLIFT_NVDISASM_MAX_MB", "4096")) << 20
NVDISASM_MAX_OUTPUT = int(os.environ.get("SASSLIFT_NVDISASM_MAX_OUTPUT_MB", "1024")) << 20


class ToolLimitExceeded(RuntimeError):
    """A tool run over untrusted input exceeded its time, memory or output limit."""


def _windows_memory_job(max_memory: int):
    """A Windows job object that kills a process exceeding `max_memory` bytes of committed memory,
    and every process in it when the handle is closed. None if the job cannot be created."""
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32.CreateJobObjectW.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = Extended()
    # JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    info.BasicLimitInformation.LimitFlags = 0x100 | 0x2000
    info.ProcessMemoryLimit = max_memory
    # 9 = JobObjectExtendedLimitInformation
    if not k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)):
        k32.CloseHandle(wintypes.HANDLE(job))
        return None
    return k32, job


def run_limited(cmd: list[str], timeout: float, max_memory: int, max_output: int) -> tuple[int, str, str]:
    """Run a tool over untrusted input with bounded time, memory and output; (exit code, stdout,
    stderr). Raises ToolLimitExceeded when a limit is hit. Output goes through temporary files,
    so a tool printing without end cannot exhaust this process's memory either."""
    import tempfile
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        kw: dict = {"stdout": out, "stderr": err, "stdin": subprocess.DEVNULL}
        job = None
        if sys.platform.startswith("win"):
            job = _windows_memory_job(max_memory)
        else:
            def _limit():
                import resource
                resource.setrlimit(resource.RLIMIT_AS, (max_memory, max_memory))
            kw["preexec_fn"] = _limit
        p = subprocess.Popen(cmd, **kw)
        try:
            if job:
                from ctypes import wintypes
                job[0].AssignProcessToJobObject(wintypes.HANDLE(job[1]), wintypes.HANDLE(int(p._handle)))
            try:
                code = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                raise ToolLimitExceeded(f"{Path(cmd[0]).name} took longer than {timeout:.0f} s") from None
        finally:
            if job:
                from ctypes import wintypes
                job[0].CloseHandle(wintypes.HANDLE(job[1]))
        for f in (out, err):
            if f.seek(0, 2) > max_output:
                raise ToolLimitExceeded(f"{Path(cmd[0]).name} printed more than {max_output >> 20} MB")
            f.seek(0)
        text_out = out.read().decode("utf-8", "replace")
        text_err = err.read().decode("utf-8", "replace")
    if code != 0 and not text_err.strip() and (code < 0 or code >= 0xC0000000):
        # killed by a signal, or a Windows exception status, without a message: almost always the limit
        raise ToolLimitExceeded(f"{Path(cmd[0]).name} stopped (exit {code}), probably at its "
                                f"{max_memory >> 20} MB memory limit")
    return code, text_out, text_err


def disassemble_with(nvdisasm: Path, cubin: bytes, extra: list[str] | None = None) -> str:
    """`nvdisasm -c` over an in-memory cubin, within the NVDISASM_* limits. The temporary copy is
    deleted on return."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        c = Path(d) / "k.cubin"
        c.write_bytes(cubin)
        code, out, err = run_limited([str(nvdisasm), "-c", *(extra or []), str(c)],
                                     NVDISASM_TIMEOUT_S, NVDISASM_MAX_MEMORY, NVDISASM_MAX_OUTPUT)
        if code != 0:
            raise RuntimeError(f"nvdisasm failed:\n{err}")
        return out


class Toolchain:
    """Locates the pinned tools; fetches them on first use unless `fetch_missing` is False."""

    def __init__(self, cache: Path | None = None, fetch_missing: bool = True, quiet: bool = True):
        self.cache = Path(cache) if cache else default_cache()
        if fetch_missing:
            fetch(self.cache, quiet=quiet)
        self.nvrtc_lib = self.cache / COMPONENTS["nvrtc"][2] / "lib"
        self.ptxas = self.cache / COMPONENTS["nvcc"][2] / "bin" / "ptxas"
        self.nvdisasm = self.cache / COMPONENTS["nvdisasm"][2] / "bin" / "nvdisasm"
        self.include = self.cache / COMPONENTS["cudart"][2] / "include"
        # cudart's mma.h includes crt/mma.h, which ships with nvcc
        self.nvcc_include = self.cache / COMPONENTS["nvcc"][2] / "include"
        self._nvrtc = None

    def available(self) -> bool:
        return self.ptxas.exists() and self.nvdisasm.exists() and (self.nvrtc_lib / "libnvrtc.so").exists()

    # -- .cu -> PTX -------------------------------------------------------------------------
    def _load_nvrtc(self):
        if self._nvrtc is None:
            # libnvrtc dlopens libnvrtc-builtins by soname at compile time. Setting LD_LIBRARY_PATH
            # now is too late (the loader's search path is fixed at process start), so load the
            # builtins into the global namespace first and dlopen then finds it already resident.
            for cand in sorted(self.nvrtc_lib.glob("libnvrtc-builtins.so.*")):
                try:
                    ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                    break
                except OSError:
                    continue
            self._nvrtc = ctypes.CDLL(str(self.nvrtc_lib / "libnvrtc.so"), mode=ctypes.RTLD_GLOBAL)
        return self._nvrtc

    def compile_cu(self, source: str, arch: str = DEFAULT_ARCH, extra: list[str] | None = None) -> str:
        """Compile CUDA C++ to PTX with nvrtc. `arch` is an sm_* name (mapped to compute_*)."""
        n = self._load_nvrtc()
        prog = ctypes.c_void_p()
        rc = n.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"k.cu", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
        opts = [f"--gpu-architecture=compute_{arch.removeprefix('sm_')}".encode()]
        for inc in (self.include, self.nvcc_include):
            if inc.is_dir():
                opts.append(f"--include-path={inc}".encode())
        opts += [o.encode() for o in (extra or [])]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        rc = n.nvrtcCompileProgram(prog, len(opts), arr)
        size = ctypes.c_size_t()
        n.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        n.nvrtcGetProgramLog(prog, log)
        if rc != 0:
            raise RuntimeError(f"nvrtc compile failed:\n{log.value.decode(errors='replace')}")
        n.nvrtcGetPTXSize(prog, ctypes.byref(size))
        buf = ctypes.create_string_buffer(size.value)
        n.nvrtcGetPTX(prog, buf)
        return buf.value.decode()

    # -- PTX -> cubin -> SASS ---------------------------------------------------------------
    def assemble(self, ptx: str, arch: str = DEFAULT_ARCH, opt: str | list[str] | None = None) -> bytes:
        """ptxas one module. `opt` is one option or a list (e.g. ["-c", "--fmad=false"] for
        relocatable code without contraction)."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p, c = Path(d) / "k.ptx", Path(d) / "k.cubin"
            p.write_text(ptx)
            cmd = [str(self.ptxas), f"-arch={arch}", "-o", str(c), str(p)]
            if opt:
                cmd += [opt] if isinstance(opt, str) else list(opt)
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"ptxas failed:\n{r.stderr}")
            return c.read_bytes()

    def disassemble(self, cubin: bytes) -> str:
        return disassemble_with(self.nvdisasm, cubin)

    def cu_to_sass(self, source: str, arch: str = DEFAULT_ARCH) -> tuple[str, str, bytes]:
        """Returns (nvidia_ptx, sass_text, cubin) for one CUDA source."""
        ptx = self.compile_cu(source, arch)
        cubin = self.assemble(ptx, arch)
        return ptx, self.disassemble(cubin), cubin


# -- kernel parameter layout, read from the cubin's own .nv.info ----------------------------

EIFMT_NVAL, EIFMT_BVAL, EIFMT_HVAL, EIFMT_SVAL = 1, 2, 3, 4
EIATTR_PARAM_CBANK = 0x0A
EIATTR_CBANK_PARAM_SIZE = 0x19
EIATTR_KPARAM_INFO = 0x17
#: Size in bytes of a kernel's per-thread local memory frame (`__local_depot<n>` in NVIDIA's
#: PTX). It is stored in the cubin's global .nv.info, not the per-kernel section, as an 8-byte
#: payload of (symbol table index, frame size); the index is resolved against .symtab.
EIATTR_FRAME_SIZE = 0x11


@dataclass
class Param:
    ordinal: int
    offset: int  # byte offset within the parameter block
    size: int


@dataclass
class ParamLayout:
    """Where a kernel's parameters live in constant bank 0."""
    cbank_base: int = 0  # byte offset in c[0x0][] where the parameter block starts
    total_size: int = 0
    params: list[Param] = field(default_factory=list)
    #: the kernel's compiler constants (`.nv.constant2.<kernel>`, read as c[0x2][...]), and
    #: whether the cubin relocates them, in which case their values are only known after linking
    bank2: bytes = b""
    bank2_relocated: bool = False
    #: the module's __constant__/__device__ variables and bank-4 relocations (module_data)
    module: "ModuleData | None" = None

    def sorted_params(self) -> list[Param]:
        return sorted(self.params, key=lambda p: p.ordinal)


def section_sizes(elf: bytes) -> dict[str, int]:
    """Declared size of every section, including SHT_NOBITS ones such as `.nv.shared.<kernel>`,
    whose size is the shared-memory allocation but which hold no file content."""
    shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)

    def sh(i):
        return struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize)

    stroff = sh(shstrndx)[4]
    out = {}
    for i in range(shnum):
        name_off = sh(i)[0]
        size = sh(i)[5]
        end = elf.index(b"\0", stroff + name_off)
        out[elf[stroff + name_off:end].decode(errors="replace")] = size
    return out


def shared_size(elf: bytes, kernel: str) -> int:
    """Statically allocated shared memory for one kernel, in bytes."""
    return section_sizes(elf).get(f".nv.shared.{kernel}", 0)


def symbol_names(elf: bytes) -> dict[int, str]:
    """Symbol table index -> name, for resolving the function index in .nv.info payloads."""
    secs = _sections(elf)
    symtab, strtab = secs.get(".symtab", b""), secs.get(".strtab", b"")
    out: dict[int, str] = {}
    for idx in range(len(symtab) // 24):          # Elf64_Sym is 24 bytes
        (name_off,) = struct.unpack_from("<I", symtab, idx * 24)
        if not name_off or name_off >= len(strtab):
            continue
        end = strtab.index(b"\0", name_off)
        out[idx] = strtab[name_off:end].decode(errors="replace")
    return out


@dataclass
class DataSymbol:
    """A variable defined in the module: a __constant__ (bank 3) or __device__ global."""
    name: str
    section: str          # .nv.constant3, .nv.global.init or .nv.global
    offset: int           # within that section (for bank 3, the c[0x3] offset)
    size: int
    align: int
    data: bytes | None    # initial bytes; None for zero-initialised (.nv.global, NOBITS)


@dataclass
class ModuleData:
    """Module-level data a kernel can reach: bank 3 (__constant__ variables) and the relocated
    addresses in bank 4 (c[0x4][off] holds the address of a __device__ variable plus addend)."""
    symbols: dict = field(default_factory=dict)       # name -> DataSymbol
    bank4: dict = field(default_factory=dict)         # offset -> (symbol name, addend)
    bank4_unsupported: list = field(default_factory=list)   # relocations of other kinds

    def bank3_symbol(self, offset: int):
        return next((d for d in self.symbols.values() if d.section == ".nv.constant3"
                     and d.offset <= offset < d.offset + max(d.size, 1)), None)


#: CUDA ELF relocation type of a 64-bit absolute address (what c[0x4] slots hold)
R_CUDA_64 = 2


def module_data(elf: bytes) -> ModuleData:
    """__constant__ and __device__ variables, and the bank-4 address relocations, of a cubin."""
    shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)

    def sh(i):
        return struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize)
    stroff = sh(shstrndx)[4]
    names, headers = [], []
    for i in range(shnum):
        h = sh(i)
        names.append(elf[stroff + h[0]:elf.index(b"\0", stroff + h[0])].decode(errors="replace"))
        headers.append(h)
    secs = _sections(elf)
    symtab, strtab = secs.get(".symtab", b""), secs.get(".strtab", b"")
    out = ModuleData()
    syms = []
    for idx in range(len(symtab) // 24):
        name_off, info, _other, shndx, value, size = struct.unpack_from("<IBBHQQ", symtab, idx * 24)
        name = strtab[name_off:strtab.index(b"\0", name_off)].decode(errors="replace") if name_off else ""
        syms.append((name, info & 0xF, shndx, value, size))
        if (info & 0xF) != 1 or not (0 < shndx < shnum):      # STT_OBJECT in a real section
            continue
        sec = names[shndx]
        if sec not in (".nv.constant3", ".nv.global.init", ".nv.global"):
            continue
        h = headers[shndx]
        nobits = h[1] == 8
        data = None if nobits else elf[h[4] + value:h[4] + value + size]
        out.symbols[name] = DataSymbol(name, sec, value, size, max(int(h[8]), 1), data)
    for rel_name, rela in ((".rel.nv.constant4", False), (".rela.nv.constant4", True)):
        blob = secs.get(rel_name, b"")
        step = 24 if rela else 16
        for k in range(0, len(blob) - step + 1, step):
            r_offset, r_info = struct.unpack_from("<QQ", blob, k)
            addend = struct.unpack_from("<q", blob, k + 16)[0] if rela else 0
            sym, rtype = r_info >> 32, r_info & 0xFFFFFFFF
            name = syms[sym][0] if sym < len(syms) else ""
            if rtype == R_CUDA_64 and name in out.symbols:
                out.bank4[r_offset] = (name, addend)
            else:
                out.bank4_unsupported.append((r_offset, rtype, name))
    return out


def frame_sizes(elf: bytes) -> dict[str, int]:
    """Per-thread local memory frame size for each kernel, in bytes.

    This is the size of the array NVIDIA's own PTX declares as `__local_depot<n>`: the space a
    kernel's spills and address-taken locals live in, which SASS reaches with LDL and STL
    relative to R1. Zero, or absent, means the kernel uses no local memory.
    """
    blob = _sections(elf).get(".nv.info", b"")
    names = symbol_names(elf)
    out: dict[str, int] = {}
    i = 0
    while i + 2 <= len(blob):
        if blob[i] == 0:
            i += 1
            continue
        fmt, attr = blob[i], blob[i + 1]
        i += 2
        if fmt == EIFMT_NVAL:
            continue
        if fmt == EIFMT_BVAL:
            i += 1
            continue
        if fmt == EIFMT_HVAL:
            i += 2
            continue
        if fmt == EIFMT_SVAL:
            (length,) = struct.unpack_from("<H", blob, i)
            i += 2
            payload = blob[i:i + length]
            i += length
            if attr == EIATTR_FRAME_SIZE and len(payload) >= 8:
                sym, size = struct.unpack_from("<II", payload, 0)
                name = names.get(sym)
                if name:
                    out[name] = size
            continue
        break
    return out


def frame_size(elf: bytes, kernel: str) -> int:
    """Per-thread local memory frame size for one kernel, in bytes (0 if it uses none)."""
    return frame_sizes(elf).get(kernel, 0)


def _sections(elf: bytes) -> dict[str, bytes]:
    if elf[:4] != b"\x7fELF" or elf[4] != 2:
        raise ValueError("not a 64-bit ELF")
    shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)

    def sh(i):
        return struct.unpack_from("<IIQQQQIIQQ", elf, shoff + i * shentsize)

    stroff = sh(shstrndx)[4]
    out = {}
    for i in range(shnum):
        name_off, _type, _flags, _addr, off, size = sh(i)[:6]
        end = elf.index(b"\0", stroff + name_off)
        name = elf[stroff + name_off:end].decode(errors="replace")
        out[name] = elf[off:off + size] if _type != 8 else b""
    return out


def parse_nv_info(blob: bytes) -> ParamLayout:
    """Walk the EIATTR TLV stream of one .nv.info.<kernel> section."""
    layout = ParamLayout()
    i = 0
    while i + 2 <= len(blob):
        if blob[i] == 0:  # entries are padded to a 4-byte boundary with zero bytes
            i += 1
            continue
        fmt, attr = blob[i], blob[i + 1]
        i += 2
        if fmt == EIFMT_NVAL:
            continue
        if fmt == EIFMT_BVAL:
            i += 1
            continue
        if fmt == EIFMT_HVAL:
            value = struct.unpack_from("<H", blob, i)[0]
            i += 2
            if attr == EIATTR_CBANK_PARAM_SIZE:
                layout.total_size = value
            continue
        if fmt == EIFMT_SVAL:
            (length,) = struct.unpack_from("<H", blob, i)
            i += 2
            payload = blob[i:i + length]
            i += length
            if attr == EIATTR_PARAM_CBANK and len(payload) >= 8:
                # u32 section index, u16 base offset, u16 size
                layout.cbank_base = struct.unpack_from("<H", payload, 4)[0]
            elif attr == EIATTR_KPARAM_INFO and len(payload) >= 12:
                # u32 index, u16 ordinal, u16 offset, u32 (logAlign<<16 | space<<12 | size<<2 ...)
                _index, ordinal, offset, packed = struct.unpack_from("<IHHI", payload, 0)
                size = (packed >> 18) & 0x3FFF
                layout.params.append(Param(ordinal, offset, size))
            continue
        break  # unknown format: stop rather than guess
    return layout


def kernel_params(cubin: bytes) -> dict[str, ParamLayout]:
    """Parameter layout for every kernel in a cubin, from its own metadata."""
    out = {}
    sections = _sections(cubin)
    shared_module = module_data(cubin) if cubin[:4] == b"\x7fELF" else None
    for name, blob in sections.items():
        if name.startswith(".nv.info.") and blob:
            kernel = name[len(".nv.info."):]
            out[kernel] = parse_nv_info(blob)
            out[kernel].bank2 = sections.get(f".nv.constant2.{kernel}", b"")
            out[kernel].bank2_relocated = any(n in sections for n in (
                f".rel.nv.constant2.{kernel}", f".rela.nv.constant2.{kernel}"))
            out[kernel].module = shared_module
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="")
    a = ap.parse_args()
    cache = fetch(Path(a.cache) if a.cache else None, quiet=False)
    tc = Toolchain(cache)
    print(f"cache: {cache}")
    for n in ("ptxas", "nvdisasm"):
        exe = getattr(tc, n)
        v = subprocess.run([str(exe), "--version"], capture_output=True, text=True).stdout.strip().splitlines()
        print(f"  {n}: {v[-1] if v else exe}")
    print(f"  nvrtc: {tc.nvrtc_lib}")
    return 0 if tc.available() else 1


if __name__ == "__main__":
    sys.exit(main())
