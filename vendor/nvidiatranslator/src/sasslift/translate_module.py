"""Translate a CUDA module image into one PTX module, for a driver that only accepts PTX.

This is the run-time entry point. A CUDA driver (ZLUDA with this project's patch, or the mock
driver) hands over the image an application passed to cuModuleLoadData and gets back PTX, or the
reason it cannot be translated. The image is handled in memory; nothing derived from it is kept
unless a cache folder is given (--cache or SASSLIFT_CACHE_DIR; see sasslift.cache).

    python -m sasslift.translate_module IMAGE [--out module.ptx] [--report report.json]
    python -m sasslift.translate_module --stdin < IMAGE > module.ptx

Driver protocol (--stdin): the image on stdin. Exit 0 and the PTX on stdout when every entry
kernel was translated; exit 10 and the PTX of the translated kernels when some were refused (a
refused kernel is then missing from the module, so looking it up fails with its name); exit 20
when nothing could be translated; exit 30 when the image is not SASS-only (it carries PTX, which
the driver should use, or is not a CUDA image at all). One line of JSON describing the result
goes to stderr in every case.

PTX text with statements ZLUDA cannot parse (`wmma`, `red`) is rewritten by ptx_rewrite.py: exit 0
and the rewritten PTX on stdout, or exit 20 when a statement has a form the rewrite does not cover.

Only sm_86 SASS is accepted: it is the architecture every validation in this project used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent

from . import lift
from . import ptx_rewrite
from . import sassir
from .toolchain import (disassemble_with, fetch_nvdisasm, frame_size, kernel_params,
                       module_data, shared_size, symbol_names)

EM_CUDA = 190
SUPPORTED_SM = {86}
EXIT_OK, EXIT_PARTIAL, EXIT_REFUSED, EXIT_NOT_SASS = 0, 10, 20, 30
FATBIN_MAGIC = 0xBA55ED50


@dataclass
class KernelReport:
    name: str
    ok: bool
    error: str = ""
    sass_instructions: int = 0
    device_specific: list[str] = field(default_factory=list)


@dataclass
class Translation:
    #: translated | partial | refused | use_ptx | unknown
    status: str
    image_kind: str = ""
    sm: int = 0
    sha256: str = ""
    reason: str = ""
    ptx: str = ""
    kernels: list[KernelReport] = field(default_factory=list)
    seconds: float = 0.0
    #: "" (no cache given), "hit", "miss", or "unavailable: <why>"
    cache: str = ""

    @property
    def exit_code(self) -> int:
        return {"translated": EXIT_OK, "partial": EXIT_PARTIAL,
                "refused": EXIT_REFUSED}.get(self.status, EXIT_NOT_SASS)

    def report(self) -> dict:
        d = asdict(self)
        d.pop("ptx")
        return d


# -- image formats ---------------------------------------------------------------------------

def _is_cuda_elf(b: bytes) -> bool:
    return len(b) >= 52 and b[:4] == b"\x7fELF" and struct.unpack_from("<H", b, 18)[0] == EM_CUDA


def elf_sm(elf: bytes) -> int:
    """The SM version a CUDA ELF targets: the low byte of e_flags (0x56 for sm_86)."""
    return struct.unpack_from("<I", elf, 48)[0] & 0xFF


def _looks_like_ptx(b: bytes) -> bool:
    # Only the text before the first NUL counts: a fatbinary holding compressed PTX keeps
    # ".version" and ".target" as literal runs, but its header has NULs within the first bytes.
    head = b[:4096].split(b"\0", 1)[0].lstrip()
    return b".version" in head and (b".target" in head or b".entry" in head)


def select_sass(image: bytes) -> tuple[str, bytes | None, str, str]:
    """Pick what to translate: (image_kind, sm_86 cubin or None, status if None, reason)."""
    if _is_cuda_elf(image):
        return "elf", image, "", ""
    if len(image) >= 16 and struct.unpack_from("<I", image, 0)[0] == FATBIN_MAGIC:
        from . import fatbin as fb
        has_ptx, sass = False, []
        for _off, entries in fb.iter_containers(image):
            for kind, arch, p, hsize, psize in entries:
                if kind == "PTX":
                    has_ptx = True
                elif kind == "SASS":
                    sass.append((arch, p, hsize, psize))
        if has_ptx:
            return "fatbin", None, "use_ptx", "the fatbinary carries PTX, which the driver should use"
        for arch, p, hsize, psize in sass:
            if arch in SUPPORTED_SM:
                try:
                    return "fatbin", fb.decode_entry(image, p, hsize, psize), "", ""
                except Exception as e:  # noqa: BLE001
                    return "fatbin", None, "refused", f"cannot decompress the sm_{arch} entry: {e}"
        archs = sorted({a for a, *_ in sass})
        return ("fatbin", None, "refused",
                f"no sm_86 SASS entry (has {['sm_%d' % a for a in archs]})")
    if _looks_like_ptx(image):
        return "ptx", None, "use_ptx", "the image is PTX, which the driver should use"
    return "unknown", None, "unknown", "not a CUDA ELF, fatbinary or PTX image"


def entry_names(elf: bytes) -> list[str]:
    """Kernel entry points: functions with their own `.nv.info.<name>` section, in file order."""
    shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", elf, 0x3A)
    strtab_off = struct.unpack_from("<Q", elf, shoff + shstrndx * shentsize + 24)[0]
    names = []
    for i in range(shnum):
        nm = struct.unpack_from("<I", elf, shoff + i * shentsize)[0]
        end = elf.index(b"\0", strtab_off + nm)
        name = elf[strtab_off + nm:end].decode()
        if name.startswith(".nv.info."):
            names.append(name[len(".nv.info."):])
    return names


# -- translation -----------------------------------------------------------------------------

_PARAM_DECL = re.compile(r"\.param \.align (\d+) \.b8 \w+\[(\d+)\]")


def param_layout_problem(ptx: str, kernel: str, layout) -> str:
    """Why the PTX entry's parameters would sit at different offsets than the cubin's, or "".

    A driver given packed arguments (cuLaunchKernel's `extra`) places them by the compiled
    module's parameter offsets, which come from these declarations under PTX's packing rules.
    They must equal the offsets the original cubin records, or every argument after the first
    difference is read from the wrong bytes.
    """
    if layout is None:
        return ""
    head = ptx.split(f".entry {kernel}(", 1)
    if len(head) != 2:
        return "entry not found in the lifted PTX"
    off, got = 0, []
    for align, size in _PARAM_DECL.findall(head[1].split(")", 1)[0]):
        align, size = int(align), int(size)
        off = (off + align - 1) // align * align
        got.append((off, size))
        off += size
    want = [(q.offset, q.size) for q in layout.sorted_params()]   # offsets within the block
    if got == want:
        return ""
    # A block that starts with a gap (TensorRT's xmma kernels put their one parameter at offset
    # 32) differs only for launches with a packed `extra` buffer; a kernelParams array, which
    # every launch recorded from NVIDIA's runtimes uses, is marshalled per parameter.
    gap = want[0][0] if want else 0
    if gap and [(o - gap, sz) for o, sz in want] == got:
        return ""
    return f"parameter layout {got} differs from the cubin's {want}"


def leading_gap(layout) -> int:
    """Bytes before a kernel's first parameter in its cubin layout (0 for ordinary kernels)."""
    params = layout.sorted_params() if layout is not None else []
    return params[0].offset if params else 0


_HEADER_PREFIXES = ("//", ".version", ".target", ".address_size")


def _body(ptx: str) -> list[str]:
    """A lifted single-kernel module without its header, ready to join with others."""
    lines = ptx.splitlines()
    i = 0
    while i < len(lines) and (not lines[i].strip() or lines[i].startswith(_HEADER_PREFIXES)):
        i += 1
    return lines[i:]


def join_modules(results: list[lift.LiftResult], arch: str = "sm_86", module=None) -> str:
    """One module from lifted kernels. Module-scope declarations (data variables, extern shared
    arrays) appear once, and every __constant__/__device__ variable of the image is declared even
    if no translated kernel uses it, since the host may look it up by name."""
    out = ["// Translated from sm_86 SASS at load time by sasslift.",
           f".version {lift.PTX_VERSION}", f".target {arch}", ".address_size 64", ""]
    seen: set[str] = set()
    for line in lift.module_data_decls(module):
        seen.add(line)
        out.append(line)
    if seen:
        out.append("")
    for r in results:
        for line in _body(r.ptx):
            if line.startswith((".visible .global", ".visible .const", ".extern .shared")):
                if line in seen:
                    continue
                seen.add(line)
            out.append(line)
        out.append("")
    return "\n".join(out)


_SECTION = re.compile(r"^\s*\.section\s+\.text\.([^,\s]+)", re.M)
_CALL_TARGET = re.compile(r"\bCALL\.[A-Z.]+\s+`\(([^)]+)\)")


def split_kernels(sass: str) -> dict[str, str]:
    """nvdisasm output split into one chunk per .text section, so that one kernel the parser
    cannot read does not prevent translating the others."""
    starts = [(m.start(), m.group(1)) for m in _SECTION.finditer(sass)]
    out = {}
    for n, (at, name) in enumerate(starts):
        end = starts[n + 1][0] if n + 1 < len(starts) else len(sass)
        out[name] = sass[at:end]
    return out


#: Largest image accepted. Module images come from the application being run and are untrusted.
MAX_IMAGE_BYTES = 1 << 30

#: Exceptions a truncated or corrupted image raises while its headers and sections are read
_MALFORMED = (struct.error, IndexError, ValueError, KeyError, UnicodeDecodeError, OverflowError)


#: what the cache key records as the target: the output's PTX version and the accepted SASS
CACHE_TARGET = f"ptx{lift.PTX_VERSION}-from-" + ",".join(f"sm_{s}" for s in sorted(SUPPORTED_SM))


def translate(image: bytes, nvdisasm: Path | None = None,
              only: set[str] | None = None, cache=None) -> Translation:
    """Translate a module image. With `only`, just those kernels: a large library module (TensorRT
    loads hundreds of kernels at once) is then disassembled and lifted only where it is used.

    `cache` (a sasslift.cache.TranslationCache, or a folder for one) keeps complete results on disk
    and answers later requests for the same image from it; see sasslift.cache for what the key
    covers. Without it nothing is kept.

    The image is untrusted: whatever it contains, the result is a Translation (a corrupted image is
    "refused" with the reason), never an exception."""
    t0 = time.perf_counter()
    digest = hashlib.sha256(image).hexdigest()
    store, key, note = _cache_lookup(cache, digest, nvdisasm, only) if cache is not None else (None, None, "")
    if store is not None and key is not None:
        hit = store.get(key)
        if hit is not None:
            tr = _from_cached(hit)
            tr.cache, tr.seconds = "hit", time.perf_counter() - t0
            return tr
    try:
        if len(image) > MAX_IMAGE_BYTES:
            tr = Translation(status="refused", reason=f"image of {len(image)} bytes exceeds the "
                             f"{MAX_IMAGE_BYTES >> 20} MB limit")
        else:
            tr = _translate(image, nvdisasm, only)
    except _MALFORMED as e:
        tr = Translation(status="refused", reason=f"malformed image: {type(e).__name__}: {e}")
    except Exception as e:  # noqa: BLE001
        tr = Translation(status="refused", reason=f"translator error: {type(e).__name__}: {e}")
    if not tr.sha256:
        tr.sha256 = digest
    tr.cache = note
    if store is not None and key is not None and tr.status in ("translated", "partial") and tr.ptx:
        report = tr.report()
        report.pop("seconds", None)
        report.pop("cache", None)
        store.put(key, tr.ptx, report)
    tr.seconds = time.perf_counter() - t0
    return tr


def _cache_lookup(cache, digest: str, nvdisasm: Path | None, only: set[str] | None):
    """(store, key, note) for a translation request; key None when the cache cannot be used."""
    from .cache import TranslationCache
    store = cache if isinstance(cache, TranslationCache) else TranslationCache(Path(cache))
    try:
        tool = nvdisasm or fetch_nvdisasm(download=False)
        return store, store.key(digest, Path(tool), CACHE_TARGET, only), "miss"
    except Exception as e:  # noqa: BLE001  (no nvdisasm yet: translate without the cache)
        return store, None, f"unavailable: {type(e).__name__}"


def _from_cached(entry: dict) -> Translation:
    r = entry["report"]
    kernels = [KernelReport(k.get("name", ""), bool(k.get("ok")), k.get("error", ""),
                            int(k.get("sass_instructions", 0)), list(k.get("device_specific", [])))
               for k in r.get("kernels", []) if isinstance(k, dict)]
    return Translation(status=r.get("status", "translated"), image_kind=r.get("image_kind", ""),
                       sm=int(r.get("sm", 0)), sha256=r.get("sha256", ""), reason=r.get("reason", ""),
                       ptx=entry["ptx"], kernels=kernels)


def _translate(image: bytes, nvdisasm: Path | None, only: set[str] | None) -> Translation:
    t0 = time.perf_counter()
    tr = Translation(status="unknown", sha256=hashlib.sha256(image).hexdigest())
    kind, elf, status, reason = select_sass(image)
    tr.image_kind = kind
    if elf is None:
        tr.status, tr.reason = status, reason
        tr.seconds = time.perf_counter() - t0
        return tr
    tr.sm = elf_sm(elf)
    if tr.sm not in SUPPORTED_SM:
        tr.status = "refused"
        tr.reason = f"sm_{tr.sm} SASS: only sm_86 has been validated"
        tr.seconds = time.perf_counter() - t0
        return tr
    entries = [n for n in entry_names(elf) if only is None or n in only]
    try:
        tool = nvdisasm or fetch_nvdisasm()
        if only is None:
            sass = disassemble_with(tool, elf) if entries else ""
        else:
            # Disassemble the requested kernels plus every function they call, which live in
            # sections of their own (TensorRT's linked activations, CUDA's warp-sync helpers).
            index = {name: i for i, name in symbol_names(elf).items()}
            wanted, sass = [n for n in entries if n in index], ""
            for _round in range(8):
                sass = disassemble_with(tool, elf, ["-fun", ",".join(str(index[n]) for n in wanted)]) \
                    if wanted else ""
                more = [t for t in _CALL_TARGET.findall(sass)
                        if t in index and t not in wanted and not t.startswith(".L")]
                if not more:
                    break
                wanted += sorted(set(more))
    except Exception as e:  # noqa: BLE001
        tr.status = "refused"
        tr.reason = f"cannot disassemble: {type(e).__name__}: {e}"
        tr.seconds = time.perf_counter() - t0
        return tr
    chunks = split_kernels(sass)
    functions: dict = {}
    for fname, fchunk in chunks.items():
        if fname in entries:
            continue
        try:
            functions[fname] = next(x for x in sassir.parse_sass(fchunk) if x.name == fname)
        except Exception:  # noqa: BLE001
            pass  # a kernel that calls it is refused with the name of the missing function
    layouts = kernel_params(elf)
    lifted = []
    for name in entries:
        chunk = chunks.get(name)
        if chunk is None:
            tr.kernels.append(KernelReport(name, False, "no code section for this entry"))
            continue
        try:
            k = next(x for x in sassir.parse_sass(chunk) if x.name == name)
        except Exception as e:  # noqa: BLE001
            tr.kernels.append(KernelReport(name, False, f"cannot parse: {e}"))
            continue
        try:
            r = lift.lift_kernel(k, layouts.get(name), f"sm_{tr.sm}", shared_size(elf, name),
                                 frame_size(elf, name), functions,
                                 {f: frame_size(elf, f) for f in functions})
        except Exception as e:  # noqa: BLE001
            tr.kernels.append(KernelReport(name, False, f"lifter error: {type(e).__name__}: {e}",
                                           len(k.instrs)))
            continue
        if r.ok:
            problem = param_layout_problem(r.ptx, name, layouts.get(name))
            if problem:
                r.error = problem
        notes = list(r.device_specific)
        if r.ok and not r.error and leading_gap(layouts.get(name)):
            notes.append(f"parameters start at offset {leading_gap(layouts.get(name))} of the block: "
                         "correct for kernelParams launches, not for a packed `extra` buffer")
        tr.kernels.append(KernelReport(name, r.ok and not r.error, r.error, len(k.instrs), notes))
        if r.ok and not r.error:
            lifted.append(r)
    if not tr.kernels:
        tr.status, tr.reason = "refused", "the cubin has no kernel entry points"
    elif not lifted:
        tr.status, tr.reason = "refused", "no kernel could be translated"
    else:
        tr.ptx = join_modules(lifted, f"sm_{tr.sm}", module_data(elf))
        tr.status = "translated" if len(lifted) == len(tr.kernels) else "partial"
    tr.seconds = time.perf_counter() - t0
    return tr


def write_stdout(text: str) -> None:
    """PTX to standard output as UTF-8 bytes with the line endings it has. Text-mode output would
    turn every newline into CRLF on Windows, so a driver hook would receive different bytes there
    than everywhere else."""
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.buffer.flush()


def _rewrite_ptx(text: str, out: str, report_path: str) -> int:
    t0 = time.perf_counter()
    try:
        new, counts = ptx_rewrite.rewrite(text)
    except ptx_rewrite.Unsupported as e:
        report = {"status": "rewrite_refused", "reason": str(e)}
        code, new = 20, ""
    except Exception as e:  # noqa: BLE001  (malformed PTX from the application)
        report = {"status": "rewrite_refused", "reason": f"rewrite error: {type(e).__name__}: {e}"}
        code, new = 20, ""
    else:
        report = {"status": "rewritten", "rewritten": dict(counts)}
        code = 0
    report["seconds"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(report, separators=(",", ":")), file=sys.stderr)
    if report_path:
        Path(report_path).write_text(json.dumps(report, indent=1))
    if new:
        if out:
            Path(out).write_bytes(new.encode("utf-8"))
        else:
            write_stdout(new)
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="module image (cubin, fatbinary or PTX)")
    ap.add_argument("--stdin", action="store_true", help="driver protocol: image on stdin")
    ap.add_argument("--out", default="", help="write the PTX here (default: stdout)")
    ap.add_argument("--report", default="", help="also write the JSON report here")
    ap.add_argument("--nvdisasm", default="", help="nvdisasm to use (default: pinned download)")
    ap.add_argument("--cache", default=os.environ.get("SASSLIFT_CACHE_DIR", ""),
                    help="keep translations in this folder and reuse them (default: SASSLIFT_CACHE_DIR; "
                         "unset: nothing is kept)")
    a = ap.parse_args()
    if a.stdin == bool(a.image):
        ap.error("give an IMAGE path or --stdin, not both")
    if a.stdin:
        image = sys.stdin.buffer.read(MAX_IMAGE_BYTES + 1)      # translate() refuses anything longer
    else:
        with open(a.image, "rb") as f:
            image = f.read(MAX_IMAGE_BYTES + 1)
    if _looks_like_ptx(image):
        text = image.split(b"\0", 1)[0].decode(errors="replace")
        if ptx_rewrite.needs_rewrite(text):
            return _rewrite_ptx(text, a.out, a.report)
    tr = translate(image, Path(a.nvdisasm) if a.nvdisasm else None, cache=a.cache or None)
    report = tr.report()
    print(json.dumps(report, separators=(",", ":")), file=sys.stderr)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1))
    if tr.ptx:
        if a.out:
            Path(a.out).write_bytes(tr.ptx.encode("utf-8"))
        else:
            write_stdout(tr.ptx)
    return tr.exit_code


if __name__ == "__main__":
    sys.exit(main())
