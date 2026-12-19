"""Turns a module image NVIDIA's runtime gave the driver into a DLL the executing mock driver loads.

It follows the patched ZLUDA's loader step by step (zluda/src/impl/module.rs, sass_translator.rs):

1. the image's PTX (the text itself, or a fatbinary's PTX entries), and its sm_86 machine code;
2. PTX that has `wmma.`, `red.` or `.shared` goes through the translator's PTX pass
   (`sasslift translate --stdin --shared-in-global`); if the pass fails the PTX is used as it was;
3. no PTX at all: the machine code is translated, whole, or kernel by kernel (`--only`) when it is
   1 MiB or more;
4. ZLUDA's compiler (zoc, the same front end and GPU library) compiles the PTX.

From there it leaves the GPU: zoc's linked LLVM IR is rewritten for the host (ir_host.py) and
compiled to x86-64, so the driver can run the kernel on the CPU.

    builder.py one <image> <out prefix> <nvcuda.dll> [--only KERNEL]
    builder.py serve <dump dir> <nvcuda.dll>     # answers the driver's *.req files until <dump dir>/stop exists

Needs ZOC (the patched ZLUDA's offline compiler), clang 20, MinGW-w64 and NvidiaTranslator's Python
package. EXEC_KEEP=<dir> keeps each module's PTX and LLVM IR; EXEC_FAST_MMA=1 runs tensor-core
multiplies as one exchange per warp instead of ZLUDA's lane-by-lane code (mma_check.py compares them).
EXEC_IR=opt runs zoc's optimized IR (after the AMDGPU target's IR passes, ZLUDA's matrix passes among
them) instead of its linked IR for the modules with NVIDIA's int8 m16n8k32 multiply: what a
ZLUDA_WMMA=1 build makes of those multiplies on gfx12 is only there. The other modules keep the linked
IR, in which this driver has its own textures and surfaces (in optimized IR they are AMD's image
instructions). ZLUDA_WMMA is the loading process's (the driver sends it with each request).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
import common  # noqa: E402
import fatbin_census as fb  # noqa: E402
import ir_host  # noqa: E402

CACHE = Path(os.environ.get("EXEC_CACHE") or common.work_dir() / "cache")
LAZY_SASS_BYTES = 1 << 20
#: the multiply that ZLUDA_WMMA changes (ZLUDA patch 0014)
INT8_MMA = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
FATBIN_MAGIC = 0xBA55ED50


#: the converter as this process loaded it: part of the cache key (the file may change while a builder runs)
IR_HOST_SOURCE = Path(ir_host.__file__).read_bytes()


class BuildError(Exception):
    pass


def needs_rewrite(ptx: str) -> bool:
    """sass_translator::needs_rewrite."""
    for line in ptx.splitlines():
        line = line.split("//")[0]
        s = line.lstrip()
        if s.startswith("@"):
            parts = s.split(None, 1)
            s = parts[1].lstrip() if len(parts) > 1 else ""
        if s.startswith("wmma.") or s.startswith("red.") or ".shared" in line:
            return True
    return False


LIMIT: str | None = None        # the driver process's ZLUDA_SHARED_MEMORY_LIMIT: the translator inherits it


def run_translator(data: bytes, extra: list[str], log: list[str]) -> str | None:
    """sass_translator::run_translator_with: PTX on exit 0 or 10, otherwise nothing."""
    env = dict(os.environ)
    env.pop("ZLUDA_SHARED_MEMORY_LIMIT", None)
    if LIMIT:
        env["ZLUDA_SHARED_MEMORY_LIMIT"] = LIMIT
    p = subprocess.run([sys.executable, "-m", "sasslift", "translate", "--stdin", "--shared-in-global", *extra],
                       input=data, capture_output=True, env=env)
    log.append("translator " + " ".join(extra) + f" exit {p.returncode}: " + p.stderr.decode(errors="replace").strip()[-1500:])
    return p.stdout.decode(errors="replace") if p.returncode in (0, 10) else None


def cuda_elf_sm(elf: bytes) -> int | None:
    if len(elf) < 52 or elf[:4] != b"\x7fELF":
        return None
    return int.from_bytes(elf[48:52], "little") & 0xFF      # e_flags: low byte is the sm version


def split_image(image: bytes) -> tuple[list[str], list[bytes]]:
    """(PTX modules in the image's order, sm_86 ELF images)."""
    ptx, sass = [], []
    if len(image) >= 4 and int.from_bytes(image[:4], "little") == FATBIN_MAGIC:
        for _o, ents in fb.iter_containers(image):
            for kind, arch, p, hs, ps in ents:
                data = fb.decode_entry(image, p, hs, ps)
                if kind == "PTX":
                    ptx.append(data.rstrip(b"\0").decode(errors="replace"))
                elif kind == "SASS" and arch == 86:
                    sass.append(data)
    elif image[:4] == b"\x7fELF":
        if cuda_elf_sm(image) == 86:
            sass.append(image)
    else:
        ptx.append(image.split(b"\0", 1)[0].decode(errors="replace"))
    return ptx, sass


def is_lazy(image: bytes) -> bool:
    ptx, sass = split_image(image)
    return not ptx and any(len(e) >= LAZY_SASS_BYTES for e in sass)


def choose_ptx(image: bytes, only: str | None, log: list[str]) -> str:
    ptx, sass = split_image(image)
    log.append(f"image: {len(ptx)} PTX, {len(sass)} sm_86 ELF")
    for i, text in enumerate(ptx):
        if needs_rewrite(text):
            new = run_translator(text.encode(), [], log)
            if new is not None:
                ptx[i] = new
    if not ptx:
        big = next((e for e in sass if len(e) >= LAZY_SASS_BYTES), None)
        if big is not None:
            if not only:
                raise BuildError("lazy module: ask for a kernel")
            out = run_translator(big, ["--only", only], log)
            if out is None:
                raise BuildError(f"the translator gave no PTX for {only}")
            return out
        for e in sass:
            out = run_translator(e, [], log)
            if out is not None:
                return out
        raise BuildError("no PTX and nothing translated")
    return ptx[-1]              # ZLUDA: the last one that parses


_TRANSLATOR_VERSION: bytes | None = None


def translator_version() -> bytes:
    """A digest of the translator's sources: a cached build is only good for the translator that made it."""
    global _TRANSLATOR_VERSION
    if _TRANSLATOR_VERSION is None:
        h = hashlib.sha256()
        for f in sorted(common.sasslift_dir().glob("*.py")):
            h.update(f.name.encode() + f.read_bytes())
        _TRANSLATOR_VERSION = h.digest()
    return _TRANSLATOR_VERSION


_COMPILER_VERSION: bytes | None = None


def compiler_version() -> bytes:
    """A digest of ZLUDA's compiler (zoc): a cached build is only good for the compiler that made
    it. Without this a rebuilt compiler went on being judged by what the one before it had built."""
    global _COMPILER_VERSION
    if _COMPILER_VERSION is None:
        h = hashlib.sha256()
        with open(common.zoc(), "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _COMPILER_VERSION = h.digest()
    return _COMPILER_VERSION


def sh(cmd: list[str], log: list[str], **kw) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode:
        log.append(f"$ {' '.join(cmd[:3])} ... exit {p.returncode}\n" + (p.stderr or p.stdout)[-3000:])
        raise BuildError(f"{Path(cmd[0]).name} failed: " + ((p.stderr or p.stdout).strip().splitlines() or ["?"])[-1][:300])
    return p


def build(image: bytes, only: str | None, prefix: Path, nvcuda: Path, wmma: str | None = None) -> list[str]:
    """Writes prefix.dll and prefix.meta; returns the log. Raises BuildError.

    wmma: the calling process's ZLUDA_WMMA ("1" or ""), as the driver reports it; None takes the
    builder's own environment."""
    log: list[str] = []
    if wmma is None:
        wmma = os.environ.get("ZLUDA_WMMA", "")
    wmma = "1" if wmma == "1" else ""
    # The switch changes only modules with the int8 multiply: the others share one build, found
    # under the key without it (whose folder records "int8" once a build has seen the multiply).
    base = hashlib.sha256(image + b"\0" + (only or "").encode() + b"\0" + (LIMIT or "").encode() + b"\0" + translator_version()
                          + os.environ.get("EXEC_FAST_MMA", "").encode() + b"\0"
                          + os.environ.get("EXEC_IR", "").encode() + b"\0" + b"\0"
                          + IR_HOST_SOURCE + compiler_version()).hexdigest()
    with_wmma = hashlib.sha256(base.encode() + b"\0wmma").hexdigest()
    key = with_wmma if wmma and (CACHE / base[:2] / base / "int8").exists() else base
    ptx = None
    for _ in range(2):
        cached = CACHE / key[:2] / key
        if (cached / "k.dll").exists():
            shutil.copy2(cached / "k.dll", f"{prefix}.dll")
            shutil.copy2(cached / "k.meta", f"{prefix}.meta")
            return ["cached " + key]
        if (cached / "error").exists():
            raise BuildError((cached / "error").read_text())
        if ptx is not None or key == with_wmma:
            break
        try:
            ptx = choose_ptx(image, only, log)
        except BuildError as e:
            cached.mkdir(parents=True, exist_ok=True)
            (cached / "error").write_text(str(e))
            (cached / "log").write_text("\n".join(log))
            raise
        if INT8_MMA not in ptx:
            break
        (CACHE / base[:2] / base).mkdir(parents=True, exist_ok=True)
        (CACHE / base[:2] / base / "int8").write_text("")
        if not wmma:
            break
        key = with_wmma
    cached.mkdir(parents=True, exist_ok=True)
    try:
        if ptx is None:
            ptx = choose_ptx(image, only, log)
        with tempfile.TemporaryDirectory(dir=CACHE) as d:
            d = Path(d)
            (d / "m.ptx").write_text(ptx)
            env = {k: v for k, v in os.environ.items() if k != "ZLUDA_WMMA"}
            if wmma:
                env["ZLUDA_WMMA"] = wmma
            sh([common.zoc(), "--arch=gfx1201", f"--output-dir={d}/z", str(d / "m.ptx")], log, env=env)
            ir = "m.opt.ll" if os.environ.get("EXEC_IR") == "opt" and INT8_MMA in ptx else "m.linked.ll"
            text, meta = ir_host.convert((d / "z" / ir).read_text())
            (d / "m.host.ll").write_text(text)
            sh(["clang-20", "--target=x86_64-w64-windows-gnu", "-O1", "-mavx2", "-mfma", "-mf16c",
                "-Wno-override-module", "-c", str(d / "m.host.ll"), "-o", str(d / "m.obj")], log)
            sh(["x86_64-w64-mingw32-gcc", "-shared", "-o", str(d / "k.dll"), str(d / "m.obj"), str(nvcuda),
                "-static-libgcc"], log)
            (d / "k.meta").write_text("\n".join(meta) + "\n")
            if os.environ.get("EXEC_KEEP"):
                keep = Path(os.environ["EXEC_KEEP"]) / key[:12]
                keep.mkdir(parents=True, exist_ok=True)
                for f in ("m.ptx", "m.host.ll", "k.meta"):
                    shutil.copy2(d / f, keep / f)
                shutil.copy2(d / "z" / ir, keep / ir)
            shutil.copy2(d / "k.dll", cached / "k.dll")
            shutil.copy2(d / "k.meta", cached / "k.meta")
    except BuildError as e:
        (cached / "error").write_text(str(e))
        (cached / "log").write_text("\n".join(log))
        raise
    shutil.copy2(cached / "k.dll", f"{prefix}.dll")
    shutil.copy2(cached / "k.meta", f"{prefix}.meta")
    return log


def serve(dump: Path, nvcuda: Path) -> None:
    done = set()
    while not (dump / "stop").exists():
        for req in sorted(dump.glob("*.req")) + sorted(dump.glob("*/*.req")) + sorted(dump.glob("*/*/*.req")):
            try:
                st = req.stat()
            except FileNotFoundError:
                continue
            ident = (str(req), st.st_ino, st.st_mtime_ns)
            if ident in done:
                continue
            if req.with_suffix(".done").exists():      # answered by an earlier builder
                done.add(ident)
                continue
            fields = dict(l.split("=", 1) for l in req.read_text().splitlines() if "=" in l)
            if "image" not in fields:
                continue                               # still being written
            prefix = req.with_suffix("")
            t = time.time()
            try:
                image = (req.parent / fields["image"]).read_bytes()
                global LIMIT
                LIMIT = fields.get("limit") or None
                if fields.get("probe"):
                    status = "lazy" if is_lazy(image) else "whole"
                else:
                    log = build(image, fields.get("only") or None, prefix, nvcuda, fields.get("wmma"))
                    Path(f"{prefix}.log").write_text("\n".join(log))
                    status = "ok"
            except BuildError as e:
                status = "error " + str(e).replace("\n", " ")
            except Exception as e:  # noqa: BLE001  the driver must get an answer
                status = "error builder: " + repr(e)[:300]
            with open(dump / "builder.log", "a") as f:
                f.write(json.dumps({"req": req.name, **fields, "status": status, "seconds": round(time.time() - t, 2)}) + "\n")
            tmp = Path(f"{prefix}.done.tmp")
            tmp.write_text(status + "\n")
            tmp.rename(f"{prefix}.done")
            done.add(ident)
        time.sleep(0.02)


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
        try:
            for line in build(Path(sys.argv[2]).read_bytes(), only, Path(sys.argv[3]), Path(sys.argv[4])):
                print(line)
        except BuildError as e:
            sys.exit(f"build error: {e}")
