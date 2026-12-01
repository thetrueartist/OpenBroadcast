"""sasslift: static translation of NVIDIA GPU machine code (SASS) to PTX.

A research tool for running compiled CUDA kernels on other GPUs: it lifts Ampere (sm_86) SASS,
instruction by instruction, to PTX, which a PTX compiler for another target (for example ZLUDA's,
for AMD GPUs) can then compile. Correctness is established by differential testing against
NVIDIA's own compiler output in a PTX interpreter, not on hardware; see docs/technical-report.md.

The main entry points:

    from sasslift import translate, rewrite_ptx
    result = translate(cubin_or_fatbin_bytes)      # Translation: .ptx, .kernels, .status, .reason
    ptx, counts = rewrite_ptx(ptx_text)            # wmma/red statements some compilers cannot parse

Lower-level pieces: `sasslift.lift` (one kernel), `sasslift.isa` (instruction semantics),
`sasslift.ptxinterp` (the PTX interpreter), `sasslift.validate` (differential validation),
`sasslift.fuzz` (random differential testing), `sasslift.toolchain` (pinned NVIDIA tools).
The command line is `sasslift <command>`; `sasslift --help` lists the commands.
"""
from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__", "translate", "rewrite_ptx", "needs_rewrite", "LiftError"]


def translate(image: bytes, nvdisasm=None, only=None, cache=None):
    """Translate a CUDA module image (cubin, fatbin or ELF) to one PTX module.

    Returns a `sasslift.translate_module.Translation`: `.ptx` (empty when nothing could be
    translated), `.kernels` (one report per kernel), `.status` and `.reason`. `nvdisasm` is the
    path of NVIDIA's disassembler (fetched at a pinned version when omitted); `only` limits the
    work to the named kernels; `cache` is a folder (or `sasslift.cache.TranslationCache`) in which
    results are kept and reused."""
    from .translate_module import translate as _translate
    return _translate(image, nvdisasm=nvdisasm, only=only, cache=cache)


def rewrite_ptx(ptx: str):
    """Rewrite PTX statements that some PTX compilers cannot parse (`wmma`, `red`) into
    equivalent `mma.sync` and `atom` forms. Returns (new PTX, counts per rewritten form)."""
    from .ptx_rewrite import rewrite
    return rewrite(ptx)


def needs_rewrite(ptx: str) -> bool:
    from .ptx_rewrite import needs_rewrite as _needs
    return _needs(ptx)


def __getattr__(name):
    if name == "LiftError":
        from .ptxbuild import LiftError
        return LiftError
    raise AttributeError(name)
