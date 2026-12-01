"""`sasslift <command> [arguments]`: one entry point for the package's tools.

Each command is a module of this package with its own --help; `sasslift validate --only int_ops`
is the same as `python -m sasslift.validate --only int_ops`.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

COMMANDS = {
    "translate": ("translate_module", "translate a cubin/fatbin image (or PTX on --stdin) to PTX"),
    "lift": ("lift", "lift one kernel from a .cu or .cubin and print its PTX"),
    "rewrite": ("ptx_rewrite", "rewrite wmma/red PTX statements into mma.sync/atom"),
    "validate": ("validate", "differential validation of the kernel corpus (needs the NVIDIA tools)"),
    "fuzz": ("fuzz", "random differential testing; --regressions replays the saved cases"),
    "corpus": ("export_corpus", "export the corpus (lifted PTX, inputs, expected outputs) as a zip"),
    "coverage": ("coverage", "instruction coverage matrix"),
    "regcheck": ("regcheck", "find reads of unwritten registers in lifted PTX"),
    "peephole": ("peephole", "shrink lifted PTX; --measure over the corpus"),
    "toolchain": ("toolchain", "fetch and verify the pinned NVIDIA tools (nvrtc, ptxas, nvdisasm)"),
    "to-amd": ("to_amd", "compile lifted kernels to AMD code objects with ZLUDA's zoc"),
    "hw-validate": ("hw_validate", "run the corpus on a GPU through a CUDA driver (e.g. ZLUDA)"),
    "windows-hw-test": ("windows_hw_test", "the Windows hardware test end to end"),
    "fatbin": ("fatbin", "list the CUDA fatbinaries embedded in a binary"),
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        from . import __version__
        print(f"sasslift {__version__}: SASS-to-PTX translation\n\nusage: sasslift <command> [arguments]\n")
        for name, (_mod, what) in COMMANDS.items():
            print(f"  {name:<16} {what}")
        print(f"  {'zluda-hook-path':<16} print the script to set as ZLUDA_SASS_TRANSLATOR")
        print(f"  {'version':<16} print the version")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "version":
        from . import __version__
        try:
            from . import _build  # type: ignore[attr-defined]  (frozen builds only)
            print(f"{__version__} ({_build.COMMIT[:12]}{', modified' if _build.DIRTY else ''}, "
                  f"source {_build.SOURCE_DIGEST[:12]})")
        except ImportError:
            print(__version__)
        return 0
    if cmd == "zluda-hook-path":
        print(Path(__file__).resolve().parent / "zluda_hook.py")
        return 0
    if cmd not in COMMANDS:
        print(f"unknown command {cmd!r}; `sasslift --help` lists them", file=sys.stderr)
        return 2
    mod = importlib.import_module(f".{COMMANDS[cmd][0]}", __package__)
    sys.argv = [f"sasslift {cmd}"] + rest
    return int(mod.main() or 0)


if __name__ == "__main__":
    sys.exit(main())
