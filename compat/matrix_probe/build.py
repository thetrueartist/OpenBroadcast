"""Build the matrix probe's code object for RDNA4 (gfx1201) from probe.ll.

    python compat/matrix_probe/build.py [--check]

Needs LLVM 20's llc and ld.lld (the versions ZLUDA's own compiler is closest to). The result is
checked in (matrix_probe_gfx1201.co, with its SHA-256 in SHA256SUMS) so that the application's
build needs no LLVM; --check rebuilds it and compares. It is this project's own code: four kernels
of a dozen instructions each, one matrix instruction in each (openbroadcast/validation/matrix_probe.py
says what for).
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "matrix_probe_gfx1201.co"
#: as ZLUDA builds its code objects (llvm_zluda/src/compile.rs): wave32, code object version 5
LLC = ["-mtriple=amdgcn-amd-amdhsa", "-mcpu=gfx1201", "-mattr=-wavefrontsize64,+cumode",
       "--amdhsa-code-object-version=5", "-O2", "-filetype=obj"]


def tool(*names: str) -> str:
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    sys.exit(f"needs one of {', '.join(names)} (LLVM 20)")


def build(to: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "probe.o"
        subprocess.run([tool("llc-20", "llc"), *LLC, str(HERE / "probe.ll"), "-o", str(obj)], check=True)
        subprocess.run([tool("ld.lld-20", "ld.lld"), "-shared", "--build-id=none", str(obj), "-o", str(to)], check=True)


def main() -> int:
    if "--check" in sys.argv[1:]:
        with tempfile.TemporaryDirectory() as tmp:
            again = Path(tmp) / OUT.name
            build(again)
            same = again.read_bytes() == OUT.read_bytes()
        print("the checked-in code object is what probe.ll builds to" if same else
              "the checked-in code object differs from a fresh build (another LLVM version?)")
        return 0 if same else 1
    build(OUT)
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (HERE / "SHA256SUMS").write_text(f"{digest}  {OUT.name}\n")
    print(f"{OUT.name}: {OUT.stat().st_size} bytes, sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
