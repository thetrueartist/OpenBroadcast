"""The single command for validating the lifter on real AMD hardware, on Windows.

    python -m sasslift.windows_hw_test --dir C:\\sasslift

It does everything in order and stops with a clear message at the first thing it cannot do:

  1. checks Python and NumPy,
  2. finds or builds a ZLUDA with this project's patch, using zluda/build_windows.py,
  3. checks the AMD driver, the HIP SDK and HIP_PATH,
  4. runs the committed kernel corpus on the GPU with hw_validate.py,
  5. writes a consolidated report and a zip to send back.

The corpus ships in the repository with its inputs and expected outputs already computed, so
nothing here needs a CUDA toolkit, NVIDIA's tools or a C compiler. Only Python, NumPy and a
working ZLUDA plus HIP SDK.

Add --simulate to rehearse the whole flow without a GPU: it runs the corpus through this
project's PTX interpreter instead. That checks the harness, and is never hardware evidence.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from ._env import package_env  # noqa: E402
HERE = Path(__file__).resolve().parent
#: ZLUDA's build script, in a source checkout of this repository (zluda/build_windows.py)
BUILD_ZLUDA = HERE.parents[1] / "zluda" / "build_windows.py"
DEFAULT_CORPUS = HERE / "corpus.zip"


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    kw.setdefault("env", package_env())
    return subprocess.run([str(c) for c in cmd], **kw)


def find_zluda(root: Path, explicit: str) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if (p / "nvcuda.dll").is_file() else None
    for cand in (root / "zluda-build" / "zluda", root / "zluda"):
        if (cand / "nvcuda.dll").is_file():
            return cand
    hit = next(root.rglob("nvcuda.dll"), None) if root.is_dir() else None
    return hit.parent if hit else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="C:\\sasslift" if sys.platform == "win32" else "./sasslift-hw",
                    help="working directory for the ZLUDA build and the results")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--zluda", default="", help="an existing directory containing nvcuda.dll")
    ap.add_argument("--skip-build", action="store_true", help="do not try to build ZLUDA")
    ap.add_argument("--simulate", action="store_true",
                    help="rehearse without a GPU, using this project's interpreter")
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.dir)
    root.mkdir(parents=True, exist_ok=True)
    results = root / "results"

    print("step 1: Python and NumPy")
    try:
        import numpy
        print(f"  ok   numpy {numpy.__version__}")
    except ImportError:
        print(f"  MISSING numpy. Run:\n    {Path(sys.executable).name} -m pip install numpy")
        return 2

    corpus = Path(a.corpus)
    if not corpus.exists():
        print(f"\ncorpus not found at {corpus}. It ships in the repository as "
              "the package's corpus.zip; pass --corpus if it is elsewhere.")
        return 2
    print(f"  ok   corpus {corpus} ({corpus.stat().st_size // 1024} KiB)")

    zluda = None
    if not a.simulate:
        print("\nstep 2: ZLUDA")
        zluda = find_zluda(root, a.zluda)
        if zluda is None and not a.skip_build:
            print("  no nvcuda.dll found; building ZLUDA with this project's patch")
            r = run([sys.executable, BUILD_ZLUDA, "--dir",
                     root / "zluda-build"])
            if r.returncode != 0:
                print("\n  the ZLUDA build did not finish. Its output above lists what is "
                      "missing (Git with LFS, Rust, CMake, Visual Studio build tools).\n"
                      "  If you already have a ZLUDA, pass --zluda <directory containing "
                      "nvcuda.dll>.")
                return 2
            zluda = find_zluda(root, "")
        if zluda is None:
            print("  no ZLUDA available. Pass --zluda <dir> or allow the build.")
            return 2
        print(f"  ok   ZLUDA at {zluda}")

        print("\nstep 3: AMD driver and HIP SDK")
        hip = os.environ.get("HIP_PATH", "")
        if not hip or not Path(hip).is_dir():
            print("  HIP_PATH is not set to a directory. ZLUDA loads the HIP runtime at run "
                  "time, so it is required.\n"
                  "  For an RX 9000 (gfx1201) use a recent therock-dist-windows-gfx120X "
                  "nightly and set HIP_PATH to it.")
            return 2
        print(f"  ok   HIP_PATH {hip}")
        for tool in ("rocm-smi", "hipInfo"):
            exe = shutil.which(tool)
            print(f"  {'ok  ' if exe else '--  '} {tool}{' at ' + exe if exe else ' not on PATH'}")

    print("\nstep 4: running the corpus")
    cmd = [sys.executable, "-m", "sasslift.hw_validate", "--corpus", corpus, "--out", results,
           "--iterations", str(a.iterations), "--device", str(a.device)]
    if a.simulate:
        cmd.append("--simulate")
    elif zluda is not None:
        cmd += ["--zluda", str(zluda)]
    rc = run(cmd).returncode

    print("\nstep 5: results")
    archive = results.with_suffix(".zip")
    for path in (results / "report.md", results / "results.json", archive):
        print(f"  {'ok  ' if path.exists() else 'MISSING '} {path}")
    if archive.exists():
        print(f"\nSend back: {archive}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
