"""Build ZLUDA with this project's patch on Windows (pinned commit, reproducible).

    python zluda\\build_windows.py --dir C:\\zluda-build

Steps: check the build tools, clone vosen/ZLUDA at the pinned commit with submodules and Git LFS
files, apply zluda/patches/0*.patch in order (0001: PTX coverage including tld4, mma and ldmatrix
forms; 0002: CUDA driver and cuBLASLt functions; 0003: load-time translation of SASS-only modules
and rewriting of PTX that ZLUDA cannot parse, wmma and red), install the rebuilt GPU library
bitcode from zluda/patches/bc/ (ZLUDA's build embeds the committed .bc files rather than compiling the
.cpp), then run ZLUDA's own packaging step, `cargo xtask zip --profile release`, exactly as its CI
does on windows-2022. The unpacked result lands in <dir>\\zluda and can be passed to run_matrix.py.

The build needs no GPU and no HIP SDK (ZLUDA loads HIP at run time). It does need, on PATH:
Git (with Git LFS), Rust (stable), CMake, Python and the Visual Studio 2022 C++ build tools.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ZLUDA_REPO = "https://github.com/vosen/ZLUDA"
ZLUDA_COMMIT = "eb89ae3b23b2abaf8480e496fdd5d51f0651d330"
HERE = Path(__file__).resolve().parent
#: the patch series, applied in name order; a project with patches of its own adds them with --extra
PATCH_DIR = HERE / "patches"

WINGET = {
    "git": "winget install --id Git.Git -e",
    "git-lfs": "winget install --id GitHub.GitLFS -e",
    "cargo": "winget install --id Rustlang.Rustup -e   (then: rustup default stable)",
    "cmake": "winget install --id Kitware.CMake -e",
    "cl": ('winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override '
           '"--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive"'),
}


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def have(tool: str) -> bool:
    if tool == "cl":
        vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
        if shutil.which("cl"):
            return True
        if vswhere.exists():
            out = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                                  "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property",
                                  "installationPath"], capture_output=True, text=True).stdout.strip()
            return bool(out)
        return False
    if tool == "git-lfs":
        return subprocess.run(["git", "lfs", "version"], capture_output=True).returncode == 0
    return shutil.which(tool) is not None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="work directory (outside this repository)")
    ap.add_argument("--extra", action="append", default=[], metavar="PATCH",
                    help="a further patch applied after the series (repeatable), e.g. a project's own")
    a = ap.parse_args()
    missing = [t for t in WINGET if not have(t)]
    if missing:
        print("Missing build tools. Install them, open a new terminal, and re-run:")
        for t in missing:
            print(f"  {WINGET[t]}")
        return 1
    patches = sorted(PATCH_DIR.glob("0*.patch"))
    if not patches:
        sys.exit(f"no patches found in {PATCH_DIR}")
    for extra in a.extra:
        if not Path(extra).is_file():
            sys.exit(f"no such patch: {extra}")
        patches.append(Path(extra).resolve())
    root = Path(a.dir)
    src = root / "ZLUDA"
    root.mkdir(parents=True, exist_ok=True)
    if not (src / ".git").exists():
        run(["git", "clone", ZLUDA_REPO, str(src)])
    run(["git", "fetch", "origin", ZLUDA_COMMIT], cwd=src)
    run(["git", "checkout", "--force", ZLUDA_COMMIT], cwd=src)
    run(["git", "reset", "--hard", ZLUDA_COMMIT], cwd=src)
    run(["git", "clean", "-fd"], cwd=src)  # files added by a previous patch application (target/ is ignored)
    run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=src)
    run(["git", "lfs", "pull"], cwd=src)
    for patch in patches:
        run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=src)
    bc_dir = PATCH_DIR / "bc"
    bcs = sorted(bc_dir.glob("*.bc")) if bc_dir.is_dir() else []
    if not bcs:
        print("WARNING: no rebuilt GPU library bitcode in zluda/patches/bc; new GPU-library "
              "functions (mma forms, ldmatrix x1, clock) will fail to link at run time.")
    for bc in bcs:
        shutil.copy2(bc, src / "ptx" / "lib" / bc.name)
        print(f"  installed {bc.name}")
    run(["cargo", "xtask", "zip", "--profile", "release"], cwd=src)  # honours CARGO_BUILD_JOBS
    zpath = src / "target" / "release" / "zluda.zip"
    out = root / "zluda"
    if out.exists():
        shutil.rmtree(out)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root / "_unpacked")
    exe = next((p for p in (root / "_unpacked").rglob("zluda.exe")), None)
    if exe is None:
        sys.exit("zluda.exe not found in the build output")
    shutil.copytree(exe.parent, out)
    (out / "_build.txt").write_text(f"ZLUDA {ZLUDA_COMMIT} + {patch[0].name}\n")
    print(f"\npatched ZLUDA: {out}\nrun a CUDA program with it: {out}\\zluda.exe -- <program>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
