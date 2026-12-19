"""Build ZLUDA with this project's patch on Windows (pinned commit, reproducible).

    python compat\\build_zluda_windows.py --dir C:\\maxine\\zluda-build

Steps: check the build tools, clone vosen/ZLUDA at the pinned commit with submodules and Git LFS
files (into <dir>\\src\\ZLUDA), apply compat/zluda-patches/0*.patch in order (0001: PTX coverage including tld4, private
tables, NVAPI, cuBLASLt; 0002: load-time translation of SASS-only modules and rewriting of PTX that
ZLUDA cannot parse, wmma and red; 0003: launches that ask for more shared memory than the GPU
has; 0004: waits for another stream's event; 0005: large modules kernel by kernel; 0006: the call a
crash happened in; 0007: a capture on several streams put on one), install the rebuilt GPU library bitcode from
compat/zluda-patches/bc/ (ZLUDA's build embeds the committed .bc files rather than compiling the
.cpp), then run ZLUDA's own packaging step, `cargo xtask zip --profile release`, exactly as its CI
does on windows-2022. The unpacked result lands in <dir>\\zluda and can be passed to run_matrix.py.

The build needs no GPU and no HIP SDK (ZLUDA loads HIP at run time). It does need, on PATH:
Git (with Git LFS), Rust (stable), CMake, Python and the Visual Studio 2022 C++ build tools.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ZLUDA_REPO = "https://github.com/vosen/ZLUDA"
ZLUDA_COMMIT = "eb89ae3b23b2abaf8480e496fdd5d51f0651d330"
#: ZLUDA's llvm_zluda/build.rs finds the build profile by walking up from OUT_DIR, which assumes
#: Cargo's build/<package>-<hash>/out layout. Newer Cargo nests one level deeper
#: (build/<package>/<hash>/out) and the build script panics ("Unknown build profile: build"), so
#: the build uses a release that still has the old layout.
RUST_TOOLCHAIN = "1.97.0"
HERE = Path(__file__).resolve().parent
PATCH_DIR = HERE / "zluda-patches"

WINGET = {
    "git": "winget install --id Git.Git -e",
    "git-lfs": "winget install --id GitHub.GitLFS -e",
    "cargo": "winget install --id Rustlang.Rustup -e   (then: rustup default stable)",
    "cmake": "winget install --id Kitware.CMake -e",
    "cl": ('winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override '
           '"--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive"'),
}


def run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True, env=env)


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


def layout(root: Path) -> tuple[Path, Path]:
    """(source checkout, output folder). Windows paths are case-insensitive, so the two must differ
    by more than case: an earlier version cloned into <dir>\\ZLUDA and wrote to <dir>\\zluda, the same
    folder, and clearing the output then deleted the checkout."""
    return root / "src" / "ZLUDA", root / "zluda"


def migrate_legacy_checkout(root: Path, src: Path) -> None:
    """Move a checkout left at <dir>\\ZLUDA by an earlier version to where it now lives, instead of
    cloning again (and so that it is never mistaken for the output folder)."""
    legacy = root / "ZLUDA"
    if (legacy / ".git").exists() and not (src / ".git").exists():
        src.parent.mkdir(parents=True, exist_ok=True)
        print(f"  moving the earlier checkout {legacy} to {src}")
        shutil.move(str(legacy), str(src))


def remove_output(path: Path) -> None:
    """Delete an earlier build output. Never a Git checkout: if one is there, stop and say so."""
    if not path.exists():
        return
    if (path / ".git").exists():
        sys.exit(f"{path} is a Git checkout, not a build output; not deleting it. Move it elsewhere and re-run.")

    def writable(func, p, _exc):   # read-only files (as Windows marks some) are made writable, then retried
        os.chmod(p, 0o700)
        func(p)
    shutil.rmtree(path, **({"onexc": writable} if sys.version_info >= (3, 12) else {"onerror": writable}))


def build_stamp(patch_dir: Path | None = None) -> str:
    """What a build was made from: the ZLUDA commit and the hash of every patch and bitcode file.
    A folder whose _build.txt equals this can be reused instead of rebuilt. Patches are hashed with
    their line endings normalised, since Git on Windows may check them out with CRLF."""
    import hashlib
    d = patch_dir or PATCH_DIR
    lines = [f"ZLUDA {ZLUDA_COMMIT}"]
    for f in sorted(d.glob("0*.patch")) + sorted((d / "bc").glob("*.bc")):
        data = f.read_bytes()
        if f.suffix == ".patch":
            data = data.replace(b"\r\n", b"\n")
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {f.relative_to(d).as_posix()}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="work directory (outside this repository)")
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
    root = Path(a.dir)
    src, out = layout(root)
    root.mkdir(parents=True, exist_ok=True)
    migrate_legacy_checkout(root, src)
    if not (src / ".git").exists():
        run(["git", "clone", ZLUDA_REPO, str(src)])
    run(["git", "fetch", "origin", ZLUDA_COMMIT], cwd=src)
    run(["git", "checkout", "--force", ZLUDA_COMMIT], cwd=src)
    run(["git", "reset", "--hard", ZLUDA_COMMIT], cwd=src)
    run(["git", "clean", "-fd"], cwd=src)  # files added by a previous patch application (target/ is ignored)
    run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=src)
    # and inside the submodules: 0014 patches ZLUDA's LLVM, and a checkout kept from an earlier
    # build (the workflow's cache) still has that build's version of it
    run(["git", "submodule", "foreach", "--recursive", "git reset --hard --quiet && git clean -fd --quiet"], cwd=src)
    run(["git", "lfs", "pull"], cwd=src)
    for patch in patches:
        run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=src)
    bc_dir = PATCH_DIR / "bc"
    bcs = sorted(bc_dir.glob("*.bc")) if bc_dir.is_dir() else []
    if not bcs:
        print("WARNING: no rebuilt GPU library bitcode in compat/zluda-patches/bc; new GPU-library "
              "functions (mma forms, ldmatrix x1, clock) will fail to link at run time.")
    for bc in bcs:
        shutil.copy2(bc, src / "ptx" / "lib" / bc.name)
        print(f"  installed {bc.name}")
    env = dict(os.environ)
    if shutil.which("rustup"):
        run(["rustup", "toolchain", "install", RUST_TOOLCHAIN, "--profile", "minimal"])
        env["RUSTUP_TOOLCHAIN"] = RUST_TOOLCHAIN
    else:
        print(f"WARNING: rustup not found; building with the cargo on PATH. Rust newer than "
              f"{RUST_TOOLCHAIN} fails in ZLUDA's llvm_zluda build script.")
    run(["cargo", "xtask", "zip", "--profile", "release"], cwd=src, env=env)  # honours CARGO_BUILD_JOBS
    zpath = src / "target" / "release" / "zluda.zip"
    remove_output(out)
    remove_output(root / "_unpacked")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(root / "_unpacked")
    exe = next((p for p in (root / "_unpacked").rglob("zluda.exe")), None)
    if exe is None:
        sys.exit("zluda.exe not found in the build output")
    shutil.copytree(exe.parent, out)
    lic = out / "licenses"
    lic.mkdir(exist_ok=True)
    for name, rel in (("ZLUDA-LICENSE-MIT", "LICENSE-MIT"), ("ZLUDA-LICENSE-APACHE", "LICENSE-APACHE"),
                      ("LLVM-LICENSE.TXT", "ext/llvm-project/llvm/LICENSE.TXT"),
                      ("ROCm-Device-Libs-LICENSE.TXT", "ext/llvm-project/amd/device-libs/LICENSE.TXT")):
        if (src / rel).exists():
            shutil.copy2(src / rel, lic / name)
    (out / "_build.txt").write_text(build_stamp(), encoding="utf-8")
    print(f"\npatched ZLUDA: {out}\nuse it with: python compat\\run_matrix.py --zluda {out} ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
