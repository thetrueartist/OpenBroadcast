"""Build the translator as a self-contained executable: a distribution target of this package,
built from this source, not a separate implementation.

    python packaging/build_exe.py --out dist [--smoke-nvdisasm path/to/nvdisasm]

Produces `dist/sasslift/sasslift[.exe]` (PyInstaller, one folder): the `sasslift` command line with
Python, NumPy, LZ4 and zstd included, so the machine running it needs no Python. A CUDA driver hook
runs it as `<exe> translate --stdin`; for ZLUDA with the load-time patch, set
ZLUDA_SASS_PYTHON=<exe> and ZLUDA_SASS_TRANSLATOR=translate.

The build writes `sasslift/_build.py` into a staging copy with the source digest (the one
`sasslift.cache` computes from the files of a source install, so cache keys agree) and the git
commit. nvdisasm is not included: NVIDIA does not license it for redistribution.

After building, the executable is run once: `version`, and with --smoke-nvdisasm a translation of
the packaged self-test cubin, compared with the same translation done from source.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "sasslift"


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def own_checkout() -> bool:
    """Whether ROOT is this project's own git checkout (not a copy inside another repository,
    whose commit would say nothing about this source)."""
    top = git("rev-parse", "--show-toplevel")
    return bool(top) and Path(top).resolve() == ROOT.resolve()


def stage(dest: Path, commit: str = "") -> dict:
    """Copy the package to dest with _build.py. `commit` names the revision when building from a
    copy without this project's git metadata (an exported or vendored tree)."""
    sys.path.insert(0, str(ROOT / "src"))
    from sasslift import __version__
    from sasslift.cache import compute_source_digest
    shutil.copytree(PKG, dest / "sasslift", ignore=shutil.ignore_patterns("__pycache__", "_build.py"))
    mine = own_checkout()
    info = {"version": __version__, "source_digest": compute_source_digest(PKG),
            "commit": commit or (git("rev-parse", "HEAD") if mine else "unknown"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", ".")) if mine and not commit
            else False}
    (dest / "sasslift" / "_build.py").write_text(
        '"""Written by packaging/build_exe.py."""\n'
        f"SOURCE_DIGEST = {info['source_digest']!r}\nCOMMIT = {info['commit']!r}\nDIRTY = {info['dirty']!r}\n",
        encoding="utf-8")
    return info


def build(out: Path, work: Path, commit: str = "") -> Path:
    import PyInstaller.__main__
    staging = work / "staging"
    info = stage(staging, commit)
    sep = ";" if sys.platform == "win32" else ":"
    data = staging / "sasslift"
    args = [str(ROOT / "packaging" / "entry.py"), "--name", "sasslift", "--onedir", "--console",
            "--noconfirm", "--clean", "--distpath", str(out), "--workpath", str(work / "build"),
            "--specpath", str(work), "--paths", str(staging),
            "--collect-submodules", "sasslift", "--hidden-import", "lz4.block", "--hidden-import", "zstandard",
            "--exclude-module", "tkinter", "--exclude-module", "pytest"]
    for sub in ("data", "kernels", "regressions"):
        args += ["--add-data", f"{data / sub}{sep}sasslift/{sub}"]
    args += ["--add-data", f"{data / 'corpus.zip'}{sep}sasslift"]
    PyInstaller.__main__.run(args)
    exe = out / "sasslift" / ("sasslift.exe" if sys.platform == "win32" else "sasslift")
    (out / "sasslift" / "BUILD.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    for lic in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy(ROOT / lic, out / "sasslift" / lic)
    return exe


def smoke(exe: Path, nvdisasm: str | None) -> None:
    v = subprocess.run([str(exe), "version"], capture_output=True, text=True, check=True).stdout
    print("frozen:", v.strip())
    if not nvdisasm:
        return
    image = (PKG / "data" / "selftest_sm86.cubin").read_bytes()
    frozen = subprocess.run([str(exe), "translate", "--stdin", "--nvdisasm", nvdisasm], input=image,
                            capture_output=True)
    if frozen.returncode != 0:
        sys.exit(f"the frozen translator failed: {frozen.stderr.decode()[-800:]}")
    sys.path.insert(0, str(ROOT / "src"))
    from sasslift.translate_module import translate
    ref = translate(image, Path(nvdisasm))
    got, want = frozen.stdout, ref.ptx.encode("utf-8")
    if got != want:
        n = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
        crlf = got.replace(b"\r\n", b"\n") == want
        sys.exit("the frozen translator's PTX differs from the source translator's"
                 + (" only in line endings" if crlf else f" at byte {n}: {got[n:n + 60]!r} vs {want[n:n + 60]!r}"))
    print(f"frozen translation of the self-test module matches the source ({len(ref.ptx)} bytes of PTX)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--smoke-nvdisasm", default="", help="also check a translation against the source")
    ap.add_argument("--commit", default="", help="the revision being built, when this is not a git checkout "
                                                  "of this project (e.g. a vendored copy)")
    a = ap.parse_args()
    work = a.work or Path(tempfile.mkdtemp(prefix="sasslift-build-"))
    exe = build(a.out.resolve(), work.resolve(), a.commit)
    smoke(exe, a.smoke_nvdisasm or None)
    print(exe)
    return 0


if __name__ == "__main__":
    sys.exit(main())
