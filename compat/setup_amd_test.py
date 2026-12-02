"""Fetch and lay out everything the AMD test matrix needs, from public sources (Windows).

    python compat\\setup_amd_test.py --dir C:\\maxine            # download + prepare
    python compat\\setup_amd_test.py --dir C:\\maxine --run      # ...then run the whole matrix

What it fetches (all public, nothing requires an account, each pinned by SHA-256 in compat/pins.py):
  * NVIDIA Audio Effects 1.6.1.2 runtime installers for Ampere and Ada, from NVIDIA's Broadcast
    Download Center. They are extracted with 7-Zip, never executed. To use copies you already
    have, pass --nvidia-files DIR with the two installers in it; they are checked the same way.
    Either way they are NVIDIA's files under NVIDIA's licence, and stay under --dir.
  * NVIDIA's MIT-licensed Maxine AFX sample at a pinned commit (prebuilt effects_demo.exe and a
    sample WAV, both checked).
  * TensorRT 10.4.0 for Windows from NVIDIA's PyPI index (the exact build the runtime bundles), used
    only to build a kernel-name index for kernel_index.py.
  * Only with --compare-upstream-zluda TAG: that upstream ZLUDA release, checked against the SHA-256
    GitHub records for it.

What you install yourself: Python 3.10+ with numpy and scipy, 7-Zip, the AMD Adrenalin driver, and
a HIP SDK that supports your GPU (for RX 9000 / gfx1201, ZLUDA's docs recommend a recent
"therock-dist-windows-gfx120X" nightly with HIP_PATH set to it).

Everything lands under --dir, outside this repository.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pins  # noqa: E402
AFX_FILES = {"ampere": "2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe",
             "ada": "2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ada.exe"}
UA = {"User-Agent": "openbroadcast-compat-test"}


def seven_zip() -> str:
    for c in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if c and Path(c).exists():
            return c
    sys.exit("7-Zip not found: install it from https://www.7-zip.org/ (needed to unpack NVIDIA's installers "
             "without running them)")


def zluda_upstream(dest_dir: Path, tag: str) -> Path:
    """Upstream ZLUDA's release `tag`, for the optional comparison with unpatched ZLUDA. Pinned by
    tag, and checked against the SHA-256 digest GitHub records for the asset (this project has no
    hash of its own for it)."""
    if (dest_dir / "zluda.exe").exists() and (dest_dir / "_release.txt").read_text().split()[0] == tag:
        print(f"  have ZLUDA {tag} in {dest_dir}")
        return dest_dir
    url = f"https://api.github.com/repos/vosen/ZLUDA/releases/tags/{tag}"
    rel = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read())
    asset = next((a for a in rel.get("assets", []) if a["name"].lower().endswith(".zip")
                  and "win" in a["name"].lower()), None)
    if asset is None:
        sys.exit(f"ZLUDA {tag} has no Windows zip")
    digest = asset.get("digest") or ""
    if not digest.startswith("sha256:"):
        sys.exit(f"GitHub records no SHA-256 for ZLUDA {tag}'s {asset['name']}; not using it")
    z = pins.fetch(asset["browser_download_url"], dest_dir.parent / asset["name"], digest.split(":", 1)[1])
    unpacked = dest_dir.parent / "zluda_unpacked"
    with zipfile.ZipFile(z) as zf:
        zf.extractall(unpacked)
    exe = next((p for p in unpacked.rglob("zluda.exe")), None)
    if exe is None:
        sys.exit(f"no zluda.exe in {asset['name']}")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    shutil.copytree(exe.parent, dest_dir)
    (dest_dir / "_release.txt").write_text(f"{tag} {asset['name']} {digest}\n")
    print(f"  ZLUDA {tag} -> {dest_dir}")
    return dest_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--run", action="store_true", help="run compat/run_matrix.py afterwards")
    ap.add_argument("--no-index", action="store_true", help="skip the TensorRT download / kernel index")
    ap.add_argument("--no-patched", action="store_true",
                    help="skip building ZLUDA with this project's patch (compat/build_zluda_windows.py)")
    ap.add_argument("--patched-zluda", default="",
                    help="an already built patched ZLUDA folder (zluda.exe, nvcuda.dll); skips the build")
    ap.add_argument("--nvidia-files", default="",
                    help="folder holding NVIDIA's AFX 1.6.1.2 installers, used instead of downloading")
    ap.add_argument("--compare-upstream-zluda", default="", metavar="TAG",
                    help="also run with upstream ZLUDA's release TAG (e.g. v7-preview.21), unpatched, for "
                         "comparison; checked against GitHub's recorded SHA-256")
    ap.add_argument("--no-translator", action="store_true",
                    help="do not enable load-time SASS translation in the patched-ZLUDA matrix")
    a = ap.parse_args()
    root = Path(a.dir)
    dl = root / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    sz = seven_zip()
    py = sys.executable
    print("NVIDIA Audio Effects runtime (public redistributable)")
    for arch, name in AFX_FILES.items():
        try:
            exe = pins.installer(name, dl, a.nvidia_files)
        except pins.PinError as e:
            sys.exit(f"{e}. NVIDIA's installer must be exactly the pinned one (compat/pins.py).")
        x = pins.extracted(root / f"afx-{arch}-extracted", "nv/bin/NVAudioEffects.dll", exe, name,
                           lambda d, exe=exe: subprocess.run([sz, "x", "-y", f"-o{d}", str(exe)], check=True,
                                                            stdout=subprocess.DEVNULL))
        subprocess.run([py, str(HERE / "afx_harness.py"), "prepare", "--redist", str(x), "--out",
                        str(root / f"afx-{arch}")], check=True)
    print("NVIDIA sample (MIT)")
    sample = root / "sample"
    try:
        pins.check_sample(sample)
    except pins.PinError:
        if sample.exists():
            shutil.rmtree(sample)
        z = dl / f"Maxine-AFX-SDK-{pins.AFX_SAMPLE_COMMIT[:12]}.zip"
        if not z.exists():
            print(f"  downloading {pins.AFX_SAMPLE_ZIP}")
            with urllib.request.urlopen(urllib.request.Request(pins.AFX_SAMPLE_ZIP, headers=UA), timeout=300) as r, \
                    open(z, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
        shutil.move(str(root / f"Maxine-AFX-SDK-{pins.AFX_SAMPLE_COMMIT}"), str(sample))
        try:
            pins.check_sample(sample)
        except pins.PinError as e:
            z.unlink(missing_ok=True)
            sys.exit(f"the downloaded AFX sample does not match its pins: {e}")
    index = root / "trt104_index.json.gz"
    if not a.no_index and not index.exists():
        print("TensorRT 10.4.0 (for the kernel index only)")
        whl = pins.fetch(pins.TRT_WHEEL[1], dl / pins.TRT_WHEEL[0], pins.TRT_WHEEL[2])
        tdir = root / "trt104"
        with zipfile.ZipFile(whl) as zf:
            for m in zf.namelist():
                if m.endswith(("nvinfer_10.dll", "nvinfer_builder_resource_10.dll")):
                    zf.extract(m, tdir)
        dlls = [str(p) for p in tdir.rglob("*.dll")]
        subprocess.run([py, str(HERE / "kernel_index.py"), "build", *dlls, "--out", str(index)], check=True)
    zl = None
    if a.compare_upstream_zluda:
        print(f"ZLUDA {a.compare_upstream_zluda} (upstream release, for comparison)")
        zl = zluda_upstream(root / "zluda", a.compare_upstream_zluda)
    patched = Path(a.patched_zluda) if a.patched_zluda else None
    if patched is None and not a.no_patched:
        print("ZLUDA (pinned commit + this project's patch)")
        r = subprocess.run([py, str(HERE / "build_zluda_windows.py"), "--dir", str(root / "zluda-build")])
        if r.returncode == 0:
            patched = root / "zluda-build" / "zluda"
        else:
            print("patched build failed or tools missing; continuing with the upstream release only")
    if not os.environ.get("HIP_PATH"):
        print("\nWARNING: HIP_PATH is not set. ZLUDA needs a HIP SDK; for an RX 9070 XT use a recent "
              "therock-dist-windows-gfx120X nightly (see ZLUDA's docs/src/hip_sdk.md) and set HIP_PATH.")
    wav = sample / "samples" / "effects_demo" / "input_files" / "denoiser" / "48k" / "Fan_48k.wav"
    if zl is None and patched is None:
        sys.exit("no ZLUDA to run with: give --patched-zluda, or --compare-upstream-zluda <tag>")
    cmd = [py, str(HERE / "run_matrix.py"), "--zluda", str(zl or patched), "--runtime", str(root / "afx-ampere"),
           "--runtime-ada", str(root / "afx-ada"), "--demo", str(sample / "samples" / "effects_demo" / "effects_demo.exe"),
           "--input", str(wav), "--out", str(root / "results")]
    if index.exists():
        cmd += ["--index", str(index)]
    cmds = [cmd] if zl is not None else []
    if patched:
        pcmd = list(cmd)
        pcmd[pcmd.index("--zluda") + 1] = str(patched)
        pcmd[pcmd.index("--out") + 1] = str(root / "results-patched")
        if not a.no_translator:
            import translator
            pcmd += ["--sass-translator", str(translator.executable()),
                     "--sasslift-cache", str(root / "sasslift-cache")]
        cmds.append(pcmd)
    print("\nready. matrix command(s):")
    for c in cmds:
        print("  " + " ".join(f'"{x}"' if " " in x else x for x in c))
    if a.run:
        rc = 0
        for c in cmds:
            rc = subprocess.run(c).returncode or rc
        return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
