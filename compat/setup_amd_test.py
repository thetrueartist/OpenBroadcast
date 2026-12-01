"""Fetch and lay out everything the AMD test matrix needs, from public sources (Windows).

    python compat\\setup_amd_test.py --dir C:\\maxine            # download + prepare
    python compat\\setup_amd_test.py --dir C:\\maxine --run      # ...then run the whole matrix

What it fetches (all public, nothing requires an account):
  * NVIDIA Audio Effects 1.6.1.2 runtime installers for Ampere and Ada, from NVIDIA's Broadcast
    Download Center. They are extracted with 7-Zip, never executed. To use copies you already
    have, pass --nvidia-files DIR with the two installers in it; nothing is downloaded then.
    Either way they are NVIDIA's files under NVIDIA's licence, and stay under --dir.
  * NVIDIA's MIT-licensed Maxine AFX sample (prebuilt effects_demo.exe and sample WAVs).
  * TensorRT 10.4.0 for Windows from NVIDIA's PyPI index (the exact build the runtime bundles), used
    only to build a kernel-name index for kernel_index.py.
  * The newest ZLUDA release for Windows from GitHub.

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
AFX = "https://international.download.nvidia.com/Windows/broadcast/sdk/AFX/"
AFX_FILES = {"ampere": "2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe",
             "ada": "2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ada.exe"}
SAMPLE_ZIP = "https://github.com/NVIDIA-Maxine/Maxine-AFX-SDK/archive/refs/heads/main.zip"
TRT_INDEX = "https://pypi.nvidia.com/tensorrt-cu12-libs/"
TRT_WHEEL = "tensorrt_cu12_libs-10.4.0-py2.py3-none-win_amd64.whl"
ZLUDA_RELEASES = "https://api.github.com/repos/vosen/ZLUDA/releases?per_page=15"
UA = {"User-Agent": "openbroadcast-compat-test"}


def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  have {dest.name}")
        return dest
    print(f"  downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)
    return dest


def seven_zip() -> str:
    for c in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if c and Path(c).exists():
            return c
    sys.exit("7-Zip not found: install it from https://www.7-zip.org/ (needed to unpack NVIDIA's installers "
             "without running them)")


def trt_wheel_url() -> str:
    import re
    html = urllib.request.urlopen(urllib.request.Request(TRT_INDEX, headers=UA), timeout=60).read().decode()
    m = re.search(r'href="([^"]*' + re.escape(TRT_WHEEL) + r'[^"]*)"', html)
    if not m:
        sys.exit("TensorRT 10.4.0 wheel not found on NVIDIA's index")
    href = m.group(1)
    return href if href.startswith("http") else TRT_INDEX + href


def zluda_latest(dest_dir: Path) -> Path:
    if (dest_dir / "zluda.exe").exists():
        print(f"  have ZLUDA in {dest_dir}")
        return dest_dir
    rel = json.loads(urllib.request.urlopen(urllib.request.Request(ZLUDA_RELEASES, headers=UA), timeout=60).read())
    for r in rel:
        for asset in r.get("assets", []):
            n = asset["name"].lower()
            if n.endswith(".zip") and "win" in n:
                z = fetch(asset["browser_download_url"], dest_dir.parent / asset["name"])
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(dest_dir.parent / "zluda_unpacked")
                exe = next((p for p in (dest_dir.parent / "zluda_unpacked").rglob("zluda.exe")), None)
                if not exe:
                    continue
                if dest_dir.exists():
                    shutil.rmtree(dest_dir)
                shutil.copytree(exe.parent, dest_dir)
                (dest_dir / "_release.txt").write_text(f"{r.get('tag_name')} {asset['name']}\n")
                print(f"  ZLUDA {r.get('tag_name')} -> {dest_dir}")
                return dest_dir
    sys.exit("no Windows ZLUDA release asset found; download one from https://github.com/vosen/ZLUDA/releases "
             f"and unpack it to {dest_dir}")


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
        supplied = Path(a.nvidia_files) / name if a.nvidia_files else None
        if supplied and supplied.exists():
            exe = dl / name
            if not exe.exists():
                shutil.copy2(supplied, exe)
            print(f"  using supplied {name}")
        else:
            exe = fetch(AFX + name, dl / name)
        x = root / f"afx-{arch}-extracted"
        if not (x / "nv" / "bin" / "NVAudioEffects.dll").exists():
            subprocess.run([sz, "x", "-y", f"-o{x}", str(exe)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([py, str(HERE / "afx_harness.py"), "prepare", "--redist", str(x), "--out",
                        str(root / f"afx-{arch}")], check=True)
    print("NVIDIA sample (MIT)")
    sample = root / "sample"
    if not (sample / "samples" / "effects_demo" / "effects_demo.exe").exists():
        z = fetch(SAMPLE_ZIP, dl / "Maxine-AFX-SDK-main.zip")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
        shutil.move(str(root / "Maxine-AFX-SDK-main"), str(sample))
    index = root / "trt104_index.json.gz"
    if not a.no_index and not index.exists():
        print("TensorRT 10.4.0 (for the kernel index only)")
        whl = fetch(trt_wheel_url(), dl / TRT_WHEEL)
        tdir = root / "trt104"
        with zipfile.ZipFile(whl) as zf:
            for m in zf.namelist():
                if m.endswith(("nvinfer_10.dll", "nvinfer_builder_resource_10.dll")):
                    zf.extract(m, tdir)
        dlls = [str(p) for p in tdir.rglob("*.dll")]
        subprocess.run([py, str(HERE / "kernel_index.py"), "build", *dlls, "--out", str(index)], check=True)
    print("ZLUDA (upstream release)")
    zl = zluda_latest(root / "zluda")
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
    cmd = [py, str(HERE / "run_matrix.py"), "--zluda", str(zl), "--runtime", str(root / "afx-ampere"),
           "--runtime-ada", str(root / "afx-ada"), "--demo", str(sample / "samples" / "effects_demo" / "effects_demo.exe"),
           "--input", str(wav), "--out", str(root / "results")]
    if index.exists():
        cmd += ["--index", str(index)]
    cmds = [cmd]
    if patched:
        pcmd = list(cmd)
        pcmd[pcmd.index("--zluda") + 1] = str(patched)
        pcmd[pcmd.index("--out") + 1] = str(root / "results-patched")
        if not a.no_translator:
            pcmd += ["--sass-translator", str(HERE / "sasslift" / "translate_module.py"),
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
