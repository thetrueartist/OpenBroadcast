"""Start OpenBroadcast through the patched ZLUDA, with NVIDIA's runtimes from the hardware test.

    python compat\\run_app_with_zluda.py --dir C:\\maxine

Run the hardware test (compat/amd_validation.py) with the same --dir first: it fetches the patched
ZLUDA and NVIDIA's public Audio Effects, Video Effects and AR runtimes into that folder. This script
then starts the app under ZLUDA with:

  * the load-time translator for NVIDIA's SASS-only kernels (ZLUDA_SASS_TRANSLATOR, with the pinned
    nvdisasm), logging to <dir>\\logs\\app_translator.jsonl;
  * ZLUDA_CC=8.6, so NVIDIA's runtimes pick their Ampere code, which the translator handles;
  * the runtime folders, so Settings > AI processing only needs "NVIDIA Maxine (original models)"
    chosen as the audio and video engine. Each effect's card then says which engine runs it.

Nothing is downloaded or built here; --dry-run prints the command and environment.

Developer tool only. The app loads NVIDIA's DLLs from the folders this script names in the
environment, as given; a folder at the root of a drive (C:\\maxine) can be changed by every user
of the computer, so use it only on a computer where no one else can sign in. The installed app's
setup copies a checked runtime into the user's own folder instead.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def runtime_folders(root: Path) -> dict[str, str]:
    """The NVIDIA runtime folders the hardware test lays out under --dir, as the app's variables."""
    out = {}
    for var, rel in (("OPENBROADCAST_NVIDIA_AFX", "maxine/afx-ampere"),
                     ("OPENBROADCAST_NVIDIA_VFX", "video/vfx"),
                     ("OPENBROADCAST_NVIDIA_AR", "video/ar")):
        if (root / rel / "models").is_dir():
            out[var] = str(root / rel)
    return out


def app_env(root: Path, nvdisasm: Path) -> dict[str, str]:
    import translator
    env = translator.hook_env(nvdisasm, root / "logs" / "app_translator.jsonl")
    env.update({"ZLUDA_CC": "8.6", "PYTHONPATH": str(HERE.parent)})
    env.update(runtime_folders(root))
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="C:\\maxine" if os.name == "nt" else "./amd-validation")
    ap.add_argument("--zluda", default="", help="a patched ZLUDA folder, instead of the one under --dir")
    ap.add_argument("--accept-zluda-mismatch", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = Path(a.dir).resolve()
    from zluda_fetch import ZludaError, locate
    try:
        zluda, how = locate(root, a.zluda, allow_build=False, allow_download=False,
                            accept_mismatch=a.accept_zluda_mismatch)
    except ZludaError as e:
        print(f"patched ZLUDA: {e}\nRun `python compat\\amd_validation.py --dir {root}` first.", file=sys.stderr)
        return 1
    import translator
    env = app_env(root, translator.fetch_nvdisasm(root / "sasslift-cache", quiet=False))
    (root / "logs").mkdir(parents=True, exist_ok=True)
    missing = [v for v in ("OPENBROADCAST_NVIDIA_AFX", "OPENBROADCAST_NVIDIA_VFX", "OPENBROADCAST_NVIDIA_AR")
               if v not in env]
    cmd = [str(zluda / "zluda.exe"), "--", sys.executable, "-m", "openbroadcast"]
    print(f"ZLUDA: {zluda} ({how})")
    for k, v in sorted(env.items()):
        print(f"  {k}={v}")
    if missing:
        print("not found under --dir (the hardware test downloads them): " + ", ".join(missing))
    print("  $ " + " ".join(cmd), flush=True)
    if a.dry_run:
        return 0
    if os.name != "nt":
        print("ZLUDA's zluda.exe launcher is Windows-only", file=sys.stderr)
        return 1
    return subprocess.run(cmd, cwd=HERE.parent, env=dict(os.environ, **env)).returncode


if __name__ == "__main__":
    sys.exit(main())
