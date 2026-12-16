# PyInstaller spec — build with:  pyinstaller --noconfirm openbroadcast.spec
import os
from PyInstaller.utils.hooks import (collect_all, collect_data_files, collect_dynamic_libs, collect_submodules,
                                     copy_metadata)

datas, binaries, hiddenimports = [], [], []
for pkg in ("pyvirtualcam", "cv2_enumerate_cameras", "sounddevice", "_sounddevice_data", "soundfile",
            "_soundfile_data", "onnxruntime"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass
datas += collect_data_files("imageio_ffmpeg", include_py_files=False)
binaries += collect_dynamic_libs("imageio_ffmpeg")
if os.path.isdir("models"):
    datas.append(("models", "models"))
# every file of the package that is not Python code (tests/test_package_data.py checks none is left
# out): images and the bundled echo model, translations, and the SHA-256 of every file of NVIDIA's
# pinned runtime builds, which the setup and the hardware test check runtimes against
PACKAGE_DATA = ["openbroadcast/assets", "openbroadcast/locales", "openbroadcast/setup/nvidia_runtimes.json"]
#: present only where optional models were downloaded, never in a fresh checkout
OPTIONAL_PACKAGE_DATA = ["openbroadcast/assets"]
for item in PACKAGE_DATA:
    if os.path.isdir(item):
        datas.append((item, item))
    elif os.path.isfile(item):
        datas.append((item, os.path.dirname(item)))
    elif item not in OPTIONAL_PACKAGE_DATA:
        raise SystemExit(f"{item} is missing: the installed app needs it")
if os.path.isdir("vcam"):
    datas.append(("vcam", "vcam"))
if os.path.isdir("skills"):
    datas.append(("skills", "skills"))
# the compatibility layer for NVIDIA's runtimes on AMD GPUs: the patched ZLUDA (CI's zluda-windows
# build) and the translator executable (the pinned build in translator/). The app finds them in
# compat/ (openbroadcast/nvidia/runtime_env.py); CI fails the build if either is missing.
for sub in ("zluda", "sasslift"):
    src = os.path.join("build", "compat", sub)
    if os.path.isdir(src):
        datas.append((src, os.path.join("compat", sub)))
    elif os.environ.get("OPENBROADCAST_REQUIRE_COMPAT"):
        raise SystemExit(f"{src} is missing: the installer must carry the compatibility layer")
# the hardware test's clean speech reference (CC BY 4.0, attribution in LICENSE)
datas.append((os.path.join("compat", "testdata", "vctk_clean_48k.wav"), "testdata"))
# the hardware test's matrix instruction probe (this project's own kernels, compat/matrix_probe)
datas.append((os.path.join("compat", "matrix_probe", "matrix_probe_gfx1201.co"), "testdata"))
# licences: ours, the notices, and each bundled package's metadata folder, which holds its licence files
datas += [("LICENSE", "."), ("THIRD_PARTY_NOTICES.md", ".")]
for dist in ("numpy", "scipy", "PySide6", "PySide6-Essentials", "PySide6-Addons", "shiboken6", "pyvirtualcam",
             "opencv-python", "opencv-python-headless", "onnxruntime", "onnxruntime-directml", "sounddevice",
             "soundfile", "imageio-ffmpeg", "cv2-enumerate-cameras"):
    try:
        datas += copy_metadata(dist)
    except Exception:   # not installed on this platform
        pass
hiddenimports += ["PySide6.QtSvg", "PySide6.QtPdf", "PySide6.QtPdfWidgets", "scipy.special._cdflib", "scipy.signal"]
# every OpenBroadcast module, including the NVIDIA engine bindings, which are imported lazily.
# The spec runs without the checkout on sys.path, where collect_submodules finds nothing.
import sys
sys.path.insert(0, os.path.abspath("."))
_ours = collect_submodules("openbroadcast")
assert "openbroadcast.nvidia.stack" in _ours, "openbroadcast's modules were not found"
hiddenimports += _ours

a = Analysis(["launcher.py"], pathex=["."], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports, excludes=["tkinter", "matplotlib", "PyQt5", "PyQt6", "IPython"],
             noarchive=False)
pyz = PYZ(a.pure)
icon = "installer/openbroadcast.ico" if os.path.exists("installer/openbroadcast.ico") else None
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="OpenBroadcast", console=False, icon=icon,
          version=None, upx=False)
# console helper for --mcp-stdio / --selftest / --process (stdout must work)
exe_cli = EXE(pyz, a.scripts, [], exclude_binaries=True, name="OpenBroadcastCLI", console=True, icon=icon,
              upx=False)
coll = COLLECT(exe, exe_cli, a.binaries, a.datas, strip=False, upx=False, name="OpenBroadcast")
