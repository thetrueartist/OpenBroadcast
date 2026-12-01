# PyInstaller spec — build with:  pyinstaller --noconfirm openbroadcast.spec
import os
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs, collect_submodules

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
for pkg_dir in ("openbroadcast/assets", "openbroadcast/locales"):
    if os.path.isdir(pkg_dir):
        datas.append((pkg_dir, pkg_dir))
if os.path.isdir("vcam"):
    datas.append(("vcam", "vcam"))
if os.path.isdir("skills"):
    datas.append(("skills", "skills"))
hiddenimports += ["PySide6.QtSvg", "scipy.special._cdflib", "scipy.signal"]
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
