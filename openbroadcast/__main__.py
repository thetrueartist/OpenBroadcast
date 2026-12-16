"""Entry point.

  openbroadcast                 start the app
  openbroadcast --minimized     start in the tray
  openbroadcast --headless      run effects without a window (and the agent gateway, if enabled)
  openbroadcast --mcp-stdio     stdio <-> HTTP bridge for MCP clients
  openbroadcast --download-models
  openbroadcast --process FILE --effects noise_removal,background_blur [--out DIR]
  openbroadcast --selftest      quick environment report
  openbroadcast --worker-selftest   start the NVIDIA worker with its test stand-in (launch and transport)
  openbroadcast --setup-runtime afx set up NVIDIA's Audio Effects from OpenBroadcast's package, without
                                the window (NVIDIA's licence is shown; type "accept" to accept it)
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time


def _selftest() -> int:
    from .core import inference, models
    from .core.log import setup_logging
    setup_logging()
    from .branding import APP_VERSION
    rep = {"version": APP_VERSION, "python": sys.version.split()[0], "platform": sys.platform,
           "providers": inference.available_providers(), "backend": inference.describe_backend(),
           "adapters": inference.list_dml_adapters(), "models": {m.key: m.available for m in models.status()}}
    try:
        from .audio import devices as ad
        rep["audio_inputs"] = [d.name for d in ad.list_devices("input")]
        rep["audio_outputs"] = [d.name for d in ad.list_devices("output")]
        rep["virtual_mic"] = getattr(ad.virtual_mic_output(), "name", None)
    except Exception as e:  # noqa: BLE001
        rep["audio_error"] = str(e)
    try:
        from .video.camera import list_cameras
        rep["cameras"] = [c.name for c in list_cameras()]
    except Exception as e:  # noqa: BLE001
        rep["camera_error"] = str(e)
    # NVIDIA's original-model engine: the bindings must be packaged even though they are only
    # imported once the engine is chosen (a missing module here fails the build's smoke test)
    import importlib
    from . import nvidia
    from .core.state import StateStore
    s = StateStore(autosave=False).settings()          # the folders the setup chose, as the app uses them
    rep["nvidia_engine"] = {
        "modules": [m for m in ("afx", "vfx", "ar", "stack")
                    if importlib.import_module(f".nvidia.{m}", __package__)],
        "audio_runtime": str(nvidia.afx_runtime_dir(s.get("nvidia_afx_dir") or None) or ""),
        "video_runtime": str(nvidia.vfx_runtime_dir(s.get("nvidia_vfx_dir") or None) or ""),
        "ar_runtime": str(nvidia.ar_runtime_dir(s.get("nvidia_ar_dir") or None) or "")}
    # the bundled compatibility layer: ZLUDA and the translator executable, and whether the latter runs
    from .nvidia import runtime_env
    tr = runtime_env.translator_exe()
    comp = {"compat_dir": str(runtime_env.compat_dir()),
            "zluda": (runtime_env.zluda_dir() / "zluda.exe").is_file(),
            "translator": tr.is_file(), "gpu_vendor": runtime_env.gpu_vendor()}
    if tr.is_file():
        import subprocess
        try:
            r = subprocess.run([str(tr), "version"], capture_output=True, text=True, timeout=60,
                               creationflags=0x08000000 if sys.platform == "win32" else 0)
            comp["translator_version"] = r.stdout.strip() or r.stderr.strip()[-200:]
        except Exception as e:  # noqa: BLE001
            comp["translator_version"] = f"failed: {type(e).__name__}: {e}"
    try:                                     # the pinned NVIDIA builds the setup checks runtimes against
        from .setup import nvidia_runtimes
        comp["nvidia_builds"] = sum(len(v) for v in nvidia_runtimes.manifest().values())
    except Exception as e:  # noqa: BLE001
        comp["nvidia_builds"] = f"failed: {type(e).__name__}: {e}"
    try:                                              # the viewer for NVIDIA's licence PDF (setup)
        import PySide6.QtPdfWidgets  # noqa: F401
        comp["pdf_viewer"] = True
    except Exception as e:  # noqa: BLE001
        comp["pdf_viewer"] = f"failed: {type(e).__name__}: {e}"
    bundle = getattr(sys, "_MEIPASS", None)          # Microsoft's C++ runtime NVIDIA's libraries import
    comp["cpp_runtime"] = [n for n in nvidia.CPP_RUNTIME if bundle and os.path.isfile(os.path.join(bundle, n))]
    rep["compatibility_layer"] = comp
    print(json.dumps(rep, indent=2))
    return 0


def _worker_selftest() -> int:
    """Start the NVIDIA worker the way the app does and pass audio and a frame through it, with the
    worker's test stand-in instead of NVIDIA's runtimes: checks the process launch and the transport
    of an installed build. Not a test of NVIDIA's models or of any GPU."""
    import numpy as np
    from .nvidia.worker.client import AudioProxy, LaunchSpec, VideoProxy, WorkerClient, default_command
    rep: dict = {"command": default_command()}
    c = WorkerClient(LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1"}))
    try:
        rep["hello"] = c.start(timeout=120)
        a = AudioProxy(c, "noise_removal", "")
        x = np.linspace(-0.5, 0.5, 480, dtype=np.float32)
        t = time.perf_counter()
        y = a.process(x)
        rep["audio_ok"] = bool(np.allclose(y, x * 0.5))
        rep["audio_ms"] = round((time.perf_counter() - t) * 1000, 3)
        f = np.full((720, 1280, 3), 200, np.uint8)
        rep["video_ok"] = bool(np.array_equal(VideoProxy(c, "").denoise(f, 0.5), f // 2))
    except Exception as e:  # noqa: BLE001
        rep["error"] = f"{type(e).__name__}: {e}"
    finally:
        c.stop()
    print(json.dumps(rep, indent=2, default=str))
    return 0 if rep.get("audio_ok") and rep.get("video_ok") else 1


def _process_cli(args) -> int:
    from .core.log import setup_logging
    from .files.processor import FileProcessor
    setup_logging()
    fp = FileProcessor()
    effects = [{"effectId": e.strip()} for e in args.effects.split(",") if e.strip()]
    jobs = [fp.submit(os.path.abspath(p), effects, None, args.out) for p in args.process]
    while any(j.status in ("queued", "in_progress") for j in jobs):
        time.sleep(0.5)
        print("\r" + "  ".join(f"{os.path.basename(j.sourcePath)}: {j.status} {j.progress * 100:.0f}%" for j in jobs),
              end="", flush=True)
    print()
    for j in jobs:
        print(json.dumps(j.public()))
    return 0 if all(j.status == "completed" for j in jobs) else 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--worker-selftest"]:
        return _worker_selftest()
    if argv[:1] == ["--matrix-probe"]:
        # the hardware test's reading of RDNA4's matrix instruction layout, in a process of its own
        from .validation.matrix_probe import main as probe_main
        return probe_main(argv[1:])
    if argv[:1] == ["--nvidia-worker"]:
        # the NVIDIA worker process (openbroadcast/nvidia/worker), started by the app itself
        from .nvidia.worker.server import main as worker_main
        return worker_main(argv[1:])
    ap = argparse.ArgumentParser(prog="openbroadcast")
    ap.add_argument("--minimized", action="store_true")
    ap.add_argument("--launch-hidden", action="store_true", help="alias of --minimized")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--mcp-stdio", action="store_true")
    ap.add_argument("--download-models", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--setup-runtime", metavar="KIND", choices=["afx"])
    ap.add_argument("--process", nargs="+")
    ap.add_argument("--effects", default="noise_removal")
    ap.add_argument("--out", default=None)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)

    if args.mcp_stdio:
        from .gateway.server import run_stdio_bridge
        return run_stdio_bridge()
    if args.selftest:
        return _selftest()
    if args.setup_runtime:
        from .core.log import setup_logging
        setup_logging()
        from .setup.headless import setup_runtime
        return setup_runtime(args.setup_runtime)
    if args.download_models:
        from .core import models
        from .core.log import setup_logging
        setup_logging()

        def prog(k, d, t):
            print(f"\r{k}: {d / 1e6:.1f}/{t / 1e6:.1f} MB", end="", flush=True)
        res = models.ensure_all(progress=prog)
        print()
        for k, p in res.items():
            print(f"{k}: {'ok ' + str(p) if p else 'FAILED'}")
        return 0 if all(res.values()) else 1
    if args.process:
        return _process_cli(args)

    import logging
    from .core.log import setup_logging
    setup_logging(logging.DEBUG if args.debug else logging.INFO)
    from .core import backgrounds
    from .core.engine import Engine
    try:
        backgrounds.generate()
    except Exception:  # noqa: BLE001
        pass
    engine = Engine()
    from . import i18n
    i18n.load(engine.state.setting("language", "system"))

    if args.headless:
        engine.start()
        print(f"Running headless. Agent gateway: {engine.gateway.url if engine.gateway else 'disabled'}")
        stop = {"v": False}
        signal.signal(signal.SIGINT, lambda *a: stop.update(v=True))
        try:
            while not stop["v"]:
                time.sleep(0.5)
        finally:
            engine.stop()
        return 0

    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    from PySide6.QtWidgets import QApplication
    from .branding import APP_NAME, ORG_NAME
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    app.setQuitOnLastWindowClosed(False)
    from .ui import icons
    app.setWindowIcon(icons.app_icon())
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"{ORG_NAME}.{APP_NAME}")
        except Exception:  # noqa: BLE001
            pass
    engine.start()
    from .ui.main_window import MainWindow
    win = MainWindow(engine, start_minimized=args.minimized or args.launch_hidden
                     or engine.state.setting("start_minimized", False))
    signal.signal(signal.SIGINT, lambda *a: win.quit())
    code = app.exec()
    engine.stop()
    return code


if __name__ == "__main__":
    sys.exit(main())
