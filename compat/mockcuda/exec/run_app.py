"""Run OpenBroadcast's own NVIDIA path against NVIDIA's unmodified runtimes, with the executing
mock driver, under Wine.

    run_app.py --python <Windows Python folder> --out <dir outside the repository>
               [--vfx <runtime>] [--ar <runtime>] [--afx <runtime>] [--crt <folder with ucrtbase.dll>]
               [--timeout S] -- [app_probe.py arguments]

run_exec.py runs a harness program; this runs the application: its worker process, the bindings
the worker loads NVIDIA's libraries with, the proxies and the video runner, and the hardware
test's stages (app_probe.py). A fault in the application's use of NVIDIA's runtimes shows here as
it would on a GPU: 1.1.19 set a model folder on BackgroundBlur, which has none, and that was only
seen on hardware because nothing here ran the application.

The Windows Python is a folder with python.exe: python.org's embeddable package for the version
the application is built with, with numpy, opencv-python and scipy for win_amd64 unpacked into
Lib\\site-packages (pip download --platform win_amd64 --only-binary=:all:). numpy needs Microsoft's
C runtime, which Wine's does not fully provide: --crt names a folder with ucrtbase.dll and the
api-ms-win-crt DLLs (the pinned translator's _internal folder has them), copied beside python.exe.

Kernels run on a CPU from ZLUDA's LLVM IR, as in run_exec.py: this is not a GPU run.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
from common import WINE, winpath  # noqa: E402

REPO = HERE.parents[2]
FAULTS = ("fault", "stuck", "shared_over_limit", "not_found", "load_failed", "no_entry", "args_size",
          "launch_unresolved", "dpp_control", "max_dynamic_shared_refused", "gshared_unusable")


def prepare_python(folder: Path, crt: str) -> Path:
    exe = folder / "python.exe"
    if not exe.is_file():
        sys.exit(f"no python.exe in {folder}")
    pth = next(iter(folder.glob("python3*._pth")), None)
    if pth is None:
        sys.exit(f"{folder} is not an embeddable Python (no python3*._pth)")
    zipname = pth.name.replace("._pth", ".zip")
    paths = f"{zipname}\n.\nLib\\site-packages\n{winpath(REPO)}\nimport site\n"
    if pth.read_text() != paths:
        pth.write_text(paths)
    if crt:
        for f in list(Path(crt).glob("ucrtbase.dll")) + list(Path(crt).glob("api-ms-win-crt-*.dll")):
            shutil.copy2(f, folder / f.name)
    return exe


def summarise(log: Path) -> tuple[int, dict, list]:
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    ex, notable = collections.Counter(), []
    for line in lines:
        f = line.split("\t")
        if len(f) > 3 and f[2] == "exec":
            ex[f[3]] += 1
            if f[3] in FAULTS or (f[3] in ("module", "kernel") and any(x.startswith("error") for x in f)):
                notable.append("\t".join(f[3:])[:400])
        if len(f) > 2 and f[2] == "UNIMPLEMENTED":
            notable.append("\t".join(f[2:])[:200])
    return sum(1 for l in lines if "\tlaunch\t" in l), dict(ex), list(dict.fromkeys(notable))


def _copy(src, path: Path) -> None:
    with open(path, "wb") as f:
        for chunk in iter(lambda: src.read1(65536), b""):
            f.write(chunk)
            f.flush()


def main() -> int:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", required=True, help="folder of a Windows Python (see the module's text)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vfx", default="")
    ap.add_argument("--ar", default="")
    ap.add_argument("--afx", default="")
    ap.add_argument("--crt", default="")
    ap.add_argument("--nvapi", default=os.environ.get("NVAPI", ""))
    ap.add_argument("--timeout", type=int, default=6 * 3600)
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    if REPO in out.parents or out == REPO:
        sys.exit("--out must be outside the repository: the run holds code derived from NVIDIA's")
    run = out / "run"
    if run.exists():
        shutil.rmtree(run)
    (run / "mockcuda_dump").mkdir(parents=True)
    python = prepare_python(Path(a.python).resolve(), a.crt)
    common.build_driver(run)
    # The worker finds the driver beside python.exe. Put there under another name and renamed: a
    # worker of another run that has this folder's driver loaded keeps its own file (written over
    # in place, that worker dies with no exit code the moment it touches a page of it).
    beside = python.parent / f"nvcuda.dll.{os.getpid()}"
    shutil.copy2(run / "nvcuda.dll", beside)
    os.replace(beside, python.parent / "nvcuda.dll")
    env = common.wine_env({"MOCKCUDA_LOG": winpath(run / "mockcuda.log"), "MOCKCUDA_DUMP": winpath(run / "mockcuda_dump"), "MOCKCUDA_DUMP_PER_PROCESS": "1",
                           "WINEDLLOVERRIDES": "ucrtbase=n,b", "PYTHONUNBUFFERED": "1"})
    for kind, folder in (("AFX", a.afx), ("VFX", a.vfx), ("AR", a.ar)):
        if folder:
            env[f"OPENBROADCAST_NVIDIA_{kind}"] = winpath(Path(folder))
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    prefix = common.wine_prefix(env)
    if a.nvapi:
        common.install_nvapi(prefix, a.nvapi)
    builder = common.start_builder(run / "mockcuda_dump", run / "nvcuda.dll", out / "builder_stdout.txt")
    args = [str(HERE / "app_probe.py"), "--out", winpath(out)]
    for i, x in enumerate(extra):                  # a file given after --input is a path on this side
        args.append(winpath(Path(x)) if i and extra[i - 1] == "--input" else x)
    t0 = time.time()
    try:
        # Through pipes: a Windows Python under Wine does not start with its output in a file of
        # this side. Threads copy them, and are not waited for after the program ends, because
        # Wine's own processes inherit a pipe and keep it open.
        p = subprocess.Popen([WINE, str(python)] + args, cwd=run, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        copies = [threading.Thread(target=_copy, args=(src, out / name), daemon=True)
                  for src, name in ((p.stdout, "probe_stdout.txt"), (p.stderr, "probe_stderr.txt"))]
        for t in copies:
            t.start()
        try:
            rc = p.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            rc = "timeout"
            p.kill()
            # the worker is a Windows process of its own: end what this run left in the prefix
            subprocess.run([str(Path(WINE).with_name("wineserver")), "-k"], env=env, check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for t in copies:
            t.join(timeout=5)
    finally:
        common.stop_builder(run / "mockcuda_dump", builder)
    launches, ex, notable = summarise(run / "mockcuda.log")
    print(f"exit {rc} in {time.time() - t0:.0f} s; launches {launches}; exec {ex}")
    for n in notable:
        print("  !", n)
    for line in (out / "probe_stdout.txt").read_text(errors="replace").splitlines():
        if line.startswith("{"):
            try:
                st = json.loads(line)
            except ValueError:
                continue
            print("  ", json.dumps(st)[:900])
    return 0 if rc == 0 and not notable else 1


if __name__ == "__main__":
    sys.exit(main())
