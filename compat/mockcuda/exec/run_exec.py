"""Run a program against NVIDIA's unmodified runtime with the executing mock driver under Wine.

    run_exec.py --runtime <dir> --harness <exe> --nvapi <nvapi64.dll> --out <dir outside the repository> \\
        [--timeout S] [--env K=V] -- <the program's arguments>

Kernels run on the CPU from ZLUDA's LLVM IR (../exec.c and builder.py). Writes harness_stdout.txt,
the driver log (run/mockcuda.log) and the builder log (run/mockcuda_dump/builder.log), and prints
the result steps a compat/maxine_harness program reports. --no-runtime-arg with --cwd runs NVIDIA's
effects_demo.exe from a prepared runtime folder.

This is a CPU simulation of the translated code, not a GPU run: see README.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
from common import WINE, winpath  # noqa: E402


def main() -> int:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nvapi", default=os.environ.get("NVAPI", ""),
                    help="ZLUDA's nvapi64.dll with this project's patch (../README.md); NVIDIA's GPU check needs it")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--no-runtime-arg", action="store_true", help="the program takes no runtime folder first")
    ap.add_argument("--cwd", default="", help="run the program from this folder (default: the run folder)")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    run = out / "run"
    if run.exists():
        shutil.rmtree(run)
    (run / "mockcuda_dump").mkdir(parents=True)
    common.build_driver(run)
    exe = run / Path(a.harness).name
    shutil.copy2(a.harness, exe)
    env = common.wine_env({"MOCKCUDA_LOG": winpath(run / "mockcuda.log"), "MOCKCUDA_DUMP": winpath(run / "mockcuda_dump")})
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    prefix = common.wine_prefix(env)
    if a.nvapi:
        common.install_nvapi(prefix, a.nvapi)
    builder = common.start_builder(run / "mockcuda_dump", run / "nvcuda.dll", out / "builder_stdout.txt")
    args = ([] if a.no_runtime_arg else [winpath(Path(a.runtime))]) + extra
    t0 = time.time()
    cwd = Path(a.cwd) if a.cwd else run
    if a.cwd:                                      # the driver must be found before any other nvcuda.dll
        shutil.copy2(run / "nvcuda.dll", cwd / "nvcuda.dll")
    try:
        # to files, not pipes: Wine's own processes inherit a pipe and keep it open after the program ends
        with open(out / "harness_stdout.txt", "w") as so, open(out / "harness_stderr.txt", "w") as se:
            p = subprocess.Popen([WINE, str(exe)] + args, cwd=cwd, env=env, stdout=so, stderr=se)
            try:
                rc = p.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                rc = "timeout"
                p.kill()
    finally:
        common.stop_builder(run / "mockcuda_dump", builder)
    stdout = (out / "harness_stdout.txt").read_text(errors="replace")
    log = (run / "mockcuda.log").read_text(errors="replace").splitlines() if (run / "mockcuda.log").exists() else []
    ex = collections.Counter()
    notable = []
    for line in log:
        f = line.split("\t")
        if len(f) > 3 and f[2] == "exec":
            ex[f[3]] += 1
            if f[3] in ("fault", "stuck", "shared_over_limit", "not_found", "load_failed", "no_entry", "args_size",
                        "launch_unresolved", "dpp_control", "max_dynamic_shared_refused", "gshared_unusable") \
                    or (f[3] in ("module", "kernel") and any(x.startswith("error") for x in f)):
                notable.append("\t".join(f[3:])[:400])
        if len(f) > 2 and f[2] == "UNIMPLEMENTED":
            notable.append("\t".join(f[2:])[:200])
    print(f"exit {rc} in {time.time() - t0:.0f} s; launches {sum(1 for l in log if chr(9) + 'launch' + chr(9) in l)}; exec {dict(ex)}")
    seen = set()
    for n in notable:
        if n not in seen:
            seen.add(n)
            print("  !", n)
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                st = json.loads(line)
            except ValueError:
                continue
            if st.get("ok") is False or st.get("step") in ("result", "outputs", "output", "matte", "stats"):
                print("  ", line[:600])
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
