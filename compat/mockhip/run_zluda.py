"""Run a program against NVIDIA's unmodified runtime through the patched ZLUDA build itself, with
AMD's HIP runtime replaced by mockhip (no GPU), under Wine.

    run_zluda.py --zluda <unpacked zluda-openbroadcast-win64.zip> --translator <unpacked sasslift-win64.zip> \\
        --nvdisasm <nvdisasm.exe> --runtime <dir> --harness <exe> --out <dir outside the repository> \\
        [--timeout S] [--env K=V] -- <the program's arguments>

    run_zluda.py --zluda ... --translator ... --nvdisasm ... --app <Windows Python folder> \\
        [--vfx <dir>] [--ar <dir>] [--afx <dir>] [--cache <dir>] --out <dir> -- <app_probe.py's arguments>

The second form runs OpenBroadcast's own worker, proxies and video runner instead of a harness
(../mockcuda/exec/app_probe.py; the Windows Python is the one run_app.py describes). --cache keeps
the translator's cache folder between runs: a second run then shows what is translated again and
what ZLUDA's hook reuses (the translator's log counts "reused").

What runs for real: NVIDIA's runtime, ZLUDA's nvcuda.dll as it ships (its module loader, its
compiler, the shared-memory variants, stream capture), and the translator executable ZLUDA starts
for NVIDIA's machine code. What does not: AMD's runtime and the GPU. mockhip answers each HIP call
with what hipamd 7.1 would answer and executes no kernel, so the program's output is meaningless;
the result is the log: every code object ZLUDA built, every kernel it looked up and launched, and
any call AMD's runtime would refuse or not survive.

Prints a summary and exits 0 when the program ended normally and the log has no "fatal" and no
unexpected "refused" line. Three refusals are how ZLUDA finds something out, and are not counted:
the look-up of a kernel's `__gshared` variant in a module that has none; the look-up of a kernel in
the empty code object that stands for a module translated kernel by kernel, when the kernel is then
found in a code object of its own; and a shared-memory size HIP will not take for a kernel whose
variant ZLUDA has.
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
sys.path.insert(0, str(HERE.parent / "mockcuda" / "exec"))
import common  # noqa: E402
from common import WINE, winpath  # noqa: E402


def build_mock(out: Path) -> Path:
    subprocess.run(["x86_64-w64-mingw32-gcc", "-O2", "-shared", "-o", str(out / "amdhip64_7.dll"), str(HERE / "mockhip.c"),
                    "-static-libgcc"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out / "amdhip64_7.dll"


def summarise(log: Path) -> dict:
    """Counts, and the lines that matter, of a mockhip log."""
    c: collections.Counter = collections.Counter()
    refused, fatal, captures, launches = [], [], [], collections.Counter()
    lines = [line.split("\t") for line in (log.read_text(errors="replace").splitlines() if log.exists() else [])]
    # each process that used the runtime begins with a `process` line; a kernel found in one process
    # says nothing about a look-up in another
    starts = [i for i, f in enumerate(lines) if len(f) > 2 and f[2] == "process"]
    found_in = {}
    for begin, end in zip([0] + starts, starts + [len(lines)]):
        names = {f[4] for f in lines[begin:end] if len(f) > 4 and f[2] == "function"}
        found_in.update(dict.fromkeys(range(begin, end), names))
    for at, f in enumerate(lines):
        if len(f) < 3:
            continue
        found = found_in[at]
        c[f[2]] += 1
        if f[2] == "refused":
            name = f[6] if f[3] == "hipModuleGetFunction" and len(f) > 6 else f[5] if f[3] == "hipFuncSetAttribute" and len(f) > 5 else ""
            expected = (f[3] == "hipModuleGetFunction" and (name.endswith("__gshared") or name in found)) \
                or (f[3] == "hipFuncSetAttribute" and name + "__gshared" in found)
            c["probe" if expected else "refusal"] += 1
            if not expected:
                refused.append("\t".join(f[3:])[:300])
        elif f[2] == "fatal":
            fatal.append("\t".join(f[3:])[:400])
        elif f[2] == "capture_end":
            captures.append("\t".join(f[3:]))
        elif f[2] == "launch" and len(f) > 4:
            launches[f[4].split(" ")[0]] += 1
    return {"modules": c["module"], "functions": c["function"], "launches": c["launch"], "kernels_launched": len(launches),
            "captures": captures, "graph_launches": c["graph_launch"], "capture_joins": c["capture_join"],
            "refused": refused, "fatal": fatal, "probes": c["probe"], "not_modelled": c["not_modelled"],
            "processes": c["process"]}


def main() -> int:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zluda", required=True, help="the unpacked ZLUDA build (nvcuda.dll, nvapi64.dll, ...)")
    ap.add_argument("--translator", required=True, help="the unpacked translator build (sasslift.exe)")
    ap.add_argument("--nvdisasm", required=True, help="NVIDIA's nvdisasm.exe, which the translator runs")
    ap.add_argument("--runtime", default="")
    ap.add_argument("--harness", default="")
    ap.add_argument("--app", default="", help="a Windows Python folder: run the application's own path (app_probe.py)")
    ap.add_argument("--vfx", default="")
    ap.add_argument("--ar", default="")
    ap.add_argument("--afx", default="")
    ap.add_argument("--cache", default="", help="the translator's cache folder, kept between runs (default: a new one)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--no-runtime-arg", action="store_true", help="the program takes no runtime folder first")
    ap.add_argument("--cwd", default="", help="run the program from this folder (default: the run folder)")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args(argv)
    if bool(a.app) == bool(a.harness):
        ap.error("one of --harness (with --runtime) and --app")
    out = Path(a.out).resolve()
    run = out / "run"
    if run.exists():
        shutil.rmtree(run)
    (run / "hip_dump").mkdir(parents=True)
    cache = Path(a.cache).resolve() if a.cache else run / "translator_cache"
    cache.mkdir(parents=True, exist_ok=True)
    zluda = Path(a.zluda)
    build_mock(run)
    for name in ("nvcuda.dll", "nvml.dll"):
        shutil.copy2(zluda / name, run / name)
    if a.app:
        import run_app
        exe = run_app.prepare_python(Path(a.app).resolve(), str(Path(a.translator) / "_internal"))
        for name in ("nvcuda.dll", "nvml.dll", "amdhip64_7.dll"):     # the worker finds them beside python.exe
            shutil.copy2(run / name, exe.parent / name)
    else:
        exe = run / Path(a.harness).name
        shutil.copy2(a.harness, exe)
    # Wine's own C runtime lacks functions the translator's NumPy calls (crealf), which ends the
    # translator for some kernels. The translator carries Microsoft's, as PyInstaller packs it: a
    # copy of the translator with that runtime next to the executable, and Wine told to prefer it.
    translator = run / "translator"
    shutil.copytree(a.translator, translator)
    for dll in list((translator / "_internal").glob("ucrtbase.dll")) + list((translator / "_internal").glob("api-ms-win-crt-*.dll")):
        shutil.copy2(dll, translator / dll.name)
    env = common.wine_env({
        "WINEDLLOVERRIDES": "ucrtbase=n,b",
        "ZLUDA_CC": "8.6",
        "ZLUDA_SASS_PYTHON": winpath(translator / "sasslift.exe"),
        "ZLUDA_SASS_TRANSLATOR": "translate",
        "ZLUDA_SASS_TRANSLATOR_LOG": winpath(run / "translator.jsonl"),
        "SASSLIFT_CACHE_DIR": winpath(cache),
        "SASSLIFT_NVDISASM": winpath(Path(a.nvdisasm)),
        "MOCKHIP_LOG": winpath(run / "mockhip.log"),
        "MOCKHIP_DUMP": winpath(run / "hip_dump"),
    })
    env.pop("MOCKCUDA_EXEC", None)
    for kind, folder in (("AFX", a.afx), ("VFX", a.vfx), ("AR", a.ar)):
        if folder:
            env[f"OPENBROADCAST_NVIDIA_{kind}"] = winpath(Path(folder))
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    prefix = common.wine_prefix(env)
    common.install_nvapi(prefix, zluda / "nvapi64.dll")
    cwd = Path(a.cwd) if a.cwd else run
    if a.cwd:                                      # ZLUDA and the mock must be found before any other copy
        for name in ("nvcuda.dll", "nvml.dll", "amdhip64_7.dll"):
            shutil.copy2(run / name, cwd / name)
    t0 = time.time()
    if a.app:
        # through pipes: a Windows Python under Wine does not start with its output in a file (run_app.py)
        import threading
        args = [str(HERE.parent / "mockcuda" / "exec" / "app_probe.py"), "--out", winpath(out)]
        args += [winpath(Path(x)) if i and extra[i - 1] == "--input" else x for i, x in enumerate(extra)]
        env["PYTHONUNBUFFERED"] = "1"
        p = subprocess.Popen([WINE, str(exe)] + args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        copies = [threading.Thread(target=run_app._copy, args=(src, out / name), daemon=True)
                  for src, name in ((p.stdout, "harness_stdout.txt"), (p.stderr, "harness_stderr.txt"))]
        for t in copies:
            t.start()
        try:
            rc = p.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            rc = "timeout"
            p.kill()
            subprocess.run([str(Path(WINE).with_name("wineserver")), "-k"], env=env, check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for t in copies:
            t.join(timeout=5)
    else:
        args = ([] if a.no_runtime_arg else [winpath(Path(a.runtime))]) + extra
        with open(out / "harness_stdout.txt", "w") as so, open(out / "harness_stderr.txt", "w") as se:
            p = subprocess.Popen([WINE, str(exe)] + args, cwd=cwd, env=env, stdout=so, stderr=se)
            try:
                rc = p.wait(timeout=a.timeout)
            except subprocess.TimeoutExpired:
                rc = "timeout"
                p.kill()
    s = summarise(run / "mockhip.log")
    stderr = (out / "harness_stderr.txt").read_text(errors="replace")
    crash = next((l.strip() for l in stderr.splitlines() if "Unhandled exception" in l or "Unhandled page fault" in l), "")
    if crash:                                      # Wine's debugger ends the process with 0
        rc = "crash"
        s["fatal"].append("the program crashed: " + crash[:200])
    s["exit"] = rc
    s["seconds"] = round(time.time() - t0)
    translator = collections.Counter()
    tl = run / "translator.jsonl"
    for line in tl.read_text(errors="replace").splitlines() if tl.exists() else []:
        try:
            translator[str(json.loads(line).get("status", "?"))] += 1
        except ValueError:
            translator["text"] += 1
    s["translator"] = dict(translator)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(f"exit {rc} in {s['seconds']} s; {s['processes']} processes; code objects {s['modules']}; kernels looked up {s['functions']}; launches {s['launches']} "
          f"({s['kernels_launched']} kernels); captures {len(s['captures'])}, {s['capture_joins']} joins; graph launches {s['graph_launches']}; "
          f"translator {s['translator']}")
    for kind in ("fatal", "refused"):
        seen = collections.Counter(s[kind])
        for line, n in seen.most_common(40):
            print(f"  {kind}{' x' + str(n) if n > 1 else ''}: {line}")
    for c in s["captures"][:6]:
        print("  capture:", c)
    stdout = (out / "harness_stdout.txt").read_text(errors="replace")
    steps_failed = 0
    for line in stdout.splitlines():
        if line.startswith("{"):
            try:
                st = json.loads(line)
            except ValueError:
                continue
            steps_failed += st.get("ok") is False
            if st.get("ok") is False or st.get("step") == "result" or a.app:
                print("  ", line[:400])
    return 0 if rc == 0 and not steps_failed and not s["fatal"] and not s["refused"] else 1


if __name__ == "__main__":
    sys.exit(main())
