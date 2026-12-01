"""Run a Video Effects or AR harness against the mock CUDA driver under Wine.

The audio runner (run_mock.py) drives NVIDIA's prebuilt effects_demo.exe. The VFX and AR SDKs
ship their samples as source only, so this runs the project's own harnesses
(compat/maxine_harness) instead, with NVIDIA's unmodified runtime loaded from the folder the
installer was extracted to.

    python compat/mockcuda/run_mock_maxine.py --runtime <extracted VFX or AR folder> \\
        --harness <vfx_harness.exe | ar_harness.exe> --nvapi <patched nvapi64.dll> \\
        --out <work dir outside the repository> -- <harness arguments after the runtime dir>

Writes harness_stdout.txt, summary.json and summary.md under --out. As with the audio run,
kernel launches are recorded and skipped, so output values are meaningless; what it shows is
what NVIDIA's runtime asks of the driver. The module dump stays under --out and must not be
shared or committed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_mock import WINE, build_mock, parse_log, wine_env  # noqa: E402


def winpath(p: Path) -> str:
    return "Z:" + str(p.resolve()).replace("/", "\\")


def harness_steps(stdout: str) -> list[dict]:
    steps = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                steps.append(json.loads(line))
            except ValueError:
                pass
    return steps


def render_md(s: dict) -> str:
    lines = [f"# Mock run: {s['harness']} {' '.join(s['args'])}", "",
             f"exit code {s['exit_code']}", "", "| step | ok | detail |", "|---|---|---|"]
    for st in s["steps"]:
        detail = {k: v for k, v in st.items() if k not in ("step", "ok")}
        lines.append(f"| {st['step']} | {st.get('ok')} | {json.dumps(detail)[:160]} |")
    log = s.get("log", {})
    lines += ["", "## Driver log", "", "```", json.dumps({k: v for k, v in log.items()
                                                          if not isinstance(v, (list, dict))}, indent=1), "```"]
    return "\n".join(lines) + "\n"


def main() -> int:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runtime", required=True, help="extracted VFX or AR redistributable folder")
    ap.add_argument("--harness", required=True, help="vfx_harness.exe or ar_harness.exe")
    ap.add_argument("--nvapi", default="", help="nvapi64.dll to install in the prefix's System32")
    ap.add_argument("--cc", default="86")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="", help="Wine prefix to reuse (default: <out>/prefix)")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--winedebug", default="", help="WINEDEBUG channels for diagnosing a crash, "
                    "e.g. +loaddll,+seh (written to harness_stderr.txt)")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    run = out / "run"
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    prefix = Path(a.prefix).resolve() if a.prefix else out / "prefix"
    exe = run / Path(a.harness).name
    shutil.copy2(a.harness, exe)
    build_mock(run)
    if not (prefix / "system.reg").exists():
        subprocess.run([WINE, "wineboot", "-i"], env=wine_env(prefix, {}), stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=600)
    sys32 = prefix / "drive_c" / "windows" / "system32"
    (sys32 / "nvapi64.dll").unlink(missing_ok=True)
    if a.nvapi:
        shutil.copy2(a.nvapi, sys32 / "nvapi64.dll")
    env = wine_env(prefix, {"MOCKCUDA_CC": a.cc, "MOCKCUDA_LOG": "mockcuda.log", "MOCKCUDA_DUMP": "mockcuda_dump",
                            **({"WINEDEBUG": a.winedebug} if a.winedebug else {})})
    args = [winpath(Path(a.runtime))] + extra
    try:
        p = subprocess.run([WINE, exe.name] + args, cwd=run, env=env, capture_output=True, text=True,
                           errors="replace", timeout=a.timeout)
        rc, stdout, stderr = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc = "timeout"
        stdout = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
    (out / "harness_stdout.txt").write_text(stdout)
    (out / "harness_stderr.txt").write_text(stderr)
    summary = {"harness": exe.name, "args": extra, "runtime": Path(a.runtime).name, "cc": a.cc,
               "exit_code": rc, "steps": harness_steps(stdout),
               "log": parse_log(run / "mockcuda.log", run / "mockcuda_dump") if (run / "mockcuda.log").exists() else {}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "summary.md").write_text(render_md(summary))
    print(render_md(summary))
    result = next((s for s in summary["steps"] if s.get("step") == "result"), {})
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
