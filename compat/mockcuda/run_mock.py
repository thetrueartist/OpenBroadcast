"""Run NVIDIA's unmodified Audio Effects stack under Wine against mockcuda, then summarise.

    python compat/mockcuda/run_mock.py --runtime <afx_harness prepare dir> \
        --demo <Maxine-AFX-SDK>/samples/effects_demo/effects_demo.exe \
        --nvapi <nvapi64.dll> --out <work dir outside the repo> [--cc 86] [--index trt104_index.json.gz]

Needs Linux with Wine (wine64) and MinGW-w64 (x86_64-w64-mingw32-gcc). --nvapi is the NVAPI
implementation to install as the prefix's System32\\nvapi64.dll; use ZLUDA's, built with this
project's patch for x86_64-pc-windows-gnu (README.md). Without one, NVAudioEffects' GPU check has
no NVAPI and the run is expected to fail there.

Writes <out>/summary.json and <out>/summary.md: which driver entry points and export tables the
NVIDIA stack used, every module image it loaded classified by format and target architecture, the
kernels it resolved and launched grouped by origin, and anything the mock does not implement.
The module images themselves stay in <out>/run/mockcuda_dump: they are NVIDIA's code, for local
analysis only. The summary holds formats, counts, architectures and kernel-name patterns, no code.

What this does and does not show: NVIDIA's loader, model decryption, TensorRT deserialisation and
the processing loop run for real; GPU kernels do not run at all (the mock records launches), so the
output audio is meaningless. It is evidence of what the stack asks of a CUDA driver, not of AMD
execution.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPAT = HERE.parent
WINE = "wine"
STDOUT_MILESTONES = {
    "supported_devices": r"Number of supported devices for this model: (\d+)",
    "load_done": r"Loading effect \.\.\. Done",
    "processed_all": r"Processed: \[==========\] 100%",
    "error": r"(\w+\(\) failed[^\n]*|Could not [^\n]*)",
    "page_fault": r"Unhandled page fault[^\n]*",
}


def build_mock(out_dir: Path) -> Path:
    subprocess.run(["sh", str(HERE / "build.sh"), str(out_dir)], check=True, stdout=subprocess.DEVNULL)
    return out_dir / "nvcuda.dll"


def wine_env(prefix: Path, extra: dict) -> dict:
    # Wine 9 aborts at start-up with some inherited environments; give it a minimal one.
    env = {"HOME": os.environ.get("HOME", "/root"), "PATH": "/usr/bin:/bin", "WINEPREFIX": str(prefix),
           "WINEDEBUG": "-all"}
    env.update(extra)
    return env


def elf_arch(path: Path) -> str | None:
    with open(path, "rb") as f:
        head = f.read(0x34)
    if head[:4] != b"\x7fELF" or len(head) < 0x34:
        return None
    flags = struct.unpack_from("<I", head, 0x30)[0]
    return f"sm_{flags & 0xff}"


def parse_log(log: Path, dump_dir: Path | None = None) -> dict:
    rows = [line.rstrip("\n").split("\t") for line in log.read_text(errors="replace").splitlines()]
    calls = collections.Counter()
    tables = collections.Counter()
    unimplemented = collections.Counter()
    modules: dict[int, dict] = {}
    funcs: dict[int, set] = collections.defaultdict(set)
    launches = collections.Counter()
    darkapi = collections.Counter()
    proc_stub = set()
    for r in rows:
        if len(r) < 3:
            continue
        fn = r[2]
        calls[fn] += 1
        if fn == "cuGetExportTable" and len(r) > 3:
            tables[r[3] if r[3] != "UNKNOWN" else "UNKNOWN " + (r[4] if len(r) > 4 else "")] += 1
        elif fn == "UNIMPLEMENTED" and len(r) > 3:
            unimplemented[r[3]] += 1
        elif fn == "darkapi" and len(r) > 3:
            darkapi[r[3]] += 1
        elif fn == "cuGetProcAddress" and len(r) > 6 and r[6] == "stub":
            proc_stub.add(r[5])
        elif fn == "module" and len(r) > 6:
            mid = int(r[4].split("=", 1)[1])
            dump = r[7].split("=", 1)[1] if len(r) > 7 else ""
            modules[mid] = {"api": r[3], "kind": r[5].split("=", 1)[1], "size": int(r[6].split("=", 1)[1]),
                            "dump": Path(dump.replace("\\", "/")).name}
        elif fn == "cuModuleGetFunction" and len(r) > 4:
            funcs[int(r[3].split("=", 1)[1])].add(r[4])
        elif fn == "launch" and len(r) > 5:
            launches[(int(r[4].split("=", 1)[1]), r[5])] += 1
    if dump_dir and dump_dir.is_dir():
        for m in modules.values():
            p = dump_dir / m["dump"]
            if m["kind"] == "elf" and p.is_file():
                m["arch"] = elf_arch(p)

    def origin(name: str) -> str:
        return "myelin" if name.startswith("__myl_") else "library"

    def pattern(name: str) -> str:
        return re.sub(r"_0x[0-9a-f]+$", "", name)

    by_group = collections.Counter()
    for (mid, name), n in launches.items():
        m = modules.get(mid, {})
        by_group[(origin(name), m.get("kind", "?"), m.get("arch") or "-")] += n
    kernels = {n for s in funcs.values() for n in s}
    myelin = sorted(n for n in kernels if origin(n) == "myelin")
    mod_kinds = collections.Counter((m["api"], m["kind"], m.get("arch") or "-") for m in modules.values())
    return {
        "driver_calls": dict(calls.most_common()),
        "export_tables": dict(tables),
        "dark_api_calls": dict(darkapi),
        "unimplemented_called": dict(unimplemented),
        "stubs_handed_out": len(proc_stub),
        "modules": [{"api": a, "kind": k, "arch": arch, "count": n} for (a, k, arch), n in sorted(mod_kinds.items())],
        "kernels_resolved": len(kernels),
        "myelin_kernels": len(myelin),
        "myelin_patterns": sorted({pattern(n) for n in myelin}),
        "library_kernels": sorted(n for n in kernels if origin(n) == "library"),
        "launches": [{"origin": o, "module_kind": k, "arch": a, "count": n} for (o, k, a), n in sorted(by_group.items())],
        "graph_launches": calls.get("cuGraphLaunch", 0),
        "stream_captures": calls.get("cuStreamBeginCapture", 0),
    }


def milestones(stdout: str) -> dict:
    out = {}
    for k, rx in STDOUT_MILESTONES.items():
        m = re.search(rx, stdout)
        out[k] = (m.group(1) if m and m.groups() else bool(m))
    return out


def render_md(s: dict) -> str:
    m = s["milestones"]
    lines = ["# mockcuda run", "",
             f"Package `{s['package']}`, reported compute capability {s['cc']}. Evidence level [D-mock]: NVIDIA's "
             "stack ran unmodified under Wine; no GPU kernel executed.", "",
             f"* supported devices: {m['supported_devices']}; model loaded: {m['load_done']}; "
             f"whole file processed: {m['processed_all']}",
             f"* first error: {m['error'] or 'none'}; crash: {m['page_fault'] or 'none'}",
             f"* export tables: {', '.join(f'{k} x{v}' for k, v in s['log']['export_tables'].items())}",
             f"* unimplemented driver calls: {s['log']['unimplemented_called'] or 'none'}",
             f"* stream captures {s['log']['stream_captures']}, graph launches {s['log']['graph_launches']}", "",
             "| loaded via | image | arch | modules |", "|---|---|---|---|"]
    lines += [f"| {x['api']} | {x['kind']} | {x['arch']} | {x['count']} |" for x in s["log"]["modules"]]
    lines += ["", "| kernel origin | module image | arch | launches |", "|---|---|---|---|"]
    lines += [f"| {x['origin']} | {x['module_kind']} | {x['arch']} | {x['count']} |" for x in s["log"]["launches"]]
    lines += ["", f"{s['log']['kernels_resolved']} kernels resolved, {s['log']['myelin_kernels']} of them "
              "Myelin-generated (engine-specific). Myelin fusion patterns:", ""]
    lines += [f"* `{p}`" for p in s["log"]["myelin_patterns"]]
    if "index_match" in s:
        im = s["index_match"]
        lines += ["", f"Against the public TensorRT index: {im['names_known']}/{im['names_checked']} kernel names "
                  f"known ({len(im['known_with_ptx'])} with PTX); {len(im['dumped_sass_modules_matching_public_library'])} "
                  f"loaded SASS modules byte-identical to a public module, {im['dumped_sass_modules_not_in_index']} not."]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runtime", required=True, help="dir from afx_harness.py prepare (DLLs + models/)")
    ap.add_argument("--demo", required=True, help="NVIDIA's effects_demo.exe")
    ap.add_argument("--input", default="", help="48 kHz WAV (default: the sample's Fan_48k.wav)")
    ap.add_argument("--model", default="denoiser_48k.trtpkg")
    ap.add_argument("--effect", default="denoiser")
    ap.add_argument("--nvapi", default="", help="nvapi64.dll to install in the prefix's System32")
    ap.add_argument("--cc", default="86")
    ap.add_argument("--index", default="", help="trt104_index.json.gz for kernel_index.py match")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    run = out / "run"
    prefix = out / "prefix"
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    rt = Path(a.runtime)
    for f in rt.iterdir():
        if f.is_file():
            shutil.copy2(f, run / f.name)
    shutil.copytree(rt / "models", run / "models")
    shutil.copy2(a.demo, run / "effects_demo.exe")
    wav = Path(a.input) if a.input else Path(a.demo).parent / "input_files" / "denoiser" / "48k" / "Fan_48k.wav"
    shutil.copy2(wav, run / "in.wav")
    build_mock(run)
    (run / "cfg.txt").write_text(f"effect {a.effect}\ninput_wav in.wav\noutput_wav out.wav\nreal_time 0\n"
                                 f"intensity_ratio 1.0\nenable_vad 0\nmodel models\\{a.model}\n")
    if not (prefix / "system.reg").exists():
        subprocess.run([WINE, "wineboot", "-i"], env=wine_env(prefix, {}), stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=600)
    sys32 = prefix / "drive_c" / "windows" / "system32"
    (sys32 / "nvapi64.dll").unlink(missing_ok=True)
    if a.nvapi:
        shutil.copy2(a.nvapi, sys32 / "nvapi64.dll")
    env = wine_env(prefix, {"MOCKCUDA_CC": a.cc, "MOCKCUDA_LOG": "mockcuda.log", "MOCKCUDA_DUMP": "mockcuda_dump"})
    try:
        p = subprocess.run([WINE, "effects_demo.exe", "-c", "cfg.txt"], cwd=run, env=env, capture_output=True,
                           text=True, errors="replace", timeout=a.timeout)
        rc, stdout = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, stdout = "timeout", (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
    (out / "effects_demo_stdout.txt").write_text(stdout)
    summary = {"package": rt.name, "cc": a.cc, "nvapi": Path(a.nvapi).name if a.nvapi else None, "exit_code": rc,
               "milestones": milestones(stdout), "log": parse_log(run / "mockcuda.log", run / "mockcuda_dump")}
    if a.index:
        names = run / "kernel_names.txt"
        rows = [line.split("\t") for line in (run / "mockcuda.log").read_text(errors="replace").splitlines()]
        names.write_text("\n".join(sorted({r[4] for r in rows if len(r) > 4 and r[2] == "cuModuleGetFunction"})) + "\n")
        mj = out / "index_match.json"
        subprocess.run([sys.executable, str(COMPAT / "kernel_index.py"), "match", a.index, "--names", str(names),
                        "--modules", str(run / "mockcuda_dump"), "--out", str(mj)], check=True, stdout=subprocess.DEVNULL)
        summary["index_match"] = json.loads(mj.read_text())
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "summary.md").write_text(render_md(summary))
    print(render_md(summary))
    return 0 if summary["milestones"]["load_done"] else 1


if __name__ == "__main__":
    sys.exit(main())
