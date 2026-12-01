"""The one command for the AMD hardware test, on Windows.

    python compat\\amd_validation.py --dir C:\\maxine

It runs, in order, and records everything under --dir:

  1. environment: Python, NumPy, SciPy, 7-Zip, the GPU and driver, HIP_PATH and the HIP SDK
  2. ZLUDA built at the pinned commit with this project's patches 0001 and 0002 (or --zluda)
  3. a self-test of the load-time translator (pinned nvdisasm + a cubin written for this project)
  4. part A, the translator on the GPU: the corpus (90 kernels and 4 rewritten variants) through
     ZLUDA, compared with expected outputs (compat/sasslift/windows_hw_test.py)
  5. part B, NVIDIA's original pipeline: NVIDIA's Audio Effects 1.6.1.2 runtime and its own
     denoiser_48k model, loaded by NVIDIA's own loader, run through ZLUDA with load-time
     translation of the engine's SASS-only kernels; output quality against a clean reference and
     per-frame timing; the other 48 kHz effects; OpenBroadcast's NVIDIA engine on the same model;
     and the microphone and speaker effects together (compat/setup_amd_test.py, run_matrix.py)
  6. part C, NVIDIA's Video Effects 0.7.6 and AR 0.8.7 runtimes: every effect and feature
     (segmentation, background blur, video denoising, super resolution, artifact reduction,
     upscaling, face and body detection, landmarks, eye contact, body pose, expressions) run by
     NVIDIA's own code through ZLUDA with load-time translation, background replacement and
     removal through NVIDIA's compositing, OpenBroadcast's bindings on the same photo, and the
     camera effects stacked as Broadcast stacks them (compat/video_matrix.py). Pass
     --input with a photo of yourself so the face features have a face to find, and
     --video-reference with the result folder of `video_matrix.py --native` from an NVIDIA GPU
     to compare outputs numerically
  7. report.md, scored against the success criteria, and amd_validation.zip to send back

NVIDIA's runtime installers are downloaded from NVIDIA's public Broadcast download page, or taken
from --nvidia-files if you already have them. They are NVIDIA's files under NVIDIA's licence,
which limits use to NVIDIA GPUs; whether to run them on an AMD GPU is your decision. Nothing from
them goes into the zip, apart from names, sizes and hashes in the logs.

--simulate rehearses steps 1, 3 and 4 without a GPU (part A runs in this project's interpreter)
and skips parts B and C. A simulated run is never hardware evidence, and the report says so.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SASSLIFT = HERE / "sasslift"
SELFTEST = SASSLIFT / "data" / "selftest_sm86.cubin"


def run(cmd: list, log: Path, timeout: float | None = None) -> int:
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        try:
            p = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT,
                               timeout=timeout, text=True)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = -999
            f.write("\n[timed out]\n")
    print(f"    exit {rc}, log {log}", flush=True)
    return rc


# -- step 1 ------------------------------------------------------------------------------------

def environment() -> dict:
    env: dict = {"time": dt.datetime.now().isoformat(timespec="seconds"), "python": sys.version,
                 "platform": platform.platform(), "HIP_PATH": os.environ.get("HIP_PATH")}
    for mod in ("numpy", "scipy"):
        try:
            env[mod] = __import__(mod).__version__
        except ImportError:
            env[mod] = None
    env["7zip"] = next((c for c in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe")
                        if c and Path(c).exists()), None)
    if os.name == "nt":
        try:
            env["gpu"] = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion | ConvertTo-Json"],
                capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.TimeoutExpired) as e:
            env["gpu"] = f"unavailable: {e}"
    return env


def environment_problems(env: dict, simulate: bool) -> list[str]:
    out = []
    if sys.version_info < (3, 10):
        out.append("Python 3.10 or newer is needed")
    if not env.get("numpy"):
        out.append("NumPy is missing: python -m pip install numpy")
    if simulate:
        return out
    if not env.get("scipy"):
        out.append("SciPy is missing: python -m pip install scipy")
    if not env.get("7zip"):
        out.append("7-Zip is missing: winget install 7zip.7zip")
    if not env.get("HIP_PATH"):
        out.append("HIP_PATH is not set: install a HIP SDK that supports gfx1201 (ZLUDA's docs recommend "
                   "a recent therock-dist-windows-gfx120X build) and set HIP_PATH to it")
    return out


# -- step 3 ------------------------------------------------------------------------------------

def translator_selftest(cache: Path) -> dict:
    sys.path.insert(0, str(SASSLIFT))
    from toolchain import fetch_nvdisasm
    import translate_module as tm
    nvd = fetch_nvdisasm(cache, quiet=False)
    tr = tm.translate(SELFTEST.read_bytes(), nvd)
    ok = tr.status == "translated" and sorted(k.name for k in tr.kernels) == ["ka", "kb"]
    return {"ok": ok, "nvdisasm": str(nvd), "status": tr.status, "reason": tr.reason,
            "kernels": [k.name for k in tr.kernels], "seconds": round(tr.seconds, 3)}


# -- step 6 ------------------------------------------------------------------------------------

def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _step(probe: dict, prefix: str) -> dict | None:
    return next((s for s in probe.get("steps", []) if s["step"].startswith(prefix)), None)


def criteria(part_b: Path) -> list[tuple[str, str, str]]:
    """(criterion, result, evidence) rows from the patched-ZLUDA matrix's probe records."""
    probes = part_b / "probes"
    main = _load(probes / "probe_nvafx_ampere_cc86.json")
    nograph = _load(probes / "probe_nvafx_ampere_cc86_nograph.json")
    quality = {t: _load(probes / f"probe_nvafx_{t}.json") for t in ("quality_pink_5db", "quality_fan_0db")}
    ts = _load(part_b / "sass_translator_summary.json")

    def verdict(step) -> str:
        return "not reached" if step is None else ("pass" if step["ok"] else "FAIL")

    rows = []
    created = _step(main, "NvAFX_CreateEffect")
    rows.append(("NVIDIA's runtime initialises on AMD", verdict(created),
                 "NvAFX_CreateEffect(denoiser) in NVIDIA's NVAudioEffects.dll under ZLUDA, ZLUDA_CC=8.6"))
    loaded = _step(main, "NvAFX_Load")
    rows.append(("The original model loads through NVIDIA's loader", verdict(loaded),
                 "NvAFX_Load: NVIDIA's code decrypts and deserialises denoiser_48k.trtpkg"))
    if ts:
        tr_ok = ts.get("kernels_refused", 1) == 0 and ts.get("kernels_ok", 0) > 0
        rows.append(("SASS-only kernels translated at load time", "pass" if tr_ok else "FAIL",
                     f"{ts.get('kernels_ok')} kernels translated, {ts.get('kernels_refused')} refused, "
                     f"{ts.get('distinct_modules')} modules"))
    else:
        rows.append(("SASS-only kernels translated at load time", "not reached",
                     "no translator log: the engine was not loaded, or ZLUDA lacks patch 0002"))
    ran = _step(main, "NvAFX_Run")
    sane = _step(main, "output sanity")
    rows.append(("Required GPU operations execute", verdict(ran),
                 "NvAFX_Run over the whole file, CUDA graphs on"
                 + ("; without graphs: " + verdict(_step(nograph, "NvAFX_Run")) if nograph else "")))
    rows.append(("Output is audio, not silence, NaN or the input", verdict(sane), "output sanity check"))
    for tag, q in quality.items():
        st = _step(q, "denoising quality")
        detail = st.get("detail", {}) if st else {}
        rows.append((f"Genuine inference denoises ({tag})", verdict(st),
                     f"SI-SDR gain {detail.get('si_sdr_improvement_db', '?')} dB, pauses "
                     f"{detail.get('pause_floor_reduction_db', '?')} dB quieter (needs >=3 and >=6)"))
    for effect in ("dereverb", "dereverb_denoiser"):
        other = _load(probes / f"probe_nvafx_{effect}_cc86.json")
        ran_o, sane_o = _step(other, "NvAFX_Run"), _step(other, "output sanity")
        rt_o = _step(other, "real time")
        res = ("not reached" if ran_o is None else
               "pass" if ran_o["ok"] and sane_o and sane_o["ok"] else "FAIL")
        rows.append((f"Other effect runs: {effect}_48k", res,
                     f"inference over the file, output sanity; real time: {verdict(rt_o)}"))
    # OpenBroadcast's NVIDIA engine on the same model and input (run_matrix: zluda_app_engine_cc86)
    app = None
    app_log = part_b / "runs" / "zluda_app_engine_cc86.stdout.txt"
    if app_log.exists():
        lines_ = [ln for ln in app_log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith("{")]
        app = json.loads(lines_[-1]) if lines_ else None
    if app is None:
        rows.append(("OpenBroadcast's NVIDIA engine runs the model", "not reached", "no output from the app engine run"))
    else:
        cmp_ = app.get("compare") or {}
        res = ("FAIL" if app.get("status") != "ok" else
               "pass" if cmp_.get("identical") or (cmp_.get("max_abs_diff") is not None and cmp_["max_abs_diff"] < 1e-3)
               else "FAIL" if cmp_ else "pass (not compared)")
        rows.append(("OpenBroadcast's NVIDIA engine runs the model", res,
                     app.get("error") or f"same output as the probe: max difference {cmp_.get('max_abs_diff', '?')}"))
    # both audio routes at once (run_matrix: zluda_app_stack_cc86)
    stack = None
    stack_log = part_b / "runs" / "zluda_app_stack_cc86.stdout.txt"
    if stack_log.exists():
        lines_ = [ln for ln in stack_log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith("{")]
        stack = json.loads(lines_[-1]) if lines_ else None
    if stack is None:
        rows.append(("Microphone and speaker effects together", "not reached", "no output from the stack run"))
    else:
        differ = [k for k, v in (stack.get("replay") or {}).items() if not v.get("identical")]
        res = "pass" if stack.get("status") == "ok" else "FAIL"
        rows.append(("Microphone and speaker effects together", res,
                     stack.get("error") or f"{stack.get('hops')} hops, p99 {(stack.get('hop_ms') or {}).get('p99', '?')} ms "
                     f"for both routes per 10 ms hop; each route alone gives the same output"
                     + (f" (differs: {', '.join(differ)})" if differ else "")))
    rt = _step(main, "real time")
    det = rt.get("detail", {}) if rt else {}
    rows.append(("Real-time performance", verdict(rt),
                 f"p99 {det.get('p99_ms', '?')} ms per {det.get('frame_ms', '?')} ms frame, "
                 f"median {det.get('median_ms', '?')} ms"))
    return rows


def write_report(root: Path, record: dict) -> Path:
    lines = ["# AMD validation report", "", f"Generated {record['finished']}", ""]
    if record.get("simulate"):
        lines += ["**SIMULATED RUN: no GPU was used. Nothing here is hardware evidence.**", ""]
    lines += ["## Environment", "", "```", json.dumps(record["environment"], indent=1), "```", ""]
    lines += ["## Steps", "", "| step | result |", "|---|---|"]
    for name, result in record["steps"]:
        lines.append(f"| {name} | {result} |")
    part_a = root / "part_a" / "results.json"
    if part_a.exists():
        r = _load(part_a)
        kernels = r.get("kernels", [])
        good = sum(1 for k in kernels if k.get("status") in ("ok", "ok_within_tolerance"))
        lines += ["", "## Part A: the translator on the GPU", "",
                  f"{good} of {len(kernels)} corpus kernels produced the expected results"
                  + (" (SIMULATED)" if r.get("simulated") else "") + ". Details: part_a/report.md."]
    if record.get("criteria"):
        lines += ["", "## Part B: NVIDIA's original denoiser on AMD", "",
                  "| criterion | result | evidence |", "|---|---|---|"]
        for c, res, ev in record["criteria"]:
            lines.append(f"| {c} | {res} | {ev} |")
        lines += ["", "Correctness here is judged against a clean reference recording, since there is no "
                  "NVIDIA GPU to produce NVIDIA's own output for comparison. Details: part_b/summary.md."]
    part_c = root / "part_c" / "video_report.md"
    if part_c.exists():
        lines += ["", "## Part C: NVIDIA's Video Effects and AR runtimes on AMD", "",
                  part_c.read_text(encoding="utf-8").split("\n", 2)[-1]]
    path = root / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="C:\\maxine" if os.name == "nt" else "./amd-validation",
                    help="work directory, outside this repository")
    ap.add_argument("--zluda", default="", help="an already built patched ZLUDA folder")
    ap.add_argument("--nvidia-files", default="", help="folder with NVIDIA's AFX 1.6.1.2 installers")
    ap.add_argument("--simulate", action="store_true", help="no GPU: rehearse steps 1, 3 and 4")
    ap.add_argument("--skip-part-a", action="store_true")
    ap.add_argument("--skip-part-b", action="store_true")
    ap.add_argument("--skip-part-c", action="store_true")
    ap.add_argument("--input", default="", help="part C: a photo with your face (PPM, PNG or JPEG)")
    ap.add_argument("--video-reference", default="",
                    help="part C: result folder of `video_matrix.py --native` from an NVIDIA GPU")
    ap.add_argument("--harness-dir", default="", help="part C: prebuilt vfx_harness.exe / ar_harness.exe")
    a = ap.parse_args()
    root = Path(a.dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    logs = root / "logs"
    record: dict = {"simulate": a.simulate, "steps": []}

    print("1. environment")
    env = environment()
    record["environment"] = env
    problems = environment_problems(env, a.simulate)
    record["steps"].append(("environment", "ok" if not problems else "; ".join(problems)))
    if problems:
        for p in problems:
            print("   " + p)
        record["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        print(f"\nfix the above and re-run. report: {write_report(root, record)}")
        return 1

    zluda = Path(a.zluda) if a.zluda else None
    if not a.simulate and zluda is None:
        print("2. ZLUDA with this project's patches")
        rc = run([sys.executable, HERE / "build_zluda_windows.py", "--dir", root / "zluda-build"],
                 logs / "build_zluda.log")
        zluda = root / "zluda-build" / "zluda"
        record["steps"].append(("build patched ZLUDA", "ok" if rc == 0 else f"failed (exit {rc})"))
        if rc != 0:
            record["finished"] = dt.datetime.now().isoformat(timespec="seconds")
            print(f"\nthe ZLUDA build failed; see {logs / 'build_zluda.log'}. report: {write_report(root, record)}")
            return 1

    print("3. translator self-test")
    try:
        st = translator_selftest(root / "sasslift-cache")
    except Exception as e:  # noqa: BLE001
        st = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    (root / "translator_selftest.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    record["steps"].append(("translator self-test", "ok" if st["ok"] else f"failed: {st.get('reason')}"))
    print(f"   {'ok' if st['ok'] else 'FAILED'} {st}")

    if not a.skip_part_a:
        print("4. part A: the translator corpus on the GPU" + (" (SIMULATED)" if a.simulate else ""))
        cmd = [sys.executable, SASSLIFT / "windows_hw_test.py", "--dir", root / "part_a_work"]
        cmd += ["--simulate"] if a.simulate else ["--zluda", zluda, "--skip-build"]
        rc = run(cmd, logs / "part_a.log")
        work = root / "part_a_work"
        res = next(iter(sorted(work.rglob("results.json"))), None) if work.exists() else None
        if res:
            dest = root / "part_a"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(res.parent, dest)
        record["steps"].append(("part A: translator corpus" + (" (simulated)" if a.simulate else ""),
                                "completed" if res else f"no results (exit {rc})"))

    if not a.simulate and not a.skip_part_b:
        print("5. part B: NVIDIA's denoiser through ZLUDA with load-time translation")
        cmd = [sys.executable, HERE / "setup_amd_test.py", "--dir", root / "maxine", "--run",
               "--patched-zluda", zluda]
        if a.nvidia_files:
            cmd += ["--nvidia-files", a.nvidia_files]
        rc = run(cmd, logs / "part_b.log")
        src = root / "maxine" / "results-patched"
        dest = root / "part_b"
        if src.exists():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest, ignore=shutil.ignore_patterns("trace_raw", "*.dll", "*.trtpkg"))
            record["criteria"] = criteria(dest)
        record["steps"].append(("part B: NVIDIA's denoiser", "completed" if src.exists() else f"no results (exit {rc})"))

    if not a.simulate and not a.skip_part_c:
        print("6. part C: NVIDIA's Video Effects and AR runtimes through ZLUDA")
        cmd = [sys.executable, HERE / "video_matrix.py", "--dir", root / "video", "--zluda", zluda,
               "--sasslift-cache", root / "sasslift-cache"]
        for flag, value in (("--input", a.input), ("--reference", a.video_reference),
                            ("--harness-dir", a.harness_dir), ("--nvidia-files", a.nvidia_files)):
            if value:
                cmd += [flag, value]
        rc = run(cmd, logs / "part_c.log")
        res = root / "video" / "video_results.json"
        if res.exists():
            dest = root / "part_c"
            dest.mkdir(exist_ok=True)
            for f in ("video_results.json", "video_report.md", "sass_translator.jsonl"):
                if (root / "video" / f).exists():
                    shutil.copy2(root / "video" / f, dest / f)
            if (root / "video" / "logs").exists():
                shutil.copytree(root / "video" / "logs", dest / "logs", dirs_exist_ok=True)
            vres = _load(res)
            runs, stacks = vres.get("runs", []), vres.get("stacks", [])
            record["part_c"] = {"completed": sum(1 for r in runs if r.get("ok")), "total": len(runs),
                                "stacks_ok": sum(1 for r in stacks if r.get("status") == "ok"),
                                "stacks": len(stacks)}
        pc = record.get("part_c", {})
        record["steps"].append(("part C: NVIDIA's video and AR runtimes",
                                f"{pc['completed']}/{pc['total']} configurations completed; "
                                f"{pc['stacks_ok']}/{pc['stacks']} effect stacks ran and matched each effect alone"
                                if res.exists() else f"no results (exit {rc})"))

    record["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    report = write_report(root, record)
    (root / "amd_validation.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    zpath = root / "amd_validation.zip"
    keep = {".md", ".json", ".jsonl", ".txt", ".log", ".csv", ".wav"}
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.rglob("*")):
            rel = f.relative_to(root)
            if (f.is_file() and f.suffix.lower() in keep and f.stat().st_size < 50 << 20
                    and rel.parts[0] in ("report.md", "amd_validation.json", "translator_selftest.json",
                                         "logs", "part_a", "part_b", "part_c")):
                z.write(f, rel)
    print(f"\nreport: {report}\nsend back: {zpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
