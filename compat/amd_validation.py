"""The one command for the AMD hardware test, on Windows.

    python compat\\amd_validation.py --dir C:\\maxine

It runs, in order, and records everything under --dir:

  1. environment: Python, NumPy, SciPy, 7-Zip, the GPU and driver, HIP_PATH and the HIP SDK
  2. the patched ZLUDA: --zluda/--zluda-zip, an earlier build under --dir, the build attached to
     this project's newest GitHub release (checked by SHA-256 and against this checkout's patch
     hashes), or else a local build (compat/zluda_fetch.py)
  3. a self-test of the load-time translator (pinned nvdisasm + a cubin written for this project)
  4. part A, the translator on the GPU: the corpus (90 kernels and 4 rewritten variants) through
     ZLUDA, compared with expected outputs (the pinned translator's `sasslift windows-hw-test`)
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
  7. report.md, scored against the success criteria, in three separate sections (translator alone,
     NVIDIA's runtimes, OpenBroadcast driving them), with GPU memory and engine utilisation sampled
     during each part, and amd_validation.zip to send back

The run is resumable: finished parts are recorded in <dir>\\state.json and skipped when the same
command is run again. --rerun a,b,c repeats parts; --video-only <names> repeats single video
configurations and merges them into the earlier results.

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
import translator  # noqa: E402  (the pinned NvidiaTranslator, importable as sasslift)
SELFTEST = translator.SELFTEST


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
    if sys.version_info < (3, 11):
        out.append("Python 3.11 or newer is needed (3.12 recommended)")
    elif sys.version_info >= (3, 15):
        out.append("Python 3.15 and newer lack Windows wheels for some packages; use 3.12 "
                   "(winget install -e --id Python.Python.3.12)")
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
    from sasslift import translate_module as tm
    from sasslift.toolchain import fetch_nvdisasm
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


#: criteria rows about OpenBroadcast itself rather than NVIDIA's runtime
APP_ROWS = ("OpenBroadcast's NVIDIA engine runs the model", "Microphone and speaker effects together")

STAGES = ("part_a", "part_b", "part_c")
STAGE_TITLES = {"part_a": "part A: translator corpus", "part_b": "part B: NVIDIA's audio runtime",
                "part_c": "part C: NVIDIA's video and AR runtimes"}


def _gpu_lines(usage: dict | None) -> list[str]:
    if not usage:
        return []
    if usage.get("error"):
        return [f"GPU usage: not sampled ({usage['error']})."]
    mem = ", ".join(f"{v} MiB" for v in usage.get("peak_dedicated_vram_mib", {}).values()) or "-"
    eng = ", ".join(f"{t} mean {v['mean']}% / peak {v['peak']}%"
                    for t, v in usage.get("engine_utilisation_percent", {}).items()) or "-"
    return [f"GPU usage while this ran ({usage.get('samples')} samples, whole GPU): peak dedicated "
            f"VRAM {mem}; busiest engine of each type: {eng}."]


def write_report(root: Path, record: dict) -> Path:
    stages = record.get("stages", {})
    lines = ["# AMD validation report", "", f"Generated {record['finished']}", ""]
    if record.get("simulate"):
        lines += ["**SIMULATED RUN: no GPU was used. Nothing here is hardware evidence.**", ""]
    lines += ["Three things are tested separately: (1) the SASS translator alone, on kernels written for "
              "this project; (2) NVIDIA's original runtimes and models through ZLUDA; (3) OpenBroadcast "
              "driving those runtimes. A pass in (1) says nothing about (2) or (3).", ""]
    lines += ["## Environment", "", "```", json.dumps(record["environment"], indent=1), "```", ""]
    lines += ["## Steps", "", "| step | result | when |", "|---|---|---|"]
    for name, result in record["steps"]:
        lines.append(f"| {name} | {result} | this run |")
    for key in STAGES:
        st = stages.get(key)
        if st and st.get("skipped_now"):
            lines.append(f"| {STAGE_TITLES[key]} | {st['result']} | earlier run, {st.get('finished', '?')} "
                         f"(re-run with --rerun {key.replace('part_', '')}) |")
    # 1. translation
    lines += ["", "## 1. Standalone translation", ""]
    st = _load(root / "translator_selftest.json")
    if st:
        lines.append(f"Load-time translator self-test: {'ok' if st.get('ok') else 'FAILED'} "
                     f"({st.get('status', st.get('reason'))}).")
    part_a = root / "part_a" / "results.json"
    if part_a.exists():
        r = _load(part_a)
        kernels = r.get("kernels", [])
        good = sum(1 for k in kernels if k.get("status") in ("ok", "ok_within_tolerance"))
        lines += ["", f"{good} of {len(kernels)} corpus kernels produced the expected results"
                  + (" (SIMULATED)" if r.get("simulated") else "") + ". Per-kernel accuracy, launch "
                  "latency and throughput: part_a/report.md."]
    lines += _gpu_lines((stages.get("part_a") or {}).get("gpu"))
    # 2. NVIDIA runtimes
    crit = record.get("criteria") or []
    nv_rows = [c for c in crit if c[0] not in APP_ROWS]
    app_rows = [c for c in crit if c[0] in APP_ROWS]
    lines += ["", "## 2. NVIDIA's original runtimes through ZLUDA", ""]
    if nv_rows:
        lines += ["### Audio Effects (denoiser and the other 48 kHz effects)", "",
                  "| criterion | result | evidence |", "|---|---|---|"]
        lines += [f"| {c} | {res} | {ev} |" for c, res, ev in nv_rows]
        lines += ["", "Correctness here is judged against a clean reference recording, since there is no "
                  "NVIDIA GPU to produce NVIDIA's own output for comparison. Details: part_b/summary.md."]
        lines += _gpu_lines((stages.get("part_b") or {}).get("gpu"))
    vres = _load(root / "part_c" / "video_results.json")
    if not nv_rows and not vres:
        lines.append("Not reached" + (" (simulated run)." if record.get("simulate") else "."))
    if vres:
        runs = vres.get("runs", [])
        lines += ["", "### Video Effects and AR", "",
                  f"{sum(1 for r in runs if r.get('ok'))} of {len(runs)} configurations completed "
                  "(per configuration, with ms per frame: part_c/video_report.md)."]
        if vres.get("comparison"):
            lines.append("Compared numerically with an NVIDIA GPU's run of the same configurations: see "
                         "the comparison table in part_c/video_report.md.")
        else:
            lines.append("No NVIDIA reference run was given (--video-reference), so outputs were checked "
                         "for sanity only, not against NVIDIA's results.")
        lines += _gpu_lines((stages.get("part_c") or {}).get("gpu"))
    # 3. app integration
    lines += ["", "## 3. OpenBroadcast driving NVIDIA's runtimes", ""]
    if app_rows:
        lines += ["| check | result | evidence |", "|---|---|---|"]
        lines += [f"| {c} | {res} | {ev} |" for c, res, ev in app_rows]
    if vres:
        app = vres.get("app_engine", [])
        stacks = vres.get("stacks", [])
        lines += ["", f"Video: {sum(1 for r in app if r.get('status') == 'ok')} of {len(app)} binding checks "
                  "ran and were compared with NVIDIA's harness output; "
                  f"{sum(1 for r in stacks if r.get('status') == 'ok')} of {len(stacks)} camera stacks ran "
                  "(details and ms per frame: part_c/video_report.md)."]
    if not app_rows and not vres:
        lines.append("Not reached.")
    lines += ["", "## Re-running one part", "",
              "Finished parts are kept; running the same command again resumes. To repeat a part: "
              "`--rerun a`, `--rerun b`, `--rerun c` (or several, comma-separated). To repeat only some "
              "video configurations: `--video-only <name>[,<name>]` (names in part_c/video_report.md; "
              "`app` and `stacks` re-run the OpenBroadcast checks)."]
    path = root / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _short_path(path: str) -> str:
    """Windows' 8.3 short form of a path (C:\\Users\\JOHNSM~1), which tools sometimes log."""
    if os.name != "nt":
        return ""
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(path, buf, len(buf))
        return buf.value if 0 < n < len(buf) else ""
    except Exception:  # noqa: BLE001
        return ""


def _private_patterns(extra_paths: tuple = ()) -> list:
    """Patterns that identify the user or machine, replaced in the archive: the home folder and any
    extra paths (the --input photo), in their long and 8.3 short forms however their separators are
    written, anywhere; and the user, computer and domain names as whole words only, so ordinary words
    that happen to contain them are left alone."""
    import re
    pats = []
    paths = [str(Path.home())] + [str(p) for p in extra_paths if p]
    for path in list(paths):
        short = _short_path(path)
        if short and short.lower() != path.lower():
            paths.append(short)
    for path in paths:
        if len(path) > 3:
            for form in {path, path.replace("\\", "/"), path.replace("\\", "\\\\")}:
                pats.append(re.compile(re.escape(form), re.I))
    for var in ("USERNAME", "USER", "COMPUTERNAME", "USERDOMAIN"):
        v = os.environ.get(var, "")
        if len(v) >= 3:
            pats.append(re.compile(r"(?<![\w-])" + re.escape(v) + r"(?![\w-])", re.I))
    return pats


def write_archive(root: Path, extra_private: tuple = ()) -> Path:
    """results archive: reports, JSON, logs and processed audio of the public test clips. No
    binaries, models, images (the --input photo and video outputs), and with the user's home folder,
    user name and computer name replaced in every text file."""
    zpath = root / "amd_validation.zip"
    text = {".md", ".json", ".jsonl", ".txt", ".log", ".csv"}
    keep = text | {".wav"}
    private = sorted(_private_patterns(extra_private), key=lambda p: -len(p.pattern))
    tops = ("report.md", "amd_validation.json", "translator_selftest.json", "state.json", "gpu",
            "logs", "part_a", "part_b", "part_c")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.rglob("*")):
            rel = f.relative_to(root)
            if not (f.is_file() and f.suffix.lower() in keep and f.stat().st_size < 50 << 20
                    and rel.parts[0] in tops):
                continue
            if f.suffix.lower() in text:
                data = f.read_text(encoding="utf-8", errors="replace")
                for p in private:
                    data = p.sub("<redacted>", data)
                z.writestr(str(rel), data)
            else:
                z.write(f, rel)
    return zpath


def _load_state(path: Path) -> dict:
    st = _load(path)
    return st if isinstance(st, dict) else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="C:\\maxine" if os.name == "nt" else "./amd-validation",
                    help="work directory, outside this repository")
    ap.add_argument("--zluda", default="", help="an already built patched ZLUDA folder")
    ap.add_argument("--zluda-zip", default="",
                    help="the patched-ZLUDA zip from a release or a CI run, instead of downloading it")
    ap.add_argument("--build-zluda", action="store_true",
                    help="build ZLUDA locally instead of downloading the release build")
    ap.add_argument("--accept-zluda-mismatch", action="store_true",
                    help="use a ZLUDA build made from other patches than this checkout's")
    ap.add_argument("--nvidia-files", default="", help="folder with NVIDIA's AFX 1.6.1.2 installers")
    ap.add_argument("--simulate", action="store_true", help="no GPU: rehearse steps 1, 3 and 4")
    ap.add_argument("--skip-part-a", action="store_true")
    ap.add_argument("--skip-part-b", action="store_true")
    ap.add_argument("--skip-part-c", action="store_true")
    ap.add_argument("--rerun", default="", help="parts to repeat although finished: a, b, c (comma-separated)")
    ap.add_argument("--fresh", action="store_true", help="repeat every part")
    ap.add_argument("--video-only", default="",
                    help="part C: repeat only these configurations (and/or `app`, `stacks`)")
    ap.add_argument("--input", default="", help="part C: a photo with your face (PPM, PNG or JPEG)")
    ap.add_argument("--video-reference", default="",
                    help="part C: result folder of `video_matrix.py --native` from an NVIDIA GPU")
    ap.add_argument("--harness-dir", default="", help="part C: prebuilt vfx_harness.exe / ar_harness.exe")
    a = ap.parse_args()
    root = Path(a.dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    logs = root / "logs"
    state_path = root / "state.json"
    state = {} if a.fresh else _load_state(state_path)
    if state.get("simulate") != a.simulate:   # never mix simulated and hardware results
        state = {}
    state["simulate"] = a.simulate
    state.setdefault("stages", {})
    rerun = {f"part_{x.strip().lower().removeprefix('part_')}" for x in a.rerun.split(",") if x.strip()}
    if a.video_only:
        rerun.add("part_c")
    record: dict = {"simulate": a.simulate, "steps": [], "stages": state["stages"]}

    def finish(rc: int) -> int:
        record["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        state_path.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
        report = write_report(root, record)
        (root / "amd_validation.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
        zpath = write_archive(root, (a.input, str(Path(a.input).resolve()) if a.input else ""))
        print(f"\nreport: {report}\nsend back: {zpath}")
        return rc

    def wanted(key: str, skip: bool) -> bool:
        if skip:
            return False
        prev = state["stages"].get(key)
        if prev and prev.get("done") and key not in rerun:
            prev["skipped_now"] = True
            print(f"   {STAGE_TITLES[key]}: finished in an earlier run ({prev.get('finished')}); "
                  f"--rerun {key.removeprefix('part_')} repeats it")
            return False
        return True

    def sampled(key: str, fn):
        """Run one stage with GPU counters sampled, and record when it finished."""
        from gpu_monitor import GpuSampler
        with GpuSampler(root / "gpu" / f"{key}.csv") as sampler:
            result, done = fn()
        state["stages"][key] = {"done": done, "result": result, "finished":
                                dt.datetime.now().isoformat(timespec="seconds"),
                                "gpu": sampler.summary() if not a.simulate else None}
        record["steps"].append((STAGE_TITLES[key] + (" (simulated)" if a.simulate else ""), result))

    print("1. environment")
    env = environment()
    record["environment"] = env
    problems = environment_problems(env, a.simulate)
    record["steps"].append(("environment", "ok" if not problems else "; ".join(problems)))
    if problems:
        for p in problems:
            print("   " + p)
        print("\nfix the above and re-run.")
        return finish(1)

    zluda = None
    if not a.simulate:
        print("2. ZLUDA with this project's patches")
        from zluda_fetch import ZludaError, locate
        try:
            zluda, how = locate(root, a.zluda, a.zluda_zip, allow_download=not a.build_zluda,
                                accept_mismatch=a.accept_zluda_mismatch, build_log=logs / "build_zluda.log",
                                log=lambda m: print(m, flush=True))
        except ZludaError as e:
            record["steps"].append(("patched ZLUDA", f"not available: {e}"))
            print(f"   {e}")
            return finish(1)
        record["zluda"] = {"folder": str(zluda), "how": how, "build": (zluda / "_build.txt").read_text(
            encoding="utf-8", errors="replace") if (zluda / "_build.txt").exists() else None}
        record["steps"].append(("patched ZLUDA", f"ok: {how}"))
        print(f"   {zluda} ({how})")

    print("3. translator self-test")
    try:
        st = translator_selftest(root / "sasslift-cache")
    except Exception as e:  # noqa: BLE001
        st = {"ok": False, "reason": f"{type(e).__name__}: {e}"}
    (root / "translator_selftest.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    record["steps"].append(("translator self-test", "ok" if st["ok"] else f"failed: {st.get('reason')}"))
    print(f"   {'ok' if st['ok'] else 'FAILED'} {st}")

    if wanted("part_a", a.skip_part_a):
        print("4. part A: the translator corpus on the GPU" + (" (SIMULATED)" if a.simulate else ""))

        def part_a():
            cmd = [sys.executable, "-m", "sasslift", "windows-hw-test", "--dir", root / "part_a_work"]
            cmd += ["--simulate"] if a.simulate else ["--zluda", zluda, "--skip-build"]
            rc = run(cmd, logs / "part_a.log")
            work = root / "part_a_work"
            res = next(iter(sorted(work.rglob("results.json"))), None) if work.exists() else None
            if not res:
                return f"no results (exit {rc})", False
            dest = root / "part_a"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(res.parent, dest)
            kernels = _load(dest / "results.json").get("kernels", [])
            good = sum(1 for k in kernels if k.get("status") in ("ok", "ok_within_tolerance"))
            return f"{good}/{len(kernels)} kernels as expected", True
        sampled("part_a", part_a)

    if not a.simulate and wanted("part_b", a.skip_part_b):
        print("5. part B: NVIDIA's audio runtime through ZLUDA with load-time translation")

        def part_b():
            cmd = [sys.executable, HERE / "setup_amd_test.py", "--dir", root / "maxine", "--run",
                   "--patched-zluda", zluda]
            if a.nvidia_files:
                cmd += ["--nvidia-files", a.nvidia_files]
            rc = run(cmd, logs / "part_b.log")
            src = root / "maxine" / "results-patched"
            if not src.exists():
                return f"no results (exit {rc})", False
            dest = root / "part_b"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest, ignore=shutil.ignore_patterns("trace_raw", "*.dll", "*.trtpkg", "*.exe"))
            rows = criteria(dest)
            state["criteria"] = rows
            return f"{sum(1 for r in rows if r[1].startswith('pass'))}/{len(rows)} criteria passed", True
        sampled("part_b", part_b)
    record["criteria"] = state.get("criteria")

    if not a.simulate and wanted("part_c", a.skip_part_c):
        print("6. part C: NVIDIA's Video Effects and AR runtimes through ZLUDA")

        def part_c():
            cmd = [sys.executable, HERE / "video_matrix.py", "--dir", root / "video", "--zluda", zluda,
                   "--sasslift-cache", root / "sasslift-cache"]
            for flag, value in (("--input", a.input), ("--reference", a.video_reference),
                                ("--harness-dir", a.harness_dir), ("--nvidia-files", a.nvidia_files),
                                ("--only", a.video_only)):
                if value:
                    cmd += [flag, value]
            rc = run(cmd, logs / ("part_c_rerun.log" if a.video_only else "part_c.log"))
            res = root / "video" / "video_results.json"
            if not res.exists():
                return f"no results (exit {rc})", False
            dest = root / "part_c"
            dest.mkdir(exist_ok=True)
            for f in ("video_results.json", "video_report.md", "sass_translator.jsonl"):
                if (root / "video" / f).exists():
                    shutil.copy2(root / "video" / f, dest / f)
            if (root / "video" / "logs").exists():
                shutil.copytree(root / "video" / "logs", dest / "logs", dirs_exist_ok=True)
            vres = _load(res)
            runs, stacks = vres.get("runs", []), vres.get("stacks", [])
            return (f"{sum(1 for r in runs if r.get('ok'))}/{len(runs)} configurations completed; "
                    f"{sum(1 for r in stacks if r.get('status') == 'ok')}/{len(stacks)} effect stacks ran "
                    "and matched each effect alone"), True
        sampled("part_c", part_c)

    return finish(0)


if __name__ == "__main__":
    sys.exit(main())
