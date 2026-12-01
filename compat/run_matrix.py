"""One command for the whole AMD test matrix (Windows). Collects everything into one zip.

    python compat\\run_matrix.py --zluda C:\\zluda --runtime C:\\maxine\\afx-ampere ^
        --demo C:\\maxine\\sample\\samples\\effects_demo\\effects_demo.exe ^
        --input C:\\maxine\\sample\\samples\\effects_demo\\input_files\\denoiser\\48k\\Fan_48k.wav ^
        [--runtime-ada C:\\maxine\\afx-ada] [--index trt104_index.json.gz] --out C:\\maxine\\results

Runs, each in its own process with a timeout:
  environment report; ZLUDA's own cuda_check; every probe in compat/probes.py (including one
  tensor-core test per mma form used by TensorRT) natively, under
  ZLUDA (all libraries replaced) and under ZLUDA with only the driver replaced (NVIDIA's own
  cuBLAS/cuFFT on top); NVIDIA's loader step by step with the reported compute capability set to
  ZLUDA's default, Ampere (8.6) and Ada (8.9), with and without CUDA graphs; NVIDIA's official
  effects_demo; and a traced run. It then summarises the trace, matches kernel names and module
  hashes against an index of NVIDIA's public TensorRT build if given, and writes summary.md.

With --sass-translator (needs ZLUDA built with compat/zluda-patches/0002), every ZLUDA run also
translates SASS-only modules at load time through the pinned translator's ZLUDA hook, and the
summary reports what was translated. The translator's log holds kernel names, statuses and SHA-256
hashes of the modules, never their contents.

The zip never contains NVIDIA DLLs or models, nor GPU modules ZLUDA may dump (those are
listed by name and size only). Read the zip before sharing it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from afx_harness import describe_exit  # noqa: E402

TEXT_SUFFIXES = {".txt", ".log", ".json", ".jsonl", ".md", ".csv"}


def run(cmd: list[str], env_extra: dict, out_dir: Path, name: str, timeout: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for k, v in env_extra.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, errors="replace")
        rc, so, se = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, so, se = "timeout", (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), \
            (e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
    except OSError as e:
        rc, so, se = "launch-failed", "", str(e)
    rec = {"name": name, "cmd": cmd, "env": env_extra, "exit_code": rc, "exit_meaning": describe_exit(rc),
           "seconds": round(time.perf_counter() - t0, 2)}
    (out_dir / f"{name}.stdout.txt").write_text(so, encoding="utf-8")
    (out_dir / f"{name}.stderr.txt").write_text(se, encoding="utf-8")
    (out_dir / f"{name}.run.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"  {name:44s} {rec['exit_meaning']}  ({rec['seconds']} s)", flush=True)
    return rec


def powershell(cmd: str) -> str:
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                              timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unavailable: {e}"


def environment(zluda: Path, out: Path) -> dict:
    env = {"time": dt.datetime.now().isoformat(timespec="seconds"), "python": sys.version,
           "HIP_PATH": os.environ.get("HIP_PATH"), "ROCM_PATH": os.environ.get("ROCM_PATH")}
    if os.name == "nt":
        env["gpu"] = powershell("Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,"
                                "DriverDate,PNPDeviceID | ConvertTo-Json")
        env["os"] = powershell("(Get-CimInstance Win32_OperatingSystem).Caption + ' ' + "
                               "(Get-CimInstance Win32_OperatingSystem).Version")
        sysdir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
        env["system_hip_runtime"] = sorted(p.name for p in sysdir.glob("amdhip64*.dll"))
        env["zluda_nvcuda_version"] = powershell(f"(Get-Item '{zluda / 'nvcuda.dll'}').VersionInfo | "
                                                 "Select-Object FileVersion,ProductVersion | ConvertTo-Json")
    hip = os.environ.get("HIP_PATH")
    if hip and (Path(hip) / "bin").is_dir():
        env["hip_sdk_bin_dlls"] = sorted(p.name for p in (Path(hip) / "bin").glob("*.dll")
                                         if any(k in p.name.lower() for k in ("hip", "roc", "miopen", "blas", "fft")))
    env["zluda_files"] = sorted(p.name for p in zluda.glob("*") if p.is_file())
    (out / "environment.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    return env


def probe_cmd(probe: str, a, runtime: str, tag: str, extra: list[str] | None = None) -> list[str]:
    cmd = [sys.executable, str(HERE / "probes.py"), probe, "--out", str(Path(a.out) / "probes"), "--tag", tag]
    if runtime:
        cmd += ["--runtime", runtime]
    return cmd + (extra or [])


def translator_summary(log: Path) -> dict:
    """Aggregate the load-time translator's JSON lines: what was translated, refused and why."""
    from collections import Counter
    if not log.exists():
        return {}
    status, reasons, seconds = Counter(), Counter(), []
    kernels_ok = kernels_refused = 0
    modules = set()
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            reasons[line.strip()[:160]] += 1
            continue
        status[rec.get("status", "?")] += 1
        modules.add(rec.get("sha256"))
        seconds.append(float(rec.get("seconds", 0)))
        for k in rec.get("kernels", []):
            if k.get("ok"):
                kernels_ok += 1
            else:
                kernels_refused += 1
                reasons[(k.get("error") or "")[:160]] += 1
        if rec.get("reason"):
            reasons[rec["reason"][:160]] += 1
    return {"translations": dict(status), "distinct_modules": len(modules), "kernels_ok": kernels_ok,
            "kernels_refused": kernels_refused, "reasons": reasons.most_common(20),
            "seconds_total": round(sum(seconds), 2)}


def summarise(out: Path, runs: list[dict]) -> str:
    lines = ["# AMD test matrix", "", f"Generated {dt.datetime.now().isoformat(timespec='seconds')}", "",
             "| run | process result | probe verdict | last failing step |", "|---|---|---|---|"]
    for r in runs:
        verdict, failing = "", ""
        tag = r.get("probe_json")
        if tag and Path(tag).exists():
            d = json.loads(Path(tag).read_text(encoding="utf-8"))
            verdict = d.get("verdict", "")
            bad = [s for s in d.get("steps", []) if not s.get("ok")]
            if bad:
                s = bad[-1]
                failing = f"{s['step']} → {s.get('status', '')}"
            elif d.get("steps") and verdict == "incomplete":
                failing = f"crashed after: {d['steps'][-1]['step']}"
        lines.append(f"| {r['name']} | {r['exit_meaning']} | {verdict} | {failing} |")
    ts = translator_summary(out / "sass_translator.jsonl")
    if ts:
        lines += ["", "## Load-time SASS translation", "",
                  f"Translations: {ts['translations']} over {ts['distinct_modules']} distinct modules; "
                  f"kernels translated {ts['kernels_ok']}, refused {ts['kernels_refused']}; "
                  f"{ts['seconds_total']} s in the translator.", ""]
        for reason, n in ts["reasons"]:
            lines.append(f"- {n} x {reason}")
        (out / "sass_translator_summary.json").write_text(json.dumps(ts, indent=1), encoding="utf-8")
    return "\n".join(lines) + "\n"


def collect_trace(src_dirs: list[Path], dest: Path, since: float) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    modules, copied = [], 0
    for d in src_dirs:
        if not d.is_dir():
            continue
        for f in d.rglob("*"):
            if not f.is_file() or f.stat().st_mtime < since:
                continue
            with open(f, "rb") as fh:
                head = fh.read(512)
            is_module = head[:4] == b"\x7fELF" or (b".version" in head and b".target" in head) or \
                f.suffix.lower() in (".ptx", ".elf", ".cubin", ".bin", ".fatbin")
            if is_module:
                modules.append({"file": str(f), "bytes": f.stat().st_size})
                continue
            if f.stat().st_size < 50 << 20:
                target = dest / f.relative_to(d)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
                copied += 1
    info = {"text_files_copied": copied, "gpu_module_files_left_in_place": modules}
    (dest / "_modules_not_copied.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zluda", required=True, help="folder with zluda.exe and nvcuda.dll")
    ap.add_argument("--runtime", required=True, help="Ampere runtime folder from afx_harness.py prepare")
    ap.add_argument("--runtime-ada", default="")
    ap.add_argument("--demo", default="", help="NVIDIA's effects_demo.exe")
    ap.add_argument("--input", required=True, help="48 kHz mono WAV (e.g. the SDK's Fan_48k.wav)")
    ap.add_argument("--index", default="", help="kernel index from kernel_index.py build (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--sass-translator", default="",
                    help="the translator's ZLUDA hook (compat/translator.py HOOK): translate SASS-only modules at load time "
                         "(needs ZLUDA with patch 0002)")
    ap.add_argument("--sasslift-cache", default="", help="where the translator keeps the pinned nvdisasm")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.sass_translator:
        import translator  # noqa: F401
        from sasslift.toolchain import fetch_nvdisasm
        nvd = fetch_nvdisasm(Path(a.sasslift_cache) if a.sasslift_cache else None, quiet=False)
        log = out / "sass_translator.jsonl"
        log.unlink(missing_ok=True)
        os.environ.update(ZLUDA_SASS_TRANSLATOR=str(Path(a.sass_translator).resolve()),
                          ZLUDA_SASS_PYTHON=sys.executable, ZLUDA_SASS_TRANSLATOR_LOG=str(log),
                          SASSLIFT_NVDISASM=str(nvd))
        print(f"load-time SASS translation on: {a.sass_translator} (nvdisasm {nvd})")
    zl = Path(a.zluda)
    launcher = str(zl / "zluda.exe")
    nvcuda = str(zl / "nvcuda.dll")
    Z = [launcher, "--"]
    Z_DRIVER_ONLY = [launcher, "--nvcuda", nvcuda, "--"]
    Z_TRACE = [launcher, "--zluda-trace", "--"]
    model_amp = str(Path(a.runtime) / "models" / "denoiser_48k.trtpkg")
    print("environment")
    environment(zl, out)
    runs: list[dict] = []
    rdir = out / "runs"

    def add(name, cmd, env=None, probe_tag=None, probe=None):
        r = run(cmd, env or {}, rdir, name, a.timeout)
        if probe_tag:
            r["probe_json"] = str(out / "probes" / f"probe_{probe}_{probe_tag}.json")
        runs.append(r)
        return r

    cc_unset = {"ZLUDA_CC": None, "ZLUDA_SM": None}
    print("ZLUDA self-check")
    if (zl / "cuda_check.exe").exists():
        add("zluda_cuda_check", Z + [str(zl / "cuda_check.exe")], cc_unset)
    print("probes")
    add("native_cuda", probe_cmd("cuda", a, "", "native"), cc_unset, "native", "cuda")
    for probe in ("cuda", "mma", "cublas", "cufft", "trt"):
        add(f"zluda_{probe}", Z + probe_cmd(probe, a, a.runtime, "zluda"), cc_unset, "zluda", probe)
    for probe in ("cublas", "cufft", "trt"):
        add(f"zluda_driver_only_{probe}", Z_DRIVER_ONLY + probe_cmd(probe, a, a.runtime, "zluda_driver_only"),
            cc_unset, "zluda_driver_only", probe)
    print("NVIDIA loader, step by step")
    nv = ["--model", model_amp, "--input", a.input]
    variants = [("ampere_cc_default", a.runtime, model_amp, cc_unset, []),
                ("ampere_cc86", a.runtime, model_amp, {"ZLUDA_CC": "8.6"}, []),
                ("ampere_cc86_nograph", a.runtime, model_amp, {"ZLUDA_CC": "8.6"}, ["--no-cuda-graph"])]
    if a.runtime_ada:
        model_ada = str(Path(a.runtime_ada) / "models" / "denoiser_48k.trtpkg")
        variants.append(("ada_cc89", a.runtime_ada, model_ada, {"ZLUDA_CC": "8.9"}, []))
    for tag, rt, model, env, extra in variants:
        add(f"zluda_nvafx_{tag}", Z + probe_cmd("nvafx", a, rt, tag, ["--model", model, "--input", a.input] + extra),
            env, tag, "nvafx")
    clean = str(HERE / "testdata" / "vctk_clean_48k.wav")
    for noise_kind, snr in (("pink", 5.0), ("fan", 0.0)):
        tag = f"quality_{noise_kind}_{int(snr)}db"
        add(f"zluda_nvafx_{tag}", Z + probe_cmd("nvafx", a, a.runtime, tag,
                                                ["--model", model_amp, "--clean", clean, "--noise", noise_kind,
                                                 "--snr", str(snr)]), {"ZLUDA_CC": "8.6"}, tag, "nvafx")
    # The other 48 kHz effects in the same runtime. Their engines' SASS-only kernels also translate
    # (docs/compat-research.md, 5d); there is no clean reference for them, so this checks that
    # NVIDIA's inference runs end to end, the output is sane audio, and it keeps up in real time.
    for effect in ("dereverb", "dereverb_denoiser"):
        model = Path(a.runtime) / "models" / f"{effect}_48k.trtpkg"
        if model.exists():
            add(f"zluda_nvafx_{effect}_cc86", Z + probe_cmd("nvafx", a, a.runtime, f"{effect}_cc86",
                                                         ["--effect", effect, "--model", str(model),
                                                          "--input", a.input]),
                {"ZLUDA_CC": "8.6"}, f"{effect}_cc86", "nvafx")
    # OpenBroadcast's own NVIDIA engine (openbroadcast/nvidia/afx.py) on the same model and input:
    # the app's binding driving the same runtime, compared with the probe's output above
    probe_out = out / "probes" / "nvafx_ampere_cc86.wav"
    add("zluda_app_engine_cc86", Z + [sys.executable, "-m", "openbroadcast.nvidia.afx", "--runtime", a.runtime,
                                      "--input", a.input, "--out", str(out / "probes" / "app_engine_cc86.wav"),
                                      "--compare", str(probe_out)],
        {"ZLUDA_CC": "8.6", "PYTHONPATH": str(HERE.parent)})
    # the microphone (noise and echo removal) and speaker (noise removal) routes together in one
    # process, hop by hop, each then replayed alone (openbroadcast/nvidia/stack.py)
    add("zluda_app_stack_cc86", Z + [sys.executable, "-m", "openbroadcast.nvidia.stack", "audio",
                                     "--afx", a.runtime, "--input", a.input],
        {"ZLUDA_CC": "8.6", "PYTHONPATH": str(HERE.parent)})
    add("zluda_driver_only_nvafx_ampere_cc86",
        Z_DRIVER_ONLY + probe_cmd("nvafx", a, a.runtime, "driver_only_cc86", nv), {"ZLUDA_CC": "8.6"},
        "driver_only_cc86", "nvafx")
    print("traced run")
    trace_dir = out / "trace_raw"
    trace_dir.mkdir(exist_ok=True)
    since = time.time()
    add("zluda_trace_nvafx_ampere_cc86", Z_TRACE + probe_cmd("nvafx", a, a.runtime, "trace_cc86", nv),
        {"ZLUDA_CC": "8.6", "ZLUDA_LOG_DIR": str(trace_dir)}, "trace_cc86", "nvafx")
    temp_zluda = Path(os.environ.get("TEMP", "")) / "zluda"
    info = collect_trace([trace_dir, temp_zluda], out / "trace", since)
    print(f"  trace: {info['text_files_copied']} text files, {len(info['gpu_module_files_left_in_place'])} "
          "GPU module files left in place (not copied)")
    run([sys.executable, str(HERE / "afx_harness.py"), "trace-summary", str(out / "trace")], {}, rdir,
        "trace_summary", a.timeout)
    if a.index and Path(a.index).exists():
        mod_dirs = sorted({str(Path(m["file"]).parent) for m in info["gpu_module_files_left_in_place"]})
        cmd = [sys.executable, str(HERE / "kernel_index.py"), "match", a.index, "--trace-dir", str(out / "trace"),
               "--out", str(out / "kernel_match.json")]
        if mod_dirs:
            cmd += ["--modules", mod_dirs[0]]
        run(cmd, {}, rdir, "kernel_match", a.timeout)
    if a.demo and Path(a.demo).exists():
        print("NVIDIA's official sample")
        for tag, env in (("demo_ampere_cc86", {"ZLUDA_CC": "8.6"}), ("demo_ampere_cc_default", cc_unset)):
            r = run([sys.executable, str(HERE / "afx_harness.py"), "run", "--demo", a.demo, "--sdk-dir", a.runtime,
                     "--model", model_amp, "--input", a.input, "--tag", tag, "--runs", str(out / "demo"),
                     "--wrap", f"{launcher} --"], env, rdir, tag, a.timeout)
            runs.append(r)
    (out / "summary.md").write_text(summarise(out, runs), encoding="utf-8")
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if f.is_file() and f.suffix.lower() in TEXT_SUFFIXES | {".wav"} and f.stat().st_size < 50 << 20 \
                    and "trace_raw" not in f.parts:
                z.write(f, f.relative_to(out.parent))
    print(f"\nsummary: {out / 'summary.md'}\nzip to share: {zpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
