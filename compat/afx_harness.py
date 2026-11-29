"""Run one original Maxine audio effect through NVIDIA's own sample app and record the result.

The harness is NVIDIA's `effects_demo` sample (built from the official AFX SDK
samples). This script only writes its config file, launches it, and records
what happened, so that a reference run on an NVIDIA GPU and an attempted run on
an AMD GPU (through ZLUDA) are directly comparable.

    # 1. reference run on an NVIDIA GPU
    python compat/afx_harness.py run --demo <path>/effects_demo.exe --model <...>/denoiser_48k.trtpkg \
        --input noisy_48k.wav --tag nvidia-ref

    # 2. the same run on AMD through ZLUDA (Windows launcher shown; Linux uses LD_LIBRARY_PATH)
    python compat/afx_harness.py run --demo <...> --model <...> --input noisy_48k.wav --tag amd-zluda \
        --wrap "C:/zluda/zluda_with.exe --nvcuda C:/zluda/nvcuda.dll --"

    # 3. the same again with ZLUDA's tracer, to see the last CUDA call before a failure
    python compat/afx_harness.py run ... --tag amd-trace \
        --wrap "C:/zluda/zluda_with.exe --nvcuda C:/zluda/zluda_trace.dll --" --env ZLUDA_LOG_DIR=runs/amd-trace/zluda

    # 4. compare outputs, summarise a trace
    python compat/afx_harness.py compare runs/nvidia-ref runs/amd-zluda
    python compat/afx_harness.py trace-summary runs/amd-trace/zluda

Each run directory gets config.txt, stdout.txt, stderr.txt, output.wav (if any) and run.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
import wave
from collections import Counter
from pathlib import Path

import numpy as np


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif sw == 4:
        try:
            import soundfile as sf
            x, sr = sf.read(str(path), dtype="float32")
            return (x if x.ndim == 1 else x.mean(axis=1)), sr
        except ImportError:
            x = np.frombuffer(raw, "<f4").astype(np.float32)
    else:
        raise ValueError(f"unsupported sample width {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu_inventory() -> dict:
    info = {"platform": platform.platform()}
    cmds = [["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
            ["rocm-smi", "--showproductname"], ["hipInfo"]]
    if os.name == "nt":
        cmds.append(["powershell", "-NoProfile", "-Command",
                     "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,PNPDeviceID | "
                     "ConvertTo-Json"])
    for c in cmds:
        try:
            out = subprocess.run(c, capture_output=True, text=True, timeout=30)
            if out.returncode == 0 and out.stdout.strip():
                info[c[0]] = out.stdout.strip()[:4000]
        except (OSError, subprocess.TimeoutExpired):
            pass
    return info


def write_config(path: Path, a) -> None:
    lines = [f"effect {a.effect}", f"input_sample_rate {a.rate}", f"output_sample_rate {a.rate}",
             f"model {Path(a.model).resolve()}", f"input_wav {Path(a.input).resolve()}",
             f"output_wav {(path.parent / 'output.wav').resolve()}", f"intensity_ratio {a.intensity}",
             "real_time 0", f"enable_vad {a.vad}"]
    if a.effect_version:
        lines.insert(1, f"effect_version {a.effect_version}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_run(a) -> int:
    run = Path(a.runs) / a.tag
    run.mkdir(parents=True, exist_ok=True)
    cfg = run / "config.txt"
    write_config(cfg, a)
    out_wav = run / "output.wav"
    if out_wav.exists():
        out_wav.unlink()
    argv = (shlex.split(a.wrap, posix=os.name != "nt") if a.wrap else []) + [a.demo, "-c", str(cfg.resolve())]
    env = dict(os.environ)
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
        if k.endswith("_DIR"):
            Path(v).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        p = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=a.timeout,
                           cwd=str(Path(a.demo).resolve().parent))
        rc, so, se = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, so, se = "timeout", e.stdout or "", e.stderr or ""
    except OSError as e:
        rc, so, se = "launch-failed", "", str(e)
    dt = time.perf_counter() - t0
    (run / "stdout.txt").write_text(so if isinstance(so, str) else so.decode("utf-8", "replace"), encoding="utf-8")
    (run / "stderr.txt").write_text(se if isinstance(se, str) else se.decode("utf-8", "replace"), encoding="utf-8")
    rec = {"tag": a.tag, "argv": argv, "env_overrides": a.env, "exit_code": rc, "seconds": round(dt, 3),
           "model": str(a.model), "model_sha256": sha256(Path(a.model)), "input_sha256": sha256(Path(a.input)),
           "output_present": out_wav.exists(), "gpu": gpu_inventory()}
    if out_wav.exists():
        rec["output_sha256"] = sha256(out_wav)
        x, sr = read_wav(out_wav)
        rec["output"] = {"samples": len(x), "rate": sr, "rms": float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0,
                         "all_zero": bool(len(x) and not np.any(x)), "nan": bool(np.isnan(x).any())}
    errs = [ln for ln in (so + "\n" + se).splitlines() if re.search(r"(?i)error|fail|status|unsupported|cuda", ln)]
    rec["error_lines"] = errs[-40:]
    (run / "run.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("tag", "exit_code", "seconds", "output_present")}, indent=1))
    for ln in rec["error_lines"][-10:]:
        print("  ", ln)
    return 0


def align(ref: np.ndarray, x: np.ndarray, max_lag: int = 4800) -> int:
    """Lag L such that ref[L:] lines up with x[0:] (negative: x is delayed)."""
    from scipy.signal import correlate
    n = min(len(ref), len(x), 48000 * 20)
    c = correlate(ref[:n], x[:n], mode="full", method="fft")
    lags = np.arange(-n + 1, n)
    keep = np.abs(lags) <= max_lag
    return int(lags[keep][np.argmax(c[keep])])


def cmd_compare(a) -> int:
    ref_dir, cand_dir = Path(a.ref), Path(a.cand)
    ref, sr1 = read_wav(ref_dir / "output.wav")
    cand, sr2 = read_wav(cand_dir / "output.wav")
    if sr1 != sr2:
        print(f"sample rates differ: {sr1} vs {sr2}")
        return 1
    lag = align(ref, cand)
    a_ = ref[max(0, lag):]
    b_ = cand[max(0, -lag):]
    n = min(len(a_), len(b_))
    a_, b_ = a_[:n], b_[:n]
    diff = a_ - b_
    snr = 10 * np.log10(np.sum(a_ ** 2) / max(np.sum(diff ** 2), 1e-20))
    rep = {"lag_samples": lag, "samples_compared": n, "bit_identical": bool(n and np.array_equal(a_, b_)),
           "max_abs_diff": float(np.max(np.abs(diff))) if n else None, "snr_vs_reference_db": float(snr),
           "correlation": float(np.corrcoef(a_, b_)[0, 1]) if n > 1 and a_.std() > 0 and b_.std() > 0 else None}
    print(json.dumps(rep, indent=1))
    (cand_dir / f"compare_vs_{ref_dir.name}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


def cmd_trace_summary(a) -> int:
    """Generic summary of zluda_trace output: call counts, error-looking lines, the tail before a stop.

    The exact log format differs between ZLUDA versions; this does not assume one."""
    files = [p for p in Path(a.dir).rglob("*") if p.is_file()]
    calls = Counter()
    errors = []
    tail = []
    modules = []
    for f in files:
        if f.suffix.lower() in (".ptx", ".elf", ".cubin", ".bin"):
            modules.append(f"{f.name} {f.stat().st_size}")
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        for ln in lines:
            for m in re.finditer(r"\b(cu[A-Z][A-Za-z0-9_]+|cublas\w+|cudnn\w+|nvrtc\w+|cuvid\w+)\b", ln):
                calls[m.group(1)] += 1
            if re.search(r"(?i)\b(error|unimplemented|unsupported|not supported|panic|failed|CUDA_ERROR_\w+)\b", ln):
                errors.append(f"{f.name}: {ln.strip()[:300]}")
        tail = [f"{f.name}: {x[:300]}" for x in lines[-a.tail:]] if lines else tail
    rep = {"files": len(files), "gpu_modules_dumped": modules[:200], "distinct_calls": len(calls),
           "top_calls": calls.most_common(60), "error_lines": errors[-80:], "tail": tail}
    out = Path(a.dir) / "trace_summary.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("files", "distinct_calls")}, indent=1))
    for ln in rep["error_lines"][-20:]:
        print("  ", ln)
    print(f"wrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--demo", required=True, help="path to NVIDIA's effects_demo executable")
    r.add_argument("--model", required=True, help="a .trtpkg from your own SDK download")
    r.add_argument("--input", required=True, help="mono WAV at --rate (the SDK sample inputs work)")
    r.add_argument("--effect", default="denoiser")
    r.add_argument("--effect-version", default="1", help="Windows only: 1 = BNR 1.0 (denoiser_48k), 2 = BNR 2.0")
    r.add_argument("--rate", type=int, default=48000)
    r.add_argument("--intensity", default="1.0")
    r.add_argument("--vad", default="0")
    r.add_argument("--tag", required=True)
    r.add_argument("--runs", default="runs")
    r.add_argument("--wrap", default="", help="launcher prefix, e.g. ZLUDA's zluda_with.exe ... --")
    r.add_argument("--env", action="append", default=[], help="KEY=VALUE, repeatable")
    r.add_argument("--timeout", type=float, default=600)
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("cand")
    t = sub.add_parser("trace-summary")
    t.add_argument("dir")
    t.add_argument("--tail", type=int, default=60)
    a = ap.parse_args()
    return {"run": cmd_run, "compare": cmd_compare, "trace-summary": cmd_trace_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
