"""One command: validate the lifted kernel corpus on a real GPU and write a report.

    python compat\\sasslift\\hw_validate.py --corpus corpus.zip --zluda C:\\maxine\\zluda --out results

What it does, in order:

  1. checks Python and NumPy, and reports the exact command for anything missing,
  2. loads the CUDA driver (ZLUDA's `nvcuda.dll` when `--zluda` is given) and reports the
     device, driver version, HIP and ZLUDA configuration,
  3. runs a tiny hand-written PTX kernel first, so a broken setup is identified before the
     corpus is blamed,
  4. runs every kernel in the corpus **in its own subprocess**, so a hang, an unsupported
     operation or a driver crash is recorded against one kernel instead of ending the run,
  5. compares the GPU's output against the expected output, bit for bit, with NaN payloads
     treated as equal because IEEE 754 leaves them unspecified,
  6. exercises memory transfer and synchronisation directly,
  7. measures PTX translation time (first module load), the cached load time, launch latency
     and throughput,
  8. writes `report.md`, `results.json` and a zip of both.

Nothing here needs a CUDA toolkit, a compiler or NVIDIA's tools: the corpus bundle already
carries its inputs and its expected outputs. Run it on an NVIDIA machine too, if one is handy,
to confirm the harness itself agrees with the reference.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SMOKE_PTX = """
.version 7.0
.target sm_60
.address_size 64
.visible .entry sasslift_smoke(
	.param .u64 p0,
	.param .u32 p1
)
{
	.reg .b32 %r<6>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd1, [p0];
	ld.param.u32 %r1, [p1];
	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %ntid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.s32 %r5, %r2, %r3, %r4;
	mul.wide.u32 %rd2, %r5, 4;
	add.s64 %rd3, %rd1, %rd2;
	mul.lo.s32 %r5, %r5, %r1;
	st.global.u32 [%rd3], %r5;
	ret;
}
"""


# -- dependency and environment checks -------------------------------------------------------

#: Scalar dtypes the corpus manifest may declare for a kernel argument. Held as names, not
#: NumPy types, because numpy is imported lazily here so that a missing numpy is reported by
#: check_dependencies rather than crashing on import. A dtype outside this set is reported as
#: unsupported rather than guessed at: passing an argument as the wrong type produces wrong
#: numbers that look exactly like a translation bug.
SCALAR_DTYPES = frozenset({"int32", "uint32", "int64", "uint64", "float32", "float64"})


def check_dependencies(install: bool) -> list[dict]:
    checks = []
    checks.append({"name": "python", "ok": sys.version_info >= (3, 9),
                   "detail": sys.version.split()[0],
                   "fix": "install Python 3.9 or newer from https://www.python.org/downloads/"})
    try:
        import numpy  # noqa: F401
        checks.append({"name": "numpy", "ok": True, "detail": numpy.__version__, "fix": ""})
    except ImportError:
        fixed = False
        if install:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "numpy"],
                               capture_output=True, text=True)
            fixed = r.returncode == 0
        checks.append({"name": "numpy", "ok": fixed,
                       "detail": "installed just now" if fixed else "missing",
                       "fix": f"{Path(sys.executable).name} -m pip install numpy"})
    return checks


def environment_report(zluda_dir: str) -> dict:
    env = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "HIP_PATH": os.environ.get("HIP_PATH", ""),
        "CUDA_PATH": os.environ.get("CUDA_PATH", ""),
        "ZLUDA_CC": os.environ.get("ZLUDA_CC", ""),
        "ZLUDA_SM": os.environ.get("ZLUDA_SM", ""),
        "SASSLIFT_CUDA_LIB": os.environ.get("SASSLIFT_CUDA_LIB", ""),
    }
    hip = env["HIP_PATH"]
    env["hip_path_exists"] = bool(hip) and Path(hip).is_dir()
    if env["hip_path_exists"]:
        bins = list((Path(hip) / "bin").glob("amdhip64*")) if (Path(hip) / "bin").is_dir() else []
        env["hip_runtime_found"] = [p.name for p in bins][:4]
        vfile = Path(hip) / "version"
        if vfile.is_file():
            env["hip_version_file"] = vfile.read_text(errors="replace").strip()[:120]
    if zluda_dir:
        zd = Path(zluda_dir)
        env["zluda_dir"] = str(zd)
        env["zluda_files"] = sorted(p.name for p in zd.glob("*.dll"))[:12] if zd.is_dir() else []
        build = zd / "_build.txt"
        release = zd / "_release.txt"
        for marker in (build, release):
            if marker.is_file():
                env["zluda_build"] = marker.read_text(errors="replace").strip()[:200]
    for tool, args in (("rocm-smi", ["--showproductname"]), ("hipInfo", [])):
        exe = shutil.which(tool)
        if exe:
            try:
                r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=60)
                env[f"{tool}_output"] = (r.stdout or r.stderr)[:600]
            except Exception:  # noqa: BLE001
                pass
    return env


def driver_library(zluda_dir: str) -> str:
    if os.environ.get("SASSLIFT_CUDA_LIB"):
        return os.environ["SASSLIFT_CUDA_LIB"]
    if zluda_dir:
        cand = Path(zluda_dir) / ("nvcuda.dll" if sys.platform == "win32" else "libnvcuda.so")
        if cand.is_file():
            return str(cand)
        for name in ("nvcuda.dll", "libcuda.so", "libnvcuda.so"):
            hit = next(Path(zluda_dir).rglob(name), None)
            if hit:
                return str(hit)
    return ""


# -- running one kernel, in this process -----------------------------------------------------

def _backend(simulate: bool):
    """The driver binding: the real ctypes one, or the interpreter-backed simulation."""
    if simulate:
        import sim_driver
        return sim_driver.SimulatedCuda, sim_driver.run_ptx
    from gpu_runner import Cuda, run_ptx
    return Cuda, run_ptx


def run_single(corpus: Path, name: str, library: str, device: int, iterations: int,
               simulate: bool = False) -> dict:
    """Executed in a subprocess so that a crash or hang is attributed to one kernel."""
    import numpy as np

    Cuda, run_ptx = _backend(simulate)

    manifest = json.loads((corpus / "manifest.json").read_text())
    entry = next(k for k in manifest["kernels"] if k["name"] == name)
    kdir = corpus / name
    ptx = (kdir / "lifted.ptx").read_text()
    data = np.load(kdir / "data.npz")
    buffers = {k[len("in_"):]: data[k] for k in data.files if k.startswith("in_")}
    expected = {k[len("expected_"):]: data[k] for k in data.files if k.startswith("expected_")}
    outputs = [b for b, meta in entry["buffers"].items() if meta["out"]]
    # Each scalar is built in the dtype the manifest names. Collapsing everything that is not
    # int32 to float32 silently changed the value of any wider or unsigned argument, which the
    # kernel then read as different bits than the reference values were computed from.
    bad = [s["dtype"] for s in entry["scalars"] if s["dtype"] not in SCALAR_DTYPES]
    if bad:
        return {"name": name, "status": "unsupported_scalar_dtype",
                "detail": f"the manifest declares scalar dtype(s) {sorted(set(bad))}, which "
                          "this harness cannot marshal; add them to SCALAR_DTYPES"}
    scalars = [(s["name"], np.array([s["value"]], dtype=np.dtype(s["dtype"])))
               for s in entry["scalars"]]
    cuda = Cuda() if simulate else Cuda(library or None)
    info = cuda.device_info(device)
    cuda.make_context(device)
    try:
        extra = {"lockstep": bool(entry.get("warp_lockstep"))} if simulate else {}
        res = run_ptx(cuda, ptx, name, buffers, outputs, scalars,
                      entry["parameter_order"], tuple(entry["grid"]), tuple(entry["block"]),
                      iterations=iterations, warmup=1, **extra)
        rec: dict = {"name": name, "device": info.name, "simulated": simulate,
                     "module_load_seconds": res.module_load_seconds,
                     "launch_seconds_total": res.launch_seconds,
                     "launches": res.launches}
        if not res.ok:
            rec.update(status="gpu_error", detail=res.error, error_code=res.error_code)
            return rec
        # a second load of the same PTX shows whether translation is cached
        second = run_ptx(cuda, ptx, name, buffers, outputs, scalars,
                         entry["parameter_order"], tuple(entry["grid"]),
                         tuple(entry["block"]), iterations=1, warmup=0, **extra)
        rec["module_load_seconds_second"] = second.module_load_seconds
        import validate as validate_mod
        got = {k: res.outputs[k] for k in expected}
        # MUFU is the hardware's approximation unit, and its exact bit pattern is a property of
        # the device. A FLOAT output derived from one therefore cannot be held to the NVIDIA
        # reference bit for bit on an AMD GPU: ptxas builds sqrtf by refining MUFU.RSQ, and the
        # refinement is only correctly rounded for an estimate with NVIDIA's accuracy. Those
        # buffers are compared to a few ulp instead, and the report says which and why.
        #
        # An INTEGER output stays exact. Integer division also refines a MUFU.RCP estimate, but
        # it finishes with an exact comparison and correction, so any estimate within tolerance
        # gives the same quotient. Loosening those would hide real failures.
        sensitive = entry.get("device_specific") or []
        loosened = []
        if sensitive:
            for key, want in expected.items():
                if want.dtype.kind == "f":
                    loosened.append(key)
        if loosened:
            exact = {k: v for k, v in expected.items() if k not in loosened}
            same, why = validate_mod.compare(exact, {k: got[k] for k in exact})
            tol_detail = []
            for key in loosened:
                want, mine = expected[key].astype(np.float64), got[key].astype(np.float64)
                finite = np.isfinite(want) & np.isfinite(mine)
                nan_both = np.isnan(want) & np.isnan(mine)
                scale = np.maximum(np.abs(want), np.finfo(np.float32).tiny)
                rel = np.where(finite, np.abs(mine - want) / scale, 0.0)
                worst = float(rel.max()) if rel.size else 0.0
                agree = bool(np.all(finite | nan_both | (want == mine)))
                # 2^-20 is roughly 8 ulp of float32: comfortably past a few ulp of refinement
                # error, far tighter than a genuinely wrong answer.
                within = agree and worst <= 2.0 ** -20
                rec.setdefault("tolerance_checked", {})[key] = {
                    "max_relative_error": worst, "within_tolerance": within,
                    "why": f"output derived from {', '.join(sensitive)}",
                }
                if not within:
                    tol_detail.append(f"{key}: max relative error {worst:.3e}")
            if tol_detail:
                same, why = False, "; ".join(tol_detail)
        else:
            same, why = validate_mod.compare(expected, got)
        rec["matches_expected"] = same
        rec["device_specific"] = sensitive
        rec["compared_with_tolerance"] = loosened
        rec["status"] = "ok" if same else "WRONG_RESULT"
        if not same:
            rec["detail"] = why
        if res.launches:
            rec["launch_latency_ms"] = 1000.0 * res.launch_seconds / res.launches
        return rec
    finally:
        cuda.destroy_context()


# -- memory and synchronisation checks -------------------------------------------------------

def memory_and_sync_checks(library: str, device: int, simulate: bool = False) -> list[dict]:
    import numpy as np

    if simulate:
        import sim_driver
        cuda = sim_driver.SimulatedCuda()
        out = sim_driver.memory_checks(cuda)
        res = sim_driver.run_ptx(cuda, SMOKE_PTX, "sasslift_smoke",
                                 {"p0": np.zeros(256, dtype=np.int32)}, ["p0"],
                                 [("p1", np.array([3], dtype=np.int32))], ["p0", "p1"],
                                 (4, 1, 1), (64, 1, 1))
        want = np.arange(256, dtype=np.int32) * 3
        out.append({"check": "smoke_kernel",
                    "ok": res.ok and bool(np.array_equal(res.outputs.get("p0",
                                                                         np.zeros(1)), want)),
                    "detail": res.error})
        return out

    from gpu_runner import Cuda, run_ptx
    out = []
    cuda = Cuda(library or None)
    cuda.make_context(device)
    try:
        for nbytes in (4 << 10, 1 << 20, 16 << 20):
            src = np.random.default_rng(0).integers(0, 255, nbytes, dtype=np.uint8)
            import ctypes
            ptr = ctypes.c_void_p()
            cuda.check("cuMemAlloc", cuda.lib.cuMemAlloc_v2(ctypes.byref(ptr), nbytes))
            try:
                t0 = time.perf_counter()
                cuda.check("cuMemcpyHtoD", cuda.lib.cuMemcpyHtoD_v2(
                    ptr, src.ctypes.data_as(ctypes.c_void_p), nbytes))
                cuda.check("cuCtxSynchronize", cuda.lib.cuCtxSynchronize())
                up = time.perf_counter() - t0
                back = np.empty_like(src)
                t0 = time.perf_counter()
                cuda.check("cuMemcpyDtoH", cuda.lib.cuMemcpyDtoH_v2(
                    back.ctypes.data_as(ctypes.c_void_p), ptr, nbytes))
                down = time.perf_counter() - t0
                out.append({"check": f"roundtrip_{nbytes}B",
                            "ok": bool(np.array_equal(src, back)),
                            "upload_MBps": nbytes / up / 1e6 if up else None,
                            "download_MBps": nbytes / down / 1e6 if down else None})
                cuda.check("cuMemsetD8", cuda.lib.cuMemsetD8_v2(ptr, 0xAB, nbytes))
                cuda.check("cuMemcpyDtoH", cuda.lib.cuMemcpyDtoH_v2(
                    back.ctypes.data_as(ctypes.c_void_p), ptr, nbytes))
                out.append({"check": f"memset_{nbytes}B",
                            "ok": bool(np.all(back == 0xAB))})
            finally:
                cuda.lib.cuMemFree_v2(ptr)
        # the smoke kernel proves module load, launch and parameter passing independently
        n = 256
        buf = np.zeros(n, dtype=np.int32)
        res = run_ptx(cuda, SMOKE_PTX, "sasslift_smoke", {"p0": buf}, ["p0"],
                      [("p1", np.array([3], dtype=np.int32))], ["p0", "p1"],
                      (n // 64, 1, 1), (64, 1, 1))
        want = (np.arange(n, dtype=np.int32) * 3)
        out.append({"check": "smoke_kernel", "ok": res.ok and bool(
            np.array_equal(res.outputs.get("p0", np.zeros(1)), want)),
            "detail": res.error})
    finally:
        cuda.destroy_context()
    return out


# -- driver ----------------------------------------------------------------------------------

def unpack_corpus(path: Path, workdir: Path) -> Path:
    if path.is_dir():
        return path
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            z.extractall(workdir)
        for cand in [workdir, *workdir.iterdir()]:
            if (cand / "manifest.json").is_file():
                return cand
    raise SystemExit(f"cannot find a corpus manifest in {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="corpus.zip")
    ap.add_argument("--out", default="results")
    ap.add_argument("--zluda", default="", help="directory holding ZLUDA's nvcuda.dll")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=200, help="launches per timing sample")
    ap.add_argument("--timeout", type=int, default=180, help="seconds allowed per kernel")
    ap.add_argument("--install", action="store_true", help="pip install missing Python packages")
    ap.add_argument("--simulate", action="store_true",
                    help="run the corpus through compat/sasslift's interpreter instead of a "
                         "GPU, to check the harness itself; NOT hardware evidence")
    ap.add_argument("--run-one", default="", help=argparse.SUPPRESS)
    ap.add_argument("--library", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.run_one:
        try:
            print(json.dumps(run_single(Path(a.corpus), a.run_one, a.library, a.device,
                                        a.iterations, a.simulate)))
            return 0
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"name": a.run_one, "status": "harness_error",
                              "detail": f"{type(e).__name__}: {e}"[:400]}))
            return 1

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}
    print("1. dependencies")
    report["dependencies"] = check_dependencies(a.install)
    for c in report["dependencies"]:
        print(f"   {'ok ' if c['ok'] else 'NO '} {c['name']:<10} {c['detail']}"
              f"{'' if c['ok'] else '   fix: ' + c['fix']}")
    if not all(c["ok"] for c in report["dependencies"]):
        (out / "results.json").write_text(json.dumps(report, indent=1))
        print("\nmissing dependencies; fix them and re-run")
        return 2

    print("2. environment")
    report["environment"] = environment_report(a.zluda)
    library = a.library or driver_library(a.zluda)
    report["driver_library_requested"] = library or "(default search)"
    for key in ("platform", "HIP_PATH", "hip_path_exists", "zluda_build", "ZLUDA_CC"):
        if key in report["environment"]:
            print(f"   {key:22} {report['environment'][key]}")
    print(f"   driver library         {report['driver_library_requested']}")

    print("3. driver and device")
    report["simulated"] = bool(a.simulate)
    if a.simulate:
        print("   SIMULATED: using compat/sasslift's interpreter, not a GPU. "
              "These results are a test of this harness only.")
    try:
        CudaClass, _ = _backend(a.simulate)
        cuda = CudaClass() if a.simulate else CudaClass(library or None)
        info = cuda.device_info(a.device)
        report["device"] = {"name": info.name, "driver_version": info.driver_version,
                            "library": info.driver_library, "total_memory": info.total_memory,
                            "attributes": info.attributes,
                            "reports_zluda_marker": info.looks_like_zluda}
        print(f"   device   {info.name}")
        print(f"   driver   {info.driver_version}   library {info.driver_library}")
        print(f"   ZLUDA marker in device name: {info.looks_like_zluda}")
    except Exception as e:  # noqa: BLE001
        report["device"] = {"error": f"{type(e).__name__}: {e}"}
        (out / "results.json").write_text(json.dumps(report, indent=1))
        print(f"   FAILED to reach a GPU: {e}")
        print("\nNo GPU was reached, so nothing below could run. Check that the driver is "
              "installed, that --zluda points at a directory containing nvcuda.dll, and that "
              "HIP_PATH is set for an AMD target.")
        return 2

    with tempfile.TemporaryDirectory() as tmp:
        corpus = unpack_corpus(Path(a.corpus), Path(tmp))
        manifest = json.loads((corpus / "manifest.json").read_text())
        report["corpus"] = {"arch": manifest.get("arch"), "kernels": manifest.get("exported"),
                            "format_version": manifest.get("format_version")}

        print("4. memory and synchronisation")
        try:
            report["memory_checks"] = memory_and_sync_checks(library, a.device, a.simulate)
        except Exception as e:  # noqa: BLE001
            report["memory_checks"] = [{"check": "memory_and_sync", "ok": False,
                                        "detail": f"{type(e).__name__}: {e}"[:300]}]
        for c in report["memory_checks"]:
            extra = ""
            if c.get("upload_MBps"):
                extra = f"  up {c['upload_MBps']:.0f} MB/s  down {c['download_MBps']:.0f} MB/s"
            print(f"   {'ok ' if c['ok'] else 'NO '} {c['check']:<22}{extra}"
                  f"{'  ' + str(c.get('detail'))[:60] if not c['ok'] and c.get('detail') else ''}")

        print(f"5. corpus ({len([k for k in manifest['kernels'] if k['status'] == 'ok'])} kernels,"
              f" each in its own process)")
        results = []
        for entry in manifest["kernels"]:
            if entry["status"] != "ok":
                continue
            name = entry["name"]
            cmd = [sys.executable, str(HERE / "hw_validate.py"), "--run-one", name,
                   "--corpus", str(corpus), "--device", str(a.device),
                   "--iterations", str(a.iterations)]
            if library:
                cmd += ["--library", library]
            if a.simulate:
                cmd.append("--simulate")
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
                line = (r.stdout or "").strip().splitlines()
                rec = json.loads(line[-1]) if line else {}
                if not rec:
                    rec = {"name": name, "status": "no_output",
                           "detail": (r.stderr or "")[-300:]}
                if r.returncode != 0 and rec.get("status") == "ok":
                    rec["status"] = "nonzero_exit"
                rec.setdefault("stderr_tail", (r.stderr or "")[-300:] or None)
            except subprocess.TimeoutExpired:
                rec = {"name": name, "status": "TIMEOUT",
                       "detail": f"exceeded {a.timeout}s; the GPU may have hung"}
            except json.JSONDecodeError as e:
                rec = {"name": name, "status": "unparseable_output", "detail": str(e)[:200]}
            rec["expected_opcodes"] = entry.get("opcodes", [])[:40]
            results.append(rec)
            mark = {"ok": "ok ", "WRONG_RESULT": "BAD", "TIMEOUT": "HUNG"}.get(
                rec.get("status", ""), "ERR")
            timing = ""
            if rec.get("launch_latency_ms") is not None:
                timing = f"  {rec['launch_latency_ms'] * 1000:.1f} us/launch"
            if rec.get("module_load_seconds") is not None:
                timing += f"  translate {rec['module_load_seconds'] * 1000:.1f} ms"
            print(f"   {mark} {name:<28} {rec.get('status', '')}{timing}"
                  f"{'  ' + str(rec.get('detail'))[:70] if rec.get('detail') else ''}")
        report["kernels"] = results

    ok = [r for r in results if r.get("status") == "ok"]
    wrong = [r for r in results if r.get("status") == "WRONG_RESULT"]
    failed = [r for r in results if r.get("status") not in ("ok", "WRONG_RESULT")]
    loads = [r["module_load_seconds"] for r in results if r.get("module_load_seconds")]
    seconds = [r["module_load_seconds_second"] for r in results
               if r.get("module_load_seconds_second")]
    report["summary"] = {
        "kernels_run": len(results), "correct": len(ok), "wrong_result": len(wrong),
        "errored": len(failed),
        "median_translation_ms": (sorted(loads)[len(loads) // 2] * 1000) if loads else None,
        "median_cached_load_ms": (sorted(seconds)[len(seconds) // 2] * 1000) if seconds else None,
    }
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "results.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(render_report(report))
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out.parent))
    where = ("through the interpreter (SIMULATED, not a GPU)" if a.simulate
             else f"on {report.get('device', {}).get('name', 'this GPU')}")
    print(f"\n{len(ok)}/{len(results)} kernels produced the expected results {where}")
    if wrong:
        print(f"{len(wrong)} produced WRONG results: {', '.join(r['name'] for r in wrong)}")
    if failed:
        print(f"{len(failed)} could not run: "
              f"{', '.join(r['name'] + '(' + str(r.get('status')) + ')' for r in failed)}")
    print(f"\nreport: {out / 'report.md'}\narchive: {archive}")
    return 0 if not wrong and not failed else 1


def render_report(r: dict) -> str:
    s = r.get("summary", {})
    dev = r.get("device", {})
    banner = ("\n> **SIMULATED RUN.** This used compat/sasslift's interpreter, not a GPU, and "
              "is a test of the harness only. It is not evidence about any hardware.\n"
              if r.get("simulated") else "")
    lines = ["# sasslift hardware validation", banner, "",
             f"Started {r.get('started')}, finished {r.get('finished')}.", "",
             "## Device", "",
             f"* name: `{dev.get('name')}`",
             f"* driver version: {dev.get('driver_version')}",
             f"* driver library: `{dev.get('library')}`",
             f"* device name carries a ZLUDA marker: **{dev.get('reports_zluda_marker')}**",
             f"* total memory: {(dev.get('total_memory') or 0) / (1 << 20):.0f} MiB", ""]
    attrs = dev.get("attributes", {})
    if attrs:
        lines += ["| attribute | value |", "|---|---:|"]
        lines += [f"| {k} | {v} |" for k, v in attrs.items()]
        lines.append("")
    env = r.get("environment", {})
    lines += ["## Environment", ""]
    lines += [f"* `{k}`: {v}" for k, v in env.items() if v not in ("", None, [], {})]
    lines += ["", "## Result", "",
              f"* kernels run: **{s.get('kernels_run')}**",
              f"* produced the expected results: **{s.get('correct')}**",
              f"* produced wrong results: **{s.get('wrong_result')}**",
              f"* could not run: **{s.get('errored')}**"]
    if s.get("median_translation_ms"):
        lines.append(f"* median PTX translation time (first module load): "
                     f"{s['median_translation_ms']:.1f} ms")
    if s.get("median_cached_load_ms"):
        lines.append(f"* median second load of the same PTX: "
                     f"{s['median_cached_load_ms']:.1f} ms "
                     "(much lower than the first indicates a translation cache)")
    lines += ["", "## Memory and synchronisation", "",
              "| check | ok | notes |", "|---|---|---|"]
    for c in r.get("memory_checks", []):
        extra = ""
        if c.get("upload_MBps"):
            extra = f"up {c['upload_MBps']:.0f} MB/s, down {c['download_MBps']:.0f} MB/s"
        elif c.get("detail"):
            extra = str(c["detail"])[:80]
        lines.append(f"| {c['check']} | {'yes' if c['ok'] else '**no**'} | {extra} |")
    lines += ["", "## Kernels", "",
              "| kernel | status | us/launch | translate ms | detail |", "|---|---|---:|---:|---|"]
    for k in r.get("kernels", []):
        lat = f"{k['launch_latency_ms'] * 1000:.1f}" if k.get("launch_latency_ms") else ""
        tr = f"{k['module_load_seconds'] * 1000:.1f}" if k.get("module_load_seconds") else ""
        lines.append(f"| {k.get('name')} | {k.get('status')} | {lat} | {tr} | "
                     f"{str(k.get('detail') or '')[:90]} |")
    lines += ["", "## How to read this", "",
              "Expected values were produced without any GPU, by interpreting NVIDIA's own PTX "
              "for each kernel's source, and every kernel was checked to give bit-identical "
              "results from its lifted PTX before export. So a `WRONG_RESULT` here is evidence "
              "about this GPU or the compiler that translated the PTX for it, not about the "
              "reference values. NaN payloads are treated as equal, because IEEE 754 does not "
              "specify them.", ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
