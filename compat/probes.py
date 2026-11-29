"""Isolation probes: exercise each GPU dependency of NVIDIA's audio runtime on its own.

Each probe runs in its own process (so a native crash in one cannot hide another),
calls the real library through ctypes, checks results against NumPy, and writes
one JSON record. Run them plain, or under ZLUDA's launcher:

    python compat/probes.py cuda   --out results
    python compat/probes.py cublas --runtime afx-ampere --out results
    python compat/probes.py cufft  --runtime afx-ampere --out results
    python compat/probes.py trt    --runtime afx-ampere --out results
    python compat/probes.py nvafx  --runtime afx-ampere --model afx-ampere/models/denoiser_48k.trtpkg \
                                   --input Fan_48k.wav --out results [--no-cuda-graph]

    <zluda>\\zluda.exe -- python compat/probes.py cuda --out results

`--runtime` is a folder from `afx_harness.py prepare` (NVIDIA's DLLs, never copied into
this repository). Under ZLUDA's default mode, cuBLAS/cuFFT loads are redirected to
ZLUDA's implementations; with `zluda.exe --nvcuda <zluda>\\nvcuda.dll --` only the driver
is replaced and NVIDIA's own cuBLAS/cuFFT run on top of it.
"""
from __future__ import annotations

import argparse
import ctypes as C
import faulthandler
import json
import os
import platform
import sys
import time
import traceback
import uuid
import wave
from pathlib import Path

import numpy as np

faulthandler.enable()

CU_RESULT = {0: "CUDA_SUCCESS", 1: "INVALID_VALUE", 2: "OUT_OF_MEMORY", 3: "NOT_INITIALIZED", 4: "DEINITIALIZED",
             100: "NO_DEVICE", 101: "INVALID_DEVICE", 200: "INVALID_IMAGE", 201: "INVALID_CONTEXT",
             209: "NO_BINARY_FOR_GPU", 218: "INVALID_PTX", 222: "UNSUPPORTED_PTX_VERSION", 300: "INVALID_SOURCE",
             301: "FILE_NOT_FOUND", 400: "INVALID_HANDLE", 500: "NOT_FOUND", 600: "NOT_READY",
             700: "ILLEGAL_ADDRESS", 701: "LAUNCH_OUT_OF_RESOURCES", 702: "LAUNCH_TIMEOUT", 719: "LAUNCH_FAILED",
             801: "NOT_SUPPORTED", 999: "UNKNOWN"}
CUBLAS_STATUS = {0: "SUCCESS", 1: "NOT_INITIALIZED", 3: "ALLOC_FAILED", 7: "INVALID_VALUE", 8: "ARCH_MISMATCH",
                 11: "MAPPING_ERROR", 13: "EXECUTION_FAILED", 14: "INTERNAL_ERROR", 15: "NOT_SUPPORTED",
                 16: "LICENSE_ERROR"}
CUFFT_RESULT = {0: "SUCCESS", 1: "INVALID_PLAN", 2: "ALLOC_FAILED", 3: "INVALID_TYPE", 4: "INVALID_VALUE",
                5: "INTERNAL_ERROR", 6: "EXEC_FAILED", 7: "SETUP_FAILED", 8: "INVALID_SIZE", 9: "UNALIGNED_DATA",
                14: "INVALID_DEVICE", 16: "NO_WORKSPACE", 17: "NOT_IMPLEMENTED", 19: "NOT_SUPPORTED"}
NVAFX_STATUS = {0: "SUCCESS", 1: "FAILED", 2: "INVALID_HANDLE", 3: "INVALID_PARAM", 4: "IMMUTABLE_PARAM",
                5: "INSUFFICIENT_DATA", 6: "EFFECT_NOT_AVAILABLE", 7: "OUTPUT_BUFFER_TOO_SMALL",
                8: "MODEL_LOAD_FAILED", 9: "32_SERVER_NOT_REGISTERED", 10: "32_COM_ERROR", 11: "GPU_UNSUPPORTED",
                12: "CUDA_CONTEXT_CREATION_FAILED"}

# Private driver table IDs that CUDA runtime builds request through cuGetExportTable. These IDs are
# published in ZLUDA's MIT-licensed source (dark_api/src/lib.rs); the probe only asks whether each is served.
EXPORT_TABLES = {
    "CUDART_INTERFACE": "6BD5FB6C-5BF4-E74A-8987-D93912FD9DF9",
    "TOOLS_TLS": "42D85A81-23F6-CB47-8298-F6E78A3AECDC",
    "TOOLS_RUNTIME_CALLBACK_HOOKS": "A094798C-2E74-2E74-93F2-0800200C0A66",
    "CONTEXT_LOCAL_STORAGE_INTERFACE_V0301": "C693336E-1121-DF11-A8C3-68F355D89593",
    "CTX_CREATE_BYPASS": "0CA50B8C-1004-929A-89A7-D0DF10E77286",
    "HEAP_ACCESS": "195BCBF4-D67D-024A-ACC5-1D29CEA631AE",
    "DEVICE_EXTENDED_RT": "B10541E1-F7C7-C74A-9F64-F223BE99F1E2",
    "INTEGRITY_CHECK": "D4082055-BDE6-704B-8D34-BA123C66E1F2",
    "CONTEXT_CHECKS": "263E8860-7CD2-6143-92F6-BBD5006DFA7E",
    "HYBRID_CUDART": "DD9E98A4-F410-4844-99B0-E2AEB7B432B5",
}

# Two small kernels of our own: a scale (basic PTX JIT path) and a 32-lane butterfly reduction with
# shfl.sync (warp semantics on wave32 hardware; NVIDIA's denoiser kernels use shfl).
PTX_TEST = r"""
.version 7.0
.target sm_52
.address_size 64

.visible .entry scale(
    .param .u64 p_x,
    .param .f32 p_a,
    .param .u32 p_n
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<5>;
    ld.param.u64 %rd1, [p_x];
    ld.param.f32 %f1, [p_a];
    ld.param.u32 %r1, [p_n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;
    cvta.to.global.u64 %rd2, %rd1;
    mul.wide.u32 %rd3, %r5, 4;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    mul.f32 %f3, %f2, %f1;
    st.global.f32 [%rd4], %f3;
DONE:
    ret;
}

.visible .entry warp_sum(
    .param .u64 p_out
)
{
    .reg .b32 %r<14>;
    .reg .b64 %rd<5>;
    ld.param.u64 %rd1, [p_out];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    shfl.sync.bfly.b32 %r3, %r2, 16, 31, -1;
    add.s32 %r4, %r2, %r3;
    shfl.sync.bfly.b32 %r5, %r4, 8, 31, -1;
    add.s32 %r6, %r4, %r5;
    shfl.sync.bfly.b32 %r7, %r6, 4, 31, -1;
    add.s32 %r8, %r6, %r7;
    shfl.sync.bfly.b32 %r9, %r8, 2, 31, -1;
    add.s32 %r10, %r8, %r9;
    shfl.sync.bfly.b32 %r11, %r10, 1, 31, -1;
    add.s32 %r12, %r10, %r11;
    mul.wide.u32 %rd3, %r1, 4;
    add.s64 %rd4, %rd2, %rd3;
    st.global.u32 [%rd4], %r12;
    ret;
}
"""


class Record:
    def __init__(self, probe: str, args):
        self.data = {"probe": probe, "tag": args.tag, "argv": sys.argv, "platform": platform.platform(),
                     "python": sys.version.split()[0], "env": {k: os.environ.get(k) for k in
                                                              ("ZLUDA_CC", "ZLUDA_SM", "HIP_PATH", "NVAFX_SDK_DIR")},
                     "steps": [], "verdict": "incomplete"}
        self.out = Path(args.out) / f"probe_{probe}{'_' + args.tag if args.tag else ''}.json"
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.save()

    def step(self, name: str, ok: bool, status=None, detail=None, ms: float | None = None):
        s = {"step": name, "ok": bool(ok)}
        if status is not None:
            s["status"] = status
        if detail is not None:
            s["detail"] = detail
        if ms is not None:
            s["ms"] = round(ms, 2)
        self.data["steps"].append(s)
        print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f" -> {status}" if status is not None else "")
              + (f" {detail}" if detail is not None else ""), flush=True)
        self.save()  # write after every step: a native crash still leaves the last good step on disk
        return ok

    def finish(self, verdict: str):
        self.data["verdict"] = verdict
        self.save()
        print(f"verdict: {verdict}")

    def save(self):
        self.out.write_text(json.dumps(self.data, indent=1, default=str), encoding="utf-8")


def load(names: list[str], runtime: str | None = None):
    """Load the first library that exists. Plain names go through the normal search (so ZLUDA's
    redirection applies); runtime-relative names are tried as absolute paths first."""
    errors = []
    for n in names:
        cands = [n]
        if runtime and not os.path.isabs(n):
            cands.insert(0, str(Path(runtime) / n))
        for c in cands:
            if c != n and not Path(c).exists():
                continue
            try:
                return C.CDLL(c), c
            except OSError as e:
                errors.append(f"{c}: {e}")
    raise OSError("; ".join(errors) or f"none of {names} found")


def setup_dll_dirs(runtime: str | None):
    if runtime:
        rt = str(Path(runtime).resolve())
        os.environ["PATH"] = rt + os.pathsep + os.environ.get("PATH", "")
        os.environ.setdefault("NVAFX_SDK_DIR", rt)
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(rt)


class Cuda:
    def __init__(self):
        self.lib, self.path = load(["nvcuda.dll"] if os.name == "nt" else ["libcuda.so.1", "libcuda.so"])
        L = self.lib
        for name, res, args in [
            ("cuInit", C.c_int, [C.c_uint]), ("cuDriverGetVersion", C.c_int, [C.POINTER(C.c_int)]),
            ("cuDeviceGetCount", C.c_int, [C.POINTER(C.c_int)]), ("cuDeviceGet", C.c_int, [C.POINTER(C.c_int), C.c_int]),
            ("cuDeviceGetName", C.c_int, [C.c_char_p, C.c_int, C.c_int]),
            ("cuDeviceGetAttribute", C.c_int, [C.POINTER(C.c_int), C.c_int, C.c_int]),
            ("cuDeviceTotalMem_v2", C.c_int, [C.POINTER(C.c_size_t), C.c_int]),
            ("cuDevicePrimaryCtxRetain", C.c_int, [C.POINTER(C.c_void_p), C.c_int]),
            ("cuCtxSetCurrent", C.c_int, [C.c_void_p]),
            ("cuMemAlloc_v2", C.c_int, [C.POINTER(C.c_uint64), C.c_size_t]),
            ("cuMemFree_v2", C.c_int, [C.c_uint64]),
            ("cuMemsetD32_v2", C.c_int, [C.c_uint64, C.c_uint, C.c_size_t]),
            ("cuMemcpyHtoD_v2", C.c_int, [C.c_uint64, C.c_void_p, C.c_size_t]),
            ("cuMemcpyDtoH_v2", C.c_int, [C.c_void_p, C.c_uint64, C.c_size_t]),
            ("cuCtxSynchronize", C.c_int, []),
            ("cuGetExportTable", C.c_int, [C.POINTER(C.c_void_p), C.c_void_p]),
            ("cuModuleLoadData", C.c_int, [C.POINTER(C.c_void_p), C.c_char_p]),
            ("cuModuleGetFunction", C.c_int, [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p]),
            ("cuLaunchKernel", C.c_int, [C.c_void_p, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                                         C.c_uint, C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)]),
        ]:
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
        self.ctx = None

    def name(self, rc: int) -> str:
        return CU_RESULT.get(rc, f"CUresult {rc}")

    def init_context(self, rec: Record | None = None) -> bool:
        L = self.lib
        rc = L.cuInit(0)
        if rec:
            rec.step("cuInit", rc == 0, self.name(rc))
        if rc:
            return False
        dev = C.c_int()
        rc = L.cuDeviceGet(C.byref(dev), 0)
        ctx = C.c_void_p()
        rc = rc or L.cuDevicePrimaryCtxRetain(C.byref(ctx), dev)
        rc = rc or L.cuCtxSetCurrent(ctx)
        if rec:
            rec.step("primary context", rc == 0, self.name(rc))
        self.ctx = ctx
        return rc == 0

    def alloc(self, nbytes: int) -> int:
        p = C.c_uint64()
        rc = self.lib.cuMemAlloc_v2(C.byref(p), nbytes)
        if rc:
            raise RuntimeError(f"cuMemAlloc_v2 -> {self.name(rc)}")
        return p.value

    def htod(self, dptr: int, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        rc = self.lib.cuMemcpyHtoD_v2(dptr, arr.ctypes.data, arr.nbytes)
        if rc:
            raise RuntimeError(f"cuMemcpyHtoD_v2 -> {self.name(rc)}")

    def dtoh(self, arr: np.ndarray, dptr: int):
        rc = self.lib.cuMemcpyDtoH_v2(arr.ctypes.data, dptr, arr.nbytes)
        if rc:
            raise RuntimeError(f"cuMemcpyDtoH_v2 -> {self.name(rc)}")


def probe_cuda(args) -> int:
    rec = Record("cuda", args)
    try:
        cu = Cuda()
    except OSError as e:
        rec.step("load nvcuda", False, detail=str(e))
        rec.finish("driver library not loadable")
        return 0
    rec.step("load nvcuda", True, detail=cu.path)
    L = cu.lib
    if not cu.init_context(rec):
        rec.finish("driver init failed")
        return 0
    v, n, dev = C.c_int(), C.c_int(), C.c_int()
    L.cuDriverGetVersion(C.byref(v))
    L.cuDeviceGetCount(C.byref(n))
    L.cuDeviceGet(C.byref(dev), 0)
    buf = C.create_string_buffer(256)
    L.cuDeviceGetName(buf, 256, dev)
    attrs = {}
    for label, code in [("cc_major", 75), ("cc_minor", 76), ("warp_size", 10), ("sm_count", 16),
                        ("max_threads_per_block", 1), ("max_shared_per_block", 8), ("clock_khz", 13),
                        ("integrated", 18), ("unified_addressing", 41), ("pci_bus", 33)]:
        x = C.c_int(-1)
        rc = L.cuDeviceGetAttribute(C.byref(x), code, dev)
        attrs[label] = x.value if rc == 0 else cu.name(rc)
    mem = C.c_size_t()
    L.cuDeviceTotalMem_v2(C.byref(mem), dev)
    rec.step("device", True, detail={"driver_version": v.value, "count": n.value, "name": buf.value.decode(
        "utf-8", "replace"), "total_mem": mem.value, **attrs})
    rec.data["device"] = {"name": buf.value.decode("utf-8", "replace"), **attrs}

    # memory round trip with a driver memset
    try:
        d = cu.alloc(4096)
        rc = L.cuMemsetD32_v2(d, 0x3F800000, 1024)
        host = np.zeros(1024, np.float32)
        cu.dtoh(host, d)
        rec.step("memset/copy round trip", rc == 0 and bool(np.all(host == 1.0)), cu.name(rc))
        L.cuMemFree_v2(d)
    except RuntimeError as e:
        rec.step("memset/copy round trip", False, detail=str(e))

    # private tables
    served = {}
    for name, guid in EXPORT_TABLES.items():
        g = (C.c_ubyte * 16)(*uuid.UUID(guid).bytes)
        tbl = C.c_void_p()
        rc = L.cuGetExportTable(C.byref(tbl), C.cast(g, C.c_void_p))
        served[name] = cu.name(rc)
    rec.step("cuGetExportTable known IDs", all(v == "CUDA_SUCCESS" for v in served.values()), detail=served)

    # PTX JIT: our own kernels
    mod = C.c_void_p()
    t0 = time.perf_counter()
    rc = L.cuModuleLoadData(C.byref(mod), PTX_TEST.encode())
    rec.step("cuModuleLoadData (test PTX)", rc == 0, cu.name(rc), ms=(time.perf_counter() - t0) * 1e3)
    if rc == 0:
        for kname, check in (("scale", "scale"), ("warp_sum", "warp")):
            fn = C.c_void_p()
            rc = L.cuModuleGetFunction(C.byref(fn), mod, kname.encode())
            if rc:
                rec.step(f"get {kname}", False, cu.name(rc))
                continue
            try:
                if check == "scale":
                    n_el = 1000
                    x = np.arange(n_el, dtype=np.float32)
                    d = cu.alloc(x.nbytes)
                    cu.htod(d, x)
                    p_x, p_a, p_n = C.c_uint64(d), C.c_float(2.5), C.c_uint(n_el)
                    params = (C.c_void_p * 3)(C.addressof(p_x), C.addressof(p_a), C.addressof(p_n))
                    rc = L.cuLaunchKernel(fn, (n_el + 255) // 256, 1, 1, 256, 1, 1, 0, None, params, None)
                    rc = rc or L.cuCtxSynchronize()
                    y = np.empty_like(x)
                    cu.dtoh(y, d)
                    rec.step("launch scale", rc == 0 and np.allclose(y, x * 2.5), cu.name(rc),
                             detail={"max_err": float(np.max(np.abs(y - x * 2.5)))})
                else:
                    d = cu.alloc(64 * 4)
                    p_o = C.c_uint64(d)
                    params = (C.c_void_p * 1)(C.addressof(p_o))
                    rc = L.cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, None, params, None)
                    rc = rc or L.cuCtxSynchronize()
                    y = np.empty(64, np.int32)
                    cu.dtoh(y, d)
                    rec.step("launch warp_sum (shfl.sync, 32 lanes)", rc == 0 and bool(np.all(y == 496)), cu.name(rc),
                             detail={"unique_values": sorted(set(int(v) for v in y))[:8]})
            except RuntimeError as e:
                rec.step(f"launch {kname}", False, detail=str(e))
    ok = all(s["ok"] for s in rec.data["steps"])
    rec.finish("all driver checks passed" if ok else "some driver checks failed")
    return 0


def probe_cublas(args) -> int:
    rec = Record("cublas", args)
    setup_dll_dirs(args.runtime)
    try:
        cu = Cuda()
        rec.step("load nvcuda", True, detail=cu.path)
        if not cu.init_context(rec):
            rec.finish("driver init failed")
            return 0
        lib, path = load(["cublas64_12.dll"] if os.name == "nt" else ["libcublas.so.12"], None)
        rec.step("load cublas", True, detail=path)
    except OSError as e:
        rec.step("load", False, detail=str(e))
        rec.finish("library not loadable")
        return 0
    for name, args_ in [("cublasCreate_v2", [C.POINTER(C.c_void_p)]), ("cublasDestroy_v2", [C.c_void_p]),
                        ("cublasSetStream_v2", [C.c_void_p, C.c_void_p]),
                        ("cublasSgemm_v2", [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int,
                                            C.POINTER(C.c_float), C.c_uint64, C.c_int, C.c_uint64, C.c_int,
                                            C.POINTER(C.c_float), C.c_uint64, C.c_int])]:
        f = getattr(lib, name)
        f.restype, f.argtypes = C.c_int, args_
    h = C.c_void_p()
    rc = lib.cublasCreate_v2(C.byref(h))
    rec.step("cublasCreate_v2", rc == 0, CUBLAS_STATUS.get(rc, rc))
    if rc:
        rec.finish("cuBLAS handle creation failed")
        return 0
    rc = lib.cublasSetStream_v2(h, None)
    rec.step("cublasSetStream_v2", rc == 0, CUBLAS_STATUS.get(rc, rc))
    rng = np.random.default_rng(0)
    for m, n, k in ((64, 64, 64), (257, 129, 480), (1, 512, 1024)):
        a = rng.standard_normal((m, k)).astype(np.float32)
        b = rng.standard_normal((k, n)).astype(np.float32)
        want = a @ b
        try:
            da, db, dc = cu.alloc(a.nbytes), cu.alloc(b.nbytes), cu.alloc(want.nbytes)
            cu.htod(da, np.asfortranarray(a).ravel(order="K"))
            cu.htod(db, np.asfortranarray(b).ravel(order="K"))
            alpha, beta = C.c_float(1.0), C.c_float(0.0)
            t0 = time.perf_counter()
            rc = lib.cublasSgemm_v2(h, 0, 0, m, n, k, C.byref(alpha), da, m, db, k, C.byref(beta), dc, m)
            rc2 = cu.lib.cuCtxSynchronize()
            got = np.empty(m * n, np.float32)
            cu.dtoh(got, dc)
            got = got.reshape((n, m)).T
            err = float(np.max(np.abs(got - want)) / (np.max(np.abs(want)) + 1e-12))
            rec.step(f"cublasSgemm_v2 {m}x{n}x{k}", rc == 0 and rc2 == 0 and err < 1e-4, CUBLAS_STATUS.get(rc, rc),
                     detail={"max_rel_err": err}, ms=(time.perf_counter() - t0) * 1e3)
        except RuntimeError as e:
            rec.step(f"cublasSgemm_v2 {m}x{n}x{k}", False, detail=str(e))
    lib.cublasDestroy_v2(h)
    ok = all(s["ok"] for s in rec.data["steps"])
    rec.finish("cuBLAS calls used by NVIDIA's loader work" if ok else "cuBLAS checks failed")
    return 0


def probe_cufft(args) -> int:
    rec = Record("cufft", args)
    setup_dll_dirs(args.runtime)
    try:
        cu = Cuda()
        rec.step("load nvcuda", True, detail=cu.path)
        if not cu.init_context(rec):
            rec.finish("driver init failed")
            return 0
        lib, path = load(["cufft64_11.dll"] if os.name == "nt" else ["libcufft.so.11"], None)
        rec.step("load cufft", True, detail=path)
    except OSError as e:
        rec.step("load", False, detail=str(e))
        rec.finish("library not loadable")
        return 0
    I = C.c_int
    for name, args_ in [("cufftPlan1d", [C.POINTER(I), I, I, I]),
                        ("cufftPlanMany", [C.POINTER(I), I, C.POINTER(I), C.POINTER(I), I, I, C.POINTER(I), I, I, I, I]),
                        ("cufftExecR2C", [I, C.c_uint64, C.c_uint64]), ("cufftExecC2R", [I, C.c_uint64, C.c_uint64]),
                        ("cufftSetStream", [I, C.c_void_p]), ("cufftDestroy", [I])]:
        f = getattr(lib, name)
        f.restype, f.argtypes = I, args_
    R2C, C2R = 0x2A, 0x2C
    rng = np.random.default_rng(1)
    for N, batch, kind in ((960, 4, "plan1d"), (1024, 8, "planMany"), (1920, 3, "planMany_embed")):
        x = rng.standard_normal((batch, N)).astype(np.float32)
        want = np.fft.rfft(x, axis=1).astype(np.complex64)
        nc = N // 2 + 1
        plan = I()
        try:
            if kind == "plan1d":
                rc = lib.cufftPlan1d(C.byref(plan), N, R2C, batch)
            else:
                n_arr = (I * 1)(N)
                if kind == "planMany":
                    rc = lib.cufftPlanMany(C.byref(plan), 1, n_arr, None, 1, N, None, 1, nc, R2C, batch)
                else:
                    inemb, onemb = (I * 1)(N), (I * 1)(nc)
                    rc = lib.cufftPlanMany(C.byref(plan), 1, n_arr, inemb, 1, N, onemb, 1, nc, R2C, batch)
            rec.step(f"{kind} R2C N={N} batch={batch}", rc == 0, CUFFT_RESULT.get(rc, rc))
            if rc:
                continue
            lib.cufftSetStream(plan, None)
            din, dout = cu.alloc(x.nbytes), cu.alloc(batch * nc * 8)
            cu.htod(din, x)
            rc = lib.cufftExecR2C(plan, din, dout)
            rc2 = cu.lib.cuCtxSynchronize()
            got = np.empty(batch * nc, np.complex64)
            cu.dtoh(got, dout)
            err = float(np.max(np.abs(got.reshape(batch, nc) - want)) / (np.max(np.abs(want)) + 1e-12))
            rec.step(f"  ExecR2C", rc == 0 and rc2 == 0 and err < 1e-4, CUFFT_RESULT.get(rc, rc),
                     detail={"max_rel_err": err})
            lib.cufftDestroy(plan)
            # inverse
            p2 = I()
            n_arr = (I * 1)(N)
            rc = lib.cufftPlanMany(C.byref(p2), 1, n_arr, None, 1, nc, None, 1, N, C2R, batch)
            if rc == 0:
                dback = cu.alloc(x.nbytes)
                rc = lib.cufftExecC2R(p2, dout, dback)
                cu.lib.cuCtxSynchronize()
                back = np.empty(batch * N, np.float32)
                cu.dtoh(back, dback)
                err = float(np.max(np.abs(back.reshape(batch, N) / N - x)))
                rec.step(f"  ExecC2R round trip", rc == 0 and err < 1e-4, CUFFT_RESULT.get(rc, rc),
                         detail={"max_abs_err": err})
                lib.cufftDestroy(p2)
            else:
                rec.step("  C2R plan", False, CUFFT_RESULT.get(rc, rc))
        except RuntimeError as e:
            rec.step(f"{kind}", False, detail=str(e))
    ok = all(s["ok"] for s in rec.data["steps"])
    rec.finish("cuFFT calls used by NVIDIA's loader work" if ok else "cuFFT checks failed")
    return 0


def probe_trt(args) -> int:
    """TensorRT runtime creation on its own (no engine: NVIDIA's engines are encrypted and only
    NVIDIA's loader may open them)."""
    rec = Record("trt", args)
    setup_dll_dirs(args.runtime)
    try:
        lib, path = load(["nvinfer_10.dll"] if os.name == "nt" else ["libnvinfer.so.10"], args.runtime)
        rec.step("load nvinfer", True, detail=path)
    except OSError as e:
        rec.step("load nvinfer", False, detail=str(e))
        rec.finish("TensorRT not loadable")
        return 0
    lib.getInferLibVersion.restype = C.c_int
    ver = lib.getInferLibVersion()
    rec.step("getInferLibVersion", True, detail=ver)
    messages = []
    LOGFN = C.CFUNCTYPE(None, C.c_void_p, C.c_int, C.c_char_p)
    DTORFN = C.CFUNCTYPE(C.c_void_p, C.c_void_p, C.c_uint)

    def _log(_self, sev, msg):
        m = msg.decode("utf-8", "replace") if msg else ""
        messages.append([sev, m[:400]])
        print(f"  [trt sev={sev}] {m[:200]}", flush=True)

    log_cb, dtor_cb = LOGFN(_log), DTORFN(lambda s, f: s)
    vtable = (C.c_void_p * 2)(C.cast(log_cb, C.c_void_p), C.cast(dtor_cb, C.c_void_p))
    logger = (C.c_void_p * 1)(C.cast(vtable, C.c_void_p))  # ILogger object: just a vtable pointer
    lib.createInferRuntime_INTERNAL.restype = C.c_void_p
    lib.createInferRuntime_INTERNAL.argtypes = [C.c_void_p, C.c_int]
    t0 = time.perf_counter()
    rt = lib.createInferRuntime_INTERNAL(C.cast(logger, C.c_void_p), ver)
    rec.step("createInferRuntime", bool(rt), detail={"messages": messages[-20:]}, ms=(time.perf_counter() - t0) * 1e3)
    rec.data["trt_messages"] = messages
    rec.finish("TensorRT runtime created" if rt else "TensorRT runtime creation failed")
    return 0


# ---- tensor-core (mma) forms used by TensorRT's Ampere kernels ----------------------------------
# name: (PTX form, M, K, input kind, accumulator kind). Fragment layouts follow the PTX ISA.
MMA_FORMS = {
    "m16n8k16_f32_f16": ("m16n8k16.row.col.f32.f16.f16.f32", 16, 16, "f16", "f32"),
    "m16n8k16_f32_bf16": ("m16n8k16.row.col.f32.bf16.bf16.f32", 16, 16, "bf16", "f32"),
    "m16n8k16_f16_f16": ("m16n8k16.row.col.f16.f16.f16.f16", 16, 16, "f16", "f16"),
    "m16n8k8_f32_f16": ("m16n8k8.row.col.f32.f16.f16.f32", 16, 8, "f16", "f32"),
    "m16n8k8_f16_f16": ("m16n8k8.row.col.f16.f16.f16.f16", 16, 8, "f16", "f16"),
    "m16n8k8_f32_bf16": ("m16n8k8.row.col.f32.bf16.bf16.f32", 16, 8, "bf16", "f32"),
    "m16n8k8_f32_tf32": ("m16n8k8.row.col.f32.tf32.tf32.f32", 16, 8, "tf32", "f32"),
    "m16n8k32_s32_s8": ("m16n8k32.row.col.s32.s8.s8.s32", 16, 32, "s8", "s32"),
    "m16n8k16_s32_s8": ("m16n8k16.row.col.s32.s8.s8.s32", 16, 16, "s8", "s32"),
    "m8n8k16_s32_s8": ("m8n8k16.row.col.s32.s8.s8.s32", 8, 16, "s8", "s32"),
}
_EPC = {"f16": 2, "bf16": 2, "tf32": 1, "s8": 4}


def mma_layout(M: int, K: int, kind: str, acc: str):
    """Per-lane register contents as lists of (row, col) element coordinates, per the PTX ISA."""
    epc = _EPC[kind]
    halves = (K // epc) // 4
    lanes = []
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        a, b = [], []
        for h in range(halves):
            for row in ([g, g + 8] if M == 16 else [g]):
                a.append([(row, (t + 4 * h) * epc + e) for e in range(epc)])
            b.append([((t + 4 * h) * epc + e, g) for e in range(epc)])
        rows = [g, g + 8] if M == 16 else [g]
        if acc == "f16":
            c = [[(r, 2 * t), (r, 2 * t + 1)] for r in rows]
        else:
            c = [[(r, 2 * t + i)] for r in rows for i in range(2)]
        lanes.append((a, b, c))
    return lanes


def _q(x: np.ndarray, kind: str) -> np.ndarray:
    if kind == "f16":
        return x.astype(np.float16).astype(np.float64)
    if kind == "bf16":
        return (np.ascontiguousarray(x, np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32).astype(np.float64)
    if kind == "tf32":
        return (np.ascontiguousarray(x, np.float32).view(np.uint32) & 0xFFFFE000).view(np.float32).astype(np.float64)
    return x.astype(np.float64)


def _pack(vals, kind: str) -> int:
    if kind == "f16":
        return int(np.array(vals, np.float16).view(np.uint16)[0]) | (int(np.array(vals, np.float16).view(np.uint16)[1]) << 16)
    if kind == "bf16":
        u = np.array(vals, np.float32).view(np.uint32) >> 16
        return int(u[0]) | (int(u[1]) << 16)
    if kind == "tf32":
        return int(np.array(vals, np.float32).view(np.uint32)[0])
    return int(np.array(vals, np.int8).view(np.uint8).astype(np.uint32) @ np.array([1, 1 << 8, 1 << 16, 1 << 24], np.uint32))


def mma_ptx(form: str, na: int, nb: int, nc: int, acc: str) -> str:
    ld_c = "ld.global.f32" if acc == "f32" else "ld.global.b32"
    st_d = "st.global.f32" if acc == "f32" else "st.global.b32"
    regs = lambda p, n: "{" + ", ".join(f"%{p}{i}" for i in range(n)) + "}"
    lines = [".version 7.0", ".target sm_80", ".address_size 64", "",
             ".visible .entry mma_test(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u64 pd)", "{",
             f"    .reg .b32 %a<{na}>;", f"    .reg .b32 %b<{nb}>;",
             f"    .reg .{'f32' if acc == 'f32' else 'b32'} %c<{nc}>;", f"    .reg .{'f32' if acc == 'f32' else 'b32'} %d<{nc}>;",
             "    .reg .b32 %lane;", "    .reg .b64 %p<4>;", "    .reg .b64 %q<4>;", "    .reg .b64 %off<4>;",
             "    mov.u32 %lane, %tid.x;"]
    for i, (nm, n) in enumerate((("pa", na), ("pb", nb), ("pc", nc), ("pd", nc))):
        lines += [f"    ld.param.u64 %p{i}, [{nm}];", f"    cvta.to.global.u64 %p{i}, %p{i};",
                  f"    mul.wide.u32 %off{i}, %lane, {4 * n};", f"    add.s64 %q{i}, %p{i}, %off{i};"]
    lines += [f"    ld.global.b32 %a{i}, [%q0+{4 * i}];" for i in range(na)]
    lines += [f"    ld.global.b32 %b{i}, [%q1+{4 * i}];" for i in range(nb)]
    lines += [f"    {ld_c} %c{i}, [%q2+{4 * i}];" for i in range(nc)]
    lines += [f"    mma.sync.aligned.{form} {regs('d', nc)}, {regs('a', na)}, {regs('b', nb)}, {regs('c', nc)};"]
    lines += [f"    {st_d} [%q3+{4 * i}], %d{i};" for i in range(nc)]
    lines += ["    ret;", "}", ""]
    return "\n".join(lines)


def mma_fragments(name: str, rng):
    """Random A, B, C for one mma form, packed into per-lane registers, plus the expected D."""
    form, M, K, kind, acc = MMA_FORMS[name]
    lay = mma_layout(M, K, kind, acc)
    if kind == "s8":
        A = rng.integers(-20, 20, (M, K)); B = rng.integers(-20, 20, (K, 8)); Cm = rng.integers(-500, 500, (M, 8))
        want = (A @ B + Cm).astype(np.float64)
    else:
        A = rng.standard_normal((M, K)).astype(np.float32); B = rng.standard_normal((K, 8)).astype(np.float32)
        Cm = rng.standard_normal((M, 8)).astype(np.float32)
        Cq = Cm.astype(np.float16).astype(np.float64) if acc == "f16" else Cm.astype(np.float64)
        want = _q(A, kind) @ _q(B, kind) + Cq
    a_host = np.array([[_pack([A[r, c] for r, c in reg], kind) for reg in lay[l][0]] for l in range(32)], np.uint32)
    b_host = np.array([[_pack([B[r, c] for r, c in reg], kind) for reg in lay[l][1]] for l in range(32)], np.uint32)
    if acc == "f32":
        c_host = np.array([[Cm[reg[0]] for reg in lay[l][2]] for l in range(32)], np.float32)
    elif acc == "f16":
        c_host = np.array([[_pack([Cm[rc] for rc in reg], "f16") for reg in lay[l][2]] for l in range(32)], np.uint32)
    else:
        c_host = np.array([[np.int32(Cm[reg[0]]).view(np.uint32) for reg in lay[l][2]] for l in range(32)], np.uint32)
    return lay, a_host, b_host, c_host, want


def mma_unpack(name: str, lay, out: np.ndarray) -> np.ndarray:
    form, M, K, kind, acc = MMA_FORMS[name]
    got = np.zeros((M, 8))
    for l in range(32):
        for i, reg in enumerate(lay[l][2]):
            if acc == "f32":
                got[reg[0]] = out[l, i]
            elif acc == "f16":
                halves = np.array([out[l, i]], np.uint32).view(np.float16)
                got[reg[0]], got[reg[1]] = halves[0], halves[1]
            else:
                got[reg[0]] = np.uint32(out[l, i]).view(np.int32)
    return got


def mma_check(name: str, lay, out: np.ndarray, want: np.ndarray) -> tuple[bool, float]:
    kind, acc = MMA_FORMS[name][3], MMA_FORMS[name][4]
    got = mma_unpack(name, lay, out)
    if kind == "s8":
        return bool(np.array_equal(got, want)), float(np.max(np.abs(got - want)))
    err = float(np.max(np.abs(got - want)) / (np.max(np.abs(want)) + 1e-12))
    return err < (2e-2 if acc == "f16" else 2e-3), err


def mma_reference_output(name: str, lay, want: np.ndarray, like: np.ndarray) -> np.ndarray:
    """What a correct GPU would write back: D packed into the per-lane D fragment (for tests)."""
    acc = MMA_FORMS[name][4]
    out = np.zeros_like(like)
    for l in range(32):
        for i, reg in enumerate(lay[l][2]):
            if acc == "f32":
                out[l, i] = want[reg[0]]
            elif acc == "f16":
                out[l, i] = _pack([want[rc] for rc in reg], "f16")
            else:
                out[l, i] = np.int32(want[reg[0]]).view(np.uint32)
    return out


def probe_mma(args) -> int:
    rec = Record("mma", args)
    try:
        cu = Cuda()
    except OSError as e:
        rec.step("load nvcuda", False, detail=str(e))
        rec.finish("driver library not loadable")
        return 0
    rec.step("load nvcuda", True, detail=cu.path)
    if not cu.init_context(rec):
        rec.finish("driver init failed")
        return 0
    L = cu.lib
    rng = np.random.default_rng(3)
    forms = [f for f in MMA_FORMS if not args.forms or f in args.forms.split(",")]
    for name in forms:
        form, M, K, kind, acc = MMA_FORMS[name]
        lay, a_host, b_host, c_host, want = mma_fragments(name, rng)
        na, nb, nc = len(lay[0][0]), len(lay[0][1]), len(lay[0][2])
        mod = C.c_void_p()
        rc = L.cuModuleLoadData(C.byref(mod), mma_ptx(form, na, nb, nc, acc).encode())
        if rc:
            rec.step(f"mma {name}: load PTX", False, cu.name(rc))
            continue
        fn = C.c_void_p()
        rc = L.cuModuleGetFunction(C.byref(fn), mod, b"mma_test")
        if rc:
            rec.step(f"mma {name}: get function", False, cu.name(rc))
            continue
        try:
            bufs = [cu.alloc(x.nbytes) for x in (a_host, b_host, c_host, c_host)]
            for d, x in zip(bufs[:3], (a_host, b_host, c_host)):
                cu.htod(d, x)
            ptrs = [C.c_uint64(d) for d in bufs]
            params = (C.c_void_p * 4)(*[C.addressof(p_) for p_ in ptrs])
            rc = L.cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, None, params, None) or L.cuCtxSynchronize()
            out = np.empty_like(c_host)
            cu.dtoh(out, bufs[3])
        except RuntimeError as e:
            rec.step(f"mma {name}", False, detail=str(e))
            continue
        ok, err = mma_check(name, lay, out, want)
        rec.step(f"mma {name}", rc == 0 and ok, cu.name(rc), detail={"max_err": err})
    ok = all(s["ok"] for s in rec.data["steps"])
    rec.finish("all mma forms correct" if ok else "some mma forms unsupported or wrong")
    return 0


def read_wav_mono(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif sw == 4:
        x = np.frombuffer(raw, "<f4").astype(np.float32)
    else:
        raise ValueError(f"unsupported sample width {sw}")
    return (x.reshape(-1, ch).mean(axis=1) if ch > 1 else x), sr


def write_wav_mono(path: str, x: np.ndarray, sr: int):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def probe_nvafx(args) -> int:
    """NVIDIA's own loader, step by step: the same calls as effects_demo, with every status recorded."""
    rec = Record("nvafx", args)
    setup_dll_dirs(args.runtime)
    try:
        lib, path = load(["NVAudioEffects.dll"], args.runtime)
        rec.step("load NVAudioEffects", True, detail=path)
    except OSError as e:
        rec.step("load NVAudioEffects", False, detail=str(e))
        rec.finish("NVIDIA loader (or one of its imports) not loadable")
        return 0
    S = lambda rc: NVAFX_STATUS.get(rc, rc)  # noqa: E731
    H = C.c_void_p
    for name, args_ in [("NvAFX_GetEffectList", [C.POINTER(C.c_int), C.POINTER(C.POINTER(C.c_char_p))]),
                        ("NvAFX_CreateEffect", [C.c_char_p, C.POINTER(H)]), ("NvAFX_DestroyEffect", [H]),
                        ("NvAFX_SetString", [H, C.c_char_p, C.c_char_p]), ("NvAFX_SetU32", [H, C.c_char_p, C.c_uint]),
                        ("NvAFX_SetFloat", [H, C.c_char_p, C.c_float]),
                        ("NvAFX_GetU32", [H, C.c_char_p, C.POINTER(C.c_uint)]),
                        ("NvAFX_GetSupportedDevices", [H, C.POINTER(C.c_int), C.POINTER(C.c_int)]),
                        ("NvAFX_Load", [H]),
                        ("NvAFX_Run", [H, C.POINTER(C.POINTER(C.c_float)), C.POINTER(C.POINTER(C.c_float)),
                                       C.c_uint, C.c_uint])]:
        f = getattr(lib, name)
        f.restype, f.argtypes = C.c_int, args_
    n = C.c_int()
    lst = C.POINTER(C.c_char_p)()
    rc = lib.NvAFX_GetEffectList(C.byref(n), C.byref(lst))
    effects = [lst[i].decode() for i in range(n.value)] if rc == 0 else []
    rec.step("NvAFX_GetEffectList", rc == 0, S(rc), detail=effects)
    h = H()
    rc = lib.NvAFX_CreateEffect(args.effect.encode(), C.byref(h))
    if not rec.step(f"NvAFX_CreateEffect({args.effect})", rc == 0, S(rc)):
        rec.finish("effect creation failed")
        return 0
    rc = lib.NvAFX_SetString(h, b"model_path", str(Path(args.model).resolve()).encode())
    if not rec.step("NvAFX_SetString(model_path)", rc == 0, S(rc)):
        rec.finish("model path rejected")
        return 0
    if args.no_cuda_graph:
        rc = lib.NvAFX_SetU32(h, b"disable_cuda_graph", 1)
        rec.step("NvAFX_SetU32(disable_cuda_graph=1)", rc == 0, S(rc))
    rc = lib.NvAFX_SetFloat(h, b"intensity_ratio", C.c_float(args.intensity))
    rec.step("NvAFX_SetFloat(intensity_ratio)", rc == 0, S(rc))
    num = C.c_int(0)
    rc = lib.NvAFX_GetSupportedDevices(h, C.byref(num), None)
    rec.step("NvAFX_GetSupportedDevices (sizing)", rc in (0, 7) and num.value > 0, S(rc), detail={"num": num.value})
    if num.value > 0:
        devs = (C.c_int * num.value)()
        rc = lib.NvAFX_GetSupportedDevices(h, C.byref(num), devs)
        rec.step("NvAFX_GetSupportedDevices", rc == 0, S(rc), detail=list(devs))
    t0 = time.perf_counter()
    rc = lib.NvAFX_Load(h)
    if not rec.step("NvAFX_Load (decrypt + deserialize + init, inside NVIDIA's code)", rc == 0, S(rc),
                    ms=(time.perf_counter() - t0) * 1e3):
        rec.finish("model load failed")
        return 0
    params = {}
    for p in ("input_sample_rate", "output_sample_rate", "num_input_channels", "num_output_channels",
              "num_input_samples_per_frame", "num_output_samples_per_frame"):
        v = C.c_uint(0)
        rc = lib.NvAFX_GetU32(h, p.encode(), C.byref(v))
        params[p] = v.value if rc == 0 else S(rc)
    rec.step("NvAFX_GetU32 parameters", True, detail=params)
    clean = None
    if args.clean:
        import quality
        clean = quality.read(args.clean)
        x, sr = quality.mix(clean, args.noise, args.snr), quality.SR
        quality.write(Path(args.out) / f"nvafx_{args.tag or 'out'}_noisy.wav", x)
        rec.step("test mixture", True, detail={"clean": args.clean, "noise": args.noise, "snr_db": args.snr})
    else:
        x, sr = read_wav_mono(args.input)
    fin = int(params.get("num_input_samples_per_frame") or 0)
    fout = int(params.get("num_output_samples_per_frame") or fin)
    if not fin or sr != params.get("input_sample_rate"):
        rec.step("input format", False, detail={"wav_rate": sr, "frame": fin})
        rec.finish("input does not match model")
        return 0
    frames = len(x) // fin
    out = np.zeros(frames * fout, np.float32)
    ib = np.zeros(fin, np.float32)
    ob = np.zeros(fout, np.float32)
    ip = (C.POINTER(C.c_float) * 1)(ib.ctypes.data_as(C.POINTER(C.c_float)))
    op = (C.POINTER(C.c_float) * 1)(ob.ctypes.data_as(C.POINTER(C.c_float)))
    times, first_err = [], None
    for i in range(frames):
        ib[:] = x[i * fin:(i + 1) * fin]
        t0 = time.perf_counter()
        rc = lib.NvAFX_Run(h, ip, op, fin, 1)
        times.append((time.perf_counter() - t0) * 1e3)
        if rc:
            first_err = (i, S(rc))
            break
        out[i * fout:(i + 1) * fout] = ob
    ok = first_err is None
    rec.step("NvAFX_Run over the file", ok, S(0) if ok else first_err[1],
             detail={"frames": frames, "first_failure_frame": first_err[0] if first_err else None,
                     "ms_per_frame_median": float(np.median(times)) if times else None,
                     "ms_per_frame_p99": float(np.percentile(times, 99)) if times else None})
    if ok:
        wav_out = Path(args.out) / f"nvafx_{args.tag or 'out'}.wav"
        write_wav_mono(str(wav_out), out, params.get("output_sample_rate") or sr)
        xin = x[:len(out)]
        stats = {"in_rms": float(np.sqrt(np.mean(xin ** 2))), "out_rms": float(np.sqrt(np.mean(out ** 2))),
                 "nan": bool(np.isnan(out).any()), "all_zero": bool(not np.any(out)),
                 "identical_to_input": bool(len(xin) == len(out) and np.allclose(xin, out, atol=1e-4)),
                 "output_wav": str(wav_out)}
        sane = not stats["nan"] and not stats["all_zero"] and not stats["identical_to_input"]
        rec.step("output sanity", sane, detail=stats)
        frame_ms = 1000.0 * fin / sr
        p99 = float(np.percentile(times, 99)) if times else None
        rec.step("real time (p99 per-frame time below the frame length)", p99 is not None and p99 < frame_ms,
                 detail={"frame_ms": frame_ms, "median_ms": float(np.median(times)) if times else None,
                         "p99_ms": p99, "real_time_factor_median": (float(np.median(times)) / frame_ms) if times else None})
        if clean is not None:
            import quality
            q = quality.score(clean, x, out)
            good = q["si_sdr_improvement_db"] >= 3.0 and q.get("pause_floor_reduction_db", 0) >= 6.0
            rec.step("denoising quality vs clean reference (>=3 dB SI-SDR gain, >=6 dB quieter pauses)", good,
                     detail=q)
    lib.NvAFX_DestroyEffect(h)
    good = all(s["ok"] for s in rec.data["steps"])
    rec.finish("NVIDIA inference ran end to end" if good else "failed; see last failing step")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", choices=["cuda", "cublas", "cufft", "trt", "nvafx", "mma"])
    ap.add_argument("--runtime", default="", help="folder from 'afx_harness.py prepare'")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--input", default="")
    ap.add_argument("--effect", default="denoiser")
    ap.add_argument("--intensity", type=float, default=1.0)
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--forms", default="", help="mma: comma-separated subset")
    ap.add_argument("--clean", default="", help="nvafx: clean reference WAV; the probe adds noise and scores the output")
    ap.add_argument("--noise", default="pink", choices=["white", "pink", "fan"])
    ap.add_argument("--snr", type=float, default=5.0)
    args = ap.parse_args()
    fn = {"cuda": probe_cuda, "cublas": probe_cublas, "cufft": probe_cufft, "trt": probe_trt,
          "nvafx": probe_nvafx, "mma": probe_mma}[args.probe]
    try:
        return fn(args)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 3


if __name__ == "__main__":
    sys.exit(main())
