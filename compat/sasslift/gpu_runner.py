"""Run a PTX kernel on a real GPU through the CUDA Driver API, with nothing but Python.

This is the host side of hardware validation. It talks to `nvcuda.dll` (Windows) or
`libcuda.so` (Linux) over ctypes, so the test machine needs no C compiler, no CUDA toolkit and
no NVIDIA tools: only Python with NumPy.

That matters for the AMD case, because ZLUDA *is* `nvcuda.dll`. Handing PTX to
`cuModuleLoadData` therefore makes ZLUDA compile it for the installed AMD GPU and run it, which
is precisely the integration this project needs to test. The same script run against a real
NVIDIA driver produces the reference numbers.

    python compat/sasslift/gpu_runner.py --info          # which driver and device answered
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from ctypes import POINTER, byref, c_char_p, c_int, c_size_t, c_uint, c_void_p
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CUDA_SUCCESS = 0

# Device attributes used for the environment report
ATTR = {
    "compute_capability_major": 75,
    "compute_capability_minor": 76,
    "multiprocessor_count": 16,
    "clock_rate_khz": 13,
    "max_threads_per_block": 1,
    "warp_size": 10,
    "total_constant_memory": 9,
    "max_shared_memory_per_block": 8,
    "memory_clock_rate_khz": 36,
    "global_memory_bus_width": 37,
    "l2_cache_size": 38,
    "pci_bus_id": 33,
    "pci_device_id": 34,
}


class CudaError(RuntimeError):
    def __init__(self, fn: str, code: int, name: str = ""):
        self.code = code
        self.fn = fn
        super().__init__(f"{fn} failed: {code}" + (f" ({name})" if name else ""))


@dataclass
class DeviceInfo:
    driver_library: str = ""
    driver_version: int = 0
    name: str = ""
    attributes: dict = field(default_factory=dict)
    total_memory: int = 0

    @property
    def looks_like_zluda(self) -> bool:
        """ZLUDA appends a marker to the device name it reports."""
        return "ZLUDA" in self.name.upper()


def _candidate_libraries() -> list[str]:
    env = os.environ.get("SASSLIFT_CUDA_LIB")
    if env:
        return [env]
    if sys.platform == "win32":
        return ["nvcuda.dll"]
    return ["libcuda.so.1", "libcuda.so"]


class Cuda:
    """A thin ctypes binding to the parts of the CUDA Driver API this harness needs."""

    def __init__(self, library: str | None = None):
        last = None
        for cand in ([library] if library else _candidate_libraries()):
            try:
                self.lib = ctypes.CDLL(cand)
                self.library_name = cand
                break
            except OSError as e:  # noqa: PERF203
                last = e
        else:
            raise CudaError("load the CUDA driver library", -1,
                            f"tried {_candidate_libraries()}: {last}")
        self._bind()
        self.check("cuInit", self.lib.cuInit(0))

    def _bind(self) -> None:
        sig = {
            "cuInit": ([c_uint], c_int),
            "cuDriverGetVersion": ([POINTER(c_int)], c_int),
            "cuDeviceGetCount": ([POINTER(c_int)], c_int),
            "cuDeviceGet": ([POINTER(c_int), c_int], c_int),
            "cuDeviceGetName": ([c_char_p, c_int, c_int], c_int),
            "cuDeviceGetAttribute": ([POINTER(c_int), c_int, c_int], c_int),
            "cuDeviceTotalMem_v2": ([POINTER(c_size_t), c_int], c_int),
            "cuCtxCreate_v2": ([POINTER(c_void_p), c_uint, c_int], c_int),
            "cuCtxDestroy_v2": ([c_void_p], c_int),
            "cuCtxSynchronize": ([], c_int),
            "cuModuleLoadData": ([POINTER(c_void_p), c_char_p], c_int),
            "cuModuleLoadDataEx": ([POINTER(c_void_p), c_char_p, c_uint,
                                    POINTER(c_int), POINTER(c_void_p)], c_int),
            "cuModuleUnload": ([c_void_p], c_int),
            "cuModuleGetFunction": ([POINTER(c_void_p), c_void_p, c_char_p], c_int),
            "cuMemAlloc_v2": ([POINTER(c_void_p), c_size_t], c_int),
            "cuMemFree_v2": ([c_void_p], c_int),
            "cuMemcpyHtoD_v2": ([c_void_p, c_void_p, c_size_t], c_int),
            "cuMemcpyDtoH_v2": ([c_void_p, c_void_p, c_size_t], c_int),
            "cuMemsetD8_v2": ([c_void_p, ctypes.c_ubyte, c_size_t], c_int),
            "cuLaunchKernel": ([c_void_p, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
                                c_uint, c_void_p, POINTER(c_void_p), POINTER(c_void_p)], c_int),
            "cuGetErrorName": ([c_int, POINTER(c_char_p)], c_int),
            "cuGetErrorString": ([c_int, POINTER(c_char_p)], c_int),
            "cuFuncGetAttribute": ([POINTER(c_int), c_int, c_void_p], c_int),
        }
        for name, (argtypes, restype) in sig.items():
            try:
                fn = getattr(self.lib, name)
            except AttributeError:
                continue
            fn.argtypes = argtypes
            fn.restype = restype

    def error_name(self, code: int) -> str:
        if not hasattr(self.lib, "cuGetErrorName"):
            return ""
        buf = c_char_p()
        if self.lib.cuGetErrorName(code, byref(buf)) == CUDA_SUCCESS and buf.value:
            return buf.value.decode(errors="replace")
        return ""

    def check(self, fn: str, code: int) -> None:
        if code != CUDA_SUCCESS:
            raise CudaError(fn, code, self.error_name(code))

    # -- environment ------------------------------------------------------------------
    def device_info(self, ordinal: int = 0) -> DeviceInfo:
        info = DeviceInfo(driver_library=self.library_name)
        v = c_int()
        if self.lib.cuDriverGetVersion(byref(v)) == CUDA_SUCCESS:
            info.driver_version = v.value
        count = c_int()
        self.check("cuDeviceGetCount", self.lib.cuDeviceGetCount(byref(count)))
        if count.value <= ordinal:
            raise CudaError("cuDeviceGet", -1, f"only {count.value} device(s) present")
        dev = c_int()
        self.check("cuDeviceGet", self.lib.cuDeviceGet(byref(dev), ordinal))
        self.device = dev.value
        name = ctypes.create_string_buffer(256)
        self.check("cuDeviceGetName", self.lib.cuDeviceGetName(name, 256, self.device))
        info.name = name.value.decode(errors="replace")
        for key, code in ATTR.items():
            out = c_int()
            if self.lib.cuDeviceGetAttribute(byref(out), code, self.device) == CUDA_SUCCESS:
                info.attributes[key] = out.value
        if hasattr(self.lib, "cuDeviceTotalMem_v2"):
            total = c_size_t()
            if self.lib.cuDeviceTotalMem_v2(byref(total), self.device) == CUDA_SUCCESS:
                info.total_memory = total.value
        return info

    def make_context(self, ordinal: int = 0) -> c_void_p:
        if not hasattr(self, "device"):
            self.device_info(ordinal)
        ctx = c_void_p()
        self.check("cuCtxCreate", self.lib.cuCtxCreate_v2(byref(ctx), 0, self.device))
        self.context = ctx
        return ctx

    def destroy_context(self) -> None:
        if getattr(self, "context", None):
            self.lib.cuCtxDestroy_v2(self.context)
            self.context = None


@dataclass
class RunResult:
    outputs: dict[str, np.ndarray] = field(default_factory=dict)
    module_load_seconds: float = 0.0
    launch_seconds: float = 0.0
    launches: int = 0
    error: str = ""
    error_code: int = 0

    @property
    def ok(self) -> bool:
        return not self.error


def run_ptx(cuda: Cuda, ptx: str, kernel: str, buffers: dict[str, np.ndarray],
            outputs: list[str], scalars: list[tuple[str, np.ndarray]],
            order: list[str], grid: tuple[int, int, int], block: tuple[int, int, int],
            iterations: int = 1, warmup: int = 1, dynamic_shared: int = 0) -> RunResult:
    """Load a PTX module, run one kernel, and read the output buffers back.

    `order` names each parameter in the kernel's signature order; a name in `buffers` is passed
    as a device pointer and anything else is looked up in `scalars` and passed by value.
    """
    res = RunResult()
    module = c_void_p()
    src = ptx.encode()
    try:
        t0 = time.perf_counter()
        cuda.check("cuModuleLoadData", cuda.lib.cuModuleLoadData(byref(module), src))
        res.module_load_seconds = time.perf_counter() - t0
        func = c_void_p()
        cuda.check("cuModuleGetFunction",
                   cuda.lib.cuModuleGetFunction(byref(func), module, kernel.encode()))
        device_ptrs: dict[str, c_void_p] = {}
        try:
            for name, arr in buffers.items():
                ptr = c_void_p()
                cuda.check("cuMemAlloc", cuda.lib.cuMemAlloc_v2(byref(ptr), max(arr.nbytes, 1)))
                device_ptrs[name] = ptr
                cuda.check("cuMemcpyHtoD", cuda.lib.cuMemcpyHtoD_v2(
                    ptr, arr.ctypes.data_as(c_void_p), arr.nbytes))
            scalar_map = dict(scalars)
            holders: list = []
            params = (c_void_p * len(order))()
            for idx, name in enumerate(order):
                if name in device_ptrs:
                    holders.append(device_ptrs[name])
                    params[idx] = ctypes.cast(byref(holders[-1]), c_void_p)
                else:
                    value = scalar_map[name]
                    holders.append(np.ascontiguousarray(value))
                    params[idx] = ctypes.cast(holders[-1].ctypes.data, c_void_p)

            def launch() -> None:
                cuda.check("cuLaunchKernel", cuda.lib.cuLaunchKernel(
                    func, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                    dynamic_shared, None, params, None))

            for _ in range(max(warmup, 0)):
                launch()
            cuda.check("cuCtxSynchronize", cuda.lib.cuCtxSynchronize())
            t0 = time.perf_counter()
            for _ in range(max(iterations, 1)):
                launch()
            cuda.check("cuCtxSynchronize", cuda.lib.cuCtxSynchronize())
            res.launch_seconds = time.perf_counter() - t0
            res.launches = max(iterations, 1)
            for name in outputs:
                arr = np.empty_like(buffers[name])
                cuda.check("cuMemcpyDtoH", cuda.lib.cuMemcpyDtoH_v2(
                    arr.ctypes.data_as(c_void_p), device_ptrs[name], arr.nbytes))
                res.outputs[name] = arr
        finally:
            for ptr in device_ptrs.values():
                cuda.lib.cuMemFree_v2(ptr)
    except CudaError as e:
        res.error = str(e)
        res.error_code = e.code
    finally:
        if module:
            cuda.lib.cuModuleUnload(module)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--info", action="store_true", help="report the driver and device")
    ap.add_argument("--library", default="", help="override the driver library to load")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()
    try:
        cuda = Cuda(a.library or None)
    except CudaError as e:
        print(f"cannot reach a CUDA driver: {e}", file=sys.stderr)
        return 2
    info = cuda.device_info(a.device)
    print(f"driver library : {info.driver_library}")
    print(f"driver version : {info.driver_version}")
    print(f"device name    : {info.name}")
    print(f"looks like ZLUDA: {info.looks_like_zluda}")
    print(f"total memory   : {info.total_memory / (1 << 20):.0f} MiB")
    for k, v in info.attributes.items():
        print(f"  {k:32} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
