"""A simulated CUDA driver, so the hardware harness can be tested without a GPU.

`hw_validate.py --simulate` swaps the ctypes driver binding for this, which executes each PTX
module with `ptxinterp` instead of a device. It exercises everything in the harness except the
driver calls themselves: manifest loading, buffer marshalling, parameter order, the comparison
against expected values, crash isolation and the report.

It is a test of the harness, never evidence about a GPU. Results from it are labelled as
simulated in the report, and `--simulate` is not the mode to use for hardware validation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import ptxinterp
from gpu_runner import DeviceInfo, RunResult


@dataclass
class SimulatedCuda:
    """Mimics gpu_runner.Cuda closely enough for the harness, backed by the interpreter."""

    library_name: str = "<simulated: compat/sasslift/ptxinterp.py>"
    device: int = 0
    context: object | None = None
    allocations: dict[int, bytearray] = field(default_factory=dict)
    memory: ptxinterp.Memory = field(default_factory=ptxinterp.Memory)

    def device_info(self, ordinal: int = 0) -> DeviceInfo:
        return DeviceInfo(
            driver_library=self.library_name,
            driver_version=0,
            name="simulated interpreter device (NOT a GPU)",
            attributes={"compute_capability_major": 8, "compute_capability_minor": 6,
                        "warp_size": 32, "multiprocessor_count": 1},
            total_memory=len(self.memory.buf),
        )

    def make_context(self, ordinal: int = 0):
        self.context = object()
        return self.context

    def destroy_context(self) -> None:
        self.context = None

    def check(self, fn: str, code: int) -> None:
        if code != 0:
            raise RuntimeError(f"{fn} failed: {code}")

    def error_name(self, code: int) -> str:
        return "SIMULATED"


def run_ptx(cuda: SimulatedCuda, ptx: str, kernel: str, buffers: dict[str, np.ndarray],
            outputs: list[str], scalars: list, order: list[str],
            grid: tuple[int, int, int], block: tuple[int, int, int],
            iterations: int = 1, warmup: int = 1, lockstep: bool = False,
            dynamic_shared: int = 0) -> RunResult:
    res = RunResult()
    try:
        t0 = time.perf_counter()
        prog = ptxinterp.parse_ptx(ptx)
        res.module_load_seconds = time.perf_counter() - t0
        if prog.name != kernel:
            res.error = f"module declares {prog.name!r}, expected {kernel!r}"
            return res
        mem = ptxinterp.Memory()
        addrs = {}
        for name, arr in buffers.items():
            addrs[name] = mem.alloc(max(arr.nbytes, 1))
            mem.write(addrs[name], arr.tobytes())
        scalar_map = {n: v for n, v in scalars}
        # Parameters are positional on a real driver, so bind them to the names the module
        # actually declares rather than synthesising them: a hand-written module need not use
        # the "<kernel>_param_<n>" convention that lifted PTX does.
        if len(prog.params) != len(order):
            res.error = (f"module declares {len(prog.params)} parameters, "
                         f"the manifest lists {len(order)}")
            return res
        params: dict[str, bytes] = {}
        for declared, name in zip(prog.params, order):
            if name in addrs:
                params[declared.name] = int(addrs[name]).to_bytes(8, "little")
            else:
                params[declared.name] = np.ascontiguousarray(scalar_map[name]).tobytes()
        # Lockstep execution is only for kernels whose threads cooperate (shuffles, votes,
        # shared memory, barriers), because it refuses divergence rather than modelling it. A
        # real GPU handles divergence natively, so every other kernel runs thread at a time.
        runner = (ptxinterp.run_kernel_block if lockstep and
                  (block[0] * block[1] * block[2]) % 32 == 0 else ptxinterp.run_kernel)
        t0 = time.perf_counter()
        runner(ptx, params, mem, grid, block, dynamic_shared=dynamic_shared)
        res.launch_seconds = time.perf_counter() - t0
        res.launches = 1
        for name in outputs:
            arr = np.frombuffer(mem.read(addrs[name], buffers[name].nbytes),
                                dtype=buffers[name].dtype).copy()
            res.outputs[name] = arr
    except Exception as e:  # noqa: BLE001
        res.error = f"{type(e).__name__}: {e}"
    return res


def memory_checks(cuda: SimulatedCuda) -> list[dict]:
    """The simulated equivalent of the driver memory round-trip checks."""
    out = []
    rng = np.random.default_rng(0)
    for nbytes in (4 << 10, 1 << 20):
        mem = ptxinterp.Memory()
        base = mem.alloc(nbytes)
        src = rng.integers(0, 255, nbytes, dtype=np.uint8)
        mem.write(base, src.tobytes())
        back = np.frombuffer(mem.read(base, nbytes), dtype=np.uint8)
        out.append({"check": f"roundtrip_{nbytes}B", "ok": bool(np.array_equal(src, back)),
                    "upload_MBps": None, "download_MBps": None})
        mem.write(base, bytes([0xAB]) * nbytes)
        back = np.frombuffer(mem.read(base, nbytes), dtype=np.uint8)
        out.append({"check": f"memset_{nbytes}B", "ok": bool(np.all(back == 0xAB))})
    return out
