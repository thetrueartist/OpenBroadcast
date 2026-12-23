# mockcuda: a CUDA driver with no GPU, for observing NVIDIA's runtime

`nvcuda.dll` built from `nvcuda_mock.c` answers the CUDA driver API on a machine with no GPU, so
NVIDIA's own, unmodified Audio Effects stack (NVAudioEffects, TensorRT, cuBLAS, cuFFT and their
statically linked CUDA runtime) can run under Wine and show exactly what it asks of a driver:
every call, every private export table, every module image it loads (PTX, SASS cubin, fatbinary),
every kernel it resolves and launches, and the run-time linker.

By default it observes; it does not compute. Device memory is host memory, so copies behave, but
kernel launches are recorded and skipped: outputs are meaningless. Results from it are evidence of
what the NVIDIA stack requests (`[M]` in `docs/compat-research.md`), never of execution on AMD.

With `MOCKCUDA_EXEC=1` it executes: every kernel NVIDIA's runtime launches runs on the CPU, from the
code the patched ZLUDA would give an AMD GPU (see "Executing mode" below). That is a simulation of
the translated code, still not a GPU run.

| File | |
|---|---|
| `nvcuda_mock.c` | the driver: devices, contexts, memory, streams, events, graphs, modules, libraries, launches, occupancy, `cuLink*`, `cuGetProcAddress`, private export tables (semantics follow ZLUDA's `dark_api`), plus the table NVAudioEffects needs that ZLUDA lacked |
| `integrity.c` | port of ZLUDA's `dark_api::integrity_check` (the hash CUDA's runtime verifies); `tests/test_integrity.c` checks it against ZLUDA's vectors and a full hash computed by ZLUDA's Rust code |
| `gen_tables.py` | generates `proc_table.h` and `nvcuda.def` from ZLUDA's `cuGetProcAddress` table (`zluda_bindgen/src/process_table.rs`); every driver symbol is exported, and the ones the mock does not implement log `UNIMPLEMENTED` and return `CUDA_ERROR_NOT_SUPPORTED` |
| `build.sh` | MinGW-w64 build |
| `run_mock.py` | one command: build, set up a Wine prefix, install an NVAPI, run NVIDIA's `effects_demo.exe`, write `summary.md`/`summary.json` |

```
sh compat/mockcuda/build.sh <dir>
python compat/mockcuda/run_mock.py --runtime <afx_harness.py prepare dir> \
    --demo <Maxine-AFX-SDK>/samples/effects_demo/effects_demo.exe \
    --nvapi <nvapi64.dll> --out <work dir outside the repository> [--cc 86] [--index trt104_index.json.gz]
```

`--nvapi` should be ZLUDA's `nvapi64.dll` with this project's patch, cross-built in a patched ZLUDA
checkout with `cargo build --release -p nvapi --target x86_64-pc-windows-gnu`. Without it NVIDIA's
GPU check has no NVAPI and fails, as it would under upstream ZLUDA.

Environment variables read by the driver: `MOCKCUDA_LOG`, `MOCKCUDA_DUMP`, `MOCKCUDA_CC` (default 86),
`MOCKCUDA_NAME`, `MOCKCUDA_DRIVER` (default 12080), `MOCKCUDA_LAUNCH_LOG_LIMIT`,
`MOCKCUDA_DUMP_PER_PROCESS=1` (each process dumps into a subfolder of its own, `p<pid>-<n>`).
Without it, processes that share a dump folder share module and request numbers, which start at 1
in each: the executing driver then gives a second process the first one's build of each number.
`exec/run_app.py` sets it, since the application starts several workers; it was found when the
hardware test's matrix stage, whose two workers differ only in `ZLUDA_WMMA`, ran the same code twice.

Wine 9 (Ubuntu 24.04's `wine64`) aborts at start-up with some inherited environments, so
`run_mock.py` runs it with a minimal one.

**The module dump directory holds NVIDIA's GPU code** as NVIDIA's loader passed it to the driver.
Keep it on the machine that produced it; never commit or share it. The summary contains only
formats, counts, target architectures and kernel-name patterns.

ZLUDA (MIT / Apache-2.0) is the source of the export-table semantics, the integrity hash and the
symbol table; see the file headers.

## Which driver functions a runtime calls

Every driver function the mock implements logs its first call as a `called` line in
`mockcuda.log`. `api_census.py --zluda <ZLUDA checkout> <run dirs>` lists the called functions a
ZLUDA build does not implement; cuGetProcAddress lookups alone would overstate it, since TensorRT
looks up far more functions than it calls.

## Executing mode

`MOCKCUDA_EXEC=1` turns the mock into a driver that runs the kernels, so NVIDIA's unmodified
runtimes produce real outputs (a matte, a blurred frame, denoised audio) on a machine with no GPU.
It exists to find, before a release reaches an AMD card, the defects that only show when the
translated code runs: a kernel the loader cannot resolve, a launch the driver refuses, a wrong
result.

Each module NVIDIA's loader hands the driver takes the route it takes in the patched ZLUDA
(`exec/builder.py` follows `zluda/src/impl/module.rs` and `sass_translator.rs` step by step):

1. PTX is used as shipped; PTX with `wmma.`, `red.` or `.shared` goes through the translator's PTX
   pass; machine code with no PTX is translated, whole, or kernel by kernel when it is 1 MiB or more;
2. ZLUDA's own compiler (`zoc --arch=gfx1201`: its PTX front end and its GPU library) compiles it;
3. only then does it leave the GPU's path: `exec/ir_host.py` rewrites ZLUDA's linked LLVM IR for the
   host (address spaces, the block and warp primitives, AMD-only intrinsics), clang compiles it to
   x86-64, and the driver loads it and runs every block and thread of each launch.

What the driver models (`exec.c`): blocks, threads and warps of 32 lanes; barriers; the warp
primitives ZLUDA's library is built on (lane permutes, ballots, reductions), as exchanges among the
lanes of a warp; shared memory, static and launch-sized, at 32-bit addresses; the lanes of a warp
in step at every shared-memory access (hand-tuned kernels store to shared memory and read what the
other lanes stored with no barrier between); per-thread rounding and denormal modes; AMD's
saturating float-to-integer conversions; integer division by zero without a trap; textures and
surfaces with CUDA's fetch rules; stream capture into a graph and its replay, with the streams that
join a capture; the 64 KiB shared-memory limit of an AMD block, and the launch of the
shared-memory-in-global variant when a kernel needs more (ZLUDA patch 0004). A kernel that runs off
an allocation faults, and the log names the kernel, block and thread.

| File | |
|---|---|
| `exec.c`, `exec_math.c`, `exec_tex.c` | the executing side of the driver (part of `nvcuda.dll`) |
| `exec/builder.py` | module image to a DLL of its kernels; `serve` answers the driver's requests during a run |
| `exec/ir_host.py` | ZLUDA's LLVM IR (amdgcn) to host IR |
| `exec/run_exec.py` | one command: run a program against NVIDIA's runtime with the executing driver |
| `exec/run_app.py`, `exec/app_probe.py` | the application itself against NVIDIA's runtimes: its worker process, bindings, proxies and video runner, and the hardware test's stages |
| `exec/corpus.py` | the translator's kernel corpus through the driver, against its expected outputs |
| `exec/mma_check.py` | tensor-core multiplies against A*B+C computed from the PTX ISA's fragment layouts |
| `exec/replay.py`, `exec/sweep.py` | replay a launch from a snapshot in the translator's independent PTX interpreter and compare |
| `exec/ksnap.py`, `exec/krun.c` | run one kernel alone, from a snapshot or a small spec |

```
export ZOC=<patched ZLUDA checkout>/target/release/zoc      # cargo build --release -p compiler
python compat/mockcuda/exec/mma_check.py <work dir>
python compat/mockcuda/exec/corpus.py <work dir>
python compat/mockcuda/exec/run_exec.py --runtime <VFX runtime> --harness vfx_harness.exe --nvapi <nvapi64.dll> \
    --out <work dir> -- GreenScreen --input 'Z:\path\frame.ppm' --save 'Z:\path\out'
```

`run_exec.py` runs a harness program (`compat/maxine_harness`). `run_app.py` runs OpenBroadcast's
own code in a Windows Python under Wine: the worker process the installed application starts, the
bindings it loads NVIDIA's libraries with, the proxies, the video runner in NVIDIA only mode, and
the inference and combined stages of the hardware test, all against NVIDIA's runtimes and the
executing driver. What the application gets wrong in its use of NVIDIA's runtimes shows there as it
would on a GPU: 1.1.19 set a model folder on BackgroundBlur, which has none (NvCV status -2), and
that was found on an RX 9070 XT because the harness, which does not set one, was all that ran here.

```
python compat/mockcuda/exec/run_app.py --python <Windows Python folder> --crt <folder with ucrtbase.dll> \
    --vfx <VFX runtime> --ar <AR runtime> --afx <AFX runtime> --out <work dir> -- \
    --cases hwtest,effects,pipeline --input <a photo with a face>
```

The Windows Python is python.org's embeddable package for the version the application is built
with, with numpy, opencv-python and scipy for win_amd64 unpacked into `Lib\site-packages`
(`pip download --platform win_amd64 --only-binary=:all:`). numpy needs Microsoft's C runtime, which
Wine's does not fully provide: `--crt` names a folder that has it (the pinned translator's
`_internal`). `effects` saves each call's output as a picture; `pipeline` checks that every effect
set a user can switch on reports NVIDIA's engine; `performance` is the hardware test's speed stage,
with its report (under `compat/mockhip/run_zluda.py --app` that includes ZLUDA's launch profile:
which kernels each model launches in a frame; the times mean nothing without a GPU).

Needs Linux with Wine, MinGW-w64, clang 20, the patched ZLUDA's `zoc`, and NvidiaTranslator's Python
package at the pinned commit. Compiled kernels and the Wine prefix go to `~/.cache/mockcuda-exec`
(`EXEC_HOME`); like the module dump directory they derive from NVIDIA's code and stay on the machine.

Checking a result kernel by kernel: `MOCKCUDA_SNAP=<dir>` with `MOCKCUDA_SNAP_RUNS=<first>-<last>`
(or `MOCKCUDA_SNAP_KERNEL`) writes each launch and all device memory before and after it.
`exec/replay.py <snapshot>.before` runs the same launch in the translator's PTX interpreter, an
independent implementation of the PTX ISA, and compares every byte written; `--original` interprets
the PTX as NVIDIA shipped it, so the comparison also covers the translator's PTX pass.
`exec/sweep.py <dir>` does it for every snapshot.

Other variables: `MOCKCUDA_LDS` (the driver's shared-memory limit alone, to observe what a kernel
would do with more), `ZLUDA_SHARED_MEMORY_LIMIT` (as in ZLUDA: the driver and the translator),
`EXEC_FAST_MMA=1` (tensor-core multiplies as one exchange per warp instead of ZLUDA's lane-by-lane
code: much faster, and `mma_check.py` shows the same results), `EXEC_KEEP=<dir>` (keep each
module's PTX and IR).

`EXEC_IR=opt` builds the modules that have NVIDIA's int8 `m16n8k32` multiply from ZLUDA's optimized IR
(after the AMDGPU target's IR passes) instead of its linked IR: what a `ZLUDA_WMMA=1` build makes of
that multiply on RDNA4 is only there. The driver then also needs RDNA4's `v_wmma` (by the matrix
probe's tables), `readlane` and AMD's hidden kernel arguments, and the converter keeps private
addresses, which that IR holds in 32 bits, as offsets from the function's frame. The other modules
keep the linked IR, in which the driver has its own textures and surfaces. Each module is built
with the `ZLUDA_WMMA` of the process that loads it (the driver passes it with the request), so the
hardware test's matrix stage, whose two workers differ only in it, compares the two paths here too.

### What a pass here means, and what it does not

A run that passes here shows that NVIDIA's runtime, the translator, ZLUDA's front end and GPU
library and this driver's model of a GPU agree on a correct output. It does not exercise the AMD
driver stack: HIP's runtime (streams, graphs, memory), the amdgcn code generator and the hardware
itself are not in the path, the timing is the CPU's, and floating-point results can differ in the
last bits from a GPU's. It is not GPU validation and does not count as it in the parity matrix.

Known limits: one rounding and denormal mode for all float widths of a thread (ZLUDA keeps f32
apart from f16 and f64; the corpus kernel `wide_int_conversions` depends on the split and fails
here for that reason); the minimum or maximum of -0 and +0 has the sign the host compiler gives it
(`fz900023`, `fz900027`); atomics are plain operations, since threads run one at a time. The corpus
gives 96 of 103 here; the other four differences are ZLUDA's and are listed in
`docs/nvidia-runtime-parity.md`.
