# mockcuda: a CUDA driver with no GPU, for observing NVIDIA's runtime

`nvcuda.dll` built from `nvcuda_mock.c` answers the CUDA driver API on a machine with no GPU, so
NVIDIA's own, unmodified Audio Effects stack (NVAudioEffects, TensorRT, cuBLAS, cuFFT and their
statically linked CUDA runtime) can run under Wine and show exactly what it asks of a driver:
every call, every private export table, every module image it loads (PTX, SASS cubin, fatbinary),
every kernel it resolves and launches, and the run-time linker.

It observes; it does not compute. Device memory is host memory, so copies behave, but kernel
launches are recorded and skipped: outputs are meaningless. Results from it are evidence of what
the NVIDIA stack requests (`[M]` in `docs/compat-research.md`), never of execution on AMD.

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
`MOCKCUDA_NAME`, `MOCKCUDA_DRIVER` (default 12080), `MOCKCUDA_LAUNCH_LOG_LIMIT`.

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
