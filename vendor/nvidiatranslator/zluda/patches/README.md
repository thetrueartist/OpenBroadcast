# ZLUDA patches

Three patches against [vosen/ZLUDA](https://github.com/vosen/ZLUDA) at commit `eb89ae3`
(11 Nov 2026), applied in name order. They are independent of any one application: each extends
what ZLUDA accepts from compiled CUDA programs, and 0003 connects ZLUDA to this repository's
translator.

```
git -C ZLUDA checkout eb89ae3b23b2abaf8480e496fdd5d51f0651d330
git -C ZLUDA apply ../zluda/patches/0001-ptx-coverage.patch
git -C ZLUDA apply ../zluda/patches/0002-driver-and-library-functions.patch
git -C ZLUDA apply ../zluda/patches/0003-load-time-sass-translation.patch
```

`zluda/build_windows.py` does this and the rest of the build on Windows; `--extra <patch>` applies
further patches after the series (a project's own). On Linux, after applying the patches,
`cargo build --release` builds ZLUDA and `cargo build --release -p zoc` the offline compiler that
`sasslift to-amd` uses. Copy `bc/*.bc` over `ptx/lib/` first (see below).

| patch | contents |
|---|---|
| 0001 PTX coverage | parser, passes and GPU library: `set` result types, `mma` shapes (m16n8k8 f16/bf16/tf32, m16n8k16 f16 accumulate, s8 m16n8k16 and m8n8k16, `.satfinite`), module-level `.pragma`, scalar `fma.bf16`, plain-address `prefetch`, `set` into packed-half registers, `tld4.{r,g,b,a}.2d`, `ldmatrix` `.x1`/`.x1.trans`/`.x2.trans`, `%clock`/`%clock64` |
| 0002 driver and library functions | `cuMemcpy2DAsync_v2`, `cuMemcpy3DAsync_v2`, `cuArray3DGetDescriptor_v2`, `cuStreamGetFlags`, `cuOccupancyMaxActiveBlocksPerMultiprocessor`, `cuGraphCreate`, `cuMemcpy`, `cuGetErrorName`; cuBLASLt algorithm initialisation, configuration and capability queries |
| 0003 load-time translation | modules that carry only machine code (an sm_86 cubin or the ELF entries of a fatbinary) are piped through the translator and the PTX it returns is compiled; PTX with `wmma` or `red`, which ZLUDA's parser rejects, is piped through the same hook and rewritten |

The split was made from a single development patch. Changes that only serve one vendor runtime's
private interfaces (an undocumented driver export table and NVAPI GPU queries) are not part of
this series; the project that needs them keeps them as its own patch, applied with `--extra`.
0001–0003 apply in order to a clean `eb89ae3`, and ZLUDA's `zluda` crate type-checks with exactly
these three.

## 0003: load-time translation

ZLUDA compiles PTX and ignores NVIDIA machine code, so a module that carries only an sm_86 cubin
used to load as an empty module, and every kernel lookup in it failed. Libraries that generate and
load kernels at run time (TensorRT's Myelin kernels, for example) produce such modules.

With this patch, when a module has no PTX at all, ZLUDA collects its sm_86 ELF images and, if
`ZLUDA_SASS_TRANSLATOR` is set, pipes each through `<python> <script> --stdin`. The PTX that comes
back is compiled and loaded like any other. Modules that carry PTX are not affected.

| variable | meaning |
|---|---|
| `ZLUDA_SASS_TRANSLATOR` | the script to run: `sasslift zluda-hook-path` prints it; unset turns the feature off |
| `ZLUDA_SASS_PYTHON` | Python to run it with (default `python`) |
| `ZLUDA_SASS_TRANSLATOR_LOG` | file to append the translator's one-line JSON reports to (default: standard error) |

PTX that ZLUDA's parser does not accept goes through the same hook: a module with a `wmma` or `red`
statement is rewritten (`sasslift.ptx_rewrite`) into `mma.sync` and per-lane accesses in the
fragment layout ptxas uses for sm_86, and `red` into `atom` with a scratch result. Every f16 `wmma`
form (three shapes, both layouts, f16/f32 accumulators, shared/global/generic addresses, with and
without a stride) is compared bit for bit with ptxas's own SASS for the same kernels, lifted by the
translator, and with NumPy matrix products (`wmma_products`, `wmma_memory`, `wmma_matmul` in
`sasslift.testkernels`). Other `wmma` types (bf16, tf32, integer, f64) are refused, and the module
is then compiled unchanged and fails as before.

A raw cubin reaches the driver as a bare pointer, so the patch computes its length from the ELF
section and program headers. The new code (`zluda/src/impl/sass_translator.rs`) has unit tests and
an integration test against the real translator (`tests/test_sasslift.py`). It has not run inside
ZLUDA on a GPU.

## Rebuilt GPU library (`bc/`)

ZLUDA's build embeds the committed `ptx/lib/zluda_ptx_impl*.bc` rather than compiling the `.cpp`, so
the library as patched by 0001 is shipped here, rebuilt with ZLUDA's own clang (from its LLVM
submodule, `rocm7101`) and AMD device libraries from the same tree, using the procedure in the
`.cpp`'s header. `rebuild_gpu_library.sh` reproduces it from pinned sources (ROCm HIP/clr headers at
`rocm-7.1.0`); a rebuild from fresh clones is byte-identical to `bc/SHA256SUMS`. The bitcode
includes AMD's ROCm Device Libraries (ocml), under the University of Illinois/NCSA Open Source
License, alongside ZLUDA's Apache-2.0/MIT code (see `THIRD_PARTY_NOTICES.md`).

## What is verified, and how

- **Parser coverage** (`ptx_census/`: ZLUDA's own `ptx_parser` over a directory of PTX files). Over
  the PTX modules shipped in TensorRT 10.4 and one vendor audio runtime, 7,097 of 7,569 parse after
  0001, against 5,222 before; the remaining 472 are almost all sparse `mma.sp`, not implemented.
  Adding `tld4` changed no result. The PTX itself is not part of this repository.
- **Fragment algorithm** (`mma_fragment_sim.py`): a 32-lane simulation of the DPP/`ds_bpermute`
  gather reproduces A·B+C exactly for the four new `mma` shapes and the two existing ones.
- **cuBLASLt algorithm handling** (`blaslt_algo_test/`): the marker/configuration encoding is unit
  tested standalone (3 tests); `zluda_blaslt` type-checks with the changes on Linux. Its Windows-only
  version lookup has not been compiled.
- **Offline compilation for RDNA4** (`zoc --arch=gfx1201` with the rebuilt library): every kernel of
  the translator's corpus, every new `mma` form and `ldmatrix` x1/x2.trans compile to code objects;
  so do all 155 TensorRT runtime modules and the vendor audio runtime's 6, and 118 of a random
  120-module sample of the TensorRT builder library (the other 2 need run-time linking of
  `.extern .func`, which ZLUDA does not implement; before 0001, 75 of the 120 compiled).
- **Not verified:** nothing has executed on an AMD GPU, and ZLUDA's own test suite, which needs a
  ROCm GPU stack, has not been run.

## Tools

| | |
|---|---|
| `ptx_census/` | parse every `.ptx` file in a directory with ZLUDA's parser and count the failures by kind (`cargo run --release -- <dir>`, next to a ZLUDA checkout) |
| `ptx_reduce.py` | reduce a PTX module that makes ZLUDA's compiler fail to a minimal reproducer |
| `mma_fragment_sim.py` | simulate the lane gather the `mma` fallback uses |
| `blaslt_algo_test/` | standalone tests of the cuBLASLt algorithm encoding |
| `rebuild_gpu_library.sh` | rebuild `bc/` from pinned sources |
