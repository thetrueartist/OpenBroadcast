# ZLUDA changes for NVIDIA's Maxine audio and TensorRT PTX

`0001-ptx-coverage-for-nvidia-maxine-and-tensorrt.patch` applies to
[vosen/ZLUDA](https://github.com/vosen/ZLUDA) at commit `eb89ae3` (11 Nov 2026):

```
git -C ZLUDA checkout eb89ae3b23b2abaf8480e496fdd5d51f0651d330
git -C ZLUDA apply ../compat/zluda-patches/0001-ptx-coverage-for-nvidia-maxine-and-tensorrt.patch
```

## What it changes

| Area | Change | Why |
|---|---|---|
| `set` (parser) | destination types extended to the PTX ISA list: `.u16 .s16 .u32 .s32 .f32 .f16 .bf16` | NVIDIA's `ConvertPowerToDbKernelHalf` (cuda_fp16 `hlog10`) uses `set.eq.f16.f16`; TensorRT's tensor checker uses `set.nan.f16.f16` |
| `mma` (parser, AST, call naming) | new shapes/types: `m16n8k8` f16/bf16/tf32 (f32 accumulate) and f16 (f16 accumulate); `m16n8k16` f16 accumulate; `m16n8k16` and `m8n8k16` s8; `.satfinite` for all s8 forms. `MmaDetails` gains `shape`, `ab_tf32`, `satfinite`; operand widths follow the PTX ISA fragment tables | these are the forms TensorRT 10.4's Ampere kernels use that ZLUDA rejected |
| `mma` (GPU library, `zluda_ptx_impl.cpp`) | 10 new entry points built on ZLUDA's existing fallback (DPP quad rotation + `ds_bpermute`), with a tf32 dot product (low 13 mantissa bits ignored, as on NVIDIA hardware) and saturating int8 dot products | needed for the new forms to run |
| `.pragma` (parser) | accepted and ignored at module level | TensorRT emits `.pragma "abi_param_reg all";` before `.extern .func` |
| `fma` (parser) | scalar `.bf16` accepted alongside `.bf16x2`/`.f16x2` | PTX ISA allows it; one TensorRT plugin uses it |
| `%clock`, `%clock64` (passes, GPU library) | `%clock64` special register added; both implemented with the shader cycle counter (`sreg_clock` was referenced but never defined, so `%clock` failed at link) | TensorRT's `delayKernelEx` uses `%clock64`; an untranslatable module can break module registration |
| cuBLASLt (`zluda_blaslt`, `zluda_common`) | implements `cublasLtMatmulAlgoInit`, `cublasLtMatmulAlgoConfigSetAttribute/GetAttribute`, `cublasLtMatmulAlgoCapGetAttribute`, `cublasLtMatmulAlgoCheck`, `cublasLtGetProperty`; `cublasLtGetVersion` no longer panics (`todo!()`); `cublasLtMatmul` accepts a NULL algorithm (documented cuBLASLt behaviour, previously `INVALID_VALUE`). Explicitly configured algorithms carry a marker and are resolved by hipBLASLt's heuristic for the concrete descriptors, cached until a descriptor changes | TensorRT 10.4 resolves these functions to restore cuBLASLt tactics stored in an engine |

## What is verified, and how

- **Parser coverage** (`ptx_census/`, ZLUDA's own `ptx_parser` over every PTX module NVIDIA ships):

  | Source | Before | After |
  |---|---:|---:|
  | NVAudioEffects.dll 1.6.1.2 (6 modules) | 5 | 6 |
  | TensorRT 10.4.0.26 `nvinfer_10.dll` (155) | 153 | 155 |
  | TensorRT 10.4.0.26 builder library (7,408) | 5,064 | 6,936 |

  The remaining 472 builder modules are almost all sparse `mma.sp` (not implemented yet).
- **Fragment algorithm** (`mma_fragment_sim.py`): a 32-lane simulation of the DPP/`ds_bpermute`
  gather reproduces A·B+C exactly for all four new shapes and both existing ones.
- **cuBLASLt algorithm handling** (`blaslt_algo_test/`): the marker/configuration encoding is unit
  tested standalone (3 tests); `zluda_blaslt` type-checks with the changes on Linux. Its Windows-only
  version lookup is not compiled here (no Windows Rust target in this environment).
- **Offline compilation to RDNA4** (ZLUDA's `zoc`, `--arch=gfx1201`, LLVM fork `rocm7101`):
  all 6 NVAudioEffects modules compile to `gfx1201` code objects with all 42 NVIDIA kernels present
  (ELF machine flag `0x4e`, `amdgcn-amd-amdhsa-unknown-gfx1201`); 154 of 155 TensorRT runtime modules
  compile; the last one (`delayKernelEx`) and the 7 new `mma` forms translate and fail only at link,
  on functions that live in the GPU library still to be rebuilt.
- **Not yet verified:** the C++ has not been compiled (it needs the clang from ZLUDA's LLVM fork,
  being built), and nothing has executed on an AMD GPU. `compat/probes.py mma` is the hardware test:
  one kernel per form, checked against NumPy, runnable on NVIDIA (ground truth) and on AMD under ZLUDA.

## Reproducing the census

Put `ptx_census/` next to a ZLUDA checkout named `vosen_ZLUDA` (or edit the path in its
`Cargo.toml`), extract PTX from your own copies of the NVIDIA DLLs with
`compat/fatbin_census.py`'s `iter_containers`/`decode_entry`, and run
`cargo run --release -- <dir of .ptx files>`. Extracted PTX stays on your machine.
