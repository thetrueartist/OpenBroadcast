# Running the original NVIDIA Broadcast pipeline on AMD: compatibility research

The question is narrow: can NVIDIA's own Broadcast binaries and Maxine models
execute on an AMD GPU through translation layers or alternative runtimes,
without retraining anything? OpenBroadcast (the rest of this repo) is a
separate, independent app and is not the subject of this document.

No NVIDIA files are in this repository. Everyone reproducing this supplies
their own copies, all of which are publicly downloadable from NVIDIA (links
below). The tools in `compat/` only read files and write reports.

## Evidence levels

Every finding is tagged with how it was established. A static observation does
not show that anything will run.

- [S] static: read directly from file contents (headers, import tables,
  strings, embedded GPU code). Nothing was executed.
- [D] documented: stated in NVIDIA's documentation or a cited third-party
  source. Not checked by us.
- [M] mock-driver run: NVIDIA's unmodified runtime (NVAudioEffects, its
  TensorRT, cuBLAS, cuFFT, NVIDIA's sample app and model package) executed under
  Wine on a machine with no GPU, against `compat/mockcuda`, an instrumented
  stand-in for the CUDA driver. NVIDIA's code runs for real up to the driver
  boundary: its checks, its decryption, TensorRT's deserialisation, its
  processing loop. GPU kernels are recorded, not executed, so this shows what
  NVIDIA's stack asks of a driver, never that anything computes correctly or runs
  on AMD.
- [V] verified: observed by running something on real hardware or a real
  library. Covers network and download behaviour, and calls into ZLUDA's own
  driver library on the CPU. No GPU code has been run. No NVIDIA or AMD GPU
  has been available to this research.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Static inspection of the Broadcast 2.3.0 installer | done |
| 2a | Static inspection of TensorRT 10.9 (the version the current SDK pins) | done |
| 2b | Format analysis of real Maxine audio model packages | done for `denoiser_48k` (Ampere and Ada): AES-256-CBC encrypted container [S] |
| 2c | Reference run on NVIDIA hardware with NVIDIA's own sample app | ready to run; no NVIDIA GPU available |
| 2d | Same run on AMD through ZLUDA, with tracing, to find the exact failure | ready: `compat/setup_amd_test.py` + `compat/run_matrix.py` on an RX 9070 XT |
| 2e | NVIDIA's unmodified stack against a mock CUDA driver under Wine (no GPU) | done, section 5a: effect creation, GPU check, model load and the whole processing loop reached; three blockers in ZLUDA found, two fixed, the third is the engine's SASS-only kernels |
| 4 | Standalone SASS-to-PTX lifter | done, section 5b: 60/60 self-authored kernels bit-exact against NVIDIA's own PTX (with unwritten registers poisoned); 90/90 corpus kernels compile to `gfx1201` with this project's ZLUDA patch; about 23,000 fuzzed kernels ([sasslift-hardware-readiness.md](sasslift-hardware-readiness.md)) |
| 5 | Lifting the denoiser engine's SASS-only kernels | section 5c: all 37 lift, assemble and compile to `gfx1201` code objects. Not executed |
| 6 | Load-time translation inside ZLUDA | `compat/sasslift/translate_module.py` plus ZLUDA patch 0002 (`compat/zluda-patches/README.md`), which also rewrites PTX ZLUDA cannot parse (`wmma`, `red`); tested here with the real translator, not yet inside ZLUDA on a GPU |
| 7 | One command for the hardware test | `compat/amd_validation.py` (section 7); rehearsed here with `--simulate` |
| 8 | Other audio effects | section 5d: dereverb and dereverb+denoiser fully translate and compile; superres's 18 kernels too, though its mock run stops in initialisation |
| 9 | Video Effects 0.7.6 and AR 0.8.7 | every effect and feature runs under the mock driver, every SASS kernel used translates and every GPU module loaded compiles for `gfx1201` ([nvidia-runtime-parity.md](nvidia-runtime-parity.md)) |
| 3 | Per-dependency compatibility map from ZLUDA's source (commit `eb89ae3`, Nov 2026) and NVIDIA's binaries | done, section 5 |

## 1. Broadcast 2.3.0 installer (phase 1)

All [S].

- The installer ships the Electron UI, `NvBroadcastCore.dll`, the virtual
  audio driver and the virtual camera. It does not ship the Maxine SDK DLLs or
  any model; `NvBroadcastInstallerOTAUtility.exe` fetches those per GPU
  through the driver's NGX OTA service.
- Install-time checks: a critical supported-GPU check, minimum driver 572.61,
  PCI vendor `10DE`.
- `NvBroadcastCore.dll` statically imports `nvcuvid.dll` (13 functions) and
  `nvEncodeAPI64.dll` (2), resolves the CUDA driver API through
  `cuGetProcAddress`, calls `cuGetExportTable`, references five NPP functions
  and one NGX call (`NVSDK_NGX_OTA_UPDATES_GetPath`). Its own GPU code is five
  fatbinaries with plain-text PTX and SASS for sm_52.
- It reaches every AI effect only through the public Maxine C APIs (`NvAFX_*`,
  `NvVFX_*`, `NvAR_*`, `NvCV_*`). Audio models are passed as `.trtpkg` paths.

Counting imported functions gives the size of an API surface, not the effort
of reproducing it. NVDEC/NVENC stubs would also need the core to take another
decode path (untested). NPP functions have exact rounding and stream semantics.
The NGX call has no public signature. `cuGetExportTable` exposes private
driver interfaces.

## 2. Where the official Maxine audio runtime can be obtained

| Source | Contents | Access |
|---|---|---|
| NGC: `nvidia/maxine/maxine_windows_audio_effects_sdk` (3.0.0), `maxine_linux_audio_effects_sdk` (3.0.0) | full SDK, per-architecture feature packages via `download_features.ps1 -GPU_Architecture …` | `isPublic: false`, entitlements `nv-ai-enterprise` / `nvidia-dev`. A personal key on a Developer Program account still gets `402 PAYMENT_REQUIRED` on version listing [V]. In practice this means enterprise access |
| [Broadcast Download Center](https://www.nvidia.com/en-us/geforce/broadcasting/broadcast-sdk/resources/) | Audio Effects redistributable 1.6.1.2-GA, one installer per architecture (Turing, Ampere, Ada, Blackwell); also VFX 0.7.6 and AR 0.8.7 | public, no account [V] |
| [NVIDIA-Maxine/Maxine-AFX-SDK](https://github.com/NVIDIA-Maxine/Maxine-AFX-SDK) (moved from `NVIDIA/MAXINE-AFX-SDK`) | MIT-licensed API header, import library, sample source, a prebuilt `effects_demo.exe` and sample WAVs | public [V] |

The rest of this document uses the public 1.6.1.2 redistributable. Broadcast
2.3.0 receives a newer AFX build over OTA, so its packages may differ in
detail. The model names are the same (`denoiser_48k.trtpkg` and so on).

### What the 1.6.1.2 Ampere redistributable contains [S]

- `NVAudioEffects.dll` 1.6.1.2 ("NVIDIA Broadcast Engine")
- bundled runtimes: `nvinfer_10.dll` (TensorRT 10.x, kernels for sm_70–sm_90),
  `cublas64_12.dll`, `cublasLt64_12.dll`, `cufft64_11.dll` (CUDA 12 builds,
  6.14.11.x), `nvrtc64_120_0.dll`, `libcrypto-3-x64.dll` (OpenSSL 3)
- ten models: `denoiser`, `dereverb`, `dereverb_denoiser`, `aec` at 16 and
  48 kHz, plus two `superres` models
- an installer manifest that copies everything into one folder and sets
  `NVAFX_SDK_DIR`; the official sample's launcher adds that folder to `PATH`

`NVAudioEffects.dll` imports:

| From | Functions |
|---|---|
| `nvcuda.dll` | `cuInit`, `cuCtxDestroy_v2`, `cuCtxPushCurrent_v2`, `cuCtxPopCurrent_v2`, `cuCtxGetCurrent`, `cuMemsetD32_v2`, `cuDeviceGetName`, `cuGetErrorName`, `cuGetExportTable` |
| `nvinfer_10.dll` | `createInferRuntime_INTERNAL`, `getInferLibVersion` |
| `cublas64_12.dll` | `cublasCreate_v2`, `cublasDestroy_v2`, `cublasSetStream_v2`, `cublasSgemm_v2` |
| `cufft64_11.dll` | `cufftPlan1d`, `cufftPlanMany`, `cufftExecR2C`, `cufftExecC2R`, `cufftSetStream`, `cufftDestroy` |
| `libcrypto-3-x64.dll` | `EVP_CIPHER_CTX_new`, `EVP_CIPHER_CTX_free`, `EVP_add_cipher`, `EVP_aes_256_cbc`, `EVP_DecryptInit_ex`, `EVP_DecryptUpdate`, `EVP_DecryptFinal_ex` |

Its own GPU checks, from strings: "No supported GPU found on the current
system.", "Unsupported GPU architecture found", "Load Model: The model is not
appropriate for the GPU architecture on this machine".

GPU code shipped with it (`compat/fatbin_census.py`):

| Binary | Fatbin containers | With PTX | SASS only |
|---|---:|---:|---:|
| `NVAudioEffects.dll` | 7 | 6 (PTX sm_89) | 1 |
| `nvinfer_10.dll` (bundled) | 410 | 145 (PTX sm_86 / sm_80) | 265 (mostly sm_90, sm_70/75) |
| `cublas64_12.dll` | 194 | 191 (PTX sm_90) | 3 |
| `cublasLt64_12.dll` | 844 | 116 | 728 |
| `cufft64_11.dll` | 10,147 | 6,218 | 3,929 |

## 3. TensorRT 10.9.0.34 (phase 2a)

From NVIDIA's public PyPI build. All [S].

| DLL | Fatbin containers | With PTX | SASS only | PTX that decodes to plain text |
|---|---:|---:|---:|---:|
| `nvinfer_10.dll` | 4,489 | 146 | 4,343 | 157 of 157 |
| `nvinfer_builder_resource_10.dll` | 15,783 | 7,820 | 7,963 | 7,820 of 7,820 |
| `nvinfer_plugin_10.dll` | 60 | 56 | 4 | 56 of 56 |

- SASS-only containers are mostly Hopper, Blackwell or Turing specific; the
  builder library also has 424 SASS-only Ada ones. Every builder container with
  Ampere `sm_86` SASS also carries `sm_86` PTX.
- Builder PTX uses tensor-core and async instructions heavily: `mma` in 4,325
  modules, `ldmatrix` 3,855, `cp.async` 3,773. Common forms are
  `ldmatrix.m8n8.x4`, `mma.sp`, and `mma.m16n8k32`, `m16n8k8`, `m16n8k16` and
  `m8n8k16`.
- TensorRT references NVRTC and the PTX JIT for runtime-generated kernels,
  which would reach the GPU as PTX through the driver API that ZLUDA replaces.
  This is inferred from strings only.
- TensorRT contains PTX deobfuscation support. None of its shipped PTX is
  obfuscated.

This shows TensorRT's library code is not uniformly locked to SASS. It does
not show that ZLUDA executes it. A third-party suite reports
`mma.m16n8k16` bit-exact on ZLUDA v7-preview.3 (RX 7900 XTX) and `wmma`
rejected [D].

The runtime bundled with NVIDIA's audio redistributable is TensorRT
10.4.0.26: `getInferLibVersion` returns 100400 and the build version is 26.
Every section of it (`.text`, `.rdata`, `.data`, both fatbinary sections and
the rest) is byte-identical to the public 10.4.0 wheel on NVIDIA's PyPI index.
Only the Authenticode signature differs. In that version's builder library,
all 6,133 containers with sm_86 SASS also carry sm_86 PTX. Of 13,362 Ampere
(sm_80/sm_86) SASS modules, 13,026 (97.5 %) have a PTX entry in the same
container that defines every kernel the module contains [S].

## 4. The model packages: format analysis (phase 2b)

`compat/trtpkg_probe.py` on `denoiser_48k.trtpkg` from the Ampere and Ada
redistributables. All [S].

| | Ampere | Ada |
|---|---|---|
| size | 32,257,440 | 64,286,288 |
| header | `NVnn`, version words, a small table of tagged entries (cleartext, 64 bytes) | identical structure |
| payload after header | multiple of 16 bytes | multiple of 16 bytes |
| entropy per 64 KiB block | 7.9964–7.9979 | 7.9964–7.9980 |
| chi-square vs uniform, median (ideal random ≈ 255) | 252.1 | 254.6 |
| blocks statistically indistinguishable from random | 100 % | 100 % |
| compression frames that decompress | none | none |
| readable identifiers, GPU code, float tensors | none | none |

For calibration, on synthetic data of similar entropy the probe measured
chi-square ≈ 731 for zlib and ≈ 1,092 for zstd. Compressed payloads would stand
out; these do not.

Together with the loader importing OpenSSL's AES-256-CBC decryption functions
and TensorRT's runtime factory, and with nothing else in it that could unpack
the payload, the conclusion is:

The `.trtpkg` packages are AES-256-CBC encrypted containers. The loader
decrypts them and hands the result to TensorRT. This is a static conclusion
from three independent observations, not an observed decryption. The packages
also differ per architecture (Ampere 32 MB, Ada 64 MB), so they are built per
GPU generation.

Consequences:

- Whether the engine inside carries PTX or only SASS cannot be determined
  statically without decrypting the package, and this project does not decrypt
  it (section 6).
- The same question can be answered by observation at run time. When
  NVIDIA's own loader runs, TensorRT passes GPU modules to the CUDA driver, and
  a ZLUDA trace records those calls. The harness summarises module kinds (PTX
  or ELF) from their first bytes and never reads or keeps their contents.

## 5. Per-dependency compatibility map (phase 3)

Target: NVIDIA's unchanged `NVAudioEffects.dll` 1.6.1.2, its encrypted
`denoiser_48k.trtpkg` and its bundled TensorRT 10.4.0.26, on an RX 9070 XT
(RDNA4, `gfx1201`) through ZLUDA. The ZLUDA facts below come from reading its
source at commit `eb89ae3` (11 Nov 2026), not from summaries.

Each dependency is assigned one of four categories:

1. Confirmed technical impossibility.
2. Missing functionality that could be implemented.
3. Existing compatibility-layer limitation (true of ZLUDA today, not
   inherent).
4. Untested hypothesis.

### How the stack composes under ZLUDA

ZLUDA's Windows launcher (`zluda.exe [--zluda | --zluda-trace | --nvidia-trace] -- app`)
redirects these DLL names to ZLUDA's own implementations: `nvcuda`, `nvml`,
`cudnn64_8/9`, `cublas64_11/12/13`, `cublasLt64_11/12/13`,
`cusparse64_10/11/12`, `cufft64_11/12`. With `--nvcuda <path>` only the driver
is replaced. It does not touch TensorRT, NVRTC or OpenSSL.

So NVIDIA's model-loading path is preserved: NVIDIA's loader decrypts the
package with NVIDIA's bundled OpenSSL and hands it to NVIDIA's TensorRT, which
runs as an ordinary CUDA program on ZLUDA's driver. cuBLAS, cuBLASLt and cuFFT
calls go to ZLUDA's implementations over rocBLAS, hipBLASLt and hipFFT. On
Windows those come from a HIP SDK; ZLUDA's own docs use the RX 9070 as the
example for picking a `gfx120X` ROCm nightly.

### The map

| # | Dependency | What NVIDIA's code uses | ZLUDA today | Category |
|---|---|---|---|---|
| 1 | Driver API, imported by NVAudioEffects | `cuInit`, `cuCtxDestroy_v2`, `cuCtxPush/PopCurrent_v2`, `cuCtxGetCurrent`, `cuMemsetD32_v2`, `cuDeviceGetName`, `cuGetErrorName`, `cuGetExportTable` | upstream: 8 of 9; `cuGetErrorName` returned NOT_SUPPORTED. Implemented in the patch (built, and called in ZLUDA's own library [V]) | 2, done |
| 2 | Private driver tables (`cuGetExportTable`) | statically visible: CUDART_INTERFACE, TOOLS_TLS, TOOLS_RUNTIME_CALLBACK_HOOKS, CONTEXT_LOCAL_STORAGE_V0301, INTEGRITY_CHECK, CONTEXT_CHECKS. Plus one the static scan missed: `{D2688BF2-8371-E24F-9469-8177C8CCEC27}`, NVAudioEffects' only way of creating its CUDA context [M] | upstream: the six are served; the seventh returned INVALID_VALUE, so `NvAFX_CreateEffect` failed before any model was touched [M]. Implemented in the patch (section 5a) | 2, done |
| 2b | NVAPI GPU check in NVAudioEffects | `NvAPI_EnumPhysicalGPUs`, `GPU_GetBusId`, `GPU_GetBusSlotId`, `GPU_GetArchInfo`, `GPU_GetGPUInfo`, `SYS_GetDriverAndBranchVersion` (section 5a) | ZLUDA redirects `nvapi64.dll` to its own, which lacked the first five: NVAudioEffects then read an uninitialised GPU count and crashed [M]. Implemented in the patch | 2, done |
| 3 | GPU architecture check in NVIDIA's loader | compute capability and name ("Unsupported GPU architecture found") | reports CC 8.5 by default (no NVIDIA part has 8.5), overridable with `ZLUDA_CC`/`ZLUDA_SM`; name gets a ` [ZLUDA]` suffix. The Ampere package accepts CC 8.6 and rejects 8.9 and 12.0 in `GetSupportedDevices`; the Ada package accepts 8.9 [M] | 3: run with `ZLUDA_CC=8.6` (Ampere) or `8.9` (Ada); the matrix does both |
| 4 | NVIDIA's own kernels in NVAudioEffects | 6 modules (gain, VAD, magnitude, dB, normalise, GCC) with PTX for sm_89 using at most `shfl`; a 7th SASS-only module that defines no kernel functions | PTX path; the SASS-only module is ignored, which costs nothing | 4 (static picture favourable) |
| 5 | cuBLAS 12 | `cublasCreate_v2`, `cublasDestroy_v2`, `cublasSetStream_v2`, `cublasSgemm_v2` | all implemented (rocBLAS) | 4 |
| 6 | cuFFT 11 | `cufftPlan1d`, `cufftPlanMany`, `cufftExecR2C`, `cufftExecC2R`, `cufftSetStream`, `cufftDestroy` | all implemented (hipFFT). Upstream issue #634 (`CUFFT_NOT_SUPPORTED`) concerns PyTorch, which uses `cufftXt*` functions that NVIDIA's loader does not import | 4 |
| 7 | TensorRT 10.4 runtime | runs on ZLUDA's driver; loads `nvcuda` and cuBLASLt dynamically; references NVRTC for runtime kernels. Under the mock it deserialises NVIDIA's engine with no run-time compilation and no `cuLink*` call [M] | runtime creation on AMD untested. Upstream lacks cuBLASLt `MatmulAlgoInit`, `AlgoConfigSet/GetAttribute`, `AlgoCheck`, `AlgoCapGetAttribute`, `GetProperty`; `GetVersion` panics; NULL algorithm rejected. All implemented in this project's ZLUDA patch (type-checked and unit-tested, not run on a GPU) | 2, done in the patch; 4 until run |
| 8 | CUDA graphs | NVIDIA's loader captures the whole inference step into a graph and replays it (2 captures, 620 graph launches for the 24.8 s Fan sample) [M]; `disable_cuda_graph` exists | ZLUDA implements stream capture, instantiate, launch, destroy, exec update, get nodes | 4: the matrix tests both ways |
| 9 | The engine's GPU kernels | measured [M]: 23 TensorRT library kernels from fatbinaries that carry PTX, plus 36 Myelin-generated kernels that exist only as sm_86 SASS cubins inside the engine (section 5a) | ZLUDA's module loader uses PTX only and ignores SASS (`zluda/src/impl/module.rs`); a raw cubin fails to load | library kernels: covered; Myelin kernels: 2 (SASS translation), not started, see below |
| 10 | Tensor-core PTX in TensorRT kernels | `mma` m16n8k16 / m16n8k8 / m16n8k32 / m8n8k16, `mma.sp`, `ldmatrix`, `cp.async` | parser and runtime implement `mma` m16n8k16 (f16, bf16 → f32), m16n8k32 (s8 → s32), `ldmatrix`, `cp.async`; the fp16 form uses a lane-shuffle fallback. Not implemented: m16n8k8, m8n8k16, `mma.sp`, `wmma` | 3 now, 2 in principle: the same emulation technique extends to the missing shapes, and sparse `mma.sp` can be expanded to dense |
| 11 | HIP runtime on gfx1201 / Windows | — | upstream issue #646: access violation during initialisation on an RX 9070 with HIP SDK 7.1 and ZLUDA v6-preview.76 (candle/cuBLASLt app) | 4 for this stack; a risk, not a finding |
| 12 | OpenSSL decryption, NVRTC | CPU only | unaffected | not a GPU dependency |

Category 1, confirmed impossibility: nothing found so far.

### Row 9, the engine's kernels, in detail

The mock run (section 5a) settled this for the denoiser: the TensorRT library
kernels are outcome (a), the Myelin kernels are outcome (c). The analysis it
was planned with:

- (a) The engine carries PTX. ZLUDA translates it. Row 10 then decides
  which instructions still need implementing.
- (b) The engine carries SASS that is a copy of TensorRT 10.4.0's own library
  kernels. NVIDIA's public builder library of the same version ships PTX for
  97.5 % of Ampere SASS modules, in the same container. A compatibility layer
  could load NVIDIA's own PTX build of the identical kernel instead.
  `kernel_index.py` decides this by name and by SHA-256 of the module ZLUDA
  received, without keeping or reporting its contents. Category 2: a change to
  ZLUDA's module loader that keeps NVIDIA's kernels and only changes their form.
- (c) The engine carries SASS with no PTX counterpart anywhere (for
  example, kernels generated at build time). That needs SASS-to-AMDGPU binary
  translation. It is undocumented and large, but not impossible: category 2 in
  principle, category 3 in practice.

The Ampere package is the better first target. In TensorRT 10.4's builder
library, all sm_86 SASS has PTX siblings, while 424 Ada containers are
SASS-only.

### 5a. What NVIDIA's stack actually requests: mock-driver run [M]

`compat/mockcuda` is a CUDA driver (`nvcuda.dll`, C, MinGW) that needs no GPU:
device memory is host memory, kernel launches are recorded and skipped, and
every call and every module image handed to it is logged. Its private-table
implementations follow ZLUDA's (the integrity hash is a port of ZLUDA's,
checked against ZLUDA's test vectors and a full-hash cross-check with ZLUDA's
Rust code). `compat/mockcuda/run_mock.py` runs NVIDIA's official
`effects_demo.exe` with NVIDIA's unmodified 1.6.1.2 runtime and
`denoiser_48k.trtpkg` under Wine and summarises the log.

What it found, in the order NVIDIA's code hit it:

1. A private driver table ZLUDA lacks. Before anything else,
   NVAudioEffects calls `cuGetExportTable({D2688BF2-8371-E24F-9469-8177C8CCEC27})`
   and creates its context only through slot 1. Its own error text names the
   call `c4gEtbl_CreateContext`; the arguments are `(CUcontext *out, params,
   CUdevice)`, `params` being 32 bytes (`u64` size 0x20, a `u32` that is 1 at
   every call site, zeros), and it pops the new context if the call made it
   current. Upstream ZLUDA answers INVALID_VALUE, so on an AMD GPU
   `NvAFX_CreateEffect` would fail immediately. The section 5 static claim
   that ZLUDA served every private table NVIDIA uses was wrong; this ID is only
   seen at run time. The patch adds the table to `dark_api` and implements it in
   ZLUDA's driver as ordinary context creation. Verified: ZLUDA's built driver
   library returns it ([V], CPU call); NVIDIA's stack proceeds with it ([M]).
   Whether the `u32` should change scheduling behaviour is untested (4).
2. An NVAPI GPU check. NVAudioEffects then loads `nvapi64.dll` (with
   `LOAD_LIBRARY_SEARCH_SYSTEM32`, no signature check) and accepts the CUDA
   device only if NVAPI enumerates a GPU whose PCI bus and slot match it, with
   `NV_GPU_ARCH_INFO.architecture >= TU100` and `NV_GPU_INFO_V2.tensorCores > 0`.
   It ignores the status of `NvAPI_EnumPhysicalGPUs` and reads the GPU count
   uninitialised. ZLUDA's launcher redirects `nvapi64.dll` by file name, so a
   full System32 path reaches ZLUDA's NVAPI, which did not implement those five
   functions: the count was garbage and the process crashed (reproduced under
   Wine). The patch implements them, reporting the one CUDA device ZLUDA exposes:
   bus and slot from its PCI attributes, the architecture matching its compute
   capability, and core counts from its multiprocessor count. ZLUDA's patched
   `nvapi64.dll`, cross-built for Windows, passes the check under Wine [M].
3. A model driver-version check against `NvAPI_SYS_GetDriverAndBranchVersion`
   ("Model does not support this driver version"). ZLUDA already reports
   999.99; it passes [M].
4. The engine's kernels. With 1 and 2 fixed, `NvAFX_Load` completes,
   TensorRT deserialises the engine, and the sample processes the whole file
   through CUDA graphs. What was loaded and launched for one inference step:

   | Kernels | Launches | Loaded as | Target | PTX available |
   |---|---:|---|---|---|
   | 23 TensorRT library kernels (reformat, int8 and fp16 conversion, `xmma` gemm, gemv and implicit-gemm convolutions, `cuScale`) | 126 | 13 fatbinaries, every one with a PTX entry (sm_80 or sm_86) besides SASS for sm_70 to sm_90 | multi-arch | yes: in the loaded fatbinaries, and all 23 names are in TensorRT 10.4's public library with PTX (`kernel_index.py`) |
   | 36 Myelin-generated fusions | 126 | 37 raw ELF cubins via `cuModuleLoadData` | sm_86 SASS only | no: no PTX inside, none byte-identical to a public module |

   The Ada package is the same shape: 32 sm_89 Myelin cubins, 30 Myelin
   kernels, the rest library kernels. Neither engine compiles anything at run
   time: no NVRTC use, no `cuLink*` calls.

   The Myelin kernels are short fused elementwise and reduction chains, 3.7 to 7
   KB each, in 19 patterns such as `NegExpAddDiv` (a sigmoid),
   `...SliSliMulSubMulAddAddTanMulAdd...` (gate slicing, tanh: recurrent-cell
   arithmetic), `MulSum` and `ResMulSum` (small dot products), and
   `RelMulAddTraResResResCon` (ReLU, transpose, reshape, concatenation).

So the precise remaining blocker for NVIDIA's original denoiser through ZLUDA
is 36 engine-specific kernels that exist only as Ampere SASS. Category 2:
it needs SASS-to-PTX (or SASS-to-AMDGPU) translation of the instruction subset
those kernels use, applied at load time to what NVIDIA's own loader hands the
driver, so the model, weights and kernels stay NVIDIA's. This project has not
done that; section 6 explains why.

### 5b. A standalone SASS-to-PTX lifter [V]

Section 5a shows that the remaining blocker for the denoiser is kernels that exist only as Ampere
machine code, with no PTX for ZLUDA to translate. Whether those particular kernels may be translated is
a licensing question (section 6). Translating SASS in general is a separate, general-purpose problem,
and `compat/sasslift/` addresses it: a translator from `sm_86` SASS to PTX, developed and tested only
against CUDA kernels written for this project and compiled with NVIDIA's public nvrtc, ptxas and
nvdisasm. It contains no model weights, no kernels taken from any product and no decryption.

Design: the published SASS lifters (NVLift, NDSS BAR 2026, 47 instructions on SM75; CuLifter,
arXiv 2604.27486, SM75/90/100/120 but not SM86) target LLVM IR and so have to recover register types,
because SASS registers are untyped 32-bit slots. Targeting PTX avoids that: PTX instructions carry their
own type and `.b32` registers do not, so each SASS register becomes one `.b32` register and each
instruction reads it through a typed `mov.b32` view. No type inference is needed.

Current results, with no GPU involved:

| | |
|---|---:|
| hand-written kernels whose lifted PTX gives bit-identical results to NVIDIA's own PTX and to an independent NumPy model | 31 / 31 |
| corpus kernels that compile to `gfx1201` (RDNA4) code objects with upstream ZLUDA | 53 / 54 (before the corpus grew to 61) |
| the same with this project's ZLUDA patch | 61 / 61 |
| Ampere opcodes validated | 71 |

The 54th kernel, `warp_sync_clock`, uses `%clock64`, which upstream ZLUDA does not define. The code
objects are real (ELF machine `0xe0`, OS/ABI `0x40` AMDHSA, target `amdgcn-amd-amdhsa-unknown-gfx1201`),
but compiling is not executing: none of it has run on a GPU.

Two effects that look like translation bugs and are not:

- ptxas contracts a multiply and an add into `FFMA` by default, removing a rounding step, so the SASS is
  not numerically equivalent to the PTX it came from. The equivalence check builds with `--fmad=false`.
- Reassembling lifted PTX does not always reproduce ptxas's instruction choices. `LEA.HI` lowers to a
  shift and an add, which ptxas compiles back as `IADD3` plus `SHF.R.U64`: different instructions, same
  results. Opcode comparison is used as a hint, not as a correctness test.

The lifter also found two valid PTX forms that ZLUDA `eb89ae3` does not parse, `lop3.b32` and
`set.CmpOp.BoolOp.f16x2.f16x2`. The lifter avoids both.

Coverage, limitations and the hardware test are documented separately:

* [sasslift-coverage.md](sasslift-coverage.md): instruction coverage matrix, generated from the source.
* [sasslift-performance.md](sasslift-performance.md): translation cost and generated code size.
* [sasslift-hardware-readiness.md](sasslift-hardware-readiness.md): how to run the corpus on an AMD
  GPU, and what is still unknown.

### 5c. Lifting the denoiser engine's SASS-only kernels [V for compilation; not executed]

The blocker from section 5a is 36 Myelin kernels (37 cubins) that exist only as sm_86 SASS. The
lifter was run over the cubins NVIDIA's loader handed the mock driver (section 5a), in memory. Only
the aggregate figures below were kept; no translated code was written to the repository or shared.

| | |
|---|---|
| cubins / kernels | 37 / 37, one kernel each |
| SASS instructions | 4,864, in 57 opcode-and-modifier forms |
| constant banks read | bank 0 only (parameters and the stack pointer) |
| module data | each cubin has one unused global (`inf`) whose address sits in `.nv.constant4` through a relocation; no instruction reads bank 4 |
| first run of the lifter | 13 of 37 lifted |
| after the work below | 37 of 37 lift; 37 of 37 assemble with NVIDIA's `ptxas` for sm_86; 37 of 37 compile with this project's ZLUDA `zoc` to `gfx1201` code objects (4.2 s in total) |
| device-specific results | 22 kernels use `MUFU.EX2` and `MUFU.RCP` (the exponential and reciprocal in sigmoid and tanh), whose approximations differ between GPUs; the other 15 are exact arithmetic and data movement |

Three lifter features were missing. Each was implemented and then validated on a kernel written for
this project, bit-identical to NVIDIA's own PTX for the same source and to a NumPy model:

1. Packed f16x2 immediates (22 kernels). `nvdisasm` prints one as two values, high lane first:
   `HFMA2 R3, R3, R4, 0.125, -1.5` adds -1.5 to the low lane. Kernel `half2_imm`; swapping the
   lanes in the lifter makes all 256 outputs wrong, so the order is established, not assumed.
2. Dynamic shared memory (10 kernels). Their `.nv.shared` sections are empty: the size comes from
   the launch (`extern __shared__`). The lift declares a module-scope `.extern .shared` array.
   Kernel `dynamic_shared`.
3. `P2R Rd, PR, RZ, mask` (1 kernel, 6 instructions). ptxas uses it to park a predicate in a
   register when more than seven are live, and reads it back with `ISETP.NE Rd, RZ`; every reader in
   the engine's kernel is of that form. Kernel `p2r_spill` validates that the result is non-zero
   exactly when the predicate is set. Which bit is set is not independently checked, since nothing
   seen here reads individual bits. `R2P` remains refused.

What this does and does not show. It shows that every instruction in the engine's SASS-only kernels
has a translation whose semantics were established on this project's own kernels, and that ZLUDA
compiles the result for the RX 9070 XT's ISA. It does not show that the kernels compute the right
values on AMD: that needs the GPU run in section 7.

### 5d. The other audio effects in the same runtime [M, V for compilation]

The same method (NVIDIA's unchanged sample against the mock driver, then the translator over what
NVIDIA's loader handed the driver, in memory, aggregate figures only) was applied to the other 48 kHz
models in the Ampere 1.6.1.2 package. "Compiles" means every GPU module the engine loads, translated
or PTX, compiles to a `gfx1201` code object with this project's patched `zoc`. Nothing has executed.

| model | mock run | SASS-only kernels | translated | PTX modules | all GPU code compiles for gfx1201 |
|---|---|---|---|---|---|
| `denoiser_48k` | whole file processed | 37 | 37 | 13 | yes, 50 of 50 |
| `dereverb_48k` | whole file processed | 38 | 38 | 10 | yes, 48 of 48 |
| `dereverb_denoiser_48k` | whole file processed | 31 | 31 | 13 | yes, 44 of 44 |
| `superres_16kto48k` | stopped with a page fault before the load finished | 17 modules | 6 | 17 | no: 23 of 34 |

`dereverb_denoiser_48k` needed one more lifter feature: 17 of its kernels compute a sigmoid with an
IEEE-exact reciprocal, which ptxas expands into a fast path and a slow-path routine refined from a
`MUFU.RCP` estimate (next section). The superres gaps, none of which is a confirmed impossibility:

- the page fault: the mock skips kernel launches, so a loader that reads back a GPU result during
  initialisation sees garbage. Likely a property of the mock, not of the engine (untested);
- 3 kernels use the flush-to-zero division routine. It has the same structure as the one now lifted,
  but this project's interpreter does not model flush-to-zero yet, so it cannot be validated;
- 6 kernels round a `MUFU`-derived value with `FMUL.RZ` in an inline sequence that is not a recognised
  routine;
- 2 SASS-only TensorRT GEMM modules use relocated symbol addresses (`32@lo(...)`) and register-indexed
  constant-bank reads (`c[0x0][R87+0x2e8]`), which the lifter does not handle.

### 5e. Correctly-rounded divide, reciprocal and square root [V]

ptxas compiles `div.rn.f32`, `rcp.rn.f32` and `sqrt.rn.f32` into a fast path (a `MUFU` estimate and a
Newton step), a range test (`FCHK` for division, an exponent check otherwise) and a call to a slow-path
routine named for its meaning, such as `__cuda_sm20_rcp_rn_f32_slowpath`. The slow path refines a
`MUFU` estimate and settles the last bit with directed-rounding `FFMA.RM`/`FFMA.RP`, which is tuned to
NVIDIA's estimate. The lifter used to refuse these kernels.

The result of each of these operations is unique (IEEE 754 defines exactly one correctly rounded
value), so the lifter now replaces the construct with the PTX instruction that has that meaning:

- the slow-path call becomes `div.rn.f32`, `rcp.rn.f32` or `sqrt.rn.f32`, written to the register
  the caller reads after the call. For reciprocal and square root the input is the routine's live-in
  register (minus the return address). For division the operands are taken from the `FCHK` that guards
  the call, which tests exactly the numerator and denominator, as registers, negated registers
  (`FCHK P0, -R0, R7` for `-a / b`) or constants (`FCHK P0, R0, 0x3` for `a / 3.0f`, where ptxas bakes
  the constant into the routine). Their values are saved at the `FCHK` and divided at the call. The
  `FCHK` must be the nearest one before the call, with no other call between them, and its predicate
  must guard the call;
- `FCHK` is lifted as always set, so every division takes the now exact path. Its undocumented
  condition no longer matters;
- for the reciprocal and square root, the fast path also had to go. Measured here: with an estimate
  other than NVIDIA's (even an exact one), its single Newton step returns 0.5 instead of 0.50000006 for
  1/1.9999999. The lifter saves the input at the fast path's `MUFU` and at the call, and writes the
  exact value into the join register where both paths meet.

Any other shape is refused. The routines recognised are the non-flush-to-zero f32 ones.

Validation: kernel `precise_math` computes `a / b`, `b / (a * 0.5f)`, `-a / b`, `a / 3.0f`, `2.5f / b`,
`a / a`, `1.0f / b` and `sqrtf(a)` over 2,048 operand pairs covering every combination of signed zeros,
infinities, NaN, subnormals, the smallest and largest normals and overflowing or underflowing quotients,
plus random magnitudes across the whole range. All eight outputs are bit-identical to NVIDIA's PTX for
the same source and to NumPy. Swapping numerator and denominator in the lifter changes 1,949 of the
2,048 quotients; dropping the join overwrite brings back 28 wrong reciprocals. Writing this test found
an interpreter bug (0/0 gave infinity instead of NaN), and differential fuzzing found two lifter bugs
in the first version, both kept as regressions: the fast path's estimate was saved from the wrong
register when the caller copies the operand before the call (`sqrtf(c / b)`,
`fmaf(__frcp_rn(a), __frcp_rn(b), a)`). On the final version, 800 generated float kernels mixing
division, reciprocal, square root and the other float operations: 744 bit-identical to NVIDIA's PTX
(and to NumPy where the model applies), 56 refused (unrecognised shapes of the reciprocal and square
root constructs, refused rather than guessed), no mismatches, no harness errors. The first version
of the matcher translated 573 of 800 on the same kind of campaign.

### ZLUDA's parser on NVIDIA's real PTX (measured)

ZLUDA's own `ptx_parser`, run over every PTX module NVIDIA ships with the
audio runtime and TensorRT 10.4.0.26 [S, measured with ZLUDA's code]:

| Source | Modules | Parsed cleanly by ZLUDA `eb89ae3` | With this project's patch |
|---|---:|---:|---:|
| NVAudioEffects.dll 1.6.1.2 | 6 | 5 | 6 |
| TensorRT `nvinfer_10.dll` | 155 | 153 | 155 |
| TensorRT builder library | 7,408 | 5,064 | 6,936 |

What was missing, and its category:

- `set.eq.f16.f16` in NVIDIA's own `ConvertPowerToDbKernelHalf` (cuda_fp16's
  `hlog10`): ZLUDA already implemented `set` but listed only `.u32/.s32/.f32`
  destinations. A one-line parser fix (category 2, done).
- `mma` m16n8k8 (tf32, f16, bf16), f16-accumulate m16n8k16, int8 m16n8k16 and
  m8n8k16, `.satfinite`: category 2, implemented in the patch
  (`compat/zluda-patches/`). The lane-exchange algorithm was validated by
  simulation; the GPU code is written but not yet compiled or run.
- Module-level `.pragma "abi_param_reg all"`, scalar `fma.rn.bf16`: category
  2, done.
- Sparse `mma.sp` with `ordered_metadata` (446 builder modules): category 2,
  not yet implemented.

### Offline compilation for RDNA4, gfx1201 (measured)

ZLUDA's own offline compiler (`zoc`, built here from ZLUDA `eb89ae3` plus the
patch, with ZLUDA's LLVM fork) compiles PTX to AMD code objects without a GPU
[measured; compilation only, not execution]:

- NVIDIA's audio kernels: all 6 NVAudioEffects modules compile for
  `gfx1201`, and all 42 kernels are present in the code objects. That includes
  `ConvertPowerToDbKernelHalf`, which needed the `set` fix.
- TensorRT runtime: 154 of 155 modules compile. The remaining one, TensorRT's
  `delayKernelEx` (`%clock64`), now translates and links once the GPU library
  is rebuilt.
- New `mma` forms: they translate through the patched front end and need
  only the rebuilt GPU library to link.

With the patched GPU library rebuilt by ZLUDA's own clang, every NVIDIA
audio module, all 155 TensorRT runtime modules and 118 of 120 sampled
TensorRT builder modules compile for `gfx1201`, up from 75 of 120 before the
patch. The two left use `.extern .func` and need CUDA's run-time linker
(`cuLinkCreate`/`AddData`/`Complete`), which ZLUDA does not implement
(category 2; not yet known to matter for the denoiser).

On RDNA4 (`gfx1201`), ZLUDA runs every `mma` through its software fallback.
Its hardware matrix path exists only for RDNA3 (ISA 11.x). An RDNA4 WMMA path
would be a performance improvement, not a correctness requirement
(category 2).

### What "actually executes" means here

Static analysis bounds the surface. It cannot say which of TensorRT's ~43,000
kernels a given engine uses. The traced run records the calls made, the
modules loaded and the kernel names requested during one
`NvAFX_Load` + `NvAFX_Run`. Only those count. `kernel_index.py match` then
classifies each requested kernel as available-as-PTX, SASS-only, or unknown.

## 6. Legal notes on specific steps

A technical document, not legal advice. Each step is assessed on its own.

- Inspection, observation, testing. CDPA s50B (decompilation for
  interoperability by a lawful user), s50BA (observing, studying and testing a
  program's functioning while doing acts the user is entitled to do), and s296A
  (voids contract terms restricting those acts). These cover the static
  analysis and tracing NVIDIA's unchanged sample under ZLUDA, provided the
  person doing it is a lawful user.
- Running NVIDIA software on non-NVIDIA hardware. The Broadcast EULA (§1)
  and the SDK licence limit use to NVIDIA GPUs. s296A does not void a scope
  term like that, and it bears on whether a user is "entitled to do" the acts
  s50BA relies on. Anyone running these steps should weigh that themselves.
- The encryption is now established statically, so the circumvention
  question is concrete. Which provision applies depends on what is protected:
  - s296 covers technical devices applied to a computer program. It
    targets making, dealing in or possessing for commercial purposes means
    intended to remove or circumvent the device, and publishing information
    intended to enable that, by someone knowing or having reason to believe it
    will be used to make infringing copies.
  - s296ZA covers effective technological measures applied to copyright
    works other than computer programs, and targets the act of circumvention
    itself; s296ZD covers devices and services for such works.
  - These packages hold a TensorRT engine: compiled GPU code (a program) plus
    weights and graph data, which may be a non-program work, a database, or not
    protected at all. Both regimes are therefore potentially engaged.

  The project's line: no key extraction, no decryption by the project, no
  publication of decryption methods or keys, and no redistribution of decrypted
  content. Running NVIDIA's unchanged loader, which decrypts in its normal
  operation, and recording call-level metadata is observation (s50BA). Any GPU
  modules a ZLUDA dump writes stay on the machine that produced them and are
  not shared.
- Kernel matching and substitution (section 5, row 9 b). Matching compares
  a SHA-256 of a module that NVIDIA's own loader passed to the driver with hashes
  of NVIDIA's public TensorRT build; nothing is extracted, kept or published.
  Substituting NVIDIA's own public PTX for an identical kernel is the same kind
  of act as ZLUDA translating PTX: a compatibility layer handling code the
  program supplies during normal operation. It involves no decryption by us.
- The mock-driver run (section 5a) runs NVIDIA's unchanged sample and
  loader in their normal operation and records the calls they make: observation
  and testing (s50BA). The module images it writes are what NVIDIA's own loader
  passed to the driver; they stay on the machine that ran it and are not
  committed or shared. The summary keeps formats, counts, target architectures
  and kernel-name patterns only.
- Reporting GPU capabilities through NVAPI (row 2b) is the same kind of act
  as ZLUDA reporting a CUDA compute capability: a compatibility layer answering
  the program's hardware queries for the device that will run it. The check it
  answers is a hardware capability check, not a measure controlling access to
  the model.
- The standalone lifter (section 5b) is developed and tested only on kernels written for this
  project and compiled with NVIDIA's public compiler. Deriving an instruction set's behaviour by
  differential testing against a compiler's own output, using inputs you wrote, raises none of the
  questions below: nothing is decompiled, and the tool is a translator in the same sense as QEMU's
  TCG, Rosetta or ZLUDA's existing PTX front end. Whether any particular proprietary program may
  then be run through it is a separate question about that program and its licence, not about the
  translator, and this project has not applied it to NVIDIA's engine kernels.
- Translating the engine's SASS-only kernels (section 5a, item 4) would mean
  decompiling NVIDIA program code that its loader hands to the driver, at load
  time, so that an independently created program (ZLUDA) can run it. That is the
  case s50B addresses (decompilation by a lawful user to obtain information
  needed for interoperability), with its limits: only to the extent necessary,
  and the information not used for other purposes or given to others. It needs
  no decryption by us. At the user's direction it has now been done in memory over
  the cubins NVIDIA's loader handed the mock driver (section 5c), to find which
  instructions the translation needs. Only aggregate figures were kept; the
  translated code was neither stored in the repository nor shared. In normal use
  the same translation happens inside the driver at load time, on the machine of
  the user who installed NVIDIA's runtime.
- Converting the engine into another format would require decryption by us, so it
  sits on the wrong side of that line regardless of technical feasibility. It is also a
  separate act from interoperability decompilation (s50B covers obtaining
  interface information, not making a working translated copy; s50C can be
  restricted by contract).

## 7. Running the AMD matrix

On a Windows machine with an RDNA4 GPU such as the RX 9070 XT, install Python 3.10+ (`pip install numpy scipy`),
7-Zip, Git with Git LFS, Rust, CMake, the Visual Studio 2022 C++ build tools, the Adrenalin driver and a HIP
SDK for `gfx1201` (ZLUDA recommends a recent `therock-dist-windows-gfx120X` nightly; set `HIP_PATH`). Then:

```
python compat\amd_validation.py --dir C:\maxine
```

That is the whole hardware test. It builds ZLUDA at the pinned commit with patches 0001 and 0002,
self-tests the load-time translator, runs the translator's corpus (90 kernels now) on the GPU
(part A), then runs the matrix below with the patched ZLUDA and load-time translation switched on
(part B), then the Video Effects and AR runtimes (part C, [nvidia-runtime-parity.md](nvidia-runtime-parity.md)), and
writes `C:\maxine\report.md`, scored against the success criteria, and `C:\maxine\amd_validation.zip`.
Add `--nvidia-files <folder>` to use NVIDIA installers you already have instead of downloading them.
`--simulate` rehearses the parts that need no GPU; it was run here and completes, with part A all correct
in the interpreter.

Part B on its own is `python compat\setup_amd_test.py --dir C:\maxine --run`:

That fetches NVIDIA's public Ampere and Ada runtimes (extracted with 7-Zip, not
installed), NVIDIA's MIT sample, TensorRT 10.4.0 (only to build the kernel index)
and the newest ZLUDA, then runs `run_matrix.py`. The matrix contains:

- environment (GPU, driver, HIP runtime and SDK libraries, ZLUDA build) and ZLUDA's `cuda_check`
- `probes.py cuda` natively and under ZLUDA: driver init, device attributes, memory, every known private table, and two PTX kernels of our own (scale; 32-lane `shfl.sync` reduction)
- `probes.py cublas|cufft|trt` under ZLUDA's libraries and under ZLUDA's driver with NVIDIA's own libraries
- `probes.py nvafx`: NVIDIA's loader step by step (create, model path, supported devices, load, parameters, run over the WAV, output sanity) with CC default / 8.6 / 8.6 without CUDA graphs / 8.9 (Ada)
- the same through ZLUDA's tracer, followed by `trace-summary` and `kernel_index.py match`
- NVIDIA's official `effects_demo.exe` under ZLUDA

It writes `C:\maxine\results\summary.md` (one row per run with the last failing
step) and `C:\maxine\results.zip`. The zip contains no NVIDIA DLLs or models, and
no GPU modules ZLUDA may have dumped (those are listed by name and size only).

With patches 0001 and 0002 and translation on, every GPU module the denoiser
loads has been compiled for `gfx1201` here: the 37 translated Myelin cubins
(section 5c) and the 13 TensorRT library modules, from NVIDIA's own PTX in the
fatbinaries that NVIDIA's loader passed to the mock driver (13 of 13 compile with
the patched `zoc`, 72 s in total). Whether they run correctly is what the
hardware run decides. In order of likelihood, what can still fail:

1. HIP initialisation on gfx1201 under Windows (upstream issue #646), before any
   NVIDIA code runs. Part A's smoke kernel separates this from everything else.
2. ZLUDA's run-time behaviour on the library kernels: tensor-core `mma`
   emulation, `cp.async`, CUDA graphs. The `mma` probe and the `nograph` variant
   isolate these.
3. A lifted kernel computing the wrong value. Every instruction form in the 37
   kernels was validated on this project's kernels, but the kernels themselves
   cannot be checked without a GPU. The quality cases would show it as poor or
   broken denoising; the translator log shows which modules were translated.
4. Approximation differences: 22 of the 37 kernels use `MUFU.EX2`/`MUFU.RCP`
   (sigmoid and tanh). AMD's approximations differ in the last bits, which
   should change the audio by far less than the quality thresholds.
5. Load time: each translation starts a Python process (about 0.25 s per
   module here), so loading the engine takes several seconds longer.

With the upstream release, effect creation fails at `NvAFX_CreateEffect`
(section 5a, item 1), as before.

### Without a GPU: the mock-driver run (Linux)

```
sh compat/mockcuda/build.sh <dir>                                    # nvcuda.dll (MinGW-w64)
cargo build --release -p nvapi --target x86_64-pc-windows-gnu       # in a ZLUDA checkout with the patch
python compat/mockcuda/run_mock.py --runtime <afx_harness prepare dir> \
    --demo <Maxine-AFX-SDK>/samples/effects_demo/effects_demo.exe \
    --nvapi <ZLUDA>/target/x86_64-pc-windows-gnu/release/nvapi64.dll \
    --index trt104_index.json.gz --out <work dir>
```

Needs `wine64` and `gcc-mingw-w64-x86-64`. It writes `summary.md` and
`summary.json` (section 5a's tables). Without `--nvapi` the run reproduces the
upstream failure in item 2.

The NVIDIA reference run (2c) is `probes.py nvafx` or `afx_harness.py run` on any
RTX 30/40 machine, without ZLUDA, and `afx_harness.py compare` against the AMD
output.

## Sources

- NVIDIA Broadcast Download Center (public AFX/VFX/AR redistributables): https://www.nvidia.com/en-us/geforce/broadcasting/broadcast-sdk/resources/
- NVIDIA Maxine AFX sample repository (MIT): https://github.com/NVIDIA-Maxine/Maxine-AFX-SDK
- NVIDIA AFX SDK, Install on Windows (`download_features.ps1`): https://docs.nvidia.com/maxine/afx/latest/WindowsAFXSDK/InstallTheAFXSDK.html
- NVIDIA AFX SDK, Get Started on Windows (bundled TensorRT on x64): https://docs.nvidia.com/maxine/afx/latest/WindowsAFXSDK/GetStartedOnWindows.html
- NVIDIA AFX SDK, Run the Sample Application: https://docs.nvidia.com/maxine/afx/latest/WindowsAFXSDK/RunTheSampleApplication.html
- NVIDIA AFX SDK, Linux Get Started and Install: https://docs.nvidia.com/maxine/afx/latest/LinuxAFXSDK/GetStartedOnLinux.html and https://docs.nvidia.com/maxine/afx/latest/LinuxAFXSDK/InstallTheAFXSDK.html
- NGC catalog entry for the Windows AFX SDK: https://catalog.ngc.nvidia.com/orgs/nvidia/teams/maxine/resources/maxine_windows_audio_effects_sdk
- NVIDIA forum, request for ONNX versions of Maxine models: https://forums.developer.nvidia.com/t/nvidia-audio-effects-sdk-models/283099
- TensorRT-RTX engine compatibility: https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/engine-compatibility.html
- TensorRT 10.9.0.34 wheels: https://pypi.nvidia.com/tensorrt-cu12-libs/
- ZLUDA (releases, troubleshooting, `zluda_trace`): https://github.com/vosen/ZLUDA and https://zluda.readthedocs.io/latest/troubleshooting.html
- Third-party ZLUDA `mma.sync` probe results: https://github.com/mathiasbourgoin/Sarek/pull/431
- CDPA 1988 ss. 50B, 50BA, 50C, 296, 296A, 296ZA, 296ZD: https://www.legislation.gov.uk/ukpga/1988/48/contents
- ZLUDA source read for section 5 (commit eb89ae3): https://github.com/vosen/ZLUDA (`zluda/src/lib.rs`, `zluda/src/impl/module.rs`, `dark_api/src/lib.rs`, `zluda_blas`, `zluda_blaslt`, `zluda_fft`, `ptx_parser`, `ptx/lib/zluda_ptx_impl.cpp`, `zluda_common/src/constants.rs`, `zluda_windows/src/lib.rs`, `docs/src/hip_sdk.md`)
- ZLUDA issue #646 (RX 9070 initialisation crash): https://github.com/vosen/ZLUDA/issues/646
- ZLUDA issue #634 (cuFFT NOT_SUPPORTED under PyTorch): https://github.com/vosen/ZLUDA/issues/634
- ZLUDA issue #521 (cuGetProcAddress gaps, KataGo): https://github.com/vosen/ZLUDA/issues/521
- lshqqytiger ZLUDA fork: https://github.com/lshqqytiger/ZLUDA
- TensorRT 10.4.0 Windows wheel: https://pypi.nvidia.com/tensorrt-cu12-libs/
