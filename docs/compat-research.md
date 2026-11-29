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

- **[S] static**: read directly from file contents (headers, import tables,
  strings, embedded GPU code). Nothing was executed.
- **[D] documented**: stated in NVIDIA's documentation or a cited third-party
  source. Not checked by us.
- **[V] verified**: observed by running something. So far this covers only
  network and download behaviour. **No GPU code has been run.** No NVIDIA or
  AMD GPU has been available to this research.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Static inspection of the Broadcast 2.3.0 installer | done |
| 2a | Static inspection of TensorRT 10.9 (the version the current SDK pins) | done |
| 2b | Format analysis of real Maxine audio model packages | done for `denoiser_48k` (Ampere and Ada): **AES-256-CBC encrypted container** [S] |
| 2c | Reference run on NVIDIA hardware with NVIDIA's own sample app | ready to run; no NVIDIA GPU available |
| 2d | Same run on AMD through ZLUDA, with tracing, to find the exact failure | ready: `compat/setup_amd_test.py` + `compat/run_matrix.py` on the user's RX 9070 XT |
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
| [NVIDIA-Maxine/Maxine-AFX-SDK](https://github.com/NVIDIA-Maxine/Maxine-AFX-SDK) (moved from `NVIDIA/MAXINE-AFX-SDK`) | MIT-licensed API header, import library, sample source, a **prebuilt `effects_demo.exe`** and sample WAVs | public [V] |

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
| `nvcuda.dll` | `cuInit`, `cuCtxDestroy_v2`, `cuCtxPushCurrent_v2`, `cuCtxPopCurrent_v2`, `cuCtxGetCurrent`, `cuMemsetD32_v2`, `cuDeviceGetName`, `cuGetErrorName`, **`cuGetExportTable`** |
| `nvinfer_10.dll` | `createInferRuntime_INTERNAL`, `getInferLibVersion` |
| `cublas64_12.dll` | `cublasCreate_v2`, `cublasDestroy_v2`, `cublasSetStream_v2`, `cublasSgemm_v2` |
| `cufft64_11.dll` | `cufftPlan1d`, `cufftPlanMany`, `cufftExecR2C`, `cufftExecC2R`, `cufftSetStream`, `cufftDestroy` |
| `libcrypto-3-x64.dll` | `EVP_CIPHER_CTX_new`, `EVP_CIPHER_CTX_free`, `EVP_add_cipher`, **`EVP_aes_256_cbc`**, `EVP_DecryptInit_ex`, `EVP_DecryptUpdate`, `EVP_DecryptFinal_ex` |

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

The runtime bundled with NVIDIA's audio redistributable is **TensorRT
10.4.0.26**: `getInferLibVersion` returns 100400 and the build version is 26.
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

**The `.trtpkg` packages are AES-256-CBC encrypted containers. The loader
decrypts them and hands the result to TensorRT.** This is a static conclusion
from three independent observations, not an observed decryption. The packages
also differ per architecture (Ampere 32 MB, Ada 64 MB), so they are built per
GPU generation.

Consequences:

- Whether the engine inside carries PTX or only SASS (hypotheses H1/H2 in the
  previous revision) **cannot be determined statically** without decrypting the
  package, and this project does not decrypt it (section 6).
- The same question can be answered by **observation at run time**. When
  NVIDIA's own loader runs, TensorRT passes GPU modules to the CUDA driver, and
  a ZLUDA trace records those calls. The harness summarises module kinds (PTX
  or ELF) from their first bytes and never reads or keeps their contents.

## 5. Per-dependency compatibility map (phase 3)

Target: NVIDIA's unchanged `NVAudioEffects.dll` 1.6.1.2, its encrypted
`denoiser_48k.trtpkg` and its bundled TensorRT 10.4.0.26, on an RX 9070 XT
(RDNA4, `gfx1201`) through ZLUDA. The ZLUDA facts below come from reading its
source at commit `eb89ae3` (11 Nov 2026), not from summaries.

Categories, as requested:

1. **Confirmed technical impossibility.**
2. **Missing functionality that could be implemented.**
3. **Existing compatibility-layer limitation** (true of ZLUDA today, not
   inherent).
4. **Untested hypothesis.**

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
example for picking a `gfx120X` ROCm nightly. (An earlier revision of this
document said ZLUDA's library support was Linux-only. That is out of date.)

### The map

| # | Dependency | What NVIDIA's code uses | ZLUDA today | Category |
|---|---|---|---|---|
| 1 | Driver API, imported by NVAudioEffects | `cuInit`, `cuCtxDestroy_v2`, `cuCtxPush/PopCurrent_v2`, `cuCtxGetCurrent`, `cuMemsetD32_v2`, `cuDeviceGetName`, `cuGetErrorName`, `cuGetExportTable` | 8 of 9 implemented. `cuGetErrorName` is not (it returns NOT_SUPPORTED), probably only used when formatting an error | 2 (trivial) / 4 whether it matters |
| 2 | Private driver tables (`cuGetExportTable`) | IDs found in NVAudioEffects, TensorRT, cuBLAS, cuBLASLt, cuFFT, NvBroadcastCore: CUDART_INTERFACE, TOOLS_TLS, TOOLS_RUNTIME_CALLBACK_HOOKS, CONTEXT_LOCAL_STORAGE_V0301, INTEGRITY_CHECK, CONTEXT_CHECKS | all served by `dark_api`. An unknown ID would return INVALID_VALUE | covered [S]; 4 for IDs not visible statically |
| 3 | GPU architecture check in NVIDIA's loader | compute capability and name ("Unsupported GPU architecture found") | reports CC **8.5** by default (no NVIDIA part has 8.5), overridable with `ZLUDA_CC`/`ZLUDA_SM`; name gets a ` [ZLUDA]` suffix | 4: the matrix runs default, 8.6 (Ampere package), 8.9 (Ada package) |
| 4 | NVIDIA's own kernels in NVAudioEffects | 6 modules (gain, VAD, magnitude, dB, normalise, GCC) with PTX for sm_89 using at most `shfl`; a 7th SASS-only module that defines no kernel functions | PTX path; the SASS-only module is ignored, which costs nothing | 4 (static picture favourable) |
| 5 | cuBLAS 12 | `cublasCreate_v2`, `cublasDestroy_v2`, `cublasSetStream_v2`, `cublasSgemm_v2` | all implemented (rocBLAS) | 4 |
| 6 | cuFFT 11 | `cufftPlan1d`, `cufftPlanMany`, `cufftExecR2C`, `cufftExecC2R`, `cufftSetStream`, `cufftDestroy` | all implemented (hipFFT). Upstream issue #634 (`CUFFT_NOT_SUPPORTED`) concerns PyTorch, which uses `cufftXt*` functions that NVIDIA's loader does not import | 4 |
| 7 | TensorRT 10.4 runtime | runs on ZLUDA's driver; loads `nvcuda` and cuBLASLt dynamically; references NVRTC for runtime kernels | runtime creation untested. Upstream lacks cuBLASLt `MatmulAlgoInit`, `AlgoConfigSet/GetAttribute`, `AlgoCheck`, `AlgoCapGetAttribute`, `GetProperty`; `GetVersion` panics; NULL algorithm rejected. **All implemented in this project's ZLUDA patch** (type-checked and unit-tested, not run on a GPU) | 2, done in the patch; 4 until run |
| 8 | CUDA graphs | NVIDIA's loader can use graphs; `disable_cuda_graph` exists and Broadcast retries without them | ZLUDA implements stream capture, instantiate, launch, destroy, exec update, get nodes | 4: tested both ways |
| 9 | The engine's GPU kernels | unknown: inside the encrypted package | ZLUDA's module loader **uses PTX only and ignores SASS** (`zluda/src/impl/module.rs`). A SASS-only module loads empty and kernel lookups fail | see below |
| 10 | Tensor-core PTX in TensorRT kernels | `mma` m16n8k16 / m16n8k8 / m16n8k32 / m8n8k16, `mma.sp`, `ldmatrix`, `cp.async` | parser and runtime implement `mma` m16n8k16 (f16, bf16 → f32), m16n8k32 (s8 → s32), `ldmatrix`, `cp.async`; the fp16 form uses a lane-shuffle fallback. **Not implemented:** m16n8k8, m8n8k16, `mma.sp`, `wmma` | 3 now, 2 in principle: the same emulation technique extends to the missing shapes, and sparse `mma.sp` can be expanded to dense |
| 11 | HIP runtime on gfx1201 / Windows | — | upstream issue #646: access violation during initialisation on an RX 9070 with HIP SDK 7.1 and ZLUDA v6-preview.76 (candle/cuBLASLt app) | 4 for this stack; a risk, not a finding |
| 12 | OpenSSL decryption, NVRTC | CPU only | unaffected | not a GPU dependency |

**Category 1, confirmed impossibility: nothing found so far.**

### Row 9, the engine's kernels, in detail

Three outcomes are possible, and the run tells them apart without decrypting
anything ourselves:

- **(a) The engine carries PTX.** ZLUDA translates it. Row 10 then decides
  which instructions still need implementing.
- **(b) The engine carries SASS that is a copy of TensorRT 10.4.0's own library
  kernels.** NVIDIA's public builder library of the same version ships PTX for
  97.5 % of Ampere SASS modules, in the same container. A compatibility layer
  could load NVIDIA's own PTX build of the identical kernel instead.
  `kernel_index.py` decides this by name and by SHA-256 of the module ZLUDA
  received, without keeping or reporting its contents. Category 2: a change to
  ZLUDA's module loader that keeps NVIDIA's kernels and only changes their form.
- **(c) The engine carries SASS with no PTX counterpart anywhere** (for
  example, kernels generated at build time). That needs SASS-to-AMDGPU binary
  translation. It is undocumented and large, but not impossible: category 2 in
  principle, category 3 in practice.

The Ampere package is the better first target. In TensorRT 10.4's builder
library, all sm_86 SASS has PTX siblings, while 424 Ada containers are
SASS-only.

### ZLUDA's parser on NVIDIA's real PTX (measured)

ZLUDA's own `ptx_parser`, run over every PTX module NVIDIA ships with the
audio runtime and TensorRT 10.4.0.26 [S, measured with ZLUDA's code]:

| Source | Modules | Parsed cleanly by ZLUDA `eb89ae3` | With this project's patch |
|---|---:|---:|---:|
| NVAudioEffects.dll 1.6.1.2 | 6 | 5 | **6** |
| TensorRT `nvinfer_10.dll` | 155 | 153 | **155** |
| TensorRT builder library | 7,408 | 5,064 | **6,936** |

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

### Offline compilation to the RX 9070 XT's ISA (measured)

ZLUDA's own offline compiler (`zoc`, built here from ZLUDA `eb89ae3` plus the
patch, with ZLUDA's LLVM fork) compiles PTX to AMD code objects without a GPU
[measured; compilation only, not execution]:

- **NVIDIA's audio kernels:** all 6 NVAudioEffects modules compile for
  `gfx1201`, and all 42 kernels are present in the code objects. That includes
  `ConvertPowerToDbKernelHalf`, which needed the `set` fix.
- **TensorRT runtime:** 154 of 155 modules compile. The remaining one, TensorRT's
  `delayKernelEx` (`%clock64`), now translates and links once the GPU library
  is rebuilt.
- **New `mma` forms:** they translate through the patched front end and need
  only the rebuilt GPU library to link.

With the patched GPU library rebuilt by ZLUDA's own clang, **every** NVIDIA
audio module, **all 155** TensorRT runtime modules and **118 of 120** sampled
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

- **Inspection, observation, testing.** CDPA s50B (decompilation for
  interoperability by a lawful user), s50BA (observing, studying and testing a
  program's functioning while doing acts the user is entitled to do), and s296A
  (voids contract terms restricting those acts). These cover the static
  analysis and tracing NVIDIA's unchanged sample under ZLUDA, subject to the
  user being a lawful user.
- **Running NVIDIA software on non-NVIDIA hardware.** The Broadcast EULA (§1)
  and the SDK licence limit use to NVIDIA GPUs. s296A does not void a scope
  term like that, and it bears on whether the user is "entitled to do" the acts
  s50BA relies on. That is the user's risk to weigh.
- **The encryption** is now established statically, so the circumvention
  question is concrete. Which provision applies depends on what is protected:
  - **s296** covers technical devices applied to a **computer program**. It
    targets making, dealing in or possessing for commercial purposes means
    intended to remove or circumvent the device, and publishing information
    intended to enable that, by someone knowing or having reason to believe it
    will be used to make infringing copies.
  - **s296ZA** covers effective technological measures applied to copyright
    works **other than** computer programs, and targets the act of circumvention
    itself; s296ZD covers devices and services for such works.
  - These packages hold a TensorRT engine: compiled GPU code (a program) plus
    weights and graph data, which may be a non-program work, a database, or not
    protected at all. Both regimes are therefore potentially engaged.

  The project's line: no key extraction, no decryption by the project, no
  publication of decryption methods or keys, and no redistribution of decrypted
  content. Running NVIDIA's unchanged loader, which decrypts in its normal
  operation, and recording call-level metadata is observation (s50BA). Any GPU
  modules a ZLUDA dump writes stay on the user's machine and are not shared.
- **Kernel matching and substitution (section 5, row 9 b).** Matching compares
  a SHA-256 of a module that NVIDIA's own loader passed to the driver with hashes
  of NVIDIA's public TensorRT build; nothing is extracted, kept or published.
  Substituting NVIDIA's own public PTX for an identical kernel is the same kind
  of act as ZLUDA translating PTX: a compatibility layer handling code the
  program supplies during normal operation. It involves no decryption by us.
- **Converting the engine into another format** would require decryption by us, so it
  sits on the wrong side of that line regardless of technical feasibility. It is also a
  separate act from interoperability decompilation (s50B covers obtaining
  interface information, not making a working translated copy; s50C can be
  restricted by contract).

## 7. Running the AMD matrix

On the RX 9070 XT machine (Windows), install Python 3.10+ (`pip install numpy scipy`),
7-Zip, the Adrenalin driver and a HIP SDK for `gfx1201` (ZLUDA recommends a recent
`therock-dist-windows-gfx120X` nightly; set `HIP_PATH`). Then:

```
python compat\setup_amd_test.py --dir C:\maxine --run
```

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
