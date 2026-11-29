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
| 2d | Same run on AMD through ZLUDA, with tracing, to find the exact failure | ready to run on the user's AMD machine |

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

## 5. Inference runtime routes

| Route | State |
|---|---|
| A. NVIDIA's runtime + models + sample app, unchanged, under ZLUDA on Windows | **ready to test** with public files; predicted failure points below |
| B. The same on Linux (ZLUDA's cuBLAS/cuDNN support is Linux-only [D]) | blocked on access: the Linux SDK is enterprise-gated and there is no public Linux redistributable |
| C. TensorRT-RTX | x64 Maxine packages are classic TensorRT [D]; not applicable to these packages |
| D. Convert the engine into ONNX/MIGraphX | **blocked by the encryption**: needs decrypting the package first (section 6), on top of the undocumented engine format |
| E. Translate SASS to AMD machine code | no production tool exists |
| F. Reimplement the Maxine API over other models | not the goal; listed for completeness |

Predicted failure points for route A, in the order they should occur. These
are [S]-based predictions to be confirmed or refuted by running:

1. Without ZLUDA: `nvcuda.dll` is missing, so Windows refuses to start
   `effects_demo.exe` (`STATUS_DLL_NOT_FOUND`).
2. With ZLUDA: `cuGetExportTable`, called directly by `NVAudioEffects.dll` and
   by the CUDA libraries, returns private driver tables ZLUDA may not provide.
3. NVIDIA's architecture check: the loader decides whether the reported GPU
   matches the model ("Unsupported GPU architecture found" / "model is not
   appropriate for the GPU architecture"). The outcome depends on the compute
   capability and name ZLUDA reports.
4. cuBLAS and cuFFT: NVIDIA's own builds would run as ordinary CUDA programs
   through ZLUDA. cuBLAS is almost all PTX-backed, cuFFT has 3,929 SASS-only
   containers.
5. TensorRT deserialising the decrypted engine and loading its kernels, in
   whatever form the engine carries them.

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
- **Route D (conversion)** would require decryption by us, so it sits on the
  wrong side of that line regardless of technical feasibility. It is also a
  separate act from interoperability decompilation (s50B covers obtaining
  interface information, not making a working translated copy; s50C can be
  restricted by contract).

## 7. Running phase 2c/2d

Everything is public. On Windows (PowerShell), with Python and 7-Zip installed:

1. Download the Audio Effects 1.6.1 installers for **Ampere** and **Ada** from
   the [Broadcast Download Center](https://www.nvidia.com/en-us/geforce/broadcasting/broadcast-sdk/resources/).
   Extract each with 7-Zip into its own folder. Do not run the installers.
2. `git clone https://github.com/NVIDIA-Maxine/Maxine-AFX-SDK` (prebuilt
   `samples\effects_demo\effects_demo.exe`, sample WAVs).
3. `python compat\afx_harness.py prepare --redist <extracted Ampere folder> --out afx-ampere`
   (and the same for Ada).
4. Baseline, no ZLUDA:
   `python compat\afx_harness.py run --demo <repo>\samples\effects_demo\effects_demo.exe --sdk-dir afx-ampere --model afx-ampere\models\denoiser_48k.trtpkg --input <repo>\samples\effects_demo\input_files\denoiser\48k\Fan_48k.wav --tag amd-baseline`
5. With ZLUDA (latest release from https://github.com/vosen/ZLUDA/releases;
   the launcher is `zluda_with.exe` or `zluda.exe` depending on version): the
   same command with `--tag amd-zluda --wrap "<zluda>\zluda_with.exe --nvcuda <zluda>\nvcuda.dll --"`.
6. With tracing: `--tag amd-trace --wrap "<zluda>\zluda_with.exe --nvcuda <zluda>\zluda_trace.dll --" --env ZLUDA_LOG_DIR=runs\amd-trace\zluda`,
   then `python compat\afx_harness.py trace-summary runs\amd-trace\zluda`.
7. Repeat 4–6 with the Ada runtime.
8. Share each `runs\<tag>\run.json`, `stderr.txt`, `stdout.txt` and
   `trace_summary.json`. Delete any GPU module files ZLUDA wrote and do not
   share them.

The NVIDIA reference run (2c) is the same `run` command without `--wrap`, on
any RTX 30 or 40 card.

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
