# Running the original NVIDIA Broadcast pipeline on AMD: compatibility research

The question is narrow: can NVIDIA's own Broadcast binaries and Maxine models
execute on an AMD GPU through translation layers or alternative runtimes,
without retraining anything? OpenBroadcast (the rest of this repo) is a
separate, independent app and is not the subject of this document.

No NVIDIA files are in this repository. Everyone reproducing this supplies
their own legitimately obtained copies; the tools in `compat/` only read files
and write reports.

## Evidence levels

Every finding below is tagged with how it was established. These levels are
kept separate on purpose: a static observation does not show that anything
will run.

- **[S] static**: read directly from file contents (headers, import tables,
  strings, embedded GPU code). Nothing was executed.
- **[D] documented**: stated in NVIDIA's documentation or a cited third-party
  source. Not checked by us.
- **[V] verified**: observed by running code. **There are no [V] results yet.**
  No NVIDIA or AMD GPU has been available to this research so far.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Static inspection of the Broadcast 2.3.0 installer | done |
| 2a | Static inspection of the TensorRT version the Maxine SDK pins | done |
| 2b | Format analysis of the official Maxine audio model packages | tool ready (`compat/trtpkg_probe.py`); packages not yet obtained |
| 2c | Reference run of one effect on NVIDIA hardware with NVIDIA's sample app | harness ready (`compat/afx_harness.py`); no NVIDIA GPU available |
| 2d | Same run on AMD through ZLUDA, with tracing, to find the exact failure | harness ready; needs the user's AMD machine |

## 1. Broadcast 2.3.0 installer

From phase 1. All [S] unless marked.

- The installer ships the Electron UI, `NvBroadcastCore.dll`, the virtual
  audio driver and the virtual camera. It does **not** ship the Maxine SDK
  DLLs or any model. `NvBroadcastInstallerOTAUtility.exe` fetches those per
  GPU through the driver's NGX OTA service (`NVSDK_NGX_OTA_UPDATES_*`).
- `NvMaxineModels.nvi` declares a critical supported-GPU check and a minimum
  driver of 572.61; the OTA utility compares PCI IDs against `PCI\VEN_10DE`.
- `NvBroadcastCore.dll` statically imports `nvcuvid.dll` (13 functions) and
  `nvEncodeAPI64.dll` (2), which exist only with an NVIDIA driver, so Windows
  will not load it on an AMD machine as-is. It resolves the CUDA driver API
  through `cuGetProcAddress` and also calls `cuGetExportTable` (the
  undocumented driver tables used by the static CUDA runtime). It loads NPP
  dynamically and references five NPP functions (`nppiResize_8u_C1R/C3R/C4R_Ctx`,
  `nppiTranspose_8u_C3R/C4R_Ctx`), and uses one NGX call,
  `NVSDK_NGX_OTA_UPDATES_GetPath`.
- Its own GPU code is five fatbinary containers, each with PTX and SASS for
  sm_52. The PTX decodes to plain text.
- It reaches every AI effect only through the public Maxine C APIs
  (`NvAFX_*`, `NvVFX_*`, `NvAR_*`, `NvCV_*`). Audio effect selectors:
  `denoiser`, `dereverb`, `dereverb_denoiser`, `studio_voice_low_latency`, plus
  `studio_voice_mic_profiles_48k`. Models are passed as `.trtpkg` paths.

Counting imported functions gives the size of an API surface, not the effort
of reproducing it. NVDEC/NVENC stubs would also have to make the core take a
non-NVDEC path, which is untested; NPP functions have exact rounding and
stream semantics; the NGX OTA call has no public signature; and
`cuGetExportTable` exposes private driver interfaces whose coverage in ZLUDA
is a known weak point. None of these has been attempted.

## 2. The official Maxine Audio Effects SDK

All [D], from NVIDIA's AFX SDK documentation.

- Windows x64 SDK: a core package (API, dependencies, download scripts) plus AI
  features from NGC. TensorRT is bundled on x64; TensorRT-RTX is used on
  Windows ARM64. Driver 572.61 or later.
- `features\download_features.ps1 -GPU_Architecture <turing|ampere|ada|blackwell>
  -NGC_Org nvidia -NGC_Team maxine -Effects denoiser-48k -Output_Directory .`
  The docs state the downloading machine **does not need a GPU**. It needs an
  NGC API key (personal NGC account). Every NGC Maxine endpoint returned 401
  unauthenticated when tried from this research environment [V for the 401
  only].
- The SDK resources on NGC (`nvidia/maxine/maxine_windows_audio_effects_sdk`,
  latest `3.0.0_woa`; `maxine_linux_audio_effects_sdk`, latest `3.0.0`) are
  `isPublic: false`, `canGuestDownload: false`, with product entitlements
  `nvidia-dev` and `nv-ai-enterprise`. With a fresh personal key the metadata
  is readable, but listing versions returns `402 PAYMENT_REQUIRED` ("API Key
  does not have correct permissions (or subscriptions)") [V]. Downloading needs
  the account to hold one of those entitlements, i.e. NVIDIA Developer Program
  membership or an AI Enterprise subscription/evaluation.
- Linux SDK pins CUDA 12.8.1, TensorRT 10.9.0.34 and cuDNN 9.7.1, bundled under
  `external/cuda`. Linux model folders are per SM version (`models/sm_89/`
  etc.) and the Linux downloader takes datacenter GPU names (`a10` and `a40`
  are sm_86, `l4` and `l40` are sm_89).
- The official harness is the `effects_demo` sample, driven by a config file
  (`effect`, `effect_version`, `input_sample_rate`, `output_sample_rate`,
  `model`, `input_wav`, `output_wav`, `intensity_ratio`, `real_time`,
  `enable_vad`). It ships with sample input WAVs.

Broadcast's model is named `denoiser_48k.trtpkg`, the same name the SDK uses
for BNR 1.0 at 48 kHz. Whether the files are byte-identical is unknown until
both are hashed.

## 3. TensorRT 10.9.0.34, the runtime under the models

NVIDIA publishes this exact build on its PyPI index
(`tensorrt_cu12_libs-10.9.0.34-…-win_amd64.whl`). It was downloaded to a
scratch directory, not the repo, and read with `compat/fatbin_census.py`.
All [S].

| DLL | Fatbin containers | With PTX | SASS only | PTX entries that decode to plain text |
|---|---:|---:|---:|---:|
| `nvinfer_10.dll` (runtime, 441 MB) | 4,489 | 146 | 4,343 | 157 of 157 |
| `nvinfer_builder_resource_10.dll` (2.0 GB) | 15,783 | 7,820 | 7,963 | 7,820 of 7,820 |
| `nvinfer_plugin_10.dll` | 60 | 56 | 4 | 56 of 56 |

All SASS entries are valid CUDA ELF objects. Payloads are LZ4-block or zstd
compressed, as standard for fatbinaries.

What the split looks like by architecture:

- The SASS-only containers are mostly Hopper, Blackwell or Turing
  specific (`sm_90`, `sm_100`, `sm_120`, `sm_75`). The builder library also has
  424 SASS-only containers for Ada (`sm_89` + `sm_120`). In the builder
  library, every container with Ampere `sm_86` SASS also carries `sm_86` PTX.
  In the runtime DLL, 4 SASS-only containers include `sm_86`.
- The runtime DLL's 157 PTX modules use no tensor-core or async-copy
  instructions; they are generic kernels.
- In the builder library's PTX, 4,325 modules use `mma` (tensor cores), 3,855
  `ldmatrix`, 3,773 `cp.async`. The most common forms are `ldmatrix.m8n8.x4`,
  `mma.sp` (structured sparsity), and `mma.m16n8k32`, `m16n8k8`, `m16n8k16` and
  `m8n8k16`.
- TensorRT generates some kernels at runtime: it references NVRTC and the PTX
  JIT ("Convolution + generic activation fusion is disable due to incompatible
  driver or nvrtc"). Code generated that way reaches the GPU as PTX through the
  CUDA driver API, which is the layer ZLUDA replaces. This is an inference from
  strings, not an observed call sequence.
- TensorRT contains PTX deobfuscation support ("Deobfuscation key for specified
  ptx input"). None of the PTX it ships is obfuscated. Whether engines can carry
  obfuscated PTX is unknown.
- Crypto word matches in this DLL ("aes", "gcm") are LLVM CPU-feature names,
  not encryption code. Keyword searches are unreliable in binaries that embed a
  compiler, so the probe treats them as weak evidence.

What this does establish: TensorRT is not uniformly locked to NVIDIA SASS. For
Ampere-class GPUs its kernels ship in PTX, a form ZLUDA consumes.

What it does not establish:

- That ZLUDA can run those PTX modules. A third-party test suite reports
  `mma.m16n8k16` as bit-exact on ZLUDA v7-preview.3 on an RX 7900 XTX and
  `wmma` as rejected [D]. Nothing here covers `mma.sp`, `m16n8k32` or the
  combination TensorRT needs.
- What a Maxine engine actually loads at run time. Most of these kernels live
  in the *builder* library, which an application does not need for inference,
  so an engine probably carries the kernels it uses. Whether it carries them as
  SASS for one architecture, or also as PTX, decides the ZLUDA question. That
  needs the model packages (section 4).
- That ZLUDA's TensorRT support is adequate. ZLUDA does not list TensorRT as
  supported [D], and on Windows its performance-library support (cuBLAS, cuDNN)
  is Linux-only [D].

## 4. The model packages: open questions and how they get answered

These are hypotheses, not findings. `compat/trtpkg_probe.py` is built to
separate them, and was validated on synthetic samples: random bytes, zlib,
zstd and LZ4 streams, raw float tensors, and a blob containing real CUDA code.
On those samples entropy alone was 7.98–7.997 for random, zlib and zstd alike,
while chi-square against a uniform byte distribution was about 257, 731 and
1,092 respectively. That is why entropy is not used on its own.

| Hypothesis | What the probe would show |
|---|---|
| H1: a plain TensorRT engine with SASS for one architecture | readable structure, CUDA ELF objects for one sm_XX, no PTX; packages for Ampere and Ada differ in GPU code |
| H2: an engine that also carries PTX | PTX text or PTX fatbin entries inside the package |
| H3: a compressed wrapper around an engine | a known frame (zstd/LZ4/zlib) at a fixed offset that actually decompresses, chi-square well above 255 |
| H4: an encrypted wrapper | almost every block statistically indistinguishable from random, no frame decompresses, nothing readable; corroborated only if the loading library imports or contains decryption code |

H4 cannot be settled by statistics alone. Unknown compression codecs can look
random too, which is why the probe also reports the loader's crypto API
imports. Even an encrypted *outer* layer would not say whether the engine
inside differs from H1 or H2.

## 5. Inference runtime routes

| Route | Depends on | State |
|---|---|---|
| A. Official Windows SDK + its TensorRT under ZLUDA on Windows | H2 or library kernels with PTX; ZLUDA coverage of TensorRT's driver usage; cuBLAS/cuDNN if the engine uses them (ZLUDA: Linux only) | untested |
| B. Official **Linux** SDK + TensorRT 10.9 under ZLUDA on ROCm | as A, but ZLUDA's cuBLAS/cuDNN support exists on Linux [D] | untested; looks like the stronger ZLUDA route; needs Linux on the AMD machine |
| C. TensorRT-RTX (engines compiled on the device at run time) | whether Maxine ships TensorRT-RTX packages for x64 (docs: ARM64 only), and whether its JIT emits PTX through the driver | untested; NVIDIA publishes ONNX Runtime TensorRT-RTX builds, so the runtime itself is obtainable |
| D. Convert the engine into a portable graph (ONNX, MIGraphX) | H1/H2 with cleartext weights; recovering a graph from fused, tactic-selected kernels | hardest route; no public tool goes from a TensorRT engine to ONNX |
| E. Translate SASS to AMD machine code | a SASS-to-AMDGPU binary translator | no production tool exists; research-grade only |
| F. Reimplement the Maxine API over other models | — | not the goal of this project; listed for completeness only |

None of these is ruled out by evidence yet. A and B become concrete as soon
as one model package is inspected and one reference run exists.

## 6. Legal notes on specific steps

A technical document, not legal advice. Each step is assessed on its own.

- **Inspection and observation.** CDPA s50B permits decompilation by a lawful
  user where necessary to obtain information needed for interoperability of an
  independently created program. s50BA permits observing, studying and testing
  a program's functioning while doing acts the user is entitled to do. s296A
  voids contract terms that prohibit or restrict those acts. That covers the
  inspection above and tracing NVIDIA's sample under ZLUDA, *subject to the
  user being a lawful user*.
- **Running NVIDIA software on non-NVIDIA hardware.** The Broadcast EULA (§1)
  and the SDK licence limit use to NVIDIA GPUs. s296A does not void a scope
  term like that, and it bears on whether the user is "entitled to do" the acts
  s50BA relies on. That is the user's risk to weigh.
- **Circumvention, if a package turns out to be encrypted.** Which provision
  applies depends on what the encryption protects:
  - **s296** covers technical devices applied to a **computer program**. It
    targets dealing in circumvention means and publishing information intended
    to enable circumvention, by someone knowing or having reason to believe
    the result will be used to make infringing copies.
  - **s296ZA** covers effective technological measures on copyright works
    **other than** computer programs, and targets the act of circumvention
    itself. s296ZD covers devices and services for such works.
  - A TensorRT engine mixes compiled GPU code (a program) with weights and
    graph data, which may be a non-program work, a database, or not protected
    at all. Whether each regime applies to a given package would have to be
    worked out for that package. Until then, no decryption is done and no
    circumvention information is published here.
- **Converting a model to another format (route D)** is a separate act from
  interoperability decompilation. s50B covers obtaining interface information,
  not making a working translated copy of the model, and s50C (copying or
  adapting as necessary for lawful use) can be restricted by contract. Assess
  it separately if route D becomes technically real.

## 7. Next steps, in order

1. **Get one official model package** (needs a personal NGC account, free):
   download `denoiser-48k` for `ampere` and `ada` with
   `download_features.ps1`, then run
   `python compat/trtpkg_probe.py <sdk>\features --loader <feature dll> --out trtpkg-report`
   and `python compat/fatbin_census.py <feature dll> <bundled nvinfer dll>`.
   Share the reports, not the files. This settles H1–H4.
2. **Reference run on NVIDIA hardware**: build `effects_demo`, then
   `python compat/afx_harness.py run --demo effects_demo.exe --model …\denoiser_48k.trtpkg --input <sample wav> --tag nvidia-ref`.
   No NVIDIA GPU is available to this research. Options are a borrowed RTX
   card, or a short-lived cloud VM with an sm_86 GPU (A10/A10G), using the
   Linux SDK.
3. **AMD run with tracing**: the same command with `--wrap` pointing at ZLUDA,
   once plain and once with `zluda_trace`, then
   `python compat/afx_harness.py trace-summary <log dir>`. Record the last CUDA
   call before the failure, the failing status, and any PTX that ZLUDA
   rejected.
4. Only then decide between routes A–D.

## Sources

- NVIDIA AFX SDK, Install on Windows (`download_features.ps1`, GPU architecture parameter, no GPU needed to download): https://docs.nvidia.com/maxine/afx/latest/WindowsAFXSDK/InstallTheAFXSDK.html
- NVIDIA AFX SDK, Get Started on Windows (bundled TensorRT on x64, TensorRT-RTX on ARM64): https://docs.nvidia.com/maxine/afx/latest/WindowsAFXSDK/GetStartedOnWindows.html
- NVIDIA AFX SDK, Run the Sample Application (`effects_demo` config format): https://docs.nvidia.com/maxine/afx/latest/WindowsAFXSDK/RunTheSampleApplication.html
- NVIDIA AFX SDK, Linux Get Started and Install (CUDA 12.8.1, TensorRT 10.9.0.34, cuDNN 9.7.1, per-SM model folders): https://docs.nvidia.com/maxine/afx/latest/LinuxAFXSDK/GetStartedOnLinux.html and https://docs.nvidia.com/maxine/afx/latest/LinuxAFXSDK/InstallTheAFXSDK.html
- NVIDIA VFX SDK, Get Started on Windows: https://docs.nvidia.com/maxine/vfx/latest/WindowsVFXSDK/GetStartedonWindows.html
- NVIDIA forum, request for ONNX versions of Maxine models: https://forums.developer.nvidia.com/t/nvidia-audio-effects-sdk-models/283099
- TensorRT-RTX engine compatibility (engines compiled for the device at run time): https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/engine-compatibility.html
- TensorRT 10.9.0.34 wheels: https://pypi.nvidia.com/tensorrt-cu12-libs/
- ZLUDA troubleshooting (`zluda_trace`, `ZLUDA_LOG_DIR`, Windows performance libraries Linux-only): https://zluda.readthedocs.io/latest/troubleshooting.html and https://github.com/vosen/ZLUDA
- Third-party ZLUDA `mma.sync` probe results (v7-preview.3, RX 7900 XTX): https://github.com/mathiasbourgoin/Sarek/pull/431
- ZLUDA Q4 2025 progress report: https://phoronix.com/news/zluda-q4-2025-report
- CDPA 1988 ss. 50B, 50BA, 50C, 296, 296A, 296ZA, 296ZD: https://www.legislation.gov.uk/ukpga/1988/48/contents
