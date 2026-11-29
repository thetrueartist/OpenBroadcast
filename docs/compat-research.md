# Running the original NVIDIA Broadcast pipeline on AMD: compatibility research

Status: phase 1 (static, non-invasive inspection) done. Phase 2 (runtime
observation on a real AMD machine) not started.

The question here is narrow: can NVIDIA's own Broadcast 2.3.0 binaries and
models execute on an AMD GPU through translation layers, shims or alternative
backends, without retraining anything? OpenBroadcast (the rest of this repo) is
a separate, independent app and is not the subject of this document.

No NVIDIA files are in this repository and none will be. Everything below was
measured on a copy of `NVIDIA_Broadcast_v2.3.0.71988672.exe` extracted locally
with 7-Zip. Anyone reproducing this supplies their own copy.

## Method

Phase 1 only reads files. Nothing was executed, patched or decrypted.

- PE headers, import tables and version resources (`pefile`)
- printable strings, to find dynamically resolved APIs, model names and error paths
- CUDA fatbinary headers embedded in the core DLL, to see which GPU code formats ship
- the installer's `.nvi` manifests, for install-time hardware checks
- NVIDIA's public Maxine SDK documentation, for the model packaging scheme

`compat/inspect_install.py` repeats the file-level part of this on any folder
(sizes, hashes, header magic, entropy, imports). It is read-only and reports
metadata only.

## What is in the installer, and what isn't

The installer ships the UI, the core DLL and the virtual devices. It does
**not** ship the Maxine effect SDKs or any model. Those are fetched after
install by `NvBroadcastInstallerOTAUtility.exe` through the NGX over-the-air
service in the NVIDIA driver (`nvngx.dll`, `NVSDK_NGX_OTA_UPDATES_*`), per GPU
("Downloading models for GPU index").

| Component | Shipped in installer | Where it comes from |
|---|---|---|
| Electron UI (`app.asar`) | yes | installer |
| `NvBroadcastCore.dll` 2.3.0 | yes | installer |
| Audio driver `nvrtxvad64v.sys` + `nvrtxaudcap64v.dll` | yes | installer |
| Virtual camera filter | yes | installer |
| `NVAudioEffects.dll`, `NVVideoEffects.dll`, `NVCVImage.dll`, `nvARPose.dll` | no | NGX OTA download |
| `*.trtpkg` models | no | NGX OTA download, per GPU |
| `nvngx.dll`, `nvcuda.dll`, `nvcuvid.dll`, `nvEncodeAPI64.dll` | no | NVIDIA display driver |

So a static copy of the installer cannot answer the model-format question. The
model files only exist on machines where Broadcast once ran on an NVIDIA GPU.

## Layer by layer

### 1. Install-time checks

`NvMaxineModels.nvi` declares `NvBroadcastMinDrvCheck`,
`NvBroadcastSupportedGPUCheck` (marked critical) and a minimum driver of
572.61. The OTA utility also compares PCI IDs against `PCI\VEN_10DE`
(NVIDIA's vendor ID). The stock installer will refuse an AMD machine before any
of the runtime questions come up. The extracted files can be placed by hand.

### 2. `NvBroadcastCore.dll` (the engine)

Static imports that only exist with an NVIDIA driver installed:

| DLL | Functions imported | Purpose |
|---|---|---|
| `nvcuvid.dll` | 13 (`cuvidCreateDecoder`, `cuvidCreateVideoParser`, `cuvidMapVideoFrame64`, ...) | NVDEC, hardware decode of compressed webcam streams |
| `nvEncodeAPI64.dll` | 2 (`NvEncodeAPICreateInstance`, `NvEncodeAPIGetMaxSupportedVersion`) | NVENC |
| `d3d11.dll` | `D3D11CreateDevice` | vendor-neutral |

Windows refuses to load a DLL whose static imports are missing, so on an AMD
machine the core fails before running a single instruction. Media Foundation
(`MFReadWrite`) is also imported, which suggests a non-NVDEC capture path
exists; whether the core falls back to it when NVDEC is unavailable needs a
runtime test.

Dynamically loaded:

- **CUDA driver API.** The CUDA runtime is statically linked; it resolves
  `nvcuda.dll` entry points through `cuGetProcAddress` and also calls
  `cuGetExportTable`, the undocumented driver export tables that static cudart
  depends on.
- **NPP**, `nppidei64_11/12.dll` and `nppig64_11/12.dll`. Only five functions
  are referenced: `nppiResize_8u_C1R_Ctx`, `nppiResize_8u_C3R_Ctx`,
  `nppiResize_8u_C4R_Ctx`, `nppiTranspose_8u_C3R_Ctx`,
  `nppiTranspose_8u_C4R_Ctx`.
- **NGX**, `nvngx.dll`. The core uses one call, `NVSDK_NGX_OTA_UPDATES_GetPath`,
  to find where the OTA service put the SDK DLLs and models.
- **The four Maxine SDK DLLs**, loaded from the OTA path.

Embedded GPU code: five CUDA fatbinaries, each carrying **both PTX and SASS for
sm_52**. Kernels are compositing and colour conversion
(`compositeGPU_kernel`, `blendSingleLayerGPU_Multiply_kernel`,
`premultipliedToStraightColor_kernel`, `YuvToRgbPlanarKernel`, ...). PTX is the
form ZLUDA translates, so the core's own kernels are not a blocker in principle.

GPU selection: the core enumerates CUDA devices, logs `No Nvidia GPU found` /
`No Nvidia RTX GPU found in active mode`, and filters for "tensor-core GPU"
candidates before OTA validation. How that filter is computed (compute
capability, device name, PCI ID) decides whether a translated device passes;
that is a phase 2 measurement.

### 3. The Maxine SDK boundary

This is the most useful finding. The core reaches every AI effect through
NVIDIA's **public, documented Maxine C APIs** and nothing else:

- Audio: `NvAFX_CreateEffect`, `NvAFX_SetString`, `NvAFX_SetU32`,
  `NvAFX_SetFloat`, `NvAFX_SetBool`, `NvAFX_GetU32`, `NvAFX_GetString`,
  `NvAFX_Load`, `NvAFX_Run`, `NvAFX_DestroyEffect`,
  `NvAFX_GetCudaDeviceCount`, `NvAFX_GetCudaDeviceProp`, logger init/uninit
- Video: `NvVFX_CreateEffect`, `NvVFX_SetString/U32/F32/Image/Object/CudaStream`,
  `NvVFX_Load`, `NvVFX_Run`, `NvVFX_AllocateState`, `NvVFX_DeallocateState`,
  `NvVFX_SetStateObjectHandleArray`, CUDA stream create/destroy
- AR: `NvAR_Create`, `NvAR_Load`, `NvAR_Run`, `NvAR_Set*`, `NvAR_Destroy`
- `NvCV_GetErrorStringFromCode` and the exported `NvCVImage` helpers

Effect selectors seen: audio `denoiser`, `dereverb`, `dereverb_denoiser`,
`studio_voice_low_latency` (plus a separate `studio_voice_mic_profiles_48k`
model selected with `NVAFX_PARAM_MIC_PROFILE_ID`); video `GreenScreen`,
`Upscale`, `Denoising`, `Transfer`, `Relighting`, `VideoFrameGeneration`;
AR `FaceBoxDetection`, face tracking, `GazeRedirection`. Model paths go in
through `NvAFX_SetString` (a `.trtpkg` file) and the VFX/AR `ModelDir`
parameter.

A clean, documented interface at this point means the engine can be separated
from the inference runtime without touching NVIDIA code.

### 4. Models

Audio model names from the core and OTA utility: `denoiser_48k.trtpkg`,
`dereverb_48k.trtpkg`, `dereverb_denoiser_48k.trtpkg`,
`studio_voice_low_latency_48k.trtpkg`, `studio_voice_mic_profiles_48k.trtpkg`.

NVIDIA's own SDK documentation says Maxine model files are built per GPU
architecture (SM version), SDK version and sample rate, and that TensorRT is
the bundled inference runtime on x64 (TensorRT-RTX only on ARM64). The Linux
AFX 2.1 guide pins TensorRT 10.9. Developers on NVIDIA's forum have asked for
ONNX versions because the shipped models break with other TensorRT versions.

Taken together, the `.trtpkg` files are almost certainly TensorRT engines (or
wrappers around them) compiled to SASS for one SM generation. That has not been
verified: no `.trtpkg` was available for inspection. Whether they are plain
engines, compressed or encrypted is the single most important open
measurement, and `inspect_install.py` reports exactly that (header magic,
entropy) without reading anything else.

### 5. Virtual devices

The audio driver imports only `HAL.dll`, `ntoskrnl.exe` and `portcls.sys`; the
capture helper imports only standard Windows DLLs. Nothing in their import
tables ties them to an NVIDIA GPU. Whether they check anything at runtime is
untested.

## What each translation route can and cannot do

| Route | Layer it covers | Evidence | Verdict |
|---|---|---|---|
| ZLUDA as `nvcuda.dll` | core's own kernels, CUDA context/streams | kernels ship as PTX; ZLUDA translates PTX to AMD | plausible; `cuGetExportTable` coverage and the tensor-core GPU filter need a runtime test |
| Stub `nvcuvid.dll` / `nvEncodeAPI64.dll` | lets the core load at all | 15 functions total | small; stubs return "unsupported". Depends on the core tolerating that |
| NPP shim (HIP or CPU) | resize/transpose | 5 functions | small |
| `nvngx.dll` shim exposing `NVSDK_NGX_OTA_UPDATES_GetPath` | point the core at the user's existing SDK + model folder | 1 function, undocumented signature | small, but the signature has to be observed, not guessed |
| Original Maxine DLLs + original `.trtpkg` under ZLUDA | the actual AI effects | ZLUDA does not support TensorRT; TensorRT engines carry SASS, ZLUDA consumes PTX | **blocked**. No current project runs TensorRT engines on AMD |
| Convert `.trtpkg` to ONNX / MIGraphX | the actual AI effects on AMD's runtimes | TensorRT's engine format is undocumented and stores fused, tactic-selected kernels; no public tool goes engine to ONNX | not feasible as known today; and see the encryption question below |
| API-compatible `NVAudioEffects.dll` / `NVVideoEffects.dll` / `nvARPose.dll` backed by ONNX Runtime + DirectML | the AI effects, using non-NVIDIA models | interface is public and fully enumerated above | feasible; runs NVIDIA's app and engine on AMD, but not NVIDIA's models |

### The blocker, stated plainly

NVIDIA's AI effects reach the GPU through TensorRT, and the models are
delivered as TensorRT engines compiled for specific NVIDIA architectures. No
translation layer, ZLUDA included, executes TensorRT on AMD hardware, and
there is no documented route from a TensorRT engine back to a portable graph.
Everything else in the stack (UI, engine, own CUDA kernels, NPP, NVDEC/NVENC,
NGX path lookup) looks translatable or stubbable with small, well-defined
shims.

The first realistic milestone is therefore: **NVIDIA's own UI and engine
running on an AMD GPU**, with the effect libraries swapped at the documented
Maxine API boundary. Running NVIDIA's own model weights on AMD would need the
`.trtpkg` question answered first, and is likely not achievable.

## Legal notes on specific steps

This is a technical document, not legal advice. Under UK law, s50B (decompiling
for interoperability), s50BA (observing, studying and testing a program while
lawfully running it) and s296A (which voids licence terms that prohibit those)
cover the inspection above. Two individual steps carry a separate risk:

- **Decrypting model packages, if they turn out to be encrypted.** Circumventing
  a technical protection measure is governed by s296/s296ZA, which s296A does
  not override. If the inventory shows encryption, that step and any tooling for
  it stay out of this project. Measuring entropy to detect encryption is fine.
- **Running NVIDIA's software on non-NVIDIA hardware.** The EULA limits use to
  NVIDIA GPUs (§1). That is a contract term, not a copyright exception question,
  and the risk sits with the person running it. Nothing here redistributes
  NVIDIA files, and shims are written from public API documentation and
  observed behaviour.

## Next steps

1. Run `python compat/inspect_install.py --out broadcast-report` on a machine
   that had Broadcast installed with an NVIDIA GPU (or point it at a backup of
   `C:\ProgramData\NVIDIA\NGX` / the Broadcast install folder). Share the `.md`
   and `.json`, not the files. This settles the `.trtpkg` format question.
2. Phase 2 on the AMD machine: load `NvBroadcastCore.dll` from the user's own
   install with ZLUDA plus the four small shims (NVDEC/NVENC stubs, NPP, NGX
   path lookup) and log how far initialisation gets and where it stops.
3. If phase 2 reaches the Maxine boundary, implement the `NvAFX_*` audio API
   first (13 functions, simplest data path), backed by existing open models,
   and test with NVIDIA's own UI.

## Sources

- NVIDIA Maxine AFX SDK, Get Started on Linux (per-GPU model packages, TensorRT/CUDA versions): https://docs.nvidia.com/maxine/afx/latest/LinuxAFXSDK/GetStartedOnLinux.html
- NVIDIA Maxine AFX SDK, Install: https://docs.nvidia.com/maxine/afx/latest/LinuxAFXSDK/InstallTheAFXSDK.html
- NVIDIA Maxine VFX SDK, Get Started on Windows (bundled TensorRT on x64, TensorRT-RTX on ARM64, supported architectures): https://docs.nvidia.com/maxine/vfx/latest/WindowsVFXSDK/GetStartedonWindows.html
- NVIDIA developer forum, request for ONNX models due to TensorRT version coupling: https://forums.developer.nvidia.com/t/nvidia-audio-effects-sdk-models/283099
- Public Maxine API headers and samples: https://github.com/NVIDIA/MAXINE-AFX-SDK and https://github.com/nvidia/MAXINE-VFX-SDK
- TensorRT engine portability (engines are specific to the GPU and TensorRT version they were built with): https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html
- ZLUDA (PTX to AMD; TensorRT unsupported): https://github.com/vosen/ZLUDA
