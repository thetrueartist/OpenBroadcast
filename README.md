<p align="center"><img src="installer/logo.png" width="96" alt=""></p>

<h1 align="center">OpenBroadcast</h1>
<p align="center"><b>NVIDIA Broadcast-style AI effects for AMD Radeon GPUs</b><br>
Noise removal · Room echo removal · Studio voice · Virtual backgrounds · Eye contact · Auto frame ·
Virtual key light · Vignette · Video denoise · Super resolution · Frame generation · Files · AI agent (MCP) control</p>

---

NVIDIA Broadcast only runs on GeForce RTX cards. Its effects are NVIDIA Maxine models shipped as encrypted
TensorRT engines compiled for NVIDIA GPUs, so they cannot be pointed at another vendor's hardware.
OpenBroadcast reimplements the Broadcast 2.3 feature set with open models and ONNX Runtime. It runs on:

* Windows: any DirectX 12 GPU through DirectML, including Radeon RX 5000/6000/7000/9000, Radeon iGPUs,
  Intel and NVIDIA.
* Linux: AMD GPUs through ROCm / MIGraphX when `onnxruntime-rocm` or `onnxruntime-migraphx` is installed.
* Any machine: every effect has a CPU fallback.

Effect IDs, parameters, conflict rules, the Files page and the MCP agent API follow Broadcast 2.3, so
automations written for NVIDIA's gateway also work here. [docs/FEATURE_PARITY.md](docs/FEATURE_PARITY.md)
has the feature-by-feature comparison.

<p align="center"><img src="docs/screenshots/live-camera.png" width="900"
alt="Live page with background blur applied to the camera feed"></p>

## Screenshots

| Microphone | Files | Settings |
|---|---|---|
| <img src="docs/screenshots/live-microphone.png" alt="Microphone tab with noise removal on and live level meters"> | <img src="docs/screenshots/files.png" alt="Files page with one finished job and one in progress"> | <img src="docs/screenshots/settings.png" alt="Settings page: general, AI processing and virtual devices"> |

Captured on Linux with CPU inference. The camera feed is a test video made from NASA's public-domain astronaut
portrait (scikit-image sample data), played through `OPENBROADCAST_FAKE_CAMERA`; the microphone is hearing a
VCTK speech sample. Both go through the normal effect pipeline.

## Features

| | |
|---|---|
| **Microphone** | Noise removal (DeepFilterNet3), Room echo removal (WPE + late-reverb suppression), Studio voice with Default / Bright / Full / Warm mic profiles, live level meters, "Test your microphone" (record, A/B with/without effects, save samples) |
| **Speakers** | Noise removal and room echo removal on what you hear, "Test your speakers" sample scenes |
| **Camera** | Background blur / replace (image or video) / remove, Virtual key light (warm↔cool or your own HDRI), Vignette with face tracking, Video noise removal, Super resolution up to 4K, Frame generation 2×/4×, Eye contact with Natural gaze, Auto frame |
| **Files** | Drag-and-drop batch processing of `.mp4 .mov .mkv .m4a .mp3 .wav` with any mix of effects, queue pause/resume/cancel/retry |
| **AI agents** | Built-in MCP server (`http://127.0.0.1:18100/gateway`) with the same tools as Broadcast 2.3, plus a stdio bridge and an agent skill |
| **App** | Global hotkeys, tray, launch on startup, dark/light theme, GPU/adapter picker, snapshot, flip preview, camera properties, first-run walkthrough |

## Install (Windows)

1. Download `OpenBroadcast-Setup-x.y.z.exe` (or the portable zip) from
   [Releases](https://github.com/thetrueartist/OpenBroadcast/releases), or from the latest
   Build Windows run under *Actions › Artifacts*. The AI models are bundled.
2. Virtual microphone: install [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) (free).
   OpenBroadcast sends your processed mic into `CABLE Input`. In Discord/Zoom/Teams/OBS, choose
   `CABLE Output` as your microphone.
3. Virtual camera: install [OBS Studio](https://obsproject.com/) once (OpenBroadcast uses its virtual camera
   driver), then pick `OBS Virtual Camera` in your apps. Unity Capture also works.
4. Speaker effects (optional): install a second cable (VB-Audio Cable A+B, Hi-Fi Cable or VoiceMeeter).
   Set your chat app's output to that cable. OpenBroadcast cleans it up and plays it on your headset.

> Tip: to make the device names match the original app, open *Sound settings › More sound settings*,
> right-click `CABLE Output` (Recording tab) › Properties and rename it to `Microphone (OpenBroadcast)`.
> Apps will then list that name.
>
> Tip: Settings › AI processing lets you choose the GPU. On laptops with both a Radeon iGPU and a dGPU,
> pick the discrete card.

## Run from source

```bash
git clone https://github.com/thetrueartist/OpenBroadcast
```

```bash
cd OpenBroadcast
```

```bash
python -m pip install -r requirements.txt
```

```bash
python -m openbroadcast
```

Models download automatically on first use and are checked against SHA-256 hashes. To fetch them up front:

```bash
python -m openbroadcast --download-models
```

### NVIDIA's original models (experimental, not yet run on an AMD GPU)

OpenBroadcast can also run NVIDIA's own Maxine models in place of its open ones. On an NVIDIA GPU
that works directly. On an AMD GPU it goes through ZLUDA and this project's translator, which has
been checked thoroughly offline but not yet on hardware
([docs/nvidia-runtime-parity.md](docs/nvidia-runtime-parity.md)). NVIDIA's runtimes are NVIDIA's
software under NVIDIA's licence, which limits use to NVIDIA GPUs; running them on AMD is your
decision. On Windows:

1. Run the hardware test once. It builds the patched ZLUDA and downloads and unpacks NVIDIA's
   public runtimes into the folder you give it:

   ```bash
   python compat\amd_validation.py --dir C:\maxine --input C:\path\to\a\photo-of-you.jpg
   ```

2. Start OpenBroadcast through ZLUDA, with the load-time translator for NVIDIA's SASS-only kernels:

   ```bash
   set ZLUDA_SASS_TRANSLATOR=%CD%\compat\sasslift\translate_module.py
   ```

   ```bash
   C:\maxine\zluda-build\zluda\zluda.exe -- python -m openbroadcast
   ```

3. In Settings › AI processing, set *Audio effects engine* and *Video effects engine* to *NVIDIA
   Maxine (original models)*, and choose the folders: *NVIDIA Audio Effects folder*
   `C:\maxine\maxine\afx-ampere`, *NVIDIA Video Effects folder* `C:\maxine\video\vfx`, *NVIDIA AR
   folder* `C:\maxine\video\ar`. The status shows `nvidia-maxine` for every effect NVIDIA's models
   run; effects with no public NVIDIA model keep using OpenBroadcast's.

### Linux notes

* Microphone and speaker devices are created automatically through PipeWire/PulseAudio (`pactl`):
  `Microphone-(OpenBroadcast)` and `Speakers-(OpenBroadcast)`.
* Virtual camera: `sudo modprobe v4l2loopback devices=1 card_label="Camera (OpenBroadcast)" exclusive_caps=1`
* AMD GPU acceleration: install the ROCm build of ONNX Runtime
  (`pip install onnxruntime-rocm` or `onnxruntime-migraphx`, matching your ROCm version). OpenBroadcast
  picks the GPU up automatically.

## Command line

| command | |
|---|---|
| `openbroadcast --minimized` / `--launch-hidden` | start in the tray |
| `openbroadcast --headless` | effects + MCP gateway without a window |
| `openbroadcast --process in.mp4 --effects background_blur,noise_removal --out DIR` | batch-process files |
| `openbroadcast --mcp-stdio` | stdio ↔ HTTP MCP bridge |
| `openbroadcast --selftest` | print GPU providers, devices and model status |

Environment: `OPENBROADCAST_EP=dml|migraphx|rocm|cpu` forces the execution provider, `OPENBROADCAST_GPU=<n>`
picks the adapter, `OPENBROADCAST_FAKE_CAMERA=<video file>` adds a looping test video as a camera.

## AI agent control (MCP)

```json
{ "mcpServers": { "openbroadcast": { "type": "http", "url": "http://127.0.0.1:18100/gateway" } } }
```

Tools: `get_broadcast_state`, `set_effects`, `describe_effects`, `list_devices`, `set_active_device`,
`set_camera_resolution`, `submit_file_processing`, `get_file_processing_jobs`, `wait_for_processing_update`,
`control_file_processing_jobs`, `get_effect_status`, `toggle_effect`. See
[skills/openbroadcast/SKILL.md](skills/openbroadcast/SKILL.md).

## How the effects are built

| Effect | Technique |
|---|---|
| Noise removal | DeepFilterNet3 (48 kHz), streaming graphs with explicit GRU state, NumPy port of libDF's ERB/complex features and order-5 deep filtering; verified against the offline reference export |
| Room echo removal | Recursive-least-squares WPE (8 taps, 2-frame delay) + Habets late-reverb model with blind RT60 estimation |
| Studio voice | Denoise + dereverb + leveller + per-profile voicing EQ, de-esser, compressor, harmonic exciter, limiter |
| Backgrounds | Robust Video Matting (recurrent, temporally stable) or MODNet + guided-filter edge refinement |
| Eye contact | MediaPipe 478-point mesh with iris; iris re-rendering, sclera refill, mirrored iris reconstruction, lid lift, look-away and blink fade-out |
| Key light | Pseudo-normals from face ellipsoid and matte, Kelvin key/fill or spherical-harmonic HDRI lighting, auto exposure, highlight shoulder |
| Super resolution | Lanczos + AMD FidelityFX CAS-style contrast-adaptive sharpening |
| Frame generation | Bidirectional DIS optical flow with forward-backward occlusion weighting, paced output |

## Interoperability research (`compat/`)

`compat/` holds research into running NVIDIA's own pipeline on AMD hardware. It is separate from the app;
OpenBroadcast does not use any of it. Findings and method are in [docs/compat-research.md](docs/compat-research.md).
`compat/inspect_install.py` writes a read-only inventory of a local Broadcast install.

### SASS to PTX lifter (`compat/sasslift/`)

A translator from compiled NVIDIA GPU code (Ampere SASS) to PTX, which ZLUDA can then compile for AMD GPUs.
It is validated against CUDA kernels written for this project and compiled with NVIDIA's public toolchain.
At load time it translates the modules NVIDIA's runtimes hand the driver, in memory; nothing derived from
them is stored. It contains no NVIDIA model weights, extracted kernels or decryption code.

Status, all measured without a GPU:

* 60 test kernels: the lifted PTX gives bit-identical outputs to NVIDIA's own PTX for the same source (both
  run in this project's PTX interpreter) and matches an independent NumPy model. 14 also reproduce ptxas's
  instruction selection when the lifted PTX is reassembled.
* All 90 corpus kernels compile to gfx1201 (RDNA4) code objects with this repository's ZLUDA patch. Upstream
  ZLUDA compiled 53 of the earlier 54; the exception, `warp_sync_clock`, uses `%clock64`, which upstream does
  not define.
* Differential fuzzing: about 23,000 generated kernels over int, uint, float, half and double, about
  4,800 of them in the `conv` family (f16 directed rounding, 64-bit conversions, `__saturatef`,
  `__fdividef` and the MUFU intrinsics). Since double division and `fmin`/`fmax` on doubles are
  translated, under 1% of double kernels are refused, down from 69%. The latest run, 400 kernels over
  every family with unwritten registers poisoned, found no mismatches.
* A lifter defect that affected NVIDIA's kernels widely is fixed: `CS2R Rn, SRZ` zeroes a register pair
  but was lifted as zeroing one register, and 84 of the 305 kernels NVIDIA's runtimes use read the
  stale half. The interpreter now poisons unwritten registers so such reads cannot pass validation, and
  `compat/sasslift/regcheck.py` finds them statically.
* 87 Ampere opcodes validated. Every other opcode is listed in the coverage matrix with its status and reason.
* ptxas's correctly-rounded divide, reciprocal and square root are translated to the exact PTX instructions
  instead of being refused, so their results no longer depend on the GPU's approximation unit.
* NVIDIA's denoiser engine: all 37 of its SASS-only kernels now lift, assemble with `ptxas` and compile to
  gfx1201 code objects (details in [docs/compat-research.md](docs/compat-research.md), section 5c). None has
  executed on a GPU.
* NVIDIA's Video Effects 0.7.6 and AR 0.8.7 runtimes run under the mock driver for every effect and
  feature, and every GPU module they load compiles for gfx1201: SASS kernels through the translator, PTX
  as shipped or, for the few forms ZLUDA cannot parse (`wmma`, `red`), rewritten at load time; texture
  gather (`tld4`) was added to the ZLUDA patch. Feature by feature status:
  [docs/nvidia-runtime-parity.md](docs/nvidia-runtime-parity.md).
* ZLUDA patch 0002 calls the translator at load time for modules that carry no PTX, so NVIDIA's own runtime
  and model can be tried unchanged on an AMD GPU. `python compat\amd_validation.py --dir C:\maxine` runs
  the whole hardware test on Windows and writes a report scored against fixed criteria.
* Instructions that cannot be translated correctly are rejected with an error naming the instruction.
* The app can run NVIDIA's original models instead of its own where public ones exist (Settings, AI
  processing): noise and room echo removal through NVIDIA's Audio Effects runtime, and the background
  matte, background blur and video noise removal through its Video Effects runtime. The interface reports
  which engine runs each effect.

None of it has been run on real hardware yet.

| | |
|---|---|
| [docs/nvidia-runtime-parity.md](docs/nvidia-runtime-parity.md) | Broadcast features on AMD with NVIDIA's own runtimes: matrix and evidence |
| [docs/sasslift-coverage.md](docs/sasslift-coverage.md) | instruction coverage matrix, generated from the source |
| [docs/sasslift-performance.md](docs/sasslift-performance.md) | translation cost and generated code size |
| [docs/sasslift-hardware-readiness.md](docs/sasslift-hardware-readiness.md) | how to run the hardware test, and what is still unknown |
| [compat/sasslift/README.md](compat/sasslift/README.md) | design, and why it targets PTX rather than LLVM IR |

## Development

```bash
python -m pytest -q
```

CI runs the test suite on Ubuntu and Windows. The Build Windows workflow produces the installer and
portable zip (PyInstaller + Inno Setup) with the models bundled; pushing a `v*` tag publishes a GitHub release.

## Disclaimer

OpenBroadcast is an independent project. It is not affiliated with, endorsed by or derived from the code of
NVIDIA or AMD. "NVIDIA Broadcast" is referenced only to describe feature compatibility. Model licences are
listed in [LICENSE](LICENSE). The optional Robust Video Matting model is GPL-3.0 and is downloaded only for
the background *quality* mode.
