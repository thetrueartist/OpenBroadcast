<p align="center"><img src="installer/logo.png" width="96" alt=""></p>

<h1 align="center">OpenBroadcast</h1>
<p align="center"><b>NVIDIA Broadcast-style AI effects for AMD Radeon and other GPUs</b><br>
Noise removal · Room echo removal · Studio voice · Virtual backgrounds · Eye contact · Auto frame ·
Virtual key light · Vignette · Video denoise · Super resolution · Frame generation · Files · AI agent (MCP) control</p>

---

This repository holds three things, which are easy to confuse:

| | what it is | status |
|---|---|---|
| **OpenBroadcast**, the app | A reimplementation of the NVIDIA Broadcast 2.3 feature set with **open models** on ONNX Runtime (DirectML on Windows, so any DirectX 12 GPU; ROCm on Linux; CPU everywhere) | works today; this is what the installer gives you |
| **NVIDIA engine** (`openbroadcast/nvidia`), optional | Bindings that let the app run **NVIDIA's own** Audio Effects, Video Effects and AR runtimes and models instead, from folders you supply. On an AMD GPU this needs ZLUDA (a CUDA implementation for AMD) with this project's patches | experimental: built and tested offline, **never yet run on an AMD GPU** |
| **SASS translator** (NvidiaTranslator, pinned in `vendor/nvidiatranslator`) | A general-purpose translator from NVIDIA GPU machine code (Ampere SASS) to PTX, which ZLUDA calls at load time for NVIDIA's kernels that ship without PTX. Also prepared as a standalone research project | validated differentially offline; not run on any GPU |

Nothing NVIDIA ships is in this repository or the installer. Effect IDs, parameters, conflict
rules, the Files page and the MCP agent API follow Broadcast 2.3, so automations written for
NVIDIA's gateway also work here.

<p align="center"><img src="docs/screenshots/live-camera.png" width="900"
alt="Live page with background blur on the camera; the effect card names the engine that ran it"></p>

## Architecture

```mermaid
flowchart LR
    subgraph app["OpenBroadcast (this repository)"]
        UI["Qt UI, tray, hotkeys<br/>MCP gateway, Files queue"] --> CORE["engine: effect state,<br/>audio routes, video pipeline"]
        CORE --> OPEN["open models<br/>ONNX Runtime (DirectML / ROCm / CPU)"]
        CORE -. "Settings › AI processing:<br/>NVIDIA Maxine (original models)" .-> NV["openbroadcast/nvidia<br/>ctypes bindings to the public C APIs"]
    end
    NV --> RT["NVIDIA's runtimes and models<br/>(downloaded by you, outside the repo)"]
    RT --> CUDA{"GPU"}
    CUDA -- "NVIDIA GPU" --> DRV["NVIDIA driver"]
    CUDA -- "AMD GPU" --> ZL["ZLUDA + compat/zluda-patches"]
    ZL -- "modules without PTX" --> SL["SASS translator<br/>NvidiaTranslator (pinned)"]
    SL -- "PTX" --> ZL
    ZL --> HIP["AMD HIP runtime → Radeon"]
    CORE --> OUT["virtual microphone, speaker<br/>and camera"]
```

Every effect card on the Live page says which engine processed its output: *Engine: NVIDIA Maxine,
original model (…)*, *Engine: OpenBroadcast (…)*, or, when NVIDIA's engine was chosen but cannot
run that effect, OpenBroadcast's engine with the reason in the warning colour. An open model's
output is never labelled NVIDIA's. The same information is in the status API (`engines`).

<p align="center"><img src="docs/screenshots/engine-fallback.png" width="600"
alt="Noise removal card: NVIDIA's engine was chosen but no runtime folder is set, so OpenBroadcast's DeepFilterNet3 runs and the card says why"></p>

## Feature parity

| Broadcast feature | OpenBroadcast (open models) | NVIDIA's original model | in the app's NVIDIA engine | offline evidence for the NVIDIA path | on AMD hardware |
|---|---|---|---|---|---|
| Microphone noise removal | DeepFilterNet3 | AFX `denoiser_48k` | yes | mock run processes a whole file; 50/50 modules and 37/37 translated kernels compile for gfx1201 | not tested |
| Speaker noise removal | DeepFilterNet3 | AFX `denoiser_48k` | yes | as above | not tested |
| Room echo removal | WPE + late-reverb suppression (DSP) | AFX `dereverb_48k` | yes | 48/48 modules, 38/38 kernels | not tested |
| Noise and echo removal together | both of the above | AFX `dereverb_denoiser_48k` | no (the app runs the two separately) | 44/44, 31/31, in the hardware test only | not tested |
| Studio voice | DeepFilterNet3 + DSP + voicing | none public | - | - | - |
| Background blur | RVM / MODNet matte + blur | VFX GreenScreen + BackgroundBlur | yes | runs under the mock driver; every module compiles | not tested |
| Background removal / replacement | RVM / MODNet matte + compositing | GreenScreen + NvCVImage compositing | yes | runs; compositing checked against a CPU reference | not tested |
| Auto frame | YuNet face detection + framing | AR FaceBoxDetection (framing stays OpenBroadcast's) | yes | 25/25 modules, 2/2 kernels | not tested |
| Eye contact | MediaPipe mesh, iris re-rendering | AR GazeRedirection | yes | 110/110 modules, 43/43 kernels | not tested |
| Video noise removal | temporal + spatial filter | VFX Denoising | yes | runs; every module compiles | not tested |
| Video super resolution | Real-ESRGAN x4v3 + Lanczos/CAS | VFX SuperRes / Upscale | no (hardware test only) | runs; every module compiles | not tested |
| Virtual key light | face-aware relighting | none public | - | - | - |
| Vignette | shader with face tracking | part of the Broadcast app, not a public runtime | - | - | - |
| Frame generation | DIS optical flow | NGX, not public | - | - | - |

"Offline evidence" is from NVIDIA's public runtimes running under this project's mock CUDA driver
(no GPU) and ZLUDA's offline compiler. It shows the code paths load and compile, not that they
compute the right results on AMD. Details and every number's source:
[docs/nvidia-runtime-parity.md](docs/nvidia-runtime-parity.md). The open-model features compared
with Broadcast 2.3: [docs/FEATURE_PARITY.md](docs/FEATURE_PARITY.md). No claim of 1:1 parity is made
for any feature until the hardware test has been run.

## Install the app (Windows)

1. Download `OpenBroadcast-Setup-<version>.exe` (or the portable zip) from
   [Releases](https://github.com/thetrueartist/OpenBroadcast/releases). The models are bundled.
   Installing for yourself needs no administrator rights. The **Camera (OpenBroadcast)** virtual camera
   comes only with an install for all users (in Program Files), because Windows loads it into every
   program that uses a camera; it is offered by the installer and can be added later from
   Settings › Virtual devices.
2. Virtual microphone: install [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) (free).
   OpenBroadcast sends your processed mic into `CABLE Input`; in Discord, Zoom, Teams or OBS choose
   `CABLE Output` as the microphone.
3. Speaker effects (optional): install a second cable (VB-Audio Cable A+B, Hi-Fi Cable or
   VoiceMeeter) and set your chat app's output to it. OpenBroadcast cleans it up and plays it on
   your headset.
4. Settings › AI processing: pick the discrete Radeon as the GPU if you also have integrated
   graphics.

## Test NVIDIA's original models on an AMD GPU (experimental)

NVIDIA's runtimes are NVIDIA's software under NVIDIA's licence, which limits their use to NVIDIA
GPUs; running them on another GPU is your decision. The hardware test downloads them from NVIDIA's
public pages into a folder outside this repository and sends nothing anywhere.

You need, on Windows with the AMD driver installed:

* Python 3.12 (3.11 to 3.14 work), Git and 7-Zip:

  ```bash
  winget install -e --id Python.Python.3.12
  ```

  ```bash
  winget install -e --id Git.Git
  ```

  ```bash
  winget install -e --id 7zip.7zip
  ```

* a HIP SDK that supports your GPU, with `HIP_PATH` set to it (ZLUDA loads HIP at run time; for
  RX 9000 / gfx1201, ZLUDA's documentation recommends a recent `therock-dist-windows-gfx120X` build).

Then, in a new terminal:

```bash
git clone https://github.com/thetrueartist/OpenBroadcast
```

```bash
cd OpenBroadcast
```

```bash
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_windows.ps1 -Photo C:\path\to\a\photo-of-you.jpg
```

The last command checks the prerequisites (and says how to fix any that are missing), installs the
Python packages into a `.venv` folder inside the clone (nothing system-wide, no administrator
rights), and runs the whole hardware test, `compat\amd_validation.py --dir C:\maxine`. It takes the patched ZLUDA built by CI from this
project's newest release (checked by SHA-256 and against your checkout's patch hashes), or builds it
if there is none (then Rust, CMake, Git LFS and the Visual Studio C++ tools are needed). It then
tests, separately:

1. **the translator alone**: 90 kernels written for this project and 4 rewritten variants, on the
   GPU, against expected outputs;
2. **NVIDIA's runtimes**: the audio effects on public test clips (quality against a clean
   reference, real-time margin), and every Video Effects and AR configuration on your photo;
3. **the app driving them**: OpenBroadcast's bindings on the same inputs, compared with NVIDIA's
   own harness output, and the effects stacked as Broadcast stacks them.

GPU memory and engine load are sampled during each part. It writes `C:\maxine\report.md` and
`C:\maxine\amd_validation.zip` to send back: reports, logs and the processed public audio clips, with
your user name and home folder redacted, and no binaries, models or images. It is resumable: run the
same command again and finished parts are skipped; `-Rerun a`, `-Rerun b` or `-Rerun c` repeats a
part, and adding `--video-only <name>` repeats single video configurations. `-Simulate` rehearses it
without a GPU (CI does this on a fresh Windows machine for every commit). More options and what to
do if it fails:
[docs/translator.md](docs/translator.md).

To use the app on NVIDIA's models afterwards:

```bash
.venv\Scripts\python compat\run_app_with_zluda.py --dir C:\maxine
```

and choose *NVIDIA Maxine (original models)* as the audio and video engine in Settings › AI
processing. The effect cards then show which engine runs each effect.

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

Models download on first use and are checked against SHA-256 hashes; `python -m openbroadcast
--download-models` fetches them up front.

### Linux

* Microphone and speaker devices are created through PipeWire/PulseAudio (`pactl`):
  `Microphone-(OpenBroadcast)` and `Speakers-(OpenBroadcast)`.
* Virtual camera: `sudo modprobe v4l2loopback devices=1 card_label="Camera (OpenBroadcast)" exclusive_caps=1`
* AMD GPU acceleration: install the ROCm build of ONNX Runtime (`onnxruntime-rocm` or
  `onnxruntime-migraphx`, matching your ROCm version).
* The NVIDIA engine and the hardware test are Windows-only (ZLUDA's launcher).

## Screenshots

| Microphone | Files | Settings |
|---|---|---|
| <img src="docs/screenshots/live-microphone.png" alt="Microphone tab with noise removal on, live level meters and the engine line"> | <img src="docs/screenshots/files.png" alt="Files page with two jobs in the queue"> | <img src="docs/screenshots/settings.png" alt="Settings: general and AI processing, with the audio and video engine choices"> |

Taken from the real app on Linux with CPU inference by `scripts/screenshots.py`. The camera is a
test video made from NASA's public-domain astronaut portrait (scikit-image sample data) and the
microphone hears a VCTK speech sample; both go through the normal pipeline.

## Features

| | |
|---|---|
| **Microphone** | Noise removal (DeepFilterNet3), room echo removal (WPE + late-reverb suppression), studio voice with Default / Bright / Full / Warm profiles, level meters, "Test your microphone" |
| **Speakers** | Noise removal and room echo removal on what you hear, "Test your speakers" |
| **Camera** | Background blur / replace (image or video) / remove, virtual key light, vignette with face tracking, video noise removal, super resolution up to 4K, frame generation 2×/4×, eye contact, auto frame |
| **Files** | Batch processing of `.mp4 .mov .mkv .m4a .mp3 .wav` and more with any mix of effects, with OpenBroadcast's models; queue pause, resume, cancel, retry |
| **AI agents** | MCP server (`http://127.0.0.1:18100/gateway`) with Broadcast 2.3's tools, a stdio bridge and an agent skill |
| **App** | Global hotkeys, tray, launch on startup, dark/light theme, GPU picker, snapshot, flip preview, camera properties, first-run walkthrough; English, German, Spanish, French |

## Command line

| command | |
|---|---|
| `openbroadcast --minimized` / `--launch-hidden` | start in the tray |
| `openbroadcast --headless` | effects without a window (plus the MCP gateway, if enabled) |
| `openbroadcast --process in.mp4 --effects background_blur,noise_removal --out DIR` | batch-process files |
| `openbroadcast --mcp-stdio` | stdio ↔ HTTP MCP bridge |
| `openbroadcast --selftest` | GPU providers, devices, model status and the NVIDIA engine's modules |

`OPENBROADCAST_EP=dml|migraphx|rocm|cpu` forces the execution provider, `OPENBROADCAST_GPU=<n>`
picks the adapter, `OPENBROADCAST_FAKE_CAMERA=<video file>` adds a looping test video as a camera,
and `OPENBROADCAST_NVIDIA_AFX|VFX|AR=<folder>` point the NVIDIA engine at runtime folders.

## AI agent control (MCP)

Off by default. Turn on **Settings › Enable agent gateway** to let MCP clients on this computer
drive the app:

```json
{ "mcpServers": { "openbroadcast": { "type": "http", "url": "http://127.0.0.1:18100/gateway" } } }
```

Tools: `get_broadcast_state`, `set_effects`, `describe_effects`, `list_devices`, `set_active_device`,
`set_camera_resolution`, `submit_file_processing`, `get_file_processing_jobs`,
`wait_for_processing_update`, `control_file_processing_jobs`, `get_effect_status`, `toggle_effect`.
See [skills/openbroadcast/SKILL.md](skills/openbroadcast/SKILL.md).

## How the open-model effects work

| Effect | Technique |
|---|---|
| Noise removal | DeepFilterNet3 (48 kHz) as streaming graphs with explicit GRU state, NumPy port of libDF's ERB/complex features and order-5 deep filtering |
| Room echo removal | Recursive-least-squares WPE (8 taps, 2-frame delay) + Habets late-reverb model with blind RT60 estimation |
| Studio voice | Denoise + dereverb + leveller + per-profile voicing EQ, de-esser, compressor, exciter, limiter |
| Backgrounds | Robust Video Matting (recurrent) or MODNet + guided-filter edge refinement |
| Eye contact | MediaPipe 478-point mesh with iris; iris re-rendering, sclera refill, lid lift, look-away and blink fade-out |
| Key light | Pseudo-normals from a face ellipsoid and the matte, Kelvin key/fill or spherical-harmonic HDRI lighting |
| Super resolution | Real-ESRGAN general-x4v3 in tiles, blended with Lanczos + CAS-style sharpening |
| Frame generation | Bidirectional DIS optical flow with occlusion weighting, paced output |

## Research: NVIDIA's runtimes on AMD

`compat/` holds the interoperability work behind the NVIDIA engine. Method, sources and legal
considerations: [docs/compat-research.md](docs/compat-research.md).

* **ZLUDA patches** (`compat/zluda-patches`, against ZLUDA `eb89ae3`): PTX forms ZLUDA did not parse
  (`mma` shapes, `ldmatrix` variants, `tld4`, `%clock64`, …), the CUDA driver and cuBLASLt
  functions NVIDIA's runtimes call, private driver tables and NVAPI queries they make, and the
  load-time hook that sends modules without PTX through the translator. CI builds ZLUDA with them on
  Windows (`.github/workflows/zluda-windows.yml`).
* **SASS translator** (NvidiaTranslator, pinned): 60 kernels written for this project give bit-identical
  results to NVIDIA's own PTX for the same source when both run in the project's PTX interpreter
  (and match NumPy models); about 23,000 fuzzed kernels; 87 Ampere opcodes validated, the rest listed
  with reasons ([translator](docs/translator.md)); every kernel the corpus exports compiles to
  gfx1201 code objects. Untranslatable instructions are refused by name, never guessed. It is being
  prepared as a standalone project ([plan](docs/translator-extraction.md)).
* **Mock CUDA driver** (`compat/mockcuda`): runs NVIDIA's runtimes without a GPU, under Wine, to
  observe what they load and call; the source of the module and kernel counts above.

### Limitations

* Nothing on the NVIDIA path has run on an AMD GPU; the first hardware run may fail in ZLUDA,
  the HIP runtime or the translator. The hardware test is built to say which.
* Approximate math (`MUFU`, `.approx`) is expected to differ in the last bits between vendors;
  numerical equivalence with NVIDIA's own output needs a reference run on an NVIDIA GPU
  (`compat\video_matrix.py --native`, then `--video-reference` in the hardware test).
* Studio Voice, virtual key light, vignette and frame generation have no public NVIDIA runtime and
  always use OpenBroadcast's models. Video super resolution's NVIDIA model is not connected to the
  app yet. Files are always processed with OpenBroadcast's models.
* The original Broadcast application itself cannot run on AMD (its installer requires an NVIDIA GPU,
  and its models arrive through the NVIDIA driver's NGX service); this project does not try.

## Development

```bash
python -m pytest -q
```

| workflow | what it does |
|---|---|
| CI | test suite on Ubuntu and Windows |
| Build Windows | PyInstaller app, Inno Setup installer and portable zip, smoke test; built for each release by the Release workflow |
| ZLUDA for Windows (patched) | ZLUDA with `compat/zluda-patches` on windows-2022; built for each release by the Release workflow |
| Maxine harness | the hardware test's C harnesses, cross-compiled with MinGW-w64; built for each release by the Release workflow |
| Release | runs the three builds above and publishes a release with all their files and `SHA256SUMS` |

Dependencies of the Windows build are locked with wheel hashes in `locks/` (regenerate with
`python scripts/lock_requirements.py`), and every other download is pinned; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

A release is made by running the **Release** workflow (Actions › Release › Run workflow) with the
version: it builds the installer, the portable zip, the patched ZLUDA and the harnesses from one
commit, checks them, and publishes `vX.Y.Z` with `docs/release-notes/X.Y.Z.md` as its description.
It is the only workflow with write access; the builds themselves run with a read-only token.
[CHANGELOG.md](CHANGELOG.md) lists the changes.

## Security

The code was reviewed independently for malicious or unsafe behaviour (findings and fixes in
[CHANGELOG.md](CHANGELOG.md)). The app contacts the network only to download its models, each
checked against a pinned SHA-256; it sends nothing. The agent gateway is off until you turn it on;
it then listens on `127.0.0.1` only and refuses web pages and network paths, but any program
running as you can use it, as with Broadcast's own. Every download the build and
the hardware test make is pinned ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Licences and disclaimer

OpenBroadcast's code is MIT ([LICENSE](LICENSE)). The models, the bundled libraries (including GPL
and LGPL ones in the Windows build) and the ZLUDA patches keep their own licences:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

OpenBroadcast is an independent project, not affiliated with or endorsed by NVIDIA or AMD, and
contains none of NVIDIA's code, models or kernels. "NVIDIA Broadcast" and "Maxine" are named only to
describe compatibility.
