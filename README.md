<p align="center"><img src="installer/logo.png" width="96" alt=""></p>

<h1 align="center">OpenBroadcast</h1>
<p align="center"><b>NVIDIA Broadcast-style AI effects for AMD Radeon GPUs</b><br>
Noise removal · Room echo removal · Studio voice · Virtual backgrounds · Eye contact · Auto frame ·
Virtual key light · Vignette · Video denoise · Super resolution · Frame generation · Files · AI agent (MCP) control</p>

---

NVIDIA Broadcast only runs on GeForce RTX cards: its effects are NVIDIA Maxine models compiled for TensorRT/CUDA,
and they can't be translated to run on another GPU vendor. **OpenBroadcast is a from-scratch recreation of the
whole Broadcast 2.3 feature set** built on open models and ONNX Runtime, so it runs on:

* **Windows**: any DirectX 12 GPU through **DirectML**. That's Radeon RX 5000/6000/7000/9000, Radeon iGPUs,
  and Intel/NVIDIA too.
* **Linux**: AMD **ROCm / MIGraphX** when `onnxruntime-rocm`/`onnxruntime-migraphx` is installed. CPU otherwise.
* **Any machine**: CPU fallback for every effect.

The effect IDs, parameters, conflict rules, Files page and **MCP agent API** all mirror Broadcast 2.3, so
automations written for NVIDIA's gateway work here too. See [docs/FEATURE_PARITY.md](docs/FEATURE_PARITY.md)
for the full feature-by-feature table.

## Features

| | |
|---|---|
| 🎙️ **Microphone** | Noise removal (DeepFilterNet3), Room echo removal (WPE + late-reverb suppression), Studio voice with Default / Bright / Full / Warm mic profiles, live level meters, **Test your microphone** (record, A/B with/without effects, save samples) |
| 🔊 **Speakers** | Noise removal and room echo removal on what you hear, **Test your speakers** sample scenes |
| 📷 **Camera** | Background blur / replace (image or video) / remove, Virtual key light (warm↔cool or your own HDRI), Vignette with face tracking, Video noise removal, Super resolution up to 4K, Frame generation 2×/4×, Eye contact with Natural gaze, Auto frame |
| 🗂️ **Files** | Drag-and-drop batch processing of `.mp4 .mov .mkv .m4a .mp3 .wav` with any mix of effects, queue pause/resume/cancel/retry |
| 🤖 **AI agents** | Built-in MCP server (`http://127.0.0.1:18100/gateway`) with the same tools as Broadcast 2.3, plus a stdio bridge and an agent skill |
| ⚙️ **App** | Global hotkeys, tray, launch on startup, dark/light theme, GPU/adapter picker, snapshot, flip preview, camera properties, first-run walkthrough |

## Install (Windows)

1. Download **OpenBroadcast-Setup-x.y.z.exe** (or the portable zip) from
   [Releases](https://github.com/thetrueartist/RTX-Broadcast-To-AMD/releases), or from the latest
   **Build Windows** run under *Actions › Artifacts*. The AI models are already bundled.
2. **Virtual microphone**: install [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) (free).
   OpenBroadcast sends your processed mic into `CABLE Input`. In Discord/Zoom/Teams/OBS, choose
   **`CABLE Output`** as your microphone.
3. **Virtual camera**: install [OBS Studio](https://obsproject.com/) once (OpenBroadcast uses its virtual camera
   driver), then pick **`OBS Virtual Camera`** in your apps. Unity Capture also works.
4. **Speaker effects (optional)**: install a second cable (VB-Audio Cable A+B, Hi-Fi Cable or VoiceMeeter).
   Set your chat app's output to that cable. OpenBroadcast cleans it up and plays it on your headset.

> Tip: to make the device names match the original app, open *Sound settings › More sound settings*,
> right-click **CABLE Output** (Recording tab) › Properties and rename it to `Microphone (OpenBroadcast)`.
> Apps will then list that name.
>
> Tip: Settings › AI processing lets you choose the GPU. On laptops with both a Radeon iGPU and a dGPU,
> pick the discrete card.

## Run from source

```bash
git clone https://github.com/thetrueartist/RTX-Broadcast-To-AMD
```

```bash
cd RTX-Broadcast-To-AMD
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

## Running NVIDIA's own pipeline on AMD

A separate line of work looks at whether NVIDIA's original Broadcast binaries and models can run on an AMD GPU
through translation layers and shims, with users supplying their own install. Findings so far, the specific
blockers and the next steps are in [docs/compat-research.md](docs/compat-research.md).
`compat/inspect_install.py` produces a read-only inventory of a local Broadcast install for that research.

## Development

```bash
python -m pytest -q
```

CI runs the test suite on Ubuntu and Windows. **Build Windows** produces the installer and portable zip
(PyInstaller + Inno Setup) with the models bundled, and tags publish a GitHub release.

## Disclaimer

OpenBroadcast is an independent project. It is not affiliated with, endorsed by or derived from the code of
NVIDIA or AMD. "NVIDIA Broadcast" is referenced only to describe feature compatibility. Model licences are
listed in [LICENSE](LICENSE). The optional Robust Video Matting model is GPL-3.0 and is downloaded only for
the background *quality* mode.
