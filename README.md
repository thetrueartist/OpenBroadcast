<p align="center"><img src="installer/logo.png" width="96" alt=""></p>

<h1 align="center">OpenBroadcast</h1>
<p align="center"><b>NVIDIA Broadcast's original effects on AMD Radeon GPUs, in one desktop app</b><br>
Noise and echo removal · Virtual backgrounds · Eye contact · Auto frame · Video denoise · Super
resolution · Studio voice · Virtual key light · Frame generation · Files · AI agent (MCP) control</p>

---

OpenBroadcast's purpose is to run **NVIDIA's own** Audio Effects, Video Effects and AR models (the
ones NVIDIA Broadcast uses) on AMD hardware, through one installable application, wherever that is
technically and legally permissible. Open models are the alternative and the fallback; they are not
counted as NVIDIA's.

> **Status: experimental.** Hardware tests on an AMD GPU (RX 9070 XT) have run **NVIDIA's own room
> echo removal model**, with a result consistent with dereverberation (about 17.5 dB less
> reverberation in pauses than its input), and NVIDIA's green screen matte; 88 of the translator's 94
> test kernels gave exactly the expected results. Neither model has yet been compared with its
> output on an NVIDIA GPU. NVIDIA's noise removal, video denoising and face detection did not load
> there: their kernels ask for more shared memory in a block (72 to 82 KiB) than an AMD GPU has
> (64 KiB). 1.1.10 runs such kernels with that memory elsewhere; that has been checked without a GPU
> only, and the in-app hardware test is how it gets validated.

> **Licensing.** NVIDIA licenses its runtimes to run on systems with NVIDIA GPUs only, and allows them
> to be redistributed inside an application only within that scope; translating NVIDIA's GPU code for
> another platform is also restricted by NVIDIA's licences. The installer and this repository contain
> none of NVIDIA's files. Video Effects and AR are downloaded from NVIDIA; Audio Effects comes from
> OpenBroadcast's own release of NVIDIA's public runtime, unmodified, with NVIDIA's licence and
> notices. The setup shows you NVIDIA's licence and sets a runtime up only once you accept it.
> Running NVIDIA's runtimes on an AMD GPU is outside that licence; whether you may do so depends on
> your circumstances and local law. Details, including exactly what the setup cannot automate and
> why: [docs/licensing.md](docs/licensing.md). On an NVIDIA GPU none of this applies.

| | what it is |
|---|---|
| **The app** | Effects, Live/Files/Settings pages, virtual camera, microphone and speakers, MCP gateway. Runs each effect on NVIDIA's model or an open model, as you choose, and every effect says which ran it |
| **Compatibility layer** (bundled) | Patched [ZLUDA](https://github.com/vosen/ZLUDA) (CUDA on AMD GPUs) and the SASS translator executable, which ZLUDA calls for NVIDIA GPU code that ships without PTX |
| **NVIDIA worker** | A separate process that hosts NVIDIA's runtimes (under ZLUDA on AMD), so a crash or hang there never takes the app down |
| **SASS translator** | NvidiaTranslator, a separate general-purpose GPU binary translator (private repository), consumed here as its CI's executable at a commit that passed its validation gates (`translator/`) ([docs/translator.md](docs/translator.md)) |

<p align="center"><img src="docs/screenshots/live-camera.png" width="900"
alt="Live page with background blur on the camera; the effect card names the engine that ran it"></p>

## Architecture

```mermaid
flowchart LR
    subgraph app["OpenBroadcast (installed)"]
        UI["Qt UI, setup, hardware test<br/>MCP gateway, Files queue"] --> CORE["engine: modes, effect state,<br/>audio routes, video pipeline"]
        CORE --> OPEN["open models<br/>ONNX Runtime (DirectML / ROCm / CPU)"]
        CORE -- "shared memory + local pipe" --> W["NVIDIA worker process"]
    end
    W --> RT["NVIDIA's runtimes and models<br/>(not in the installer; see Licensing)"]
    RT --> GPU{"GPU"}
    GPU -- "NVIDIA GPU" --> DRV["NVIDIA driver"]
    GPU -- "AMD GPU" --> ZL["bundled ZLUDA<br/>(patched)"]
    ZL -- "modules without PTX" --> SL["bundled translator<br/>(cached translations)"]
    SL -- "PTX" --> ZL
    ZL --> HIP["AMD HIP runtime<br/>(downloaded by setup) → Radeon"]
    CORE --> OUT["virtual microphone, speaker<br/>and camera"]
```

* **Modes** (setup and Settings › Effects engine): *NVIDIA preferred* runs NVIDIA's model for every
  effect NVIDIA provides and open models for the rest, saying so per effect; *NVIDIA only* never runs
  an open model and shows any failure with its reason; *Open models only*. The app never changes the
  mode by itself.
* **Worker transport**: JSON control over an authenticated local pipe; audio blocks and video frames
  through shared memory (about 0.12 ms per 10 ms audio block, 2.8 ms per 1080p frame, measured on
  Linux with a stand-in). Consecutive NVIDIA video effects run as one GPU pass: one upload, one
  download and one worker call per frame.
* **Translator cache**: translated modules are kept per user, keyed by the module, the translator's
  version and source, nvdisasm's hash and the target, and checksummed on every read.
* Every effect card says which engine processed it: *NVIDIA Maxine, original model (...)*,
  *OpenBroadcast (...)* with the reason NVIDIA's did not run, or, in NVIDIA only mode, *Not running*
  with the reason. An open model's output is never labelled NVIDIA's.

## Feature parity

| Broadcast feature | NVIDIA's original model | in the app | open model (alternative) | on AMD hardware |
|---|---|---|---|---|
| Microphone / speaker noise removal | AFX `denoiser_48k` | yes | DeepFilterNet3 | did not load (RX 9070 XT, 1.1.8): shared memory; 1.1.10 untested |
| Room echo removal | AFX `dereverb_48k` | yes | WPE + late-reverb suppression | ran on RX 9070 XT, output consistent with dereverberation |
| Noise and echo removal together | AFX `dereverb_denoiser_48k` | yes, one combined pass | both of the above | crashed at a kernel launch (RX 9070 XT, 1.1.8): shared memory; 1.1.10 untested |
| Background blur | VFX GreenScreen + BackgroundBlur | yes | RVM (optional) / MODNet + blur | GreenScreen's matte ran on RX 9070 XT; blur not yet tested |
| Background removal / replacement | GreenScreen + NvCVImage compositing | yes | MODNet matte + compositing | GreenScreen's matte ran on RX 9070 XT; compositing not yet tested |
| Video noise removal | VFX Denoising | yes | temporal + spatial filter | did not run (RX 9070 XT, 1.1.8): shared memory; 1.1.10 untested |
| Video super resolution | VFX SuperRes (x1.33-x4) | yes | Real-ESRGAN + Lanczos/CAS | not yet tested |
| Auto frame | AR FaceBoxDetection (framing is OpenBroadcast's) | yes | YuNet + framing | did not run (RX 9070 XT, 1.1.8): shared memory; 1.1.10 untested |
| Eye contact | AR GazeRedirection | yes | MediaPipe mesh + iris rendering | not yet tested |
| Studio voice | no public model | open model only | DeepFilterNet3 + DSP | - |
| Virtual key light, vignette, frame generation | no public runtime | open model only | yes | - |

The offline evidence (NVIDIA's runtimes under a mock CUDA driver, every GPU module compiled for
gfx1201) is in [docs/nvidia-runtime-parity.md](docs/nvidia-runtime-parity.md). It shows the code paths
load and compile, not that they compute the right results on AMD.

## Install and set up (Windows)

1. Install `OpenBroadcast-Setup-<version>.exe` from
   [Releases](https://github.com/thetrueartist/OpenBroadcast/releases). No developer tools, Python,
   Git or terminal are needed. Installing for yourself needs no administrator rights; the
   **Camera (OpenBroadcast)** virtual camera comes with an install for all users.
2. Start OpenBroadcast. The setup opens once (and once more after an update from an older version,
   if NVIDIA's Video Effects or AR runtime is not set up yet):
   * **This computer**: your GPU and driver, and what is already installed.
   * **Engine mode**: NVIDIA preferred (recommended), NVIDIA only, or open models. The page says
     what the next one will download and what NVIDIA's licence says, before anything is downloaded.
   * **Components**: finds NVIDIA's runtimes on the computer, checks every file against NVIDIA's
     pinned builds, then sets up the rest by itself, with nothing to press:
     * NVIDIA's Video Effects and AR packages are downloaded from NVIDIA and checked. The setup
       shows you NVIDIA's licence (the text NVIDIA's installer shows); once you accept, it unpacks
       only the runtime files into OpenBroadcast's own folder, checks every file and deletes the
       packages. No installer runs and nothing asks for administrator rights.
     * Meanwhile, on an AMD GPU, nvdisasm (50 MB from NVIDIA) and, if missing, AMD's HIP runtime
       (3.2 GB from AMD) download, are checked by SHA-256 and unpacked.
     * Audio Effects, on any GPU, comes from OpenBroadcast's own release: NVIDIA's public 1.6.1.2
       runtime, every file unmodified and checked against NVIDIA's build, packaged with NVIDIA's
       licence (1.1 GB). No NVIDIA account, no key, no installer and no admin. NVIDIA's licence is
       shown before anything is unpacked.
     * If that package cannot be downloaded, the setup says why and asks what to do instead: NVIDIA's
       NGC catalog with your own NGC API key, NVIDIA's installer on an NVIDIA RTX GPU, or leave Audio
       Effects out. It never switches by itself.

     **Stop** pauses; downloads resume where they stopped. A runtime already on the computer (or on a
     USB drive) is also found and checked; [docs/nvidia-runtimes.md](docs/nvidia-runtimes.md) has the
     details.
   * **Check**: starts the NVIDIA worker and loads NVIDIA's models. The first start on an AMD GPU
     translates and compiles NVIDIA's GPU code (minutes); later starts use the cache.
3. Turn on an effect on the Live page; its card says which engine runs it.
4. Virtual microphone: install [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) and choose
   `CABLE Output` as the microphone in your chat app.

## Hardware test (in the app)

Settings › Effects engine › **Test on this GPU** runs, in stages that resume if interrupted:

1. the GPU and the CUDA driver as NVIDIA's runtimes see it (through ZLUDA on AMD);
2. the translator's 94 test kernels, translated and run on the GPU against expected outputs;
3. each installed NVIDIA model through the worker: audio scored against a clean reference (SI-SDR),
   video and AR checked for well-formed output, with per-call latency;
4. the app's own pipelines in NVIDIA only mode: the combined noise+echo model in real time, and video
   denoise + background blur as one GPU pass, with the engine each effect reports;

with GPU load and memory sampled throughout. It writes `report.md`; **Export for sharing** makes a
zip without pictures, audio or binaries and with your home folder, user and computer names removed.

The developer version of the hardware test (from a checkout, with NVIDIA's reference harnesses) is
described in [docs/compat-research.md](docs/compat-research.md) section 7.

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
| <img src="docs/screenshots/live-microphone.png" alt="Microphone tab with noise removal on, live level meters and the engine line"> | <img src="docs/screenshots/files.png" alt="Files page with two jobs in the queue"> | <img src="docs/screenshots/settings.png" alt="Settings: general and AI processing"> |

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
and `OPENBROADCAST_NVIDIA_AFX|VFX|AR=<folder>` point the NVIDIA engine at runtime folders (the
setup normally sets these).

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
  functions NVIDIA's runtimes call, private driver tables and NVAPI queries they make, the
  load-time hook that sends modules without PTX through the translator, and launching kernels that
  ask for more shared memory than an AMD GPU has with that memory in global memory. CI builds ZLUDA with them on
  Windows (`.github/workflows/zluda-windows.yml`).
* **SASS translator** (NvidiaTranslator, pinned): 60 kernels written for this project give bit-identical
  results to NVIDIA's own PTX for the same source when both run in the project's PTX interpreter
  (and match NumPy models); about 23,000 fuzzed kernels; 87 Ampere opcodes validated, the rest listed
  with reasons ([translator](docs/translator.md)); every kernel the corpus exports compiles to
  gfx1201 code objects. Untranslatable instructions are refused by name, never guessed. It is a
  standalone project now, consumed here at a pinned, gate-checked revision.
* **Mock CUDA driver** (`compat/mockcuda`): runs NVIDIA's runtimes without a GPU, under Wine, to
  observe what they load and call; the source of the module and kernel counts above.

### Limitations

* Nothing on the NVIDIA path has run on an AMD GPU; the first hardware run may fail in ZLUDA,
  the HIP runtime or the translator. The hardware test is built to say which.
* Approximate math (`MUFU`, `.approx`) is expected to differ in the last bits between vendors;
  numerical equivalence with NVIDIA's own output needs a reference run on an NVIDIA GPU
  (`compat\video_matrix.py --native`, then `--video-reference` in the hardware test).
* Studio Voice, virtual key light, vignette and frame generation have no public NVIDIA runtime and
  always use OpenBroadcast's models (in NVIDIA only mode they do not run). Files are always processed
  with OpenBroadcast's models, and the Files page says so.
* The translator needs NVIDIA's nvdisasm, which may not be redistributed; the setup downloads it from
  NVIDIA. Without it, NVIDIA modules that carry only machine code cannot be translated.
* NVIDIA's Audio Effects installer refuses non-RTX GPUs, so on an AMD GPU the setup can use only a
  copy that is already on the computer.
* The original Broadcast application itself cannot run on AMD (its installer requires an NVIDIA GPU,
  and its models arrive through the NVIDIA driver's NGX service); this project does not try.

## Development

```bash
python -m pytest -q
```

| workflow | what it does |
|---|---|
| CI | test suite on Ubuntu and Windows |
| Build Windows | builds the patched ZLUDA (cached), takes the pinned translator build from `translator/` (checked against `PIN.json`), builds the PyInstaller app with both bundled, the Inno Setup installer and portable zip; the smoke test checks the bundle and runs the translator; the installer test installs, upgrades from 1.0.0 and uninstalls on a clean runner; built for each release by the Release workflow |
| ZLUDA for Windows (patched) | ZLUDA with `compat/zluda-patches` on windows-2022; built for each release by the Release workflow |
| Maxine harness | the hardware test's C harnesses, cross-compiled with MinGW-w64; built for each release by the Release workflow |
| Release | runs the three builds above and publishes a release with all their files and `SHA256SUMS` |

Dependencies of the Windows build are locked with wheel hashes in `locks/` (regenerate with
`python scripts/lock_requirements.py`), and every other download is pinned; the translator is
re-pinned only with `scripts/pin_translator.py` and a passing gate run; see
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
