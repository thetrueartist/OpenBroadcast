# Feature parity with NVIDIA Broadcast 2.3.0

Reference: the 2.3.0 installer (`NVIDIA_Broadcast_v2.3.0.71988672.exe`). Its Electron UI, gateway code and
bundled agent skill were inspected to list the features, effect ids, parameters, conflict rules and agent API.
No NVIDIA code, models or assets are used: the original runs NVIDIA Maxine (TensorRT/CUDA) models that only
work on GeForce RTX hardware, so every effect here is a fresh implementation built on open models and DSP.

This is **not** parity with NVIDIA's own inference. Running NVIDIA's original runtimes and models on an AMD
GPU is a separate effort, tracked in [nvidia-runtime-parity.md](nvidia-runtime-parity.md); nothing in this
table counts towards it.

| NVIDIA Broadcast 2.3 | OpenBroadcast | Implementation |
|---|---|---|
| Microphone noise removal (strength) | `noise_removal` | DeepFilterNet3, streaming ONNX, 48 kHz, 10 ms hop; strength = attenuation limit. Spectral MMSE-LSA fallback without models |
| Room echo removal (strength) | `room_echo_removal` | Online WPE dereverberation + late-reverb suppression with blind RT60 tracking |
| Studio voice (Default / Bright / Full / Warm) | `studio_voice` | Neural denoise, dereverb, leveller, per-profile voicing EQ, de-esser, compressor, exciter, limiter |
| Speaker noise removal / room echo removal | `speaker_noise_removal`, `speaker_echo_removal` | Same engines on the virtual-speaker → headphones route; stereo image preserved (AI on mid, side follows its gain, latency-aligned) |
| Camera background blur (strength, performance/quality) | `background_blur` | RVM (quality) or MODNet (performance) matte + guided-filter edges, background-only blur (no colour bleed) |
| Background replacement (image or video) | `background_replace` | Images and looping videos, cover-fit, light wrap; 5 built-in backgrounds |
| Background removal | `background_remove` | Alpha in preview; configurable fill colour for apps without alpha |
| Virtual key light (warmth, HDRI environments) | `virtual_key_light` | Face ellipsoid + body normals, Kelvin-tinted key/fill or a custom HDRI projected to spherical harmonics, auto exposure |
| Vignette (strength, face tracking) | `vignette` | Smooth elliptical falloff, follows your face |
| Video noise removal | `video_noise_removal` | Motion-adaptive temporal recursion + guided/bilateral filtering |
| RTX Video Super Resolution (output size, mode) | `video_super_resolution` | Quality: Real-ESRGAN detail (tiled, GPU) blended with Lanczos + FidelityFX-CAS-style sharpening, +0.6 dB PSNR over CAS alone; drops to Performance automatically if the GPU can't keep up. Performance: cubic + unsharp. Same output-size rules |
| RTX Video Frame Generation (2×/4×, 3 models) | `video_frame_generation` | Bidirectional DIS optical flow with occlusion weighting; paced output; 60 fps cams run at 30 like the original |
| Eye contact (+ Natural Gaze) | `eye_contact` | 478-pt MediaPipe mesh with iris; iris re-rendering with sclera refill, mirrored iris reconstruction, eyelid lift, look-away/blink fade-out |
| Auto frame (zoom) | `auto_frame` | YuNet face tracking, dead-zone smoothing, head-room framing |
| Conflicting-effect rules | Yes | blur/replace/remove exclusive; studio voice vs noise/echo removal |
| Device pickers, resolution / frame-rate picker | Yes | WASAPI / PulseAudio devices, DirectShow / V4L2 cameras |
| Self-loop protection | Yes | Switches away from the virtual device and notifies, like the original |
| Mic test (record, A/B, save samples) | Yes | Records raw + processed simultaneously, latency-aligned A/B playback, saves both WAVs |
| Speaker test samples | Yes | Typing / Air conditioning / Echo / Fan & Echo / Typing & Echo (procedurally generated) |
| Flip preview, camera properties, snapshot | Yes | Snapshot saved to Pictures\OpenBroadcast |
| Files page (batch processing .mp4/.m4a/.mp3/.wav) | Yes | Queue with pause/resume/cancel/retry, skipped-effect reporting, output folder, bitrate |
| Keyboard shortcuts (toggle camera/mic/speaker effects) | Yes | Global on Windows (RegisterHotKey), in-app elsewhere; same validation rules |
| Launch on startup, close to tray, theme, walkthrough, logs | Yes | |
| AI agent MCP server (new in 2.3) | Yes | Same 10 tools + Stream Deck toggles, same schemas/errors, Streamable HTTP on 127.0.0.1:18100-18109 `/gateway`, base64 `gateway.json`, stdio bridge |
| Virtual camera "Camera (NVIDIA Broadcast)" | "Camera (OpenBroadcast)" | Bundled Unity Capture (MIT) DirectShow filter registered under our name by the installer; OBS Virtual Camera as fallback; v4l2loopback on Linux |
| Virtual mic "Microphone (NVIDIA Broadcast)" | Partial: needs VB-Audio Cable on Windows | NVIDIA ships a signed kernel audio driver; we route into VB-Cable (rename its endpoint to match). Linux devices are created automatically |
| Virtual speaker "Speakers (NVIDIA Broadcast)" | Partial: needs a second virtual cable on Windows | VB-Cable A+B / Hi-Fi Cable / VoiceMeeter |
| 20+ UI languages | Partial | English, German, Spanish and French. Translations live in `openbroadcast/locales/`; the language picker is in Settings |
| Speaker test samples are studio recordings | Partial: synthesised | Generated procedurally (no bundled recordings) |
| Telemetry | Not included | |
