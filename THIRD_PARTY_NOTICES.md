# Third-party notices

OpenBroadcast's own code is under the MIT License ([LICENSE](LICENSE)). This file lists what the
repository and the Windows build contain or download that is not this project's work. It is a
description, not legal advice. Versions are those the build resolves from `requirements.txt`. The
Windows build contains this file, [LICENSE](LICENSE), and each package's own licence files in its
metadata folder (`_internal\<package>-<version>.dist-info`).

## In the Windows build (installer and portable zip)

| component | licence | notes |
|---|---|---|
| Python runtime | PSF License | packaged by PyInstaller (GPL-2.0-or-later with its bootloader exception, which allows any licence for the packaged program) |
| Qt for Python (PySide6, shiboken6) and Qt | LGPL-3.0 (or GPL-2.0/GPL-3.0) | used as shared libraries, unmodified; you may replace them with your own build of the same version |
| pyvirtualcam | GPL-2.0 | virtual camera output. Because of it, the Windows build as a whole is distributed under the GPL-2.0's terms; OpenBroadcast's MIT code is compatible with that, and the complete source is this repository |
| NumPy, SciPy | BSD-3-Clause (NumPy also 0BSD, MIT, Zlib, CC0 parts) | |
| OpenCV (opencv-python-headless) | Apache-2.0 | its wheel includes FFmpeg libraries under the LGPL-2.1 |
| ONNX Runtime (onnxruntime-directml) | MIT | includes Microsoft's DirectML.dll under the terms shipped with that package |
| sounddevice / PortAudio | MIT | |
| soundfile / libsndfile | BSD-3-Clause / LGPL-2.1 | |
| imageio-ffmpeg | BSD-2-Clause | ships an FFmpeg executable under the GPL; its licence is in the bundle |
| cv2-enumerate-cameras | MIT | |
| Unity Capture DirectShow filter | MIT | the "Camera (OpenBroadcast)" virtual camera; its licence is in `vcam\` |

## AI models

Listed in [LICENSE](LICENSE): DeepFilterNet3 (MIT OR Apache-2.0), MediaPipe Face Landmarker
(Apache-2.0), YuNet (MIT), MODNet (Apache-2.0), Real-ESRGAN general-x4v3 (BSD-3-Clause) and,
downloaded only for the background *quality*
mode, Robust Video Matting (GPL-3.0). Each is checked against a pinned SHA-256 when downloaded.
`training/dereverb` can train a neural room-echo model on the CSTR VCTK Corpus (CC BY 4.0: Veaux,
Yamagishi & MacDonald); no trained model is in the repository or the build, so room echo removal uses
its DSP chain.

## In the repository, outside the app

| path | licence | notes |
|---|---|---|
| `compat/testdata/vctk_clean_48k.wav` | CC BY 4.0 | VCTK excerpt, attribution in [LICENSE](LICENSE) |
| `compat/zluda-patches/*.patch` | MIT OR Apache-2.0 | changes to [ZLUDA](https://github.com/vosen/ZLUDA), offered under ZLUDA's terms |
| `compat/zluda-patches/bc/*.bc` | MIT OR Apache-2.0, and NCSA | ZLUDA's GPU library rebuilt with the patches; links AMD's ROCm Device Libraries (University of Illinois/NCSA licence, Copyright (c) 2014-2016 Advanced Micro Devices, Inc.) |
| `compat/sasslift/` | MIT | this project's SASS-to-PTX translator; `corpus.zip` and `data/selftest_sm86.cubin` are NVIDIA compiler output of this project's own kernel sources |
| `compat/maxine_harness/*.c` | MIT | this project's harnesses; at build time they include NVIDIA's MIT-licensed Maxine SDK headers, fetched at pinned commits and not committed |

## Downloaded by the tools, never committed or redistributed

* The patched ZLUDA build (`zluda-openbroadcast-win64.zip`, built by CI from ZLUDA's source with the
  patches above) carries ZLUDA's, LLVM's (Apache-2.0 with LLVM exceptions) and AMD's device-library
  licences in its `licenses\` folder.
* NVIDIA's CUDA tools (nvdisasm, and for the translator's own tests nvrtc and ptxas), fetched by
  `compat/sasslift/toolchain.py` from NVIDIA's public redistributable archive at pinned versions with
  SHA-256 checks, under the [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/).
* NVIDIA's Audio Effects, Video Effects and AR runtimes and models, downloaded by the hardware test
  from NVIDIA's public pages into the folder you choose (or supplied by you). They are NVIDIA's
  software under NVIDIA's licence, which limits use to NVIDIA GPUs; whether to run them on another GPU
  is your decision. No NVIDIA runtime, model, kernel or extracted data is in this repository, the
  Windows build or the hardware test's results archive.
