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
| ZLUDA (patched, `compat\zluda\`) | MIT OR Apache-2.0 | built in CI from ZLUDA `eb89ae3` with `compat/zluda-patches`; statically links ZLUDA's LLVM fork (Apache-2.0 WITH LLVM-exception); its licences are in `compat\zluda\licenses\`; `_build.txt` records the commit and patch hashes |
| NvidiaTranslator executable (`compat\sasslift\`) | MIT | built in CI from the pinned revision in `vendor/nvidiatranslator`; it bundles Python (PSF), NumPy (BSD-3-Clause), lz4 (BSD-3-Clause) and zstandard (BSD-3-Clause) through PyInstaller (bootloader GPL-2.0-or-later with its exception); its own notices are in `compat\sasslift\THIRD_PARTY_NOTICES.md` |

Not in the build, by licence: NVIDIA's runtimes and models and `nvdisasm` (see
[docs/licensing.md](docs/licensing.md)); AMD's HIP runtime, which the setup downloads instead
because of its size.

## AI models

Each model is downloaded on first use (or bundled into the Windows build) and checked against the
SHA-256 pinned in `openbroadcast/core/models.py`; a file that does not match is deleted and not used.
All of them were inspected: standard ONNX operators only, no external-data references, no embedded
functions. Where a model is a third party's ONNX conversion rather than the original authors' own
upload, that is stated; those conversions have not been compared weight by weight with the authors'
originals, only checked to behave correctly in the app:

| model | licence | original authors | file served by |
|---|---|---|---|
| DeepFilterNet3 (noise removal) | MIT OR Apache-2.0 | Hendrik Schröter et al. | `tuuhin/deepfilternet3-onnx` on Hugging Face, an ONNX export (PyTorch 1.13) |
| YuNet (face detection) | MIT | OpenCV Zoo | `opencv/face_detection_yunet` on Hugging Face (OpenCV's own) |
| MediaPipe Face Landmarker | Apache-2.0 | Google | `t9749/mediapipe-face-landmarker-onnx` on Hugging Face, a tf2onnx conversion of Google's TFLite model |
| MODNet (background matte) | Apache-2.0 | ZHKKKe | `Xenova/modnet` on Hugging Face, an ONNX export (PyTorch 1.7) |
| Real-ESRGAN general-x4v3 (super resolution) | BSD-3-Clause | Xintao Wang et al. | `JoPmt/Real_Esrgan_x2_Onnx_Tflite_Tfjs` on Hugging Face, an ONNX export (PyTorch 2.1) |
| Robust Video Matting (background, quality mode only; optional) | GPL-3.0 | Shanchuan Lin (PeterL1n) | the authors' GitHub release v1.0.0; not bundled in the installer and never downloaded automatically: only when you click Download for it in Settings › AI models. Source: github.com/PeterL1n/RobustVideoMatting |

`training/dereverb` can train a neural room-echo model on the CSTR VCTK Corpus (CC BY 4.0: Veaux,
Yamagishi & MacDonald); no trained model is in the repository or the build, so room echo removal uses
its DSP chain.

## In the repository, outside the app

| path | licence | notes |
|---|---|---|
| `compat/testdata/vctk_clean_48k.wav` | CC BY 4.0 | VCTK excerpt, attribution in [LICENSE](LICENSE) |
| `compat/zluda-patches/*.patch` | MIT OR Apache-2.0 | changes to [ZLUDA](https://github.com/vosen/ZLUDA), offered under ZLUDA's terms |
| `compat/zluda-patches/bc/*.bc` | MIT OR Apache-2.0, and NCSA | ZLUDA's GPU library rebuilt with the patches; links AMD's ROCm Device Libraries (University of Illinois/NCSA licence, Copyright (c) 2014-2016 Advanced Micro Devices, Inc.) |
| `vendor/nvidiatranslator/` | MIT | the pinned NvidiaTranslator revision (SASS-to-PTX translator, same author); its `corpus.zip` and `data/selftest_sm86.cubin` are NVIDIA compiler output of that project's own kernel sources; its own notices are in its `THIRD_PARTY_NOTICES.md` |
| `compat/maxine_harness/*.c` | MIT | this project's harnesses; at build time they include NVIDIA's MIT-licensed Maxine SDK headers, fetched at pinned commits and not committed |

## Downloaded by the tools, never committed or redistributed

Every download is pinned by version and SHA-256 (or, for source checkouts, by commit):

* The Windows build installs exact package versions with their wheel hashes from `locks/`
  (`pip install --require-hashes`); `scripts/lock_requirements.py` regenerates the locks. The
  hardware test's bootstrap installs from the same locks. GitHub Actions are pinned to commit SHAs,
  Inno Setup to 6.7.1, PyInstaller to 6.22.3.
* Unity Capture's filter DLLs come from its repository at commit `3ed54c32` and are checked against
  pinned hashes; its MIT notice (`installer/vcam/UnityCapture-LICENSE.txt`) goes into `vcam\LICENSE.txt`.
* The patched ZLUDA build (`zluda-openbroadcast-win64.zip`, built by CI from ZLUDA's source at a
  pinned commit, with the patches above and Rust 1.97.0) carries ZLUDA's, LLVM's (Apache-2.0 with
  LLVM exceptions) and AMD's device-library licences in its `licenses\` folder. The hardware test
  checks the zip's published SHA-256 and that its build stamp matches the checkout's patches.
* NVIDIA's CUDA tools (nvdisasm, and for the translator's own tests nvrtc and ptxas), fetched by
  the translator's `sasslift toolchain` from NVIDIA's public redistributable archive at pinned versions with
  SHA-256 checks, under the [CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/).
* NVIDIA's Audio Effects 1.6.1.2, Video Effects 0.7.6 and AR 0.8.7 runtime installers, NVIDIA's AFX
  sample (at commit `07125d71`; its `effects_demo.exe` and test WAV are checked) and the TensorRT 10.4.0
  wheel are all pinned in `compat/pins.py`, whether downloaded or supplied with `--nvidia-files`.
  They are NVIDIA's software under NVIDIA's licence, which limits use to NVIDIA GPUs; whether to run
  them on another GPU is your decision. No NVIDIA runtime, model, kernel or extracted data is in this
  repository, the Windows build or the hardware test's results archive.
* Only with `--compare-upstream-zluda TAG`: that upstream ZLUDA release, pinned by tag and checked
  against the SHA-256 GitHub records for the asset.
* The hardware test's C harnesses (`maxine-harness-win64.zip`) are checked against the release's
  published hash and the archive's own `SHA256SUMS`; NVIDIA's MIT-licensed SDK headers they are built
  with are fetched at pinned commits.
