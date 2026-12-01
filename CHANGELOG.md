# Changelog

## 1.0.0

The first release: OpenBroadcast's open-model effects (noise and echo removal, background
blur, removal and replacement, auto frame, eye contact, video noise removal, super resolution and
the rest, see [docs/FEATURE_PARITY.md](docs/FEATURE_PARITY.md)), virtual microphone, speaker and
camera output, and the agent API; and the following.

### NVIDIA's original models (experimental)

OpenBroadcast can run NVIDIA's own Maxine models in place of its open ones (Settings › AI
processing). On an NVIDIA GPU this works directly; on an AMD GPU it goes through ZLUDA and this
project's SASS-to-PTX translator, which has been checked offline but **not yet run on AMD
hardware** (see [docs/nvidia-runtime-parity.md](docs/nvidia-runtime-parity.md)).

* Audio: noise removal, room echo removal and both together, on the microphone and speaker routes.
* Video: GreenScreen matte for background removal, replacement and blur, NVIDIA's BackgroundBlur,
  NVIDIA's GPU compositing for replacement and removal, and video noise removal.
* AR: face boxes for auto frame and gaze redirection for eye contact.
* The status shows which engine runs each effect (`nvidia-maxine`); effects with no public NVIDIA
  model keep using OpenBroadcast's, and a runtime that fails to load falls back with a warning.

### Hardware test for AMD GPUs

`python compat\amd_validation.py --dir C:\maxine --input <photo>` builds the patched ZLUDA, runs the
translator corpus on the GPU, NVIDIA's audio effects, every Video Effects and AR configuration,
NVIDIA's compositing, and the effects together as Broadcast stacks them, then writes a report and a
results zip.

### Translator

* A conversion fuzz family and double-precision support (division, min/max) found and fixed eight
  translation defects, including `CS2R` zeroing only half a register pair, which affected 84 of the
  305 kernels NVIDIA's runtimes use.
* The interpreter now poisons unwritten registers; `regcheck.py` and `width_audit.py` look for lost
  register writes.
* ZLUDA patch 0001 implements the seven CUDA driver functions NVIDIA's runtimes call that upstream
  lacked.

### Packaging

* The packaged app includes every module, and `--selftest` reports the NVIDIA engine.

