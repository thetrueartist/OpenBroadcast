# OpenBroadcast: instructions for development agents

Read this before changing anything. It records the project's permanent objective so that later
sessions do not reinterpret it. If a request conflicts with it, ask the owner.

## Permanent objective

OpenBroadcast's primary purpose is to give AMD hardware access to **original NVIDIA inference**
(NVIDIA's own Audio Effects, Video Effects and Augmented Reality runtimes and models), through a
seamless desktop application, wherever that is technically and legally permissible.

- **NvidiaTranslator** (`sasslift`) is a separate, general-purpose GPU binary translator in its own
  private repository, `thetrueartist/NvidiaTranslator`. OpenBroadcast is its first practical
  application. OpenBroadcast consumes a **pinned, reproducible build** of it (`translator/`, from the
  translator's CI); it keeps no copy of its source. Translator changes are made, tested and committed in that repository
  first, and the pin advances only after the translator's validation gates pass.
- **Open-source replacement models** are a secondary, independent backend and the fallback. They are
  not the primary deliverable, never count as NVIDIA inference, and never count toward NVIDIA
  feature parity.

## The experience the product must deliver

1. Install OpenBroadcast.
2. Launch OpenBroadcast.
3. Complete one guided dependency setup (the first-launch wizard).
4. Select an effect.
5. Original NVIDIA inference runs once compatibility is established.

Ordinary use must not require Git, a source checkout, Python, Rust, CMake, Visual Studio, a manual
ZLUDA launch, environment variables, runtime-folder configuration, extracting archives, locating
DLLs or a terminal. A multi-gigabyte download during setup is acceptable. The installed application
owns and manages its compatibility infrastructure (bundled patched ZLUDA, the translator
executable, the NVIDIA worker process and its cache).

## Inference modes

| Mode | Behaviour |
|---|---|
| NVIDIA preferred | The default on supported, validated configurations. Every effect NVIDIA provides runs on NVIDIA's runtime; effects it cannot run are disclosed with the reason and fall back. Labelled **experimental** until hardware validation succeeds. |
| NVIDIA only | Strict testing and operating mode. Never substitutes an open model. A failure is shown as a failure, with diagnostics. Reachable from the wizard and from Settings. |
| Open models only | OpenBroadcast's own models only. |

Never change the user's selected mode silently. Never report NVIDIA inference while a replacement
model is producing the output: per-effect reporting names the engine that actually ran.

## Non-negotiable rules

- **Legal.** Do not implement decryption, extract protected assets, or bypass encryption or access
  controls. Proprietary NVIDIA assets stay out of the repository and out of the installer unless
  their licence allows redistribution; the wizard downloads them from their publisher on the user's
  machine. Keep copyright, redistribution rights and restrictions on execution distinct: a user's
  consent does not remove a licence restriction. See `docs/licensing.md`.
- **Evidence.** Compilation, the mock CUDA driver, the PTX interpreter and offline runs are not GPU
  validation. Replacement-model output and visual similarity are not parity. Do not declare the
  objective achieved until genuine NVIDIA inference has been demonstrated on AMD hardware.
- **Tests.** Do not delete, weaken, skip or rewrite tests to obtain a pass. Do not loosen numerical
  tolerances without a documented technical justification. Do not change expected outputs to match
  an incorrect implementation.
- **Translator pin.** OpenBroadcast consumes the translator's CI build (`translator/`), never its
  source, and no credential for its repository goes into anything built or distributed. Never advance
  the pin to a revision that has not passed the translator's gates (its test suite, `validate`, saved regressions, fuzzing, AMD offline compiles;
  see `docs/baseline/` in NvidiaTranslator). Never edit or rebuild the pinned zip here; pin a new
  build with `scripts/pin_translator.py`.
- **Privacy.** NvidiaTranslator stays private until the owner decides otherwise.
- **Scope.** No general SASS coverage expansion unless a specific defect blocks OpenBroadcast. No
  redesign around open models. No cosmetic or unrelated features ahead of the objective.
- **Commits.** Authored as the repository owner, short plain messages, no AI co-author or session
  trailers. No model identifiers in commits or code.
- **Branches.** Work goes on `develop` (then `main` when the owner merges it). Use plain, real branch
  names; never generated ones.
- **Releases.** Through the Release workflow (`.github/workflows/release.yml`).

## Open decision (owner)

`docs/licensing.md` records that NVIDIA's runtime licence limits its software to NVIDIA platforms
(§8.2) and prohibits the translation and library substitution the AMD path relies on (§8.10,
§8.11; for `nvdisasm`, CUDA EULA §1.2 and §2.1), and that NVIDIA's installer refuses non-RTX GPUs.
Whether, and how, the setup wizard acquires NVIDIA's runtimes on AMD systems is the owner's call.
Until the owner decides, do not add automatic download or unpacking of NVIDIA's runtimes or
`nvdisasm` to the application; build everything else.

## Where things are

| Path | What |
|---|---|
| `openbroadcast/` | The application (PySide6). `nvidia/` NVIDIA runtime bindings, `audio/` and `video/` pipelines, `core/engines.py` engine reporting, `ui/` interface. |
| `compat/` | Compatibility tooling: ZLUDA build (`build_zluda_windows.py`, `zluda-patches/`), pinned downloads (`pins.py`), hardware validation (`amd_validation.py`), harnesses. |
| `translator/` | The pinned translator build (`sasslift-win64.zip`) and `PIN.json`. |
| `installer/` | Inno Setup script. |
| `locks/` | Hash-locked Python dependencies. |
| `.github/workflows/` | CI, Windows build, ZLUDA build, release. |
| `docs/` | Architecture, parity, licensing, release notes. |
