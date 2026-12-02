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

## Owner decision: acquiring NVIDIA's runtimes (December 2026)

The setup does every permitted step itself, with the user's part kept to what only the user can do
(see "What the setup automates" in `docs/licensing.md`). It finds NVIDIA's runtimes, proves every
file against NVIDIA's pinned builds, configures them, and downloads NVIDIA's own packages and
`nvdisasm` from NVIDIA (pinned by SHA-256). It never accepts a licence for the user, never runs an
installer silently, and never unpacks an installer to avoid a check it makes. So NVIDIA's Audio
Effects installer, which refuses non-RTX GPUs, is not used on them, and is only ever run as NVIDIA
ships it. Keep licence restrictions, technical measures and the user's own acts distinct in the
interface and the documentation.

OpenBroadcast is self-contained: no administrator rights and no machine-wide changes where they can
be avoided (owner's decision, December 2026). For Video Effects and AR, whose packages make no
hardware check, the setup does not run NVIDIA's installer. It:
- shows the licence the package carries (the text NVIDIA's installer shows, checked against its
  pinned SHA-256);
- once the user accepts, reads only the runtime's files out of the package (`setup/nsis.py`: each
  at its recorded place, bounded and hashed) into the user's own protected folder;
- verifies every file, configures the runtime and deletes the package.

Audio Effects comes from NVIDIA's NGC catalog, where NVIDIA distributes it as a ZIP plus model files
with no installer and no GPU check (owner's decision, December 2026):
- the user's own NGC API key is asked for once, sent only to `api.ngc.nvidia.com` (`setup/ngc.py`)
  and never saved or logged;
- NVIDIA's signed file links are fetched without it;
- every file is pinned (the 1.6.1.7 build, whose libraries and models are byte-identical to
  1.6.1.2's except `NVAudioEffects.dll`).

A newer NGC version is pinned and validated separately before it is used: a mock-driver census of
the modules it loads, translation and gfx1201 compiles. Never request an NGC key for anything else,
and never put one in the repository or a build.

Downloads are deleted once they are unpacked. NVIDIA's licences permit redistribution as part of an
application, but license the runtimes to run only on NVIDIA Platforms (AI Product-Specific Terms
§8.15), and the NGC copy is for the user's personal use only (§1.2.8). Hosting our own packages
of NVIDIA's files on OpenBroadcast's releases remains the desired architecture wherever
redistribution is permitted. For the AMD path, permission is not established (`docs/licensing.md`,
"Hosting NVIDIA's runtimes on OpenBroadcast's releases"). So nothing of NVIDIA's goes into the
repository, a release or the installer, and the setup keeps acquiring NVIDIA's files from NVIDIA,
unless the owner decides otherwise after establishing the permissions.

NVIDIA's licence terms are contract, not statute. The unresolved legal questions are recorded once,
concisely, in `docs/licensing.md` ("Legal position"). They cover:
- contract versus copyright;
- the distribution grant;
- CDPA s50B, s50BA and s296A;
- consumer law.

Do not reopen the whole investigation in every session, and do not present NVIDIA's contractual
position as settled law. Licensing research does not block work on the independent compatibility
technology (owner's decision, December 2026).

The developer test tools in `compat/` that unpack NVIDIA's installers with 7-Zip stay, as
developer and testing tools only (owner's decision, December 2026), on condition that they are
properly licensed (`THIRD_PARTY_NOTICES.md`): never part of the application or its installer,
never bundling 7-Zip or NVIDIA's files, and writing NVIDIA's files only to the folder the developer
names. Instructions for the NVIDIA components the setup cannot acquire are in
`docs/nvidia-runtimes.md`.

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
