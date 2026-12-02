# Licensing of the compatibility stack

A technical reading of the licence texts that ship with each component, written to decide what the
installer may contain, what the setup wizard may download, and what restrictions remain on
running each component. It is not legal advice. Three questions are kept apart throughout:

- **Copyright and redistribution**: may OpenBroadcast ship the component in its installer?
- **Acquisition**: may the wizard fetch it from its publisher on the user's machine?
- **Execution**: does the licence restrict where or how the user may run it?

A user's click-through acceptance answers none of these on its own: accepting a licence binds the
user to its terms, including the restrictions, and does not widen them.

Sources read for this page (December 2026): the NVIDIA Software License Agreement (v. June 5, 2024)
and the Product-Specific Terms for NVIDIA AI Products (June 13, 2024), both shipped inside NVIDIA's
Audio Effects 1.6.1.2 installer (`EULA.txt`, `nv/*.pdf`); the CUDA Toolkit EULA
(docs.nvidia.com/cuda/eula, last updated January 26, 2026, and the `LICENSE` inside
`cuda_nvdisasm-linux-x86_64-12.6.77`); the installer's own manifest (`nv/AudioFXSDK.nvi`); TheRock's
`LICENSE`; ZLUDA's `LICENSE-APACHE` and `LICENSE-MIT`.

## Summary

| Component | Ship in installer | Wizard may download | Restriction on execution |
|---|---|---|---|
| Patched ZLUDA (our build of `eb89ae3` + patches) | yes (MIT or Apache-2.0, with LLVM's Apache-2.0 with LLVM exception) | n/a | none |
| NvidiaTranslator executable (owner's code, MIT; Python, NumPy, PyInstaller bootloader) | yes | n/a | none |
| TheRock ROCm/HIP runtime for gfx120X | yes, with notices (MIT; components MIT, Apache-2.0, NCSA) | yes | none known |
| AMD Adrenalin driver | no (AMD's driver licence) | user installs from AMD | n/a |
| Unity Capture virtual camera | yes (MIT, bundled with its licence) | n/a | none |
| NVIDIA Audio/Video Effects and AR runtimes, their models and the TensorRT, cuBLAS, cuFFT and NVRTC libraries inside them | **not shipped**: NVIDIA's licence permits distribution only within conditions OpenBroadcast does not meet (below) | yes: NVIDIA's own packages from NVIDIA's public download server; Video Effects and AR unpacked on the user's computer after the user accepts NVIDIA's licence, Audio Effects (NVIDIA GPUs only) through NVIDIA's installer | **yes**: see below |
| `nvdisasm` (CUDA Toolkit) | **no** (not in Attachment A; developer tools are "for your internal use only") | yes: NVIDIA's public archive, from which the setup keeps `nvdisasm.exe` and its `LICENSE` | **yes**: see below |
| 7-Zip | not used by the application | n/a | none |

## NVIDIA's runtimes: which licence, and what it says

### Which licence applies to each pinned runtime

Read from the pinned packages themselves, not from a web page that may have changed since:

| Runtime (pinned build) | Licence shipped in the package |
|---|---|
| Audio Effects 1.6.1.2 (Ampere) | NVIDIA Software License Agreement (v. June 5, 2024) with the Product-Specific Terms for NVIDIA AI Products (v. June 13, 2024): `NVIDIA-Software-License-Agreement-2024.06.05.pdf`, `Product-Specific-Terms-for-AI-Product-2024.06.13.pdf`, and the same text as `EULA.txt`, which its installer shows |
| Video Effects 0.7.6 (Ampere) | The same two documents: the licence page of its installer (RTF, SHA-256 `0f39cb5d…`, recorded in `nvidia_runtimes.json`) and `NVIDIA Maxine EULA.pdf` |
| AR 0.8.7 (Ampere) | Identical to Video Effects (the same licence page, byte for byte) |

NVIDIA's earlier Maxine licence is the *License Agreement for NVIDIA Software Development Kits*
with its *Supplement* for "the NVIDIA Maxine software development kits, namely the Video Effects
SDK, Audio Effects SDK, and/or AR SDK" (both "v. April 1, 2021";
https://developer.download.nvidia.com/licenses/Maxine_SDK_License_1Apr2021.pdf). It names no SDK
versions. The pinned 2025 packages do not ship it: they ship the 2024 documents above, which are
the terms they are offered under. The 2021 terms are summarised below for comparison, because they
are still published and often cited.

Three questions are kept apart: may the files be **redistributed**, where are they **licensed to
run**, and do they carry **technical access controls**.

### 1. Redistribution

**2024 terms (the pinned runtimes).** The Product-Specific Terms grant a right to "sublicense and
distribute the Software, Derivative Samples and Derivative Models in Compatible Applications"
(§1.1.3). A Compatible Application is "an application that includes the Software, while not
adversely affecting the functionality of the other components in the Software" (§17.5). The grant
comes with requirements (§1.7):
- "material additional functionality beyond the included portions of Software" (§1.7.1);
- notifying NVIDIA of misuse (§1.7.2);
- distribution terms "at least as protective as the terms of the Agreement" (§1.7.4);
- usage reports on request (§1.7.5).

Outside that grant, §8.5 applies: "Except as expressly granted in the Agreement or Product-Specific
Terms, Customer may not copy, sell, resell, rent, sublicense, transfer, assign, timeshare,
distribute, modify, or create derivative works of any portion of the Software, including, without
limitation, in any publicly accessible software repositories". The Software may also not be
distributed "on a stand-alone basis".

**2021 terms.** The Supplement §2 makes "any portion of the SDK other than the audio/video data
samples" distributable, under the base agreement's §1.1(iii) and §1.2:
- "as incorporated in object code format into a software application";
- the application "must have material additional functionality";
- its distributable portions "shall only be accessed by your application";
- on terms "consistent with the terms of this Agreement".

So redistribution is **conditionally permitted**, not prohibited outright. An earlier version of
this document said otherwise and was wrong. OpenBroadcast still does not ship NVIDIA's files,
because it does not meet the conditions:

- **Platform scope.** Both grants sit inside it (next section). The 2021 Supplement §1 licenses the
  SDK "to develop applications only for use in systems with NVIDIA GPUs", and the 2024 terms license
  NVIDIA's proprietary software "only to run on NVIDIA Platforms". Distributing the runtimes for the
  AMD path would be distribution for a use the licence does not cover.
- **Public repository.** OpenBroadcast's repository is public and MIT-licensed. NVIDIA's files in it
  would be in a "publicly accessible software repository" (§8.5), and MIT terms are not "at least as
  protective" as NVIDIA's (§1.7.4).
- **An owner decision.** Whether a release installer that bundled them for NVIDIA GPUs only would be
  distribution "in Compatible Applications" is for the owner to decide, along with the §1.7
  obligations: protective end-user terms for those files, misuse notification and usage reports.

Until then nothing of NVIDIA's is published, and each user's computer downloads NVIDIA's own package
from NVIDIA.

### 2. Hardware restriction: where the runtimes are licensed to run

- **2024 §8.2:** "The Software, Derivative Samples and Derivative Models may run on any computing
  system, except that NVIDIA proprietary software governed by this Agreement (such as drivers, CUDA
  and TensorRT software) is licensed only to run on NVIDIA Platforms. For clarity, NVIDIA proprietary
  software may be present on systems without NVIDIA GPUs, if not running on such systems." An NVIDIA
  Platform is "a system with NVIDIA GPUs or NVIDIA CPUs" (§17.26).
- **2021 Supplement §1:** "The SDK is licensed for you to develop applications only for use in
  systems with NVIDIA GPUs."
- **Related 2024 terms that bear on the AMD path:**
  - §8.10: no replacing "NVIDIA software components in the Software ... with other software that
    implements NVIDIA application programming interfaces". ZLUDA standing in for the cuBLAS, cuFFT
    and NVRTC libraries the runtime ships is that act.
  - §8.11: no reverse engineering, decompiling or disassembling "any portion of the output generated
    using the NVIDIA proprietary software for the purpose of translating such output artifacts to
    target a non-NVIDIA Platform". Translating the runtime's GPU code for an AMD GPU is that act.
  - §8.4: no reverse engineering of binaries.

Having the files on an AMD computer is within §8.2 ("may be present"); running them there is not.
That is the licence's position however the files arrive (NVIDIA's installer, unpacking, a copy from
another PC), and no consent screen in OpenBroadcast changes it. Governing law: Delaware and US
federal law (§15).

### 3. Technical access controls

- **Audio Effects installer: a GPU check.** `AudioFXSDK.nvi` loads `AudioFXSDKExt.dll` and carries
  the message "… is not supported on your existing GPU. An RTX enabled GPU is needed for this SDK to
  install." Getting around it would breach §8.7 ("may not bypass, disable, or circumvent any
  technical limitation, encryption, security, digital rights management or authentication mechanism
  contained in the Software"), and may count as circumvention in law (DMCA §1201; CDPA s296ZA).
  OpenBroadcast does not do it: on a non-NVIDIA GPU this installer is not offered, run or unpacked.
- **Video Effects 0.7.6 and AR 0.8.7 packages: no GPU check.** They are NSIS packages whose scripts,
  read from their own headers, do three things: show NVIDIA's licence, copy the files to
  `Program Files\NVIDIA Corporation\NVIDIA Video Effects` (or `NVIDIA AR SDK`), and add registry
  entries and run `setpaths.exe`. Reading the runtime files out of the package instead bypasses no
  check; OpenBroadcast shows the licence page itself (owner decision, December 2026, below).
- **Model encryption.** The `.trtpkg` models are AES-256-CBC encrypted containers, established
  statically ([compat-research.md](compat-research.md)). Only NVIDIA's own runtime decrypts them,
  inside its own process. OpenBroadcast never decrypts, extracts or reads the models' contents; it
  copies or unpacks them only as the encrypted files NVIDIA ships.

### Acquisition conditions (who may download what)

A third kind of restriction is separate from both the licence's scope and technical measures: what
an account may download.
- NVIDIA's Broadcast SDK resources page serves the installers without an account.
- NGC serves the Maxine packages only to accounts entitled to them. The catalog names "NVIDIA AI
  Enterprise" and the "NVIDIA Developer Program"; NGC answers HTTP 402 to an account without the
  entitlement.
- A free Developer Program account could download the Audio Effects 1.6.1 package and the denoiser,
  dereverb and dereverb+denoiser models (checked December 2026). It could not download the Studio
  Voice models.

The NGC package carries the same licence as the Video Effects and AR packages (`NVAIE_license.pdf`,
byte-identical to their `NVIDIA Maxine EULA.pdf`). The Product-Specific Terms limit software
obtained through the Developer Program: "a personal use license to exercise only the grant in
Section 1.1.1 ... solely for internal evaluation, development or test purposes ... not for use,
distribution or deployment in production" (§1.2.6). The setup says so where it asks for the key.
OpenBroadcast never stores the key or downloads anything with it on the user's behalf beyond that
one setup.

### What the application does, and the developer tools

- **The application** unpacks only the Video Effects and AR packages, and only after the user
  accepts the licence those packages carry. The setup shows it exactly as NVIDIA's installer shows
  it, with the text taken from the package and checked against its pinned SHA-256. It never unpacks
  the Audio Effects installer.
- **The developer test tools** in `compat/` (`setup_amd_test.py`, `video_matrix.py`) do unpack the
  installers, including Audio Effects, with 7-Zip, which never reaches the Audio Effects installer's
  check. The owner has decided to keep them as developer and testing tools only, outside the
  application and its installer.

## nvdisasm: what the CUDA EULA says

- §1.1.2: "Unless a developer tool is identified in this Agreement as distributable, it is
  delivered for your internal use only." `nvdisasm` is not in Attachment A (section 2.6), which
  lists the redistributable runtime libraries (cudart, cuFFT, cuBLAS, NVRTC, nvJitLink, ...).
- §2.1: "The SDK is licensed for you to develop applications only for use in systems with NVIDIA
  GPUs."
- §1.2: "You may not reverse engineer, decompile or disassemble any portion of the output generated
  using SDK elements for the purpose of translating such output artifacts to target a non-NVIDIA
  platform." The translator uses `nvdisasm` for exactly this on NVIDIA's runtime kernels.

## What local law may change

In the UK, CDPA s50B (decompilation for interoperability by a lawful user) and s50BA (observing,
studying and testing a program) cannot be overridden by contract (s296A); the EU Software Directive
has the same structure (Articles 5(3), 6 and 8). That can make the anti-disassembly terms (§8.4,
§8.11, CUDA §1.2) unenforceable against those specific acts. It does not:

- void a term limiting the platforms the software is licensed to run on (§8.2, CUDA §2.1);
- cover running a translated copy as ordinary use (s50B covers obtaining interface information);
- settle whether a user running outside §8.2 is a "lawful user" for s50B/s50BA;
- apply under US law, where such contract terms are generally enforced.

Whether unpacking NVIDIA's installer to avoid its GPU check counts as circumventing a technological
measure (CDPA s296/s296ZA; DMCA §1201) has not been decided here; the project rule is not to bypass
access controls.

## Consequences for the product

1. The installer can bundle ZLUDA, the translator executable, the HIP runtime, the virtual camera
   and the open models. None of them restrict where they run.
2. NVIDIA's runtimes and `nvdisasm` are not bundled. `nvdisasm` is a developer tool the CUDA EULA
   keeps for internal use. The runtimes' licences permit distribution only within conditions
   OpenBroadcast does not meet (above). Their publisher serves them publicly, so each user's
   computer downloads them from NVIDIA.
3. Running NVIDIA's runtimes on AMD hardware is outside the scope NVIDIA licenses them for (§8.2),
   and the translation and library substitution it relies on are acts the licence prohibits (§8.10,
   §8.11; CUDA §1.2, §2.1). No setting, consent screen or automation in OpenBroadcast removes those
   restrictions; only NVIDIA's permission, or a rule of law that overrides them for a given user,
   can.
4. On a system with an NVIDIA GPU, the NVIDIA backend is within the licence and none of these
   restrictions apply.

## What the setup automates, and what it cannot

The owner decided (December 2026) that the setup should do every permitted step itself and keep the
user's part to what only the user can do. Three kinds of limit are kept apart:

- **Licence restrictions** are terms of NVIDIA's licences. No automation, setting or consent in
  OpenBroadcast changes them, and the setup does not pretend otherwise.
- **Technical measures** are checks NVIDIA's software makes. OpenBroadcast does not work around
  them, because doing so may count as circumventing a technological measure (DMCA §1201; CDPA
  s296ZA), which the project rules forbid.
- **The user's own acts**: accepting NVIDIA's licence and allowing an installer to change the
  system are decisions only the user can make.

A second owner decision (December 2026) is that OpenBroadcast should be self-contained, needing no
administrator rights and making no machine-wide changes where that can be avoided. The Video Effects
and AR packages are therefore unpacked into the user's own folder after the user accepts the licence
they carry, instead of running NVIDIA's installers. Those packages make no hardware check, so this
works around no technical measure. The Audio Effects installer, which does check the GPU, is still
only ever run as NVIDIA ships it, and only on NVIDIA GPUs.

| Step | What the setup does | Limit |
|---|---|---|
| Find NVIDIA's runtimes | Looks where NVIDIA's installers put them (registry, the variables they set, Program Files), in folders set for OpenBroadcast, in the folders the compatibility test tools lay out, and a few levels into Downloads, Desktop and Documents | none |
| Prove they are NVIDIA's | Every library and model is compared with the SHA-256 of the file NVIDIA's pinned installer installs (`openbroadcast/setup/nvidia_runtimes.json`, hashes only); only a build that matches file by file is used | none |
| Configure | Saves each proven folder; nothing for the user to type. NVIDIA's DLLs are loaded only from a folder no other user can change (Program Files, or the user's own OpenBroadcast folder): a proven runtime anywhere else is copied there, file by file from the pinned list and hashed again while it is copied, and the copy is used | none |
| Video Effects and AR runtimes | Starts by itself on the Components page (the page before says what it will download and what NVIDIA's licence says). Downloads NVIDIA's packages from NVIDIA and checks their pinned SHA-256; shows the licence they carry (the text NVIDIA's installer shows, checked against its pinned SHA-256); once the user accepts, reads only the runtime's libraries, models and licence documents out of the package into the user's own OpenBroadcast folder (each at its recorded place, bounded, hashed), checks every file, saves the folder and deletes the package. No installer runs, no administrator rights, nothing outside the user's profile | **User's act**: accepting NVIDIA's licence; declining sets nothing up. The setup never accepts a licence on the user's behalf. **Licence restriction** on an AMD GPU: §8.2, §8.10, §8.11 (above) |
| Audio Effects runtime, any GPU, from NGC | Asks once (before anything downloads) for the user's NGC API key, sent only to `api.ngc.nvidia.com` and never saved. Downloads NVIDIA's 1.6.1.7 package from NGC and checks its pinned SHA-256; shows the licence it carries (NVIDIA's PDF, checked against its pinned SHA-256); once the user accepts, takes the runtime's libraries out of the package and the models from NGC's model files (each against its pinned SHA-256, which NGC's own listing must also match) into the user's own folder; deletes the package. No installer, no administrator rights ([nvidia-runtimes.md](nvidia-runtimes.md#audio-effects-on-an-amd-gpu)) | **Acquisition condition**: an NGC account entitled to NVIDIA's Maxine resources (a free NVIDIA Developer Program account was entitled to the runtime and the models used, December 2026; Studio Voice models answer 402 without NVIDIA AI Enterprise). **User's act**: the key, and accepting NVIDIA's licence. **Licence restrictions**: §8.2; Developer Program use is for evaluation, development and testing (Product-Specific Terms §1.2.6). No technical measure is involved: NGC's packages make no GPU check |
| Audio Effects runtime, NVIDIA RTX GPU, without an NGC key | Downloads NVIDIA's installer, checks its pinned SHA-256 (again just before it starts) and starts it; then finds, proves and saves what it installed | **User's act**: NVIDIA's installer shows NVIDIA's licence and asks Windows for permission; the user accepts both. The setup never runs an installer silently |
| Audio Effects runtime, any other GPU, without an NGC key | Finds and proves a copy already on the computer or on a USB drive; otherwise its effects are reported as unavailable to NVIDIA's engine | **Technical measure**: NVIDIA's 1.6.1.2 installer refuses the GPU, and OpenBroadcast does not unpack the installer to avoid that check. **Licence restriction**: §8.2 |
| nvdisasm (AMD GPUs) | Downloads NVIDIA's public archive, checks its pinned SHA-256, keeps `nvdisasm.exe` and `LICENSE` | **Licence restriction**: CUDA EULA §1.2, §2.1 (above). No technical measure is involved: the archive is a plain zip, served without an account |
| AMD's HIP runtime | Downloads, checks and unpacks it | none (MIT family) |
| AMD's GPU driver | Detected; installing it is AMD's own installer's job | user's act |

Step-by-step instructions for each component the setup cannot acquire, Audio Effects on an AMD GPU
in particular, are in [nvidia-runtimes.md](nvidia-runtimes.md).

On an NVIDIA GPU every step is within NVIDIA's licence. On an AMD GPU the downloads and the
unpacking work, but running NVIDIA's runtimes there remains outside the licence (item 3 above).
The setup says so before it downloads anything, in plain terms, and leaves the decision to the user.
