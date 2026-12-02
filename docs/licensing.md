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
Audio Effects 1.6.1.2 installer (`EULA.txt`, `nv/*.pdf`); the current versions of both on NVIDIA's
website (read 2 December 2026: the Agreement v. January 30, 2025, and the Product-Specific Terms
v. October 14, 2025); the CUDA Toolkit EULA
(docs.nvidia.com/cuda/eula, last updated January 26, 2026, and the `LICENSE` inside
`cuda_nvdisasm-linux-x86_64-12.6.77`); the installer's own manifest (`nv/AudioFXSDK.nvi`); TheRock's
`LICENSE`; ZLUDA's `LICENSE-APACHE` and `LICENSE-MIT`.

## Summary

| Component | Ship in installer | Wizard may download | Restriction on execution |
|---|---|---|---|
| Patched ZLUDA (our build of `eb89ae3` + patches) | yes (MIT or Apache-2.0, with LLVM's Apache-2.0 with LLVM exception) | n/a | none |
| NvidiaTranslator executable (the project's own code, MIT; Python, NumPy, PyInstaller bootloader) | yes | n/a | none |
| TheRock ROCm/HIP runtime for gfx120X | yes, with notices (MIT; components MIT, Apache-2.0, NCSA) | yes | none known |
| AMD Adrenalin driver | no (AMD's driver licence) | user installs from AMD | n/a |
| Unity Capture virtual camera | yes (MIT, bundled with its licence) | n/a | none |
| NVIDIA Audio/Video Effects and AR runtimes, their models and the TensorRT, cuBLAS, cuFFT and NVRTC libraries inside them | **not shipped** in the installer or the repository. The public Audio Effects 1.6.1.2 runtime, unmodified and with NVIDIA's licence, is **hosted** as a separate package on OpenBroadcast's releases ([below](#hosting-nvidias-runtimes-on-openbroadcasts-releases)); NVIDIA's licence permits distribution in an application for NVIDIA Platforms, and whether that covers AMD users is open. The NGC copy is never hosted | yes: Video Effects and AR from NVIDIA's public download server; Audio Effects from OpenBroadcast's package (NGC with the user's key, or NVIDIA's installer on an RTX GPU, only if the user chooses it when the package cannot be downloaded). Every runtime is unpacked only after the user accepts NVIDIA's licence | **yes**: see below |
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

The Agreement takes in the *current* Product-Specific Terms: "the then-current terms that apply to a
particular Software Offering, which are incorporated into this Agreement by reference" (§17.34 in
2024, §17.35 in 2025). The current ones (v. October 14, 2025) amend and restate:
- the grant (§1.1);
- its limits (§1.2);
- the requirements (§1.7);
- all of the limitations (§8).

Both versions are quoted below. They give the same answers to every question on this page.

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

**Current terms (v. October 14, 2025).**
- **The grant** is to "sublicense and distribute the Software, Derivative Samples and Derivative
  Models as part of a Customer Product" (§1.1.3).
- **The application** "must be a Compatible Application" (§1.2.1). A Customer Product is "a service
  hosted by Customer or Customer's Compatible Applications" (Agreement §17.12).
- **The requirements** (§1.7) are now three:
  - an NVIDIA notice in distributed derivative source;
  - usage reports on request;
  - administering end users' licences.
- **The restated §8.5** keeps the words about public repositories, which apply only "Except as
  expressly granted". It drops the sentence on stand-alone distribution.

**2021 terms.** The Supplement §2 makes "any portion of the SDK other than the audio/video data
samples" distributable, under the base agreement's §1.1(iii) and §1.2:
- "as incorporated in object code format into a software application";
- the application "must have material additional functionality";
- its distributable portions "shall only be accessed by your application";
- on terms "consistent with the terms of this Agreement".

So redistribution is **conditionally permitted**, not prohibited outright. An earlier version of
this document said otherwise and was wrong.

Publishing on a public site is not in itself the obstacle. That earlier version also said it was,
and overstated it. A package of the runtime that OpenBroadcast published on its own releases, for the
application to download, would be distribution "as part of a Customer Product" (current §1.1.3) or
"in Compatible Applications" (2024 §1.1.3). §8.5's words on public repositories apply only outside
that grant. Under the 2024 terms, the "at least as protective" requirement (§1.7.4) is met by
publishing NVIDIA's files under NVIDIA's own licence, not the repository's MIT licence.

These limits stand, and are why hosting NVIDIA's files is not settled law (OpenBroadcast hosts only
the public Audio Effects runtime; [hosting](#hosting-nvidias-runtimes-on-openbroadcasts-releases)):

- **Platform scope (unresolved).** The grant does not limit who may receive the Software. But every
  grant is "subject to the terms of the Agreement", and those license the runtimes to run only on
  NVIDIA Platforms (next section; the 2021 Supplement §1 says the same). OpenBroadcast cannot
  sublicense a right to run them on AMD. Whether publishing them for the AMD path is still within
  the distribution grant is an open question (question 2 in the
  [legal position](#legal-position-contract-copyright-and-interoperability-law)). Until it is settled, permission is not established.
- **The Developer Program copy.** The Audio Effects 1.6.1.7 package and models come from NGC through
  the Developer Program. That is a personal licence for §1.1.1 only, "not for use, distribution or
  deployment in production" (current §1.2.8; 2024 §1.2.6). OpenBroadcast cannot distribute them for
  any GPU.
- **The Audio Effects installer's GPU check.** The only public, account-free source of Audio Effects
  is NVIDIA's installer, which refuses non-RTX GPUs. NVIDIA could argue that publishing its files for
  the computers it refuses defeats that check (§8.7, section 3 below; open question 5).

Hosting is examined component by component in
[Hosting NVIDIA's runtimes on OpenBroadcast's releases](#hosting-nvidias-runtimes-on-openbroadcasts-releases).
Video Effects and AR come from NVIDIA to each user's computer. Audio Effects comes from
OpenBroadcast's own package of NVIDIA's public runtime, and nothing from NGC is ever hosted.

### 2. Hardware restriction: where the runtimes are licensed to run

- **Current §8.2 and §8.15.** §8.2 now reads: "Product-Specific Terms may indicate that NVIDIA
  proprietary Software, Derivative Samples and Derivative Models are licensed only to run on NVIDIA
  Platforms."

  The AI Product-Specific Terms, the same document that grants redistribution, do so in their
  restated §8.15: "The following proprietary Software components are licensed only to run on
  systems with NVIDIA Platforms: NVIDIA software development kits (such as CUDA toolkit, TensorRT,
  cuDNN) and NVIDIA drivers."

  The Maxine runtimes fall inside that on any reading:
  - **They are NVIDIA software development kits.** NVIDIA publishes them as the Audio Effects, Video
    Effects and AR SDKs. The Agreement calls software NVIDIA offers to the public free of charge
    "Free SDKs" (Agreement v. January 30, 2025, §17.22).
  - **Each contains components §8.15 names:** TensorRT (`nvinfer_10.dll`) and CUDA Toolkit
    libraries. These are cuBLAS, cuFFT and NVRTC, plus NPP and the CUDA runtime in Video Effects and
    AR.
  - **Their models are TensorRT engines** that only TensorRT runs.
- **2024 §8.2 (the version the packages ship):** "The Software, Derivative Samples and Derivative
  Models may run on any computing system, except that NVIDIA proprietary software governed by this
  Agreement (such as drivers, CUDA and TensorRT software) is licensed only to run on NVIDIA
  Platforms. For clarity, NVIDIA proprietary software may be present on systems without NVIDIA
  GPUs, if not running on such systems." An NVIDIA Platform is "a system with NVIDIA GPUs or NVIDIA
  CPUs" (§17.26).
- **2021 Supplement §1:** "The SDK is licensed for you to develop applications only for use in
  systems with NVIDIA GPUs."
- **Related 2024 terms that bear on the AMD path:**
  - §8.10: no replacing "NVIDIA software components in the Software ... with other software that
    implements NVIDIA application programming interfaces". ZLUDA standing in for the cuBLAS, cuFFT
    and NVRTC libraries the runtime ships is that act.
  - §8.11: no reverse engineering, decompiling or disassembling "any portion of the output generated
    using the NVIDIA proprietary software for the purpose of translating such output artifacts to
    target a non-NVIDIA Platform". Translating the runtime's GPU code for an AMD GPU is that act.
    The current §8.11 is wider. It covers "any portion of the output generated using an NVIDIA
    proprietary software development kit (e.g., NVIDIA CUDA toolkit), including their development
    tools and compilers", whatever the purpose.
  - §8.4: no reverse engineering of binaries.

Having the files on an AMD computer is within the licence: 2024 §8.2 says they "may be present", and
current §8.15 restricts only where they run. Running them there is not within it.
That is the licence's position however the files arrive (NVIDIA's installer, unpacking, a copy from
another PC), and no consent screen in OpenBroadcast changes it. Governing law: Delaware and US
federal law (§15).

### 3. Technical access controls

- **Audio Effects installer: a GPU check.** `AudioFXSDK.nvi` loads `AudioFXSDKExt.dll` and carries
  the message "… is not supported on your existing GPU. An RTX enabled GPU is needed for this SDK to
  install." Getting around it would breach §8.7 ("may not bypass, disable, or circumvent any
  technical limitation, encryption, security, digital rights management or authentication mechanism
  contained in the Software"). Whether it would also count as circumvention in law (DMCA §1201;
  CDPA s296) is open (question 5 in the
  [legal position](#legal-position-contract-copyright-and-interoperability-law)). OpenBroadcast does not do it: on a non-NVIDIA GPU this installer is not offered, run or unpacked.
- **Video Effects 0.7.6 and AR 0.8.7 packages: no GPU check.** They are NSIS packages whose scripts,
  read from their own headers, do three things: show NVIDIA's licence, copy the files to
  `Program Files\NVIDIA Corporation\NVIDIA Video Effects` (or `NVIDIA AR SDK`), and add registry
  entries and run `setpaths.exe`. Reading the runtime files out of the package instead bypasses no
  check; OpenBroadcast shows the licence page itself (decided December 2026, below).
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
  check. They are kept as developer and testing tools only, outside the
  application and its installer.

## Hosting NVIDIA's runtimes on OpenBroadcast's releases

Investigated December 2026. The aim was packages of NVIDIA's original files on
OpenBroadcast's own GitHub Releases, so that the setup would need no NVIDIA account, NGC key,
installer or administrator rights. The packages would be built only from files NVIDIA publishes, and
would carry NVIDIA's licence and notices.

| Component (pinned build) | Official source | Grant to redistribute | Licensed to run on an AMD GPU | Host on OpenBroadcast's releases for the AMD path? |
|---|---|---|---|---|
| Video Effects 0.7.6 and AR 0.8.7: libraries and models | NVIDIA's public packages, no account (a Free SDK) | yes, as part of a Compatible Application (§1.1.3, §1.2.1, §1.7) | no (current §8.15; 2024 §8.2) | **not established** (open question 2). It would also gain nothing: the setup already gets them from NVIDIA without an account, an installer or administrator rights |
| Audio Effects 1.6.1.2: libraries and models | NVIDIA's public installer, no account; refuses non-RTX GPUs | yes, for NVIDIA Platforms | no (current §8.15; 2024 §8.2) | **not established** (open question 2). Publishing its files for the GPUs its installer refuses would also defeat that check (§8.7; open question 5) |
| Audio Effects 1.6.1.7: libraries and models | NGC, Developer Program account | **none**: a personal licence for §1.1.1, "not for use, distribution or deployment in production" (current §1.2.8; 2024 §1.2.6) | no | **no**, for any GPU: there is no distribution grant |
| TensorRT inside them (`nvinfer_10`, plugins, ONNX parser) | as above | yes, as part of the runtime | no: named in §8.15 | **not established** (open question 2) |
| CUDA Toolkit libraries inside them (cuBLAS, cuBLASLt, cuFFT, NVRTC, CUDA runtime, NPP) | as above; NVIDIA also publishes CUDA libraries on its public redistributable server | yes (§1.1.3; CUDA EULA Attachment A) | no: named in §8.15; CUDA EULA §2.1 | **not established** (open question 2) |
| VPI (`nvvpi2.dll`, AR) | as above | yes, as part of the runtime | no: an NVIDIA SDK (§8.15) | **not established** (open question 2) |
| `libcrypto-3-x64.dll` (OpenSSL 3.0.10, in every package) | as above | yes: OpenSSL's Apache-2.0 licence (a Separate Component, §6.1) | yes | permitted, but of no use without the rest |

**What this establishes**
- **Redistribution is permitted, within limits.** NVIDIA's terms would let an application carry the
  public Video Effects, AR and Audio Effects runtimes for use on NVIDIA GPUs, including from its own
  release page.
- **The hardware restriction sits in the same terms that grant redistribution.** It covers every
  NVIDIA component of these runtimes. The grant is "subject to the terms of the Agreement" (§1.1),
  and OpenBroadcast can sublicense only what it holds. No package it published could carry a licence
  to run these files on an AMD GPU. Whether publishing them for AMD users is nonetheless within the
  grant is open (question 2 below).
- **The release channel does not matter.** NVIDIA's terms do not distinguish a project's own release
  page from any other way of distributing.
- **Other projects prove nothing about AMD.** Another project publishing NVIDIA's files on its
  releases shows how the grant is used for NVIDIA GPUs. It says nothing about running them on AMD
  GPUs. Nothing here relies on, or uses anything from, another project.
- **The NGC copy is not distributable at all.**

**What would settle it.** NVIDIA's written permission. It would have to cover:
- distributing the runtimes and models for use on non-NVIDIA GPUs;
- running them there (§8.15);
- the translation and library substitution the AMD path relies on (§8.4, §8.10, §8.11).

No NVIDIA channel publishes these runtimes under different terms: the public packages and NGC
carry the same Agreement and Product-Specific Terms.

**Official ways to acquire the files.** These change who downloads them, not where they may run:
- **Video Effects and AR:** NVIDIA's public packages (already used: no account, no installer, no
  administrator rights).
- **Audio Effects on an NVIDIA RTX GPU:** NVIDIA's public installer (already used).
- **Audio Effects on any other GPU:** only NGC, with an account and key under the Developer Program's
  terms (already used).
- **Nowhere else:** `NVAudioEffects.dll` and the Audio Effects models are not published anywhere
  else (December 2026).

**What OpenBroadcast hosts.** One package, as the setup's default way to get Audio Effects on any GPU,
with open questions 2 and 5 recorded rather than settled:
- `openbroadcast-runtime-afx-1.6.1.2-ampere-r1.zip` on its own release, `runtime-afx-1.6.1.2-ampere-r1`
  (not the app's releases, the installer or the repository);
- NVIDIA's public Audio Effects 1.6.1.2 runtime only: its libraries and models, each byte-identical
  to what NVIDIA's installer installs, with NVIDIA's `EULA.txt`, the two PDFs,
  `ThirdPartyLicenses.txt` and a NOTICE saying whose files they are and under which licence;
- made from NVIDIA's pinned installer and checked file by file, reproducibly
  (`scripts/runtime_package.py`, the Runtime package workflow); the app pins its SHA-256;
- installed only after the user accepts NVIDIA's licence, shown from the package;
- published only by starting the Runtime package workflow with "publish". The Release workflow will
  not ship an app whose pinned package is not on its release.

Video Effects and AR are not hosted: the setup already gets them from NVIDIA without an account. The
NGC copy is never hosted.

## nvdisasm: what the CUDA EULA says

- §1.1.2: "Unless a developer tool is identified in this Agreement as distributable, it is
  delivered for your internal use only." `nvdisasm` is not in Attachment A (section 2.6), which
  lists the redistributable runtime libraries (cudart, cuFFT, cuBLAS, NVRTC, nvJitLink, ...).
- §2.1: "The SDK is licensed for you to develop applications only for use in systems with NVIDIA
  GPUs."
- §1.2: "You may not reverse engineer, decompile or disassemble any portion of the output generated
  using SDK elements for the purpose of translating such output artifacts to target a non-NVIDIA
  platform." The translator uses `nvdisasm` for exactly this on NVIDIA's runtime kernels.

## Legal position: contract, copyright and interoperability law

A reading to plan by, not legal advice. It keeps NVIDIA's contract apart from what copyright law
requires, and lists the questions that remain open. None of them is to be presented as settled either
way.

**Three different things**
- **NVIDIA's licence is a contract.** Its restrictions bind those who accept it: each user who
  accepts it in the setup, and the developer, who accepted it to download and test. Breach gives NVIDIA
  contract remedies against that person, including ending the licence. The terms are not statutory
  prohibitions, and they bind no one who has not accepted them.
- **Copyright is statute.** NVIDIA's runtimes and models are NVIDIA's works. The restricted acts that
  matter here are:
  - copying, including the transient copies made to run a program (CDPA s16, s17(6));
  - issuing copies to the public and making them available online (s18, s20);
  - adapting a program, which includes converting it "into a different computer language or code"
    (s21(3)(ab), s21(4)).

  An act outside a licence's scope can be infringement, not only breach, unless an exception covers
  it.
- **Independent compatibility software.** ZLUDA and NvidiaTranslator are independently written and
  contain none of NVIDIA's program code. ZLUDA declares the CUDA interface's names and types, as any
  implementation of that interface must. Copyright in a program does not protect its functionality,
  its programming language or its data file formats (SAS Institute v World Programming, CJEU
  C-406/10, and [2013] EWCA Civ 1482). So writing and distributing an independent implementation of
  the CUDA interface does not, by itself, infringe NVIDIA's copyright. In the US, Google v Oracle
  (2021) held that reimplementing an API's declarations was fair use on its facts.

**What the architecture changes**
- **In the project's favour:** OpenBroadcast loads NVIDIA's runtime and models as NVIDIA ships them.
  No NVIDIA file is altered, and the models are never decrypted or read. That keeps the project
  clear of the anti-circumvention provisions for encrypted works (CDPA s296ZA to s296ZF; DMCA §1201)
  and of any adaptation of the runtime's CPU code.
- **Not changed:** the runtime's GPU code is still translated when it loads. That is an adaptation
  (s21(4)), made on the user's computer by software the user runs. ZLUDA still stands in for NVIDIA's
  driver and the CUDA libraries the runtime ships, which is the act §8.10 addresses.

**What s50B, s50BA and s296A do.** They apply to a lawful user in the UK. The EU Software Directive
(Articles 5(3), 6 and 8) has the same structure.
- **s50BA** permits observing, studying and testing how a program works, while loading or running it
  as the user is entitled to, to find the ideas and principles behind it.
- **s50B** permits decompiling a program to obtain the information needed for an independent program
  to interoperate with it. The decompiling must be necessary, the information must not be otherwise
  readily available, and it may be used for nothing else.
- **s296A** voids a contract term so far as it prohibits or restricts either act. So §8.4, §8.11 and
  the CUDA EULA's §1.2 cannot stop those acts by a lawful user in the UK. This covers researching and
  building the compatibility layer: studying the runtime's calls and GPU code so that the interface
  works.
- **What they do not cover:** using a translated copy as the program itself. s50B(3)(d) excludes
  using decompiled information "to do any act restricted by copyright". The exception for copying and
  adapting a program in order to use it, s50C, applies only where the act "is not prohibited under any
  term or condition of an agreement regulating the circumstances in which his use is lawful", and
  s296A does not protect it.

**Open questions**
1. **Scope or promise?** The hardware restriction is 2024 §8.2 and current §8.15.
   - If it defines the scope of the licence, running on AMD involves unlicensed copying and
     adaptation (s16, s17(6), s21) unless an exception applies.
   - If it is a contractual promise, running on AMD is breach of contract only.

   Courts decide which a term is by construing it, and this licence has not been tested.
2. **Distribution to AMD users.**
   - The grant (§1.1.3) lets a licensee distribute the Software as part of a Compatible Application.
     Its text does not limit recipients to NVIDIA hardware; §8.15 limits where the Software runs.
   - It is unresolved whether publishing packages for the AMD path is within the grant, or exceeds
     it under §8.1 ("authorized purposes") or §8.12 (assisting a third party in developing competing
     technologies).
   - If it exceeds the grant, publishing would be infringement (s18, s20), not only breach.
3. **Lawful user.** s50B and s50BA apply to a person with "a right to use the program", under licence
   or otherwise (s50A(2)). Two points are open:
   - whether a user who runs the runtime outside the hardware restriction is a lawful user for those
     acts;
   - whether running on AMD is among the acts "which he is entitled to do" (s50BA).
4. **Consumers.** For a consumer in the UK, an unfair term is not binding (Consumer Rights Act 2015
   s62). A hardware restriction may count as the contract's main subject matter, which is exempt from
   the fairness test if transparent and prominent (s64). This is untested.
5. **The Audio Effects installer's GPU check.** For programs, CDPA s296 targets dealing in, or
   publishing, means whose sole intended purpose is to remove or circumvent a technical device. It
   applies where the person knows or has reason to believe the means will be used to make infringing
   copies. Open:
   - whether the check is such a device;
   - whether copies run on AMD are infringing (question 1).

   Under the contract, §8.7 applies either way. The project never runs or alters the installer on
   those GPUs, but its own package provides the same files to them; whether §8.7 or s296 reaches
   that is part of this question.
6. **The project's own exposure.** Publishing software whose purpose is to run NVIDIA's runtime
   outside its licence could be argued to authorise infringement (s16(2)). It could also be argued to
   induce breach of contract, which needs knowledge and intention (OBG v Allan [2007] UKHL 21). Both
   turn on questions 1 and 2.
7. **Law and forum.** The licence chooses Delaware law (§15).
   - s296A and UK consumer protection are mandatory for UK users, but how they interact with that
     choice of law is not settled here.
   - US courts have enforced no-reverse-engineering terms in licences (Bowers v Baystate,
     320 F.3d 1317 (Fed. Cir. 2003)).
8. **Competition law.** Whether tying the runtimes to NVIDIA hardware is an abuse of dominance
   (Competition Act 1998, Chapter II) is a question for regulators. The project does not rely on it.

**How the project proceeds** (December 2026)
- The open questions do not block work on the independent compatibility technology: the ZLUDA patches,
  NvidiaTranslator, the worker and hardware validation.
- Redistribution permission for the AMD path is not established. OpenBroadcast hosts the public
  Audio Effects runtime anyway, unmodified and under NVIDIA's licence, with questions 2 and 5 open
  ([hosting](#hosting-nvidias-runtimes-on-openbroadcasts-releases)). Video Effects and AR keep
  coming from NVIDIA.

## Consequences for the product

1. The installer can bundle ZLUDA, the translator executable, the HIP runtime, the virtual camera
   and the open models. None of them restrict where they run.
2. NVIDIA's runtimes and `nvdisasm` are not bundled. `nvdisasm` is a developer tool the CUDA EULA
   keeps for internal use.
3. The runtimes' licences permit distribution as part of an application, but only for NVIDIA
   Platforms, and they do not permit distributing the NGC copy at all
   ([hosting](#hosting-nvidias-runtimes-on-openbroadcasts-releases)). Video Effects and AR are
   downloaded from NVIDIA; Audio Effects comes from OpenBroadcast's own package of NVIDIA's public
   runtime.
4. Running NVIDIA's runtimes on AMD hardware is outside the scope NVIDIA licenses them for (2024
   §8.2; current §8.15),
   and the translation and library substitution it relies on are acts the licence prohibits (§8.10,
   §8.11; CUDA §1.2, §2.1). These are contract terms. How far they bind, and where the law
   overrides or limits them, is set out in the
   [legal position](#legal-position-contract-copyright-and-interoperability-law). No setting, consent screen or automation in OpenBroadcast changes them.
5. On a system with an NVIDIA GPU, the NVIDIA backend is within the licence and none of these
   restrictions apply.

## What the setup automates, and what it cannot

The setup does every permitted step itself and keeps the user's part to what only the user can do. Three kinds of limit are kept apart:

- **Licence restrictions** are terms of NVIDIA's licences. No automation, setting or consent in
  OpenBroadcast changes them, and the setup does not pretend otherwise.
- **Technical measures** are checks NVIDIA's software makes. OpenBroadcast does not work around
  them: the project rules forbid it, and whether doing so counts as circumvention in law (DMCA §1201;
  CDPA s296) is open.
- **The user's own acts**: accepting NVIDIA's licence and allowing an installer to change the
  system are decisions only the user can make.

OpenBroadcast is also meant to be self-contained, needing no administrator rights and making no machine-wide changes where that can be avoided. The Video Effects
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
| Audio Effects runtime, any GPU (the default) | Downloads OpenBroadcast's package of NVIDIA's unmodified public 1.6.1.2 runtime from OpenBroadcast's release over HTTPS, with no account and no key, and checks its pinned SHA-256; shows NVIDIA's licence from it (`EULA.txt`, the text NVIDIA's installer shows, checked against its pinned SHA-256); once the user accepts, takes every library, model and licence document out of it, each against NVIDIA's pinned SHA-256 and size, into the user's own folder; deletes the package. No installer, no administrator rights ([nvidia-runtimes.md](nvidia-runtimes.md#audio-effects-openbroadcasts-package-any-gpu)) | **User's act**: accepting NVIDIA's licence. **Licence restriction** on an AMD GPU: §8.15 (2024 §8.2). Whether hosting it is within NVIDIA's distribution grant is open (questions 2 and 5) |
| Audio Effects runtime, when OpenBroadcast's package cannot be downloaded | Says why and asks the user what to do instead: NGC (next row), NVIDIA's installer on an NVIDIA RTX GPU (row after), or nothing. It never chooses for the user | **User's act**: the choice |
| Audio Effects runtime from NGC (only when the user chooses it) | Asks for the user's NGC API key, sent only to `api.ngc.nvidia.com` and never saved. Downloads NVIDIA's 1.6.1.7 package from NGC and checks its pinned SHA-256; shows the licence it carries (NVIDIA's PDF, checked against its pinned SHA-256); once the user accepts, takes the runtime's libraries out of the package and the models from NGC's model files (each against its pinned SHA-256, which NGC's own listing must also match) into the user's own folder; deletes the package. No installer, no administrator rights ([nvidia-runtimes.md](nvidia-runtimes.md#audio-effects-from-nvidias-ngc-catalog-the-fallback)) | **Acquisition condition**: an NGC account entitled to NVIDIA's Maxine resources (a free NVIDIA Developer Program account was entitled to the runtime and the models used, December 2026; Studio Voice models answer 402 without NVIDIA AI Enterprise). **User's act**: the key, and accepting NVIDIA's licence. **Licence restrictions**: §8.2; Developer Program use is for evaluation, development and testing (Product-Specific Terms §1.2.6). No technical measure is involved: NGC's packages make no GPU check |
| Audio Effects runtime through NVIDIA's installer (NVIDIA RTX GPU, only when the user chooses it) | Downloads NVIDIA's installer, checks its pinned SHA-256 (again just before it starts) and starts it; then finds, proves and saves what it installed | **User's act**: NVIDIA's installer shows NVIDIA's licence and asks Windows for permission; the user accepts both. The setup never runs an installer silently, and never on a GPU it refuses |
| Audio Effects runtime already on the computer | Finds and proves a copy on the computer or on a USB drive | none beyond the licence restriction above |
| nvdisasm (AMD GPUs) | Downloads NVIDIA's public archive, checks its pinned SHA-256, keeps `nvdisasm.exe` and `LICENSE` | **Licence restriction**: CUDA EULA §1.2, §2.1 (above). No technical measure is involved: the archive is a plain zip, served without an account |
| AMD's HIP runtime | Downloads, checks and unpacks it | none (MIT family) |
| AMD's GPU driver | Detected; installing it is AMD's own installer's job | user's act |

Step-by-step instructions for each component the setup cannot acquire, Audio Effects on an AMD GPU
in particular, are in [nvidia-runtimes.md](nvidia-runtimes.md).

On an NVIDIA GPU every step is within NVIDIA's licence. On an AMD GPU the downloads and the
unpacking work, but running NVIDIA's runtimes there remains outside the licence (item 4 above).
The setup says so before it downloads anything, in plain terms, and leaves the decision to the user.
