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
| NVIDIA Audio/Video Effects and AR runtimes, their models and the TensorRT, cuBLAS, cuFFT and NVRTC libraries inside them | **no** (§8.5) | NVIDIA's own installers, from NVIDIA's public download server, started for the user (below) | **yes**: see below |
| `nvdisasm` (CUDA Toolkit) | **no** (not in Attachment A; developer tools are "for your internal use only") | yes: NVIDIA's public archive, from which the setup keeps `nvdisasm.exe` and its `LICENSE` | **yes**: see below |
| 7-Zip | not used by the application | n/a | none |

## NVIDIA's runtimes: what the licence says

The licence inside each runtime installer (and accepted by whoever installs or uses it) says:

- **§8.2** "NVIDIA proprietary software governed by this Agreement (such as drivers, CUDA and
  TensorRT software) is licensed only to run on NVIDIA Platforms." An NVIDIA Platform is "a system
  with NVIDIA GPUs or NVIDIA CPUs" (§17.26). Running the runtimes on a system whose GPU is an AMD
  GPU is outside the licence's scope.
- **§8.4** No reverse engineering, decompiling or disassembling of "Software components provided
  in binary form".
- **§8.10** No replacing "NVIDIA software components in the Software ... with other software that
  implements NVIDIA application programming interfaces". ZLUDA standing in for the cuBLAS, cuFFT and
  NVRTC libraries the runtime ships is that act.
- **§8.11** No reverse engineering, decompiling or disassembling "any portion of the output
  generated using the NVIDIA proprietary software for the purpose of translating such output
  artifacts to target a non-NVIDIA Platform". Translating the runtime's SASS for an AMD GPU is that
  act.
- **§8.5** No copying, distribution or sublicensing except as granted; no grant to distribute
  applies to us.
- **§15** Governed by Delaware and US federal law, Santa Clara County courts.

The Audio Effects installer enforces the GPU requirement itself: `AudioFXSDK.nvi` loads
`AudioFXSDKExt.dll` and carries the message "… is not supported on your existing GPU. An RTX enabled
GPU is needed for this SDK to install." The Video Effects 0.7.6 and AR 0.8.7 installers are NSIS
installers whose scripts (read from the installers' own headers) contain no GPU check: they show
NVIDIA's licence, copy the files to `Program Files\NVIDIA Corporation\NVIDIA Video Effects` (or
`NVIDIA AR SDK`), record `Install_Dir` under `HKLM\Software\NVIDIA Corporation\<name>` and an
uninstall entry, and run `setpaths.exe` to add the folder to the system path. The application does
not unpack any of these installers. The developer test tools in `compat/` (`setup_amd_test.py`,
`video_matrix.py`) do unpack them with 7-Zip, which never reaches the Audio Effects installer's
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
2. NVIDIA's runtimes and `nvdisasm` cannot be bundled. Their publisher serves them publicly, so a
   download on the user's machine is technically possible.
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

| Step | What the setup does | Limit |
|---|---|---|
| Find NVIDIA's runtimes | Looks where NVIDIA's installers put them (registry, the variables they set, Program Files), in folders set for OpenBroadcast, in the folders the compatibility test tools lay out, and a few levels into Downloads, Desktop and Documents | none |
| Prove they are NVIDIA's | Every library and model is compared with the SHA-256 of the file NVIDIA's pinned installer installs (`openbroadcast/setup/nvidia_runtimes.json`, hashes only); only a build that matches file by file is used | none |
| Configure | Saves each proven folder; nothing for the user to type. NVIDIA's DLLs are loaded only from a folder no other user can change (Program Files, or the user's own OpenBroadcast folder): a proven runtime anywhere else is copied there, file by file from the pinned list and hashed again while it is copied, and the copy is used | none |
| Video Effects and AR runtimes | Starts by itself on the Components page (the page before says what it will download and what NVIDIA's licence says). Downloads NVIDIA's installers from NVIDIA first, checks each one's pinned SHA-256 (again just before it starts) and starts each as soon as it has downloaded, one at a time, while the other downloads continue; then finds, proves and saves what it installed | **User's act**: NVIDIA's installer shows NVIDIA's licence and asks Windows for permission; the user accepts both. The setup never runs an installer silently or accepts a licence on the user's behalf. **Licence restriction** on an AMD GPU: §8.2, §8.10, §8.11 (above) |
| Audio Effects runtime, NVIDIA RTX GPU | As above | **User's act**, as above |
| Audio Effects runtime, any other GPU | Finds and proves a copy already on the computer or on a USB drive; otherwise its effects are reported as unavailable to NVIDIA's engine. NVIDIA documents no way to install the pinned 1.6.1.2 build without an NVIDIA RTX GPU ([nvidia-runtimes.md](nvidia-runtimes.md#is-there-an-nvidia-supported-way-without-an-nvidia-gpu)) | **Technical measure**: NVIDIA's installer refuses the GPU, and OpenBroadcast does not unpack the installer to avoid that check. **Licence restriction**: §8.2 |
| nvdisasm (AMD GPUs) | Downloads NVIDIA's public archive, checks its pinned SHA-256, keeps `nvdisasm.exe` and `LICENSE` | **Licence restriction**: CUDA EULA §1.2, §2.1 (above). No technical measure is involved: the archive is a plain zip, served without an account |
| AMD's HIP runtime | Downloads, checks and unpacks it | none (MIT family) |
| AMD's GPU driver | Detected; installing it is AMD's own installer's job | user's act |

Step-by-step instructions for each component the setup cannot acquire, Audio Effects on an AMD GPU
in particular, are in [nvidia-runtimes.md](nvidia-runtimes.md).

On an NVIDIA GPU every step is within NVIDIA's licence. On an AMD GPU the downloads and the
installers work, but running NVIDIA's runtimes there remains outside the licence (item 3 above).
The setup says so before it downloads anything, in plain terms, and leaves the decision to the user.
