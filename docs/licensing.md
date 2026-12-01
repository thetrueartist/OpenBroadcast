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
| NVIDIA Audio/Video Effects and AR runtimes, their models and the TensorRT, cuBLAS, cuFFT and NVRTC libraries inside them | **no** (§8.5) | the files are public on NVIDIA's download server | **yes**: see below |
| `nvdisasm` (CUDA Toolkit) | **no** (not in Attachment A; developer tools are "for your internal use only") | the archive is public on NVIDIA's server | **yes**: see below |
| 7-Zip | yes (LGPL-2.1; the unRAR restriction does not apply to the 7z code we would use) | yes | none; only needed to unpack NVIDIA's installers, which raises the question below |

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

The installer enforces the GPU requirement itself: `AudioFXSDK.nvi` loads `AudioFXSDKExt.dll` and
carries the message "… is not supported on your existing GPU. An RTX enabled GPU is needed for this
SDK to install." The hardware test does not run the installer; it unpacks the installer's archive
with 7-Zip, which never reaches that check.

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

How the wizard handles item 3 is the project owner's decision; see "Open decision" in `AGENTS.md`.
Until it is made, the application does not download or unpack NVIDIA's runtimes automatically.
