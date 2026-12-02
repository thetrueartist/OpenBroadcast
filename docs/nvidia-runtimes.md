# Getting NVIDIA's runtimes onto your computer

OpenBroadcast's setup acquires everything it is permitted to acquire on its own: on its Components
page it starts by itself, with nothing to press. This page covers the rest: exactly what to do for each NVIDIA
component the setup cannot get for you, and how to check that OpenBroadcast has accepted it. Why each
limit exists is in [licensing.md](licensing.md) ("What the setup automates, and what it cannot").

## What the setup does by itself

| Component | NVIDIA GPU | AMD GPU |
|---|---|---|
| AMD HIP runtime | not needed | downloaded and unpacked (skipped when AMD's HIP SDK is installed) |
| nvdisasm | not needed | downloaded from NVIDIA; `nvdisasm.exe` and its licence kept |
| Video Effects 0.7.6 | NVIDIA's package downloaded, NVIDIA's licence shown, runtime unpacked | the same |
| AR 0.8.7 | NVIDIA's package downloaded, NVIDIA's licence shown, runtime unpacked | the same |
| Audio Effects | OpenBroadcast's package of NVIDIA's public 1.6.1.2 runtime downloaded from OpenBroadcast's releases, NVIDIA's licence shown, runtime unpacked (see below) | the same |

**Video Effects and AR: no installer, no administrator rights.**
1. The setup downloads NVIDIA's own packages (2.1 GB) and checks their SHA-256.
2. It shows you the licence they carry, the same text NVIDIA's installer would show. Both packages
   carry the same licence, so you accept it once.
3. Once you accept, it unpacks only the runtime's libraries, models and licence documents into
   OpenBroadcast's own folder (`%LOCALAPPDATA%\openbroadcast\runtimes\vfx` and `...\ar`, 3.1 GB
   together), checking every file against NVIDIA's pinned hashes.
4. It deletes the downloaded packages.

Nothing goes into Program Files or the registry, and nothing asks Windows for permission. To remove
the runtimes, delete those folders. If you decline the licence, nothing is set up from those
packages.

The downloads continue meanwhile (HIP is 3.2 GB and needs no one). **Stop** pauses; the downloads
resume where they stopped when you press **Set up automatically** or open the setup again.

After an update from an older version, the setup opens once more by itself if NVIDIA's Video Effects
or AR runtime is not set up yet.

## Audio Effects: OpenBroadcast's package (any GPU)

The setup gets Audio Effects from OpenBroadcast's own release, on any GPU, with no NVIDIA account
and no key. NVIDIA's Audio Effects installer is not used: it refuses GPUs other than NVIDIA RTX ones.

**What is in the package.** `openbroadcast-runtime-afx-1.6.1.2-ampere-r1.zip` (1,089,745,092 bytes,
SHA-256 `51b0f6c52883392abda49f9b53b9dfde638b30d8d6d58c711bbe66c866011f32`), on the release
[`runtime-afx-1.6.1.2-ampere-r1`](https://github.com/thetrueartist/OpenBroadcast/releases/tag/runtime-afx-1.6.1.2-ampere-r1):
- NVIDIA's public Audio Effects 1.6.1.2 runtime (Ampere build): its 7 libraries and 11 models, each
  byte-identical to the file NVIDIA's installer (`2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe`)
  installs, under the same name;
- NVIDIA's licence: `EULA.txt` (the text NVIDIA's installer shows), the two PDFs, and
  `ThirdPartyLicenses.txt`;
- `NOTICE.txt` and `package.json` (every file's SHA-256).

`scripts/runtime_package.py` makes it from NVIDIA's pinned installer, reproducibly (the same bytes
every time), and the Runtime package workflow makes, checks and publishes it.

**What the setup does.**
1. Downloads the package over HTTPS (resuming an interrupted download) and checks its pinned
   SHA-256 (`openbroadcast/setup/nvidia_runtimes.json`).
2. Shows NVIDIA's licence from it, checked against its pinned SHA-256. It is the agreement the Video
   Effects and AR packages carry, so you accept it once for all three.
3. Once you accept, takes every library, model and licence document out of it, each checked against
   NVIDIA's pinned SHA-256 and size, into `%LOCALAPPDATA%\openbroadcast\runtimes\afx`.
4. Checks the folder again and deletes the package.

No installer, no administrator prompt, nothing machine-wide.

**Without the window.** `OpenBroadcastCLI.exe --setup-runtime afx` (in the install folder) does the
same steps in a terminal: it shows NVIDIA's licence and sets Audio Effects up only once you type
`accept`. It never turns to NGC or NVIDIA's installer by itself.

**If the package cannot be downloaded** (no connection, or GitHub unreachable), the setup says why
and asks what to do: get Audio Effects from NVIDIA's NGC catalog with your own key (below), open
NVIDIA's installer (NVIDIA RTX GPUs only), or leave Audio Effects out and run the setup again later.
It never switches by itself.

## Audio Effects from NVIDIA's NGC catalog (the fallback)

NVIDIA distributes Audio Effects through its **NGC catalog**, as a ZIP and model files with no
installer and no GPU check, to signed-in NVIDIA accounts. The setup offers it only when
OpenBroadcast's package cannot be downloaded.

### What you do

1. Sign in at https://ngc.nvidia.com with an NVIDIA account. A free NVIDIA Developer Program account
   is enough for the effects OpenBroadcast uses.
2. Open Setup (or Account Settings) › API Keys and choose **Generate Personal Key**, with the NGC
   Catalog service.
3. When the setup offers NGC, paste the key.
4. Accept NVIDIA's licence when it is shown. Video Effects, AR and Audio Effects carry the same
   agreement, so you accept it once.

### What the setup then does

1. Downloads NVIDIA's package (`2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.7-GA.zip`, 697 MB) from NGC and
   checks its SHA-256.
2. Takes only the runtime's libraries and NVIDIA's licence documents out of it.
3. Downloads the three Ampere models OpenBroadcast uses (denoiser, dereverb, dereverb+denoiser,
   48 kHz) from NGC's model files.
4. Checks every file against its pinned SHA-256, puts the runtime in
   `%LOCALAPPDATA%\openbroadcast\runtimes\afx` and deletes the package.

There is no installer, no administrator prompt and nothing machine-wide. The key goes only to NVIDIA
(`api.ngc.nvidia.com`); the files themselves come from NVIDIA's file servers through short-lived
signed links, without the key. It is used for that setup only and never saved.

**Why 1.6.1.7.** It is NVIDIA's NGC build of the same release as the pinned installer build
(1.6.1.2, both dated 2025-01-21), and everything the translator works on is unchanged:
- All six CUDA and TensorRT libraries and all three models are **byte-identical** to 1.6.1.2's.
  NGC lists the same SHA-256 for the models.
- Only `NVAudioEffects.dll` differs. Its API is the same (same exports and imports).
- Its one SASS-only GPU module, the translator's part, is byte-identical to 1.6.1.2's. All its other
  GPU code ships as PTX, which ZLUDA compiles itself.

### What was checked offline (no GPU)

1. **Mock driver.** NVIDIA's 1.6.1.7 runtime ran under the mock CUDA driver for denoiser, dereverb
   and dereverb+denoiser at 48 kHz. Each loaded its model and processed the whole sample.
2. **ZLUDA PTX compile.** Every module those runs loaded and used: 34 PTX modules compiled with
   ZLUDA's compiler for gfx1201.
3. **Translator.** 102 SASS-only modules translated fully by the pinned translator, then compiled
   for gfx1201.
4. **The `%envreg` modules.** Two new PTX modules in 1.6.1.7 (`audioNormKernel`, `CrossFadeKernel`)
   use `%envreg`, cooperative-groups grid sync that ZLUDA does not support yet. None of the three
   effects loads or launches them.
5. **Not covered:** the new `denoiser_v2` model did not load in NVIDIA's demo. It probably needs its
   own effect setting, and it is not set up.

This is offline evidence. It is not validation on an AMD GPU.

**Studio Voice.** NGC refuses its models to an account without NVIDIA AI Enterprise (HTTP 402,
"Payment Required"), so it is not set up.

**Licence and terms.** The package's licence is NVIDIA's Software License Agreement (v. June 5,
2024) with the Product-Specific Terms for NVIDIA AI Products (v. June 13, 2024). That is the same
agreement, and the same PDF byte for byte, as the Video Effects and AR packages carry. Software
NVIDIA provides through its Developer Program is licensed "solely for internal evaluation,
development or test purposes" and not for production (§1.2.6 of the Product-Specific Terms). NVIDIA
AI Enterprise covers production use. Running NVIDIA's runtimes on an AMD GPU is outside the licence
(§8.2), whichever way the files arrive; whether you do it is your decision.

### A copy already on the computer

The setup also uses an Audio Effects runtime already on the computer. It finds the copy, checks every
file against either pinned build (1.6.1.2 from the installer, or 1.6.1.7 from NGC) and saves the
folder. On an AMD GPU it must be the **Ampere** build: ZLUDA presents the GPU to NVIDIA's runtime as
compute capability 8.6, which is what the Ampere models are built for.

### Option A: install it on a PC with an NVIDIA RTX GPU, then copy the folder

Nothing is worked around here: NVIDIA's installer runs, checks the GPU and installs normally.

1. On a Windows PC with an NVIDIA RTX GPU (the Ampere build is made for GeForce RTX 30-series and RTX
   A-series cards; NVIDIA's installer decides whether it accepts another RTX GPU), download
   `2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe` from NVIDIA:
   https://international.download.nvidia.com/Windows/broadcast/sdk/AFX/2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe
   (807,453,240 bytes, SHA-256 `731ec874965a5ffe8e1dd1336ffbee98f2d191f241ff63e219041ed9e4d76d7a`).
2. Run it and accept NVIDIA's licence. It installs to
   `C:\Program Files\NVIDIA Corporation\NVIDIA Audio Effects SDK`.
3. Copy that whole folder, including its `models` subfolder (about 1.5 GB), to a USB drive, then
   plug the drive into the AMD PC (or copy the folder anywhere in Downloads, on the Desktop, in
   Documents, or to the root of a drive, such as `D:\NVIDIA Audio Effects SDK`). The setup looks in
   all of those places without being asked: USB drives up to two folders deep, your own folders up
   to four. After checking it, the setup copies the
   checked files into OpenBroadcast's own folder (`%LOCALAPPDATA%\OpenBroadcast\runtimes\afx`, about
   1.5 GB more) and uses that copy: a folder such as `C:\maxine` can be changed by every user of the
   computer, so DLLs are never loaded from it. You can delete your copy afterwards.
4. On the AMD PC, open OpenBroadcast and go to **Settings › Effects engine › Compatibility setup ›
   Run setup…**, then go to the Components page. If the folder is somewhere else, click **Choose…**
   in the NVIDIA Audio Effects row and pick the folder that contains `NVAudioEffects.dll`. Once the
   row shows it as verified, the USB drive is no longer needed.

The PC in step 1 can be any Windows PC with an NVIDIA RTX GPU that you may use: a second computer,
a friend's, or a rented cloud Windows machine with an NVIDIA GPU (NVIDIA's installer decides which
GPUs it accepts; NVIDIA lists GeForce RTX 2060, Quadro RTX 3000, TITAN RTX or higher for its
Broadcast redistributables). Copying the folder to your own AMD PC is your act, and the licence
point above applies to it.

### Option B: the developer test tool

This repository's hardware-test tooling (kept for development and testing) prepares the same
folder without running NVIDIA's installer: `compat/setup_amd_test.py` downloads NVIDIA's pinned
installers and unpacks them with 7-Zip, so NVIDIA's GPU check and licence screen are not shown (the
licence still applies; it ships inside the installer). It needs a checkout of this repository,
Python 3.10 or newer with NumPy and SciPy, and 7-Zip. From the checkout:

```bash
python compat\setup_amd_test.py --dir C:\maxine --no-index --patched-zluda "%LOCALAPPDATA%\Programs\OpenBroadcast\_internal\compat\zluda"
```

That path is the ZLUDA of an OpenBroadcast installed for your user only (the default); for an
installation for all users it is `C:\Program Files\OpenBroadcast\_internal\compat\zluda`.
It writes `C:\maxine\afx-ampere` (and an Ada build and NVIDIA's MIT-licensed sample, which the app
does not need) and prints the hardware-test command lines without running them. If you ran it for
an earlier hardware test, the folder is already there. Then do step 4 of option A.

### Checking the result

The NVIDIA Audio Effects row on the Components page says one of:

| Row | Meaning | What to do |
|---|---|---|
| ✔ 1.6.1.2 (Ampere), every file verified | Every library and model is NVIDIA's own, unchanged | nothing |
| ✔ … Models missing from it: … | The runtime is right but some models are absent; their effects cannot use NVIDIA's engine | copy the whole `models` folder again |
| ✖ not used: N file(s) differ from NVIDIA's 1.6.1.2 build | A different build (Ada, Turing, Blackwell) or changed files | use the Ampere build |
| ✖ not used: signed by NVIDIA, but not one of the NVIDIA builds OpenBroadcast checks file by file | Another NVIDIA release. Only its main library's signature could be checked, not the other libraries beside it, so it is not used | use the 1.6.1.2 Ampere build |
| ✖ not used: not a pinned NVIDIA build and not confirmed as NVIDIA's | Not NVIDIA's files, or the signature check failed | obtain the files again from NVIDIA |

### Where OpenBroadcast loads NVIDIA's runtimes from

Only from folders no other standard user of the computer can change: OpenBroadcast's own folder in
your profile (where the setup unpacks Video Effects and AR) and Program Files (where NVIDIA's
installers put the runtimes). A runtime found or
chosen anywhere else is checked and then copied there; a folder set by an older version that is not
in one of those places is not used until the setup has checked and copied it, and the effect says
so.

## Video Effects and AR by hand

The setup does this for you, without running these installers. If you install them yourself
instead (they ask for administrator rights and install into Program Files), run the setup again
afterwards and it finds and checks what they installed:

| Runtime | Installer | Size, SHA-256 | Installs to |
|---|---|---|---|
| Video Effects 0.7.6 | https://international.download.nvidia.com/Windows/broadcast/sdk/VFX/nvidia_video_effects_sdk_installer_v0.7.6_ampere.exe | 775,486,112 bytes, `93bdf4ffec7c393037936349678d1864897fef45d7ba2ab81d4b1563e1328512` | `C:\Program Files\NVIDIA Corporation\NVIDIA Video Effects` |
| AR 0.8.7 | https://international.download.nvidia.com/Windows/broadcast/sdk/AR/nvidia_ar_sdk_installer_v0.8.7_ampere.exe | 1,344,314,200 bytes, `2d237da124116a7f4d7b9ed95623a26eaafb6a99b692a6e4c2b41e143f2fd633` | `C:\Program Files\NVIDIA Corporation\NVIDIA AR SDK` |

Folders the developer tool `compat/video_matrix.py` prepared (`C:\maxine\video\vfx`,
`C:\maxine\video\ar`) are found and checked the same way.

## nvdisasm by hand

Only if the automatic download cannot reach NVIDIA: download
https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvdisasm/windows-x86_64/cuda_nvdisasm-windows-x86_64-12.6.77-archive.zip
(50,158,269 bytes, SHA-256 `f3e52fc4cb3bab0e097c7f5d1ee19ff90bf40f3304aef02281dfde989b5d008c`), open
it in Explorer, copy `bin\nvdisasm.exe` anywhere, and pick it with **Choose…** in the nvdisasm row.
An installed CUDA Toolkit's `nvdisasm.exe` is found automatically, but the translator is validated
with 12.6.77.

## Is there an NVIDIA-supported way without an NVIDIA GPU?

Yes, through NGC; see "Audio Effects from NVIDIA's NGC catalog" above. (OpenBroadcast's own
package, the default, is not an NVIDIA channel.) NVIDIA's 1.6.1.2 installer has no
supported way around its GPU check: NVIDIA documents no option for it, and the installer options
NVIDIA does document (`-s`, `-n`, extracting with 7-Zip) are for the CUDA Toolkit and the display
driver. But NVIDIA's NGC catalog (`nvidia/maxine/maxine_windows_audio_effects_sdk`) carries every
Windows Audio Effects release from 1.6.0 to 3.0.0 as a ZIP, with models as separate NGC model files.
Downloading them needs an NGC API key and an entitled account, not a GPU: the documentation says
"The machine used for downloading features does not require GPUs".

| NGC version | Package | Status in OpenBroadcast |
|---|---|---|
| 1.6.1 | `..._v1.6.1.7-GA.zip`, 697 MB | **used**; libraries and models identical to the pinned 1.6.1.2 build except `NVAudioEffects.dll` (above) |
| 1.7.0, 2.0.0, 2.1.0 | about 1 GB each | not assessed yet |
| 3.0.0 | `..._Core_v3.0.0.51_x64.zip`, 1.0 GB; models renamed per feature | not assessed yet; adds Studio Voice Low Latency and Speaker Focus, drops echo cancellation |

A newer version would be pinned and validated separately before use: its own file list, a mock-driver
census of every module it loads, translation and gfx1201 compiles. Studio Voice in any version needs
an account entitled to it (NGC answers 402 otherwise).

