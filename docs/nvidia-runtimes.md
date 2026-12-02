# Getting NVIDIA's runtimes onto your computer

OpenBroadcast's setup (Components page, **Set up automatically**) acquires everything it is
permitted to acquire on its own. This page covers the rest: exactly what to do for each NVIDIA
component the setup cannot get for you, and how to check that OpenBroadcast has accepted it. Why each
limit exists is in [licensing.md](licensing.md) ("What the setup automates, and what it cannot").

## What the setup does by itself

| Component | NVIDIA GPU | AMD GPU |
|---|---|---|
| AMD HIP runtime | not needed | downloaded and unpacked |
| nvdisasm | not needed | downloaded from NVIDIA; `nvdisasm.exe` and its licence kept |
| Video Effects 0.7.6 | NVIDIA's installer downloaded and opened | NVIDIA's installer downloaded and opened |
| AR 0.8.7 | NVIDIA's installer downloaded and opened | NVIDIA's installer downloaded and opened |
| Audio Effects 1.6.1.2 | NVIDIA's installer downloaded and opened | **not possible**: see below |

Each NVIDIA installer shows NVIDIA's licence and asks Windows for administrator permission; accept
both. When an installer closes, the setup finds what it installed and checks it.

## Audio Effects on an AMD GPU

NVIDIA's Audio Effects installer checks for an NVIDIA RTX GPU and stops on any other GPU.
OpenBroadcast does not work around that check. It does use the Audio Effects runtime if a copy is
already on the computer: it finds the copy, checks every file against NVIDIA's 1.6.1.2 Ampere build
and saves the folder. On an AMD GPU it must be the **Ampere** build: ZLUDA presents the GPU to
NVIDIA's runtime as compute capability 8.6, which is what the Ampere models are built for.

Running NVIDIA's runtimes on an AMD GPU is outside NVIDIA's licence (§8.2 of the licence in the
installer), whichever way the files arrive. Whether you do it is your decision; nothing in
OpenBroadcast changes the licence.

### Option A: install it on a PC with an NVIDIA RTX GPU, then copy the folder

Nothing is worked around here: NVIDIA's installer runs, checks the GPU and installs normally.

1. On a Windows PC with an NVIDIA RTX GPU (the Ampere build is made for GeForce RTX 30-series and RTX
   A-series cards; NVIDIA's installer decides whether it accepts another RTX GPU), download
   `2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe` from NVIDIA:
   https://international.download.nvidia.com/Windows/broadcast/sdk/AFX/2025-01-21_NVIDIA_AFX_SDK_Win_v1.6.1.2-GA_Ampere.exe
   (807,453,240 bytes, SHA-256 `731ec874965a5ffe8e1dd1336ffbee98f2d191f241ff63e219041ed9e4d76d7a`).
2. Run it and accept NVIDIA's licence. It installs to
   `C:\Program Files\NVIDIA Corporation\NVIDIA Audio Effects SDK`.
3. Copy that whole folder, including its `models` subfolder (about 1.5 GB), to the AMD PC, for
   example as `C:\maxine\afx-ampere`. The setup looks there, in Downloads, on the Desktop and in
   Documents (up to four folders deep) without being asked. After checking it, the setup copies the
   checked files into OpenBroadcast's own folder (`%LOCALAPPDATA%\OpenBroadcast\runtimes\afx`, about
   1.5 GB more) and uses that copy: a folder such as `C:\maxine` can be changed by every user of the
   computer, so DLLs are never loaded from it. You can delete your copy afterwards.
4. On the AMD PC, open OpenBroadcast and go to **Settings › Effects engine › Compatibility setup ›
   Run setup…**, then go to the Components page. If the folder is somewhere else, click **Choose…**
   in the NVIDIA Audio Effects row and pick the folder that contains `NVAudioEffects.dll`.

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

Only from folders no other standard user of the computer can change: Program Files (where NVIDIA's
installers put the runtimes) and OpenBroadcast's own folder in your profile. A runtime found or
chosen anywhere else is checked and then copied there; a folder set by an older version that is not
in one of those places is not used until the setup has checked and copied it, and the effect says
so.

## Video Effects and AR by hand

**Set up automatically** does this for you. To do it yourself instead, download and run NVIDIA's
installers, accept the licence, then run the setup again:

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

## Why OpenBroadcast does not fetch Audio Effects some other way

- **NVIDIA Broadcast** (the application) does not contain the Audio Effects runtime: its models
  arrive through the NVIDIA driver's NGX service, which needs an NVIDIA GPU and driver.
- **A cloud machine or CI runner** without an NVIDIA RTX GPU meets the same installer check, and
  unpacking the installer there is the same act as unpacking it locally.
- **Hosting the files** anywhere OpenBroadcast or its CI can reach them (a release, an artifact, a
  mirror) would redistribute NVIDIA's software, which NVIDIA's licence does not allow (§8.5).
