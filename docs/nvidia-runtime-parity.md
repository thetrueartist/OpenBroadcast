# NVIDIA Broadcast parity on AMD: NVIDIA's own runtimes

This document tracks how much of NVIDIA Broadcast can run on an AMD GPU (target: RX 9070 XT,
gfx1201) **using NVIDIA's original runtimes and models**, through ZLUDA and this project's
load-time SASS translator.

It is separate from [FEATURE_PARITY.md](FEATURE_PARITY.md), which describes OpenBroadcast's own
replacement implementations (open models and DSP). Those do not count here: nothing in this
document is satisfied by a replacement model, and no row is marked done because something looks
similar.

## Evidence levels

| level | meaning |
|---|---|
| **S** static | read from the binaries: exports, sections, symbols, strings |
| **M** mock | NVIDIA's unmodified runtime ran against this project's mock CUDA driver under Wine. NVIDIA's loader, model decryption, TensorRT deserialisation and the processing loop ran for real; GPU kernels did **not** run, so outputs are meaningless |
| **C** compiles | every GPU module the run loaded (PTX as shipped, or SASS translated by this project) compiled to a gfx1201 code object with ZLUDA's compiler |
| **V** validated | an instruction or construct gives bit-identical results to NVIDIA's own PTX and to an independent NumPy model on this project's own CUDA kernels (in an interpreter, not on a GPU) |
| **X** executed on a CPU | NVIDIA's unmodified runtime ran against the mock driver in its executing mode (`compat/mockcuda`, "Executing mode"): every kernel it launched was built as the patched ZLUDA builds it (the translator, ZLUDA's compiler and GPU library) and then run on a CPU from ZLUDA's LLVM IR, and the output was right. AMD's runtime, the amdgcn code and the GPU are not in the path |
| **Z** ZLUDA, HIP mocked | the ZLUDA build and the translator build that ship, unchanged, ran under NVIDIA's unmodified runtime against a model of AMD's HIP runtime written from its source (`compat/mockhip`): every code object ZLUDA built held every kernel NVIDIA's runtime asked for, and no call was one hipamd 7.1 refuses or does not survive. No kernel runs, so there is no output to judge |
| **H** hardware | ran on an AMD GPU. First hardware run: RX 9070 XT (gfx1201), OpenBroadcast 1.1.6, 2 December 2026; the first with NVIDIA's video and AR models: 1.1.19, 14 December 2026 ("Hardware run of 1.1.19"). Each row says what was judged: audio against the clean reference, video and AR so far for running without error with well-formed output. Nothing has yet been compared with NVIDIA's own output on an NVIDIA GPU. |

Offline compilation, mock runs, CPU execution and interpreter validation are not evidence that
anything runs on AMD hardware. **X** and **Z** exist to find defects before a build reaches a GPU:
together they run everything above AMD's runtime, once for its results and once as shipped. Parity is not claimed for any feature until it reaches **H** and its output is
compared numerically with NVIDIA's own (see "Hardware validation" below).

## Which runtimes

NVIDIA Broadcast 2.3 does not ship its AI runtimes or models: its installer fetches them per GPU
through the driver's NGX over-the-air service, which only NVIDIA's driver provides and which has no
public interface [S]. The closest runtimes that are publicly downloadable from NVIDIA's Broadcast
download page are the Maxine SDK redistributables, used here unmodified:

| runtime | version | build | contents [S] |
|---|---|---|---|
| Audio Effects (AFX) | 1.6.1.2 | Ampere | denoiser, dereverb, dereverb_denoiser (16 and 48 kHz), superres 8→16 and 16→48 kHz |
| Video Effects (VFX) | 0.7.6 | Ampere | GreenScreen (4 modes), BackgroundBlur, Denoising, SuperRes, ArtifactReduction, Upscale, Transfer |
| Augmented Reality (AR) | 0.8.7 | Ampere | FaceBoxDetection, LandmarkDetection, Face3DReconstruction, BodyDetection, BodyPoseEstimation, GazeRedirection, FaceExpressions |

Ampere builds are used because their prebuilt TensorRT engines carry sm_86 code, the architecture
the translator handles. These versions are not necessarily the ones Broadcast 2.3 receives, so
even full support for them is parity with NVIDIA's public runtimes, not with Broadcast 2.3's
exact binaries.

## Feature matrix

"GPU code" counts what the mock run loaded: modules compiled for gfx1201 out of modules loaded,
and SASS-only kernels translated out of those the run used.

| Broadcast feature | NVIDIA component (public) | mock run [M] | GPU code [C] | hardware [H] | open issues |
|---|---|---|---|---|---|
| Microphone noise removal | AFX denoiser_48k | whole file processed | 50/50 modules; 37/37 kernels | **RX 9070 XT (1.1.19): ran.** SI-SDR against the clean speech 5.0 → 13.8 dB; the noise in the pauses −32.4 → −68.1 dBFS. Earlier: RX 9070 XT (1.1.8): `NvAFX_Load` reported FAILED: `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES, 71680)` was refused | its kernels ask for more shared memory in a block than an AMD GPU's 64 KiB; 1.1.10 launches such kernels with that memory in global memory (ZLUDA patch 0003), checked without a GPU only |
| Speaker noise removal | AFX denoiser_48k on the speaker route | as above | as above | not tested | routing is the application's job (see below) |
| Room echo removal | AFX dereverb_48k | whole file processed | 48/48; 38/38 | **RX 9070 XT (1.1.19): ran.** SI-SDR −11.3 → −10.3 dB; the pauses −42.1 → −59.7 dBFS. Earlier: **RX 9070 XT: ran.** Against the same reverberant input (both aligned with the clean speech): SI-SDR −10.3 dB vs −11.3 dB, pause floor −59.7 vs −42.2 dBFS (17.5 dB less reverberation); output finite; 76 ms output delay | not yet compared with NVIDIA's output on an NVIDIA GPU |
| Noise and echo removal | AFX dereverb_denoiser_48k | whole file processed | 44/44; 31/31 | **RX 9070 XT (1.1.19): ran**, alone and through the app's audio chain (one model for both effects; 4.3 ms at the 99th percentile for a 10 ms block). SI-SDR −12.6 → −10.9 dB; the pauses −30.6 → −59.4 dBFS. Earlier: RX 9070 XT (1.1.8): the worker crashed (access violation) at the launch of a kernel that asks for 81,920 bytes of shared memory | its kernels ask for more shared memory in a block than an AMD GPU's 64 KiB; 1.1.10 launches such kernels with that memory in global memory (ZLUDA patch 0003), checked without a GPU only |
| Studio Voice | none public | - | - | - | **not available**: no Studio Voice model in any public AFX package |
| Audio super resolution (not a Broadcast feature) | AFX superres_16kto48k | stops in initialisation (NULL call after the driver's integrity check) | 34/34 of what loaded; 18/18 kernels | not tested | the crash needs a backtrace; the 10 kernels refused before were `__sinf` misread as a MUFU refinement and the `-ftz` division slow path, both handled now |
| Background removal | VFX GreenScreen, modes 0-3, + NvCVImage_CompositeOverConstant | runs, compositing included | mode 0 52/52, 14/14; mode 1 67/67, 22/22; mode 2 53/53, 14/14; mode 3 65/65, 20/20; with compositing 53/53, 14/14 | RX 9070 XT (1.1.19): GreenScreen mode 0 **ran** (a well-formed matte at 1280×720; not compared numerically). The compositing was not reached: the check before it failed in the application (next row). Earlier: RX 9070 XT (1.1.8): GreenScreen's matte ran; compositing not tested | the matte has not been compared with NVIDIA's output on an NVIDIA GPU |
| Background replacement | GreenScreen + NvCVImage_Composite | runs, compositing included | 53/53, 14/14 (the compositing kernel, `CompositeRGBu8Gpu`, ships as PTX in its own module) | not tested | NVIDIA's CPU compositing computes exactly round((frame·m + background·(255 − m)) / 255): 0 difference from the harness's formula over 70,622 soft-edge pixels under the mock. On hardware the GPU kernel is checked against that formula and against NVIDIA's CPU result |
| Background blur | VFX BackgroundBlur (+ GreenScreen mask) | runs | 4/4 (PTX only) | RX 9070 XT (1.1.19): failed in the application, not in NVIDIA's runtime or the translation: the app set a model folder on BackgroundBlur, which has no model (NvCV −2). Corrected in 1.1.20; found here by running the application itself offline (`compat/mockcuda/exec/run_app.py`). | |
| Video noise removal | VFX Denoising | runs | strength 0: 23/23, 9/9; strength 1: 24/24, 10/10 | **RX 9070 XT (1.1.19): ran** (a well-formed 1280×720 picture; not compared numerically). Earlier: RX 9070 XT (1.1.8): `NvVFX_Run` failed (NvCV −26) after a shared-memory size of 81,920 bytes was refused | its kernels ask for more shared memory in a block than an AMD GPU's 64 KiB; 1.1.10 launches such kernels with that memory in global memory (ZLUDA patch 0003), checked without a GPU only |
| Video super resolution | VFX SuperRes / Upscale | runs | SuperRes mode 0: 18/18, 10/10; mode 1: 18/18, 10/10; Upscale: 2/2 (PTX only; its `wmma` and `tld4`, see below) | not tested | Broadcast 2.3's "RTX Video Super Resolution" may use a different (NGX) model; Upscale's texture gather is not checked numerically offline |
| Video artifact reduction | VFX ArtifactReduction | runs | mode 0: 12/12; mode 1: 11/11 (PTX only) | not tested | not a separate Broadcast toggle |
| Auto frame | AR FaceBoxDetection (+ BodyDetection) | runs | FaceBox: 25/25, 2/2; BodyDetection: 31/31, 7/7 (its `red` rewritten) | **RX 9070 XT (1.1.19): FaceBoxDetection ran** (no box, on a test frame that has no face). Earlier: RX 9070 XT (1.1.8): FaceBoxDetection failed (NvCV −26) after a shared-memory size of 73,728 bytes was refused | its kernels ask for more shared memory in a block than an AMD GPU's 64 KiB; 1.1.10 launches such kernels with that memory in global memory (ZLUDA patch 0003), checked without a GPU only; the framing logic is the application's |
| Eye contact | AR GazeRedirection (with LandmarkDetection) | runs | LandmarkDetection: 60/60, 33/33; GazeRedirection: 110/110, 43/43 | **RX 9070 XT (1.1.19): GazeRedirection ran** (a well-formed picture, on a test frame that has no face). | |
| Face expressions / body pose (AR features, not Broadcast toggles) | AR FaceExpressions, BodyPoseEstimation | runs | FaceExpressions: 68/68, 32/32; BodyPoseEstimation: 74/74, 30/30 | not tested | |
| Virtual key light | none public | - | - | - | **not available**: no relighting effect in the public VFX/AR runtimes |
| Low-light enhancement | none public | - | - | - | **not available** |
| Vignette | Broadcast's own shader code | - | the core's own kernels ship PTX (sm_52) [S] | - | the core itself cannot be run (below) |
| Video frame generation | NGX, not public | - | - | - | **not available** |

## Offline runs of 1.1.19 [X] [Z]

What ran end to end without a GPU, on the translator build pinned in 1.1.19 and, for Z, the ZLUDA
build of the 1.1.18 release (the same patches). Inputs: a 1280×720 portrait, NVIDIA's sample
recordings (the first second), 480×270 for SuperRes. X judges the output; Z has none to judge.

| effect | X: kernels executed on a CPU | Z: shipped ZLUDA and translator, HIP mocked |
|---|---|---|
| AFX denoiser_48k | 2,184 kernel runs, 30 graph launches; fan noise in the pauses from −42 to between −60 and −94 dBFS, speech level kept | 50 code objects, 81 kernels found, 2 captures of 84 nodes on one stream, 12 graph launches |
| AFX dereverb_48k | 1,924 kernel runs; the reverberant tail from −32, −36, −41 to −39, −49, −49 dBFS per 100 ms | 48 code objects, 73 kernels, 2 captures of 74 nodes on one stream |
| AFX dereverb_denoiser_48k | 2,080 kernel runs, 30 graph launches of 80 nodes captured on seven streams; noise from −43 to between −54 and −97 dBFS | 44 code objects, 80 kernels, 2 captures of 80 nodes on one stream. The 1.1.17 ZLUDA build: `fatal`, `hipStreamEndCapture` does not return, as on the RX 9070 XT |
| GreenScreen mode 0 | 163 launches; the matte is right (mean 72.45) and the same with and without the shared-memory variants; launches 43 to 102 replayed in the PTX interpreter agree | 56 code objects, 113 kernels, 377 launches (three frames), 3 through the variant |
| GreenScreen + compositing | composite and removal equal the CPU formula exactly (largest difference 0), GPU and CPU paths | 57 code objects, 114 kernels |
| BackgroundBlur | 9 launches; blurred behind NVIDIA's own matte | 4 code objects, 9 kernels |
| Denoising | 38 launches; the picture is right; 34 launches agree with the interpreter | 26 code objects, 52 kernels, 104 launches, 4 through the variant. With the translator of 1.1.18: "TensorRT enqueue failed", four `linkable` kernels not found |
| SuperRes ×2, modes 0 and 1 | 23 launches each; 960×540, sharper than and 33 to 34 dB from a bicubic upscale | 18 code objects, 43 kernels, 23 launches each |
| FaceBoxDetection | one box, on the face | 26 code objects, 43 kernels, 123 launches, 2 through the variant |
| GazeRedirection | 307 launches; 126 landmarks, a gaze vector, the eyes redrawn; the image is identical with the shared memory in the block (limit raised to observe) and in global memory (64 KiB) | 114 code objects, 287 kernels, 142 launches, 4 through the variant. With the translator of 1.1.18: "TensorRT enqueue failed", `linkable` kernels not found |

Three translator defects were found this way and corrected before the release (CHANGELOG, 1.1.19).

What neither covers: AMD's runtime itself beyond the rules its source states, the amdgcn code
generator, real timing and the hardware. X also runs the translator's kernel corpus: 96 of its 103
runs give the expected output. Of the other seven, four also differ on the RX 9070 XT, through
ZLUDA and not through the translation: `directed_conversions` (6 of 3072 in both: NaN to a 64-bit
integer), `f64_min_max` (4 of 1024 in both: ZLUDA leaves double precision flushing denormals, so the
smallest subnormal compares equal to zero), `nan_minmax` (ZLUDA's optimiser makes one instruction
of a flushing and a plain minimum; not the same elements here as on the GPU) and
`sin_after_division` (an approximate sine). The other three are limits of this driver's CPU model:
one rounding mode for single and double precision (`wide_int_conversions`) and the sign of a zero
from a half-precision minimum or maximum (`fz900023`, `fz900027`). The translator's own check on a
CPU (`sasslift cpu-run`) models both and gives 99 of 103.

## Offline runs of 1.1.20 [X] [Z]

Through the application itself this time, not a harness program: its worker process, its bindings
to NVIDIA's libraries, its proxies, the video runner in NVIDIA only mode and the hardware test's
stages, in a Windows Python under Wine (`compat/mockcuda/exec/run_app.py`,
`compat/mockhip/run_zluda.py --app`). The first such run gave the error the RX 9070 XT gave for
background blur (NvCV −2 from `NvVFX_SetString(ModelDir)`), before the correction, and not after.

**X: every kernel executed on a CPU** (the translator build pinned in this release, ZLUDA's compiler
with this release's patches; a 1280×720 portrait):

| call of the application's video proxy | result |
|---|---|
| matte, quality and performance modes | mean 0.284 in both; the quality matte is the harness's of 1.1.19 (72.45 of 255) |
| background blur behind that matte | blurred; a weaker strength gives a different picture and loads nothing again |
| replacement by a picture, removal to a colour | equal to NVIDIA's formula computed on the CPU, every pixel |
| noise removal, strengths 1 and 0 | smoother pictures: 28.0 and 34.7 dB from the input at the effect's second frame, the variance of the Laplacian from 446 to 37 and 154. The effect keeps state from frame to frame: at strength 1 its second frame is 6.9 levels from the input and its fourth 3.4 |
| one pass: matte and blur; matte and replacement; matte and removal with the matte returned | each equal, every pixel, to the separate calls above; the matte the same bytes |
| one pass: noise removal, matte and blur | inside the person equal, to one level, to the same frame of noise removal run alone (the effect's fourth); the background within 1.2 levels of the separate call's blur |

At strength 1 the second frame of noise removal has a pattern four pixels wide, about two levels
deep, where the input is flat (a drawn gradient behind the portrait). It belongs to the start of
the effect's state: by the fourth frame it is a sixth as strong and close to the level of the rest
of the spectrum. Whether an NVIDIA GPU gives the same first frames has not been compared. The
hardware test's export now carries its pictures, so the same frame can be compared between a GPU
and this run.

**Z: this release's ZLUDA build and the pinned translator, AMD's runtime mocked** (no kernel runs,
so no output is judged). One run of the hardware test's stages, the performance stage, the three
audio models, every call of the video and AR proxies and eight sets of effects in the video runner:
13 worker processes, 1,722 code objects, 3,773 kernels looked up, 48,876 launches of 271 kernels,
16 captures (84, 74 and 80 nodes, each on one stream), 396 graph launches. No call that AMD's
runtime refuses or does not survive, and nothing the mock does not model. Every video and AR check
of the hardware test passed, background blur and both compositing calls among them, and every set
of effects reported NVIDIA's engine. The three audio scores cannot pass here: they judge the sound.

* **Translations reused.** With the translator's cache from an earlier run: 1,359 modules asked
  for, none translated again, the translator not started once. GreenScreen's first load took 245 s
  with an empty cache and 2.8 s with it.
* **Compiled modules and their compiler (patch 0010).** The first run with this release's build
  compiled 322 modules although 337 were stored from the build before it; the second compiled none.
  The hash of the compiler's sources is the same from the Windows build and from a Linux one.
* **The launch profile (patch 0009).** Launches in a frame at 1280×720: background blur 116 (106
  kernels and shapes), noise removal 35 (34), eye contact 93 (90). Most are convolutions on 8-bit
  integers written for NVIDIA's tensor cores (`sm80_xmma_*_i8i8_*_tensor16x8x32`). ZLUDA has AMD's
  matrix instructions for them on RX 7000 GPUs only; on an RX 9070 XT each is worked out with
  ordinary instructions and exchanges between lanes. What that costs is for the GPU to say.
* **The application's own time for a frame**, with no kernel run, so without the GPU's part, and
  under Wine: 9 to 13 ms at 720p and 19 to 25 ms at 1080p for one or two video effects, of which
  the worker accounts for 4 to 7 and 8 to 14. The transport between the application and its worker,
  measured natively, takes 1.2 ms a 720p frame and 2.7 ms a 1080p one.

## Offline runs of 1.1.22 [X] [Z]

This release changes ZLUDA's compiler (patch 0012), so the question for NVIDIA's models is what
that does to their code, and whether they still compute the same.

**The compiler, over all of NVIDIA's code.** The 316 modules the three runtimes load, as the
translator gives them to ZLUDA (2,481 kernels), compiled for gfx1201 by the compiler of 1.1.21 and
by this one: all compile with both; 234 give the same GPU code byte for byte; 82 change. The code
is 0.4% larger; the kernels write the mode register 22,070 times in place of 22,739 (28 in place of
252 in one module of 8-bit convolutions), because a `.ftz` conversion between plain operations no
longer switches the mode twice.

**X: every kernel executed on a CPU** from the new compiler's code, and the output compared with
what the same input gave with an earlier compiler: for the video effects the run of 14 December
through the application's worker (the compiler of 1.1.21), for the others the runs of 1.1.19
through the harness programs and NVIDIA's `effects_demo`. Same inputs: the 1280×720 portrait,
480×270 for SuperRes, the first second of NVIDIA's sample recordings.

| what ran | against the earlier compiler's output |
|---|---|
| the application's video proxy: matte (quality and performance), blur at two strengths, replacement, removal, noise removal (strong and weak) | nine pictures, each the same bytes |
| one pass: matte and blur; matte and replacement; matte and removal with the matte returned; noise removal, matte and blur | four pictures and the matte, each the same bytes |
| SuperRes ×2, modes 0 and 1 | both pictures the same bytes |
| FaceBoxDetection, through the application's AR proxy and through the harness | the same box (524.5, 75.0, 218.9, 302.8); the harness's output file the same bytes |
| GazeRedirection (eye contact) | the picture and the file of landmarks, gaze and head pose, each the same bytes |
| Audio Effects: the denoiser, the dereverb and the combined model, by NVIDIA's `effects_demo` (2,184, 1,924 and 2,080 kernel runs) | the three recordings, each the same bytes |

So patch 0012 changes the GPU code of 82 modules and, for these inputs, not one value NVIDIA's
models compute. (A run of two at once in separate Wine prefixes ended one worker with no exit
code: both had written the driver beside the same Windows Python. `run_app.py` now renames it into
place.)

**The translator's corpus executed on a CPU** from ZLUDA's code (its own model of the GPU): 104 of
104 runs as expected with this release's compiler, 101 with that of 1.1.21. The three are the
kernels patch 0012 corrects, and the same three gave those answers on the RX 9070 XT.

**Z: this release's ZLUDA build (thirteen patches) and the pinned translator, AMD's runtime
mocked.** The hardware test's stages, the performance stage with SuperRes, the three audio models,
every call of the video and AR proxies, eight sets of effects in the video runner, and the
application's service: 17 worker processes, 1,888 code objects, 4,090 kernels looked up, 61,768
launches of 271 kernels, 18 captures, 409 graph launches. No call that AMD's runtime refuses or
does not survive, nothing the mock does not model, no translation made again (1,498 reused).
Every step as in the run of the previous build.

* **The service, three processes at once.** A worker each for audio, video and AR, asked for
  noise removal, GreenScreen and face detection at the same moment: each loaded in its own
  process (1.0 to 2.8 s with everything cached), the microphone's 52 blocks during the other two
  loads were all answered, the slowest in 3.2 ms, and no worker was lost. Three processes then use
  the translator's cache and ZLUDA's cache of compiled code together (patch 0013).
* **The performance stage, as the application runs it.** Eye contact beside background blur is
  timed in two worker processes (the report says so); under the mock both run NVIDIA's code and
  every frame is NVIDIA's. What two processes cost on one GPU against one is for the GPU to say:
  1.1.21 measured 53.7 frames a second at 720p in one.
* **The forced global-memory variants (patch 0011).** The translator's corpus with
  `--shared-in-global`: nine of nine forced runs launched their variant. With the build of 1.1.21,
  one of nine.

## Offline runs of 1.1.27 [X]

ZLUDA patch 0014 adds a path for NVIDIA's int8 multiply (`mma.sync` m16n8k32) on RDNA4's matrix
instructions, off unless the setting "RDNA4 matrix instructions" (`ZLUDA_WMMA=1`) is on. Two
questions: with it off, is the compiled code what it was; with it on, do NVIDIA's models compute
the same.

**Off.** The 325 modules of the three runtimes that ZLUDA's hook keeps, as the translator gives
them (the translator does not change), compiled for gfx1201 by ZLUDA without 0014 and with it: all
compile; 324 give the same GPU code byte for byte; the other gives the same assembly, and its
object code differs between two compiles by the compiler without 0014 too (LLVM's code generation
is not the same every time for it). The translator's corpus on a CPU through the new compiler: 104
of 104.

**On.** The 44 modules with the multiply compile. NVIDIA's hot int8 convolution of Denoising
(`..._tilesize256x32x64_stage4_warpsize4x1x1_g1_tensor16x8x32_t1r3s3_linkable...`), one launch of
3,600 blocks on the 720p portrait, executed by the CPU driver from ZLUDA's optimized IR
(`compat/mockcuda`, `EXEC_IR=opt`): every byte of the 479 MiB of memory after it is the same with
the setting on and off, and the same as from the linked IR. Denoising end to end (38 launches, the
int8 modules from optimized IR with the setting on): the picture is the same bytes as without it.
The ten test kernels of `compat/matrix_probe/wmma_check.py` give `mma.sync`'s results lane for lane
and keep cross-lane permutes out of code only some lanes run; seventeen deliberate errors in the pass
each make one of them fail. Both runs above are of the pass as corrected after an independent
review (conversions where only some lanes run, a clearing condition that differs by lane, a block
reached twice from one switch, a multiply in unreachable code).

What the compiled code holds (static counts, gfx1201): in the hot convolution's main loop 4,036
instructions become 726, its 1,024 dot products and 480 lane permutes 32 `v_wmma` and 176 permutes,
its 907 spill accesses 1. This section said that most of the other int8 kernels' loops were a fifth
to a half of what they were, with the conversions outside the loop. That was wrong: the count took
one `v_wmma`, which does the work of 32 dot products, for one of them, and so compared a kernel's
main loop with one of its side loops. Counted by the multiply work a loop does, 1.1.27's loops are
0.20 to 0.29 of the emulation's in Denoising's kernels and in the largest of the others, and 0.63 to
1.05 in most of GreenScreen's, FaceBoxDetection's and GazeRedirection's: those kernels can pass
their loop by when there is nothing to do, and the accumulators were then converted back in every
iteration. 1.1.28 corrects the code (below).

**The hardware test's matrix stage, through the application [X].** The stage as the application
runs it (`app_probe.py --cases matrix`): a worker without the setting and one with it, NVIDIA's
real runtimes, kernels executed by the CPU driver from ZLUDA's optimized IR for the int8 modules.
Denoising at 720p and 1080p, GreenScreen, SuperRes, FaceBoxDetection and GazeRedirection: each
output the same bytes with the setting on and off (558 modules built each way). Audio noise removal
(the denoiser, ten blocks: a block takes about a minute here, `--audio-seconds 0.1`): the same
samples both ways. All seven cases of the stage pass. This run first
compared the plain path with itself: every worker process numbered its build requests from 1 in
one dump folder, so the second worker was given the first one's builds. Each process now has a
folder of its own (`MOCKCUDA_DUMP_PER_PROCESS`, which `run_app.py` sets); the earlier runs of the
application had one worker each and are not affected.

**The released ZLUDA [Z].** 1.1.27's `zluda-openbroadcast-win64.zip`, unchanged, with the pinned
translator under the mock HIP runtime, through the application (`run_zluda.py --app`, every case
and the matrix stage): every step has the outcome it had with 1.1.26's ZLUDA. With the setting on,
39 of the 321 code objects ZLUDA built hold `v_wmma_i32_16x16x16_iu8`; with it off, none do. The
first call of each model with the setting on compiles its int8 modules again (44 s to 182 s here).

## Offline runs of 1.1.28

ZLUDA patch 0015 changes the path of 0014 and nothing else (`compat/zluda-patches/README.md`).

**Off.** The 305 modules that the three runtimes load in the application's own calls and its hardware
test, as the translator gives them, compiled for gfx1201 by 1.1.27's ZLUDA and by this one: the same
assembly for every one. The translator's corpus on a CPU through the new compiler: 104 of 104.

**On.** All 42 of those modules with the int8 multiply compile. Their main loops, in instructions for
each unit of multiply work (one `v_wmma` is 32 dot products) against the emulation's:

| | 1.1.27 | 1.1.28 |
|---|---|---|
| The 11 that 1.1.27 helped, Denoising's convolutions among them | 0.20 to 0.32 | 0.19 to 0.29 |
| The other 31 | 0.63 to 1.05 | 0.21 to 0.54 |

Denoising's hot convolution keeps 1,065 instructions of 4,652 (1.1.27: 1,017), with 112 lane permutes
where it had 176 and the emulation 480. Nine of the 42 still spill in their main loop (Denoising's
256×32×64 convolutions and one other); the emulation spills in 23.
These are counts, not times: the hardware test measures those.

**NVIDIA's models [X].** The hardware test's matrix stage through the application (`app_probe.py --cases
matrix`), with NVIDIA's runtimes unmodified and every kernel executed on a CPU, the int8 modules from
ZLUDA's optimized IR: Denoising at 720p and 1080p, GreenScreen, SuperRes, FaceBoxDetection,
GazeRedirection and audio noise removal. The first output and the second of each (the models carry
state from one to the next) are the same bytes with the setting on and off. That the two ways were
not one: of the 282 builds each worker loaded, 39 differ, and those hold the matrix instruction in
the worker with the setting and in none of the other's.

**The built ZLUDA [Z].** The Windows build from these patches, unchanged, with the pinned translator
under the mock HIP runtime, through the application (`run_zluda.py --app`, every case and the matrix
stage): no call AMD's runtime would refuse or not survive, and every step that 1.1.27's build was run
with has the outcome it had, but for two of the matrix stage's comparisons, which mean nothing where
no kernel is executed. Of the 321 code objects it built, 39 hold `v_wmma_i32_16x16x16_iu8`, the ones
loaded with the setting on.

**Where lanes part.** The twenty test kernels of `compat/matrix_probe/wmma_check.py`, run lane by
lane from the compiled code, give `mma.sync`'s results; 1.1.27's path gets six of them wrong. So do
6,372 random kernels (`wmma_fuzz.py`) in 25,367 runs, 19,218 of them with a multiply after lanes had
parted; 1.1.27's path gets some wrong within a minute. None of the shapes that were wrong is in
NVIDIA's kernels as far as they were read.

## Hardware run of 1.1.19 [H]

RX 9070 XT, driver 32.0.32015.7029, Windows 11, 14 December 2026: the application's own hardware
test (Settings › Effects engine › Test on this GPU…), with every CUDA call recorded. It is the first
run in which NVIDIA's video and AR models, and the combined audio model, ran on an AMD GPU.

| check | result |
|---|---|
| AFX denoiser_48k | passed: SI-SDR 5.0 → 13.8 dB, pauses −32.4 → −68.1 dBFS |
| AFX dereverb_48k | passed: SI-SDR −11.3 → −10.3 dB, pauses −42.1 → −59.7 dBFS |
| AFX dereverb_denoiser_48k | passed: SI-SDR −12.6 → −10.9 dB, pauses −30.6 → −59.4 dBFS |
| the app's audio chain, noise and echo removal on, NVIDIA only | passed: both effects on NVIDIA's combined model |
| VFX GreenScreen (matte) | ran: a well-formed matte, 1280×720 |
| VFX Denoising | ran: a well-formed picture |
| VFX BackgroundBlur | failed in the application (a model folder set on an effect that has none) |
| NvCVImage compositing (replacement, removal) | not reached: the check stopped at the failure before it |
| AR FaceBoxDetection | ran: no box, on a frame with no face |
| AR GazeRedirection | ran: a well-formed picture, on a frame with no face |
| translator corpus | 97 of 103 runs as expected, 9 of 9 with shared memory in global memory |

What this is evidence of, and what it is not. The audio results are scored against the clean
recording. The video and AR results are that NVIDIA's runtime loaded each model and ran it on the
GPU without an error and returned a picture of the right form; none has been compared with
NVIDIA's own output on an NVIDIA GPU, and the test frame is synthetic. The timings of this run
(75 ms for a matte, 63 ms for Denoising, 57 ms for GazeRedirection) were taken with every launch
waited for, which a recorded run does: they are not the speed of ordinary use. 1.1.20's test
measures that apart.

The six corpus runs that differ: `float_to_int` (1 of 2560), `nan_minmax` (19 of 768),
`sin_after_division` (2.4e-5 relative), `directed_conversions` (6 of 3072), `f64_min_max` (4 of
1024), as before, and `atomic_return` (1 of 64). The last is the test's: 64 threads exchange a
value into one cell, and the corpus expects the value of the thread an interpreter runs last.
Four of the others have their cause in ZLUDA's handling of float modes (the translator's notes,
"A run on a CPU").

## Hardware run of 1.1.20 [H]

RX 9070 XT, driver 32.0.32015.7029, 14 December 2026, nothing recorded. Every model check passed:
the three audio models (SI-SDR 5.0 → 13.8, −11.3 → −10.3 and −12.6 → −10.9 dB), GreenScreen,
Denoising, BackgroundBlur, both compositing calls (the three that 1.1.19 failed or did not reach),
FaceBoxDetection and GazeRedirection; and the application's audio chain and its one-pass video
chain in NVIDIA only mode.

Speed, as the application runs each case, 60 frames, a drawn test frame:

| what is switched on | 1280×720 | 1920×1080 | in the worker, ms a frame at 1080p |
|---|---|---|---|
| background blur | 61 fps | 56 fps | GreenScreen 14.3, BackgroundBlur 0.4, transfers 1.4 |
| background removal | 74 fps | 54 fps | GreenScreen 13.8, transfers 2.3 |
| eye contact | 105 fps | 88 fps | GazeRedirection 8.0, transfers 1.4 |
| blur and eye contact | 39 fps | 42 fps | GreenScreen 11.7, GazeRedirection 6.8 |
| noise removal | 26 fps | 12 fps | Denoising 82 |
| noise removal and blur | 21 fps | 11 fps | Denoising 82, GreenScreen 9.9 |
| a 10 ms block of noise and echo removal | 0.14 ms (2.3 ms at the 99th percentile) | | |

Where a frame's GPU time goes (ZLUDA's launch profile, 1280×720, each launch waited for alone,
which adds to the totals): the launch calls themselves are 0.1 to 0.3 ms a frame, so the driver's
part on the processor is not what costs. Noise removal: 35 launches, 40.6 ms, of which one launch
of `sm80_xmma_fprop_implicit_gemm_interleaved_i8i8_*_tensor16x8x32` over a grid of 3,600 blocks
is 31.2 ms; all of its 8-bit tensor-core convolutions together 33.7 ms. Background blur: 116
launches, 22.8 ms, 11.3 ms of it in 24 such convolutions. Eye contact: 93 launches, 11.9 ms.

Loading, from the application's log of the same evening: a model's first load after the update
(its GPU code compiled again, patch 0010) took 43 to 85 s; later loads 4.7 to 8 s for face
detection, 6.6 s for Denoising, 8.7 to 12.9 s for the audio model, 11.6 s for GreenScreen with
BackgroundBlur, about 20 s for eye contact. No module was translated again after its first load.

The pictures, against the same frame with every kernel executed on a CPU. The export of this run
carries what NVIDIA's models made of the test's drawn frame; the same calls were then run here
through the application with the executing driver (X), on the translator build and the compiler
patches of the release:

| picture from the RX 9070 XT | against the CPU-executed one |
|---|---|
| GreenScreen matte (163 launches) | largest difference 1 level in 255; mean 0.0008 |
| Denoising, the effect's tenth frame (35 launches a frame, state carried) | largest difference 1 level, in 11 of 921,600 pixels |
| BackgroundBlur behind a matte of one half | every pixel equal |
| removal to a colour | every pixel equal |
| compositing over a black picture | every pixel equal to (f·128 + 127) / 255, NVIDIA's formula |
| GazeRedirection on a frame with no face | the frame, unchanged, every pixel |

So the GPU, through ZLUDA and AMD's runtime, computes what the CPU model of the same translated
code computes. Neither has been compared with an NVIDIA GPU.

What failed was in the application (CHANGELOG, 1.1.21): three times in an evening it ended the
worker because a face detection call had waited more than three seconds behind another model's
load, and it did not start the worker again.

The corpus: 89 of 103. The seven wrong results are the six of 1.1.19 (`atomic_return` now also in
its global-memory run). Seven runs that force the global-memory variant of kernels with shared
arrays of their own gave right results without the variant: the key under which ZLUDA keeps a
translation (patch 0008, new in 1.1.20) left out the limit those runs force, so they were given
the translations of the plain runs. The same seven did the same here with the released build
against the mock HIP runtime; patch 0011 puts the limit in the key. NVIDIA's models, whose kernels
ask for their shared memory at launch, were not affected: they launched their variants 81 times in
the same test.

## Hardware run of 1.1.21 [H]

RX 9070 XT, driver 32.0.32015.7029, 15 December 2026, nothing recorded. Every model check passed
again (the three audio models: SI-SDR 5.0 → 13.8, −11.3 → −10.3 and −12.6 → −10.9 dB; GreenScreen,
Denoising, BackgroundBlur, both compositing calls, FaceBoxDetection, GazeRedirection), and so did
the two combined chains. The six pictures in the export are the same bytes as 1.1.20's: the GPU
gives the same answer twice.

NVIDIA's SuperRes ran on the GPU for the first time (the test did not time it before):

| what is switched on | 1280×720 | 1920×1080 | in the worker, ms a frame at 1080p |
|---|---|---|---|
| background blur | 82 fps | 73 fps | GreenScreen 10.3, BackgroundBlur 0.3, transfers 1.3 |
| background removal | 79 fps | 72 fps | GreenScreen 9.8, transfers 1.9 |
| eye contact | 126 fps | 105 fps | GazeRedirection 7.0, transfers 1.3 |
| blur and eye contact | 54 fps | 43 fps | GreenScreen 10.7, GazeRedirection 6.3 |
| noise removal | 25 fps | 12 fps | Denoising 78 |
| noise removal and blur | 20 fps | 11 fps | Denoising 79, GreenScreen 9.7 |
| super resolution to twice the size | 29 fps | 13 fps | SuperRes 68 (30 at 720p), transfers 3.4 |
| a 10 ms block of noise and echo removal | 0.12 ms (1.7 ms at the 99th percentile) | | |

Background blur and removal are a quarter faster than in 1.1.20's run and eye contact a fifth,
with the same GPU code (the pictures are equal); nothing here says why, and one run each is not
enough to. Noise removal is where it was: the one convolution.

What was wrong was in use, and the application's log of the same morning has it six times:
"the NVIDIA worker did not answer process within 0.5 s; stopping the worker", each within two
seconds of another effect's model having loaded. A block of the microphone's noise removal had
waited half a second behind the new model's first frames, in the same process; 1.1.21 excused a
call that was behind a load and not one behind what follows a load. The worker was ended, started
again, and every effect loaded its model again. Once a load that found an answer owed on its
connection failed outright ("did not load after 0.0 s"), and the effect ran on OpenBroadcast's
model for half a minute. And while SuperRes loaded, for 59 s the first time, noise removal and
background blur were on their stand-ins: one process, one runtime busy. 1.1.22 changes all three
(CHANGELOG).

The camera in that log sends 12.4 to 12.6 frames a second at 1280×720 where it was opened at 30,
and 25 at 1920×1080: the webcam's own rate in the light it had. The effects took 13 to 17 ms a
frame for background blur. The application's warning that the effects could not keep up with the
camera was wrong each time it appeared.

The translator's stage: 89 of 103 as in 1.1.20, the same fourteen (this release has the same ZLUDA
build as far as they are concerned).

## Hardware run of 1.1.22 [H]

RX 9070 XT, driver 32.0.32015.7029, 15 December 2026, with the CUDA calls of the model checks
recorded. The computer went down when the export was started, and the export is a zip without its
directory: the fourteen files written before that were read out of it (the report, the results,
the counters, the test's worker logs). The application's own logs and the pictures were to be
written after them and are not there, so this section has nothing about everyday use.

* **The translator's stage passes: 101 of 103, and nine of nine forced variants** (89 and one of
  nine before). `float_to_int`, `nan_minmax` and `f64_min_max` give the expected output on the
  GPU: ZLUDA patch 0012 does on hardware what it did in the CPU model. The seven kernels with
  static shared arrays launch their global-memory variant (patch 0011). The two left are
  `directed_conversions` and `sin_after_division`, errors of the corpus that the stage names;
  `atomic_return`, whose expected cell depends on which thread comes last, came out as expected
  this time.
* **Every model check passed, with the numbers of 1.1.21 to the last digit**: the three audio
  models' scores (SI-SDR 13.7748, −10.2684 and −10.9184 dB), and the mean of every picture
  (0.163, 127.694, 124.288, 62.85, 105.183, 125.332). The compiler changed between the two; the
  82 modules whose GPU code changed compute the same on the GPU as they did on a CPU.
* Eye contact took 61 s to load the first time (its code compiled again after the update), the
  matte 15 s.

| what is switched on | 1280×720 | 1920×1080 | in the worker, ms a frame at 1080p |
|---|---|---|---|
| background blur | 76 fps | 69 fps | GreenScreen 11.2, BackgroundBlur 0.4, transfers 1.3 |
| background removal | 75 fps | 65 fps | GreenScreen 11.3, transfers 2.0 |
| eye contact | 133 fps | 107 fps | GazeRedirection 6.7, transfers 1.3 |
| blur and eye contact, a worker process each | 50 fps | 39 fps | GreenScreen 12.0, GazeRedirection 6.7 |
| noise removal, given 960×540 | 41 fps | 41 fps | Denoising 21.6 (89 at the frame's own size) |
| noise removal and blur | 33 fps | 19 fps | Denoising 21, GreenScreen and blur 14, in two calls |
| super resolution to twice the size | 25 fps | 12 fps | SuperRes 73 (35 at 720p), transfers 3.5 |
| a 10 ms block of noise and echo removal | 0.14 ms (5.1 ms at the 99th percentile) | | |

**These figures were taken with the GPU shared.** The counters list the processes that were
running before the stage began, which are the application's own three workers, not the test's:
they used 40% of the GPU's compute engine on average over the stage (one of them 30%, at most
75%), so the live effects were on while the test timed NVIDIA's models. In 1.1.21's run the same
columns are at zero. That is the difference between the two runs' background blur (82 and 76
fps), and probably what made 1.1.21's a quarter faster than 1.1.20's, which nothing explained
then. Two worker processes for blur and eye contact against one cannot be judged from this run for
the same reason. What can be: noise removal at 960×540 is 41 frames a second where the frame's own
size gave 25 and 12, and the one large convolution of Denoising, each launch waited for alone, took
28.9 ms where it took 30.6 (it is in the module whose mode writes went from 252 to 28).

Peak GPU memory during the stage was 11.4 GiB of 16: the test's workers beside the application's
three with their models loaded. 1.1.23 ends the application's workers for the length of the test
and starts them again after it, records the computer's own memory and what other programs take of
the GPU, and writes the export so that a computer going down loses the least of it.

The computer went down again at the next export of the same run. Nothing the export does touches
the GPU; what it did do, until 1.1.23, was run in the interface's thread, and while that thread is
busy the camera's thread went on sending it a picture for the preview with every frame, each kept
in its queue: 1.7 GB for ten seconds of a 1600-pixel preview at 30 frames a second, measured
here. The camera was delivering frames at this export and at neither of the two that worked
(1.1.20's and 1.1.21's logs have no camera line after their tests began). That is what the code
and the three runs point to, and it is not proof: nobody has seen this computer's memory at the
moment. 1.1.24 keeps one picture, the latest, and logs the application's and the computer's
memory once a minute, so the next export says.

## Hardware run of 1.1.24 [H]

RX 9070 XT, driver 32.0.32015.7029, 15 December 2026, nothing recorded, and the first export since
1.1.21 that arrived whole: the test ran, the export was written with the camera on, and the
computer stayed up.

* **What Windows recorded about the computer going down.** Three restarts that no shutdown came
  before, at 12:52, 15:27 and 15:53 that day, none with a stop error (no blue screen, no dump): a
  computer that stopped responding and was switched off. The two in the afternoon are the two
  exports of 1.1.22; the application's log has the camera delivering 25 frames a second up to
  fifteen seconds before each. In this session the application held 2.0 to 2.2 GB for three
  quarters of an hour with 16 GB of 32 free, through the test and the export. That fits the
  preview queue 1.1.24 removed and does not prove it.
* **The translator's stage passes**: 100 of 103, the three others the corpus errors the stage
  names (`atomic_return` among them this time), nine of nine forced variants.
* **Every model check passed with the same numbers again, and the six pictures are the same bytes
  as 1.1.21's**, which were made by the compiler before patch 0012: on the GPU, as on a CPU, the
  82 modules whose code changed compute what they computed.
* **The performance stage said FAILED for one line of its own making**: the audio timing asked
  for a block in the moments after its own model had loaded, when a block not answered in 20 ms
  is told to come back, as the microphone's is ("NVIDIA's runtime is loading a model"). Every
  video and AR case passed. 1.1.25 waits for those first blocks.

| what is switched on | 1280×720 | 1920×1080 | in the worker, ms a frame at 1080p |
|---|---|---|---|
| background blur | 70 fps | 70 fps | GreenScreen 10.5, BackgroundBlur 0.3 |
| background removal | 70 fps | 67 fps | GreenScreen 10.4 |
| eye contact | 137 fps | 105 fps | GazeRedirection 5.9 |
| blur and eye contact, a worker process each | 49 fps | 42 fps | GreenScreen 10.7, GazeRedirection 6.0 |
| noise removal, given 960×540 | 37 fps | 40 fps | Denoising 21.3 (89 at the frame's own size) |
| noise removal and blur | 31 fps, Denoising given 640×360 | 21 fps, given 960×540 | |
| super resolution to twice the size | 25 fps | 12 fps | SuperRes 77 (35 at 720p) |

**Still not the GPU alone.** The application's NVIDIA workers were ended for the test, as 1.1.23
arranged, and in NVIDIA preferred mode its camera effects went on, on OpenBroadcast's own models:
the log has background replacement and auto frame at 25 frames a second "paused while the
hardware test runs", and the GPU's 3D engine at 13% on average through the stage (2.7% in
1.1.21's run). GreenScreen took 10.5 to 11.1 ms where it took 9.9 then. The process the report
named as another program at 26% of the compute engine was the stage's own worker, which typeperf
had started late enough to list. 1.1.25 pauses every effect for the test and knows its own
workers.

**In use** (the log of the same evening, a 1920×1080 camera delivering 25 frames a second):

* *Video noise removal looked worse than no noise removal.* The effect had stepped down twice, to
  **640×360**, and resized that to 1920×1080: "Denoising takes 94 ms a frame at 1080 lines; giving
  it 540", then "takes 38 ms a frame at 540 lines; giving it 360". It measured itself against
  thirty frames a second (the camera sent 25), and the 38 ms were NVIDIA's 22 and the
  application's own two resizes. 1.1.25: against what the camera delivers, NVIDIA's call alone,
  never under 720 lines unless the user asks for speed, never 360.
* *Super resolution did what it was set to and nothing anyone could see.* NVIDIA's SuperRes ran
  ×2, 1920×1080 to 3840×2160, at 58 ms a frame in the worker; the virtual camera became 4K and the
  camera's 25 frames a second became 9. The preview is at most 1600 pixels wide and showed the 4K
  picture smaller than the camera's own. The effect's line now gives both sizes.

## Hardware run of 1.1.25 [H]

RX 9070 XT, driver 32.0.32015.7029, 15 December 2026, nothing recorded. Every stage passed,
the performance stage among them for the first time; the export was whole with the camera on, and
Windows recorded no restart after it.

* **The translator's stage**: 100 of 103 with the three corpus errors named, nine of nine forced
  variants.
* **Every model check passed with the same numbers, and the six pictures are the same bytes as
  1.1.21's** once more.
* **The GPU was the test's alone, as far as the compute engine goes.** Every effect was paused
  ("paused while the hardware test runs", 0.0 ms a frame in the camera's lines), and no process
  that existed before the stage used the compute engine. The 3D engine was at 13% on average
  through the performance stage: the desktop, the preview and whatever else draws.
* The report said of the combined stage that "other programs used 12.1% of the GPU's compute
  engine (process 3928)". Process 3928 was the test's own worker, started by the stage before
  (`worker 3928 listening` in its log). 1.1.26 counts a worker the test started as the test's in
  every stage.

| what is switched on | 1280×720 | 1920×1080 | in the worker, ms a frame at 1080p |
|---|---|---|---|
| background blur | 80 fps | 68 fps | GreenScreen 10.8, BackgroundBlur 0.3 |
| background removal | 76 fps | 60 fps | GreenScreen 11.1 |
| eye contact | 135 fps | 103 fps | GazeRedirection 6.1 |
| blur and eye contact, a worker process each | 50 fps | 42 fps | GreenScreen 10.7, GazeRedirection 6.0 |
| noise removal (Balanced) | 22 fps at its own size | 23 fps, Denoising given 1280×720 | Denoising 39 (90 at the frame's own size) |
| noise removal and blur | 18 fps | 15 fps | |
| super resolution to twice the size | 25 fps | 12 fps | SuperRes 75 (34 at 720p) |

Noise removal is slower than in 1.1.24's table and that is the point of 1.1.25: it is given 720
lines where it was given 540 and 360. The microphone's models: 0.23 ms a block at the median,
4.9 ms at the 99th percentile of five hundred.

**In use** (the same evening's log; a 1920×1080 camera delivering 25 frames a second):

* *Auto frame and background blur: 25 frames a second, 18 ms a frame* (GreenScreen 12.4,
  FaceBoxDetection 2.9).
* *With the key light as well: 21 to 22 frames a second, 46 ms a frame*, 33 of them under the key
  light's name. The key light is OpenBroadcast's own effect and asks for the person matte: the
  worker ran GreenScreen for it (11.8 ms), converted the matte to floats and sent 8 MB back; the
  key light took about 18 ms of its own; and the blur was a second call that carried the frame
  and the 8 MB matte to the worker again (9 ms for 1.5 ms of BackgroundBlur). 1.1.26 keeps the
  matte on the GPU, sends it once as bytes, and makes the key light's own work less than half.
* *Video noise removal at Full, and super resolution to 4K, are 7 to 11 frames a second* of a
  1080p camera, as their cards say they would be (Denoising 92 ms, SuperRes 75 ms).
* *Eye contact took 54 s to load* (23:32:08 to 23:33:02), with auto frame's face detection
  waiting in the same worker meanwhile; in the test, alone, it is ready in 9 to 11 s. The effect
  was not on in any of the camera's lines of that minute: it was switched on and off again, and
  the load went on. The export cannot say where the 54 s went: the worker's log had no line for
  a load, and nothing recorded the GPU's memory outside the test. Since 1.1.26 the worker's log
  has every model's load time and every call that takes over two seconds, and the application's
  once-a-minute memory line has the GPU's own memory and what it borrows of the computer's.

## Hardware run of 1.1.26 [H]

RX 9070 XT, 18 December 2026, nothing recorded. Every stage passed; the six pictures are the same
bytes as 1.1.25's (and so 1.1.21's); the figures are 1.1.25's within a few percent either way.

* **In use, the key light with a background effect keeps up now.** Auto frame, the key light and
  background blur on a 1920×1080 camera delivering 25 frames a second: 25 out, 30 ms a frame
  (1.1.25: 21 to 22 out, 46 ms). Background blur's line is 3.9 ms where it was 8 to 9, the key
  light's 23 ms where it was 33 (its own work and the matte's one call to the worker, GreenScreen
  5.5 ms in it).
* **The matrix probe read RDNA4's layout and a multiply of random matrices confirmed it**, for
  `v_wmma_i32_16x16x16_iu8`, `_f32_16x16x16_f16` and `_bf16`: A's row is the lane modulo 16 and
  its k is 8 × (lane ÷ 16) plus the element's place in the lane; B the same with the column; C
  and D have the column in the lane modulo 16 and the row 8 × (lane ÷ 16) plus the register.
  Threads ran in lane order, and the sign operands mean what LLVM's description says.
* The new lines are there: each model's load time in its worker's log (eye contact 4.0 to 4.8 s,
  GreenScreen 2.0 s at 1080p), and the GPU's memory in the application's (4.5 to 10.1 GB of its
  own during the test, 1.0 to 1.2 GB of the computer's).
* Windows recorded a restart without a shutdown on 16 December at 23:04; OpenBroadcast's log has
  nothing from 16 or 17 December, so it was not running. The forty error reports dated 18
  December are Windows sending again the GPU watchdog reports of 3 to 11 December.

## Hardware run of 1.1.27 [H]

RX 9070 XT, 26 December 2026, nothing recorded, "RDNA4 matrix instructions" off in the settings (the
matrix stage tries both ways whatever they say). Every stage passed; the six pictures are the same
bytes as 1.1.26's. The translator's stage is 100 of 103: the three are the corpus's own errors, and
the one more than before is `atomic_return`, whose expected value depends on the order in which
threads arrive.

* **The matrix instructions give NVIDIA's results on the GPU.** All seven cases, Denoising at 720p and
  1080p, GreenScreen, SuperRes, FaceBoxDetection, GazeRedirection and audio noise removal: the output
  with them is the same byte for byte as without.
* **They make noise removal faster, and the stage could not say more.** One measurement each way:
  Denoising 41.5 to 24.8 ms at 720p and 96.6 to 42.2 ms at 1080p, and every other model slower with
  them: GreenScreen 12.5 to 26.1 ms, FaceBoxDetection 2.9 to 5.0, GazeRedirection 8.2 to 12.2,
  SuperRes 10.8 to 19.3, audio 241 to 323 for three seconds. SuperRes and the audio models have none
  of the multiplies and run the same code both ways, so 1.8 times is what the stage measured for no
  difference at all: the two ways were one after the other, the second right after minutes of
  compiling. The compiled code says that a part of the others' slowdown was real (above).
* The performance stage, setting off, is slower than 1.1.26's in several cases (background blur 54
  frames a second at 720p where it was 80) and equal in others (noise removal 24, background removal
  75). The profile of the same models, every launch waited for, is as fast as 1.1.26's. During the
  stage the computer had 1.5 GB of memory free at the least and the GPU borrowed 4.6 GB of it. The
  cause is not known.
* In use: auto frame, the key light and background blur at 1080p, 25 of the camera's 25 frames a
  second, 33 to 38 ms a frame.

1.1.28's matrix stage times each way twice, in turns, in new workers with the models warm, and takes
how far apart SuperRes and audio measure as its own error.

## Offline runs of 1.1.26 [X] [Z]

What 1.1.26 changes in NVIDIA's path is where the matte is between two calls: GreenScreen's
output image keeps it, and BackgroundBlur, NVCVImage's compositing or a chain take it from there
(`MaxineVideo.matte_u8`). Run through the application's worker on the drawn portrait at 1280×720:

* **[X]** `matte_u8`, then `blur`, `composite`, `remove` and a chain with the kept matte: each
  picture the same bytes as the one 1.1.22 made by sending the matte with the frame. The camera's
  pipeline with the key light and background blur: the same bytes as the relit frame blurred with
  the matte sent, and the worker's log has the pass that takes the kept matte under two seconds
  where one that runs GreenScreen is five minutes on a CPU.
* **[Z]** the released ZLUDA of 1.1.25 with the same calls, the key light pipelines with blur and
  with removal, and every case of 1.1.25's run: the same steps with the same outcomes, 65 in all.
  The ZLUDA that 1.1.26's release built: the same again.
* The matrix probe's calls into AMD's runtime, against the model of hipamd 7.1: the code object
  loads, its four kernels are found and launched with a block of 32. The model executes nothing,
  and the probe says so of its result ("left values in D that no single element of B explains").

No stage of the hardware test reaches the kept matte: the stages run in NVIDIA only mode, where
the key light does not run. On a GPU it is first run by everyday use, in NVIDIA preferred mode,
with the key light and a background effect on.

## The original Broadcast application

The application itself cannot be used on an AMD GPU, and this project does not try to make it:

- its installer's critical check requires an NVIDIA GPU (PCI vendor 10DE) and driver 572.61 or
  newer [S]; getting past it would mean modifying NVIDIA's installer or application;
- its runtimes and models arrive through the driver's NGX OTA service, which only NVIDIA's driver
  implements, through an interface with no public signature [S];
- its core decodes and encodes video with NVDEC/NVENC and uses private driver export tables [S].

Application-level features (virtual devices, effect stacking, strength controls, device and
resolution selection, A/V sync, settings persistence, the agent API) are therefore provided by a
separate frontend. OpenBroadcast's frontend matches the original's documented behaviour
([FEATURE_PARITY.md](FEATURE_PARITY.md)); its effects run on open models by default.

It can also run NVIDIA's original audio models: Settings, AI processing, "Audio effects engine",
set to "NVIDIA Maxine (original models)", with the folder of NVIDIA's Audio Effects runtime
(`openbroadcast/nvidia/afx.py`, which drives NvAFX through its public C API the way NVIDIA's
`effects_demo` sample does). Microphone and speaker noise removal and room echo removal then run
NVIDIA's `denoiser_48k` and `dereverb_48k`; Studio Voice has no public model and stays on
OpenBroadcast's. Every effect's card on the Live page says which engine processed it ("Engine:
NVIDIA Maxine, original model (denoiser_48k)" or "Engine: OpenBroadcast (...)"), and so does the
`engines` entry of each route's status (also over the agent API), as `{engine, detail, fallback}`
(`openbroadcast/core/engines.py`). When NVIDIA's engine is chosen but OpenBroadcast's runs (no
folder set, the runtime does not load, no public model, or a call fails mid-stream, after which
OpenBroadcast's model takes over that effect), `fallback` gives the reason and the card shows it in
the warning colour; an open model's output is never labelled NVIDIA's. The binding is tested against
a stand-in library implementing NvAFX's API (`tests/test_nvidia_engine.py`), not yet against NVIDIA's
runtime on a GPU.

Video works the same way ("Video effects engine", `openbroadcast/nvidia/vfx.py`): NVIDIA's
GreenScreen supplies the person matte for background removal, replacement and blur, BackgroundBlur
produces the blurred background, NVCVImage's GPU compositing puts the person over the replacement
picture or removal colour (without OpenBroadcast's light wrap), and Denoising replaces video noise
removal. The camera effects with no public NVIDIA model (virtual key light, low-light enhancement,
frame generation) and video super resolution, whose NVIDIA model runs in the hardware test but is
not connected to the app yet, stay OpenBroadcast's. The camera status's `engines` gives, per enabled
effect, the engine that processed its last frame, in the same form as audio. With an AR runtime folder as well
(`openbroadcast/nvidia/ar.py`), auto frame follows NVIDIA's FaceBoxDetection boxes (the framing and
smoothing stay OpenBroadcast's) and eye contact is NVIDIA's GazeRedirection output frame. Like the others, the AR binding is tested against a stand-in library
here, and part C of the hardware test runs it on the same photo as the AR harness (face boxes and the
gaze-redirected frame) and compares the results.

### Effects together

Broadcast runs several effects on every frame with all their models loaded, and the microphone and
speaker routes at once. `openbroadcast/nvidia/stack.py` does the same through the app's bindings:
the camera stack runs video noise removal, eye contact, the background effect (blur, or
replacement through NVIDIA's compositing) and auto frame's face detection on every frame in one
process; the audio stack runs the microphone's noise and echo removal and the speaker's noise
removal hop by hop. Afterwards each stage is replayed alone, in a fresh instance, on the inputs it
saw in the stack, and must give identical output, so effects that disturb each other (shared
state, streams, one CUDA context) are caught rather than averaged away. It also reports each
stage's time and the whole frame's against the 30 fps (33.3 ms) and 10 ms audio-hop budgets. Parts
B and C of the hardware test run both camera stacks and the audio stack (offline, the stacks are
tested against stand-in libraries, including one whose effects interfere).

The Video Effects and AR runtimes each ship an NVCVImage.dll and one process binds that name once,
so with both loaded, nvARPose.dll uses whichever copy loaded first. The two builds differ by a few
hundred bytes but export the same 35 functions and carry the same version (0.8.1.0), so either
serves both [S]; every other DLL the two runtimes share (TensorRT 10, cuBLAS, NPP, CUDA runtime) is
byte-identical.

The hardware test checks both bindings against NVIDIA's own code path on the same runtime: part B
runs the audio binding under ZLUDA and compares its output with the NvAFX probe's, and part C runs
the video binding on the same photo as the VFX harness and compares the images.

## Translator coverage

Instruction-level coverage is in [translator.md](translator.md) (85 Ampere opcodes
validated, with every other opcode listed with its status and reason) and the hardware-readiness
summary in [translator.md](translator.md). Constructs validated
on this project's own kernels for the video runtimes:

- tensor cores: `HMMA.16816.F16/.F32`, `IMMA.16832.S8.S8`, `LDSM` x1/x2/x4/.MT88;
- asynchronous copies: `LDGSTS` (including `.ZFILL` and the source-valid predicate), `LDGDEPBAR`,
  `DEPBAR`;
- calls into other sections with relocated return addresses (`CALL.ABS`, `-rdc` code), local
  `LEPC` calls, stack-spilled return addresses;
- module data: `__constant__` (bank 3) and `__device__` variables (relocated addresses in bank 4),
  defined in the translated module under their original names;
- register-indexed parameter reads (`LDC c[0x0][Rn]`, including sub-word forms), bank 2 constants;
- `IDP`, `BMSK`, `F2IP`/`I2IP`, `F2I` to sub-word types, `FMUL.D2`/`.D4`/`.D8`, `FMNMX.NAN`,
  `.STRONG` memory ordering, `CCTL`, `R2P`/`P2R.B1`, `BRA.CONV`/`.DIV`, `R2UR`;
- for the AR kernels: `F2FP.PACK_AB.RZ`, `I2F` from 64-bit integers and to f64 under every rounding
  mode, `RED`/`ATOM` `.ADD.F16x2`, `MOVM.16.MT88` (as shuffles), local frames addressed through a
  uniform register;
- ptxas's division, reciprocal and square-root slow paths when their result is copied before the
  fast path rejoins, comes back in a register written only under complementary predicates, or is
  followed by 64-bit address arithmetic; and `expf` after calls to ptxas's shuffle helper routines,
  which was wrongly refused as a MUFU refinement.

One defect affected NVIDIA's kernels widely: `CS2R Rn, SRZ`, which zeroes a register pair, was lifted
as zeroing Rn only. 84 of the 305 kernels the mock runs used read the stale Rn+1 on some path,
across every video and AR feature and audio super-resolution, so before the fix they could have
computed wrong results on the GPU. The interpreter had hidden it by starting every register at zero.
It now poisons unwritten registers, and `regcheck.py` checks lifted PTX for reads of unwritten
registers (details in [translator.md](translator.md)). Compiling
for gfx1201 is unaffected: the counts above are unchanged.

Some forms have only synthetic-SASS tests because no available ptxas (11.8, 12.6, 12.9) emits them
from source: `R2P`, `LEPC`, `BRA.CONV`/`.DIV`, `R2UR`, register-indexed sub-word `LDC`, uniform-register
local addressing. The coverage matrix lists them as untested with that reason.

## CUDA driver functions

Translating the GPU code is not enough: ZLUDA must also implement every CUDA driver function the
runtimes call. The mock driver logs the first call of each function, and
`compat/mockcuda/api_census.py` checks those calls against ZLUDA's implemented list. Across every
Video Effects and AR configuration and the four audio effects, the runtimes call 78 driver
functions; upstream ZLUDA lacked 7 of them, among them `cuMemcpy2DAsync_v2`, through which
`NvCVImage_Transfer` copies every image (21 of the 22 runs, including the audio denoiser). Patch 0001
now implements all 7 with their HIP equivalents, so the census finds none missing. They are checked
by compilation only; the hardware test is the first time they run.

## PTX that ZLUDA could not parse

Some of NVIDIA's video and AR modules ship PTX rather than SASS, and use instructions ZLUDA's parser
rejects. Every such failure in the mock runs is now handled:

| form | where | handling | evidence |
|---|---|---|---|
| `wmma.load.c`, `wmma.mma` f16 (m16n16k16, m32n8k16) | VFX Upscale | `ptx_rewrite.py`, called by ZLUDA patch 0002 at load time, lowers every f16 `wmma` to `mma.m16n8k16` and per-lane accesses in the fragment layout ptxas uses for sm_86. NVIDIA's kernels build fragments by hand, so the layout has to be the hardware's, not just any consistent one | [V]: all f16 `wmma` forms bit-identical to ptxas's lifted SASS for own kernels, matrix products equal to NumPy; layout mutations detected; [C] |
| `red.global.add.noftz.f16x2` | AR BodyDetection, BodyPoseEstimation | rewritten as `atom` with a scratch result | [V] own kernel; [C] |
| `tld4.{r,g,b}.2d` (texture gather) | VFX Upscale | ZLUDA patch 0001: parsed and lowered to AMD's `image_gather4`; PTX defines the order as "counter-clockwise starting at lower left", the order AMD's gather returns | [C] only: the interpreter has no texture model, so this needs the hardware test |

The rewritten forms also run on the GPU in the hardware test (part A runs each `wmma`/`red` test
kernel a second time as rewritten NVIDIA PTX).

## Known constraints

- **Licensing.** NVIDIA's runtimes and models are NVIDIA's software under NVIDIA's licence, which
  limits use to NVIDIA GPUs. This project does not redistribute them; the test scripts download
  them from NVIDIA's public page, or take them from the user, into a folder outside the
  repository. Whether to run them on an AMD GPU is the user's decision.
- **No decryption.** Model packages are decrypted only by NVIDIA's own loader, unmodified. This
  project never decrypts, extracts or reverse-engineers model contents.
- **Implementation-defined arithmetic.** Tensor-core accumulation order and precision, and the
  single rounding inferred for `FMUL.D2`, are not specified by NVIDIA; results on AMD may differ
  from an NVIDIA GPU in the last bits. Only a comparison with NVIDIA's own output on the same input
  can show how far.
- **Assumed launch style.** Kernels whose parameters start at a non-zero offset (TensorRT's xmma
  kernels) are correct for `kernelParams` launches, which is all that NVIDIA's runtimes were seen
  to use; a packed `extra` launch of such a kernel would be wrong.

## Hardware validation

One command on the Windows machine with the RX 9070 XT:

```
python compat\amd_validation.py --dir C:\maxine --input C:\path\to\a\photo-of-you.jpg
```

It takes the patched ZLUDA that CI builds and attaches to the release (or builds it locally when
there is none), runs the translator corpus on the GPU (part A), NVIDIA's audio effects end to end
with both audio routes together (part B), and every Video Effects and AR configuration, compositing
and the camera stacks (part C), then writes `report.md` and `amd_validation.zip`. The report keeps
the translator, NVIDIA's runtimes and the app's use of them in separate sections, with GPU memory and
load sampled during each part. Running the same command again resumes; `--rerun a|b|c` and
`--video-only <names>` repeat single parts. Afterwards
`python compat\run_app_with_zluda.py --dir C:\maxine` starts the app on the same runtimes. For numerical comparison of the video outputs, run
`python compat\video_matrix.py --dir C:\maxine\video-ref --native` once on any NVIDIA RTX 30/40
machine with the same photo, and pass that folder with `--video-reference`.
