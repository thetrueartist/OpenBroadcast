# ZLUDA changes for NVIDIA's Maxine audio runtime and TensorRT

Fifteen patches against [vosen/ZLUDA](https://github.com/vosen/ZLUDA) at commit `eb89ae3` (11 Nov 2026),
applied in order:

```
git -C ZLUDA checkout eb89ae3b23b2abaf8480e496fdd5d51f0651d330
git -C ZLUDA apply ../compat/zluda-patches/0001-ptx-coverage-for-nvidia-maxine-and-tensorrt.patch
git -C ZLUDA apply ../compat/zluda-patches/0002-translate-sass-only-modules.patch
git -C ZLUDA apply ../compat/zluda-patches/0003-shared-memory-in-global-memory.patch
git -C ZLUDA apply ../compat/zluda-patches/0004-cross-stream-event-waits.patch
git -C ZLUDA apply ../compat/zluda-patches/0005-large-modules-kernel-by-kernel.patch
git -C ZLUDA apply ../compat/zluda-patches/0006-crash-report-names-the-call.patch
git -C ZLUDA apply ../compat/zluda-patches/0007-captures-on-one-stream.patch
git -C ZLUDA apply ../compat/zluda-patches/0008-translations-are-reused.patch
git -C ZLUDA apply ../compat/zluda-patches/0009-launch-profile.patch
git -C ZLUDA apply ../compat/zluda-patches/0010-compiled-modules-are-kept-for-their-compiler.patch
git -C ZLUDA apply ../compat/zluda-patches/0011-the-kept-translation-and-the-shared-memory-limit.patch
git -C ZLUDA apply ../compat/zluda-patches/0012-float-modes.patch
git -C ZLUDA apply ../compat/zluda-patches/0013-the-cache-waits-for-another-process.patch
git -C ZLUDA apply ../compat/zluda-patches/0014-rdna4-matrix-instructions.patch
git -C ZLUDA apply ../compat/zluda-patches/0015-matrix-path-lanes-that-part-and-fewer-permutes.patch
```

0014 and 0015 also change ZLUDA's LLVM (`ext/llvm-project`, a submodule); `git apply` in the ZLUDA checkout
patches it, and the build script resets the submodules first.

`compat/build_zluda_windows.py` does this, and the rest of the build, on Windows.

## 0015: the matrix path where lanes part, and with fewer permutes

Three changes to 0014's path, which stays off by default:

* **Loops that can be passed by.** Most of NVIDIA's int8 kernels skip their loop when there is nothing
  to multiply, and what they store after it is then registers never written, or zeros. 0014 carried
  a tile past the loop only if every lane came from the same block, which it could not show there,
  so it converted the accumulators back to NVIDIA's layout in every iteration. A tile is now carried
  where each way in brings either nothing (zeros are zeros whichever lanes are there) or every lane:
  lanes that leave a loop after a multiply all leave it, since one that stayed would make the next
  multiply alone.
* **Conversions with the fewest permutes.** Between the two layouts each of a lane's registers goes to
  a different lane. 0014 read every register from every lane it might be in and chose afterwards: 64
  permutes to convert a tile, 8 for A or for a pair of B. Now each lane gives in round r its register
  (own index XOR r), and one permute a round has something for every lane: 8, and 4.
* **Six ways it could be wrong.** All in code whose lanes part, in shapes that none of NVIDIA's kernels
  that were read has: a conversion in a loop that lanes leave one by one, after the multiplies; in a
  block that lanes only all reach in some later iteration; where lanes that part in a loop come
  together at a multiply after it; a tile, or the condition that clears one, taken out of a loop that
  each lane left in another iteration; and a tile cleared on a condition that some lanes never wrote,
  which LLVM takes for the same in every lane, since such a lane may choose as it likes: of its own
  values, and not of the other lanes' that its registers hold. A path to a multiply now has to stay in the iteration, a
  multiply counts for the blocks of its own loops, and a tile is taken as it is only where every lane
  has the same one, and no condition is that comes from a register perhaps not written. In a kernel
  with irreducible control flow only the multiplies' own blocks count.

`compat/matrix_probe/wmma_check.py` has a kernel for each (`loop11`, `loop12`, `part13`, `part14`,
`next16` to `next19`, `part20`, `loop15`), and its interpreter runs lanes that take different ways, so
their results are compared with `mma.sync`'s: 0014 gets `next16` to `next19`, `part20` and `loop15`
wrong, and this gets them right. Twenty-seven deliberate errors in the sources each make a kernel
fail. `wmma_fuzz.py` beside it makes random kernels whose lanes part, and compares them with a model
that runs them lane by lane: 0014 gets some wrong within a minute, and this none of 6,372
(25,367 runs, 19,218 of them with a multiply after lanes had parted). The last of the six was found by an independent review of the other five's corrections.

## 0014: RDNA4's matrix instructions for NVIDIA's int8 multiply (experimental, off by default)

NVIDIA's int8 TensorRT kernels (video noise removal's convolutions above all: 34 of its 43 ms a
720p frame on an RX 9070 XT) multiply with `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
ZLUDA's GPU library emulates it lane by lane on RDNA4: four dot products and a gather of rows and
columns from other lanes for every output, and the gathered values fill the registers. With
`ZLUDA_WMMA=1`, on a gfx12 GPU and nowhere else, ZLUDA's compiler (llvm_zluda) replaces every call to
that library function with a declaration that ZLUDA's LLVM lowers to `v_wmma_i32_16x16x16_iu8`
(`CombineMMAGfx12.cpp`; the layouts in `LowerMatrixConversions.cpp`, as OpenBroadcast's matrix
probe read them off an RX 9070 XT and confirmed with a multiply of random matrices):

* two of NVIDIA's multiplies that share A are one pair of RDNA4's 16x16x16 multiplies, one over each
  half of k. Pairs are found across basic blocks (NVIDIA's code puts bounds checks that trap between
  its multiplies): the earlier is moved to the later when it dominates it, every path from it
  reaches the later or traps, and what uses its result before then can wait;
* a multiply whose accumulator is a pair's result pairs with the one that continues the pair's
  other half, so the accumulator stays in RDNA4's layout from one pair to the next;
* eight 32-bit phis that take the eight lanes of one 16x16 tile become one phi of the tile, also
  where the code clears every lane against zero on one condition the whole wave shares: a loop
  converts its accumulators when it is entered and when it is left, not every iteration. A
  conversion back that only code after the loop needs is made once, where the loop is left;
* a conversion is a cross-lane permute, right only where all 32 lanes run. It is only made in a
  block that runs exactly when one of the multiplies does (mma.sync is executed by every lane), and
  a tile phi only where each predecessor is such a block too: never after a branch by lane;
* A's and B's conversions are made once for all the pairs that use them; a multiply without a
  partner is made on its own with zero for the missing half.

Off, nothing changes: the compiled code of the two Denoising modules with the most int8 multiplies
is the same bytes as with 0013. The key of a kept module holds the setting only when it is on. The
sources of ZLUDA's LLVM passes are now part of the compiler stamp (0010), so every model is
compiled again once after the update.

Checked without a GPU: ten test kernels shaped as NVIDIA's (pairs across trapping checks, a second
k-step in another order, accumulators from two different pairs, accumulators cleared on one
condition, on two, by lane, and code after the loop that only some lanes run) executed lane by lane
against `mma.sync` as the PTX ISA lays it out, or checked to keep cross-lane permutes out of code
that only some lanes run (`compat/matrix_probe/wmma_check.py`); seventeen deliberate errors in the
pass each make it fail. An independent review of the pass found five ways it could go wrong
(conversions after a loop or at a join that only some lanes reach, a clearing condition that differs
by lane, a block reached twice from one switch, a multiply in a block that cannot be reached); each
is corrected, and the first three have a test kernel that the uncorrected pass fails. NVIDIA's
Denoising end to end on a CPU from ZLUDA's optimized IR (`compat/mockcuda`, `EXEC_IR=opt`): the
picture is the same bytes with the setting on and off; earlier, one launch of its hot convolution
(3,600 blocks at 720p) left every byte of memory the same. All 44 modules of the three runtimes with
the multiply compile with it on; in the hot kernel's main loop 4,036 instructions become 726 (1,024
dot products and 480 lane permutes to 32 `v_wmma` and 176 permutes; spill accesses 907 to 1), and
most kernels' loops are a fifth to a half of what they were.

Not covered: the other integer forms (`m16n8k16`, `m8n8k16`, `.satfinite`) and the f16 multiplies,
which keep the library's code. None of this is GPU evidence until the hardware test's matrix stage
has run on an RDNA4 GPU: OpenBroadcast's setting "RDNA4 matrix instructions" sets the variable.

## 0013: the cache of compiled code waits for another process

ZLUDA keeps compiled modules in one SQLite file, and every lookup writes to it (it records the
access). It set no busy timeout, so a lookup that met another process's write failed at once, and
a failed lookup reads as "not compiled yet": the module was compiled again, seconds of it, and
the result thrown away when the insert failed the same way. One process never meets that. Two do:
the hardware test's worker beside the application's, and now the application's own, which runs
NVIDIA's audio, video and AR runtimes in a process each so that loading a model for one does not
hold up the others. A lookup now waits up to fifteen seconds for the other process. The crate's
test holds a write open on a second connection and looks a module up meanwhile; without the
timeout it gets nothing.

## 0012: the denormal modes three test kernels need

The hardware test's translator stage runs a corpus of small kernels with known answers. On an
RX 9070 XT (1.1.20) three of them gave other answers because ZLUDA left a denormal mode wrong.
NVIDIA's models gave the right pictures and sound through all of it; these are corner cases of
PTX, and each is now what PTX says.

* **Doubles** (`f64_min_max`, 4 of 1024). PTX has no `.ftz` for double precision, and ZLUDA took an
  instruction without one to need no mode. A kernel of doubles then started with AMD's
  half-and-double mode at the default, flushing, and the smallest subnormal compared equal to
  zero. Double instructions now ask for denormals kept.
* **Rounding with `.ftz`** (`float_to_int`, 1 of 2560). `cvt.rpi.ftz.s32.f32` of the smallest
  subnormal gave 1 where PTX gives 0: AMD's `V_CEIL_F32` takes a subnormal as it is, whatever the
  mode says. The source of such a conversion is now flushed on its bits (an exponent field of zero
  is a zero or a subnormal, and what is left of either is its sign), and the conversion asks for
  no mode.
* **`min` and `max` with `.ftz`** (`nan_minmax`, 19 of 768). `min.NaN` and `min.ftz.NaN` of the same
  operands became one `v_minimum_f32`, placed after the switch to flushing, so the plain one lost
  its subnormal. LLVM does not keep a min or max on its side of a mode switch. The operands of a
  `.ftz` min or max are now flushed on their bits, and it asks for no mode either.

What it does to NVIDIA's code: of the 316 modules the three runtimes load (2,481 kernels), 234
compile to the same GPU code byte for byte and 82 change; the code is 0.4% larger and writes the
mode register less often (22,739 writes to 22,070; 252 to 28 in one int8 convolution module),
because a `.ftz` conversion between plain operations no longer switches the mode twice. All 316
still compile.

Still open: a plain `min` or `max` that follows `.ftz` arithmetic in one block can be done after
the switch, where it returns a zero for a subnormal. Closing that needs the instruction kept in
order inside ZLUDA's LLVM.

The compiler changes, so every model is compiled again once after the update (0010).

## 0011: a kept translation belongs to the shared-memory limit too

The translator gives a kernel a global-memory variant when it can need more shared memory than a
block has, and takes that limit from `ZLUDA_SHARED_MEMORY_LIMIT` when it is set (the hardware test
sets it to 0 to launch every variant where the right answers are known). The key under which 0008
keeps a translation covered the translator's own `SASSLIFT_` settings and not that one: a
translation made for the device's limit was reused with the limit forced, so the kernels with
shared arrays of their own had no variant to launch. On an RX 9070 XT (1.1.20) seven of the
hardware test's nine forced runs gave right results on ordinary shared memory, which says nothing
about a variant; the same seven did here, with the released build against the mock HIP runtime.
The key now holds the limit. With the variable unset the key is what it was, so what 1.1.20 kept
is still used. NVIDIA's models were not affected: their kernels ask for shared memory at launch,
and the translator gives those a variant whatever the limit.

## 0010: a compiled module is kept for the compiler that made it

ZLUDA keeps every module it compiles (`zluda2.db` in the user's cache folder) and looks one up by
the module's text, the GPU and ZLUDA's commit. Every build made from these patches has the same
commit, the one they apply to, whatever the patches change in the compiler. A module compiled by
one build was therefore used by every later one: a correction to how PTX is compiled would not
reach a computer that had run an earlier build, and what ran there was not what the build under
test compiles. The key now also holds a hash of the compiler's sources, taken when ZLUDA is built
(`zluda/build.rs`: the `ptx`, `ptx_parser`, `llvm_zluda` and `kernel_metadata` crates, the GPU
library's bitcode and `module.rs`; tests and line endings left out). A build whose compiler differs
compiles each module again, once; a build that changes only the driver keeps what was compiled.

## 0009: where the GPU's time goes

A program queues a model's kernels and waits once, so from outside a frame's time cannot be told
apart by kernel. With `ZLUDA_PROFILE_LAUNCHES=1` every launch is made alone: the stream is waited
for before it and after it, and two times are kept for each kernel and launch shape, the launch
call itself (the driver's work on the processor) and the wait that follows (the kernel on the GPU).
A graph launch is timed as one; launches into a stream that is being captured are only counted.
The totals are written to the translator's log as a `launch_profile` line, at most once a second;
a reader takes the last. The hardware test's performance stage runs each of NVIDIA's video and AR
models a few frames this way and reports the kernels a frame's time goes to. It is a measuring
mode: the program waits where it would not, so its own speed means nothing while it is on.

## 0008: a translation is reused without starting the translator

The translator keeps what it has translated, but it is a program, and ZLUDA started it for every
module it had to look at: about half a second each on Windows, whatever the translator then found
in its own cache. NVIDIA's runtimes load a module for nearly every layer of a model. On an RX 9070
XT one hardware test started the translator 433 times, and a model whose every module was already
translated and compiled took 20 to 68 s to load.

With this patch the hook keeps what the translator returned (in `zluda-hook` under
`SASSLIFT_CACHE_DIR`, compressed) and reads it back the next time. A kept translation is used
only for the same input and arguments by the same translator: the key covers the contents of the
translator's executable and of nvdisasm and every `SASSLIFT_` setting. Each file carries the hash
of its contents; one that does not match is deleted and translated again. Nothing is kept when
the translator is a script on disk (a development set-up, where the modules it imports change
without the script changing) or when no cache folder is named. A refusal is not kept.

`sass_hook_test` runs the hook's tests, and the profile's, without HIP (the `zluda` crate itself links AMD's runtime):
`cargo test` there, with ZLUDA checked out and patched in `vosen_ZLUDA` beside it.

## 0007: a capture that spreads over several streams

CUDA lets other streams join a graph capture by waiting for an event recorded in it. TensorRT
captures NVIDIA's combined noise and echo model that way, on seven streams. On an RX 9070 XT
`hipStreamEndCapture` did not return for that capture: `amdhip64_7.dll` recursed until the stack
overflowed (the crash report of 0006 names `stream::end_capture`).

With this patch such a capture is put on the stream it was begun on, in the order the calls are
made. A stream that waits for one of the capture's events joins it; from then on its kernel
launches, event records and asynchronous memory calls go to the capture's stream, and waits for
the capture's own events need nothing, since one stream already runs in order. HIP sees a capture
on one stream. The order is one the application's dependencies allow; what is lost is running
independent branches of the graph at the same time.

This replaces the host-side waits of 0004, which were not the cause: outside a capture
`cuStreamWaitEvent` is HIP's again.

## 0005: large modules, one kernel at a time

TensorRT loads its kernel library as one module: 644 kernels, 40 MB of machine code and no PTX. A
network uses a handful of them. Translated whole it is 122 MB of PTX for the 420 kernels that
translate (260 MB while every kernel also got a shared-memory variant), and on an RX 9070 XT ZLUDA
was still compiling it when NVIDIA's GreenScreen and FaceBoxDetection had been waiting 15 minutes.

With this patch a machine-code module of 1 MiB or more is not translated when it is loaded. Each
kernel is translated (the translator's `--only`) and compiled when it is first looked up, into a
module of its own that is unloaded with the module it belongs to. One kernel of that library takes
about a second to translate and four to compile; both are cached. Smaller modules are translated
whole, as before.

## 0006: the driver call a crash happened in

The check mode's `crash` line (0003) also names the driver function entered last (`"during"`). The
stack of the overflow inside `amdhip64_7.dll` holds nothing but that library's own frames.

## 0004: a stream that waits for another stream's event (superseded by 0007)

TensorRT runs NVIDIA's combined noise and echo model on several streams, each waiting for events
recorded on the others (`cuStreamWaitEvent`). HIP records such a wait as a dependency between the
two streams and follows the dependencies recursively. On an RX 9070 XT the worker died during the
model's second pass with a stack overflow inside `amdhip64_7.dll`: the same return address 43 times
at the top of the stack, on a thread with a 128 MiB stack.

With this patch `cuStreamWaitEvent` waits for the event on the host (`hipEventSynchronize`) and
records nothing. That is stronger than what was asked for: what the stream launches next cannot
start before the event. Where a graph is involved HIP keeps the dependency: for a stream that is
being captured, and for an event that was last recorded on a stream being captured, which completes
only when the graph runs. (The first version waited for those too: on the RX 9070 XT that
invalidated TensorRT's captures, `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`, and every audio model
failed to load.)

## 0003: kernels that ask for more shared memory than the GPU has

A block's shared memory is at most 64 KiB on AMD's GPUs and about 100 KiB on NVIDIA's Ampere.
TensorRT's convolution kernels are sized for the latter: on an RX 9070 XT, NVIDIA's denoiser, video
denoiser and face detector each stopped at
`cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, …)` with 71,680, 81,920 and
73,728 bytes, which ZLUDA answered with `CUDA_ERROR_INVALID_VALUE`.

With this patch the hook of 0002 asks the translator for more (`--shared-in-global`), and PTX that
uses shared memory goes through it too. For every kernel `K` that uses shared memory the translator
adds `K__gshared`, the same kernel with the block's shared memory in a slice of a buffer in global
memory, and `K__gshared_cfg`, three u64 the driver fills in (the buffer's address and the bytes per
block; the third is the kernel's static shared memory). The driver then

* accepts a shared-memory size the device refuses when the kernel has such a variant;
* launches the variant when the kernel's static plus the launch's dynamic shared memory exceed what
  a block has, with a buffer of one slice per block; block b, counted x + nx·(y + ny·z), uses the
  slice at address + b·stride;
* leaves every launch that fits on real shared memory, and every module without variants, as before.

The configuration is read when a launch runs, so before it changes, and before a launch on another
stream than the last, what was already launched is waited for. The variant is slower than shared
memory and takes blocks × stride bytes of device memory.

The translator checks the variants bit for bit against NVIDIA's PTX in its interpreter (every
kernel of its corpus that uses shared memory, plus tests for partial `cp.async` copies and every
`ldmatrix` shape), and all 75 kernels that use shared memory in the PTX NVIDIA's Audio Effects
loads get one that compiles for gfx1201. The driver side type-checks. Neither has run on a GPU.

## 0002: load-time translation of SASS-only modules, and of PTX ZLUDA cannot parse

ZLUDA compiles PTX and ignores NVIDIA machine code, so a module that carries only an sm_86 cubin
used to load as an empty module, and every kernel lookup in it failed. TensorRT loads the
Myelin-generated kernels of NVIDIA's denoiser engine this way (`docs/compat-research.md`, 5a).

With this patch, when a module has no PTX at all, ZLUDA collects its sm_86 ELF images (a raw cubin
passed to `cuModuleLoadData`, or ELF entries of a fatbinary) and, if `ZLUDA_SASS_TRANSLATOR` is set,
pipes each through the translator's hook (`sasslift translate --stdin`). The PTX that comes back is compiled
and loaded like any other. Modules that carry PTX are not affected.

| variable | meaning |
|---|---|
| `ZLUDA_SASS_TRANSLATOR` | path of `translate_module.py`; unset turns the feature off |
| `ZLUDA_SASS_PYTHON` | Python to run it with (default `python`) |
| `ZLUDA_SASS_TRANSLATOR_LOG` | file to append the translator's one-line JSON reports to (default: standard error) |

PTX that ZLUDA's parser does not accept is handled by the same hook: a PTX module with a `wmma` or
`red` statement is piped through `translate_module.py --stdin`, which rewrites those statements
(the translator's `ptx_rewrite`) and returns PTX that ZLUDA compiles. NVIDIA's Video Effects
Upscale kernels use f16 `wmma` (m16n16k16, m32n8k16) with fragments built by hand, so the rewrite
reproduces the fragment layout ptxas uses for sm_86 (two `mma.m16n8k16` per `wmma.mma`, per-lane
loads and stores in the `mma` fragment layouts); the AR BodyDetection/BodyPoseEstimation kernels use
`red.global.add.noftz.f16x2`, rewritten as `atom` with a scratch result. Every f16 `wmma` form
(three shapes, both layouts, f16/f32 accumulators, shared/global/generic addresses, with and without
a stride) is compared bit for bit with ptxas's own SASS for the same kernels, lifted by the
translator, and with NumPy matrix products (`wmma_products`, `wmma_memory`, `wmma_matmul` in
the translator's `testkernels.py`); swapping a tile, dropping the duplicated registers or
transposing a fragment makes those tests fail. Other `wmma` types (bf16, tf32, integer, f64) are
refused, and the module is then compiled unchanged and fails as before.

Since a raw cubin reaches the driver as a bare pointer, the patch computes its length from the ELF
section and program headers. That length equals the file length for all 37 cubins NVIDIA's loader
passed to the mock driver. The new code (`zluda/src/impl/sass_translator.rs`) has unit tests, and
an integration test that runs it against the real translator with a cubin built for this project;
both pass. It has not run inside ZLUDA on a GPU.

## 0001: what it changes

| Area | Change | Why |
|---|---|---|
| `set` (parser) | destination types extended to the PTX ISA list: `.u16 .s16 .u32 .s32 .f32 .f16 .bf16` | NVIDIA's `ConvertPowerToDbKernelHalf` (cuda_fp16 `hlog10`) uses `set.eq.f16.f16`; TensorRT's tensor checker uses `set.nan.f16.f16` |
| `mma` (parser, AST, call naming) | new shapes/types: `m16n8k8` f16/bf16/tf32 (f32 accumulate) and f16 (f16 accumulate); `m16n8k16` f16 accumulate; `m16n8k16` and `m8n8k16` s8; `.satfinite` for all s8 forms. `MmaDetails` gains `shape`, `ab_tf32`, `satfinite`; operand widths follow the PTX ISA fragment tables | these are the forms TensorRT 10.4's Ampere kernels use that ZLUDA rejected |
| `mma` (GPU library, `zluda_ptx_impl.cpp`) | 10 new entry points built on ZLUDA's existing fallback (DPP quad rotation + `ds_bpermute`), with a tf32 dot product (low 13 mantissa bits ignored, as on NVIDIA hardware) and saturating int8 dot products | needed for the new forms to run |
| `.pragma` (parser) | accepted and ignored at module level | TensorRT emits `.pragma "abi_param_reg all";` before `.extern .func` |
| `fma` (parser) | scalar `.bf16` accepted alongside `.bf16x2`/`.f16x2` | PTX ISA allows it; one TensorRT plugin uses it |
| `prefetch` (AST) | address operand no longer `relaxed_type_check` | a plain 64-bit address (`prefetch.global.L1 [%rd1]`) was rejected as `MismatchedType` while `[%rd1+128]` worked; 10 of 11 such failures in a TensorRT sample |
| `set` into packed-half registers (AST, implicit conversions) | `set`/`set.bool` destinations use relaxed checking, and same-size integer results may be stored into `.f16x2`/`.bf16x2` registers as a bit copy | NVIDIA's cuda_fp16 NaN-aware max/min: `{.reg .f16x2 sela; set.gtu.u32.f16x2 sela, a, b; and.b32 d, sela, a;}` |
| `tld4` (parser, AST, call naming, GPU library) | `tld4.{r,g,b,a}.2d.v4.{f32,s32,u32}.f32` without offset, depth compare or residency predicate, lowered to `image_gather4_lz` with the component as its dmask. PTX returns the footprint "in counter-clockwise order starting at lower left", which is also the order of AMD's gather. `.r`/`.g`/`.a` become keywords, so vector member suffixes now accept those tokens as well as identifiers | NVIDIA's VFX Upscale kernels gather r, g and b of the bilinear footprint |
| `ldmatrix` (call naming, GPU library) | `.x1`, `.x1.trans` and `.x2.trans` (only `.x2`, `.x4`, `.x4.trans` existed; `.x1` returned `Todo`) | used by TensorRT's tensor-core kernels |
| `%clock`, `%clock64` (passes, GPU library) | `%clock64` special register added; both implemented with the shader cycle counter (`sreg_clock` was referenced but never defined, so `%clock` failed at link) | TensorRT's `delayKernelEx` uses `%clock64`; an untranslatable module can break module registration |
| private driver table `{D2688BF2-8371-E24F-9469-8177C8CCEC27}` (`dark_api`, `zluda/src/impl/driver.rs`) | new `dark_api` module `c4g` with slot 1 `c4g_create_context(CUcontext*, params, CUdevice)`, implemented as ordinary context creation; served by `cuGetExportTable` | NVAudioEffects creates its CUDA context only through this table; without it `NvAFX_CreateEffect` fails (found by the mock-driver run, `docs/compat-research.md` section 5a) |
| NVAPI (`nvapi`) | `NvAPI_EnumPhysicalGPUs`, `NvAPI_GPU_GetBusId`, `NvAPI_GPU_GetBusSlotId`, `NvAPI_GPU_GetArchInfo` (v1/v2), `NvAPI_GPU_GetGPUInfo` (v1/v2), all describing the one CUDA device ZLUDA exposes: PCI bus/slot from its attributes, architecture from its compute capability, RT/tensor core counts from its multiprocessor count | NVAudioEffects accepts a device only if NVAPI lists a GPU with the same PCI bus/slot, architecture >= Turing and tensorCores > 0; it reads the GPU count uninitialised when enumeration fails, which crashed it |
| CUDA driver functions (`zluda`: `memory.rs`, `array.rs`, `stream.rs`, `graph.rs`, `driver.rs`) | `cuMemcpy2DAsync_v2` (`hipMemcpyParam2DAsync`), `cuMemcpy3DAsync_v2` (`hipDrvMemcpy3DAsync`), `cuArray3DGetDescriptor_v2`, `cuStreamGetFlags`, `cuOccupancyMaxActiveBlocksPerMultiprocessor` (the `_WithFlags` form with default flags), `cuGraphCreate`, `cuMemcpy` | the mock runs log the first call of every driver function (`compat/mockcuda/api_census.py`): of the 78 that NVIDIA's audio, video and AR runtimes call, these 7 were missing from ZLUDA. `NvCVImage_Transfer` uses `cuMemcpy2DAsync_v2`, so every Video Effects and AR run, and the audio denoiser, would have failed at their first image or buffer copy; NvAFX creates its CUDA graphs with `cuGraphCreate` |
| `cuGetErrorName` (`zluda`) | implemented (35 codes, mirroring `cuGetErrorString`) | imported by NVAudioEffects; returned NOT_SUPPORTED |
| cuBLASLt (`zluda_blaslt`, `zluda_common`) | implements `cublasLtMatmulAlgoInit`, `cublasLtMatmulAlgoConfigSetAttribute/GetAttribute`, `cublasLtMatmulAlgoCapGetAttribute`, `cublasLtMatmulAlgoCheck`, `cublasLtGetProperty`; `cublasLtGetVersion` no longer panics (`todo!()`); `cublasLtMatmul` accepts a NULL algorithm (documented cuBLASLt behaviour, previously `INVALID_VALUE`). Explicitly configured algorithms carry a marker and are resolved by hipBLASLt's heuristic for the concrete descriptors, cached until a descriptor changes | TensorRT 10.4 resolves these functions to restore cuBLASLt tactics stored in an engine |

## Rebuilt GPU library (`bc/`)

ZLUDA's build embeds the committed `ptx/lib/zluda_ptx_impl*.bc` rather than compiling the `.cpp`, so
the patched library is shipped here, rebuilt with ZLUDA's own clang (built from its LLVM submodule,
`rocm7101`) and AMD device libraries from the same tree, using the procedure in the `.cpp`'s header.
`rebuild_gpu_library.sh` reproduces it from pinned sources (ROCm HIP/clr headers at `rocm-7.1.0`); a
rebuild from fresh clones is byte-identical to `bc/SHA256SUMS`. `build_zluda_windows.py` installs these
files before building. The bitcode includes AMD's ROCm Device Libraries (ocml), which are under the
University of Illinois/NCSA Open Source License, alongside ZLUDA's Apache-2.0/MIT code.

## What is verified, and how

- **Driver and NVAPI changes** (`c4g` table, NVAPI functions, `cuGetErrorName`): ZLUDA's driver crate
  builds with them (Linux); called on the CPU, ZLUDA's built `libnvcuda.so` returns the `c4g` table
  (16-byte table, slot 1 set), still rejects unknown IDs, and names error codes. The `nvapi` crate
  cross-builds for `x86_64-pc-windows-gnu`, and that `nvapi64.dll`, installed as NVAPI under Wine,
  lets NVIDIA's unmodified NVAudioEffects pass its GPU check and load the denoiser against
  `compat/mockcuda` ([M] in the research document: no GPU code ran).

- **Parser coverage** (`ptx_census/`, ZLUDA's own `ptx_parser` over every PTX module NVIDIA ships):

  | Source | Before | After |
  |---|---:|---:|
  | NVAudioEffects.dll 1.6.1.2 (6 modules) | 5 | 6 |
  | TensorRT 10.4.0.26 `nvinfer_10.dll` (155) | 153 | 155 |
  | TensorRT 10.4.0.26 builder library (7,408) | 5,064 | 6,936 |

  The remaining 472 builder modules are almost all sparse `mma.sp` (not implemented yet). Adding
  `tld4` changed no result: the same files parse cleanly before and after (7,569 modules).
- **Fragment algorithm** (`mma_fragment_sim.py`): a 32-lane simulation of the DPP/`ds_bpermute`
  gather reproduces A·B+C exactly for all four new shapes and both existing ones.
- **cuBLASLt algorithm handling** (`blaslt_algo_test/`): the marker/configuration encoding is unit
  tested standalone (3 tests); `zluda_blaslt` type-checks with the changes on Linux. Its Windows-only
  version lookup has not been compiled yet.
- **Offline compilation to RDNA4 with the rebuilt library** (`zoc --arch=gfx1201`): NVAudioEffects
  6/6 modules; TensorRT runtime 155/155; TensorRT builder sample 118/120 (the 2 left need run-time
  linking of `.extern .func`); all 10 `mma` test kernels; `ldmatrix` x1/x2.trans; TensorRT's
  `delayKernelEx`. Before the patch: 75/120 builder sample, 154/155 runtime.
- **Offline compilation to RDNA4 before the library rebuild** (ZLUDA's `zoc`, `--arch=gfx1201`, LLVM fork `rocm7101`):
  all 6 NVAudioEffects modules compile to `gfx1201` code objects with all 42 NVIDIA kernels present
  (ELF machine flag `0x4e`, `amdgcn-amd-amdhsa-unknown-gfx1201`); 154 of 155 TensorRT runtime modules
  compile; the last one (`delayKernelEx`) and the 7 new `mma` forms translate and fail only at link,
  on functions that live in the GPU library still to be rebuilt.
- **Not verified:** nothing has executed on an AMD GPU. ZLUDA's own test suite needs a ROCm GPU stack
  to start and has not been run. `compat/probes.py mma` is the hardware test:
  one kernel per form, checked against NumPy, runnable on NVIDIA (ground truth) and on AMD under ZLUDA.

- **Translation of TensorRT builder kernels** (120-module random sample of those that parse):
  75 compiled to `gfx1201` before these fixes; all remaining failures were then classified, and after
  the `prefetch`, packed-half `set` and `ldmatrix` fixes the only failures left are (a) link errors on
  GPU-library functions this patch adds (pending the library rebuild) and (b) 2 modules that declare
  `.extern .func` and need run-time linking (`cuLinkCreate`/`cuLinkAddData`/`cuLinkComplete`, not
  implemented in ZLUDA). `ptx_reduce.py` reduces a failing module to a minimal reproducer.

## Reproducing the census

Put `ptx_census/` next to a ZLUDA checkout named `vosen_ZLUDA` (or edit the path in its
`Cargo.toml`), extract PTX from your own copies of the NVIDIA DLLs with
`compat/fatbin_census.py`'s `iter_containers`/`decode_entry`, and run
`cargo run --release -- <dir of .ptx files>`. Extracted PTX stays on your machine.
