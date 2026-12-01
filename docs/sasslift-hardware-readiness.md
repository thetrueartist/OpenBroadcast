# SASS-to-PTX lifter: hardware test

How to run the lifter's test corpus on an AMD GPU, what it checks, and what is still unknown.

None of the results in this document come from a GPU. They come from NVIDIA's compiler, ZLUDA's
offline compiler and this project's PTX interpreter.

## Running it

On Windows with an AMD GPU (the target so far is RDNA4, gfx1201), from a clone of this repository:

```bash
python compat\sasslift\windows_hw_test.py --dir C:\sasslift
```

Requirements: Python 3.9+ and NumPy. No CUDA toolkit, NVIDIA tools or C compiler are needed; the corpus
in the repository already contains the inputs and expected outputs.

The script stops at the first step that fails and prints the reason:

1. Check Python and NumPy (installs NumPy if missing).
2. Find a ZLUDA build, or build one with `compat/build_zluda_windows.py`.
3. Check the AMD driver, the HIP SDK and `HIP_PATH`.
4. Run the corpus through `hw_validate.py`. Each kernel runs in its own subprocess, so a hang or crash
   only affects that kernel.
5. Write `results\report.md`, `results\results.json` and `results.zip`.

Options:

| option | effect |
|---|---|
| `--zluda <dir>` | use an existing ZLUDA directory containing `nvcuda.dll` |
| `--skip-build` | do not try to build ZLUDA |
| `--simulate` | run the corpus through the interpreter instead of the GPU, to check the setup. Not a hardware result |

If you run it, please attach `results.zip` to an issue. It contains the report, the full JSON, the
device and driver details, and any crash output.

## What it tests

The corpus has 88 kernels: 58 written by hand to cover specific instruction semantics and 30 produced by
the fuzzer. Together they use 244 distinct opcode-and-modifier forms across 7,072 SASS instructions. Nine
use shared memory (one of them sized at launch) and thirteen run as whole warps (tensor cores, shuffles,
matrix loads). Each kernel comes with its lifted PTX, NVIDIA's own PTX for the same source, the input
buffers and the expected outputs.

Four kernels (`wmma_products`, `wmma_memory`, `wmma_matmul`, `reductions`) also carry their NVIDIA PTX
as `ptx_rewrite.py` rewrites it (`wmma` and `red`, which ZLUDA cannot parse). The script runs that
version as a second variant, `<name>@rewritten`, against the same expected outputs, so the rewrite that
NVIDIA's Upscale and body-tracking kernels depend on is tested on the GPU independently of the lifter.

The script also checks host-to-device and device-to-host copies at 4 KiB and 1 MiB, `cuMemsetD8`, and a
hand-written smoke kernel that does not go through the lifter. It records launch latency, module load
time for the first and second load of the same PTX, and device, driver and HIP versions.

## Expected results

With this repository's patched ZLUDA: 92 of 92 correct (88 kernels and 4 rewritten variants). Upstream
ZLUDA has not been tried on this corpus; it lacks `%clock64` (`warp_sync_clock`) and several `mma`
forms, so some failures there are expected. A `--simulate` run of the script passed 87 of 87 on the
previous 83-kernel corpus.

Expected values come from running NVIDIA's PTX in this project's interpreter. A kernel is only included if
its lifted PTX gives the same results in the interpreter, and, where one exists, if both match an
independent NumPy model. A wrong result on the GPU therefore points at the GPU, the driver or ZLUDA
rather than at the expected values.

Nineteen kernels contain `MUFU`, the hardware approximation unit, whose exact results differ between
vendors. Their float outputs are compared with a tolerance of about 8 ulp, and the report lists which
outputs were compared that way. Integer outputs are always compared exactly: integer division also uses
a `MUFU.RCP` estimate, but corrects the quotient exactly afterwards.

Launch times from a `--simulate` run measure the interpreter, not a GPU.

## Evidence so far

| claim | evidence |
|---|---|
| Lifted PTX computes what the SASS computes | 58 of 58 hand-written kernels give bit-identical results to NVIDIA's PTX for the same source, and match a NumPy model where one exists. Both are run in this project's interpreter. |
| The `wmma`/`red` rewrite matches ptxas | Every f16 `wmma` form and the `red` forms NVIDIA's runtimes use give bit-identical results to ptxas's sm_86 SASS for the same kernels (lifted), and the matrix products match NumPy. Mutations of the fragment layout are detected. |
| Holds on unusual inputs | About 19,800 fuzzed kernels over int, uint, float, half and double, and since this round about 4,600 in the `conv` family (conversions and approximate intrinsics), with NaN, infinities, subnormals, signed zeros, INT_MIN and overflow boundaries in the inputs. The latest runs on the current translator, 500 `conv` kernels and 400 over the other types, found no mismatches. |
| ZLUDA accepts the lifted PTX | 88 of 88 compile to gfx1201 with this repository's patch, and so do the 4 rewritten variants. Upstream ZLUDA compiled 53 of an earlier 54 (all but `warp_sync_clock`); it has not been rebuilt here since. |
| Lifted PTX runs correctly on AMD hardware | Not tested yet. |
| Translation is deterministic | Repeated lifts give byte-identical PTX. |
| Unsupported input is rejected | Unknown opcodes and modifiers are rejected by name; 11 kinds of malformed input are tested. |

### Defects found by fuzzing

Six in the lifter: `IMAD.HI` treating its 64-bit register-pair addend as one word; inverted `LOP3`
predicate polarity; float immediates read as bit patterns; `FSEL` immediates read as integers; `I2F`
ignoring its rounding mode; and a guard-predicate change that emitted a second `not.pred`.

Six in the interpreter, where the lifted PTX was correct and the interpreter's reading of NVIDIA's PTX
was wrong: NaN handling in `min`/`max`; float-to-float rounding to integer; the sign of zero; `popc`,
`brev` and `clz` reading only 32 bits of 64-bit operands; `rcp`, `sqrt` and similar reading only 32 bits
of doubles; and missing `bfe`, `bfi` and `shf`.

### Defects found by the Video Effects kernels

Writing kernels for the instructions TensorRT's video models use found four more interpreter gaps.
Because NVIDIA's PTX and the lifted PTX run in the same interpreter, a gap that affects both sides the
same way cannot show up as a mismatch; the NumPy models caught them.

* `.ftz`, `.sat` and the directed rounding modes (`.rz`, `.rm`, `.rp`) on float arithmetic were
  ignored. They are now applied, with directed rounding computed exactly from rationals. Earlier FTZ
  kernels had only been checked on inputs whose results were not subnormal.
* `ld.param.v2`/`.v4` read only the first element (nvcc uses `ld.param.v2.u8` for byte structs).
* Vector loads of `s8`/`s16` did not sign-extend each element.
* `ld.global.L2::128B` was read as a label followed by an instruction.
* An inline-asm scope written on one line, `{ .reg .pred p; setp ...; cp.async ...; }`, was parsed
  as a single declaration and everything after it silently dropped.
* `activemask` in lockstep mode did not write its destination.
* Converting an infinity to an integer raised instead of saturating.

The same kernels found two defects in the lifter. `F2I` with no rounding modifier was lifted with
truncation, but it rounds to nearest (ptxas emits `F2I.NTZ` for `cvt.rni`, `F2I.TRUNC.NTZ` for
`cvt.rzi`); the two kernels that had exercised it converted integral values, where the modes
agree. And `.STRONG.GPU`/`.STRONG.SYS` loads and stores (`ld.relaxed`, the load of `ld.acquire`,
volatile accesses) were lifted as weak accesses, which on AMD may be served from a cache that other
blocks' writes do not reach; they are now `ld/st.relaxed.<scope>`, and `CCTL.IVALL` a GPU fence.

A later fuzz campaign found one more lifter defect, in recognising ptxas's correctly-rounded
reciprocal: in `c ? __frcp_rn(a) : __frcp_rn(-b)` the second construct was matched to the first
branch's `MUFU` estimate, because it looked for the estimate in straight-line order, and the
negation folded into `MUFU.RCP R0, -R5` was dropped. Estimates must now be on the path to the call,
and the routine's input is followed through ptxas's exact negated copy (`FADD Rd, -Rs, -RZ`).

### Defects found by the tensor-core and conversion kernels

The kernels written for `wmma`, `red`, `MOVM` and 64-bit conversions (needed by the Upscale and AR
kernels) found three more interpreter defects, again only through their NumPy models:

* `atom`/`red` on `.f16x2` added the 32-bit word as an integer instead of each half as a float.
* `cvt.rz`/`.rm`/`.rp` to f16 rounded to nearest; and 64-bit integers converted to float went
  through a double first, rounding twice, with the f64 directed modes ignored. Both are now rounded
  once, exactly.
* Values between 65519 and 65520 overflowed to infinity when rounded to f16; only 65520 and above
  do (65520 is the tie between 65504 and 2^16, which rounds to even, i.e. to infinity).

### Defects found by NVIDIA's AR and audio kernels

Translating every kernel the AR features and the audio super-resolution effect load found one
wrong translation and several needless refusals. Each fix came with a kernel of this project's own
that reproduces the pattern from source, or with synthetic SASS where ptxas 12.6 does not emit it.

* **Wrong results**: `MUFU.SIN`/`MUFU.COS` take their argument in revolutions (ptxas scales by 1/2pi
  with `FMUL.RZ` first), but were lifted as PTX `sin`/`cos.approx`, which take radians. No earlier
  kernel used `__sinf`/`__cosf`. The pair is now lifted as `sin.approx` of the original argument,
  saved at the `FMUL.RZ` because ptxas may reuse its register before the `MUFU`
  (`sin_after_division`); a lone `MUFU.SIN` converts revolutions to radians. Of the 361 kernels
  NVIDIA's runtimes used in the mock runs, only the audio super-resolution's six `__sinf` kernels
  contain these instructions, and they were refused until this fix, so no earlier translation was
  affected.
* Registers written as pairs or quads (`IMAD.WIDE`, 64- and 128-bit loads, double operations) were
  counted as one register in two analyses. A 128-bit load did not clear the MUFU taint of the
  three upper registers, and a 64-bit result looked like a read of a slow path's output.
* The MUFU taint check was flow-insensitive whenever a kernel called a local routine (ptxas's
  shuffle helpers), and ignored predicates, so `expf` after a warp shuffle and `__sinf` on values
  loaded under the same predicate as a stale integer-division estimate were refused. It now follows
  calls and returns, treats a value written under a predicate as clean for readers under the same
  predicate until that predicate is rewritten, and uses what a conditional branch implies on each
  edge. Synthetic cases check both directions (still refused when the predicates differ).
* A slow path's result register was found by scanning the caller's code after the call, which
  picked up scratch registers. It is now the register copied before the fast path rejoins, else one
  the routine writes on every path to `RET`, excluding the return address; and a routine whose
  input register also carries its return address no longer loses that input (`slowpath_results`).
* The `-ftz=true` slow paths (`*_ftz_f32_slowpath`) were not recognised (`ftz_slowpaths`).

The interpreter had one more defect, again caught only by a model: `.ftz` on `rcp`, `sqrt` and the
other unary operations did not flush a subnormal result.

### Defects found by the conversion fuzz family

A fifth fuzz family, `conv`, builds float trees that also pass through conversions and approximate
intrinsics: f16 packing and directed rounding, float to and from 64-bit integers in every rounding
mode, f64 to f32, `__saturatef`, `__fdividef`, and MUFU's sine, cosine, exponent, logarithm and
reciprocal square root. Its first 40 kernels found 28 failures, from these causes:

* **Wrong results** (lifter):
  * `F2F` accepted `.RP`/`.RM`/`.RZ` and then rounded to nearest, both f32 to f16
    (`__float2half_ru`/`_rd`) and f64 to f32 (`__double2float_rz` and friends). It also accepted
    and ignored `.PACK_AB`, which it now rejects.
  * `__sinf(-x)` and `__cosf(-x)`: ptxas folds the negation into the scaling constant
    (`FMUL.RZ y, x, -1/2pi`). The pair was not recognised, so the lone `MUFU` path converted
    revolutions back to radians and lost precision.
  * A `MUFU.SIN` behind a branch, sharing its `FMUL.RZ` with a `MUFU.COS` before the branch: the
    pair was only searched for inside one basic block. The search now follows single-predecessor
    chains, so the `FMUL` dominates the `MUFU`. For an argument of 1e20 the old result had the wrong
    sign.
  * `c ? __frcp_rn(x) : 1.0f`: ptxas used the select's join label as the join of the reciprocal's
    fast and slow paths too, and the exact reciprocal written at that label overwrote the 1.0 on
    the other path. It is now written where the fast path falls into the join; the slow path
    already gets it at its call. Of the 70 reciprocal and square-root constructs in NVIDIA's used
    kernels, none shares its join, so no earlier translation was affected.
* **Refused, now lifted**: `F2I` to 64-bit integers (`F2I.S64`, `.U64`, `F2I.S64.F64`) and
  `F2FP.MERGE_C` (one conversion into the low half; the high half is C's low half, as ptxas's use
  of the two halves shows).
* **Refused needlessly**, by the MUFU taint check:
  * It treated a directed-rounding `F2F` as part of a correctly-rounded sequence, so rounding the
    result of an ordinary division down to f16 was refused. None of ptxas's divide, reciprocal or
    square-root sequences (f32 in every rounding mode, with and without `-ftz`, and f64) uses one,
    so `F2F` was dropped from the check.
  * It treated the trig scaling `FMUL.RZ y, x, 1/2pi` as a refinement whenever x came from a MUFU
    (`__sinf(__expf(a))`). That form is now exempt; other directed multiplies are not. This was the
    most common refusal in the family: refusals fell from 5% to 2% of kernels.
* **Interpreter**, where NVIDIA's PTX was read wrongly:
  * `cvt.sat.f32.f32` (`__saturatef`) ignored `.sat`. It now clamps, and NaN and -0.0 give +0.0:
    ptxas compiles it to `FADD.SAT x + 0`, and fuses `mul` with it into `FMUL.SAT`.
  * `div.approx.f32` (`__fdividef`) divided exactly. It is now a reciprocal times the dividend,
    after scaling a subnormal divisor by 2^24, as ptxas builds it.
  * Directed rounding to f16 lost the sign of a zero result: rounding -3.1e-8 up gave +0.0.
  * `lg2`, `ex2` and `rsqrt.approx.f32` were computed exactly. ptxas builds them from MUFU with
    range fix-ups that round once more (a subnormal operand of `lg2`/`rsqrt` is scaled by 2^24 and
    the result corrected; `ex2` below -126 is `ex2(x/2)` squared), so `__logf` of a subnormal
    differed by an ulp. The interpreter now builds them the same way.

The fuzzer keeps the arguments of `__sinf`/`__cosf` finite. ptxas assumes their results lie in
[-1, 1] and folds comparisons on that basis (`3.25f > __cosf(c)` becomes true), while `cos.approx` of an
infinity is NaN. So for those inputs the SASS, which is what NVIDIA's GPU runs and what the lifter
reproduces, disagrees with a literal reading of NVIDIA's PTX.

`directed_conversions` reproduces the conversion cases from source, with a NumPy model, and a parametrised test
keeps each of the other findings fixed. In the 513
kernels NVIDIA's runtimes used in the mock runs there is no directed `F2F`, no `MERGE_C`, no 64-bit
`F2I`, no `FADD.SAT` and no negated trig constant, so no earlier translation was affected.

### Signed integers

Signed overflow is undefined in C++, and nvcc relies on that. For example, it compiles `abs(a * a)`
without any `IABS`, since a product is assumed non-negative. NVIDIA's PTX and NVIDIA's SASS can then
give different results for the same source, so elements whose value depends on an overflow are left
out of the comparison. In the current fuzzer that leaves about 42% of signed-integer elements
compared, against 100% for unsigned. The two share the same lifter code, which differs only in the
signedness modifiers. Trees that are undefined for every input (about 3% of signed trees) are skipped.

### Refusals

About a third of fuzzed kernels are refused, all of them float or double. Most contain the
correctly-rounded divide, square root or reciprocal sequence described below. The next most common
cause is `DSETP.MIN`/`DSETP.MAX` (double min/max), whose second predicate output could not be matched
to NVIDIA's `min.f64` and is therefore refused. Double division (`MUFU.RCP64H` and
`__cuda_sm20_div_rn_f64_full`) is not translated yet; none of NVIDIA's kernels used in the mock runs
divides in double.

## Open questions

Roughly in order of how likely they are to cause failures:

1. ZLUDA at runtime. Everything compiles offline, but loading, argument binding and launching on RDNA4
   are untested. If the smoke kernel fails, the problem is in ZLUDA or the driver, not the lifter.
2. `MUFU` accuracy on AMD. `sqrtf` refines a `MUFU.RSQ` estimate and is only correctly rounded for an
   estimate within NVIDIA's error bound. A few ulp of difference is expected and allowed for. A larger
   difference would mean AMD's approximation is further off than assumed.
3. The shared-memory window. `generic_pointer` and `atomic_generic` rely on constant bank 0 offsets
   0x18/0x1C holding the base of the generic address window for shared memory. This is undocumented.
   NVIDIA's PTX for the same source uses `cvta.shared.u64`, and the SASS only uses the constant as a
   64-bit add onto a shared address, but it has not been confirmed on hardware.
4. Warp width. Warp-level kernels assume 32 lanes. RDNA4 runs wave32, so this should hold;
   `warp_shuffle`, `warp_vote` and `warp_sync_clock` would show it if not.
5. Atomics and ordering. The interpreter runs threads one at a time, so contention is never tested.
   `atomic_return`, `atomic_generic` and `generic_pointer` (`__threadfence_block`) are the relevant
   kernels.
6. 64-bit compares. `ISETP.EX` is covered by a single kernel.
7. Register pressure. The lifter does not allocate physical registers. How well ZLUDA's allocator
   handles the lifted PTX is unknown; problems here would show up as slowness, not wrong results.

## Known limitations

* ptxas's correctly-rounded `div.rn.f32`, `rcp.rn.f32` and `sqrt.rn.f32` constructs are replaced by
  the exact PTX instructions (docs/compat-research.md, 5e). Other `MUFU` estimates refined with directed
  rounding are refused, as are `FCHK` outside such a division and the flush-to-zero variants.
* Tensor cores, texture and surface memory and `cp.async` are not implemented. Kernels using them are
  refused by name.
* `HSETP2`, `F2IP`, `S2UR`, `WARPSYNC` and `YIELD` have handlers that no test reaches, because ptxas
  emits other instructions for the source that would normally produce them.
* 12 uniform-datapath opcodes are only covered through the vector instruction that shares their
  handler. ptxas decides when to use uniform registers and did not do so for any test kernel.

## If it fails

Attach `results.zip` to an issue either way. To narrow it down:

1. Smoke kernel failed: ZLUDA or driver problem.
2. Memory round trips failed: problem below the lifter.
3. Several kernels failed: compare their opcode lists in `results.json` for a shared instruction.
4. A `device_specific` kernel failed: compare `max_relative_error` with the tolerance. Slightly over
   points at `MUFU` accuracy; far over points at a bug.
5. A kernel crashed: its output is captured in the archive.

## See also

* [sasslift-coverage.md](sasslift-coverage.md): instruction coverage matrix, generated from the source.
* [sasslift-performance.md](sasslift-performance.md): translation cost and code size.
* [compat-research.md](compat-research.md): the wider interoperability research.
* [../compat/sasslift/README.md](../compat/sasslift/README.md): design and usage.
