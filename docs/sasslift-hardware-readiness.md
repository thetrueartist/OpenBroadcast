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

The corpus has 61 kernels: 31 written by hand to cover specific instruction semantics and 30 produced by
the fuzzer. Together they use 141 distinct opcode-and-modifier forms across 3,688 SASS instructions. Five
use shared memory (one of them sized at launch) and one uses local memory. Each kernel comes with its lifted PTX, NVIDIA's own PTX for
the same source, the input buffers and the expected outputs.

The script also checks host-to-device and device-to-host copies at 4 KiB and 1 MiB, `cuMemsetD8`, and a
hand-written smoke kernel that does not go through the lifter. It records launch latency, module load
time for the first and second load of the same PTX, and device, driver and HIP versions.

## Expected results

With this repository's patched ZLUDA: 61 of 61 correct. With upstream ZLUDA, probably 60 of 61 (the newest
kernels have not been compiled with upstream). `warp_sync_clock`
uses `%clock64`, which upstream ZLUDA does not define, so that module fails to link with `UnknownSymbol`.
That failure is expected.

Expected values come from running NVIDIA's PTX in this project's interpreter. A kernel is only included if
its lifted PTX gives the same results in the interpreter, and, where one exists, if both match an
independent NumPy model. A wrong result on the GPU therefore points at the GPU, the driver or ZLUDA
rather than at the expected values.

Thirteen kernels contain `MUFU`, the hardware approximation unit, whose exact results differ between
vendors. Their float outputs are compared with a tolerance of about 8 ulp, and the report lists which
outputs were compared that way. Integer outputs are always compared exactly: integer division also uses
a `MUFU.RCP` estimate, but corrects the quotient exactly afterwards.

Launch times from a `--simulate` run measure the interpreter, not a GPU.

## Evidence so far

| claim | evidence |
|---|---|
| Lifted PTX computes what the SASS computes | 46 of 46 hand-written kernels give bit-identical results to NVIDIA's PTX for the same source, and match a NumPy model where one exists. Both are run in this project's interpreter. |
| Holds on unusual inputs | About 12,800 fuzzed kernels over int, uint, float, half and double, with NaN, infinities, subnormals, signed zeros, INT_MIN and overflow boundaries in the inputs. The latest run of 1,000 found no mismatches. |
| ZLUDA accepts the lifted PTX | 76 of 76 compile to gfx1201 with this repository's patch. Upstream ZLUDA compiled 53 of the earlier 54 (all but `warp_sync_clock`); it has not been rebuilt here since. |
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
to NVIDIA's `min.f64` and is therefore refused.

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
