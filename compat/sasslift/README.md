# sasslift: an Ampere SASS to PTX instruction lifter

A standalone binary translator from NVIDIA's GPU machine code (SASS, `sm_86`) to PTX, the
virtual ISA that ZLUDA, LLVM and NVIDIA's own tools consume. It is compiler research on an
instruction set, developed and validated exclusively against **kernels written for this project**
and compiled with NVIDIA's freely redistributable compiler.

It contains no NVIDIA model weights, no kernels extracted from any product, and no decryption of
anything. Its test corpus (`testkernels.py`) is ordinary CUDA C++ written here.

## Why PTX and not LLVM IR

Published SASS lifters target LLVM IR: [NVLift](https://github.com/purseclab/Sass-LLVM-Lifter)
(NDSS BAR 2026; 47 instructions, SM75, semantics verified on 5 of 11 kernels) and
[CuLifter](https://arxiv.org/html/2604.27486) (SM75/90/100/120, not SM86). Both identify
**register type recovery** as the central difficulty: SASS registers are untyped 32-bit slots, so
the same `R5` may hold an integer, a float, half of an address or a packed `f16x2` at different
points, and a typed IR needs that resolved. CuLifter solves it with constraint propagation and
conflict detection.

Targeting PTX removes the problem instead of solving it. PTX instructions carry their own type
while `.b32` registers do not, so every SASS register becomes one `.b32` PTX register for the
whole kernel and each instruction builds short-lived typed views around it:

```
FFMA R9, R2, c[0x0][0x17c], R5
    mov.b32    %f1, %r2;        // bit-reinterpret, free after copy propagation
    mov.b32    %f2, %pr7;
    mov.b32    %f3, %r5;
    fma.rn.f32 %f4, %f1, %f2, %f3;
    mov.b32    %r9, %f4;
```

64-bit values use PTX register-pair moves (`mov.b64 %rd1, {%r2,%r3}`), which is exactly how SASS
names an aligned pair as `R2.64`. No type inference runs anywhere in this lifter.

## Layout

| File | |
|---|---|
| `toolchain.py` | fetches the pinned public CUDA components (nvrtc, ptxas, nvdisasm) by SHA-256, and reads kernel parameter layouts from a cubin's own `.nv.info` |
| `sassir.py` | `nvdisasm` text to a structured instruction IR. Syntax only, no semantics |
| `ptxbuild.py` | the untyped register file, typed views, constant-bank and address lowering |
| `isa.py` | one handler per opcode: the instruction semantics |
| `lift.py` | assembles a complete `.visible .entry` PTX module |
| `ptxinterp.py` | a small PTX interpreter, the differential-validation engine |
| `testkernels.py` | the self-authored validation corpus |
| `validate.py` | the whole differential pipeline |
| `to_amd.py` | lifted PTX through ZLUDA's compiler to AMD code objects |
| `fuzz.py` | differential fuzzing with randomly generated CUDA programs |
| `gpu_runner.py` | runs PTX on a real GPU over the CUDA Driver API, in pure Python |
| `export_corpus.py` | builds `corpus.zip`: lifted PTX, inputs and expected outputs |
| `hw_validate.py` | runs the corpus on a GPU and writes a report |
| `sim_driver.py` | an interpreter-backed driver, to test the harness without a GPU |
| `windows_hw_test.py` | the single command for hardware validation on Windows |

```
python compat/sasslift/toolchain.py          # fetch and verify the public NVIDIA tools
python compat/sasslift/lift.py --cu kernels/smoke.cu
python compat/sasslift/validate.py           # the full corpus
python compat/sasslift/to_amd.py --zoc <ZLUDA>/target/release/zoc
```

## Validating on real hardware

The corpus ships in this repository as `corpus.zip`, carrying each kernel's lifted PTX, its
input buffers and its expected outputs. Those expectations were produced here with no GPU, by
interpreting NVIDIA's own PTX for the same source, and every exported kernel was additionally
checked to give bit-identical results from its lifted PTX. So the test machine needs only Python
and NumPy: no CUDA toolkit, no NVIDIA tools, no compiler.

```
python compat\sasslift\windows_hw_test.py --dir C:\sasslift
```

That checks Python and NumPy, finds or builds a patched ZLUDA, checks the AMD driver and
HIP_PATH, runs every kernel **in its own subprocess** so a hang or driver crash is recorded
against one kernel instead of ending the run, compares results bit-for-bit (treating NaN
payloads as equal, since IEEE 754 leaves them unspecified), exercises memory transfer and
synchronisation, measures PTX translation time, cached reload time, launch latency and
throughput, and writes `results\report.md` plus a zip.

`--simulate` rehearses the whole flow through this project's interpreter instead of a GPU. It
tests the harness and is never hardware evidence; the report says so in its first line.

## How correctness is established

NVIDIA publishes no SASS semantics, so every handler in `isa.py` is a hypothesis, and each one is
checked empirically rather than reasoned about:

```
kernel.cu --nvrtc--> NVIDIA's PTX --ptxas--> cubin --nvdisasm--> SASS --lift--> lifted PTX
                          |                                                        |
                          +---------------- ptxinterp, identical inputs -----------+
                                              must agree bit for bit
```

Both programs also run against a NumPy model of the kernel, so a failure is attributable: if
lifted and NVIDIA's PTX agree but the model disagrees, the model is wrong; if they disagree, the
lift is wrong and the differing element is reported.

Two details of the method that turned out to matter:

* **ptxas contracts.** By default ptxas fuses a multiply and an add into `FFMA`, removing one
  rounding, so the SASS is *not* numerically equivalent to the PTX it came from. The equivalence
  pass therefore builds with `--fmad=false`. Without this a correct lift still disagrees in the
  last bits, and in an expression that cancels (`r*a - b`) the relative error is unbounded —
  2.2e-4 was observed, which is not a translation error.
* **Instruction selection is not correctness.** Reassembling the lifted PTX and comparing opcode
  histograms with the original is reported as a fidelity signal, never as pass/fail. `LEA.HI` is
  lowered here to explicit 64-bit shift-and-add PTX, from which ptxas re-selects `IADD3` plus
  `SHF.R.U64` rather than regenerating `LEA.HI`: different encoding, bit-identical results.

### Differential fuzzing

`fuzz.py` builds random expression trees over int, uint, float, half and double, renders them as
ordinary CUDA kernels, and puts each through the same pipeline. The oracle needs no model of
floating point, because both sides run the same interpreter and ptxas contraction is excluded;
integer trees are additionally evaluated in NumPy as a third implementation. Inputs are drawn
from an edge-case pool (NaN, infinities, signed zeros, subnormals, extremes, integer overflow)
as well as at random. A failure is shrunk to a minimal expression and saved under
`regressions/`, which `--regressions` replays and the test suite asserts on.

It found five real bugs that the hand-written kernels did not:

* `IMAD.HI` adds a **64-bit** addend from a register pair, not a 32-bit addend of the high word.
  ptxas's integer division depends on it, so every integer divide and modulo was wrong.
* `LOP3`'s secondary predicate output is set when the result is **non-zero**; inverted, the
  divide-by-zero fallback fired unconditionally.
* Float immediates are **values, not bit patterns**: nvdisasm prints them as a decimal when
  fractional and as a hex integer when integral, so `FADD`'s `-0x1` is `-1.0` and `0x64` is
  `100.0`. Untyped `MOV` does print raw bits, and that split is exactly the typed-read design.
* `FSEL`'s immediate follows the float rule too.
* `I2F` ignored its rounding mode, which ptxas relies on to make a reciprocal estimate err
  downward.

It also found three bugs in this project's own interpreter that had been weakening the oracle:
Python's order-dependent NaN handling in min/max instead of PTX's "return the other operand";
float-to-float integral rounding being a no-op, so `truncf` compared equal while neither side
computed it; and that rounding dropping the sign of zero, where the lifted PTX had been right.

### Current result

`python compat/sasslift/validate.py`, sm_86, 16 self-authored kernels:

| | |
|---|---:|
| lifted PTX bit-identical to NVIDIA's PTX **and** to the independent model | **16 / 16** |
| also reproduced ptxas's exact instruction selection on reassembly | 7 / 16 |

`python compat/sasslift/to_amd.py`, the same 16 kernels through **unmodified** ZLUDA:

| | |
|---|---:|
| lifted PTX compiled to AMD `gfx1201` (RDNA4) code objects | **16 / 16** |

The code objects are real: ELF machine `0xe0` (EM_AMDGPU), OS/ABI `0x40` (AMDHSA), target
`amdgcn-amd-amdhsa-unknown-gfx1201`, one kernel descriptor each. Compiling is not executing — no
GPU has run any of this — but the chain from Ampere machine code to RDNA4 machine code is closed,
and the numerical evidence for the middle step is the differential validation above.

Hypotheses the differential test **confirmed** rather than assumed:

* `I2FP` has the same semantics as `I2F`.
* The uniform datapath opcodes (`UMOV`, `UIADD3`, `ULOP3`, ...) behave as their vector
  counterparts on uniform registers.
* `PLOP3` indexes its truth table as `(Pa<<2)|(Pb<<1)|Pc`, matching `LOP3`.
* `SHFL`'s output predicate is its *first* operand, before the destination.
* `HADD2.F32` is **not** a packed add: it converts lane 0 of each operand to f32 and adds in f32,
  which is how ptxas spells an f16-to-f32 conversion. NVIDIA's own PTX for the same source is
  `cvt.f32.f16`.
* `F2FP.PACK_AB`'s first source becomes the **high** half of the packed result.
* `SHF`'s `.W` modifier selects *wrapping* of the shift amount (mod 32) over clamping it at 32,
  which is what makes a variable shift amount unambiguous.
* `VOTE.ANY Rd, Pd, Ps` writes the ballot mask to `Rd` and the reduced vote to `Pd`.

### Gaps this work found in ZLUDA's PTX front end

Lifting exercises PTX that hand-written CUDA rarely reaches, which surfaced two forms ZLUDA
(at `eb89ae3`) does not parse, both legal per the PTX ISA:

* **`lop3.b32` is not implemented at all** (`prmt.b32` is). Since a three-input bitwise function
  is the single most common thing ptxas emits for mask arithmetic, this blocks a large fraction of
  real kernels.
* **`set.CmpOp.BoolOp.f16x2.f16x2`**, the packed-half compare producing a value.

Both are worth fixing upstream. The lifter does not depend on either: it decomposes `lop3` into
and/or/not from the truth table (all 256 tables are checked exhaustively in the test suite) and
lowers the half compares to exact f32 lane comparisons. That is why `to_amd.py` reports 13/13
against an **unmodified** ZLUDA rather than needing a patch. Measured against a genuinely stock
build of upstream `eb89ae3`: 53 of the 54 corpus kernels compile. The exception is
`warp_sync_clock`, whose `%clock64` stock ZLUDA references but never defines; this project's
patch supplies it and then all 54 compile.

## Implemented instructions

The authoritative list is **`docs/sasslift-coverage.md`**, generated by `coverage.py` from the
code itself, so it cannot drift from the implementation the way a hand-written list does:

```bash
python compat/sasslift/coverage.py --out docs/sasslift-coverage.md
```

It reads `isa.py` with `ast` to find which opcodes each handler registers and which modifiers
it accepts, takes the exercised counts from opcode histograms recorded by real validation and
fuzzing runs, and compares both against the Ampere/Ada instruction set from two cited sources.
It keeps four states apart, which matters more than the totals:

| state | meaning |
| --- | --- |
| `validated` | a handler exists, and a kernel containing the instruction was lifted and its outputs compared against NVIDIA's own compiler output |
| `alias` | a uniform-datapath opcode sharing a handler with a validated vector form; ptxas decides on its own when to use the uniform register file, and no source-level arrangement reliably forces it |
| `untested` | a handler exists and no test reaches it. Code waiting for a kernel, not evidence |
| `refused` | recognised and deliberately declined, with the reason in the handler |

Anything with no handler raises `LiftError` and the kernel is **refused, not partially
translated**. A wrong guess about an undocumented instruction produces a kernel that silently
computes the wrong answer, which is worse than a refusal.

`coverage.py --sweep` re-derives the second of those two sources: it sweeps the primary opcode
field over all 4096 values and records what the pinned `nvdisasm` prints, which is a lower bound
on the architecture's instruction set obtained by asking NVIDIA's own disassembler rather than
transcribing a table.

## Known gaps and numerical limitations

Which opcodes are implemented, validated, refused or absent is in
**`docs/sasslift-coverage.md`**, generated from the code. It is not repeated here: the list
that used to live in this section went stale without anyone noticing, still claiming double
precision, atomics, `RED`, `ISETP.EX`, directed rounding and `.SAT` as unimplemented long after
they were validated.

What belongs here is the part no tool can generate: the semantic caveats that apply *where
translation succeeds*.

### Refused by design, not merely missing

* **The correctly-rounded float divide, sqrt and reciprocal expansion.** ptxas builds
  `div.rn.f32`, `sqrt.rn.f32` and `__frcp_rn` by refining a `MUFU` estimate and then bracketing
  the result with directed-rounding FFMAs to settle the last mantissa bit. That algorithm is
  correct only for an estimate within NVIDIA's documented error bound, so on another device it
  returns a *wrong* answer rather than a differently rounded one. `lift.py` detects it with a
  register taint analysis from every `MUFU` destination and refuses. The fast Newton path alone
  lifts bit-identically; only the exact path is refused.
* **`FCHK`.** Its predicate is undocumented and must cover zero, subnormal, infinite and NaN
  operands as well as normal operands whose quotient would over- or underflow.
* **Tensor cores, texture and surface memory, `cp.async`**, and the indirect-branch and
  graphics-pipeline instructions. None are reachable from the CUDA C++ this project generates.

### Caveats where translation succeeds

* **`MUFU` results are device-specific.** They map to PTX `.approx` forms, which are the same
  hardware operation on NVIDIA, so the result is bit-identical there; another GPU's
  approximation differs. A kernel containing one is marked `device_specific` in the corpus, and
  the hardware harness compares its **float** outputs to a tolerance rather than bit-exactly.
  Its **integer** outputs are still compared exactly: integer division refines a `MUFU.RCP`
  estimate but ends in an exact comparison and correction, so the quotient does not depend on
  the estimate's bits.
* **`sqrtf` is the subtle case.** ptxas refines `MUFU.RSQ` with plain round-to-nearest FFMAs,
  so there is no bracketing to refuse, but the result is still only correct to a few ulp on a
  device whose tables differ. This project's own differential test cannot see that, because it
  runs both NVIDIA's PTX and the lifted PTX in one interpreter where `sqrt.rn.f32` and
  `rsqrt.approx.f32` are both computed exactly. Agreement there shows the translation is
  faithful; it is **not** evidence that the GPU will return the same bits.
* **Cache, scope and coherence modifiers** (`.CONSTANT`, `.STRONG`, `.SYS`, `.PRIVATE`) are
  dropped. They do not change what a single kernel computes; they do affect cross-thread
  visibility, so a kernel relying on them for inter-thread ordering is outside what validation
  covers here.
* **`BSSY`/`BSYNC` convergence barriers are dropped**, because divergence and reconvergence are
  implicit in PTX and the consuming compiler re-derives them from the control-flow graph. That
  is correct for the reducible control flow ptxas produces from structured CUDA, and would not
  be for a kernel whose warp-level algorithm depends on a specific reconvergence point.
* **`SHFL` is lifted with a full `0xffffffff` member mask**, since SASS carries no mask operand.
* **Constant-bank slots the lifter interprets rather than reads.** `c[0x0][0x118]` (the global
  memory descriptor) reads as zero, which is correct because descriptor-form addressing is
  refused. `c[0x0][0x18]`/`0x1C` are taken to be the generic-address window base for shared
  memory and lifted as `cvta.shared`; that meaning is undocumented and is an inference, backed
  by NVIDIA's own PTX emitting `cvta.shared` for the same source and by the constant's only use
  being a 64-bit add onto an address otherwise used with `STS`. `c[0x0][0x28]` is the stack
  pointer and reads as the kernel's frame size, because ptxas allocates the frame by
  *subtracting* its size from that slot; for a kernel with no frame it reads as zero.
* **Loads and stores become generic-space `ld`/`st`** rather than `ld.global`, because the SASS
  address is a generic address after ptxas folded `cvta.to.global` away. Generic access is valid
  in any window, where `ld.global` would be undefined outside the global one.
* **Signed overflow is undefined behaviour and nvcc exploits it.** `abs(a * a)` compiles to a
  bare multiply with no `IABS`, and a product is shifted with `SHF.R.U32`. NVIDIA's PTX and
  NVIDIA's own SASS can therefore give *different* answers for the same source, so the fuzzer
  excludes elements whose value is reachable only through overflow from both the model and the
  equivalence comparison. This is not a translation limitation; it is what the language says.

### How the interpreter limits what can be checked

`ptxinterp` has a lockstep mode that runs a whole block together, which is what lets `SHFL`,
`VOTE`, shared memory and barriers be validated numerically. Under true lockstep a barrier is a
no-op, because every thread is already at it. Divergence is not modelled: every active thread
must take the same branch, and a predicated branch only some threads take raises rather than
quietly computing with the wrong neighbours. That covers the warp-uniform control flow ptxas
produces for shuffle reductions and tiled shared-memory kernels, and it means **contention
between threads is not tested at all** -- atomics and fences are correct by construction here
and unverified under real concurrency.

## Licensing of what this uses

The pinned nvrtc, ptxas and nvdisasm components are NVIDIA's, downloaded from NVIDIA's public
redistributable index and used as tools; they are not redistributed here. The instruction
semantics were derived by differential testing against NVIDIA's own compiler output for kernels
written here. Prior art consulted is cited above.
