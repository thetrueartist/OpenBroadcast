# sasslift: Ampere SASS to PTX

A translator from NVIDIA GPU machine code (SASS, `sm_86`) to PTX, the virtual ISA that ZLUDA, LLVM and
NVIDIA's own tools accept. It is developed and tested only against kernels written for this project,
compiled with NVIDIA's public compiler. It contains no NVIDIA model weights, no kernels taken from any
product and no decryption. The test kernels (`testkernels.py`) are ordinary CUDA C++.

## Why PTX rather than LLVM IR

Published SASS lifters target LLVM IR: [NVLift](https://github.com/purseclab/Sass-LLVM-Lifter)
(NDSS BAR 2026; 47 instructions, SM75, semantics checked on 5 of 11 kernels) and
[CuLifter](https://arxiv.org/html/2604.27486) (SM75/90/100/120, not SM86). Both treat register type
recovery as the main difficulty. SASS registers are untyped 32-bit slots, so `R5` can hold an integer, a
float, half of an address or a packed `f16x2` at different points, and a typed IR needs to know which.
CuLifter uses constraint propagation and conflict detection for this.

With PTX as the target the question does not arise. PTX instructions carry their own type while `.b32`
registers do not, so every SASS register becomes one `.b32` PTX register for the whole kernel, and each
instruction reads it through short-lived typed views:

```
FFMA R9, R2, c[0x0][0x17c], R5
    mov.b32    %f1, %r2;        // bit reinterpretation, removed by the backend
    mov.b32    %f2, %pr7;
    mov.b32    %f3, %r5;
    fma.rn.f32 %f4, %f1, %f2, %f3;
    mov.b32    %r9, %f4;
```

64-bit values use PTX register-pair moves (`mov.b64 %rd1, {%r2,%r3}`), matching how SASS names an
aligned pair as `R2.64`. The lifter does no type inference.

## Layout

| File | Purpose |
|---|---|
| `toolchain.py` | downloads the pinned public CUDA components (nvrtc, ptxas, nvdisasm), checks their SHA-256, and reads parameter layouts and frame sizes from a cubin's `.nv.info` |
| `sassir.py` | parses `nvdisasm` output into an instruction list. Syntax only |
| `ptxbuild.py` | the untyped register file, typed views, constant-bank and address lowering |
| `isa.py` | one handler per opcode: the instruction semantics |
| `lift.py` | builds a complete `.visible .entry` PTX module |
| `ptxinterp.py` | a small PTX interpreter used for differential testing |
| `testkernels.py` | the hand-written test kernels |
| `validate.py` | the differential test pipeline |
| `fuzz.py` | differential fuzzing with generated CUDA kernels |
| `coverage.py` | generates the instruction coverage matrix |
| `peephole.py` | optional PTX clean-up pass, off by default |
| `to_amd.py` | compiles lifted PTX to AMD code objects with ZLUDA's compiler |
| `gpu_runner.py` | runs PTX on a GPU through the CUDA Driver API, in pure Python |
| `export_corpus.py` | builds `corpus.zip`: lifted PTX, inputs and expected outputs |
| `hw_validate.py` | runs the corpus on a GPU and writes a report |
| `sim_driver.py` | interpreter-backed stand-in for the driver, to test the harness without a GPU |
| `windows_hw_test.py` | the translator's corpus on the GPU (part A of `compat/amd_validation.py`) |
| `translate_module.py` | run-time entry point: a module image in, one PTX module out; used by ZLUDA patch 0002 |
| `ptx_rewrite.py` | rewrites PTX that ZLUDA cannot parse (f16 `wmma` in sm_86's fragment layout, `red`) into PTX it can; called through `translate_module.py` by the same patch |
| `exactmath.py` | exact rational rounding used by the interpreter and the NumPy models |

```bash
python compat/sasslift/toolchain.py
```

```bash
python compat/sasslift/lift.py --cu compat/sasslift/kernels/smoke.cu
```

```bash
python compat/sasslift/validate.py
```

```bash
python compat/sasslift/to_amd.py --zoc <ZLUDA>/target/release/zoc --corpus compat/sasslift/corpus.zip
```

## Hardware test

`corpus.zip` contains each kernel's lifted PTX, input buffers and expected outputs, so the test machine
only needs Python and NumPy:

```bash
python compat\sasslift\windows_hw_test.py --dir C:\sasslift
```

Each kernel runs in its own subprocess, so a hang or driver crash only affects that kernel. Results are
compared bit for bit, except that any two NaNs count as equal (IEEE 754 leaves NaN payloads
unspecified) and outputs derived from `MUFU` are compared with a tolerance. The script also checks
memory transfers, measures translation time, cached reload time, launch latency and throughput, and
writes `results\report.md` plus a zip. `--simulate` runs the same flow through the interpreter; the
report marks that as simulated.

See [docs/sasslift-hardware-readiness.md](../../docs/sasslift-hardware-readiness.md) for what is
expected and what is still unknown.

## How correctness is checked

NVIDIA does not document SASS semantics, so each handler in `isa.py` is tested against NVIDIA's own
compiler output rather than assumed:

```
kernel.cu --nvrtc--> NVIDIA's PTX --ptxas--> cubin --nvdisasm--> SASS --lift--> lifted PTX
                          |                                                        |
                          +---------------- ptxinterp, identical inputs -----------+
                                              must agree bit for bit
```

Where a kernel has a NumPy model, both outputs are also compared with it. If the lifted and NVIDIA PTX
agree but the model does not, the model is wrong; if they disagree, the lift is wrong and the first
differing element is reported.

Two details matter:

* ptxas fuses a multiply and an add into `FFMA` by default, which removes a rounding step, so the SASS is
  not numerically equivalent to the PTX it came from. The equivalence check builds with
  `--fmad=false`. Without it a correct lift can differ in the last bits, and in an expression that
  cancels (`r*a - b`) the relative error has no bound; 2.2e-4 was observed.
* Matching ptxas's instruction selection is not required. `validate.py` reassembles the lifted PTX and
  compares opcode histograms, but only reports the result. For example `LEA.HI` is lowered to a 64-bit
  shift and add, which ptxas compiles back as `IADD3` plus `SHF.R.U64`: different instructions, same
  results.

### Fuzzing

`fuzz.py` generates random expression trees over int, uint, float, half and double, turns each into a
CUDA kernel and runs it through the same pipeline. Integer trees are also evaluated in NumPy. Inputs mix
random values of varied magnitude with edge cases: NaN, infinities, signed zeros, subnormals, extremes
and overflow boundaries. A failing case is shrunk to a minimal expression and saved, with its inputs,
under `regressions/`. `fuzz.py --regressions` replays them and the test suite checks they still pass.

Signed integer overflow is undefined in C++, and nvcc relies on that: `abs(a * a)` compiles without an
`IABS`, and a product may be shifted with `SHF.R.U32`. NVIDIA's PTX and SASS can therefore disagree for
the same source, so elements whose value depends on an overflow are left out of both comparisons, and
trees that overflow for every input are skipped.

Bugs found by fuzzing in the lifter:

* `IMAD.HI` adds a 64-bit addend from a register pair, not a 32-bit one. ptxas's integer division relies
  on this, so every integer divide and modulo was wrong.
* `LOP3`'s predicate output is set when the result is non-zero. With it inverted, the divide-by-zero
  path always ran.
* Float immediates are values, not bit patterns. nvdisasm prints them in decimal when fractional and in
  hex when integral, so `FADD`'s `-0x1` means `-1.0` and `0x64` means `100.0`. Untyped `MOV` prints raw
  bits.
* `FSEL`'s immediate follows the same rule.
* `I2F` ignored its rounding mode, which ptxas uses to make a reciprocal estimate round down.
* A change to guard-predicate handling emitted a second `not.pred`.

Bugs found in the interpreter, where the lifted PTX was right: NaN handling in `min`/`max`; float-to-float
rounding to integer doing nothing; the sign of zero being lost; `popc`, `brev` and `clz` reading only 32
bits of 64-bit operands; `rcp`, `sqrt` and similar reading only 32 bits of doubles; and missing `bfe`,
`bfi` and `shf`.

### Results

| | |
|---|---:|
| hand-written kernels whose lifted PTX matches NVIDIA's PTX and the NumPy model | 31 / 31 |
| of those, reproducing ptxas's instruction selection on reassembly | 9 / 31 |
| corpus kernels compiling to `gfx1201` (RDNA4) with upstream ZLUDA `eb89ae3` | 53 / 54 (measured before the corpus grew to 61) |
| the same with this repository's ZLUDA patch | 61 / 61 |

The code objects are real: ELF machine `0xe0` (EM_AMDGPU), OS/ABI `0x40` (AMDHSA), target
`amdgcn-amd-amdhsa-unknown-gfx1201`, one kernel descriptor each. None of them has been run on a GPU.
The one kernel that needs the patch, `warp_sync_clock`, uses `%clock64`, which upstream ZLUDA does not
define.

Behaviour confirmed by the differential test:

* `I2FP` has the same semantics as `I2F`.
* Uniform-datapath opcodes (`UMOV`, `UIADD3`, `ULOP3`, ...) behave like their vector forms.
* `PLOP3` indexes its truth table as `(Pa<<2)|(Pb<<1)|Pc`, like `LOP3`.
* `SHFL`'s output predicate is its first operand, before the destination.
* `HADD2.F32` is not a packed add: it converts lane 0 of each operand to f32 and adds in f32, which is
  how ptxas expresses an f16-to-f32 conversion. NVIDIA's PTX for the same source is `cvt.f32.f16`.
* `F2FP.PACK_AB`'s first source becomes the high half of the result.
* `SHF.W` wraps the shift amount (mod 32) rather than clamping it at 32.
* `VOTE.ANY Rd, Pd, Ps` writes the ballot mask to `Rd` and the reduced vote to `Pd`.
* The stack pointer `c[0x0][0x28]` grows downward: ptxas allocates a local frame by subtracting its size.

### PTX that ZLUDA does not parse

Lifting produces PTX that hand-written CUDA rarely does, and two valid forms are not parsed by ZLUDA at
`eb89ae3`:

* `lop3.b32` (although `prmt.b32` is). ptxas uses three-input logic ops constantly for mask
  arithmetic.
* `set.CmpOp.BoolOp.f16x2.f16x2`, the packed-half compare that produces a value.

The lifter avoids both: `lop3` is decomposed into and/or/not from its truth table (all 256 tables are
checked in the test suite), and half compares become exact f32 comparisons per lane.

## Instruction coverage

[docs/sasslift-coverage.md](../../docs/sasslift-coverage.md) is generated from the code:

```bash
python compat/sasslift/coverage.py --out docs/sasslift-coverage.md
```

It reads `isa.py` with `ast` to find each handler's opcodes and accepted modifiers, takes exercised
counts from validation and fuzzing runs, and compares both with the Ampere/Ada instruction set from two
sources. Each opcode is in one of these states:

| state | meaning |
| --- | --- |
| `validated` | a kernel containing it was lifted and its outputs compared with NVIDIA's compiler output |
| `alias` | a uniform-datapath opcode that shares its handler with a validated vector opcode |
| `untested` | a handler exists but no test kernel produces the instruction |
| `refused` | recognised and rejected on purpose; the handler gives the reason |
| `absent` | no handler |

An instruction without a handler raises `LiftError` and the whole kernel is rejected rather than
partly translated.

`coverage.py --sweep` rebuilds the second reference source by running the pinned `nvdisasm` over all
4096 values of the primary opcode field. That gives a lower bound on the instruction set straight from
NVIDIA's disassembler.

## Limitations

### Refused on purpose

* A `MUFU` estimate refined with directed rounding anywhere except ptxas's recognised slow paths. Such
  a sequence is only correct for an estimate within NVIDIA's error bound, so on another GPU it gives a
  wrong result, not just a differently rounded one. `lift.py` tracks registers derived from `MUFU`
  along the control-flow graph and refuses when one reaches a directed-rounding instruction.
* The recognised slow paths themselves are not translated instruction by instruction: ptxas's
  correctly-rounded `div.rn.f32`, `rcp.rn.f32` and `sqrt.rn.f32` constructs are replaced by those PTX
  instructions, which is exact because the correctly rounded result is unique. `FCHK` is lifted as
  always set inside such a division and refused anywhere else, since its condition is undocumented.
  Details and validation: [docs/compat-research.md](../../docs/compat-research.md), section 5e. The
  flush-to-zero variants are not recognised yet.
* `DSETP.MIN`/`DSETP.MAX`, used for double `min`/`max`. The obvious reading of the first predicate output
  did not reproduce NVIDIA's `min.f64` for infinities and NaN, which points at the second output, so it
  is refused.
* Tensor cores, texture and surface memory, `cp.async`, indirect branches and graphics-pipeline
  instructions. None of these are produced by the CUDA C++ this project generates.

### Caveats where translation succeeds

* `MUFU` results differ between vendors. `MUFU` maps to PTX `.approx` instructions, which use the same
  hardware unit on NVIDIA, so results match there but not on AMD. Kernels containing `MUFU` are marked
  `device_specific` in the corpus, and their float outputs are compared with a tolerance. Integer outputs
  are still compared exactly, since integer division corrects its `MUFU.RCP` estimate exactly.
* A `sqrtf` or reciprocal compiled with fast math has no slow path to recognise; it refines `MUFU`
  with ordinary FFMAs and can be a few ulp off on another GPU. The differential test cannot detect
  this, because the interpreter computes `.approx` operations exactly.
* Cache, scope and coherence modifiers (`.CONSTANT`, `.STRONG`, `.SYS`, `.PRIVATE`) are dropped. They do
  not change what a single thread computes, but they affect visibility between threads, which the tests
  do not cover.
* `BSSY`/`BSYNC` convergence barriers are dropped, because PTX has no equivalent and the backend works out
  reconvergence from the control-flow graph. This is correct for the structured control flow ptxas
  produces, but not for code that depends on a particular reconvergence point.
* `SHFL` is lifted with a full `0xffffffff` member mask, since SASS has no mask operand.
* Some constant-bank slots are interpreted rather than read. `c[0x0][0x118]` (the global memory
  descriptor) reads as zero, which is safe because descriptor-form addressing is refused.
  `c[0x0][0x18]`/`0x1C` are treated as the base of the generic address window for shared memory and
  lifted as `cvta.shared`. This is undocumented: NVIDIA's PTX for the same source uses `cvta.shared`, and
  the SASS only uses the constant as a 64-bit add onto a shared address. `c[0x0][0x28]` is the stack
  pointer and reads as the kernel's frame size, or zero when there is no frame.
* Loads and stores become generic `ld`/`st` rather than `ld.global`, because by the time it reaches SASS
  the address is generic (ptxas has folded the `cvta.to.global` away).

### Limits of the interpreter

`ptxinterp` can run a whole block in lockstep, which is how `SHFL`, `VOTE`, shared memory and barriers
are tested. It does not model divergence: every active thread has to take the same branch, and a branch
taken by only some threads raises an error instead of computing with the wrong values. Threads never
run concurrently, so contention on atomics and fences is not tested.

## Licensing

The pinned nvrtc, ptxas and nvdisasm come from NVIDIA's public redistributable index and are used as
tools; they are not included in this repository. Instruction semantics were worked out by differential
testing against NVIDIA's compiler output for kernels written here. Prior work is cited above.
