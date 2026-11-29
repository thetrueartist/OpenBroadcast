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

```
python compat/sasslift/toolchain.py          # fetch and verify the public NVIDIA tools
python compat/sasslift/lift.py --cu kernels/smoke.cu
python compat/sasslift/validate.py           # the full corpus
```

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

### Current result

`python compat/sasslift/validate.py`, sm_86, 10 self-authored kernels:

| | |
|---|---:|
| lifted PTX bit-identical to NVIDIA's PTX **and** to the independent model | **9 / 10** |
| also reproduced ptxas's exact instruction selection on reassembly | 6 / 10 |
| lifts and reassembles but not executable by the single-thread interpreter | 1 (`warp_shuffle`) |

Hypotheses the differential test **confirmed** rather than assumed: `I2FP` has the same semantics
as `I2F`; the uniform datapath opcodes (`UMOV`, `UIADD3`, `ULOP3`, ...) behave as their vector
counterparts on uniform registers; `PLOP3`'s truth-table index is `(Pa<<2)|(Pb<<1)|Pc`, matching
`LOP3`; `SHFL`'s output predicate is its *first* operand, before the destination.

## Implemented instructions

Moves and special registers: `MOV` `UMOV` `S2R` `S2UR` `CS2R` `ULDC` `SEL` `USEL` `PRMT` `UPRMT`
Integer: `IMAD` `UIMAD` `IADD3` `UIADD3` `IMNMX` `UIMNMX` `LOP3` `ULOP3` `SHF` `USHF` `LEA`
`ULEA` `UCLEA` `ISETP` `UISETP`
Floating point: `FADD` `FMUL` `FFMA` `FMNMX` `FSETP` `MUFU`
Predicates: `PLOP3` `UPLOP3`
Conversions: `I2F` `I2FP` `F2I` `F2IP` `F2F`
Memory: `LDG` `LD` `STG` `ST`
Warp and control: `SHFL` `EXIT` `BRA` `NOP` `BSSY` `BSYNC` `WARPSYNC` `YIELD` `BAR` `MEMBAR`

Anything else raises `LiftError` and the kernel is **refused, not partially translated**. A wrong
guess about an undocumented instruction produces a kernel that silently computes the wrong
answer, which is worse than a refusal.

## Known gaps and numerical limitations

Not implemented (each refuses explicitly):

* Half precision: `HADD2`, `HMUL2`, `HFMA2`, `HSET2`, `HSETP2`, `F2FP`. PTX has `f16x2` forms for
  these; the `.F32` accumulate variants need their semantics established empirically first.
* Shared and local memory: `LDS`, `STS`, `LDL`, `STL` (needs the shared-size metadata and a
  `.shared` declaration), and descriptor-form addressing `[Rx+URy]`.
* Double precision (`DADD`, `DMUL`, `DFMA`), integer dot products (`IDP`, `DP4A`), tensor cores
  (`HMMA`, `IMMA`, `LDSM`), sparsity (`IMAD.SP`), `ATOM*`, `RED`, surfaces and textures.
* `VOTE`, `VOTEU`, `MATCH`, `REDUX`.
* `SHF` with a variable shift amount: at amounts >= 32 the `.CLAMP` and `.WRAP` behaviours
  differ and have not been established here.
* Non-default float rounding (`.RP`, `.RM`, `.RZ`) and `.SAT`.
* `ISETP.EX`, the 64-bit compare chain.

Numerical and semantic caveats where translation succeeds:

* `MUFU` maps to PTX `.approx` forms. These are the same hardware operation on NVIDIA, so the
  result is bit-identical there, but a different GPU's approximation differs. This is a property
  of running approximate transcendentals on other hardware, not a translation error.
* Cache, scope and coherence modifiers (`.CONSTANT`, `.STRONG`, `.SYS`, `.PRIVATE`) are dropped.
  They do not change what a single kernel computes; they do affect cross-thread visibility, so
  kernels relying on them for inter-thread ordering are outside what validation covers here.
* `BSSY`/`BSYNC` convergence barriers are dropped, because divergence and reconvergence are
  implicit in PTX and the consuming compiler re-derives them from the control-flow graph. This is
  correct for the reducible control flow ptxas produces from structured CUDA, and would not be
  for a kernel whose warp-level algorithm depends on a specific reconvergence point.
* `SHFL` is lifted with a full `0xffffffff` member mask, since SASS carries no mask operand.
* The `c[0x0][0x28]` stack-pointer slot and the `c[0x0][0x118]` global descriptor read as zero,
  which is correct only for kernels that use neither local memory nor descriptor addressing. Both
  of those are refused elsewhere, so the combination cannot silently occur.
* Loads and stores become generic-space `ld`/`st` rather than `ld.global`, because the SASS
  address is a generic address after ptxas folded `cvta.to.global` away. Generic access is valid
  in any window, where `ld.global` would be undefined outside the global one.

The single-thread interpreter cannot execute warp-cooperative kernels, so `SHFL` is validated
structurally (it lifts and reassembles) but not yet numerically.

## Licensing of what this uses

The pinned nvrtc, ptxas and nvdisasm components are NVIDIA's, downloaded from NVIDIA's public
redistributable index and used as tools; they are not redistributed here. The instruction
semantics were derived by differential testing against NVIDIA's own compiler output for kernels
written here. Prior art consulted is cited above.
