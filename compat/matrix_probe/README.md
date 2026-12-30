# Matrix instruction probe

`probe.ll` is four kernels that each execute one RDNA4 (gfx12) matrix instruction
(`v_wmma_i32_16x16x16_iu8`, unsigned and signed, `v_wmma_f32_16x16x16_f16` and `..._bf16`) on what
the host put in each lane's registers. `build.py` compiles it for gfx1201 with LLVM 20 into
`matrix_probe_gfx1201.co`, which is checked in with its SHA-256 (`build.py --check` rebuilds and
compares). It is this project's own code and carries nothing of NVIDIA's or AMD's.

The application's hardware test loads it with AMD's runtime at the end of the performance stage
(`openbroadcast/validation/matrix_probe.py`, which says how the layout is read from it) and writes
the tables into the report. They are what a hardware path for NVIDIA's tensor-core instructions on
RDNA4 has to be built on: ZLUDA has one for RDNA3 only, and runs a software stand-in on RDNA4.

    python -m openbroadcast.validation.matrix_probe --hip <HIP runtime folder>

## Checking ZLUDA's RDNA4 path without a GPU

ZLUDA patches 0014 and 0015 build a path for NVIDIA's int8 multiply on those tables (`ZLUDA_WMMA=1`, the
setting "RDNA4 matrix instructions"). Three tools here check it offline:

* `simt_ir.py` runs one LLVM IR kernel as ZLUDA's compiler leaves it for gfx1201, for one wave of 32
  lanes in lockstep: lane permutes, RDNA4's `v_wmma_i32_16x16x16_iu8` by the probe's tables, and the
  integer and vector instructions the matrix passes produce. Lanes may take different ways: a block is
  run once by the lanes that come to it, a permute reads 0 from the others, and a matrix multiply
  that not every lane runs is an error. So is an instruction it does not model.
* `wmma_check.py` compiles test kernels shaped as NVIDIA's with the patched `zoc` (`ZOC=...`), runs
  their optimized IR with `simt_ir.py` against NVIDIA's `mma.sync` as the PTX ISA lays its fragments
  out, and checks what the compiled main loop keeps (`tests/test_wmma_check.py` runs it when `ZOC`
  is set).
* `wmma_fuzz.py` makes random kernels whose lanes part, leave loops on their own and come together
  again, and compares what the compiled code gives with a model that runs them lane by lane.

None of them is GPU evidence: the hardware test's matrix stage runs NVIDIA's models both ways on the GPU.
