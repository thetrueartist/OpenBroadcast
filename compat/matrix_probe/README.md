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
