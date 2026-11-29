# SASS-to-PTX lifter: performance measurements

What was measured, what it cost, and which optimisations were **not** adopted because the
measurement said they were not worth it. Reproduce with:

```bash
python compat/sasslift/peephole.py --measure --zoc <path-to-zoc>
```

All numbers below are from this container (no GPU): lifting is pure Python, and the ZLUDA
figure is its offline compile to a gfx1201 code object, not execution.

## Translation cost

| step | total, 26 kernels | per kernel |
| --- | --- | --- |
| SASS parse + lift to PTX | 17 ms | 0.65 ms |
| peephole pass over the result | 55 ms | 2.1 ms |
| ZLUDA compile to gfx1201 | 2073 ms | 80 ms |

The shape of this table is the main finding: **translation is not the expensive step.** Lifting
a kernel costs under a millisecond, and the GPU-side compile costs over a hundred times more.

### Consequence: no translation cache

The mandate asked for translation caching. It was measured first and not built, because there
is nothing to cache profitably. At 0.65 ms a lift, a content-addressed cache of lifted PTX
would save less time than hashing the cubin to look it up, and the corpus runner lifts each
kernel exactly once anyway. The expensive step — the gfx1201 compile — is already cached by the
driver, and `hw_validate.py` measures that directly rather than assuming it: every kernel is
loaded twice and both `module_load_seconds` and `module_load_seconds_second` are reported, so
the hardware run will show the real caching behaviour of the installed ZLUDA instead of a claim
made here.

Adding an unused cache would have been machinery with a plausible-sounding name and no effect.

## Generated code size

The lifter gives each SASS register one untyped `.b32` PTX register and reads it through a
typed temporary, which is what makes each instruction's translation local and checkable. It
costs about 4.15 PTX lines per SASS instruction, mostly `mov` bitcasts.

`compat/sasslift/peephole.py` removes the redundant ones. Two rules, each a local rewrite:

* **forward** — an instruction writing a temporary, immediately followed by a move of that
  temporary into a register, where the temporary appears nowhere else: the instruction writes
  the register directly. Safe because PTX reads every source before writing its destination,
  so `mul.f16x2 %r0, %r0, %r2` is well defined.
* **drop-dead** — a pure instruction whose destination temporary is never read. Restricted to a
  whitelist of side-effect-free opcodes, so a load (which can fault), store, atomic or barrier
  is never removed.

Measured over the 26 validated kernels:

| | before | after | change |
| --- | --- | --- | --- |
| PTX lines | 4611 | 4271 | **7.4% smaller** |
| PTX bytes | 118331 | 111405 | **5.9% smaller** |
| moves forwarded | | 340 | |
| dead instructions removed | | 0 | |
| ZLUDA compile, whole corpus | 2073 ms | 2033 ms | ~2%, within noise |

### Consequence: the peephole is off by default

It is correct — all 26 kernels and all 51 corpus kernels produce bit-identical results after it
runs, which `tests/test_sasslift.py` checks on every test run — but it does not pay for itself:

* it costs 2.1 ms per kernel to save 0.65 ms of nothing, **three times the cost of the lift it
  is optimising**;
* ZLUDA's compile time does not move, because ZLUDA builds SSA and coalesces virtual-register
  copies on its own. The redundancy this pass removes is redundancy the backend was already
  removing;
* it cannot affect runtime for the same reason: the copies never reach the machine code.

So it ships as a library and a `--peephole` flag on `lift.py`, used when smaller or more
readable PTX is wanted for inspection, and is not in the default path. Enabling it by default
would add a transformation pass between a validated translation and the GPU in exchange for a
measured zero.

The "dead instructions removed: 0" line is worth keeping as a result too: the lifter does not
emit dead pure instructions in the first place, so that rule earns nothing on this corpus. It
is retained because it is cheap and guards against a future handler that does.

## Register pressure and memory traffic

The lifted PTX uses one virtual register per SASS register plus temporaries, and PTX virtual
registers are unlimited — allocation happens in ZLUDA's backend, which sees the same
dependencies the original SASS had. The lifter adds no loads, stores or barriers: every memory
operation in the output corresponds to one in the input, which the instruction-selection check
in `validate.py` confirms by reassembling the lifted PTX and comparing opcode histograms
against ptxas's own (8 of 26 kernels match exactly; the rest differ only in ptxas's choice of
equivalent encodings, e.g. `IMAD.MOV.U32` for a move).

There is therefore no memory-traffic or synchronisation overhead to remove at this level. The
one place the lifter could add traffic — spilling, if it ran out of registers — cannot happen,
because it never allocates physical registers.

## What cannot be measured here

Execution time, occupancy, and whether ZLUDA's register allocator handles the lifted form as
well as it handles ordinary PTX. Those need the GPU. `hw_validate.py` collects launch latency,
throughput over repeated launches, module load time on first and second load, and the
translation overhead, so the hardware run produces these numbers rather than estimates.
