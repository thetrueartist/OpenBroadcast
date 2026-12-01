# SASS-to-PTX lifter: performance

Translation cost and generated code size. Reproduce with:

```bash
python compat/sasslift/peephole.py --measure --zoc <path-to-zoc>
```

Measured without a GPU. Lifting is pure Python; the ZLUDA figure is the offline compile to a gfx1201
code object, not execution. Numbers are for the 26 test kernels that existed when this was measured.

## Translation cost

| step | total | per kernel |
| --- | --- | --- |
| parse SASS and lift to PTX | 17 ms | 0.65 ms |
| optional peephole pass | 55 ms | 2.1 ms |
| ZLUDA compile to gfx1201 | 2073 ms | 80 ms |

Lifting is cheap compared with the ZLUDA compile that follows it, so there is no cache for lifted PTX:
hashing the input to look up a cached result would cost about as much as lifting it again. The driver
caches compiled modules. `hw_validate.py` loads every kernel twice and reports both load times, so the
hardware run shows whether that cache is working.

## Generated code size

Each SASS register becomes one untyped `.b32` PTX register, read through a typed temporary. This keeps
every instruction's translation local and easy to check, at a cost of about 4.15 PTX lines per SASS
instruction, mostly `mov` bitcasts.

`compat/sasslift/peephole.py` removes some of them with two local rules:

* forward: when an instruction writes a temporary that is then moved into a register and used nowhere
  else, the instruction writes the register directly. PTX reads all sources before writing the
  destination, so `mul.f16x2 %r0, %r0, %r2` is valid.
* drop-dead: a side-effect-free instruction whose result is never read is removed. Loads, stores,
  atomics and barriers are never removed.

| | before | after | change |
| --- | --- | --- | --- |
| PTX lines | 4611 | 4271 | 7.4% smaller |
| PTX bytes | 118331 | 111405 | 5.9% smaller |
| moves forwarded | | 340 | |
| dead instructions removed | | 0 | |
| ZLUDA compile, all kernels | 2073 ms | 2033 ms | within noise |

All kernels give bit-identical results after the pass; the test suite checks this. It is still off by
default, because:

* it takes 2.1 ms per kernel, about three times as long as the lift itself;
* ZLUDA's compile time does not change, since ZLUDA already removes these copies when it builds SSA;
* for the same reason it cannot affect the generated machine code.

Use `lift.py --peephole` when you want shorter PTX to read. The drop-dead rule currently removes
nothing, because the lifter does not emit dead instructions; it is kept as a cheap safeguard.

## Register pressure and memory traffic

The lifted PTX uses one virtual register per SASS register plus temporaries, and register allocation
happens in ZLUDA's backend. The lifter adds no loads, stores or barriers: every memory operation in the
output corresponds to one in the input. `validate.py` reassembles the lifted PTX and compares opcode
histograms with ptxas's output; 9 of 30 kernels match exactly, and the rest differ only in equivalent
encodings such as `IMAD.MOV.U32` for a move.

## Not measured

Execution time, occupancy, and how well ZLUDA's register allocator handles the lifted PTX all need a
GPU. `hw_validate.py` records launch latency, throughput over repeated launches, module load times and
translation overhead.
