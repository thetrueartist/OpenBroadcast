# The SASS translator

OpenBroadcast uses NvidiaTranslator (`sasslift`), a separate, general-purpose translator from NVIDIA
GPU machine code (Ampere SASS) to PTX, which ZLUDA calls when NVIDIA's runtimes load a GPU module
that carries no PTX. The translator is developed, tested and documented in its own repository;
OpenBroadcast keeps no copy of its own.

## The pinned revision

`vendor/nvidiatranslator` holds one revision, unmodified, with:

- `PIN.json`: the commit, and the result of the translator's validation gates at that commit;
- `SHA256SUMS`: every vendored file; `tests/test_vendor.py` fails if one is edited in place.

`scripts/vendor_translator.py` replaces the pin. It takes the commit with `git archive` (uncommitted
changes never reach it) and refuses a revision whose gate run failed or was made on a modified
checkout. CI runs the pinned revision's own tests.

The installer carries the translator as an executable (`compat/sasslift/sasslift.exe` in the
installed application), built in CI from the pinned source with the translator's own build script
(`packaging/build_exe.py`), which checks that it translates the self-test module exactly as the
source does.

## The gates

A revision is pinned only if `benchmarks/gates.py` in the translator's repository passes against
its recorded baseline: no test lost, skipped or failing; every corpus kernel still bit-identical to
NVIDIA's PTX in the interpreter; every saved regression passing; a fixed-seed fuzz run with no
mismatch and no more refusals; every corpus kernel still compiling for gfx1201; no instruction losing
its validated status; the corpus and its expected outputs unchanged; speed and code size within
review thresholds.

The current pin (`2169a96`) passed all of them: 214 tests, 60/60 kernels validated, 41/41 saved
regressions, 395 of 400 fuzzed kernels translated with 0 mismatches and 5 refusals (as the
baseline), 90/90 kernels compiled for gfx1201, 87 of 169 Ampere mnemonics validated.

None of this involved a GPU: compilation for gfx1201 shows ZLUDA accepts the PTX, not that it
computes the right results. The in-app hardware test runs the translator's corpus on the GPU.
