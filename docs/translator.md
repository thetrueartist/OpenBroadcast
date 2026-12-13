# The SASS translator

OpenBroadcast uses NvidiaTranslator (`sasslift`), a separate, general-purpose translator from NVIDIA
GPU machine code (Ampere SASS) to PTX, which ZLUDA calls when NVIDIA's runtimes load a GPU module
that carries no PTX. The translator is developed, tested and documented in its own repository;
OpenBroadcast keeps no copy of its own.

## The pinned build

OpenBroadcast consumes the translator as a build, never as source. `translator/` holds:

- `sasslift-win64.zip`: the translator's self-contained Windows executable, built by the
  translator's own CI (its `frozen` job, from hash-locked build inputs, with LF checkouts so the
  build does not depend on the runner's line endings);
- `PIN.json`: the commit, the CI run and artifact it came from, the artifact's SHA-256 and size, the
  build record inside it (version, commit, source digest, clean checkout) and the result of the
  translator's validation gates at that commit.

`tests/test_translator_pin.py` checks that the zip matches the pin, that its build record names the
pinned commit from a clean checkout, that it carries the translator's licence, notices and kernel
corpus, that the gates passed, and that no translator source has crept back into this repository.

`scripts/pin_translator.py --commit SHA --gates gates.json` replaces the pin. It is run by a
maintainer with access to the translator's private repository, using their own `gh` login; no
credential is stored here or in anything OpenBroadcast builds. It refuses a commit unless the gate
run passed on a clean checkout of exactly that commit, a successful CI run built that commit, and
the artifact's build record and GitHub's digest both match. The build is the CI run's workflow
artifact or, when the run stored none, the asset the same job attached to the translator
repository's pre-release `build-<commit>`; `PIN.json` says which.

The Windows build (`.github/workflows/build-windows.yml`) checks the zip against `PIN.json`, unpacks
it into the application as `compat/sasslift/`, and checks that `sasslift.exe version` reports the
pinned commit. Hardware-test tools in `compat/` use the same executable (`compat/translator.py`).

## The gates

A revision is pinned only if `benchmarks/gates.py` in the translator's repository passes against
its recorded baseline: no test lost, skipped or failing; every corpus kernel still bit-identical to
NVIDIA's PTX in the interpreter; every saved regression passing; a fixed-seed fuzz run with no
mismatch and no more refusals; every corpus kernel still compiling for gfx1201; no instruction losing
its validated status; the corpus and its expected outputs unchanged; speed and code size within
review thresholds.

The current pin (`66c73eb`) passed all of them: 214 tests (one Windows-only test skipped on the
Linux gate machine; it runs in the translator's Windows CI), 60/60 kernels validated, 41/41 saved
regressions, 395 of 400 fuzzed kernels translated with 0 mismatches and 5 refusals (as the
baseline), 90/90 kernels compiled for gfx1201, 87 of 169 Ampere mnemonics validated, lifted code
size unchanged, lift time per instruction 13.9 to 15.4 µs (within the review threshold). Because
that figure rose over three gate runs, the pinned commit and the baseline commit were benchmarked
again side by side on the same machine in three alternating rounds: 14.9 and 14.1 µs on average,
with ±8% between rounds and the pinned commit faster in one of them. The lifter, peephole and SASS
parser the benchmark times are identical in the two commits, so the difference is measurement
noise on a shared machine, not a regression.

None of this involved a GPU: compilation for gfx1201 shows ZLUDA accepts the PTX, not that it
computes the right results. The in-app hardware test runs the translator's corpus on the GPU.
