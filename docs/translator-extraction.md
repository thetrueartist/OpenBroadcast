# Translator extraction

The SASS-to-PTX translator in `compat/sasslift/`, its tests, the ZLUDA patches and the translator
docs have been extracted, with their history, into a standalone project, `sasslift`, in a private
repository (`thetrueartist/nvidiatranslator`, not published). It is positioned as a general-purpose
GPU binary translation research project and does not depend on OpenBroadcast. Its
`docs/extraction.md` has the full plan; this is the summary for this repository.

**Done.** `compat/sasslift/` and its duplicated tests are gone: OpenBroadcast consumes a pinned,
gate-checked build in `translator/` ([translator.md](translator.md)). The
application-specific ZLUDA patches stay in `compat/zluda-patches/`.

## What moved, what stays

| moved (history kept, 61 commits) | stays here |
|---|---|
| `compat/sasslift/` → `src/sasslift/` | the application |
| `compat/fatbin_census.py` → `src/sasslift/fatbin.py` | `compat/mockcuda/` (mock driver, API census, `width_audit.py`) |
| `tests/test_sasslift.py`, `tests/test_ptx_rewrite.py` | `compat/maxine_harness/` and the per-effect harnesses and matrices |
| `compat/zluda-patches/` → `zluda/patches/` (split, see below) | `compat/inspect_install.py`, `kernel_index.py`, `trtpkg_probe.py` |
| `compat/build_zluda_windows.py` → `zluda/build_windows.py` | `docs/compat-research.md`, `docs/nvidia-runtime-parity.md`, `docs/FEATURE_PARITY.md` |
| `docs/sasslift-*.md` → `docs/` | the NVIDIA runtime interfaces patch (below) |

## ZLUDA patches

This repository's two patches against ZLUDA `eb89ae3` were split into four:

| | |
|---|---|
| 0001 PTX coverage | standalone project |
| 0002 driver and library functions | standalone project |
| 0003 load-time SASS translation | standalone project |
| 0004 NVIDIA runtime interfaces (`dark_api`, NVAPI) | here: `compat/zluda-patches/runtime-interfaces/` |

0001–0004 applied in order reproduced the patches as they were then (except 22 comment lines).
Since then the standalone series has a 0004 of its own (shared memory in global memory, this
repository's 0003), and a 0005 (cross-stream event waits, this repository's 0004); the runtime interfaces patch is
numbered 0008 (the standalone series has since grown to 0007).

## Switching over

1. Now: no change.
2. Prefer an installed `sasslift` when its version satisfies a pin, falling back to
   `compat/sasslift/`; point ZLUDA's hook at `sasslift zluda-hook-path`.
3. Depend on a tagged release (needs read access while the repository is private, or a wheel), and
   build ZLUDA with the standalone series plus the runtime interfaces patch (`--extra`).
4. Remove `compat/sasslift/` and the duplicated tests.
