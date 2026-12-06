# NVIDIA runtime interfaces (patch 0009)

The part of `../0001-ptx-coverage-for-nvidia-maxine-and-tensorrt.patch` and
`../0002-translate-sass-only-modules.patch` that only serves NVIDIA's runtimes: entries in the
driver's undocumented export table (`dark_api`), NVAPI GPU queries, and the `driver.rs` hunks that
back them.

It is not applied by `compat/build_zluda_windows.py`, which applies `../0*.patch` (non-recursive),
and those two patches already contain it. It is kept for the standalone translator's patch series
(0001 PTX coverage, 0002 driver and library functions, 0003 load-time translation, 0004 shared
memory in global memory, 0005 cross-stream event waits, 0006 large modules kernel by kernel, 0007 crash report names the
call, 0008 captures on one stream), which leaves
these changes out; with that series, apply this patch after it:

```bash
python zluda/build_windows.py --extra compat/zluda-patches/runtime-interfaces/0009-nvidia-runtime-interfaces.patch
```

See [docs/translator-extraction.md](../../../docs/translator-extraction.md).
