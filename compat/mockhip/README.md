# mockhip: AMD's HIP runtime with no GPU, for running ZLUDA itself

`amdhip64_7.dll` built from `mockhip.c` is the part of AMD's HIP runtime that ZLUDA calls (the 105
functions `nvcuda.dll` imports). With it, the patched ZLUDA build exactly as it ships, the
translator executable it starts and NVIDIA's unmodified runtime above them run under Wine on a
machine with no GPU:

```
NVIDIA's runtime  ->  nvcuda.dll (the ZLUDA build, unchanged)  ->  amdhip64_7.dll (this mock)
                          |
                          +-> sasslift.exe (the pinned translator build, unchanged)
```

It is the other half of what `compat/mockcuda` does. mockcuda's executing mode replaces ZLUDA with
a model of it and runs the kernels, so it shows whether the translated code computes the right
thing. mockhip keeps ZLUDA and replaces what is under it, so it shows whether ZLUDA's own code (its
module loader, the kernel-by-kernel translation of large modules, the shared-memory variants,
stream capture) asks AMD's runtime for things that runtime accepts. No kernel is executed: the
program's output is meaningless, and the result is the log. The log is appended to, and each
process that uses the runtime begins its part with a `process` line: the application runs NVIDIA's
runtimes in worker processes, one after another, and every one of them is judged (until 1.1.20 the
log was started again by each process, so only the last worker's calls were).

## What it checks

Each answer is the one hipamd 7.1 gives, written from its source (`hipamd/src/hip_graph.cpp`,
`hip_stream.cpp`, `hip_event.cpp`, `hip_memory.cpp`, `hip_module.cpp`, `hip_platform.cpp`,
`hip_device*.cpp`, and `rocclr/device/pal/paldevice.cpp` for the device):

- **code objects**: an AMD GPU ELF; every kernel that is looked up present in it with its kernel
  descriptor; variables found by name. Each code object ZLUDA built is written to `MOCKHIP_DUMP`.
- **launches**: what `hipModuleLaunchKernel` validates, and what it does not validate and the GPU
  does not forgive: a block's shared memory, the kernel's own plus what the launch adds, against the
  64 KiB a block has (`fatal`).
- **function and device attributes, occupancy**: computed as HIP computes them, from the kernel
  descriptor and a description of an RX 9070 XT. TensorRT sizes some launches from them (a block's
  registers divided by a kernel's), so a made-up value changes what NVIDIA's code asks for.
- **stream capture**: what is recorded and when it runs; what invalidates a capture (a synchronous
  copy or fill anywhere while one is open, waiting for a captured event or a capturing stream,
  allocating outside relaxed mode); who may end one; streams that were not joined; and the
  recursion of `Stream::EndCapture` over the streams that joined, which does not end when three or
  more of them waited for each other in a cycle.

A `fatal` line is something that crashes or hangs AMD's runtime, and ends the process (87). A
`refused` line is an error HIP returns. ZLUDA causes three kinds of refusal on purpose, to find
something out, and `run_zluda.py` does not count them (its docstring lists them).

The last rule is how the mock was checked against hardware. On an RX 9070 XT, OpenBroadcast 1.1.17
crashed in `hipStreamEndCapture` when NVIDIA's combined noise and echo model was loaded (TensorRT
captures it on seven streams). The 1.1.17 ZLUDA build under this mock ends at the same call with
`fatal hipStreamEndCapture does not return`; the build with patch 0007, which puts such a capture
on one stream, records the same 80 nodes on one stream and launches them.

## Running it

```
python compat/mockhip/run_zluda.py --zluda <unpacked zluda-openbroadcast-win64.zip> \
    --translator <unpacked translator/sasslift-win64.zip> --nvdisasm <nvdisasm.exe> \
    --runtime <VFX or AR runtime> --harness vfx_harness.exe --out <work dir> -- GreenScreen --input 'Z:\path\frame.ppm'
```

Needs Linux with Wine and MinGW-w64. NVIDIA's Audio Effects are run with its `effects_demo.exe`
from a prepared runtime folder (`--no-runtime-arg --cwd <folder> -- -c cfg.txt`).

Wine's own C runtime lacks functions the translator's NumPy calls, so `run_zluda.py` has Wine use
the Microsoft runtime the translator build carries, as Windows does.

`tests/rules.c` drives the capture rules directly; `tests/test_compat_mockhip.py` runs it.

## What a pass means, and what it does not

A run that passes shows that the ZLUDA build and the translator build under test, driven by
NVIDIA's real runtime, produce code objects with every kernel NVIDIA's runtime asks for, and make no
call that hipamd's source says it refuses or does not survive. It says nothing about what the
kernels compute (mockcuda's executing mode does), about the amdgcn code the GPU runs, or about
defects in AMD's runtime that its source does not show. The device description is an assumption
where it comes from the driver. It is not GPU validation.

Like the module dumps of mockcuda, the code objects in `MOCKHIP_DUMP` are compiled from NVIDIA's
kernels: keep them on the machine, never commit or share them.

hipamd is MIT-licensed (Advanced Micro Devices); the rules were written from its source, and
`THIRD_PARTY_NOTICES.md` says so.
