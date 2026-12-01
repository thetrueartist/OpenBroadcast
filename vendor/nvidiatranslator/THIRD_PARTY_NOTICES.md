# Third-party notices

The project's own code and documentation are under the MIT License ([LICENSE](LICENSE)). This file
lists what in the repository is not only this project's work, and what the project uses without
redistributing it. It is a description, not legal advice.

## In the repository

### ZLUDA (patches and rebuilt library)

`zluda/patches/*.patch` modify [ZLUDA](https://github.com/vosen/ZLUDA) and contain context lines
from it; `zluda/patches/bc/*.bc` are ZLUDA's GPU-side library (`ptx/lib/zluda_ptx_impl.cpp`, as
patched) compiled to LLVM bitcode. ZLUDA (by Andrzej Janik and contributors) is dual-licensed under
the MIT License or the Apache License 2.0, at the user's option; copies of both are in
`zluda/patches/LICENSE-ZLUDA-MIT` and `zluda/patches/LICENSE-ZLUDA-APACHE`.

The changes made by the patches are offered under the same terms (MIT OR Apache-2.0), so they can
be contributed back to ZLUDA.

### AMD ROCm Device Libraries (in the rebuilt bitcode)

`zluda/patches/bc/*.bc` link in AMD's ROCm Device Libraries (`ocml.bc`), built from the copy in
ZLUDA's LLVM submodule (`rocm7101`). They are under the University of Illinois/NCSA Open Source
License, reproduced here and in `zluda/patches/bc/LICENSE-ROCm-Device-Libs.TXT`:

```
==============================================================================
ROCm-Device-Libs Release License
==============================================================================
University of Illinois/NCSA
Open Source License

Copyright (c) 2014-2016, Advanced Micro Devices, Inc.
All rights reserved.

Developed by:

    AMD Research and AMD HSA Software Development

    Advanced Micro Devices, Inc.

    www.amd.com

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal with
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimers.

    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimers in the
      documentation and/or other materials provided with the distribution.

    * Neither the names of the LLVM Team, University of Illinois at
      Urbana-Champaign, nor the names of its contributors may be used to
      endorse or promote products derived from this Software without specific
      prior written permission.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE
SOFTWARE.
```

The bitcode was compiled against HIP headers from [ROCm/HIP](https://github.com/ROCm/HIP) and
[ROCm/clr](https://github.com/ROCm/clr) at `rocm-7.1.0` (MIT License, Copyright (c) Advanced Micro
Devices, Inc.). The headers are fetched by `rebuild_gpu_library.sh` and are not in the repository.

### Output of NVIDIA's compilers, from this project's sources

* `src/sasslift/corpus.zip` holds, for each of the project's own test kernels, the PTX that
  NVIDIA's nvrtc generates from it, the PTX the translator lifts from the SASS that ptxas
  generates, and inputs and expected outputs.
* `src/sasslift/data/selftest_sm86.cubin` is `selftest_sm86.cu` (next to it) compiled by nvrtc
  and ptxas.

These are compiler output for source written for this project. Code generated from CUDA's device
headers (for example the math library's inline functions) can appear in them; no NVIDIA library,
header or tool is included.

## Used but not redistributed

### NVIDIA CUDA tools

`sasslift toolchain` downloads three components of the CUDA Toolkit 12.6 from NVIDIA's public
redistributable archive (`developer.download.nvidia.com/compute/cuda/redist/`), checks them against
pinned SHA-256 hashes, and keeps them in a user cache (`~/.cache/sasslift`, or `$SASSLIFT_CACHE`):

| component | used for |
|---|---|
| `nvdisasm` | disassembling SASS: the translator's input |
| `nvrtc` | compiling the test kernels (validation and fuzzing only) |
| `ptxas` (from `cuda_nvcc`) | assembling them, and checking lifted PTX reassembles (validation only) |

They are covered by NVIDIA's [CUDA Toolkit End User License
Agreement](https://docs.nvidia.com/cuda/eula/), which the user accepts by downloading them. They
are never committed, packaged or uploaded by this project, including in CI caches of public runs.

### NumPy

A run-time dependency, installed by pip (BSD 3-Clause License).

### ZLUDA build dependencies

`zluda/build_windows.py` clones ZLUDA and its submodules (including LLVM, under the Apache License
2.0 with LLVM Exceptions) and uses Rust, CMake and the AMD HIP SDK installed by the user. None of
these is redistributed here.

## Not in this repository

No NVIDIA runtime, library, model or GPU code other than the compiler output described above is
part of this project. Kernels from other software that the translator is used on stay with the
user; the documentation reports only aggregate statistics about them.
