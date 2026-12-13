#!/bin/sh
# nvcuda.dll with execution: the kernels' DLLs import the zlrt_* functions from it.
set -e
here=$(dirname "$0")
out=${1:-.}
cp "$here/nvcuda.def" "$out/nvcuda_exec.def"
grep -h -o "^ZL [^(]*(" "$here/exec.c" "$here/exec_math.c" "$here/exec_tex.c" 2>/dev/null | sed 's/(//' | awk '{print "    " $NF}' | sed 's/\*//' >> "$out/nvcuda_exec.def"
grep -h -o "^WFRED([a-z0-9_]*" "$here/exec.c" | sed 's/WFRED(/    zlrt_ockl_wfred_/' >> "$out/nvcuda_exec.def"
x86_64-w64-mingw32-gcc -O2 -mf16c -ffp-contract=off -Wall -Wextra -Wno-unused-parameter -Wno-cast-function-type -Wno-unused-function -shared \
    -o "$out/nvcuda.dll" "$here/nvcuda_mock.c" "$here/integrity.c" "$out/nvcuda_exec.def" -static-libgcc -lm
echo "$out/nvcuda.dll"
