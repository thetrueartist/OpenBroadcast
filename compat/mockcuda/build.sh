#!/bin/sh
# Build mockcuda's nvcuda.dll with MinGW-w64 (Debian/Ubuntu: apt install gcc-mingw-w64-x86-64).
#   sh compat/mockcuda/build.sh <output dir>
set -e
here=$(dirname "$0")
out=${1:-.}
x86_64-w64-mingw32-gcc -O2 -Wall -Wextra -Wno-unused-parameter -Wno-cast-function-type -shared \
    -o "$out/nvcuda.dll" "$here/nvcuda_mock.c" "$here/integrity.c" "$here/nvcuda.def" -static-libgcc
echo "$out/nvcuda.dll"
