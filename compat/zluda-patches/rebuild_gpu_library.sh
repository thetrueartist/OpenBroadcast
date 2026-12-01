#!/bin/bash
# Rebuild ZLUDA's GPU-side library (ptx/lib/zluda_ptx_impl*.bc) from the patched zluda_ptx_impl.cpp,
# following the procedure in that file's header, with pinned inputs:
#   * clang/llvm-dis/llvm-as and AMD device libs (ocml.bc) built from ZLUDA's own LLVM submodule
#     (ext/llvm-project, branch rocm7101) with LLVM_ENABLE_PROJECTS="llvm;lld;clang" and
#     LLVM_EXTERNAL_PROJECTS=device-libs (see README.md)
#   * HIP headers from ROCm/HIP and ROCm/clr at tag rocm-7.1.0
# Usage: rebuild_gpu_library.sh <llvm build dir> <ZLUDA checkout> <output dir>
set -euo pipefail
B=$1; Z=$2; OUT=$3
WORK=$(mktemp -d); trap 'rm -rf -- "$WORK"' EXIT
# rocm-7.1.0, pinned by commit (tags can move)
fetch_at() { git init -q "$2" && git -C "$2" fetch -q --depth 1 "$1" "$3" && git -C "$2" checkout -q FETCH_HEAD; }
fetch_at https://github.com/ROCm/HIP "$WORK/HIP" 691f2985177584e7ff97ef207fb7752e875d3197
fetch_at https://github.com/ROCm/clr "$WORK/clr" 60baaeec7018aa56f5125dfef7ba4d4a3a0d145e
R=$WORK/rocm; mkdir -p "$R/include/hip" "$R/bin" "$R/amdgcn/bitcode"
cp -r "$WORK/HIP/include/hip/." "$R/include/hip/"; cp -r "$WORK/clr/hipamd/include/hip/." "$R/include/hip/"
cat > "$R/include/hip/hip_version.h" <<'H'
#pragma once
#define HIP_VERSION_MAJOR 7
#define HIP_VERSION_MINOR 1
#define HIP_VERSION_PATCH 0
#define HIP_VERSION_GITHASH ""
#define HIP_VERSION_BUILD_ID 0
#define HIP_VERSION_BUILD_NAME ""
#define HIP_VERSION (HIP_VERSION_MAJOR * 10000000 + HIP_VERSION_MINOR * 100000 + HIP_VERSION_PATCH)
H
printf 'HIP_VERSION_MAJOR=7\nHIP_VERSION_MINOR=1\nHIP_VERSION_PATCH=0\n' > "$R/bin/.hipVersion"
cp "$B"/tools/device-libs/amdgcn/bitcode/*.bc "$R/amdgcn/bitcode/"
# clang 24's HIP wrapper no longer declares these ocml functions that ROCm 7.1's bf16 header calls.
python3 - "$R/include/hip/amd_detail/amd_hip_bf16.h" <<'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
d = ('\nextern "C" __attribute__((device, const)) float __ocml_exp10_f32(float);\n'
     'extern "C" __attribute__((device, pure)) float __ocml_log_f32(float);\n'
     'extern "C" __attribute__((device, pure)) float __ocml_log10_f32(float);\n'
     'extern "C" __attribute__((device, pure)) float __ocml_log2_f32(float);\n')
m = re.search(r"#define\s+\w*BF16\w*_H\w*\s*\n", s); i = m.end() if m else 0
open(p, "w").write(s[:i] + d + s[i:])
PY
filter() { sed '/@llvm.used/d' | sed '/wchar_size/d' | sed '/llvm.module.flags/d' | sed '/__hip_cuid/d' | sed 's/optnone//g' | sed 's/define hidden/define linkonce_odr/g' | sed 's/\"target-cpu\"=\"gfx1030\"//g' | sed -E 's/\"target-features\"=\"[^\"]+\"//g'; }
common=(--target=x86_64-unknown-linux-gnu -DHIP_ENABLE_WARP_SYNC_BUILTINS -std=c++20 -Xclang -fdenormal-fp-math=dynamic -Wall -Wextra -Wsign-compare -Wconversion -x hip "$Z/ptx/lib/zluda_ptx_impl.cpp" -nogpulib --rocm-path="$R" -O3 -mno-wavefrontsize64 -emit-llvm -c --offload-device-only --offload-arch=gfx1030 -Xclang -mlink-bitcode-file -Xclang "$R/amdgcn/bitcode/ocml.bc")
mkdir -p "$OUT"
"$B/bin/clang" "${common[@]}" -o "$WORK/raw.bc"
"$B/bin/llvm-dis" "$WORK/raw.bc" -o - | filter | "$B/bin/llvm-as" - -o "$OUT/zluda_ptx_impl.bc"
"$B/bin/clang" -ffp-model=strict -ffp-exception-behavior=ignore "${common[@]}" -o "$WORK/raw_c.bc"
"$B/bin/llvm-dis" "$WORK/raw_c.bc" -o - | filter | "$B/bin/llvm-as" - -o "$OUT/zluda_ptx_impl_constrained.bc"
ls -la "$OUT"
