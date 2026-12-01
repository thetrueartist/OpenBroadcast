#!/bin/sh
# Build the VFX and AR harnesses with MinGW-w64. NVIDIA's MIT-licensed API headers are fetched
# at pinned commits of github.com/NVIDIA-Maxine into the build directory (not vendored here).
#
#   sh compat/maxine_harness/build.sh <out dir>
set -eu
OUT=${1:?usage: build.sh <out dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
VFX_COMMIT=f12bd18929e9065cff4f24cb93ac5f4202dc1c4a
AR_COMMIT=f54db7ecaa0534b696d6194ac7252fc39e4d94a1
mkdir -p "$OUT/include/vfx" "$OUT/include/ar"
fetch() {  # repo commit path dest
  [ -s "$4" ] || curl -sSf --max-time 120 -o "$4" "https://raw.githubusercontent.com/NVIDIA-Maxine/$1/$2/$3"
}
for f in nvVideoEffects.h nvCVImage.h nvCVStatus.h; do
  fetch Maxine-VFX-SDK $VFX_COMMIT "nvvfx/include/$f" "$OUT/include/vfx/$f"
done
for f in nvAR.h nvAR_defs.h nvCVImage.h nvCVStatus.h; do
  fetch Maxine-AR-SDK $AR_COMMIT "nvar/include/$f" "$OUT/include/ar/$f"
done
CC=${CC:-x86_64-w64-mingw32-gcc}
$CC -O2 -Wall -I"$OUT/include/vfx" -o "$OUT/vfx_harness.exe" "$HERE/vfx_harness.c" -static
if [ -f "$HERE/ar_harness.c" ]; then
  $CC -O2 -Wall -I"$OUT/include/ar" -o "$OUT/ar_harness.exe" "$HERE/ar_harness.c" -static
fi
echo "built in $OUT"
