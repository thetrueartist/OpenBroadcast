"""The self-authored validation corpus.

Every kernel here was written for this project to exercise a specific part of the Ampere
instruction subset. Nothing in this file is derived from NVIDIA source, NVIDIA samples or any
third-party kernel: these are ordinary CUDA C++ expressions chosen so that ptxas emits the
opcodes the lifter needs to cover.

Each spec carries a NumPy model of what the kernel computes, so validate.py can check both
  * equivalence: lifted PTX against NVIDIA's own PTX for the same source, bit for bit, and
  * correctness: against the model, independently of either compiler.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

F32, I32, U32, F16 = "float32", "int32", "uint32", "float16"


def fma32(a, b, c):
    """float32 fused multiply-add with a single rounding, as FFMA and PTX fma.rn.f32 perform it.

    nvrtc fuses `x*y+z` into fma.rn.f32 at the NVVM level, before ptxas, so disabling ptxas
    contraction does not un-fuse it and the model has to fuse too. fma() rounds once to
    double; the following narrowing to float32 is exact except at a float32 tie boundary, which
    random inputs do not hit.
    """
    from .exactmath import fma
    x, y, z = (np.asarray(v, dtype=np.float64) for v in np.broadcast_arrays(a, b, c))
    flat = [fma(float(i), float(j), float(k)) for i, j, k in
            zip(x.ravel(), y.ravel(), z.ravel())]
    return np.array(flat, dtype=np.float64).reshape(x.shape).astype(np.float32)


@dataclass
class Buf:
    name: str
    dtype: str
    out: bool = False


@dataclass
class Scalar:
    name: str
    dtype: str
    value: float | int


@dataclass
class KernelSpec:
    name: str
    source: str
    params: list  # Buf | Scalar, in the kernel's parameter order
    n: int = 256
    block: int = 64
    exercises: tuple[str, ...] = ()
    oracle: Callable[[dict[str, np.ndarray], dict[str, float | int], int], dict[str, np.ndarray]] = None
    seed: int = 0
    notes: str = ""
    expect_refusal: bool = False
    tolerance: float = 0.0  # allowed relative difference against the model (0 = bit-exact)
    dynamic_shared: int = 0  # bytes of extern __shared__ memory passed at launch
    extra: dict = field(default_factory=dict)

    def buffers(self) -> list[Buf]:
        return [p for p in self.params if isinstance(p, Buf)]

    def scalars(self) -> list[Scalar]:
        return [p for p in self.params if isinstance(p, Scalar)]


SPECS: list[KernelSpec] = []


def spec(s: KernelSpec) -> KernelSpec:
    SPECS.append(s)
    return s


# -- 1. the baseline: indexing, a guard branch, one FFMA -----------------------------------
spec(KernelSpec(
    name="smoke",
    source=r"""
extern "C" __global__ void smoke(const float *a, const float *b, float *out, int n, float k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * k + b[i];
}
""",
    params=[Buf("a", F32), Buf("b", F32), Buf("out", F32, out=True), Scalar("n", I32, 256),
            Scalar("k", F32, 1.25)],
    exercises=("MOV", "S2R", "IMAD", "IMAD.WIDE", "ISETP", "FFMA", "LDG", "STG", "EXIT"),
    oracle=lambda b, s, n: {"out": fma32(b["a"], np.float32(s["k"]), b["b"])},
))

# -- 2. integer arithmetic and bit manipulation ---------------------------------------------
spec(KernelSpec(
    name="int_ops",
    source=r"""
extern "C" __global__ void int_ops(const int *x, const int *y, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int a = x[i], b = y[i];
    int s = a + b;
    int d = a - b;
    int m = a * b;
    int sh = (a << 3) ^ (b >> 2);
    int bits = (a & b) | (~a & 0x5A5A5A5A);
    int mn = a < b ? a : b;
    out[i] = s + d * 2 + m + sh + bits + mn;
}
""",
    params=[Buf("x", I32), Buf("y", I32), Buf("out", I32, out=True), Scalar("n", I32, 256)],
    exercises=("IADD3", "IMAD", "LOP3", "SHF", "IMNMX", "ISETP"),
    oracle=lambda b, s, n: {"out": (
        (b["x"].astype(np.int64) + b["y"].astype(np.int64)
         + (b["x"].astype(np.int64) - b["y"].astype(np.int64)) * 2
         + b["x"].astype(np.int64) * b["y"].astype(np.int64)
         + ((b["x"].astype(np.int64) << 3) ^ (b["x"] * 0 + (b["y"] >> 2)).astype(np.int64))
         + ((b["x"] & b["y"]) | (~b["x"] & 0x5A5A5A5A)).astype(np.int64)
         + np.minimum(b["x"], b["y"]).astype(np.int64)
         ).astype(np.int32))},
    seed=1,
))

# -- 3. fp32 arithmetic, including the approximate hardware functions ----------------------
spec(KernelSpec(
    name="float_ops",
    source=r"""
extern "C" __global__ void float_ops(const float *x, const float *y, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = x[i], b = y[i];
    float r = a + b;
    r = r * a - b;
    r = fmaf(a, b, r);
    r += fminf(a, b) + fmaxf(a, b);
    r += fabsf(a) - (-b);
    out[i] = r;
}
""",
    params=[Buf("x", F32), Buf("y", F32), Buf("out", F32, out=True), Scalar("n", I32, 256)],
    exercises=("FADD", "FMUL", "FFMA", "FMNMX"),
    oracle=lambda b, s, n: {"out": _float_ops_model(b["x"], b["y"])},
    seed=2,
))


def _float_ops_model(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Float addition is not associative, so the model has to group exactly as the PTX does:
    nvrtc emits `min+max` and `b+|a|` as their own adds before combining with the accumulator."""
    a, bb = x.astype(np.float32), y.astype(np.float32)
    r = (a + bb).astype(np.float32)
    r = ((r * a).astype(np.float32) - bb).astype(np.float32)
    r = fma32(a, bb, r)
    mm = (np.minimum(a, bb) + np.maximum(a, bb)).astype(np.float32)
    r = (r + mm).astype(np.float32)
    ab = (bb + np.abs(a)).astype(np.float32)
    return (r + ab).astype(np.float32)


# -- 4. comparisons and selects ------------------------------------------------------------
spec(KernelSpec(
    name="select_ops",
    source=r"""
extern "C" __global__ void select_ops(const float *x, const int *y, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float f = x[i];
    int k = y[i];
    int r = 0;
    r += (f > 0.0f) ? 7 : -3;
    r += (f == f) ? 1 : 0;
    r += (k > 100) ? k - 100 : 0;
    r += ((k & 1) != 0) ? (int)f : 2 * k;
    out[i] = r;
}
""",
    params=[Buf("x", F32), Buf("y", I32), Buf("out", I32, out=True), Scalar("n", I32, 256)],
    exercises=("FSETP", "ISETP", "SEL", "F2I"),
    oracle=lambda b, s, n: {"out": _select_model(b["x"], b["y"])},
    seed=3,
))


def _select_model(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    f, k = x.astype(np.float32), y.astype(np.int32)
    r = np.where(f > 0, 7, -3).astype(np.int64)
    r += np.where(f == f, 1, 0)
    r += np.where(k > 100, k.astype(np.int64) - 100, 0)
    trunc = np.trunc(f).astype(np.int64)
    r += np.where((k & 1) != 0, trunc, 2 * k.astype(np.int64))
    return r.astype(np.int32)


# -- 5. a counted loop: branches and a reconvergence region --------------------------------
spec(KernelSpec(
    name="loop_reduce",
    source=r"""
extern "C" __global__ void loop_reduce(const float *x, float *out, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (int j = 0; j < iters; ++j) {
        acc = acc * 1.5f + x[i] - (float)j;
    }
    out[i] = acc;
}
""",
    params=[Buf("x", F32), Buf("out", F32, out=True), Scalar("n", I32, 256),
            Scalar("iters", I32, 5)],
    exercises=("BRA", "BSSY", "BSYNC", "ISETP", "FFMA", "I2F"),
    oracle=lambda b, s, n: {"out": _loop_model(b["x"], int(s["iters"]))},
    seed=4,
))


def _loop_model(x: np.ndarray, iters: int) -> np.ndarray:
    acc = np.zeros_like(x, dtype=np.float32)
    for j in range(iters):
        acc = fma32(acc, np.float32(1.5), x.astype(np.float32))
        acc = (acc - np.float32(j)).astype(np.float32)
    return acc


# -- 6. conversions between integer and float ----------------------------------------------
spec(KernelSpec(
    name="convert_ops",
    source=r"""
extern "C" __global__ void convert_ops(const int *x, const float *y, float *fout, int *iout, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fout[i] = (float)x[i] + (float)(unsigned)x[i] * 0.5f;
    iout[i] = (int)y[i] + (int)(y[i] * 2.0f);
}
""",
    params=[Buf("x", I32), Buf("y", F32), Buf("fout", F32, out=True), Buf("iout", I32, out=True),
            Scalar("n", I32, 256)],
    exercises=("I2F", "F2I"),
    oracle=lambda b, s, n: {
        "fout": (b["x"].astype(np.float32)
                 + b["x"].astype(np.uint32).astype(np.float32) * np.float32(0.5)).astype(np.float32),
        "iout": (np.trunc(b["y"].astype(np.float32)).astype(np.int64)
                 + np.trunc((b["y"].astype(np.float32) * np.float32(2.0))).astype(np.int64)
                 ).astype(np.int32)},
    seed=5,
))

# -- 7. 64-bit address arithmetic with a strided, offset access pattern --------------------
spec(KernelSpec(
    name="wide_index",
    source=r"""
extern "C" __global__ void wide_index(const float *base, float *out, int n, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long off = (long long)i * stride;
    float acc = base[off] + base[off + 1];
    out[i] = acc;
}
""",
    params=[Buf("base", F32), Buf("out", F32, out=True), Scalar("n", I32, 128),
            Scalar("stride", I32, 2)],
    n=128,
    exercises=("IMAD.WIDE", "IADD3", "IADD3.X", "LEA", "LEA.HI"),
    oracle=lambda b, s, n: {"out": _wide_model(b["base"], n, int(s["stride"]))},
    seed=6,
    extra={"base_elements": 512},
))


def _wide_model(base: np.ndarray, n: int, stride: int) -> np.ndarray:
    idx = np.arange(n, dtype=np.int64) * stride
    return (base[idx] + base[idx + 1]).astype(np.float32)


# -- 8. byte-level manipulation: permutes and masks -----------------------------------------
spec(KernelSpec(
    name="byte_ops",
    source=r"""
extern "C" __global__ void byte_ops(const unsigned *x, unsigned *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned v = x[i];
    unsigned b0 = v & 0xFFu, b1 = (v >> 8) & 0xFFu, b2 = (v >> 16) & 0xFFu, b3 = v >> 24;
    out[i] = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3;
}
""",
    params=[Buf("x", U32), Buf("out", U32, out=True), Scalar("n", I32, 256)],
    exercises=("PRMT", "LOP3", "SHF", "IADD3"),
    oracle=lambda b, s, n: {"out": _byteswap(b["x"])},
    seed=7,
))


def _byteswap(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.uint32)
    return (((v & 0xFF) << 24) | (((v >> 8) & 0xFF) << 16)
            | (((v >> 16) & 0xFF) << 8) | (v >> 24)).astype(np.uint32)


# -- 9. vectorised 128-bit accesses --------------------------------------------------------
spec(KernelSpec(
    name="vec4_ops",
    source=r"""
extern "C" __global__ void vec4_ops(const float4 *x, float4 *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 v = x[i];
    float4 r;
    r.x = v.x + v.w; r.y = v.y * 2.0f; r.z = v.z - v.x; r.w = v.w + v.y;
    out[i] = r;
}
""",
    params=[Buf("x", F32), Buf("out", F32, out=True), Scalar("n", I32, 64)],
    n=64,
    exercises=("LDG.128", "STG.128", "FADD", "FMUL"),
    oracle=lambda b, s, n: {"out": _vec4_model(b["x"], n)},
    seed=8,
    extra={"elements_per_thread": 4},
))


def _vec4_model(x: np.ndarray, n: int) -> np.ndarray:
    v = x.astype(np.float32).reshape(-1, 4)[:n]
    r = np.empty_like(v)
    r[:, 0] = v[:, 0] + v[:, 3]
    r[:, 1] = v[:, 1] * np.float32(2.0)
    r[:, 2] = v[:, 2] - v[:, 0]
    r[:, 3] = v[:, 3] + v[:, 1]
    return r.reshape(-1).astype(np.float32)


# -- 10. a warp shuffle: expected to be refused by the single-thread interpreter ------------
spec(KernelSpec(
    name="warp_shuffle",
    source=r"""
extern "C" __global__ void warp_shuffle(const float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    out[i] = v;
}
""",
    params=[Buf("x", F32), Buf("out", F32, out=True), Scalar("n", I32, 256)],
    exercises=("SHFL.BFLY", "FADD", "BRA"),
    oracle=lambda b, s, n: {"out": _warp_xor_model(b["x"], n)},
    seed=9,
    extra={"warp": True},
))


# -- 11..13. half precision -----------------------------------------------------------------
# __half2 buffers hold two halves per thread, so they are declared as float16 with
# elements_per_thread = 2 and the memory layout matches the packed register exactly.

def _h2(arr):
    return arr.astype(np.float16).reshape(-1, 2)


def _fma16(a, b, c):
    """f16 fused multiply-add with a single rounding, computed in float64 then narrowed."""
    return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float16)


spec(KernelSpec(
    name="half2_arith",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void half2_arith(const __half2 *x, const __half2 *y, __half2 *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 a = x[i], b = y[i];
    __half2 r = __hadd2(a, b);
    r = __hmul2(r, a);
    r = __hfma2(a, b, r);
    out[i] = r;
}
""",
    params=[Buf("x", F16), Buf("y", F16), Buf("out", F16, out=True), Scalar("n", I32, 128)],
    n=128,
    exercises=("HADD2", "HMUL2", "HFMA2"),
    oracle=lambda b, s, n: {"out": _half2_arith_model(b["x"], b["y"]).reshape(-1)},
    seed=10,
    extra={"elements_per_thread": 2},
))


def _half2_arith_model(x, y):
    a, bb = _h2(x), _h2(y)
    r = (a.astype(np.float64) + bb.astype(np.float64)).astype(np.float16)
    r = (r.astype(np.float64) * a.astype(np.float64)).astype(np.float16)
    return _fma16(a, bb, r)


spec(KernelSpec(
    name="half2_imm",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void half2_imm(const __half2 *x, __half2 *out, __half2 *flags, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 v = x[i];
    __half2 a = __hmul2(v, __floats2half2_rn(0.5f, -2.0f));
    __half2 b = __hadd2(a, __floats2half2_rn(1.0f, -0.75f));
    __half2 c = __hfma2(b, __floats2half2_rn(0.25f, 3.0f), __floats2half2_rn(-1.5f, 0.125f));
    __half2 d = __hmul2(c, __floats2half2_rn(65504.0f, 0.00006103515625f));
    __half2 e = __hadd2(d, __floats2half2_rn(-0.0f, 7.0f));
    __half2 f = __hmax2(e, __floats2half2_rn(-3.0f, 0.5f));
    out[i] = f;
    flags[i] = __hgt2(f, __floats2half2_rn(0.0f, 2.5f));
}
""",
    params=[Buf("x", F16), Buf("out", F16, out=True), Buf("flags", F16, out=True),
            Scalar("n", I32, 128)],
    n=128,
    exercises=("HADD2", "HMUL2", "HFMA2", "HMNMX2", "HSET2"),
    oracle=lambda b, s, n: _half2_imm_model(b["x"]),
    seed=31,
    extra={"elements_per_thread": 2},
))


def _half2_imm_model(x):
    """Each lane gets its own constant: lane 0 is the first argument of __floats2half2_rn."""
    v = _h2(x).astype(np.float64)
    pair = lambda lo, hi: np.array([lo, hi], dtype=np.float16).astype(np.float64)  # noqa: E731
    h = lambda arr: arr.astype(np.float16).astype(np.float64)                     # noqa: E731
    a = h(v * pair(0.5, -2.0))
    b = h(a + pair(1.0, -0.75))
    c = _fma16(b.astype(np.float16), np.broadcast_to(pair(0.25, 3.0).astype(np.float16), b.shape),
               np.broadcast_to(pair(-1.5, 0.125).astype(np.float16), b.shape)).astype(np.float64)
    d = h(c * pair(65504.0, 0.00006103515625))
    e = h(d + pair(-0.0, 7.0))
    f = np.maximum(e, pair(-3.0, 0.5))
    flags = (f > pair(0.0, 2.5)).astype(np.float64)
    return {"out": f.astype(np.float16).reshape(-1), "flags": flags.astype(np.float16).reshape(-1)}


spec(KernelSpec(
    name="dynamic_shared",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void dynamic_shared(const float *x, float *out, float *out2, int n) {
    extern __shared__ unsigned char raw[];
    float *s = (float *)raw;
    __half *h = (__half *)(raw + blockDim.x * sizeof(float));
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    s[t] = x[i];
    h[t] = __float2half(x[i]);
    __syncthreads();
    out[i] = s[t] + 2.0f * s[(t + 1) % blockDim.x];
    out2[i] = __half2float(h[(t + 3) % blockDim.x]);
}
""",
    params=[Buf("x", F32), Buf("out", F32, out=True), Buf("out2", F32, out=True),
            Scalar("n", I32, 256)],
    n=256,
    exercises=("STS", "LDS"),
    oracle=lambda b, s, n: _dynamic_shared_model(b["x"], 64),
    seed=32,
    dynamic_shared=64 * 4 + 64 * 2,
    extra={"warp": True},
    notes="extern __shared__: no static size in the cubin, the launch supplies the bytes",
))


def _dynamic_shared_model(x, block):
    xs = x.astype(np.float32).reshape(-1, block)
    nxt = np.roll(xs, -1, axis=1)
    out = (xs + np.float32(2.0) * nxt).astype(np.float32)
    out2 = np.roll(xs, -3, axis=1).astype(np.float16).astype(np.float32)
    return {"out": out.reshape(-1), "out2": out2.reshape(-1)}


spec(KernelSpec(
    name="p2r_spill",
    source=r"""
extern "C" __global__ void p2r_spill(const float *x, float *out, int n, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bool b0 = x[i] > 0.0f; bool b1 = x[i] > 1.0f; bool b2 = x[i] > 2.0f; bool b3 = x[i] > 3.0f; bool b4 = x[i] > 4.0f; bool b5 = x[i] > 5.0f; bool b6 = x[i] > 6.0f; bool b7 = x[i] > 7.0f; bool b8 = x[i] > 8.0f; bool b9 = x[i] > 9.0f;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int j = 0; j < m; ++j) {
        float v = x[(i + j) % n];
        if (b0) acc0 += v * 1.0f; b0 = (acc0 > 0.5f) != b1;
        if (b1) acc1 += v * 2.0f; b1 = (acc1 > 1.5f) != b2;
        if (b2) acc2 += v * 3.0f; b2 = (acc2 > 2.5f) != b3;
        if (b3) acc3 += v * 4.0f; b3 = (acc3 > 3.5f) != b4;
        if (b4) acc0 += v * 5.0f; b4 = (acc0 > 4.5f) != b5;
        if (b5) acc1 += v * 6.0f; b5 = (acc1 > 5.5f) != b6;
        if (b6) acc2 += v * 7.0f; b6 = (acc2 > 6.5f) != b7;
        if (b7) acc3 += v * 8.0f; b7 = (acc3 > 7.5f) != b8;
        if (b8) acc0 += v * 9.0f; b8 = (acc0 > 8.5f) != b9;
        if (b9) acc1 += v * 10.0f; b9 = (acc1 > 9.5f) != b0;
    }
    out[i] = acc0 + acc1 + acc2 + acc3;
}
""",
    params=[Buf("x", F32), Buf("out", F32, out=True), Scalar("n", I32, 256), Scalar("m", I32, 12)],
    n=256,
    exercises=("P2R",),
    oracle=lambda b, s, n: {"out": _p2r_spill_model(b["x"], int(s["n"]), int(s["m"]))},
    seed=33,
    notes="ten loop-carried booleans: ptxas parks predicates in registers with P2R",
))


def _p2r_spill_model(x, n, m, nb=10):
    from .exactmath import fma
    f = np.float32
    x = x.astype(np.float32)
    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        b = [bool(x[i] > f(j)) for j in range(nb)]
        acc = [f(0)] * 4
        for jj in range(m):
            v = x[(i + jj) % n]
            for j in range(nb):
                if b[j]:   # nvrtc fuses `acc += v * k` into one fma
                    acc[j % 4] = f(fma(float(v), float(j + 1), float(acc[j % 4])))
                b[j] = bool(acc[j % 4] > f(j + 0.5)) != b[(j + 1) % nb]
        out[i] = f(f(f(acc[0] + acc[1]) + acc[2]) + acc[3])
    return out


def _special_pairs(seed: int = 34):
    """Every special value against every other, then random magnitudes across the whole range."""
    f = np.float32
    pool = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 3.0, 0.1, -7.5,
                     1.4e-45, -1.4e-45, 1e-40, 1.1754944e-38, -1.1754942e-38, 3.4028235e38,
                     -3.4028235e38, 1e30, 1e-30, 2.0 ** 126, 2.0 ** -126, 2.0 ** 127, 2.0 ** -149,
                     5e-39, 1.9999999, 0.33333334, 16777216.0, 1e38], dtype=np.float32)
    x, y = np.meshgrid(pool, pool)
    rng = np.random.default_rng(seed)
    n = 2048
    rx = (rng.uniform(-1, 1, n) * 2.0 ** rng.integers(-149, 128, n)).astype(f)
    ry = (rng.uniform(-1, 1, n) * 2.0 ** rng.integers(-149, 128, n)).astype(f)
    xs = np.concatenate([x.ravel(), rx])[:n]
    ys = np.concatenate([y.ravel(), ry])[:n]
    return xs.astype(f), ys.astype(f)


_PM_X, _PM_Y = _special_pairs()


spec(KernelSpec(
    name="precise_math",
    source=r"""
extern "C" __global__ void precise_math(const float *x, const float *y, float *q, float *q2,
                                        float *r, float *s, float *q3, float *q4, float *q5,
                                        float *q6, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = x[i], b = y[i];
    q[i] = a / b;
    q2[i] = b / (a * 0.5f);
    r[i] = 1.0f / b;
    s[i] = sqrtf(a);
    q3[i] = -a / b;
    q4[i] = a / 3.0f;
    q5[i] = 2.5f / b;
    q6[i] = a / a;
}
""",
    params=[Buf("x", F32), Buf("y", F32), Buf("q", F32, out=True), Buf("q2", F32, out=True),
            Buf("r", F32, out=True), Buf("s", F32, out=True), Buf("q3", F32, out=True),
            Buf("q4", F32, out=True), Buf("q5", F32, out=True), Buf("q6", F32, out=True),
            Scalar("n", I32, 2048)],
    n=2048,
    exercises=("FCHK", "MUFU"),
    oracle=lambda b, s, n: _precise_math_model(b["x"], b["y"]),
    seed=34,
    extra={"inputs": {"x": _PM_X, "y": _PM_Y}},
    notes="ptxas's correctly-rounded divide, reciprocal and sqrt: slow paths become div.rn etc.",
))


def _precise_math_model(x, y):
    with np.errstate(all="ignore"):
        x, y = x.astype(np.float32), y.astype(np.float32)
        return {"q": x / y, "q2": y / (x * np.float32(0.5)), "r": np.float32(1.0) / y,
                "s": np.sqrt(x), "q3": -x / y, "q4": x / np.float32(3.0),
                "q5": np.float32(2.5) / y, "q6": x / x}


_IP_INTS = [(k * 2654435761) & 0x7FFFFFFF for k in range(32)]
_IP_FLOATS = [float(k) * 0.375 - 2.5 for k in range(16)]
_IP_WORDS = _IP_INTS + [int(np.float32(f).view(np.int32)) for f in _IP_FLOATS]

spec(KernelSpec(
    name="indexed_param",
    source=r"""
struct P { int v[32]; float f[16]; };
extern "C" __global__ void indexed_param(P p, const int *sel, int *out, float *fo, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int s = sel[i];
    out[i] = p.v[s & 31];
    fo[i] = p.f[(s >> 5) & 15];
}
""",
    params=[Scalar("p", I32, _IP_WORDS), Buf("sel", I32), Buf("out", I32, out=True),
            Buf("fo", F32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("LDC",),
    oracle=lambda b, s, n: {"out": np.array(_IP_INTS, np.int32)[b["sel"] & 31],
                            "fo": np.array(_IP_FLOATS, np.float32)[(b["sel"] >> 5) & 15]},
    seed=35,
    notes="register-indexed reads of a by-value struct parameter: LDC c[0x0][Rn+off]",
))


def _walk_model(b, s, n):
    v = np.array(_IP_INTS, np.int64)
    sel = b["sel"].astype(np.int64)
    out = np.zeros(n, np.int64)
    for i in range(n):
        lo, cnt = sel[i] & 15, (sel[i] >> 4) & 15
        j = np.arange(lo, lo + cnt)
        out[i] = (v[j] * v[(j + 3) & 31]).sum() + i
    return {"out": (out & 0xFFFFFFFF).astype(np.uint32).view(np.int32)}


spec(KernelSpec(
    name="indexed_param_walk",
    source=r"""
struct P { int v[32]; float f[16]; };
extern "C" __global__ void indexed_param_walk(P p, const int *sel, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int s = sel[i], lo = s & 15, cnt = (s >> 4) & 15;
    int acc = i;
    for (int j = lo; j < lo + cnt; ++j)
        acc += p.v[j] * p.v[(j + 3) & 31];
    out[i] = acc;
}
""",
    params=[Scalar("p", I32, _IP_WORDS), Buf("sel", I32), Buf("out", I32, out=True),
            Scalar("n", I32, 256)],
    n=256,
    exercises=("LDC",),
    oracle=_walk_model,
    seed=36,
    notes="a loop walking a by-value array: ptxas keeps the bank address in a register, c[0x0][Rn]",
))


def _bmsk_ref(a, b, wrap):
    a = a.astype(np.int64) & 0xFFFFFFFF
    b = b.astype(np.int64) & 0xFFFFFFFF
    if wrap:
        a1, b1 = a & 31, b & 31
    else:
        a1, b1 = np.minimum(a, 32), np.minimum(b, 32)
    s = np.minimum(a1 + b1, 32)
    full = np.int64(0xFFFFFFFF)
    m0 = np.where(a1 < 32, (full << np.minimum(a1, 31)) & full, 0)
    m1 = np.where(s < 32, (full << np.minimum(s, 31)) & full, 0)
    return (m0 & ~m1 & full).astype(np.uint32).view(np.int32)


def _bit_masks_model(x, y):
    # positions and widths span 0..63 so clamping and wrapping both matter
    a, b = x & 63, y & 63
    out = np.zeros(4 * len(x), np.int32)
    out[0::4] = _bmsk_ref(a, b, False)
    out[1::4] = _bmsk_ref(a, b, True)
    out[2::4] = _bmsk_ref(a, np.full_like(a, 1), False)   # constant width, as TensorRT uses
    out[3::4] = _bmsk_ref(np.full_like(a, 3), b, True)
    return {"out": out}


spec(KernelSpec(
    name="bit_masks",
    source=r"""
__device__ unsigned bm_clamp(unsigned a, unsigned b) {
    unsigned d; asm("bmsk.clamp.b32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ unsigned bm_wrap(unsigned a, unsigned b) {
    unsigned d; asm("bmsk.wrap.b32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
extern "C" __global__ void bit_masks(const int *x, const int *y, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned a = x[i] & 63, b = y[i] & 63;
    out[4 * i + 0] = bm_clamp(a, b);
    out[4 * i + 1] = bm_wrap(a, b);
    out[4 * i + 2] = bm_clamp(a, 1u);
    out[4 * i + 3] = bm_wrap(3u, b);
}
""",
    params=[Buf("x", I32), Buf("y", I32), Buf("out", I32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("BMSK",),
    oracle=lambda b, s, n: _bit_masks_model(b["x"], b["y"]),
    seed=37,
    extra={"elements_per_thread": 4,
           "inputs": {"x": np.random.default_rng(38).integers(0, 2**31 - 1, 256, dtype=np.int64).astype(np.int32),
                      "y": np.random.default_rng(39).integers(0, 2**31 - 1, 256, dtype=np.int64).astype(np.int32)}},
    notes="bmsk.clamp and bmsk.wrap with positions and widths past 32",
))


def _scaled_products_model(a, b, ftz):
    def flush(x):
        x = x.astype(np.float32)
        if ftz:
            x = np.where(np.abs(x) < np.float32(1.17549435e-38), np.copysign(np.float32(0), x), x)
        return x.astype(np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        p = flush(flush(a) * flush(b))
        out = [flush(p * np.float32(s)) for s in (0.5, 0.25, 0.125)]
    return np.stack(out, axis=1).reshape(-1)


def _scaled_fused_model(a, b, ftz):
    """FMUL.D2/.D4/.D8 as ptxas emits them when contracting: the exact product, scaled, rounded
    once (computed in float64, where the product of two floats and the scale are exact)."""
    def flush(x):
        if not ftz:
            return x
        return np.where(np.abs(x) < np.float32(1.17549435e-38), np.copysign(np.float32(0), x), x)
    a64, b64 = flush(a).astype(np.float64), flush(b).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        out = [flush((a64 * b64 * s).astype(np.float32)) for s in (0.5, 0.25, 0.125)]
    return np.stack(out, axis=1).reshape(-1).astype(np.float32)


def _scaled_inputs(seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(256).astype(np.float32) * np.float32(4)
    b = rng.standard_normal(256).astype(np.float32) * np.float32(4)
    # products near the bottom of the normal range (halving makes them subnormal), products
    # that overflow, and exact zeros, infinities and NaN
    a[:32] = np.float32(1.5e-38) * rng.uniform(1, 4, 32).astype(np.float32)
    b[:32] = rng.uniform(0.5, 2, 32).astype(np.float32)
    a[32:48] = np.float32(3e38)
    b[32:48] = rng.uniform(0.9, 4, 16).astype(np.float32)
    a[48:52] = [0.0, -0.0, np.inf, np.nan]
    return {"a": a, "b": b}


_SCALED_SRC = r"""
extern "C" __global__ void NAME(const float *a, const float *b, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // each product is recomputed after a store that may alias a and b, so ptxas cannot share
    // it and folds every scale into its own FMUL.Dn
    out[3 * i + 0] = a[i] * b[i] * 0.5f;
    out[3 * i + 1] = (a[i] * b[i]) * 0.25f;
    out[3 * i + 2] = a[i] * b[i] * 0.125f;
}
"""

for _ftz_on in (False, True):
    spec(KernelSpec(
        name="scaled_products_ftz" if _ftz_on else "scaled_products",
        source=_SCALED_SRC.replace("NAME", "scaled_products_ftz" if _ftz_on else "scaled_products"),
        params=[Buf("a", F32), Buf("b", F32), Buf("out", F32, out=True), Scalar("n", I32, 256)],
        n=256,
        exercises=("FMUL.D2", "FMUL.D4", "FMUL.D8"),
        oracle=(lambda ftz: lambda bufs, s, n: {"out": _scaled_products_model(bufs["a"], bufs["b"], ftz)})(_ftz_on),
        seed=40 + _ftz_on,
        extra={"elements_per_thread": 3, "inputs": _scaled_inputs(40 + _ftz_on),
               "contracted_oracle": (lambda ftz: lambda bufs, s, n: {
                   "out": _scaled_fused_model(bufs["a"], bufs["b"], ftz)})(_ftz_on),
               **({"nvrtc_flags": ["-ftz=true"]} if _ftz_on else {})},
        notes="a*b scaled by 1/2, 1/4, 1/8: ptxas fuses the scale into FMUL.D2/.D4/.D8, "
              "with operands chosen so products overflow and halved products go subnormal",
    ))


spec(KernelSpec(
    name="l2_prefetch_hints",
    source=r"""
extern "C" __global__ void l2_prefetch_hints(const int *a, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int v, w, x;
    asm volatile("ld.global.nc.L2::128B.u32 %0, [%1];" : "=r"(v) : "l"(a + i));
    asm volatile("ld.global.L2::64B.u32 %0, [%1];" : "=r"(w) : "l"(a + n - 1 - i));
    asm volatile("ld.global.L2::256B.u32 %0, [%1];" : "=r"(x) : "l"(a + (i ^ 1)));
    out[i] = v * 3 + w - x;
}
""",
    params=[Buf("a", I32), Buf("out", I32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("LDG.LTC64B", "LDG.LTC128B", "LDG.LTC256B"),
    oracle=lambda b, s, n: {"out": (b["a"].astype(np.int64)[:n] * 3 + b["a"][:n][::-1]
                                    - b["a"][np.arange(n) ^ 1]).astype(np.int32)},
    seed=42,
    notes="loads with L2 prefetch-size hints, which TensorRT's convolution kernels use",
))


_SW_BYTES = np.random.default_rng(43).integers(0, 256, 32, dtype=np.int64).astype(np.uint8)
_SW_HALVES = np.random.default_rng(44).integers(-32768, 32767, 8, dtype=np.int64).astype(np.int16)
_SW_SBYTES = np.random.default_rng(45).integers(-128, 127, 8, dtype=np.int64).astype(np.int8)
_SW_WORDS = [int(w) for w in np.concatenate([_SW_BYTES.view(np.uint8), _SW_HALVES.view(np.uint8),
                                             _SW_SBYTES.view(np.uint8)]).view(np.int32)]


def _subword_model(sel):
    s = sel.astype(np.int64)
    b = _SW_BYTES.astype(np.int64)[s & 31]
    h = _SW_HALVES.astype(np.int64)[(s >> 5) & 7]
    sb = _SW_SBYTES.astype(np.int64)[(s >> 8) & 7]
    fixed = int(_SW_BYTES[3]) * 7 + int(_SW_HALVES[1]) * 3 - int(_SW_SBYTES[5])
    return {"out": ((b * 1000003 + h * 131 + sb + fixed) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)}


spec(KernelSpec(
    name="subword_param",
    source=r"""
struct Q { unsigned char b[32]; short h[8]; signed char sb[8]; };
extern "C" __global__ void subword_param(Q q, const int *sel, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int s = sel[i];
    int fixed = q.b[3] * 7 + q.h[1] * 3 - q.sb[5];
    out[i] = q.b[s & 31] * 1000003 + q.h[(s >> 5) & 7] * 131 + q.sb[(s >> 8) & 7] + fixed;
}
""",
    params=[Scalar("q", I32, _SW_WORDS), Buf("sel", I32), Buf("out", I32, out=True),
            Scalar("n", I32, 256)],
    n=256,
    exercises=("LDC.U8", "LDC.S16", "LDC.S8"),
    oracle=lambda b, s, n: _subword_model(b["sel"][:n]),
    seed=46,
    notes="bytes and half-words of a by-value struct, by register index and at fixed offsets",
))


def _calls_model(x):
    m32 = 0xFFFFFFFF

    def s32(v):
        v &= m32
        return v - (1 << 32) if v >> 31 else v

    def mix(a, b):
        return s32((s32(a ^ s32(b << 3)) * 7) + (b >> 2))

    def scramble(v):
        return ((v * 2654435761) & m32) ^ (mix(s32(v), 5) & m32)

    out = []
    for i, a in enumerate(int(v) for v in x):
        j = 0
        while j < (a & 3) + 1:   # the bound is re-read after every update, as in the C loop
            a = mix(a, j)
            j += 1
        out.append(s32(scramble(a & m32) + i))
    return {"out": np.array(out, dtype=np.int64).astype(np.int32)}


spec(KernelSpec(
    name="cross_section_calls",
    source=r"""
#ifndef NOINLINE
#define NOINLINE __noinline__
#endif
NOINLINE __device__ int mix(int a, int b) { return (a ^ (b << 3)) * 7 + (b >> 2); }
NOINLINE __device__ unsigned scramble(unsigned v) { return (v * 2654435761u) ^ (unsigned)mix((int)v, 5); }
extern "C" __global__ void cross_section_calls(const int *x, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int acc = x[i];
    for (int j = 0; j < (acc & 3) + 1; ++j)
        acc = mix(acc, j);
    out[i] = (int)scramble((unsigned)acc) + i;
}
""",
    params=[Buf("x", I32), Buf("out", I32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("CALL.ABS.NOINC", "RET.ABS.NODEC"),
    oracle=lambda b, s, n: _calls_model(b["x"][:n]),
    seed=47,
    extra={"nvrtc_flags": ["-rdc=true", "-DNOINLINE=__noinline__"], "ptxas_flags": ["-c"],
           "reference_nvrtc_flags": ["-DNOINLINE=__forceinline__"]},
    notes="relocatable code: each function in its own section, called with CALL.ABS.NOINC and a "
          "return address in R20:R21 written as two relocations, as TensorRT's linked "
          "activations are; one callee calls the other",
))


# -- asynchronous copies and tensor cores ----------------------------------------------------

def _async_inputs():
    rng = np.random.default_rng(48)
    return {"g": rng.integers(-2**31, 2**31 - 1, 32 * 4 * 4, dtype=np.int64).astype(np.int32),
            "sel": rng.integers(0, 2**31 - 1, 32, dtype=np.int64).astype(np.int32),
            "out": np.zeros(32 * 12, dtype=np.int32)}


def _async_model(g, sel):
    gb = g.view(np.uint8)
    out = np.zeros((32, 48), dtype=np.uint8)
    for t in range(32):
        s = int(sel[t])
        f16, f8, ignore = s % 17, (s >> 5) % 9, (s >> 9) & 1
        out[t, 0:16] = gb[16 * t:16 * t + 16]                                   # full, .cg
        out[t, 16:16 + f16] = gb[16 * (t + 32):16 * (t + 32) + f16]            # src-size
        if not ignore:
            out[t, 32:48] = gb[16 * (t + 64):16 * (t + 64) + 16]                # ignore-src
    out8 = np.zeros((32, 8), dtype=np.uint8)
    for t in range(32):
        f8 = (int(sel[t]) >> 5) % 9
        out8[t, :f8] = gb[8 * (t + 192):8 * (t + 192) + f8]                     # 8 bytes, src-size
    return {"out": np.concatenate([out.reshape(32, 12, 4)[:, :, :].reshape(32, 48),
                                   ], axis=1).view(np.int32).reshape(-1)[:32 * 12],
            "out8": out8.view(np.int32).reshape(-1)}


spec(KernelSpec(
    name="async_copy",
    source=r"""
extern "C" __global__ void async_copy(const int4 *g, const int *sel, int *out, int *out8, int n) {
    __shared__ __align__(16) int4 sm[3 * 32];
    __shared__ __align__(8) int2 sm8[32];
    int t = threadIdx.x, s = sel[t];
    int f16 = s % 17, f8 = (s >> 5) % 9, ignore = (s >> 9) & 1;
    unsigned d = (unsigned)__cvta_generic_to_shared(sm + t);
    unsigned d8 = (unsigned)__cvta_generic_to_shared(sm8 + t);
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(d), "l"(g + t));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(d + 32 * 16), "l"(g + t + 32), "r"(f16));
    asm volatile("{ .reg .pred p; setp.ne.s32 p, %2, 0; cp.async.cg.shared.global [%0], [%1], 16, p; }"
                 :: "r"(d + 64 * 16), "l"(g + t + 64), "r"(ignore));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(d8), "l"((const char *)g + 8 * (t + 192)), "r"(f8));
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    for (int k = 0; k < 3; ++k) {
        int4 v = sm[k * 32 + t];
        out[12 * t + 4 * k + 0] = v.x; out[12 * t + 4 * k + 1] = v.y;
        out[12 * t + 4 * k + 2] = v.z; out[12 * t + 4 * k + 3] = v.w;
    }
    int2 v8 = sm8[t];
    out8[2 * t] = v8.x; out8[2 * t + 1] = v8.y;
}
""",
    params=[Buf("g", I32), Buf("sel", I32), Buf("out", I32, out=True), Buf("out8", I32, out=True),
            Scalar("n", I32, 32)],
    n=32,
    block=32,
    exercises=("LDGSTS", "LDGSTS.ZFILL", "LDGDEPBAR", "DEPBAR"),
    oracle=lambda b, s, n: _async_model(b["g"], b["sel"]),
    seed=48,
    extra={"warp": True, "inputs": {**_async_inputs(), "out8": np.zeros(64, dtype=np.int32)}},
    notes="cp.async of 16 and 8 bytes: whole, with src-size 0-16 per thread (ptxas: LDGSTS.ZFILL "
          "with an advanced source address) and with ignore-src (a source-valid predicate)",
))


def _tc_inputs():
    rng = np.random.default_rng(49)
    small = lambda n: rng.integers(-3, 4, n).astype(np.float16)     # noqa: E731  exact sums
    a, b, c = small(16 * 16), small(16 * 8), small(16 * 8)
    return {"a": a, "b": b, "bt": b.reshape(16, 8).T.copy().reshape(-1), "c": c,
            "a8": rng.integers(-128, 128, 16 * 32).astype(np.int8).view(np.int32),
            "bt8": rng.integers(-128, 128, 8 * 32).astype(np.int8).view(np.int32),
            "c32": rng.integers(-100000, 100000, 16 * 8).astype(np.int32),
            "d32": np.zeros(128, np.float32), "d16": np.zeros(128, np.float16),
            "ds": np.zeros(128, np.int32), "x1": np.zeros(32, np.int32)}


def _tc_model(bufs):
    a = bufs["a"].astype(np.float64).reshape(16, 16)
    b = bufs["b"].astype(np.float64).reshape(16, 8)
    c = bufs["c"].astype(np.float64).reshape(16, 8)
    a8 = bufs["a8"].view(np.int8).astype(np.int64).reshape(16, 32)
    b8 = bufs["bt8"].view(np.int8).astype(np.int64).reshape(8, 32).T
    c32 = bufs["c32"].astype(np.int64).reshape(16, 8)
    # ldmatrix .x1 of the 8x8 block of a at rows 8-15, cols 8-15: lane t holds row t/4,
    # columns 2(t%4) and 2(t%4)+1 as two halves of one register (PTX ISA, ldmatrix)
    blk = bufs["a"].reshape(16, 16)[8:16, 8:16].view(np.uint16).astype(np.int64)
    x1 = np.array([blk[t // 4, 2 * (t % 4)] | blk[t // 4, 2 * (t % 4) + 1] << 16 for t in range(32)])
    return {"d32": (a @ b + c).astype(np.float32).reshape(-1),
            "d16": (a @ b + c).astype(np.float16).reshape(-1),
            "ds": ((a8 @ b8 + c32) & 0xFFFFFFFF).astype(np.uint32).view(np.int32).reshape(-1),
            "x1": x1.astype(np.uint32).view(np.int32)}


spec(KernelSpec(
    name="tensor_cores",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void tensor_cores(const __half *a, const __half *b, const __half *bt,
        const __half *c, const int *a8, const int *bt8, const int *c32,
        float *d32, __half *d16, int *ds, int *x1, int n) {
    __shared__ __align__(16) __half sa[16 * 16], sb[16 * 8], sbt[8 * 16], sc[16 * 8];
    int t = threadIdx.x, g = t >> 2, q = t & 3;
    for (int k = t; k < 256; k += 32) sa[k] = a[k];
    for (int k = t; k < 128; k += 32) { sb[k] = b[k]; sbt[k] = bt[k]; sc[k] = c[k]; }
    __syncthreads();
    unsigned a0, a1, a2, a3, b0, b1, t0, t1, c0, c1, e0;
    // A: lanes 0-15 address rows 0-15 at column 0, lanes 16-31 the same rows at column 8
    unsigned pa = (unsigned)__cvta_generic_to_shared(sa + (t % 16) * 16 + (t / 16) * 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(pa));
    // B as column-major (its transpose stored row-major): .x2 without .trans
    unsigned pbt = (unsigned)__cvta_generic_to_shared(sbt + (t % 8) * 16 + ((t / 8) % 2) * 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(pbt));
    // B row-major: .x2 .trans gives the same fragment
    unsigned pb = (unsigned)__cvta_generic_to_shared(sb + (t % 16) * 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(t0), "=r"(t1) : "r"(pb));
    unsigned pc = (unsigned)__cvta_generic_to_shared(sc + (t % 16) * 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "r"(pc));
    unsigned px = (unsigned)__cvta_generic_to_shared(sa + (8 + t % 8) * 16 + 8);
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(e0) : "r"(px));
    x1[t] = e0;
    // f32 accumulators: C from the f16 tile
    float f[4];
    for (int i = 0; i < 4; ++i) f[i] = __half2float(c[(g + (i >= 2) * 8) * 8 + q * 2 + (i & 1)]);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    for (int i = 0; i < 4; ++i) d32[(g + (i >= 2) * 8) * 8 + q * 2 + (i & 1)] = f[i];
    // f16 accumulators, B through the transposing load
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(t0), "r"(t1));
    ((unsigned *)d16)[(g * 8 + q * 2) / 2] = c0;
    ((unsigned *)d16)[((g + 8) * 8 + q * 2) / 2] = c1;
    // int8: fragments read straight from global memory
    int i0 = c32[g * 8 + q * 2], i1 = c32[g * 8 + q * 2 + 1];
    int i2 = c32[(g + 8) * 8 + q * 2], i3 = c32[(g + 8) * 8 + q * 2 + 1];
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(i0), "+r"(i1), "+r"(i2), "+r"(i3)
                 : "r"(a8[g * 8 + q]), "r"(a8[(g + 8) * 8 + q]), "r"(a8[g * 8 + 4 + q]), "r"(a8[(g + 8) * 8 + 4 + q]),
                   "r"(bt8[g * 8 + q]), "r"(bt8[g * 8 + 4 + q]));
    ds[g * 8 + q * 2] = i0; ds[g * 8 + q * 2 + 1] = i1;
    ds[(g + 8) * 8 + q * 2] = i2; ds[(g + 8) * 8 + q * 2 + 1] = i3;
}
""",
    params=[Buf("a", F16), Buf("b", F16), Buf("bt", F16), Buf("c", F16), Buf("a8", I32),
            Buf("bt8", I32), Buf("c32", I32), Buf("d32", F32, out=True), Buf("d16", F16, out=True),
            Buf("ds", I32, out=True), Buf("x1", I32, out=True), Scalar("n", I32, 32)],
    n=32,
    block=32,
    exercises=("LDSM.16.M88.4", "LDSM.16.M88.2", "LDSM.16.MT88.2", "LDSM.16.M88",
               "HMMA.16816.F32", "HMMA.16816.F16", "IMMA.16832.S8.S8"),
    oracle=lambda b, s, n: _tc_model(b),
    seed=49,
    extra={"warp": True, "inputs": _tc_inputs()},
    notes="one warp: ldmatrix x1/x2/x4/.trans and mma m16n8k16 (f16 into f32 and f16) and "
          "m16n8k32 (s8 into s32); f16 inputs are small integers so every sum is exact",
))


def _f2i_inputs():
    rng = np.random.default_rng(50)
    x = (rng.uniform(-300, 300, 256)).astype(np.float32)
    x[:64] = np.floor(x[:64]) + np.float32(0.5)                       # exact ties
    special = [np.nan, np.inf, -np.inf, 3e9, -3e9, 1e-40, -1e-40, 2.5, -2.5, 0.5, -0.5, 1.5,
               127.5, 128.0, -128.5, -129.0, 255.5, 256.0, -0.0, 4.4e9, 2147483520.0, -2147483904.0]
    x[64:64 + len(special)] = np.array(special, dtype=np.float32)
    return {"x": x, "out": np.zeros(256 * 10, np.int32)}


def _f2i_model(x):
    x = x.astype(np.float32)
    ftz = np.where(np.abs(x) < np.float32(1.17549435e-38), np.float32(0), x)

    def conv(v, fn, lo, hi):
        with np.errstate(invalid="ignore"):
            r = fn(v.astype(np.float64))
        r = np.where(np.isnan(r), 0, np.clip(np.nan_to_num(r, posinf=hi, neginf=lo), lo, hi))
        return r.astype(np.int64)
    I32 = (-2**31, 2**31 - 1)
    rni, rzi = conv(x, np.rint, *I32), conv(x, np.trunc, *I32)
    rmi, rpi = conv(x, np.floor, *I32), conv(x, np.ceil, *I32)
    rpi_ftz = conv(ftz, np.ceil, *I32)
    u32 = conv(x, np.trunc, 0, 2**32 - 1)
    s8 = conv(x, np.rint, -128, 127)
    s8z = conv(ftz, np.trunc, -128, 127)
    nxt = np.roll(x, -1)
    a2, b2 = rni, conv(nxt, np.rint, *I32)
    sat8 = lambda v: np.clip(v, -128, 127) & 0xFF                     # noqa: E731
    satu8 = lambda v: np.clip(v, 0, 255) & 0xFF                       # noqa: E731
    pack = ((u32 & 0xFFFF) << 16) | (sat8(a2) << 8) | sat8(b2)
    pack_u = (satu8(rzi) << 8) | satu8(rpi)
    cols = [rni, rzi, rmi, rpi, rpi_ftz, u32, s8, s8z, pack, pack_u]
    out = np.stack([c & 0xFFFFFFFF for c in cols], axis=1).astype(np.uint32).view(np.int32)
    return {"out": out.reshape(-1)}


spec(KernelSpec(
    name="float_to_int",
    source=r"""
extern "C" __global__ void float_to_int(const float *x, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float f = x[i], g = x[(i + 1) % n];
    int r[10];
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r[0]) : "f"(f));
    asm("cvt.rzi.s32.f32 %0, %1;" : "=r"(r[1]) : "f"(f));
    asm("cvt.rmi.s32.f32 %0, %1;" : "=r"(r[2]) : "f"(f));
    asm("cvt.rpi.s32.f32 %0, %1;" : "=r"(r[3]) : "f"(f));
    asm("cvt.rpi.ftz.s32.f32 %0, %1;" : "=r"(r[4]) : "f"(f));
    asm("cvt.rzi.u32.f32 %0, %1;" : "=r"(r[5]) : "f"(f));
    short h0, h1;
    asm("cvt.rni.sat.s8.f32 %0, %1;" : "=h"(h0) : "f"(f));
    asm("cvt.rzi.ftz.sat.s8.f32 %0, %1;" : "=h"(h1) : "f"(f));
    r[6] = (signed char)h0;
    r[7] = (signed char)h1;
    int b2;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(b2) : "f"(g));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;" : "=r"(r[8]) : "r"(r[0]), "r"(b2), "r"(r[5]));
    asm("cvt.pack.sat.u8.s32.b32 %0, %1, %2, 0;" : "=r"(r[9]) : "r"(r[1]), "r"(r[3]));
    for (int k = 0; k < 10; ++k) out[10 * i + k] = r[k];
}
""",
    params=[Buf("x", F32), Buf("out", I32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("F2I", "F2I.TRUNC", "F2I.FLOOR", "F2I.CEIL", "F2I.S8", "F2IP.S8.F32", "I2IP.U8.S32.SAT"),
    oracle=lambda b, s, n: _f2i_model(b["x"]),
    seed=50,
    extra={"inputs": _f2i_inputs()},
    notes="float to integer in all four rounding modes, with ties, infinities, NaN, values out "
          "of range and subnormals (with and without ftz), to s32, u32 and saturated s8, and "
          "the packed conversions F2IP and I2IP",
))


spec(KernelSpec(
    name="memory_order",
    source=r"""
extern "C" __global__ void memory_order(int *flag, const int *x, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int a, c, d;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(a) : "l"(x + i));
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(c) : "l"(x + (i ^ 1)));
    asm volatile("fence.acq_rel.gpu;");
    asm volatile("prefetch.global.L1 [%0];" :: "l"(x + ((i + 64) % n)));
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(d) : "l"(x + ((i + 3) % n)));
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(flag + i), "r"(a ^ d));
    asm volatile("fence.sc.gpu;");
    out[i] = a * 3 + c - d;
}
""",
    params=[Buf("flag", I32, out=True), Buf("x", I32), Buf("out", I32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("LDG.STRONG.GPU", "LDG.STRONG.SYS", "CCTL.IVALL", "CCTL.E.PF1", "MEMBAR", "ERRBAR"),
    oracle=lambda b, s, n: {
        "out": (b["x"].astype(np.int64)[:n] * 3 + b["x"][np.arange(n) ^ 1]
                - b["x"][(np.arange(n) + 3) % n]).astype(np.int32),
        "flag": (b["x"][:n] ^ b["x"][(np.arange(n) + 3) % n]).astype(np.int32)},
    seed=51,
    notes="acquire, volatile and relaxed loads, a relaxed store, fences and an L1 prefetch: "
          "LDG/STG .STRONG.GPU/.SYS, CCTL.IVALL, CCTL.E.PF1, MEMBAR, ERRBAR",
))


def _nan_minmax_inputs():
    rng = np.random.default_rng(52)
    a = rng.uniform(-50, 50, 256).astype(np.float32)
    b = rng.uniform(-50, 50, 256).astype(np.float32)
    a[::7] = np.nan
    b[3::11] = np.nan
    a[5::13] = np.float32(3e-39)        # subnormal: flushed by the .ftz form
    return {"a": a, "b": b, "out": np.zeros(256 * 3, np.float32)}


def _nan_minmax_model(a, b):
    with np.errstate(invalid="ignore"):
        either = np.isnan(a) | np.isnan(b)
        mn = np.where(either, np.nan, np.fmin(a, b)).astype(np.float32)
        mx = np.where(either, np.nan, np.fmax(a, b)).astype(np.float32)
        fa = np.where(np.abs(a) < np.float32(1.17549435e-38), np.copysign(np.float32(0), a), a)
        mnf = np.where(either, np.nan, np.fmin(fa, b)).astype(np.float32)
    return {"out": np.stack([mn, mx, mnf], axis=1).reshape(-1)}


spec(KernelSpec(
    name="nan_minmax",
    source=r"""
extern "C" __global__ void nan_minmax(const float *a, const float *b, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i], y = b[i], r0, r1, r2;
    asm("min.NaN.f32 %0, %1, %2;" : "=f"(r0) : "f"(x), "f"(y));
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(r1) : "f"(x), "f"(y));
    asm("min.ftz.NaN.f32 %0, %1, %2;" : "=f"(r2) : "f"(x), "f"(y));
    out[3 * i] = r0; out[3 * i + 1] = r1; out[3 * i + 2] = r2;
}
""",
    params=[Buf("a", F32), Buf("b", F32), Buf("out", F32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("FMNMX.NAN", "FMNMX.FTZ.NAN"),
    oracle=lambda b, s, n: _nan_minmax_model(b["a"], b["b"]),
    seed=52,
    extra={"inputs": _nan_minmax_inputs()},
    notes="NaN-propagating min/max (TensorRT's int8 epilogues clamp with FMNMX.NAN)",
))


_HALF_PAIR = int(np.array([0.75, -1.5], dtype=np.float16).view(np.uint32)[0])


def _half_param_model(x):
    v = x.astype(np.float16).reshape(-1, 2).astype(np.float64)
    lo, hi = np.float16(0.75), np.float16(-1.5)
    prod = (v * float(hi)).astype(np.float16).astype(np.float64)      # __hmul2 rounds to f16
    out = (v * float(lo) + prod).astype(np.float16)                    # __hfma2 rounds once
    return {"out": out.reshape(-1)}


spec(KernelSpec(
    name="half_param_broadcast",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void half_param_broadcast(const __half2 *x, __half2 *out, unsigned hp, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 pair = *reinterpret_cast<__half2 *>(&hp), v = x[i];
    out[i] = __hfma2(v, __low2half2(pair), __hmul2(v, __high2half2(pair)));
}
""",
    params=[Buf("x", F16), Buf("out", F16, out=True), Scalar("hp", U32, _HALF_PAIR), Scalar("n", I32, 128)],
    n=128,
    exercises=("HFMA2", "HMUL2"),
    oracle=lambda b, s, n: _half_param_model(b["x"][:2 * n]),
    seed=53,
    extra={"elements_per_thread": 2},
    notes="a half2 kernel parameter broadcast lane by lane: c[0x0] [off].H0_H0 / .H1_H1 operands",
))


_MD_TABLE = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3], dtype=np.int64)
_MD_SCALE = np.array([0.5, 2.0, -1.0, 4.0], dtype=np.float32)


def _module_data_model(x, n):
    x = x[:n].astype(np.int64)
    i = np.arange(n)
    return {"out": (_MD_TABLE[x & 15] * 10 + _MD_TABLE[(x >> 4) & 15]).astype(np.int32),
            "f": (x.astype(np.float32) * _MD_SCALE[i & 3]).astype(np.float32)}


spec(KernelSpec(
    name="module_data",
    source=r"""
__device__ int table[16] = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3};
__device__ int zeros[4];
__constant__ float scale[4] = {0.5f, 2.0f, -1.0f, 4.0f};
extern "C" __global__ void module_data(const int *x, int *out, float *f, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = table[x[i] & 15] * 10 + table[(x[i] >> 4) & 15] + zeros[i & 3];
    f[i] = (float)x[i] * scale[i & 3];
}
""",
    params=[Buf("x", I32), Buf("out", I32, out=True), Buf("f", F32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("c[0x3]", "c[0x4]"),
    oracle=lambda b, s, n: _module_data_model(b["x"], n),
    seed=54,
    notes="__device__ variables (initialised and zeroed) reached through relocated addresses in "
          "constant bank 4, and a __constant__ array in bank 3 read with a register index",
))


def _dp_model(a, b, signed_a, signed_b, acc):
    bytes_a = a.view(np.uint8).reshape(-1, 4).astype(np.int64)
    bytes_b = b.view(np.uint8).reshape(-1, 4).astype(np.int64)
    if signed_a:
        bytes_a = np.where(bytes_a > 127, bytes_a - 256, bytes_a)
    if signed_b:
        bytes_b = np.where(bytes_b > 127, bytes_b - 256, bytes_b)
    return ((bytes_a * bytes_b).sum(axis=1) + acc) & 0xFFFFFFFF


def _dp2_model(a, b, hi, acc):
    halves = a.view(np.uint16).reshape(-1, 2).astype(np.int64)
    halves = np.where(halves > 32767, halves - 65536, halves)
    bytes_b = b.view(np.uint8).reshape(-1, 4).astype(np.int64)
    bytes_b = np.where(bytes_b > 127, bytes_b - 256, bytes_b)
    j = 2 if hi else 0
    return (halves[:, 0] * bytes_b[:, j] + halves[:, 1] * bytes_b[:, j + 1] + acc) & 0xFFFFFFFF


def _dot_products_model(x, y):
    n = len(x)
    i = np.arange(n, dtype=np.int64)
    out = np.zeros(4 * n, dtype=np.int64)
    out[0::4] = _dp_model(x, y, True, True, i)
    out[1::4] = _dp_model(x, y, False, False, i)
    out[2::4] = _dp2_model(x, y, False, 7)
    out[3::4] = _dp2_model(x, y, True, -7)
    return {"out": out.astype(np.uint32).view(np.int32)}


spec(KernelSpec(
    name="dot_products",
    source=r"""
extern "C" __global__ void dot_products(const int *x, const int *y, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[4 * i] = __dp4a(x[i], y[i], i);
    out[4 * i + 1] = (int)__dp4a((unsigned)x[i], (unsigned)y[i], (unsigned)i);
    out[4 * i + 2] = __dp2a_lo(x[i], y[i], 7);
    out[4 * i + 3] = __dp2a_hi(x[i], y[i], -7);
}
""",
    params=[Buf("x", I32), Buf("y", I32), Buf("out", I32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("IDP",),
    oracle=lambda b, s, n: _dot_products_model(b["x"], b["y"]),
    seed=36,
    extra={"elements_per_thread": 4,
           "inputs": {"x": np.random.default_rng(36).integers(-2**31, 2**31 - 1, 256, dtype=np.int64).astype(np.int32),
                      "y": np.random.default_rng(37).integers(-2**31, 2**31 - 1, 256, dtype=np.int64).astype(np.int32)}},
    notes="IDP.4A and IDP.2A with signed and unsigned operands: PTX dp4a and dp2a",
))


def _byte_convert_model(v):
    u = v.astype(np.int64) & 0xFFFFFFFF
    sb = lambda k: (((u >> (8 * k)) & 255) ^ 128) - 128  # noqa: E731
    out = np.zeros((len(v), 6), dtype=np.float32)
    out[:, 0] = sb(0)
    out[:, 1] = sb(1)
    out[:, 2] = sb(2)
    out[:, 3] = (u >> 24) & 255
    out[:, 4] = ((((u >> 16) & 0xFFFF) ^ 0x8000) - 0x8000)
    out[:, 5] = u & 0xFFFF
    return {"out": out.reshape(-1)}


spec(KernelSpec(
    name="byte_convert",
    source=r"""
extern "C" __global__ void byte_convert(const int *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int v = x[i];
    out[6 * i] = (float)(signed char)v;
    out[6 * i + 1] = (float)(signed char)(v >> 8);
    out[6 * i + 2] = (float)(signed char)(v >> 16);
    out[6 * i + 3] = (float)(unsigned char)(v >> 24);
    out[6 * i + 4] = (float)(short)(v >> 16);
    out[6 * i + 5] = (float)(unsigned short)v;
}
""",
    params=[Buf("x", I32), Buf("out", F32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("I2F",),
    oracle=lambda b, s, n: _byte_convert_model(b["x"]),
    seed=38,
    extra={"elements_per_thread": 6,
           "inputs": {"x": np.random.default_rng(38).integers(-2**31, 2**31 - 1, 256, dtype=np.int64).astype(np.int32)}},
    notes="I2F.S8/U8/S16/U16 with byte and half selectors",
))


spec(KernelSpec(
    name="half2_convert",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void half2_convert(const __half2 *x, const float *f, float *out,
                                         __half2 *ho, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 v = __half22float2(x[i]);
    out[i] = v.x + v.y;
    ho[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
}
""",
    params=[Buf("x", F16), Buf("f", F32), Buf("out", F32, out=True), Buf("ho", F16, out=True),
            Scalar("n", I32, 128)],
    n=128,
    exercises=("HADD2.F32", "F2FP.PACK_AB"),
    oracle=lambda b, s, n: _half2_convert_model(b["x"], b["f"]),
    seed=11,
    extra={"elements_per_thread": 2},
))


def _half2_convert_model(x, f):
    a = _h2(x)
    lo = a[:, 0].astype(np.float32)
    hi = a[:, 1].astype(np.float32)
    packed = np.stack([f.astype(np.float32)[0::2].astype(np.float16),
                       f.astype(np.float32)[1::2].astype(np.float16)], axis=1)
    return {"out": (lo + hi).astype(np.float32), "ho": packed.reshape(-1)}


spec(KernelSpec(
    name="half2_compare",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void half2_compare(const __half2 *x, const __half2 *y, __half2 *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 a = x[i], b = y[i];
    __half2 g = __hgt2(a, b);
    __half2 m = __hmax2(a, b);
    out[i] = __hadd2(g, m);
}
""",
    params=[Buf("x", F16), Buf("y", F16), Buf("out", F16, out=True), Scalar("n", I32, 128)],
    n=128,
    exercises=("HSET2.BF", "HMNMX2", "HADD2"),
    oracle=lambda b, s, n: {"out": _half2_compare_model(b["x"], b["y"]).reshape(-1)},
    seed=12,
    extra={"elements_per_thread": 2},
))


def _half2_compare_model(x, y):
    a, bb = _h2(x), _h2(y)
    g = np.where(a > bb, np.float16(1.0), np.float16(0.0)).astype(np.float16)
    m = np.maximum(a, bb).astype(np.float16)
    return (g.astype(np.float64) + m.astype(np.float64)).astype(np.float16)


def _warp_xor_model(x: np.ndarray, n: int) -> np.ndarray:
    """A butterfly xor-reduction leaves every lane of a 32-wide warp holding the warp's sum.
    Reduction order matters in floating point, so the model repeats the same butterfly."""
    v = x.astype(np.float32).copy()
    for d in (16, 8, 4, 2, 1):
        nxt = np.empty_like(v)
        for i in range(len(v)):
            lane = i % 32
            partner = (i - lane) + (lane ^ d)
            nxt[i] = np.float32(v[i] + v[partner])
        v = nxt
    return v.astype(np.float32)


# -- 14..16. shared memory, warp vote, variable shifts --------------------------------------

spec(KernelSpec(
    name="shared_tile",
    source=r"""
extern "C" __global__ void shared_tile(const float *x, float *out, int n) {
    __shared__ float tile[64];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = threadIdx.x;
    tile[t] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    float acc = tile[t] + tile[(t + 1) & 63] + tile[(t + 7) & 63];
    __syncthreads();
    if (i < n) out[i] = acc;
}
""",
    params=[Buf("x", F32), Buf("out", F32, out=True), Scalar("n", I32, 128)],
    n=128,
    block=64,
    exercises=("STS", "LDS", "BAR.SYNC", "LOP3", "LEA"),
    oracle=lambda b, s, n: {"out": _shared_tile_model(b["x"], n, 64)},
    seed=13,
    extra={"warp": True},
))


def _shared_tile_model(x, n, block):
    v = x.astype(np.float32)
    out = np.zeros(n, dtype=np.float32)
    for base in range(0, n, block):
        tile = v[base:base + block].astype(np.float32)
        for t in range(block):
            out[base + t] = np.float32(np.float32(tile[t] + tile[(t + 1) & 63])
                                       + tile[(t + 7) & 63])
    return out


spec(KernelSpec(
    name="warp_vote",
    source=r"""
extern "C" __global__ void warp_vote(const float *x, unsigned *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned ballot = __ballot_sync(0xffffffff, x[i] > 0.0f);
    out[i] = ballot;
}
""",
    params=[Buf("x", F32), Buf("out", U32, out=True), Scalar("n", I32, 128)],
    n=128,
    exercises=("VOTE.ANY", "FSETP"),
    oracle=lambda b, s, n: {"out": _vote_model(b["x"], n)},
    seed=14,
    extra={"warp": True},
))


def _vote_model(x, n):
    v = x.astype(np.float32)
    out = np.zeros(n, dtype=np.uint32)
    for base in range(0, n, 32):
        mask = 0
        for lane in range(32):
            if v[base + lane] > 0:
                mask |= 1 << lane
        out[base:base + 32] = np.uint32(mask)
    return out


spec(KernelSpec(
    name="var_shift",
    source=r"""
extern "C" __global__ void var_shift(const unsigned *x, const unsigned *s, unsigned *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned v = x[i], k = s[i] & 31u;
    out[i] = (v >> k) | (v << (31u - k));
}
""",
    params=[Buf("x", U32), Buf("s", U32), Buf("out", U32, out=True), Scalar("n", I32, 256)],
    exercises=("SHF.R.W", "SHF.L.W", "LOP3"),
    oracle=lambda b, s, n: {"out": _var_shift_model(b["x"], b["s"])},
    seed=15,
))


def _var_shift_model(x, s):
    v = x.astype(np.uint64)
    k = (s.astype(np.uint64) & 31)
    right = (v >> k) & 0xFFFFFFFF
    left = (v << (31 - k)) & 0xFFFFFFFF
    return (right | left).astype(np.uint32)


# -- 17. double precision -------------------------------------------------------------------
# Inputs and outputs stay f32 so the harness buffers are uniform; the arithmetic is f64.

spec(KernelSpec(
    name="double_arith",
    source=r"""
extern "C" __global__ void double_arith(const float *x, const float *y, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double a = (double)x[i], b = (double)y[i];
    double r = a + b;
    r = r * a;
    r = fma(a, b, r);
    r = r - 1.0;
    r = r * 0.5;
    out[i] = (float)r;
}
""",
    params=[Buf("x", F32), Buf("y", F32), Buf("out", F32, out=True), Scalar("n", I32, 128)],
    n=128,
    exercises=("DADD", "DMUL", "DFMA", "F2F.F64.F32", "F2F.F32.F64"),
    oracle=lambda b, s, n: {"out": _double_model(b["x"], b["y"])},
    seed=16,
))


def _double_model(x, y):
    from .exactmath import fma
    a = x.astype(np.float64)
    bb = y.astype(np.float64)
    r = a + bb
    r = r * a
    r = np.array([fma(ai, bi, ri) for ai, bi, ri in zip(a, bb, r)], dtype=np.float64)
    r = r - 1.0
    r = r * 0.5
    return r.astype(np.float32)


# -- 18..19. atomics --------------------------------------------------------------------------

spec(KernelSpec(
    name="atomic_float_add",
    source=r"""
extern "C" __global__ void atomic_float_add(const float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    atomicAdd(&out[i & 7], x[i]);
}
""",
    params=[Buf("x", F32), Buf("out", F32, out=True), Scalar("n", I32, 64)],
    n=64,
    exercises=("RED.E.ADD.F32",),
    oracle=lambda b, s, n: {"out": _atomic_float_model(b["x"], n)},
    seed=17,
    notes="accumulation order is thread order, which the interpreter and the model share",
))


def _atomic_float_model(x, n):
    out = np.zeros(len(x), dtype=np.float32)
    for i in range(n):
        out[i & 7] = np.float32(out[i & 7] + x[i])
    return out


spec(KernelSpec(
    name="atomic_int_ops",
    source=r"""
extern "C" __global__ void atomic_int_ops(const int *x, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    atomicAdd(&out[0], 1);
    atomicMax(&out[1], x[i]);
    atomicMin(&out[2], x[i]);
    atomicOr(&out[3], x[i]);
    atomicAnd(&out[4], x[i]);
    atomicXor(&out[5], x[i]);
}
""",
    params=[Buf("x", I32), Buf("out", I32, out=True), Scalar("n", I32, 64)],
    n=64,
    exercises=("RED.E.ADD", "RED.E.MAX", "RED.E.MIN", "RED.E.OR", "RED.E.AND", "RED.E.XOR",
               "REDUX", "VOTE"),
    oracle=lambda b, s, n: {"out": _atomic_int_model(b["x"], n, len(b["x"]))},
    seed=18,
    extra={"warp": True},
))


def _atomic_int_model(x, n, size):
    out = np.zeros(size, dtype=np.int32)
    v = x.astype(np.int64)
    out[0] = n
    out[1] = max(0, int(v[:n].max()))
    out[2] = min(0, int(v[:n].min()))
    acc_or, acc_and, acc_xor = 0, 0, 0
    for i in range(n):
        acc_or |= int(x[i]) & 0xFFFFFFFF
        acc_xor ^= int(x[i]) & 0xFFFFFFFF
    out[3] = np.int32(np.uint32(acc_or))
    out[4] = np.int32(0)       # anding into an initial 0 stays 0
    out[5] = np.int32(np.uint32(acc_xor))
    return out


# -- 20. bit intrinsics: PRMT, FLO, BREV, POPC ----------------------------------------------
# The coverage matrix showed PRMT, FLO and BREV had handlers that no kernel reached. These are
# the intrinsics that force them: __byte_perm is PRMT, __ffs/__clz are FLO, __brev is BREV.

spec(KernelSpec(
    name="bit_intrinsics",
    source=r"""
extern "C" __global__ void bit_intrinsics(const unsigned *x, const unsigned *y,
                                          unsigned *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned a = x[i], b = y[i];
    unsigned r = __byte_perm(a, b, 0x4321u);      // PRMT
    r ^= __brev(a);                               // BREV
    r += (unsigned)__ffs((int)a);                 // FLO, from the low end
    r += (unsigned)__clz((int)b);                 // FLO, from the high end
    r ^= (unsigned)__popc(a ^ b);                 // POPC
    r += (unsigned)__popcll(((unsigned long long)a << 32) | b);
    out[i] = r;
}
""",
    params=[Buf("x", U32), Buf("y", U32), Buf("out", U32, out=True), Scalar("n", I32, 256)],
    exercises=("PRMT", "BREV", "FLO", "POPC"),
    oracle=lambda b, s, n: {"out": _bit_intrinsics_model(b["x"], b["y"])},
    seed=20,
))


def _bit_intrinsics_model(x, y):
    a = x.astype(np.uint64)
    b = y.astype(np.uint64)
    out = np.zeros(len(x), dtype=np.uint64)
    for i in range(len(x)):
        av, bv = int(a[i]), int(b[i])
        # __byte_perm(a, b, 0x4321): each nibble of the selector picks a byte of the 8-byte
        # value {b, a}, byte 0 being the least significant byte of a.
        src = av | (bv << 32)
        r = 0
        for pos, nib in enumerate([1, 2, 3, 4]):
            r |= ((src >> (8 * nib)) & 0xFF) << (8 * pos)
        r ^= int(f"{av:032b}"[::-1], 2)                       # __brev
        low = (av & -av).bit_length() if av else 0            # __ffs: 1-based, 0 for zero
        r = (r + low) & 0xFFFFFFFF
        r = (r + (32 - av.bit_length() if False else (32 - bv.bit_length()))) & 0xFFFFFFFF
        r ^= bin(av ^ bv).count("1")                          # __popc
        r = (r + bin((av << 32) | bv).count("1")) & 0xFFFFFFFF
        out[i] = r & 0xFFFFFFFF
    return out.astype(np.uint32)


# -- 21. atomics whose returned old value is used -------------------------------------------
# The existing atomic kernels discard the result, so ptxas emits RED (a reduction) and the
# ATOM/ATOMG/ATOMS handlers were never reached. Using the old value forces a real atomic.

spec(KernelSpec(
    name="atomic_return",
    source=r"""
extern "C" __global__ void atomic_return(const int *x, int *acc, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __shared__ int tile[64];
    if (threadIdx.x < 64) tile[threadIdx.x] = 0;
    __syncthreads();
    int old_s = atomicAdd(&tile[threadIdx.x & 63], x[i]);   // ATOMS, result used
    __syncthreads();
    int old_g = atomicAdd(&acc[0], 1);                      // ATOMG, result used
    int ex = atomicExch(&acc[1], x[i]);                     // ATOMG.EXCH
    out[i] = old_s + (old_g >= 0 ? 1 : 0) + (ex == ex ? 0 : 1) + tile[threadIdx.x & 63];
}
""",
    params=[Buf("x", I32), Buf("acc", I32, out=True), Buf("out", I32, out=True),
            Scalar("n", I32, 64)],
    n=64,
    exercises=("ATOMS", "ATOMG", "ATOM"),
    seed=21,
    extra={"warp": True},
))


# -- 22. generic pointers: LD and ST --------------------------------------------------------
# Every kernel so far addresses global or shared memory through a pointer whose space ptxas can
# prove, so it emits LDG/STG or LDS/STS and generic LD/ST were never reached. A pointer chosen
# at run time between shared and global cannot be resolved statically.

spec(KernelSpec(
    name="generic_pointer",
    source=r"""
extern "C" __global__ void generic_pointer(const int *x, int *scratch, int *out,
                                           int n, int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __shared__ int tile[64];
    tile[threadIdx.x & 63] = x[i] + 1;
    // `mode` is a kernel argument, so the space of `p` cannot be resolved until run time and
    // this has to go through generic LD/ST -- but the choice is the same in every thread, so
    // it introduces no divergence. Each thread touches only its own slot, so no thread
    // cooperation is needed either and the kernel is checked thread at a time.
    int *p = mode ? &tile[threadIdx.x & 63] : &scratch[i];
    *p = *p + x[i];
    __threadfence_block();
    out[i] = *p;
}
""",
    params=[Buf("x", I32), Buf("scratch", I32, out=True), Buf("out", I32, out=True),
            Scalar("n", I32, 64), Scalar("mode", I32, 1)],
    n=64,
    exercises=("LD", "ST", "MEMBAR"),
    oracle=lambda b, s, n: {"out": (b["x"] + 1 + b["x"]).astype(np.int32)},
    seed=22,
))


# -- 23. warp synchronisation and the clock -------------------------------------------------
# WARPSYNC comes from __syncwarp, CS2R from clock64. The clock is masked out of the result so
# the kernel stays deterministic: only whether it is monotonic within the thread is checked.

spec(KernelSpec(
    name="warp_sync_clock",
    source=r"""
extern "C" __global__ void warp_sync_clock(const int *x, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long long t0 = clock64();                 // CS2R
    int v = x[i];
    __syncwarp();                             // WARPSYNC
    v += __shfl_sync(0xffffffffu, v, (threadIdx.x + 1) & 31);
    __syncwarp(0xffffffffu);
    long long t1 = clock64();
    out[i] = v + (t1 >= t0 ? 0 : 1);          // the clock must not go backwards
}
""",
    params=[Buf("x", I32), Buf("out", I32, out=True), Scalar("n", I32, 256)],
    exercises=("WARPSYNC", "CS2R", "SHFL", "ISETP.EX"),
    oracle=lambda b, s, n: {"out": _warp_sync_model(b["x"], n)},
    seed=23,
    extra={"warp": True},
))


def _warp_sync_model(x, n):
    v = x.astype(np.int64)
    out = np.zeros(n, dtype=np.int64)
    for base in range(0, n, 32):
        lanes = v[base:base + 32]
        for lane in range(32):
            out[base + lane] = lanes[lane] + lanes[(lane + 1) & 31]
    return (out & 0xFFFFFFFF).astype(np.int32)


# -- 24. half2 comparisons that produce predicates ------------------------------------------
# half2_compare produces a value; HSETP2 needs the predicate form, which the __hbeq2-family
# intrinsics give.

spec(KernelSpec(
    name="half2_predicate",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void half2_predicate(const __half2 *x, const __half2 *y,
                                           __half2 *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __half2 a = x[i], b = y[i];
    __half2 r = __hbeq2(a, b) ? __hadd2(a, b) : __hsub2(a, b);
    if (__hbgt2(a, b)) r = __hmul2(r, a);
    if (__hble2(a, b)) r = __hadd2(r, b);
    out[i] = r;
}
""",
    params=[Buf("x", F16), Buf("y", F16), Buf("out", F16, out=True), Scalar("n", I32, 128)],
    exercises=("HSETP2", "HADD2", "HMUL2"),
    seed=24,
    extra={"elements_per_thread": 2},
))


# -- 25. the uniform datapath ---------------------------------------------------------------
# ptxas routes a value through the uniform register file when it can prove the value is the
# same in every thread of a warp. The coverage matrix showed twelve U* opcodes whose handlers
# had never run for that reason: every earlier kernel's arithmetic depends on threadIdx. Here
# the heavy arithmetic depends only on blockIdx and kernel arguments, which are warp-uniform,
# and only the final store is indexed per thread.

spec(KernelSpec(
    name="uniform_datapath",
    source=r"""
extern "C" __global__ void uniform_datapath(const unsigned *x, unsigned *out,
                                            int n, unsigned k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Everything in `u` is identical across the warp, so ptxas may keep it in uniform
    // registers: UIMAD, ULOP3, USHF, USEL, UISETP, UPOPC, UPRMT, UBREV and friends.
    unsigned bid = blockIdx.x;
    unsigned u = bid * 2654435761u + k;
    u ^= u >> 13;
    u = u * 1274126177u;
    u = (u > k) ? (u | 0x55u) : (u & ~0x55u);
    u += (unsigned)__popc(u);
    u ^= __brev(u);
    u = __byte_perm(u, k, 0x4321u);
    u = (u << 7) | (u >> 25);
    out[i] = u + x[i];
}
""",
    params=[Buf("x", U32), Buf("out", U32, out=True), Scalar("n", I32, 256),
            Scalar("k", U32, 0x9E3779B9)],
    block=64,
    exercises=("UIMAD", "ULOP3", "USHF", "USEL", "UPOPC", "UPRMT", "UBREV"),
    oracle=lambda b, s, n: {"out": _uniform_model(b["x"], n, int(s["k"]))},
    seed=25,
))


def _uniform_model(x, n, k):
    M = 0xFFFFFFFF
    out = np.zeros(n, dtype=np.uint64)
    block = 64                                 # must match the spec's block size
    for i in range(n):
        bid = i // block
        u = (bid * 2654435761 + k) & M
        u ^= u >> 13
        u = (u * 1274126177) & M
        u = (u | 0x55) & M if u > k else (u & (~0x55 & M))
        u = (u + bin(u).count("1")) & M
        u ^= int(format(u, "032b")[::-1], 2)
        src = u | (k << 32)                    # __byte_perm(u, k, 0x4321)
        r = 0
        for pos, nib in enumerate([1, 2, 3, 4]):
            r |= ((src >> (8 * nib)) & 0xFF) << (8 * pos)
        u = r & M
        u = ((u << 7) | (u >> 25)) & M
        out[i] = (u + int(x[i])) & M
    return out.astype(np.uint32)


# -- 26. an atomic through a generic pointer ------------------------------------------------
# ATOM (as opposed to ATOMG or ATOMS) is the generic-space form, which needs an atomic on a
# pointer whose space is not known until run time.

spec(KernelSpec(
    name="atomic_generic",
    source=r"""
extern "C" __global__ void atomic_generic(const int *x, int *scratch, int *out,
                                          int n, int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __shared__ int tile[64];
    tile[threadIdx.x & 63] = 0;
    scratch[i] = 0;
    // `mode` is an argument, so the space of `p` is unknown: a generic atomic.
    int *p = mode ? &tile[threadIdx.x & 63] : &scratch[i];
    int old = atomicAdd(p, x[i]);
    int seen = atomicOr(p, 0);
    out[i] = old + seen;
}
""",
    params=[Buf("x", I32), Buf("scratch", I32, out=True), Buf("out", I32, out=True),
            Scalar("n", I32, 64), Scalar("mode", I32, 1)],
    n=64,
    exercises=("ATOM",),
    oracle=lambda b, s, n: {"out": b["x"].astype(np.int32)},
    seed=26,
))


# -- 27. local memory ------------------------------------------------------------------------
# A per-thread array with a dynamic index cannot live in registers, so ptxas puts it in the
# local window and reaches it with LDL and STL relative to R1, the stack pointer. The frame's
# size comes from the cubin's EIATTR_FRAME_SIZE, which is what NVIDIA's own PTX declares as
# __local_depot. ptxas stores the whole array with the wide STL.128 form.

spec(KernelSpec(
    name="local_array",
    source=r"""
extern "C" __global__ void local_array(const int *x, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int buf[16];
    for (int j = 0; j < 16; ++j) buf[j] = x[i] + j * 3;
    int s = 0;
    // The index depends on the data, so the compiler cannot turn these into register reads.
    // Masking with 15 keeps it in range for every input, including negative ones: an
    // out-of-range local access would be undefined behaviour, not a test.
    for (int j = 0; j < 16; ++j) s += buf[((unsigned)(x[i] >> j) + (unsigned)j) & 15u] ^ j;
    out[i] = s;
}
""",
    params=[Buf("x", I32), Buf("out", I32, out=True), Scalar("n", I32, 256)],
    exercises=("LDL", "STL"),
    oracle=lambda b, s, n: {"out": _local_array_model(b["x"])},
    seed=27,
))


def _local_array_model(x):
    M = 0xFFFFFFFF

    def as_s32(u: int) -> int:
        """Reinterpret the low 32 bits as a signed int, the way the hardware does."""
        u &= M
        return u - (1 << 32) if u >= (1 << 31) else u

    out = np.zeros(len(x), dtype=np.int64)
    for i in range(len(x)):
        v = int(x[i])
        buf = [as_s32(v + j * 3) for j in range(16)]
        s = 0
        for j in range(16):
            # C's >> on a negative int is an arithmetic shift on this hardware; the cast to
            # unsigned then reinterprets the bits, and & 15 keeps the index in range.
            idx = (((v >> j) & M) + j) & 15
            s = as_s32(s + as_s32(buf[idx] ^ j))
        out[i] = s
    return out.astype(np.int32)


# -- wmma: ptxas's sm_86 lowering against this project's PTX rewrite ------------------------
# NVIDIA's Upscale kernels use f16 `wmma` PTX, which ZLUDA does not parse; ptx_rewrite.py lowers
# it to mma.m16n8k16 and per-lane accesses in the fragment layout ptxas uses for sm_86. These
# kernels put every f16 form through ptxas (whose SASS the translator lifts) and through the
# rewrite (validate.py rewrites the reference PTX before interpreting it), and compare.

_WMMA_SHAPES = {"m16n16k16": (16, 16, 16), "m32n8k16": (32, 8, 16), "m8n32k16": (8, 32, 16)}
_WMMA_MMA_FORMS = [  # shape, layouts, D type, C type
    ("m16n16k16", "row.col", "f16", "f16"), ("m16n16k16", "col.row", "f16", "f16"),
    ("m16n16k16", "row.row", "f32", "f32"), ("m16n16k16", "row.col", "f32", "f16"),
    ("m16n16k16", "col.col", "f16", "f32"), ("m32n8k16", "row.col", "f16", "f16"),
    ("m32n8k16", "col.col", "f32", "f32"), ("m32n8k16", "row.col", "f16", "f32"),
    ("m8n32k16", "row.col", "f16", "f16"), ("m8n32k16", "row.col", "f32", "f16"),
    ("m8n32k16", "col.row", "f32", "f32"),
]


def _wmma_asm(text: str, outs: list[str], ins: list[str]) -> str:
    return (f'    asm volatile("{text}"\n        : {", ".join(outs) if outs else ""}'
            f'\n        : {", ".join(ins)} : "memory");\n')


def _wmma_mma_source() -> str:
    body = []
    for k, (shape, lay, dt, ct) in enumerate(_WMMA_MMA_FORMS):
        nd, nc = (8 if dt == "f32" else 4), (8 if ct == "f32" else 4)
        n = 0
        dregs = ",".join(f"%{n + i}" for i in range(nd)); n += nd
        aregs = ",".join(f"%{n + i}" for i in range(8)); n += 8
        bregs = ",".join(f"%{n + i}" for i in range(8)); n += 8
        cregs = ",".join(f"%{n + i}" for i in range(nc))
        dcon = "f" if dt == "f32" else "r"
        outs = [f'"={dcon}"(D{k}[{i}])' for i in range(nd)]
        ins = [f'"r"(A[{i}])' for i in range(8)] + [f'"r"(B[{i}])' for i in range(8)]
        ins += [f'"f"(F[{i}])' if ct == "f32" else f'"r"(H[{i}])' for i in range(nc)]
        decl = f"float D{k}[8];" if dt == "f32" else f"unsigned D{k}[8];"
        body.append(f"    {decl}\n" + _wmma_asm(
            f"wmma.mma.sync.aligned.{lay}.{shape}.{dt}.{ct} {{{dregs}}}, {{{aregs}}}, "
            f"{{{bregs}}}, {{{cregs}}};", outs, ins))
        store = f"__float_as_uint(D{k}[i])" if dt == "f32" else f"D{k}[i]"
        body.append(f"    for (int i = 0; i < {nd}; ++i) d[({k} * 32 + t) * 8 + i] = {store};\n")
    return ("""
extern "C" __global__ void wmma_products(const unsigned *a, const unsigned *b, const unsigned *c16,
        const float *c32, unsigned *d, int n) {
    int t = threadIdx.x;
    unsigned A[8], B[8], H[4];
    float F[8];
    for (int i = 0; i < 8; ++i) { A[i] = a[t * 8 + i]; B[i] = b[t * 8 + i]; F[i] = c32[t * 8 + i]; }
    for (int i = 0; i < 4; ++i) H[i] = c16[t * 4 + i];
""" + "".join(body) + "}\n")


def _wmma_mma_inputs():
    rng = np.random.default_rng(60)
    halves = lambda n, lo, hi: rng.integers(lo, hi, n).astype(np.float16).view(np.uint32)  # noqa: E731
    k = len(_WMMA_MMA_FORMS)
    return {"a": halves(32 * 8 * 2, -4, 5), "b": halves(32 * 8 * 2, -4, 5),
            "c16": halves(32 * 4 * 2, -16, 17), "c32": rng.integers(-16, 17, 32 * 8).astype(np.float32),
            "d": np.zeros(k * 32 * 8, np.uint32)}


spec(KernelSpec(
    name="wmma_products",
    source=_wmma_mma_source(),
    params=[Buf("a", U32), Buf("b", U32), Buf("c16", U32), Buf("c32", F32), Buf("d", U32, out=True),
            Scalar("n", I32, 32)],
    n=32,
    block=32,
    exercises=("HMMA.16816.F16", "HMMA.16816.F32", "HADD2.F32", "F2FP.PACK_AB"),
    seed=60,
    extra={"warp": True, "inputs": _wmma_mma_inputs()},
    notes="every f16 wmma.mma shape and accumulator combination on fragments given register by "
          "register: the rewrite's register routing against ptxas's",
))


# loads: (which, layout, shape, type, space, stride or None, address offset in bytes)
def _wmma_memory_forms():
    loads, stores = [], []
    for shape, (m, n, k) in _WMMA_SHAPES.items():
        for lay in ("row", "col"):
            for which, rows, cols in (("a", m, k), ("b", k, n)):
                ld = (cols if lay == "row" else rows) + 8
                loads.append((which, lay, shape, "f16", "shared", ld, 0))
            for ty, pad in (("f16", 8), ("f32", 4)):
                ld = (n if lay == "row" else m) + pad
                loads.append(("c", lay, shape, ty, "shared", ld, 0))
                stores.append((lay, shape, ty, "shared", ld, 0))
    loads += [("a", "row", "m16n16k16", "f16", "global", 24, 64), ("b", "col", "m32n8k16", "f16", "", 40, 0),
              ("c", "row", "m8n32k16", "f32", "global", None, 0), ("a", "col", "m8n32k16", "f16", "shared", None, 32),
              ("c", "col", "m16n16k16", "f16", "shared", None, 0)]
    stores += [("row", "m16n16k16", "f16", "global", 24, 64), ("col", "m8n32k16", "f32", "", None, 0),
               ("row", "m32n8k16", "f16", "shared", None, 32)]
    return loads, stores


_WMMA_REGION = 4096        # bytes of the matrix the loads read
_WMMA_STORE = 2048         # bytes per store form


def _wmma_memory_source() -> str:
    loads, stores = _wmma_memory_forms()
    body = []
    for k, (which, lay, shape, ty, space, ld, off) in enumerate(loads):
        nr = 4 if (which == "c" and ty == "f16") else 8
        con = "f" if ty == "f32" else "r"
        regs = ",".join(f"%{i}" for i in range(nr))
        ss = f".{space}" if space else ""
        addr = f"%{nr}"
        stride = f", {ld}" if ld is not None else ""
        if space == "shared":
            ain = '"r"(sbase)'
        else:
            ain = '"l"(m)'
        mem = f"[{addr}+{off}]" if off else f"[{addr}]"
        decl = f"float L{k}[8];" if ty == "f32" else f"unsigned L{k}[8];"
        outs = [f'"={con}"(L{k}[{i}])' for i in range(nr)]
        body.append(f"    {decl}\n" + _wmma_asm(
            f"wmma.load.{which}.sync.aligned.{lay}.{shape}{ss}.{ty} {{{regs}}}, {mem}{stride};", outs, [ain]))
        val = f"__float_as_uint(L{k}[i])" if ty == "f32" else f"L{k}[i]"
        body.append(f"    for (int i = 0; i < {nr}; ++i) lo[({k} * 32 + t) * 8 + i] = {val};\n")
    for k, (lay, shape, ty, space, ld, off) in enumerate(stores):
        nr = 8 if ty == "f32" else 4
        con = "f" if ty == "f32" else "r"
        ss = f".{space}" if space else ""
        regs = ",".join(f"%{i + 1}" for i in range(nr))
        stride = f", {ld}" if ld is not None else ""
        mem = f"[%0+{off}]" if off else "[%0]"
        src = (f"__uint_as_float(fr[t * 8 + {{i}}])" if ty == "f32" else "fr[t * 8 + {i}]")
        if space == "shared":
            ain = f'"r"(sstore + {k} * {_WMMA_STORE})'
        else:
            ain = f'"l"((char *)gs + {k} * {_WMMA_STORE})'
        ins = [ain] + [f'"{con}"({src.format(i=i)})' for i in range(nr)]
        body.append(_wmma_asm(f"wmma.store.d.sync.aligned.{lay}.{shape}{ss}.{ty} {mem}, {{{regs}}}{stride};",
                              [], ins))
    nst = len(stores)
    return f"""
extern "C" __global__ void wmma_memory(const unsigned *m, const unsigned *fr, unsigned *lo,
        unsigned *gs, unsigned *so, int n) {{
    __shared__ __align__(128) unsigned sm[{_WMMA_REGION // 4}];
    __shared__ __align__(128) unsigned st[{nst} * {_WMMA_STORE // 4}];
    int t = threadIdx.x;
    for (int i = t; i < {_WMMA_REGION // 4}; i += 32) sm[i] = m[i];
    for (int i = t; i < {nst} * {_WMMA_STORE // 4}; i += 32) st[i] = ~m[i % {_WMMA_STORE // 4}];
    __syncthreads();
    unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
    unsigned sstore = (unsigned)__cvta_generic_to_shared(st);
""" + "".join(body) + f"""    __syncthreads();
    for (int i = t; i < {nst} * {_WMMA_STORE // 4}; i += 32) so[i] = st[i];
}}
"""


def _wmma_memory_inputs():
    rng = np.random.default_rng(61)
    loads, stores = _wmma_memory_forms()
    words = _WMMA_STORE // 4
    # any bit pattern: loads and stores only move bits
    m = rng.integers(0, 2 ** 32, _WMMA_REGION // 4, dtype=np.uint32)
    gs = np.tile(~m[:words], len(stores)).astype(np.uint32)
    return {"m": m, "fr": rng.integers(0, 2 ** 32, 32 * 8, dtype=np.uint32),
            "lo": np.zeros(len(loads) * 32 * 8, np.uint32), "gs": gs,
            "so": np.zeros(len(stores) * words, np.uint32)}


spec(KernelSpec(
    name="wmma_memory",
    source=_wmma_memory_source(),
    params=[Buf("m", U32), Buf("fr", U32), Buf("lo", U32, out=True), Buf("gs", U32, out=True),
            Buf("so", U32, out=True), Scalar("n", I32, 32)],
    n=32,
    block=32,
    exercises=("LDSM.16.M88.4", "LDSM.16.MT88.4", "LDSM.16.M88.2", "MOVM.16.MT88", "LDS", "STS"),
    seed=61,
    extra={"warp": True, "inputs": _wmma_memory_inputs()},
    notes="every f16 wmma.load (a, b, c) and wmma.store.d form, both layouts, three shapes, f16 and "
          "f32 accumulators, shared, global and generic addresses, with and without a stride",
))


_WMMA_MATMUL = [  # shape, A layout, B layout, C/D layout, accumulator
    ("m16n16k16", "row", "col", "row", "f32"), ("m16n16k16", "col", "row", "col", "f16"),
    ("m32n8k16", "row", "row", "row", "f16"), ("m32n8k16", "col", "col", "col", "f32"),
    ("m8n32k16", "row", "col", "col", "f16"), ("m8n32k16", "col", "row", "row", "f32"),
]


def _wmma_matmul_source() -> str:
    body = []
    for k, (shape, la, lb, lc, acc) in enumerate(_WMMA_MATMUL):
        m, n, kk = _WMMA_SHAPES[shape]
        at = "wmma::row_major" if la == "row" else "wmma::col_major"
        bt = "wmma::row_major" if lb == "row" else "wmma::col_major"
        ct = "wmma::mem_row_major" if lc == "row" else "wmma::mem_col_major"
        cty = "float" if acc == "f32" else "__half"
        lda = kk if la == "row" else m
        ldb = n if lb == "row" else kk
        ldc = n if lc == "row" else m
        body.append(f"""    {{
        wmma::fragment<wmma::matrix_a, {m}, {n}, {kk}, __half, {at}> fa;
        wmma::fragment<wmma::matrix_b, {m}, {n}, {kk}, __half, {bt}> fb;
        wmma::fragment<wmma::accumulator, {m}, {n}, {kk}, {cty}> fc;
        wmma::load_matrix_sync(fa, ha + {k * 512}, {lda});
        wmma::load_matrix_sync(fb, hb + {k * 512}, {ldb});
        wmma::load_matrix_sync(fc, ({cty} *)(c{'32' if acc == 'f32' else '16'} + {k * 256}), {ldc}, {ct});
        wmma::mma_sync(fc, fa, fb, fc);
        wmma::store_matrix_sync(({cty} *)(d{'32' if acc == 'f32' else '16'} + {k * 256}), fc, {ldc}, {ct});
    }}
""")
    return """
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;
extern "C" __global__ void wmma_matmul(const __half *a, const __half *b, const __half *c16,
        const float *c32, __half *d16, float *d32, int n) {
    __shared__ __align__(128) __half ha[6 * 512], hb[6 * 512];
    int t = threadIdx.x;
    for (int i = t; i < 6 * 512; i += 32) { ha[i] = a[i]; hb[i] = b[i]; }
    __syncthreads();
""" + "".join(body) + "}\n"


def _wmma_matmul_inputs():
    rng = np.random.default_rng(62)
    small = lambda n, lo, hi: rng.integers(lo, hi, n).astype(np.float16)  # noqa: E731
    return {"a": small(6 * 512, -3, 4), "b": small(6 * 512, -3, 4), "c16": small(6 * 256, -16, 17),
            "c32": rng.integers(-16, 17, 6 * 256).astype(np.float32),
            "d16": np.zeros(6 * 256, np.float16), "d32": np.zeros(6 * 256, np.float32)}


def _wmma_matmul_model(bufs):
    d16 = np.zeros(6 * 256, np.float16)
    d32 = np.zeros(6 * 256, np.float32)
    for k, (shape, la, lb, lc, acc) in enumerate(_WMMA_MATMUL):
        m, n, kk = _WMMA_SHAPES[shape]

        def mat(buf, off, rows, cols, lay):
            v = buf[off:off + rows * cols].astype(np.float64)
            return v.reshape(rows, cols) if lay == "row" else v.reshape(cols, rows).T
        A = mat(bufs["a"], k * 512, m, kk, la)
        B = mat(bufs["b"], k * 512, kk, n, lb)
        csrc = bufs["c32"] if acc == "f32" else bufs["c16"]
        C = mat(csrc, k * 256, m, n, lc)
        D = A @ B + C                      # small integers: exact in f16 and f32
        flat = (D if lc == "row" else D.T).reshape(-1)
        if acc == "f32":
            d32[k * 256:k * 256 + m * n] = flat.astype(np.float32)
        else:
            d16[k * 256:k * 256 + m * n] = flat.astype(np.float16)
    return {"d16": d16, "d32": d32}


spec(KernelSpec(
    name="wmma_matmul",
    source=_wmma_matmul_source(),
    params=[Buf("a", F16), Buf("b", F16), Buf("c16", F16), Buf("c32", F32), Buf("d16", F16, out=True),
            Buf("d32", F32, out=True), Scalar("n", I32, 32)],
    n=32,
    block=32,
    exercises=("HMMA.16816.F16", "HMMA.16816.F32", "LDSM.16.M88.4", "MOVM.16.MT88"),
    oracle=lambda b, s, n: _wmma_matmul_model(b),
    seed=62,
    extra={"warp": True, "inputs": _wmma_matmul_inputs()},
    notes="CUDA's nvcuda::wmma API (load_matrix_sync, mma_sync, store_matrix_sync) for each f16 "
          "shape, mixing layouts and accumulator types; the model is A @ B + C",
))


# -- red: reductions without a result (ZLUDA parses only atom) ------------------------------
def _reductions_inputs():
    rng = np.random.default_rng(63)
    n = 256
    return {"h2": rng.integers(-4, 5, 16).astype(np.float16).view(np.uint32).copy(),
            "x": rng.integers(-4, 5, 2 * n).astype(np.float16).view(np.uint32).copy(),
            "h": rng.integers(-4, 5, 8).astype(np.float16), "w": rng.integers(-4, 5, n).astype(np.float16),
            "f": rng.integers(-8, 9, 8).astype(np.float32), "y": rng.integers(-8, 9, n).astype(np.float32),
            "s": np.concatenate([rng.integers(-100, 100, 8), np.zeros(8, np.int64)]).astype(np.int32),
            "z": rng.integers(-5000, 5000, n).astype(np.int32)}


def _reductions_model(b):
    n = 256
    slot = np.arange(n) & 7
    h2 = b["h2"].view(np.float16).astype(np.float64).reshape(8, 2)
    x = b["x"].view(np.float16).astype(np.float64).reshape(n, 2)
    h = b["h"].astype(np.float64)
    f = b["f"].astype(np.float64)
    s = b["s"].astype(np.int64).copy()
    for t in range(n):
        h2[slot[t]] += x[t]
        h[slot[t]] += float(b["w"][t])
        f[slot[t]] += float(b["y"][t])
        s[slot[t]] = max(s[slot[t]], int(b["z"][t]))
        s[8 + slot[t]] += 1
    return {"h2": h2.astype(np.float16).reshape(-1).view(np.uint32), "h": h.astype(np.float16),
            "f": f.astype(np.float32), "s": s.astype(np.int32)}


spec(KernelSpec(
    name="reductions",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void reductions(unsigned *h2, const unsigned *x, __half *h, const __half *w,
        float *f, const float *y, int *s, const int *z, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) {
        asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(h2 + (t & 7)), "r"(x[t]) : "memory");
        asm volatile("red.global.add.noftz.f16 [%0], %1;" :: "l"(h + (t & 7)), "h"(__half_as_ushort(w[t])) : "memory");
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(f + (t & 7)), "f"(y[t]) : "memory");
        asm volatile("red.global.max.s32 [%0], %1;" :: "l"(s + (t & 7)), "r"(z[t]) : "memory");
        asm volatile("red.add.u32 [%0], %1;" :: "l"(s + 8 + (t & 7)), "r"(1) : "memory");
    }
}
""",
    params=[Buf("h2", U32, out=True), Buf("x", U32), Buf("h", F16, out=True), Buf("w", F16),
            Buf("f", F32, out=True), Buf("y", F32), Buf("s", I32, out=True), Buf("z", I32),
            Scalar("n", I32, 256)],
    n=256,
    exercises=("RED.E.ADD.F16x2.RN", "RED.E.ADD.F32.FTZ.RN", "RED.E.MAX.S32", "RED.E.ADD"),
    oracle=lambda b, s, n: _reductions_model(b),
    seed=63,
    extra={"inputs": _reductions_inputs()},
    notes="red in the forms NVIDIA's AR runtime uses (red.global.add.noftz.f16x2) and others; the "
          "reference PTX runs as ptx_rewrite.py turns it into atom; small integers keep every sum exact",
))


# -- 64-bit integer to float conversions, and the round-toward-zero half pack ---------------
# The AR runtime's kernels use I2F.F64.S64 and F2FP.PACK_AB.RZ. 64-bit data travels in U32
# buffers (pairs of words) so the comparison stays bit for bit.
def _wide_conv_inputs():
    rng = np.random.default_rng(64)
    n = 256
    x = rng.uniform(-70000, 70000, 2 * n).astype(np.float32)
    x[:64] = rng.uniform(-2, 2, 64).astype(np.float32) * np.float32(2.0 ** -14)  # f16 subnormal range
    x[64:72] = np.array([np.nan, np.inf, -np.inf, 65504, 65519.996, 65520, -65520, 0.0], np.float32)
    big = rng.integers(-2 ** 63, 2 ** 63 - 1, n, dtype=np.int64)
    big[:32] = rng.integers(-2 ** 40, 2 ** 40, 32)
    big[32:40] = [2 ** 53 + 1, -(2 ** 53 + 1), 2 ** 63 - 1, -2 ** 63, 2 ** 54 + 2, 2 ** 24 + 1, -1, 0]
    ubig = rng.integers(0, 2 ** 63, n, dtype=np.int64).astype(np.uint64) * np.uint64(2) + np.uint64(1)
    ubig[:8] = np.array([0, 1, 2 ** 64 - 1, 2 ** 63, 2 ** 53 + 1, 2 ** 24 + 1, 2 ** 63 + 1, 12345], np.uint64)
    return {"x": x, "l": big.view(np.uint32).copy(), "u": ubig.view(np.uint32).copy(),
            "i": rng.integers(-2 ** 31, 2 ** 31 - 1, n, dtype=np.int64).astype(np.int32),
            "h": np.zeros(2 * n, np.uint32), "d": np.zeros(6 * n * 2, np.uint32), "f": np.zeros(2 * n, np.float32)}


def _f16_rz(v: np.float32) -> np.float16:
    if np.isnan(v):
        return np.float16(np.nan)
    r = np.float16(v)
    if abs(float(r)) > abs(float(v)):
        r = np.nextafter(r, np.float16(0))
    return r


def _wide_conv_model(b):
    from fractions import Fraction
    from .exactmath import round_to
    n = 256
    x = b["x"]
    l = b["l"].view(np.int64)
    u = b["u"].view(np.uint64)

    def r(q: int, ty: str, mode: str) -> float:
        return 0.0 if q == 0 else round_to(Fraction(q), ty, mode)
    h = np.zeros(2 * n, np.uint32)
    for t in range(n):
        lo, hi = x[2 * t], x[2 * t + 1]
        rz = np.array([_f16_rz(lo), _f16_rz(hi)], np.float16).view(np.uint16).astype(np.uint32)
        rn = np.array([lo, hi], np.float32).astype(np.float16).view(np.uint16).astype(np.uint32)
        h[t] = rz[0] | rz[1] << 16
        h[n + t] = rn[0] | rn[1] << 16
    d = np.zeros(6 * n, np.float64)
    f = np.zeros(2 * n, np.float32)
    for t in range(n):
        li, ui = int(l[t]), int(u[t])
        d[t] = r(li, "f64", "rn")
        d[n + t] = r(ui, "f64", "rn")
        d[2 * n + t] = r(li, "f64", "rz")
        d[3 * n + t] = r(ui, "f64", "rm")
        d[4 * n + t] = r(li, "f64", "rp")
        d[5 * n + t] = float(int(b["i"][t]))
        f[t] = r(li, "f32", "rn")
        f[n + t] = r(ui, "f32", "rz")
    return {"h": h, "d": d.view(np.uint32), "f": f}


spec(KernelSpec(
    name="wide_int_conversions",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void wide_int_conversions(const float *x, const long long *l,
        const unsigned long long *u, const int *i, unsigned *h, double *d, float *f, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    __half2 p = __halves2half2(__float2half_rz(x[2 * t]), __float2half_rz(x[2 * t + 1]));
    h[t] = *(unsigned *)&p;
    __half2 q = __floats2half2_rn(x[2 * t], x[2 * t + 1]);
    h[n + t] = *(unsigned *)&q;
    d[t] = (double)l[t];
    d[n + t] = (double)u[t];
    d[2 * n + t] = __ll2double_rz(l[t]);
    d[3 * n + t] = __ull2double_rd(u[t]);
    d[4 * n + t] = __ll2double_ru(l[t]);
    d[5 * n + t] = (double)i[t];
    f[t] = (float)l[t];
    f[n + t] = __ull2float_rz(u[t]);
}
""",
    params=[Buf("x", F32), Buf("l", U32), Buf("u", U32), Buf("i", I32), Buf("h", U32, out=True),
            Buf("d", U32, out=True), Buf("f", F32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("F2FP.PACK_AB.RZ", "F2FP.PACK_AB", "I2F.F64.S64", "I2F.F64.U64", "I2F.F64.S64.RZ",
               "I2F.F64.U64.RM", "I2F.F64.S64.RP", "I2F.F64", "I2F.S64", "I2F.U64.RZ"),
    oracle=lambda b, s, n: _wide_conv_model(b),
    seed=64,
    extra={"inputs": _wide_conv_inputs()},
    notes="64-bit integers to f64 and f32 under every rounding mode (values beyond 2^53 so the mode "
          "matters), and f32 pairs packed to f16x2 rounding toward zero; the model rounds exactly",
))


# -- slow-path results followed by 64-bit address arithmetic --------------------------------
# NVIDIA's AR kernels call ptxas's division/reciprocal/sqrt slow paths and then compute 64-bit
# addresses (IMAD.WIDE writes a register pair), or copy the result before the fast path rejoins.
# Inputs span the whole exponent range so the slow paths run.
def _slowpath_results_inputs():
    rng = np.random.default_rng(65)
    n = 256
    def wide(k):
        m = rng.uniform(1, 2, k) * np.where(rng.random(k) < 0.5, -1, 1)
        return (m * 2.0 ** rng.integers(-149, 128, k)).astype(np.float32)
    a, b, c = wide(n), wide(n), np.abs(wide(n))
    b[:8] = np.array([1e-45, -1e-44, 3e38, -3e38, 1.1754942e-38, 2.0 ** -126, 0.0, np.inf], np.float32)
    c[:8] = np.array([1e-45, 1e-40, 3e38, 0.0, 2.0 ** -127, 1.0, np.inf, 4.0], np.float32)
    return {"a": a, "b": b, "c": c, "out": np.zeros(n * 5, np.float32)}


def _slowpath_results_model(bufs):
    a, b, c = (bufs[k].astype(np.float32) for k in ("a", "b", "c"))
    n = len(a)
    out = np.zeros(n * 5, np.float32)
    with np.errstate(all="ignore"):
        den = fma32(b, c, np.float32(1e-8))
        q = (a / den).astype(np.float32)
        r = (np.float32(1) / b).astype(np.float32)
        w = np.sqrt(c).astype(np.float32)
        out[0::5], out[1::5], out[2::5] = q, r, w
        # nvrtc leaves `q * r - w` as mul.f32 and sub.f32 (validation assembles with
        # --fmad=false, so ptxas does not fuse them): two roundings
        out[3::5] = (r * q).astype(np.float32) - w
    return {"out": out}


spec(KernelSpec(
    name="slowpath_results",
    source=r"""
extern "C" __global__ void slowpath_results(const float *a, const float *b, const float *c,
        float *out, long long stride, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float q = a[t] / (b[t] * c[t] + 1e-8f);
    float r = __frcp_rn(b[t]);
    float w = __fsqrt_rn(c[t]);
    float *o = out + (long long)t * stride;
    o[0] = q; o[1] = r; o[2] = w;
    o[3] = q * r - w;
}
""",
    params=[Buf("a", F32), Buf("b", F32), Buf("c", F32), Buf("out", F32, out=True),
            Scalar("stride", "int64", 5), Scalar("n", I32, 256)],
    n=256,
    exercises=("CALL.REL.NOINC", "RET.REL.NODEC", "FCHK", "IMAD.WIDE"),
    oracle=lambda b, s, n: _slowpath_results_model(b),
    seed=65,
    extra={"inputs": _slowpath_results_inputs(), "elements_per_thread": 5},
    notes="division, reciprocal and square root whose slow paths are called, then 64-bit address "
          "arithmetic; checks that the lift finds each routine's result register",
))


# -- shuffle helper calls followed by expf -------------------------------------------------
# Shuffles that ptxas cannot prove are warp-uniform become calls to its internal
# `__cuda_sm70_shflsync_bfly_p` routine, as in NVIDIA's AR softmax kernels. expf's
# round-to-integer step (FFMA.RM) after those calls must not be mistaken for a MUFU refinement.
def _shuffle_exp_inputs():
    rng = np.random.default_rng(66)
    return {"x": rng.uniform(-20, 20, 256).astype(np.float32),
            "m": np.zeros(256, np.float32), "e": np.zeros(256, np.float32)}


def _shuffle_exp_model(b):
    x = b["x"].reshape(-1, 32)
    return {"m": np.repeat(x.max(axis=1), 32).astype(np.float32)}


spec(KernelSpec(
    name="shuffle_helpers_exp",
    source=r"""
extern "C" __global__ void shuffle_helpers_exp(const float *x, float *m, float *e, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    float v = x[t], mx = v;
    if (t < n) {
        unsigned mk = __activemask();
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(mk, mx, o));
    }
    m[t] = mx;
    e[t] = expf(v - mx);
}
""",
    params=[Buf("x", F32), Buf("m", F32, out=True), Buf("e", F32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("CALL.REL.NOINC", "RET.REL.NODEC", "SHFL.BFLY", "FFMA.RM", "MUFU.EX2"),
    oracle=lambda b, s, n: _shuffle_exp_model(b),
    seed=66,
    extra={"warp": True, "inputs": _shuffle_exp_inputs()},
    notes="warp max through ptxas's shuffle helper routine, then expf; the max is checked against "
          "NumPy, expf bit for bit against NVIDIA's PTX",
))


# -- __sinf on values loaded after an integer division ------------------------------------
# NVIDIA's audio super-resolution kernels compute an index with an integer division (whose
# MUFU.RCP estimate is corrected exactly), load under a predicate into the same registers and
# take __sinf (FMUL.RZ by 1/2pi, then MUFU.SIN). The FMUL.RZ must not be taken for a MUFU
# refinement.
def _sin_after_div_inputs():
    rng = np.random.default_rng(67)
    return {"a": rng.uniform(-3, 3, 256).astype(np.float32), "b": rng.uniform(-3, 3, 256).astype(np.float32),
            "out": np.zeros(256, np.float32)}


spec(KernelSpec(
    name="sin_after_division",
    source=r"""
extern "C" __global__ void sin_after_division(const float *a, const float *b, float *out, int n, int d) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned q = (unsigned)t / (unsigned)d;
    int idx = (int)(q * d + (unsigned)t % (unsigned)d);
    for (int k = 0; k < 2; ++k) {
        int j = idx + k * 128;
        if (j < n) {
            float s = __sinf(a[j] * b[j]);
            out[j] = s * s + __cosf(b[j]);
        }
    }
}
""",
    params=[Buf("a", F32), Buf("b", F32), Buf("out", F32, out=True), Scalar("n", I32, 256),
            Scalar("d", I32, 7)],
    n=128,
    exercises=("MUFU.SIN", "MUFU.COS", "FMUL.RZ"),
    seed=67,
    extra={"inputs": _sin_after_div_inputs()},
    notes="__sinf and __cosf (MUFU.SIN/COS take revolutions; ptxas scales by 1/2pi with FMUL.RZ) "
          "on values loaded under a predicate after an integer division; bit for bit against "
          "NVIDIA's PTX",
))


# -- the flush-to-zero slow paths ----------------------------------------------------------
# Built with -ftz=true, as NVIDIA's audio super-resolution kernels are, divisions, reciprocals
# and square roots call ptxas's *_ftz_f32_slowpath routines.
def _ftz_slowpath_inputs():
    rng = np.random.default_rng(68)
    n = 256
    def wide(k):
        m = rng.uniform(1, 2, k) * np.where(rng.random(k) < 0.5, -1, 1)
        return (m * 2.0 ** rng.integers(-140, 128, k)).astype(np.float32)
    a, b = wide(n), wide(n)
    b[:6] = np.array([1e-39, -1e-40, 3e38, 2.0 ** -126, 1e-45, 2.0 ** 127], np.float32)
    a[6:10] = np.array([1e-41, -2e-39, 3e38, -3e38], np.float32)
    return {"a": a, "b": b, "o": np.zeros(4 * n, np.float32)}


def _ftz_slowpath_model(bufs):
    def ftz(v):
        v = np.asarray(v, np.float32).copy()
        v[np.abs(v) < np.float32(2.0 ** -126)] = np.copysign(np.float32(0), v[np.abs(v) < np.float32(2.0 ** -126)])
        return v
    a, b = ftz(bufs["a"]), ftz(bufs["b"])
    n = len(a)
    o = np.zeros(4 * n, np.float32)
    with np.errstate(all="ignore"):
        o[0::4] = ftz(a / b)
        o[1::4] = ftz(np.float32(1) / b)
        o[2::4] = ftz(np.sqrt(np.abs(a)))
        o[3::4] = ftz(b / ftz(np.abs(a) + np.float32(1)))
    return {"o": o}


spec(KernelSpec(
    name="ftz_slowpaths",
    source=r"""
extern "C" __global__ void ftz_slowpaths(const float *a, const float *b, float *o, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    o[4 * t] = a[t] / b[t];
    o[4 * t + 1] = __frcp_rn(b[t]);
    o[4 * t + 2] = __fsqrt_rn(fabsf(a[t]));
    o[4 * t + 3] = __fdiv_rn(b[t], fabsf(a[t]) + 1.f);
}
""",
    params=[Buf("a", F32), Buf("b", F32), Buf("o", F32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("CALL.REL.NOINC", "FCHK", "MUFU.RCP", "MUFU.RSQ"),
    oracle=lambda b, s, n: _ftz_slowpath_model(b),
    seed=68,
    extra={"inputs": _ftz_slowpath_inputs(), "nvrtc_flags": ["-ftz=true"]},
    notes="division, reciprocal and square root built with -ftz=true, whose slow paths are the "
          "*_ftz_f32_slowpath routines; inputs include subnormals and the extremes of the range",
))


# -- directed-rounding conversions -----------------------------------------------------------
# f32 to f16 rounding up, down and toward zero (F2F.F16.F32.RP/.RM, F2FP.MERGE_C.RZ), f32 and
# f64 to 64-bit integers (F2I.S64, F2I.U64, F2I.S64.F64), f64 to f32 in each mode (F2F.F32.F64)
# and __saturatef (FADD.SAT). Found by the fuzzer's "conv" family: the lifter used to ignore
# F2F's rounding modifier and refused the 64-bit F2I forms.
def _directed_conv_inputs():
    rng = np.random.default_rng(69)
    n = 256
    x = (rng.uniform(1, 2, n) * np.where(rng.random(n) < 0.5, -1, 1)
         * 2.0 ** rng.integers(-30, 66, n)).astype(np.float32)
    x[:24] = rng.uniform(-70000, 70000, 24).astype(np.float32)       # f16 range and its edges
    x[24:40] = rng.uniform(-2, 2, 16).astype(np.float32) * np.float32(2.0 ** -14)  # f16 subnormals
    x[40:56] = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 65504, 65519.996, 65520, -65520, 0.5,
                         -0.5, 1.5, 2.5, -2.5, 9.3e18, -9.3e18], np.float32)
    x[56:72] = rng.uniform(-1.5, 1.5, 16).astype(np.float32)          # around the saturation bounds
    d = (rng.uniform(1, 2, n) * np.where(rng.random(n) < 0.5, -1, 1) * 2.0 ** rng.integers(-160, 140, n))
    d[:12] = [np.nan, np.inf, -np.inf, 0.0, -0.0, 3.5e38, -3.5e38, 1e-46, -1e-46, 2.0 ** -149 * 1.5,
              9.3e18, -9.3e18]
    return {"x": x, "dx": d.view(np.uint32).copy(), "h": np.zeros(2 * n, np.uint32),
            "l": np.zeros(6 * n * 2, np.uint32), "f": np.zeros(5 * n, np.float32)}


def _f16_directed(v: np.float32, mode: str) -> np.float16:
    """f32 -> f16 rounded up ("ru"), down ("rd") or toward zero ("rz"), from NumPy's correctly
    rounded conversion and one step of nextafter."""
    if np.isnan(v):
        return np.float16(np.nan)
    if mode == "rz":
        return _f16_rz(v)
    r = np.float16(v)
    if mode == "rd" and float(r) > float(v):
        r = np.nextafter(r, np.float16(-np.inf))
    if mode == "ru" and float(r) < float(v):
        r = np.nextafter(r, np.float16(np.inf))
    return r


def _f2i(v: float, rnd, lo: int, hi: int) -> int:
    """Float to integer as PTX's cvt does: NaN gives 0, everything else saturates."""
    if v != v:
        return 0
    if v in (float("inf"), float("-inf")):
        return hi if v > 0 else lo
    return max(lo, min(hi, int(rnd(v))))


def _directed_conv_model(b):
    import math
    from fractions import Fraction
    from .exactmath import round_to
    n = 256
    x, d = b["x"], b["dx"].view(np.float64)
    bits = lambda h: int(np.array(h, np.float16).view(np.uint16))  # noqa: E731
    h = np.zeros(2 * n, np.uint32)
    l = np.zeros(6 * n, np.int64)
    f = np.zeros(5 * n, np.float32)
    k_lo = np.float32(_f16_directed(np.float32(0.3), "rz"))
    k_hi = np.float32(_f16_directed(np.float32(-1.7), "rz"))
    s64, u64 = (-2 ** 63, 2 ** 63 - 1), (0, 2 ** 64 - 1)
    rne = lambda v: round(v)  # noqa: E731  (Python rounds halves to even, as cvt.rni does)
    for t in range(n):
        v, y = x[t], x[(t + 1) % n]
        h[t] = bits(_f16_directed(v, "ru")) | bits(_f16_directed(v, "rd")) << 16
        h[n + t] = bits(_f16_directed(v, "rz")) | bits(_f16_directed(y, "rz")) << 16
        fv = float(v)
        l[6 * t] = _f2i(fv, math.ceil, *s64)
        l[6 * t + 1] = _f2i(fv, math.floor, *s64)
        l[6 * t + 2] = _f2i(fv, math.trunc, *s64)
        l[6 * t + 3] = _f2i(fv, rne, *s64)
        l[6 * t + 4] = np.uint64(_f2i(fv, math.trunc, *u64)).view(np.int64)
        l[6 * t + 5] = _f2i(float(d[t]), math.trunc, *s64)
        f[4 * t] = 0.0 if v != v else min(max(fv + 0.0, 0.0), 1.0)
        for k, mode in enumerate(("rm", "rp", "rz"), start=1):
            dv = float(d[t])
            f[4 * t + k] = (dv if dv != dv or math.isinf(dv) or dv == 0
                            else round_to(Fraction(dv), "f32", mode))
    with np.errstate(all="ignore"):
        f[4 * n:] = (k_lo * x).astype(np.float32) - k_hi    # two roundings: built with --fmad=false
    return {"h": h, "l": l.view(np.uint32), "f": f}


spec(KernelSpec(
    name="directed_conversions",
    source=r"""
#include <cuda_fp16.h>
extern "C" __global__ void directed_conversions(const float *x, const double *dx, unsigned *h,
        long long *l, float *f, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    float v = x[t], y = x[(t + 1) % n];
    h[t] = __half_as_ushort(__float2half_ru(v)) | (unsigned)__half_as_ushort(__float2half_rd(v)) << 16;
    __half2 m = __halves2half2(__float2half_rz(v), __float2half_rz(y));
    h[n + t] = *(unsigned *)&m;
    // two constants whose halves are used in arithmetic: ptxas packs them with F2FP.MERGE_C.RZ,
    // one conversion per instruction (stored as a whole, they become F2FP.PACK_AB.RZ)
    __half2 k = __halves2half2(__float2half_rz(0.3f), __float2half_rz(-1.7f));
    f[4 * n + t] = __low2float(k) * v - __high2float(k);
    l[6 * t] = __float2ll_ru(v);
    l[6 * t + 1] = __float2ll_rd(v);
    l[6 * t + 2] = __float2ll_rz(v);
    l[6 * t + 3] = __float2ll_rn(v);
    l[6 * t + 4] = (long long)__float2ull_rz(v);
    l[6 * t + 5] = __double2ll_rz(dx[t]);
    f[4 * t] = __saturatef(v);
    f[4 * t + 1] = __double2float_rd(dx[t]);
    f[4 * t + 2] = __double2float_ru(dx[t]);
    f[4 * t + 3] = __double2float_rz(dx[t]);
}
""",
    params=[Buf("x", F32), Buf("dx", U32), Buf("h", U32, out=True), Buf("l", U32, out=True),
            Buf("f", F32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("F2F.F16.F32.RP", "F2F.F16.F32.RM", "F2FP.MERGE_C.RZ", "F2I.S64.CEIL", "F2I.S64.FLOOR", "F2I.S64.TRUNC",
               "F2I.S64", "F2I.U64.TRUNC", "F2I.S64.F64.TRUNC", "F2F.F32.F64.RM", "F2F.F32.F64.RP",
               "F2F.F32.F64.RZ", "FADD.SAT"),
    oracle=lambda b, s, n: _directed_conv_model(b),
    seed=69,
    extra={"inputs": _directed_conv_inputs()},
    notes="f32 to f16 rounding up, down and toward zero (a pair of constants packed with "
          "F2FP.MERGE_C), f32 and f64 to 64-bit integers in every "
          "rounding mode with saturation, f64 to f32 rounding down, up and toward zero, and "
          "__saturatef; the model rounds with NumPy and exact fractions",
))


# -- double division ---------------------------------------------------------------------------
# ptxas's div.rn.f64: MUFU.RCP64H and DFMA refinement, a range check, and a call to
# __cuda_sm20_div_rn_f64_full for operands out of range. Inputs span the whole exponent range,
# subnormals and specials included, so both paths run; a second division under a select and a
# reciprocal (1.0 / b) cover the shapes where ptxas copies operands and results around the call.
def _f64_div_inputs():
    rng = np.random.default_rng(70)
    n = 256
    def wide(k):
        m = rng.uniform(1, 2, k) * np.where(rng.random(k) < 0.5, -1, 1)
        return m * 2.0 ** rng.integers(-1074, 1024, k).astype(np.float64)
    a, b, c = wide(n), wide(n), wide(n)
    a[:16] = [0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, 5e-324, -5e-324, 1e308, 1.7e308, 2.0 ** -1022,
              3.0, 1.0, 7.0, -1.5, 2.0 ** 1023]
    b[:16] = [0.0, 3.0, np.inf, 2.0, 1.0, np.nan, 3.0, 1e-300, 1e-10, 5e-324, 3.0, 0.0, -0.0,
              2.0 ** -1074, 1e308, 0.5]
    a[16:80] = rng.uniform(-4, 4, 64)                      # the common case: the fast path
    b[16:80] = rng.uniform(0.1, 8, 64) * np.where(rng.random(64) < 0.5, -1, 1)
    return {"a": a.view(np.uint32).copy(), "b": b.view(np.uint32).copy(), "c": c.view(np.uint32).copy(),
            "o": np.zeros(3 * n * 2, np.uint32)}


def _f64_div_model(bufs):
    a, b, c = (bufs[k].view(np.float64) for k in ("a", "b", "c"))
    n = len(a)
    o = np.zeros(3 * n, np.float64)
    with np.errstate(all="ignore"):
        o[0::3] = a / b
        o[1::3] = np.where(a < c, a / c, b)
        o[2::3] = 1.0 / b
    o[np.isnan(o)] = 12345.0      # the kernel's stand-in for any NaN (sign and payload unspecified)
    return {"o": o.view(np.uint32)}


spec(KernelSpec(
    name="f64_division",
    source=r"""
// IEEE leaves a NaN result's sign and payload open, and the outputs are compared bit for bit,
// so any NaN is stored as a stand-in value
static __device__ double canon(double v) { return v != v ? 12345.0 : v; }
extern "C" __global__ void f64_division(const double *a, const double *b, const double *c,
        double *o, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    o[3 * t] = canon(a[t] / b[t]);
    o[3 * t + 1] = canon(a[t] < c[t] ? a[t] / c[t] : b[t]);
    o[3 * t + 2] = canon(1.0 / b[t]);
}
""",
    params=[Buf("a", U32), Buf("b", U32), Buf("c", U32), Buf("o", U32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("MUFU.RCP64H", "DFMA", "DMUL", "CALL.REL.NOINC"),
    oracle=lambda b, s, n: _f64_div_model(b),
    seed=70,
    extra={"inputs": _f64_div_inputs()},
    notes="double division and reciprocal through ptxas's fast path and __cuda_sm20_div_rn_f64_full "
          "(also under a select), over the whole exponent range; the model is NumPy's IEEE division",
))


# -- double min/max ------------------------------------------------------------------------------
# ptxas builds min.f64/max.f64 from DSETP.MIN/.MAX, whose second predicate output marks "both
# operands are NaN" (a LOP3 then forces a quiet NaN). Inputs pair NaNs, infinities and both
# signed zeros with each other and with ordinary values.
def _f64_minmax_inputs():
    rng = np.random.default_rng(71)
    n = 256
    edge = np.array([np.nan, -np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, -1.0, 5e-324, -5e-324,
                     1.7e308, -1.7e308], np.float64)
    a = rng.uniform(-10, 10, n)
    b = rng.uniform(-10, 10, n)
    k = len(edge)
    a[:k * k] = np.repeat(edge, k)[:n] if k * k <= n else a[:k * k]
    b[:k * k] = np.tile(edge, k)[:n] if k * k <= n else b[:k * k]
    b[150:170] = a[150:170]                                  # equal operands
    return {"a": a.view(np.uint32).copy(), "b": b.view(np.uint32).copy(),
            "o": np.zeros(2 * n * 2, np.uint32)}


def _f64_minmax_model(bufs):
    import math
    a, b = bufs["a"].view(np.float64), bufs["b"].view(np.float64)
    n = len(a)
    o = np.zeros(2 * n, np.float64)
    for t in range(n):
        x, y = float(a[t]), float(b[t])
        if math.isnan(x) and math.isnan(y):
            lo = hi = math.nan
        elif math.isnan(x) or math.isnan(y):
            lo = hi = y if math.isnan(x) else x
        elif x == y:                          # equal, or zeros of either sign
            lo = x if math.copysign(1, x) < 0 else y
            hi = x if math.copysign(1, x) > 0 else y
        else:
            lo, hi = min(x, y), max(x, y)
        o[2 * t], o[2 * t + 1] = lo, hi
    o[np.isnan(o)] = 12345.0                  # the kernel's stand-in for any NaN
    return {"o": o.view(np.uint32)}


spec(KernelSpec(
    name="f64_min_max",
    source=r"""
static __device__ double canon(double v) { return v != v ? 12345.0 : v; }
extern "C" __global__ void f64_min_max(const double *a, const double *b, double *o, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    o[2 * t] = canon(fmin(a[t], b[t]));
    o[2 * t + 1] = canon(fmax(a[t], b[t]));
}
""",
    params=[Buf("a", U32), Buf("b", U32), Buf("o", U32, out=True), Scalar("n", I32, 256)],
    n=256,
    exercises=("DSETP.MIN.AND", "DSETP.MAX.AND", "FSEL", "SEL", "LOP3.LUT"),
    oracle=lambda b, s, n: _f64_minmax_model(b),
    seed=71,
    extra={"inputs": _f64_minmax_inputs()},
    notes="fmin/fmax on doubles over every pairing of NaN, infinities, signed zeros, subnormals "
          "and extremes; min(-0, +0) is -0 and max(-0, +0) is +0, a single NaN gives the other operand",
))
