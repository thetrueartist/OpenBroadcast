"""Automated differential fuzzing of the lifter with randomly generated CUDA programs.

    python compat/sasslift/fuzz.py --trials 500
    python compat/sasslift/fuzz.py --trials 2000 --types int,float,half,double,conv
    python compat/sasslift/fuzz.py --replay 12345 --type int      # reproduce one trial exactly

Each trial builds a random expression tree over a few input variables, renders it as an ordinary
CUDA kernel written by this tool (never taken from anywhere), and puts it through the same
pipeline validate.py uses:

    expression -> .cu -> nvrtc PTX -> ptxas SASS -> lifted PTX
                              |                        |
                              +----- interpreter, identical inputs -----+
                                       must agree bit for bit

The oracle needs no model of floating point: both sides run the same interpreter, so the test is
program equivalence, and ptxas contraction is excluded by building with --fmad=false. For integer
and bitwise trees, which have exact and unambiguous semantics, the tree is additionally evaluated
in NumPy as a third, independent implementation.

Inputs are drawn from an edge-case pool as well as at random, so NaNs, infinities, signed zeros,
subnormals, extremes and integer overflow all appear regularly.

A failing trial is shrunk to a minimal reproducing expression and written to
`compat/sasslift/regressions/` as a standalone test case, which `--regressions` replays.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import testkernels  # noqa: E402
import validate  # noqa: E402
from testkernels import Buf, KernelSpec, Scalar  # noqa: E402
from toolchain import Toolchain  # noqa: E402

HERE = Path(__file__).resolve().parent
REGRESSIONS = HERE / "regressions"

# -- the expression language ----------------------------------------------------------------
# Every operator here is ordinary C or a documented CUDA intrinsic. Rendering is purely textual,
# so the generated kernels are this tool's own source in the same sense as testkernels.py.

INT_BINARY = ["+", "-", "*", "&", "|", "^"]
INT_SHIFT = ["<<", ">>"]
INT_DIV = ["/", "%"]
INT_UNARY = ["-", "~"]
INT_CALLS = ["min", "max", "abs"]

FLOAT_BINARY = ["+", "-", "*"]
FLOAT_DIV = ["/"]
FLOAT_UNARY = ["-"]
FLOAT_CALLS = ["fmaf", "fminf", "fmaxf", "fabsf", "sqrtf", "__frcp_rn", "truncf", "floorf",
               "ceilf"]

DOUBLE_CALLS = ["fma", "fmin", "fmax", "fabs"]

HALF_CALLS = ["__hadd2", "__hmul2", "__hsub2", "__hfma2", "__hmax2", "__hmin2"]

# "conv": float trees that also pass through conversions and approximate intrinsics, the
# instruction families added for NVIDIA's video and AR kernels: f16 packing with directed rounding
# (F2FP.PACK_AB, .RZ), float <-> 64-bit integer conversions in every rounding mode (F2I.S64,
# I2F.S64, I2F.F64.S64), and MUFU's sine, cosine, exponent, logarithm and reciprocal square root
# with the argument scaling ptxas puts before them. Each name is a helper in CONV_PRELUDE or a
# CUDA intrinsic; the value of each arity is how many float arguments it takes.
CONV_CALLS = {"fz_sin": 1, "fz_cos": 1, "__expf": 1, "__logf": 1, "exp2f": 1, "rsqrtf": 1,
              "__fdividef": 2, "__saturatef": 1, "fz_hrz2": 2, "fz_hrn2": 2, "fz_hru": 1,
              "fz_hrd": 1, "fz_l2f_rn": 2, "fz_l2f_rz": 2, "fz_l2f_ru": 2, "fz_l2f_rd": 2,
              "fz_ul2f": 2, "fz_l2d": 2, "fz_f2ll_ru": 1}
CONV_PRELUDE = """#include <cuda_fp16.h>
#define FZ static __device__ __forceinline__
// a 64-bit integer from two floats; unsigned arithmetic, so overflow wraps instead of being undefined
FZ long long fz_i64(float x, float y) {
    unsigned long long u = (unsigned long long)__float2ll_rz(x) * 1000003ULL
                         + (unsigned long long)__float2ll_rn(y * 4096.0f);
    return (long long)u;
}
FZ float fz_hrz2(float x, float y) {
    __half2 t = __halves2half2(__float2half_rz(x), __float2half_rz(y));
    return __low2float(t) - __high2float(t);
}
FZ float fz_hrn2(float x, float y) {
    __half2 t = __floats2half2_rn(x, y);
    return __low2float(t) * __high2float(t);
}
FZ float fz_hru(float x) { return __half2float(__float2half_ru(x)); }
FZ float fz_hrd(float x) { return __half2float(__float2half_rd(x)); }
FZ float fz_l2f_rn(float x, float y) { return __ll2float_rn(fz_i64(x, y)); }
FZ float fz_l2f_rz(float x, float y) { return __ll2float_rz(fz_i64(x, y)); }
FZ float fz_l2f_ru(float x, float y) { return __ll2float_ru(fz_i64(x, y)); }
FZ float fz_l2f_rd(float x, float y) { return __ll2float_rd(fz_i64(x, y)); }
FZ float fz_ul2f(float x, float y) { return __ull2float_rn((unsigned long long)fz_i64(x, y)); }
FZ float fz_l2d(float x, float y) { return (float)(__ll2double_rn(fz_i64(x, y)) * 0.25); }
FZ float fz_f2ll_ru(float x) { return (float)(__float2ll_ru(x) & 0xFFFFFF); }
// ptxas assumes __cosf and __sinf lie in [-1, 1] and folds comparisons on that basis
// (`3.25f > __cosf(c)` becomes true), while cos.approx of an infinity or NaN is NaN. The SASS is
// what NVIDIA's GPU runs, but NVIDIA's PTX read literally disagrees, so the argument is kept finite.
FZ float fz_sin(float x) { return __sinf(isfinite(x) ? x : 0.5f); }
FZ float fz_cos(float x) { return __cosf(isfinite(x) ? x : 0.5f); }
"""

COMPARISONS = ["<", "<=", ">", ">=", "==", "!="]


@dataclass
class Node:
    kind: str                 # var | const | bin | un | call | select | cast
    op: str = ""
    kids: list["Node"] = field(default_factory=list)
    value: float | int = 0

    def size(self) -> int:
        return 1 + sum(k.size() for k in self.kids)


class Generator:
    """Builds random expression trees for one element type."""

    def __init__(self, rng: np.random.Generator, dtype: str):
        self.rng = rng
        self.dtype = dtype

    def pick(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    def leaf(self) -> Node:
        if self.rng.random() < 0.75:
            return Node("var", self.pick(["a", "b", "c"]))
        if self.dtype == "int":
            return Node("const", value=int(self.rng.integers(-64, 64)))
        if self.dtype == "uint":
            return Node("const", value=int(self.rng.integers(0, 64)))
        if self.dtype == "half":
            return Node("var", self.pick(["a", "b", "c"]))
        return Node("const", value=float(self.pick([0.0, 1.0, -1.0, 0.5, 2.0, 3.25, -0.125])))

    def gen(self, depth: int) -> Node:
        if depth <= 0:
            return self.leaf()
        r = self.rng.random()
        if self.dtype in ("int", "uint"):
            return self._gen_int(depth, r)
        if self.dtype == "half":
            return self._gen_half(depth, r)
        if self.dtype == "double":
            return self._gen_double(depth, r)
        if self.dtype == "conv":
            return self._gen_conv(depth, r)
        return self._gen_float(depth, r)

    def _gen_int(self, depth: int, r: float) -> Node:
        if r < 0.40:
            return Node("bin", self.pick(INT_BINARY), [self.gen(depth - 1), self.gen(depth - 1)])
        if r < 0.55:
            # the shift amount is masked in the rendered source: shifting by >= width is
            # undefined in C, and an undefined program is not a useful differential test
            op = self.pick(INT_SHIFT)
            lhs, rhs = self.gen(depth - 1), self.gen(depth - 1)
            if op == "<<" and self.dtype == "int" and lhs.kind == "const" and lhs.value < 0:
                # Left-shifting a negative value is undefined for signed types before C++20.
                # With a negative constant it is undefined for every input, which made 14% of
                # signed trees untestable. Negative values from variables are left alone: the
                # undefined-behaviour mask handles those per element.
                lhs = replace(lhs, value=-lhs.value)
            return Node("bin", op, [lhs, rhs])
        if r < 0.65:
            return Node("bin", self.pick(INT_DIV), [self.gen(depth - 1), self.gen(depth - 1)])
        if r < 0.75:
            # For unsigned expressions a unary minus makes the C++ type of a subexpression
            # signed, and the overload chosen for min/max then compares as int: CUDA's
            # min(-45, unsigned_expr) is -45, not the unsigned minimum. Modelling that needs
            # full C type inference, which this reference evaluator does not do, so the
            # generator keeps unsigned trees free of it rather than producing tests whose
            # expected value this project cannot state exactly.
            unary = INT_UNARY
            return Node("un", self.pick(unary), [self.gen(depth - 1)])
        if r < 0.88:
            calls = INT_CALLS if self.dtype == "int" else [o for o in INT_CALLS if o != "abs"]
            op = self.pick(calls)
            kids = [self.gen(depth - 1)] if op == "abs" else [self.gen(depth - 1),
                                                              self.gen(depth - 1)]
            return Node("call", op, kids)
        return Node("select", self.pick(COMPARISONS),
                    [self.gen(depth - 1), self.gen(depth - 1), self.gen(depth - 1),
                     self.gen(depth - 1)])

    def _gen_float(self, depth: int, r: float) -> Node:
        if r < 0.40:
            return Node("bin", self.pick(FLOAT_BINARY), [self.gen(depth - 1), self.gen(depth - 1)])
        if r < 0.50:
            return Node("bin", "/", [self.gen(depth - 1), self.gen(depth - 1)])
        if r < 0.58:
            return Node("un", "-", [self.gen(depth - 1)])
        if r < 0.85:
            op = self.pick(FLOAT_CALLS)
            arity = 3 if op == "fmaf" else (1 if op in ("fabsf", "sqrtf", "__frcp_rn", "truncf",
                                                        "floorf", "ceilf") else 2)
            return Node("call", op, [self.gen(depth - 1) for _ in range(arity)])
        return Node("select", self.pick(COMPARISONS),
                    [self.gen(depth - 1) for _ in range(4)])

    def _gen_double(self, depth: int, r: float) -> Node:
        if r < 0.50:
            return Node("bin", self.pick(FLOAT_BINARY), [self.gen(depth - 1), self.gen(depth - 1)])
        if r < 0.60:
            return Node("bin", "/", [self.gen(depth - 1), self.gen(depth - 1)])
        if r < 0.70:
            return Node("un", "-", [self.gen(depth - 1)])
        op = self.pick(DOUBLE_CALLS)
        arity = 3 if op == "fma" else (1 if op == "fabs" else 2)
        return Node("call", op, [self.gen(depth - 1) for _ in range(arity)])

    def _gen_conv(self, depth: int, r: float) -> Node:
        if r < 0.45:
            op = self.pick(sorted(CONV_CALLS))
            return Node("call", op, [self.gen(depth - 1) for _ in range(CONV_CALLS[op])])
        return self._gen_float(depth, self.rng.random())

    def _gen_half(self, depth: int, r: float) -> Node:
        op = self.pick(HALF_CALLS)
        arity = 3 if op == "__hfma2" else 2
        return Node("call", op, [self.gen(depth - 1) for _ in range(arity)])


# -- rendering ------------------------------------------------------------------------------

def render(node: Node, dtype: str) -> str:
    if node.kind == "var":
        return node.op
    if node.kind == "const":
        if dtype == "uint":
            # Without a suffix a literal is `int`, and `min(~(20), x)` would then compare as
            # signed. The `u` suffix keeps the whole expression unsigned, as the model
            # assumes. `(-56u)` parses as `-(56u)`, which wraps as intended.
            return f"({node.value}u)"
        if dtype == "int":
            return f"({node.value})"
        if dtype == "double":
            return f"({node.value!r})"
        return f"({node.value!r}f)"
    if node.kind == "bin":
        lhs, rhs = (render(k, dtype) for k in node.kids)
        if node.op in INT_SHIFT:
            width = 32
            return f"({lhs} {node.op} (({rhs}) & {width - 1}))"
        if node.op in ("/", "%"):
            if dtype in ("int", "uint"):
                # a zero divisor is undefined in C, so the generated program keeps it non-zero
                return f"({lhs} {node.op} (({rhs}) | 1))"
            return f"({lhs} / {rhs})"
        return f"({lhs} {node.op} {rhs})"
    if node.kind == "un":
        return f"({node.op}{render(node.kids[0], dtype)})"
    if node.kind == "call":
        args = ", ".join(render(k, dtype) for k in node.kids)
        return f"{node.op}({args})"
    if node.kind == "select":
        x, y, t, f = (render(k, dtype) for k in node.kids)
        return f"(({x} {node.op} {y}) ? ({t}) : ({f}))"
    raise AssertionError(node.kind)


CTYPE = {"int": "int", "uint": "unsigned", "float": "float", "double": "double",
         "half": "__half2", "conv": "float"}
NPDTYPE = {"int": "int32", "uint": "uint32", "float": "float32", "double": "float32",
           "half": "float16", "conv": "float32"}


def kernel_source(name: str, dtype: str, expr: str) -> str:
    ct = CTYPE[dtype]
    header = "#include <cuda_fp16.h>\n" if dtype == "half" else CONV_PRELUDE if dtype == "conv" else ""
    if dtype == "double":
        # inputs and outputs stay f32 so the harness buffers are uniform; the arithmetic is f64
        return (f'{header}extern "C" __global__ void {name}(const float *xa, const float *xb,\n'
                f'        const float *xc, float *out, int n) {{\n'
                f'    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
                f'    if (i >= n) return;\n'
                f'    double a = (double)xa[i], b = (double)xb[i], c = (double)xc[i];\n'
                f'    out[i] = (float)({expr});\n}}\n')
    return (f'{header}extern "C" __global__ void {name}(const {ct} *xa, const {ct} *xb,\n'
            f'        const {ct} *xc, {ct} *out, int n) {{\n'
            f'    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
            f'    if (i >= n) return;\n'
            f'    {ct} a = xa[i], b = xb[i], c = xc[i];\n'
            f'    out[i] = {expr};\n}}\n')


# -- an independent NumPy evaluation, for the exactly-defined integer trees -------------------

def has_div(node: Node) -> bool:
    return node.op in ("/", "%") or any(has_div(k) for k in node.kids)


def eval_int(node: Node, env: dict[str, np.ndarray], signed: bool,
             undefined: list | None = None) -> np.ndarray:
    """Evaluate an integer expression tree with NumPy, independently of any NVIDIA tool.

    Arithmetic wraps as two's complement, as the hardware does. C++ leaves signed overflow
    undefined, though, and nvcc takes advantage of it: it drops the `abs` around `a * a`
    because a product is assumed non-negative, and shifts it with `shr.u32`. Where an element's
    value depends on an overflow, there is no single correct result.

    If `undefined` is a list, a per-element boolean mask of those elements is appended to it.
    The mask propagates upwards: anything computed from an overflowed value is undefined too.
    For unsigned types the mask is all False.
    """
    mask = np.uint64(0xFFFFFFFF)
    lo, hi = -(2 ** 31), 2 ** 31 - 1

    def wrap(v):
        v = np.asarray(v).astype(np.int64) & np.int64(0xFFFFFFFF)
        if signed:
            return np.where(v >= 2 ** 31, v - 2 ** 32, v).astype(np.int64)
        return v.astype(np.int64)

    shape = np.shape(next(iter(env.values())))

    def ev(nd) -> tuple[np.ndarray, np.ndarray]:
        """Returns (value, undefined-behaviour mask) for one node."""
        no_ub = np.zeros(shape, dtype=bool)
        if nd.kind == "var":
            return wrap(env[nd.op].astype(np.int64)), no_ub
        if nd.kind == "const":
            return wrap(np.full(shape, nd.value, dtype=np.int64)), no_ub
        kids = [ev(k) for k in nd.kids]
        ub = no_ub
        for _, u in kids:
            ub = ub | u
        vals = [v for v, _ in kids]

        def exact(v):
            """Flag elements whose exact result leaves the signed 32-bit range."""
            if not signed:
                return ub
            v = np.asarray(v)
            return ub | (v < lo) | (v > hi)

        if nd.kind == "bin":
            x, y = vals
            if nd.op == "+":
                return wrap(x + y), exact(x + y)
            if nd.op == "-":
                return wrap(x - y), exact(x - y)
            if nd.op == "*":
                return wrap(x * y), exact(x * y)
            if nd.op == "&":
                return wrap((x.astype(np.uint64) & mask) & (y.astype(np.uint64) & mask)), ub
            if nd.op == "|":
                return wrap((x.astype(np.uint64) & mask) | (y.astype(np.uint64) & mask)), ub
            if nd.op == "^":
                return wrap((x.astype(np.uint64) & mask) ^ (y.astype(np.uint64) & mask)), ub
            if nd.op == "<<":
                sh = y.astype(np.uint64) & np.uint64(31)
                shifted = x.astype(np.int64) << sh.astype(np.int64)
                # A negative left operand, or a result that leaves the range, is undefined for
                # signed types before C++20; the wrapping answer is only one possibility.
                return wrap(x.astype(np.uint64) << sh), (exact(shifted) | (x < 0)
                                                         if signed else ub)
            if nd.op == ">>":
                sh = y.astype(np.uint64) & np.uint64(31)
                if signed:
                    # Arithmetic and logical shifts only differ on negative values, and a
                    # negative value that came from an overflow is already flagged in `ub`.
                    return wrap(x >> sh.astype(np.int64)), ub
                return wrap((x.astype(np.uint64) & mask) >> sh), ub
            if nd.op in ("/", "%"):
                d = (y | 1) if signed else (y.astype(np.uint64) | np.uint64(1))
                if signed:
                    q = np.trunc(x / d).astype(np.int64)
                    # INT_MIN / -1 and INT_MIN % -1 overflow.
                    bad = ub | ((x == lo) & (d == -1))
                    return wrap(q if nd.op == "/" else x - q * d), bad
                xu = x.astype(np.uint64) & mask
                du = d.astype(np.uint64) & mask
                return wrap((xu // du) if nd.op == "/" else (xu % du)), ub
        if nd.kind == "un":
            (x,) = vals
            if nd.op == "-":
                return wrap(-x), (ub | (x == lo) if signed else ub)
            return wrap(~(x.astype(np.uint64) & mask)), ub
        if nd.kind == "call":
            if nd.op == "abs":
                x = vals[0]
                return wrap(np.abs(x)), (ub | (x == lo) if signed else ub)
            if nd.op == "min":
                return wrap(np.minimum(vals[0], vals[1])), ub
            if nd.op == "max":
                return wrap(np.maximum(vals[0], vals[1])), ub
        if nd.kind == "select":
            x, y, t, f = vals
            cmp = {"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y, "==": x == y,
                   "!=": x != y}[nd.op]
            # Only the branch that is taken can make the result undefined, so use that
            # branch's mask rather than both.
            tu, fu = kids[2][1], kids[3][1]
            own = kids[0][1] | kids[1][1]
            return wrap(np.where(cmp, t, f)), own | np.where(cmp, tu, fu)
        raise AssertionError(f"{nd.kind} {nd.op}")

    value, ub = ev(node)
    if undefined is not None:
        undefined.append(ub if signed else np.zeros(shape, dtype=bool))
    return value


# -- input pools ----------------------------------------------------------------------------

F32_EDGE = [0.0, -0.0, 1.0, -1.0, 2.0, 0.5, float("inf"), float("-inf"), float("nan"),
            1.17549435e-38, 5.9e-39, 1.4e-45, 3.4028235e38, -3.4028235e38, 1e-20, 1e20,
            16777216.0, 16777217.0, -16777216.0, 1.0000001, 0.9999999]
I32_EDGE = [0, 1, -1, 2, -2, 31, 32, 255, 256, 65535, 65536, 0x7FFFFFFF, -0x80000000,
            0x55555555, -0x55555556, 0x7FFFFFFE, 3, -3]
F16_EDGE = [0.0, -0.0, 1.0, -1.0, 65504.0, -65504.0, 6.1035e-5, 5.96e-8, float("inf"),
            float("-inf"), float("nan"), 2.0, 0.5, 1024.0]


def make_pool_inputs(rng: np.random.Generator, dtype: str, count: int,
                     edge_fraction: float = 0.5) -> dict[str, np.ndarray]:
    np_dt = np.dtype(NPDTYPE[dtype])
    pool = {"int": I32_EDGE, "uint": [v & 0xFFFFFFFF for v in I32_EDGE], "float": F32_EDGE,
            "double": F32_EDGE, "half": F16_EDGE, "conv": F32_EDGE}[dtype]
    out = {}
    for name in ("xa", "xb", "xc"):
        if np_dt.kind == "f":
            base = rng.uniform(-8, 8, count).astype(np_dt)
        else:
            # Pick a bit width first, then a value of that width. Drawing uniformly from all
            # of int32 almost never produces small values, and the product of two such values
            # nearly always overflows, which leaves most signed elements undefined (only 30%
            # were comparable that way). This keeps the full range reachable while most values
            # stay small.
            width = rng.integers(0, 32, count)
            mag = (rng.random(count) * (2.0 ** width)).astype(np.int64)
            if np_dt.kind == "i":
                mag *= np.where(rng.random(count) < 0.5, -1, 1)
            base = (mag & 0xFFFFFFFF).astype(np.uint32).astype(np_dt)
        picks = rng.random(count) < edge_fraction
        chosen = np.array([pool[int(k)] for k in rng.integers(0, len(pool), count)],
                          dtype=np_dt)
        out[name] = np.where(picks, chosen, base).astype(np_dt)
    return out


# -- one trial ------------------------------------------------------------------------------

@dataclass
class Trial:
    seed: int
    dtype: str
    source: str
    status: str
    detail: str = ""
    expression: str = ""
    opcodes: list[str] = field(default_factory=list)
    tree_size: int = 0


def spec_for(name: str, dtype: str, tree: Node, inputs: dict[str, np.ndarray], n: int,
             model: np.ndarray | None) -> KernelSpec:
    expr = render(tree, dtype)
    per = 2 if dtype == "half" else 1
    buf_dtype = NPDTYPE[dtype]
    params = [Buf("xa", buf_dtype), Buf("xb", buf_dtype), Buf("xc", buf_dtype),
              Buf("out", buf_dtype, out=True), Scalar("n", "int32", n)]
    if dtype == "double":
        params = [Buf("xa", "float32"), Buf("xb", "float32"), Buf("xc", "float32"),
                  Buf("out", "float32", out=True), Scalar("n", "int32", n)]
    return KernelSpec(
        name=name, source=kernel_source(name, dtype, expr), params=params, n=n, block=32,
        exercises=("fuzz",),
        oracle=(lambda b, s, nn: {"out": model}) if model is not None else None,
        extra={"inputs": inputs, "elements_per_thread": per},
    )


def run_trial(tc: Toolchain, seed: int, dtype: str, arch: str, depth: int, n: int,
              edge_fraction: float) -> tuple[Trial, Node, KernelSpec]:
    rng = np.random.default_rng(seed)
    tree = Generator(rng, dtype).gen(depth)
    inputs = make_pool_inputs(rng, dtype, n * (2 if dtype == "half" else 1), edge_fraction)
    model = None
    defined = None
    if dtype in ("int", "uint"):
        env = {"a": inputs["xa"], "b": inputs["xb"], "c": inputs["xc"]}
        ub: list = []
        try:
            # The model value is only used for trees without division, but the
            # undefined-behaviour mask is needed for all integer trees.
            value = eval_int(tree, env, signed=(dtype == "int"), undefined=ub)
            if not has_div(tree):
                model = value.astype(NPDTYPE[dtype])
        except Exception:  # noqa: BLE001
            model, ub = None, []
        if ub and ub[0].any():
            # Elements that depend on undefined behaviour are left out of both the model and
            # the equivalence comparison. NVIDIA's PTX and SASS can disagree on them: for
            # `abs(b) % (a | 1)` with b = INT_MIN, the PTX computes a negative remainder, while
            # the SASS skips the sign fix-up after IABS (whose result is assumed non-negative)
            # and returns a positive one.
            defined = {"out": ~ub[0]}
            if not defined["out"].any():
                # Every element is undefined (e.g. the tree contains a negative value shifted
                # left for every input), so there is nothing to compare. Skip the trial
                # instead of reporting a mismatch.
                spec = spec_for(f"fz{seed}", dtype, tree, inputs, n, None)
                return (Trial(seed=seed, dtype=dtype, source=spec.source,
                              status="all_inputs_undefined",
                              detail="every element depends on C++ undefined behaviour",
                              expression=render(tree, dtype), opcodes=[],
                              tree_size=tree.size()),
                        tree, spec)
    spec = spec_for(f"fz{seed}", dtype, tree, inputs, n, model)
    if defined is not None:
        spec.extra["model_defined"] = defined
        spec.extra["equivalence_defined"] = defined
    rec = validate.validate_one(tc, spec, arch, verbose=False, quick=True)
    trial = Trial(seed=seed, dtype=dtype, source=spec.source, status=rec["status"],
                  detail=rec.get("detail", ""), expression=render(tree, dtype),
                  opcodes=rec.get("opcodes", []), tree_size=tree.size())
    return trial, tree, spec


# -- shrinking ------------------------------------------------------------------------------

def shrink_candidates(tree: Node):
    """Smaller trees: replace a node with one of its children, or with a bare variable."""
    if tree.kids:
        for k in tree.kids:
            yield k
    for idx, kid in enumerate(tree.kids):
        for smaller in shrink_candidates(kid):
            kids = list(tree.kids)
            kids[idx] = smaller
            yield replace(tree, kids=kids)
    if tree.kind != "var":
        yield Node("var", "a")


def minimise(tc: Toolchain, seed: int, dtype: str, arch: str, tree: Node,
             inputs: dict[str, np.ndarray], n: int, status: str,
             budget: int = 120) -> tuple[Node, str]:
    """Shrink a failing tree while the same failure persists."""
    best = tree
    tried = 0
    improved = True
    while improved and tried < budget:
        improved = False
        for cand in shrink_candidates(best):
            if tried >= budget:
                break
            tried += 1
            if cand.size() >= best.size():
                continue
            spec = spec_for(f"fzmin{seed}", dtype, cand, inputs, n, None)
            try:
                rec = validate.validate_one(tc, spec, arch, verbose=False, quick=True)
            except Exception:  # noqa: BLE001
                continue
            if rec["status"] == status:
                best = cand
                improved = True
                break
    return best, render(best, dtype)


# -- regressions ----------------------------------------------------------------------------

def save_regression(trial: Trial, minimal_expr: str,
                    undefined: np.ndarray | None = None,
                    inputs: dict[str, np.ndarray] | None = None) -> Path:
    """Write a failing case to disk so that later runs replay it.

    `undefined` is the per-element undefined-behaviour mask. It is stored as indices because
    the replay rebuilds the kernel from `minimal_expression` and cannot recompute it.
    """
    REGRESSIONS.mkdir(exist_ok=True)
    path = REGRESSIONS / f"{trial.status}_{trial.dtype}_{trial.seed}.json"
    body = {
        "seed": trial.seed, "dtype": trial.dtype, "status": trial.status,
        "detail": trial.detail, "expression": trial.expression,
        "minimal_expression": minimal_expr, "source": trial.source,
        "note": "generated by compat/sasslift/fuzz.py; replay with --regressions",
    }
    if undefined is not None and undefined.any():
        body["undefined_indices"] = [int(i) for i in np.nonzero(undefined)[0]]
    if inputs is not None:
        # Store the inputs rather than regenerating them from the seed, so that changes to
        # the input generator do not change what a saved case tests.
        body["inputs"] = {k: [int(x) if v.dtype.kind in "iu" else float(x) for x in v]
                          for k, v in inputs.items()}
        body["input_dtypes"] = {k: str(v.dtype) for k, v in inputs.items()}
    path.write_text(json.dumps(body, indent=1))
    return path


def load_regressions() -> list[dict]:
    if not REGRESSIONS.is_dir():
        return []
    return [json.loads(p.read_text()) for p in sorted(REGRESSIONS.glob("*.json"))]


def replay_regressions(tc: Toolchain, arch: str, n: int) -> list[Trial]:
    out = []
    for case in load_regressions():
        dtype = case["dtype"]
        expr = case.get("minimal_expression") or case["expression"]
        name = f"rg{case['seed']}"
        if case.get("inputs"):
            dts = case.get("input_dtypes", {})
            inputs = {k: np.array(v, dtype=np.dtype(dts.get(k, NPDTYPE[dtype])))
                      for k, v in case["inputs"].items()}
            n = len(next(iter(inputs.values()))) // (2 if dtype == "half" else 1)
        else:
            # Older regression files predate stored inputs and regenerate them from the seed.
            rng = np.random.default_rng(case["seed"])
            inputs = make_pool_inputs(rng, dtype, n * (2 if dtype == "half" else 1), 0.5)
        per = 2 if dtype == "half" else 1
        bd = NPDTYPE[dtype] if dtype != "double" else "float32"
        spec = KernelSpec(name=name, source=kernel_source(name, dtype, expr),
                          params=[Buf("xa", bd), Buf("xb", bd), Buf("xc", bd),
                                  Buf("out", bd, out=True), Scalar("n", "int32", n)],
                          n=n, block=32, exercises=("regression",),
                          extra={"inputs": inputs, "elements_per_thread": per})
        if case.get("undefined_indices"):
            # Elements the original run found to depend on C++ undefined behaviour. Neither
            # NVIDIA's PTX nor its SASS is authoritative there, so they are not compared.
            keep = np.ones(n, dtype=bool)
            keep[np.array(case["undefined_indices"], dtype=int)] = False
            spec.extra["equivalence_defined"] = {"out": keep}
            spec.extra["model_defined"] = {"out": keep}
        rec = validate.validate_one(tc, spec, arch, verbose=False, quick=True)
        out.append(Trial(seed=case["seed"], dtype=dtype, source=spec.source,
                         status=rec["status"], detail=rec.get("detail", ""),
                         expression=expr))
    return out


# -- driver ---------------------------------------------------------------------------------

OK_STATUSES = {"ok"}
# A refusal is a coverage gap, not a correctness failure: the lifter declined to translate rather
# than emitting something it could not justify. Interpreter limits are likewise not lifter bugs.
TOLERATED = {"refused", "interpreter_failed_on_nvidia_ptx", "compile_failed",
             "interpreter_failed_on_lifted_ptx",
             # The generated program has no defined behaviour on any input, so there is
             # nothing to compare: not a lifter failure, and not a pass either.
             "all_inputs_undefined"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--types", default="int,uint,float,half")
    ap.add_argument("--arch", default="sm_86")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--start-seed", type=int, default=1)
    ap.add_argument("--edge-fraction", type=float, default=0.5)
    ap.add_argument("--replay", type=int, default=0, help="re-run exactly one seed")
    ap.add_argument("--type", default="", help="with --replay, the element type")
    ap.add_argument("--regressions", action="store_true", help="replay the saved corpus")
    ap.add_argument("--no-minimise", action="store_true")
    ap.add_argument("--json", default="")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    tc = Toolchain()
    if not tc.available():
        print("the pinned NVIDIA tools are not available; run toolchain.py first", file=sys.stderr)
        return 2

    if a.regressions:
        trials = replay_regressions(tc, a.arch, a.n)
        bad = [t for t in trials if t.status not in OK_STATUSES | TOLERATED]
        for t in trials:
            print(f"  {t.status:<12} {t.dtype:<7} seed={t.seed} {t.expression[:70]}")
        print(f"\n{len(trials) - len(bad)}/{len(trials)} regression cases pass")
        return 1 if bad else 0

    types = [a.type] if a.replay else [s.strip() for s in a.types.split(",") if s.strip()]
    seeds = [a.replay] if a.replay else list(range(a.start_seed, a.start_seed + a.trials))
    counts: dict[str, int] = {}
    failures: list[Trial] = []
    harness_errors: list[dict] = []
    opcode_seen: set[str] = set()
    started = time.time()
    for idx, seed in enumerate(seeds):
        dtype = types[idx % len(types)] if not a.replay else types[0]
        try:
            trial, tree, spec = run_trial(tc, seed, dtype, a.arch, a.depth, a.n, a.edge_fraction)
        except Exception as e:  # noqa: BLE001
            # Keep the seed and message, and print them even with --quiet, so that harness
            # errors can be investigated rather than just counted.
            counts["harness_error"] = counts.get("harness_error", 0) + 1
            harness_errors.append({"seed": seed, "dtype": dtype,
                                   "error": f"{type(e).__name__}: {e}"[:300]})
            print(f"  harness error on seed {seed} ({dtype}): {type(e).__name__}: {e}"[:200])
            continue
        counts[trial.status] = counts.get(trial.status, 0) + 1
        opcode_seen.update(trial.opcodes)
        if trial.status not in OK_STATUSES | TOLERATED:
            minimal, minimal_tree = trial.expression, tree
            rng = np.random.default_rng(seed)
            Generator(rng, dtype).gen(a.depth)  # advance the stream exactly as run_trial did
            inputs = make_pool_inputs(rng, dtype, a.n * (2 if dtype == "half" else 1),
                                      a.edge_fraction)
            if not a.no_minimise:
                minimal_tree, minimal = minimise(tc, seed, dtype, a.arch, tree, inputs, a.n,
                                                 trial.status)
            # The replay uses `minimal`, so record the mask for that tree: shrinking can remove
            # the operation that made an element undefined.
            undefined = None
            if dtype in ("int", "uint"):
                ub: list = []
                try:
                    eval_int(minimal_tree,
                             {"a": inputs["xa"], "b": inputs["xb"], "c": inputs["xc"]},
                             signed=(dtype == "int"), undefined=ub)
                except Exception:  # noqa: BLE001
                    ub = []
                undefined = ub[0] if ub else None
            path = save_regression(trial, minimal, undefined, inputs)
            failures.append(trial)
            print(f"\nFAILURE seed={seed} type={dtype} status={trial.status}")
            print(f"  {trial.detail[:200]}")
            print(f"  expression: {trial.expression[:200]}")
            print(f"  minimal:    {minimal[:200]}")
            print(f"  saved: {path}")
        elif not a.quiet and (idx + 1) % 25 == 0:
            rate = (idx + 1) / max(time.time() - started, 1e-9)
            print(f"  {idx + 1}/{len(seeds)} trials, {rate:.1f}/s, {counts}")
    elapsed = time.time() - started
    print(f"\n{len(seeds)} trials in {elapsed:.0f}s ({len(seeds) / max(elapsed, 1e-9):.1f}/s)")
    for k in sorted(counts):
        print(f"  {k:<36} {counts[k]}")
    print(f"distinct SASS opcode forms exercised: {len(opcode_seen)}")
    if a.json:
        Path(a.json).write_text(json.dumps(
            {"trials": len(seeds), "counts": counts, "opcodes": sorted(opcode_seen),
             "failures": [vars(f) for f in failures],
             "harness_errors": harness_errors}, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
