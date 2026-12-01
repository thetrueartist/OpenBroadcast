"""Fused multiply-add with a single rounding, on any Python version.

math.fma only exists from Python 3.13, and it raises on invalid operations and overflow
where IEEE 754 returns a NaN or an infinity. fma() here never raises and returns the IEEE
result. Finite inputs are summed exactly as fractions and rounded once by int division,
which Python rounds correctly (to nearest, ties to even, including subnormals).
"""
from __future__ import annotations

import math
from fractions import Fraction

_native = getattr(math, "fma", None)


def fma(x: float, y: float, z: float) -> float:
    """x * y + z rounded once to float64, with IEEE 754 special cases."""
    if _native is not None:
        try:
            return _native(x, y, z)
        except (ValueError, OverflowError):
            pass
    return exact_fma(x, y, z)


def exact_fma(x: float, y: float, z: float) -> float:
    """The portable implementation behind fma(). Public so tests can compare it with math.fma."""
    if not (math.isfinite(x) and math.isfinite(y)):
        # inf * 0 and inf - inf give NaN, NaN propagates, and an infinite product
        # dominates any finite z: plain float arithmetic already gets all of these right.
        return x * y + z
    if not math.isfinite(z):
        # The exact product is finite, so z decides. Computing x * y first could overflow
        # to an infinity of the opposite sign and turn the answer into a NaN.
        return z
    exact = Fraction(x) * Fraction(y) + Fraction(z)
    if exact == 0:
        if x == 0 or y == 0:
            # Both terms are zeros, and adding signed zeros in float is exact.
            return x * y + z
        return 0.0                  # an exact cancellation is +0 when rounding to nearest
    try:
        return exact.numerator / exact.denominator
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


# -- exact rounding of a rational to binary32 or binary64 --------------------------------------

import struct  # noqa: E402
import sys  # noqa: E402

F32_MAX = float.fromhex("0x1.fffffep+127")
_HALF_ULP_AT_MAX = {"f32": Fraction(2) ** 103, "f64": Fraction(2) ** 970}


def to_f32(x: float) -> float:
    """Round a double to the nearest binary32 value (ties to even), overflowing to infinity."""
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f32_next(v: float, up: bool) -> float:
    """The adjacent binary32 value towards +inf (up) or -inf."""
    if math.isnan(v) or v == (math.inf if up else -math.inf):
        return v
    if v == 0:
        return float.fromhex("0x1p-149") if up else -float.fromhex("0x1p-149")
    b = struct.unpack("<I", struct.pack("<f", v))[0]
    b = b + 1 if (v > 0) == up else b - 1
    return struct.unpack("<f", struct.pack("<I", b))[0]


def is_f32_midpoint(d: float) -> bool:
    """Whether a double lies exactly halfway between two adjacent binary32 values, the one case
    where rounding an exact result to double and then to float can differ from rounding once."""
    n = to_f32(d)
    if n == d or not math.isfinite(n):
        return False
    other = f32_next(n, d > n)
    return d * 2 == n + other  # all three have few enough bits for this to be exact


def round_to(q: Fraction, ty: str, mode: str = "rn") -> float:
    """A non-zero exact rational rounded once to binary32 ("f32") or binary64 ("f64") under
    rn, rz, rm or rp, with IEEE overflow (to infinity or to the largest finite value)."""
    if q == 0:
        raise ValueError("the sign of an exact zero depends on the operation")
    big = Fraction(F32_MAX if ty == "f32" else sys.float_info.max)
    if mode == "rz":
        mode = "rm" if q > 0 else "rp"
    if abs(q) > big:
        sign = 1.0 if q > 0 else -1.0
        towards_inf = (mode == "rp" and q > 0) or (mode == "rm" and q < 0) or (
            mode == "rn" and abs(q) >= big + _HALF_ULP_AT_MAX[ty])
        return sign * math.inf if towards_inf else sign * float(big)
    if ty == "f64":
        n = float(q)  # correctly rounded to nearest
        cands = [math.nextafter(n, -math.inf), n, math.nextafter(n, math.inf)]
    else:
        n = to_f32(float(q))
        cands = [f32_next(n, False), n, f32_next(n, True)]
    cands = [c for c in cands if math.isfinite(c)]
    if mode == "rp":
        return min((c for c in cands if Fraction(c) >= q), key=Fraction)
    if mode == "rm":
        return max((c for c in cands if Fraction(c) <= q), key=Fraction)
    best = min(abs(Fraction(c) - q) for c in cands)
    ties = [c for c in cands if abs(Fraction(c) - q) == best]
    if len(ties) == 1:
        return ties[0]
    fmt, width = ("<f", "<I") if ty == "f32" else ("<d", "<Q")
    return next(c for c in ties if struct.unpack(width, struct.pack(fmt, c))[0] % 2 == 0)
