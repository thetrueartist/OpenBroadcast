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
