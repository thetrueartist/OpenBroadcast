"""Synthetic room impulse responses for training.

Stochastic model: a direct impulse, sparse early reflections, and a diffuse
late tail made of band-limited decaying noise whose RT60 shrinks toward high
frequencies (air absorption). Returns (full RIR, target RIR) where the target
keeps the direct sound and the first ``EARLY_MS`` milliseconds.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from common import EARLY_MS, SR

_BANDS = [(None, 500), (500, 2000), (2000, 6000), (6000, None)]
_SOS = []
for lo, hi in _BANDS:
    if lo is None:
        _SOS.append(butter(4, hi, "lowpass", fs=SR, output="sos"))
    elif hi is None:
        _SOS.append(butter(4, lo, "highpass", fs=SR, output="sos"))
    else:
        _SOS.append(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"))


def random_rir(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    rt60 = float(rng.uniform(0.2, 1.3))
    length = int(min(1.6 * rt60, 1.5) * SR)
    t = np.arange(length) / SR
    rir = np.zeros(length, np.float64)
    d0 = int(rng.uniform(0.0005, 0.004) * SR)  # source-mic distance delay
    rir[d0] = 1.0
    # early reflections
    for _ in range(int(rng.integers(4, 18))):
        dt = rng.uniform(0.001, EARLY_MS / 1000.0)
        k = d0 + int(dt * SR)
        if k < length:
            rir[k] += rng.choice([-1, 1]) * rng.uniform(0.15, 0.7) * np.exp(-dt / 0.03)
    # diffuse late tail, per-band RT60 (high frequencies decay faster)
    onset = d0 + int(rng.uniform(0.005, 0.025) * SR)
    tail = np.zeros(length)
    noise = rng.standard_normal(length)
    for sos, factor in zip(_SOS, (1.1, 1.0, 0.8, 0.55)):
        band = sosfilt(sos, noise)
        tail += band * np.exp(-6.9 * t / max(0.08, rt60 * factor))
    ramp = np.clip((np.arange(length) - onset) / (0.01 * SR), 0.0, 1.0)
    tail *= ramp
    # direct-to-reverberant ratio
    drr_db = rng.uniform(-6.0, 14.0)
    e_direct = 1.0
    e_tail = float(np.sum(tail ** 2)) + 1e-12
    tail *= np.sqrt(e_direct / e_tail / (10 ** (drr_db / 10)))
    rir += tail
    # target: direct + first EARLY_MS of the room with a short fade
    cut = d0 + int(EARLY_MS / 1000.0 * SR)
    fade = int(0.005 * SR)
    win = np.ones(length)
    win[cut:cut + fade] = np.linspace(1, 0, min(fade, max(0, length - cut)))
    win[cut + fade:] = 0
    target = rir * win
    peak = np.max(np.abs(rir))
    return (rir / peak).astype(np.float32), (target / peak).astype(np.float32)
