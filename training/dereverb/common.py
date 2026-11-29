"""Shared definitions for the room-echo (dereverberation) model.

The model runs on the same STFT as the app's audio engine (48 kHz, 960-point
Vorbis window, 480-sample hop) and predicts one gain per ERB band, applied to
the reverberant spectrum with one frame of look-ahead (10 ms).
"""
from __future__ import annotations

import math

import numpy as np

SR = 48000
N_FFT = 960
HOP = 480
BINS = N_FFT // 2 + 1
N_BANDS = 64
HIDDEN = 128
LAYERS = 2
NORM_ALPHA = 0.99
LOOKAHEAD = 1  # frames
EARLY_MS = 50.0  # the target keeps the direct sound plus this much of the room


def _freq2erb(f):
    return 9.265 * math.log1p(f / (24.7 * 9.265))


def _erb2freq(e):
    return 24.7 * 9.265 * (math.exp(e / 9.265) - 1.0)


def band_widths(n_bands: int = N_BANDS) -> np.ndarray:
    """ERB-spaced band widths (in FFT bins) covering all 481 bins, >= 1 bin each."""
    lo, hi = _freq2erb(0.0), _freq2erb(SR / 2)
    edges = [int(round(_erb2freq(lo + (hi - lo) * i / n_bands) / (SR / N_FFT))) for i in range(n_bands + 1)]
    widths = []
    prev = 0
    for e in edges[1:]:
        w = max(1, e - prev)
        widths.append(w)
        prev += w
    widths[-1] += BINS - sum(widths)
    # if rounding overshot, take bins back from the widest bands
    while sum(widths) > BINS:
        i = int(np.argmax(widths))
        widths[i] -= 1
    assert sum(widths) == BINS and min(widths) >= 1
    return np.asarray(widths, np.int64)


def band_index() -> np.ndarray:
    return np.repeat(np.arange(N_BANDS), band_widths())


def vorbis_window(n: int = N_FFT) -> np.ndarray:
    h = n // 2
    i = np.arange(n, dtype=np.float64)
    s = np.sin(0.5 * np.pi * (i + 0.5) / h)
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)
