"""Procedurally generated speaker-test scenes (no bundled recordings)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve, lfilter

SR = 48000

SCENES = ["Typing", "Air conditioning", "Echo", "Fan & Echo", "Typing & Echo"]


def _voice(dur: float, seed: int = 7) -> np.ndarray:
    """Formant-synthesised speech-like phrase with natural pitch contour."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    f0 = 135 + 25 * np.sin(2 * np.pi * 0.45 * t) + 12 * np.sin(2 * np.pi * 3.1 * t + 1.0)
    phase = np.cumsum(f0 / SR)
    src = np.zeros(n)
    src[np.where(np.diff(np.floor(phase)) > 0)[0]] = 1.0
    src = lfilter([1], [1, -0.96], src)
    vowels = [(730, 1090, 2440), (270, 2290, 3010), (530, 1840, 2480), (300, 870, 2240), (660, 1720, 2410),
              (440, 1020, 2240), (390, 1990, 2550)]
    out = np.zeros(n)
    k = 0
    while k < n:
        seg = int(rng.uniform(0.09, 0.22) * SR)
        f = vowels[rng.integers(len(vowels))]
        y = src[k:k + seg].copy()
        for fr, bw in zip(f, (80, 100, 140)):
            r = np.exp(-np.pi * bw / SR)
            th = 2 * np.pi * fr / SR
            y = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
        # consonant bursts
        if rng.random() < 0.4:
            c = min(seg, int(0.03 * SR))
            y[:c] += rng.standard_normal(c) * 0.02 * np.hanning(c)
        out[k:k + seg] = y
        k += seg
    words = (uniform_filter1d((np.sin(2 * np.pi * 1.6 * t + np.sin(2 * np.pi * 0.3 * t)) > -0.35).astype(float),
                              int(0.03 * SR)))
    out *= words
    return (out / (np.abs(out).max() + 1e-9) * 0.45).astype(np.float32)


def _typing(n: int, rng) -> np.ndarray:
    x = np.zeros(n)
    pos = 0
    while pos < n - 2000:
        pos += int(rng.uniform(0.06, 0.25) * SR)
        if pos >= n - 2000:
            break
        L = int(0.012 * SR)
        click = rng.standard_normal(L) * np.exp(-np.arange(L) / (0.0018 * SR))
        x[pos:pos + L] += click * rng.uniform(0.5, 1.0)
    return lfilter([1, -0.9], [1], x)


def _hvac(n: int, rng) -> np.ndarray:
    w = rng.standard_normal(n)
    brown = lfilter([1], [1, -0.995], w)
    hum = sum(np.sin(2 * np.pi * f * np.arange(n) / SR) * a for f, a in ((60, 0.4), (120, 0.2), (180, 0.08)))
    return brown / (np.std(brown) + 1e-9) + hum


def _fan(n: int, rng) -> np.ndarray:
    w = lfilter([1], [1, -0.7], rng.standard_normal(n))
    mod = 1 + 0.15 * np.sin(2 * np.pi * 23 * np.arange(n) / SR)
    return w * mod


def _room(x: np.ndarray, rt60: float, rng) -> np.ndarray:
    L = int(rt60 * 1.2 * SR)
    t = np.arange(L) / SR
    rir = rng.standard_normal(L) * np.exp(-6.9 * t / rt60) * 0.35
    rir[:int(0.002 * SR)] = 0
    rir[0] = 1.0
    y = fftconvolve(x, rir)[:len(x)]
    return y / (np.abs(y).max() + 1e-9) * 0.45


def make_scene(name: str, dur: float = 8.0) -> np.ndarray:
    rng = np.random.default_rng(abs(hash(name)) % 2 ** 32)
    v = _voice(dur)
    n = len(v)
    lname = name.lower()
    if "echo" in lname:
        v = _room(v, 0.7, rng)
    noise = np.zeros(n)
    if "typing" in lname:
        noise += _typing(n, rng)
    if "air" in lname:
        noise += _hvac(n, rng)
    if "fan" in lname:
        noise += _fan(n, rng)
    if np.any(noise):
        noise *= np.sqrt(np.mean(v ** 2) / (np.mean(noise ** 2) + 1e-12)) / (10 ** (3 / 20))
    y = v + noise
    return (y / (np.abs(y).max() + 1e-9) * 0.7).astype(np.float32)
