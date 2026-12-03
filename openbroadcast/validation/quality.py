"""Objective denoising quality: known-SNR mixtures and reference-based scores.

There is no NVIDIA-hardware reference output for this project, so "demonstrably denoised" is
measured against ground truth instead: clean speech (compat/testdata/vctk_clean_48k.wav) plus
reproducible noise at a chosen SNR goes through NVIDIA's denoiser, and the output is scored
against the clean signal.

    python -m openbroadcast.validation.quality mix --noise pink --snr 5 --out mix.wav
    python -m openbroadcast.validation.quality score --clean compat/testdata/vctk_clean_48k.wav --noisy mix.wav --denoised out.wav

Scores: SI-SDR of the noisy input and of the denoised output (and the improvement), the noise floor
in speech pauses before/after, and the SI-SDR restricted to speech-active frames (speech
preservation). The denoised signal is aligned to the reference first (algorithmic latency).
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

SR = 48000


def _clean_path() -> Path:
    """The clean reference: in the installed app's bundle, else the checkout's compat/testdata."""
    import sys as _sys
    root = Path(getattr(_sys, "_MEIPASS", "")) if getattr(_sys, "frozen", False) else None
    for cand in ((root / "testdata" / "vctk_clean_48k.wav") if root else None,
                 Path(__file__).resolve().parents[2] / "compat" / "testdata" / "vctk_clean_48k.wav"):
        if cand is not None and cand.is_file():
            return cand
    return Path(__file__).resolve().parents[2] / "compat" / "testdata" / "vctk_clean_48k.wav"


CLEAN = _clean_path()


def read(path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SR, f"{path}: expected {SR} Hz"
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        return x.reshape(-1, w.getnchannels()).mean(axis=1) if w.getnchannels() > 1 else x


def write(path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def noise(kind: str, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "white":
        return rng.standard_normal(n).astype(np.float32)
    if kind == "pink":
        spec = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / SR)
        spec[1:] /= np.sqrt(f[1:])
        spec[0] = 0
        return np.fft.irfft(spec, n).astype(np.float32)
    if kind == "fan":
        t = np.arange(n) / SR
        hum = sum(np.sin(2 * np.pi * 50 * k * t + k) / k for k in range(1, 8))
        spec = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / SR)
        spec *= 1 / (1 + (f / 800) ** 2)
        broad = np.fft.irfft(spec, n)
        x = 0.4 * hum / np.std(hum) + broad / np.std(broad)
        return x.astype(np.float32)
    raise ValueError(kind)


def mix(clean: np.ndarray, kind: str, snr_db: float, seed: int = 0) -> np.ndarray:
    nz = noise(kind, len(clean), seed)
    p_s, p_n = np.mean(clean ** 2), np.mean(nz ** 2)
    nz *= np.sqrt(p_s / (p_n * 10 ** (snr_db / 10)))
    out = clean + nz
    peak = np.max(np.abs(out))
    return (out / peak * 0.9 if peak > 0.9 else out).astype(np.float32)


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref = ref - ref.mean()
    est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    e = est - t
    return float(10 * np.log10((np.dot(t, t) + 1e-12) / (np.dot(e, e) + 1e-12)))


def align(ref: np.ndarray, est: np.ndarray, max_lag: int = 9600) -> np.ndarray:
    """Shift est so it lines up with ref (positive lag = est delayed)."""
    from scipy.signal import correlate
    n = min(len(ref), len(est))
    c = correlate(est[:n], ref[:n], mode="full", method="fft")
    lags = np.arange(-n + 1, n)
    keep = np.abs(lags) <= max_lag
    lag = int(lags[keep][np.argmax(c[keep])])
    if lag > 0:
        est = est[lag:]
    elif lag < 0:
        est = np.concatenate([np.zeros(-lag, est.dtype), est])
    m = min(len(ref), len(est))
    return est[:m], lag


def activity(clean: np.ndarray, frame: int = 480) -> np.ndarray:
    n = len(clean) // frame
    e = 10 * np.log10(np.mean(clean[:n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    return e > (e.max() - 35)


def score(clean: np.ndarray, noisy: np.ndarray, denoised: np.ndarray) -> dict:
    """The output and the input are each aligned with the clean speech before they are compared,
    so the improvement compares like with like. (A reverberant input is delayed by its room: scored
    unaligned, it made 1.1.6's report claim +37 dB for an output 1 dB better than its input.)"""
    n = min(len(clean), len(noisy))
    clean, noisy = clean[:n], noisy[:n]
    den, lag = align(clean, denoised)
    noisy_a, noisy_lag = align(clean, noisy)
    m = min(len(clean), len(den), len(noisy_a))
    clean_m, noisy_m, den = clean[:m], noisy_a[:m], den[:m]
    act = activity(clean_m)
    frame = 480
    k = len(act) * frame
    act_s = np.repeat(act, frame)[:k]
    pause = ~act_s
    floor = lambda x: float(10 * np.log10(np.mean(x[:k][pause] ** 2) + 1e-12)) if pause.any() else None  # noqa: E731
    rep = {
        "lag_samples": lag,
        "input_lag_samples": noisy_lag,
        "si_sdr_noisy_db": si_sdr(clean_m, noisy_m),
        "si_sdr_denoised_db": si_sdr(clean_m, den),
        "pause_floor_noisy_dbfs": floor(noisy_m),
        "pause_floor_denoised_dbfs": floor(den),
        "speech_si_sdr_denoised_db": si_sdr(clean_m[:k][act_s], den[:k][act_s]),
    }
    rep["si_sdr_improvement_db"] = rep["si_sdr_denoised_db"] - rep["si_sdr_noisy_db"]
    if rep["pause_floor_noisy_dbfs"] is not None:
        rep["pause_floor_reduction_db"] = rep["pause_floor_noisy_dbfs"] - rep["pause_floor_denoised_dbfs"]
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mix")
    m.add_argument("--clean", default=str(CLEAN))
    m.add_argument("--noise", default="pink", choices=["white", "pink", "fan"])
    m.add_argument("--snr", type=float, default=5.0)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--clean", default=str(CLEAN))
    s.add_argument("--noisy", required=True)
    s.add_argument("--denoised", required=True)
    s.add_argument("--json", default="")
    a = ap.parse_args()
    if a.cmd == "mix":
        write(a.out, mix(read(a.clean), a.noise, a.snr, a.seed))
        return 0
    rep = score(read(a.clean), read(a.noisy), read(a.denoised))
    text = json.dumps(rep, indent=1)
    print(text)
    if a.json:
        Path(a.json).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
