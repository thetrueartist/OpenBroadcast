"""DeepFilterNet3 real-time inference (48 kHz, 10 ms hop) on ONNX Runtime.

This is a NumPy port of the libDF / ``DfTract`` streaming pipeline:

* Vorbis-windowed 960-point STFT with a 480-sample hop
* 32-band ERB log-power features with exponential mean normalisation
* 96-bin complex features with exponential unit normalisation
* three streaming ONNX graphs (encoder, ERB decoder, deep-filter decoder) that
  carry GRU state explicitly and take real history frames for their causal
  convolutions
* ERB gain + order-5 deep filtering with 2 frames of look-ahead
* attenuation limit, which is how the effect's *strength* slider is applied

The ONNX graphs are the streaming conversion of the official DeepFilterNet3
export (MIT / Apache-2.0).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

SR = 48000
FFT_SIZE = 960
HOP = 480
NB_ERB = 32
NB_DF = 96
FREQ_BINS = FFT_SIZE // 2 + 1
DF_ORDER = 5
DF_LOOKAHEAD = 2
CONV_LOOKAHEAD = 2
MIN_NB_ERB_FREQS = 2
NORM_TAU = 1.0
LSNR_MIN = -15.0
LSNR_MAX = 35.0
# libDF real-time thresholds
MIN_DB_THRESH = -10.0

# History each streaming graph needs (frames, including the current one)
ENC_HISTORY = 3  # first encoder convs use a 3-frame time kernel
DF_HISTORY = 5  # deep-filter pathway conv uses a 5-frame time kernel


def _freq2erb(f: float) -> float:
    return 9.265 * math.log1p(f / (24.7 * 9.265))


def _erb2freq(e: float) -> float:
    return 24.7 * 9.265 * (math.exp(e / 9.265) - 1.0)


def erb_band_widths(sr: int = SR, fft_size: int = FFT_SIZE, nb_bands: int = NB_ERB,
                    min_nb_freqs: int = MIN_NB_ERB_FREQS) -> np.ndarray:
    """Port of libDF ``erb_fb``: number of FFT bins in each ERB band."""
    nyq = sr // 2
    freq_width = sr / fft_size
    erb_low = _freq2erb(0.0)
    erb_high = _freq2erb(float(nyq))
    step = (erb_high - erb_low) / nb_bands
    widths = [0] * nb_bands
    prev_freq = 0
    freq_over = 0
    for i in range(1, nb_bands + 1):
        f = _erb2freq(erb_low + i * step)
        fb = int(round(f / freq_width))
        nb = fb - prev_freq - freq_over
        if nb < min_nb_freqs:
            freq_over = min_nb_freqs - nb
            nb = min_nb_freqs
        else:
            freq_over = 0
        widths[i - 1] = nb
        prev_freq = fb
    widths[-1] += 1
    too_large = sum(widths) - (fft_size // 2 + 1)
    if too_large > 0:
        widths[-1] -= too_large
    assert sum(widths) == fft_size // 2 + 1
    return np.asarray(widths, dtype=np.int64)


def vorbis_window(n: int = FFT_SIZE) -> np.ndarray:
    h = n // 2
    i = np.arange(n, dtype=np.float64)
    s = np.sin(0.5 * np.pi * (i + 0.5) / h)
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)


def norm_alpha(sr: int = SR, hop: int = HOP, tau: float = NORM_TAU) -> float:
    dt = hop / sr
    alpha = math.exp(-dt / tau)
    a = 1.0
    precision = 3
    while a >= 1.0:
        a = round(alpha * 10 ** precision) / 10 ** precision
        precision += 1
    return a


class StftState:
    """Streaming analysis/synthesis exactly as libDF ``DFState``."""

    def __init__(self) -> None:
        self.window = vorbis_window()
        self.wnorm = 1.0 / (FFT_SIZE ** 2 / (2 * HOP))
        self.analysis_mem = np.zeros(FFT_SIZE - HOP, np.float32)
        self.synthesis_mem = np.zeros(FFT_SIZE - HOP, np.float32)

    def analysis(self, frame: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self.analysis_mem, frame]) * self.window
        self.analysis_mem = frame.astype(np.float32, copy=True)
        return (np.fft.rfft(buf) * self.wnorm).astype(np.complex64)

    def synthesis(self, spec: np.ndarray) -> np.ndarray:
        x = np.fft.irfft(spec, FFT_SIZE).astype(np.float32) * FFT_SIZE
        x *= self.window
        out = x[:HOP] + self.synthesis_mem
        self.synthesis_mem = x[HOP:].copy()
        return out


@dataclass
class DfnModelPaths:
    enc: str
    erb_dec: str
    df_dec: str


class DeepFilterNet3:
    """Frame-by-frame DeepFilterNet3 denoiser.

    ``process_hop`` consumes exactly 480 mono float32 samples and returns 480
    samples delayed by the algorithmic latency (``latency_samples``).
    """

    latency_samples = (FFT_SIZE - HOP) + DF_LOOKAHEAD * HOP  # 40 ms

    def __init__(self, paths: DfnModelPaths, session_factory, atten_lim_db: float = 100.0,
                 zero_mask_on_noise: bool = True):
        self._enc = session_factory(paths.enc)
        self._erb = session_factory(paths.erb_dec)
        self._df = session_factory(paths.df_dec)
        self._enc_inputs = {i.name for i in self._enc.get_inputs()}
        self._enc_out = [o.name for o in self._enc.get_outputs()]
        self._erb_out = [o.name for o in self._erb.get_outputs()]
        self._df_out = [o.name for o in self._df.get_outputs()]
        self.widths = erb_band_widths()
        self._band_index = np.repeat(np.arange(NB_ERB), self.widths)
        self._inv_width = (1.0 / self.widths).astype(np.float32)
        self.alpha = np.float32(norm_alpha())
        self.zero_mask_on_noise = zero_mask_on_noise
        self.set_atten_lim(atten_lim_db)
        self.last_lsnr = 0.0
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.stft = StftState()
        self.erb_norm_state = np.linspace(-60.0, -90.0, NB_ERB, dtype=np.float32)
        self.unit_norm_state = np.linspace(0.001, 0.0001, NB_DF, dtype=np.float32)
        self.enc_state = np.zeros((1, 1, 256), np.float32)
        self.erb_state = [np.zeros((1, 1, 256), np.float32) for _ in range(2)]
        self.df_state = [np.zeros((1, 1, 256), np.float32) for _ in range(2)]
        self.feat_erb_hist = deque([np.zeros(NB_ERB, np.float32)] * ENC_HISTORY, maxlen=ENC_HISTORY)
        self.feat_spec_hist = deque([np.zeros((2, NB_DF), np.float32)] * ENC_HISTORY, maxlen=ENC_HISTORY)
        zero_c0 = np.zeros((64, NB_DF), np.float32)
        self.c0_hist = deque([zero_c0] * DF_HISTORY, maxlen=DF_HISTORY)
        self.emb_hist = deque([np.zeros(512, np.float32)] * DF_HISTORY, maxlen=DF_HISTORY)
        zero_spec = np.zeros(FREQ_BINS, np.complex64)
        # noisy spectra for deep filtering (current + history)
        self.spec_x = deque([zero_spec] * DF_ORDER, maxlen=DF_ORDER)
        # spectra to be enhanced; index DF_ORDER-1 is the frame being output
        self.spec_y = deque([zero_spec] * (DF_ORDER + CONV_LOOKAHEAD), maxlen=DF_ORDER + CONV_LOOKAHEAD)

    def set_atten_lim(self, atten_lim_db: float) -> None:
        self.atten_lim_db = float(atten_lim_db)
        self._lim = 0.0 if atten_lim_db >= 100.0 else float(10 ** (-atten_lim_db / 20.0))

    # --------------------------------------------------------------- features
    def _features(self, spec: np.ndarray):
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        erb = np.bincount(self._band_index, weights=power, minlength=NB_ERB).astype(np.float32) * self._inv_width
        erb = 10.0 * np.log10(erb + 1e-10)
        a = self.alpha
        self.erb_norm_state = erb * (1 - a) + self.erb_norm_state * a
        feat_erb = (erb - self.erb_norm_state) / 40.0

        cspec = spec[:NB_DF]
        mag = np.abs(cspec).astype(np.float32)
        self.unit_norm_state = mag * (1 - a) + self.unit_norm_state * a
        cnorm = cspec / np.sqrt(self.unit_norm_state)
        feat_spec = np.stack([cnorm.real, cnorm.imag]).astype(np.float32)
        return feat_erb.astype(np.float32), feat_spec

    # ---------------------------------------------------------------- process
    def process_hop(self, frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.float32)
        spec = self.stft.analysis(frame)
        self.spec_x.append(spec)
        self.spec_y.append(spec.copy())

        feat_erb, feat_spec = self._features(spec)
        self.feat_erb_hist.append(feat_erb)
        self.feat_spec_hist.append(feat_spec)

        fe = np.stack(self.feat_erb_hist)[None, None]  # [1,1,3,32]
        fs = np.stack(self.feat_spec_hist, axis=1)[None]  # [1,2,3,96]
        enc = self._enc.run(self._enc_out, {"feat_erb": fe, "feat_spec": fs, "state_in_0": self.enc_state})
        e0, e1, e2, e3, emb, c0, lsnr, self.enc_state = enc
        lsnr_v = float(np.asarray(lsnr).reshape(-1)[-1])
        self.last_lsnr = lsnr_v

        m, s0, s1 = self._erb.run(self._erb_out, {
            "emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0,
            "state_in_0": self.erb_state[0], "state_in_1": self.erb_state[1]})
        self.erb_state = [s0, s1]

        self.c0_hist.append(np.asarray(c0)[0, :, -1, :])
        self.emb_hist.append(np.asarray(emb)[0, -1, :])
        c0w = np.stack(self.c0_hist, axis=1)[None]  # [1,64,5,96]
        embw = np.stack(self.emb_hist)[None]  # [1,5,512]
        coefs, _alpha, d0, d1 = self._df.run(self._df_out, {
            "emb": embw, "c0": c0w, "state_in_0": self.df_state[0], "state_in_1": self.df_state[1]})
        self.df_state = [d0, d1]

        target = self.spec_y[DF_ORDER - 1]
        if self.zero_mask_on_noise and lsnr_v < MIN_DB_THRESH:
            gains = np.zeros(NB_ERB, np.float32)
        else:
            gains = np.asarray(m).reshape(-1)[-NB_ERB:]
        enhanced = target * gains[self._band_index]

        coefs = np.asarray(coefs).reshape(-1, DF_ORDER, 2)[-NB_DF:] if np.asarray(coefs).ndim == 3 else \
            np.asarray(coefs).reshape(-1, NB_DF, DF_ORDER, 2)[-1]
        if not (self.zero_mask_on_noise and lsnr_v < MIN_DB_THRESH):
            cplx = coefs[..., 0] + 1j * coefs[..., 1]  # [96, order]
            xs = np.stack([s[:NB_DF] for s in self.spec_x], axis=1)  # [96, order]
            enhanced[:NB_DF] = np.sum(xs * cplx, axis=1)

        if self._lim > 0.0:
            noisy = self.spec_x[DF_ORDER - DF_LOOKAHEAD - 1]
            enhanced = enhanced * (1.0 - self._lim) + noisy * self._lim
        self.spec_y[DF_ORDER - 1] = enhanced
        return self.stft.synthesis(enhanced.astype(np.complex64))


def strength_to_atten_db(strength: float) -> float:
    """Map the UI strength (0..1) onto DeepFilterNet's attenuation limit."""
    s = min(max(float(strength), 0.0), 1.0)
    if s >= 0.995:
        return 100.0
    return 6.0 + 54.0 * s ** 1.3  # 6 dB .. 60 dB
