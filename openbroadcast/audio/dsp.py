"""Streaming DSP building blocks (48 kHz, mono float32)."""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import sosfilt
from scipy.special import exp1

SR = 48000


# --------------------------------------------------------------------- biquads
def _biquad(kind: str, f0: float, q: float = 0.7071, gain_db: float = 0.0, sr: int = SR) -> np.ndarray:
    """RBJ audio-EQ-cookbook biquad as a single SOS row."""
    a_lin = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * f0 / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2 * q)
    if kind == "lowpass":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "highpass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "bandpass":
        b = [alpha, 0, -alpha]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "peak":
        b = [1 + alpha * a_lin, -2 * cw, 1 - alpha * a_lin]
        a = [1 + alpha / a_lin, -2 * cw, 1 - alpha / a_lin]
    elif kind in ("lowshelf", "highshelf"):
        sq = 2 * math.sqrt(a_lin) * alpha
        if kind == "lowshelf":
            b = [a_lin * ((a_lin + 1) - (a_lin - 1) * cw + sq), 2 * a_lin * ((a_lin - 1) - (a_lin + 1) * cw),
                 a_lin * ((a_lin + 1) - (a_lin - 1) * cw - sq)]
            a = [(a_lin + 1) + (a_lin - 1) * cw + sq, -2 * ((a_lin - 1) + (a_lin + 1) * cw),
                 (a_lin + 1) + (a_lin - 1) * cw - sq]
        else:
            b = [a_lin * ((a_lin + 1) + (a_lin - 1) * cw + sq), -2 * a_lin * ((a_lin - 1) + (a_lin + 1) * cw),
                 a_lin * ((a_lin + 1) + (a_lin - 1) * cw - sq)]
            a = [(a_lin + 1) - (a_lin - 1) * cw + sq, 2 * ((a_lin - 1) - (a_lin + 1) * cw),
                 (a_lin + 1) - (a_lin - 1) * cw - sq]
    else:
        raise ValueError(kind)
    b = np.asarray(b) / a[0]
    a = np.asarray(a) / a[0]
    return np.concatenate([b, a]).astype(np.float64)


class FilterChain:
    """Cascade of biquads with persistent state."""

    def __init__(self, stages: list[tuple]):
        rows = [_biquad(*s) for s in stages] if stages else []
        self.sos = np.stack(rows) if rows else np.zeros((0, 6))
        self.zi = np.zeros((len(rows), 2))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if len(self.sos) == 0:
            return x
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        return y.astype(np.float32)

    def reset(self) -> None:
        self.zi[:] = 0


# --------------------------------------------------------------- dynamics
class Compressor:
    """Feed-forward RMS compressor with soft knee, computed on 1 ms sub-blocks."""

    def __init__(self, threshold_db=-20.0, ratio=3.0, attack_ms=5.0, release_ms=120.0, knee_db=6.0,
                 makeup_db=0.0, sub=48):
        self.threshold = threshold_db
        self.ratio = ratio
        self.knee = knee_db
        self.makeup = makeup_db
        self.sub = sub
        dt = sub / SR
        self.a_att = math.exp(-dt / (attack_ms / 1000))
        self.a_rel = math.exp(-dt / (release_ms / 1000))
        self.gain_db = 0.0
        self._last_gain = 1.0
        self.gr_db = 0.0

    def _static(self, lvl: float) -> float:
        t, r, k = self.threshold, self.ratio, self.knee
        over = lvl - t
        if 2 * over < -k:
            return 0.0
        if 2 * abs(over) <= k:
            return (1 / r - 1) * (over + k / 2) ** 2 / (2 * k)
        return (1 / r - 1) * over

    def __call__(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        nb = n // self.sub
        gains = np.empty(nb + 1)
        gains[0] = self._last_gain
        g = self.gain_db
        for i in range(nb):
            seg = x[i * self.sub:(i + 1) * self.sub]
            lvl = 10 * math.log10(float(np.mean(seg * seg)) + 1e-12)
            target = self._static(lvl)
            a = self.a_att if target < g else self.a_rel
            g = a * g + (1 - a) * target
            gains[i + 1] = 10 ** ((g + self.makeup) / 20)
        self.gain_db = g
        self.gr_db = -g
        self._last_gain = gains[-1]
        env = np.interp(np.arange(n), np.linspace(0, n, nb + 1), gains)
        return (x * env).astype(np.float32)


class Limiter:
    """Fast peak limiter followed by a gentle soft clipper."""

    def __init__(self, ceiling_db=-1.0, release_ms=60.0, sub=24):
        self.ceiling = 10 ** (ceiling_db / 20)
        self.sub = sub
        self.a_rel = math.exp(-(sub / SR) / (release_ms / 1000))
        self.g = 1.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        nb = n // self.sub
        gains = np.empty(nb + 1)
        gains[0] = self.g
        g = self.g
        for i in range(nb):
            pk = float(np.max(np.abs(x[i * self.sub:(i + 1) * self.sub]))) + 1e-9
            target = min(1.0, self.ceiling / pk)
            g = target if target < g else self.a_rel * g + (1 - self.a_rel) * target
            gains[i + 1] = g
        self.g = g
        env = np.interp(np.arange(n), np.linspace(0, n, nb + 1), gains)
        y = x * env
        c = self.ceiling
        return (np.tanh(y / c) * c).astype(np.float32) if np.max(np.abs(y)) > 0.8 * c else y.astype(np.float32)


class DeEsser:
    def __init__(self, freq=6500.0, threshold_db=-28.0, max_reduction_db=8.0):
        self.hp = FilterChain([("highpass", freq, 0.7071)])
        self.threshold = threshold_db
        self.max_red = max_reduction_db
        self.g = 1.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        hi = self.hp(x)
        lvl = 10 * math.log10(float(np.mean(hi * hi)) + 1e-12)
        red = min(self.max_red, max(0.0, (lvl - self.threshold) * 0.6))
        target = 10 ** (-red / 20)
        g0 = self.g
        self.g = 0.6 * self.g + 0.4 * target
        env = np.linspace(g0, self.g, len(x), dtype=np.float32)
        return (x - (1 - env) * hi).astype(np.float32)


class Exciter:
    """Adds subtle high-frequency harmonics ("air")."""

    def __init__(self, freq=3500.0, amount=0.08):
        self.hp = FilterChain([("highpass", freq, 0.7071)])
        self.post = FilterChain([("highpass", freq * 1.6, 0.7071)])
        self.amount = amount

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.amount <= 0:
            return x
        h = self.hp(x)
        sat = np.tanh(h * 4.0) / 4.0
        return (x + self.amount * self.post(sat)).astype(np.float32)


class Gate:
    """Downward expander for residual noise between words."""

    def __init__(self, threshold_db=-55.0, ratio=2.0, release_ms=150.0):
        self.threshold = threshold_db
        self.ratio = ratio
        self.a_rel = math.exp(-0.01 / (release_ms / 1000))
        self.g = 1.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        lvl = 10 * math.log10(float(np.mean(x * x)) + 1e-12)
        if lvl < self.threshold:
            target = 10 ** (((lvl - self.threshold) * (self.ratio - 1)) / 20)
            target = max(target, 10 ** (-30 / 20))
        else:
            target = 1.0
        g0 = self.g
        self.g = target if target > self.g else self.a_rel * self.g + (1 - self.a_rel) * target
        return (x * np.linspace(g0, self.g, len(x), dtype=np.float32)).astype(np.float32)


# ------------------------------------------------------------------- STFT
class Stft:
    """Streaming WOLA STFT with sqrt-Hann windows and arbitrary hop."""

    def __init__(self, n_fft=1024, hop=256):
        self.n_fft = n_fft
        self.hop = hop
        w = np.hanning(n_fft + 1)[:-1]
        # normalise so that analysis*synthesis windows overlap-add to 1
        ola = np.zeros(n_fft)
        for k in range(0, n_fft, hop):
            ola += np.roll(w, k)
        self.win = np.sqrt(w / ola.mean()).astype(np.float32)
        self.in_buf = np.zeros(n_fft, np.float32)
        self.out_buf = np.zeros(n_fft, np.float32)
        self.bins = n_fft // 2 + 1

    @property
    def latency(self) -> int:
        return self.n_fft - self.hop

    def analysis(self, hop_samples: np.ndarray) -> np.ndarray:
        self.in_buf = np.concatenate([self.in_buf[self.hop:], hop_samples])
        return np.fft.rfft(self.in_buf * self.win)

    def synthesis(self, spec: np.ndarray) -> np.ndarray:
        frame = np.fft.irfft(spec, self.n_fft).astype(np.float32) * self.win
        self.out_buf += frame
        out = self.out_buf[:self.hop].copy()
        self.out_buf = np.concatenate([self.out_buf[self.hop:], np.zeros(self.hop, np.float32)])
        return out


class BlockAdapter:
    """Run a hop-based processor on arbitrary block sizes (fixed delay)."""

    def __init__(self, hop: int, fn):
        self.hop = hop
        self.fn = fn
        self.inq = np.zeros(0, np.float32)
        self.outq = np.zeros(hop, np.float32)  # one hop of priming delay

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.inq = np.concatenate([self.inq, x])
        outs = [self.outq]
        while len(self.inq) >= self.hop:
            outs.append(self.fn(self.inq[:self.hop]))
            self.inq = self.inq[self.hop:]
        allout = np.concatenate(outs)
        n = len(x)
        y, self.outq = allout[:n], allout[n:]
        return y


# ------------------------------------------------ spectral noise suppressor
class SpectralDenoiser:
    """Model-free fallback: SPP noise tracking + MMSE log-spectral amplitude gain.

    Gerkmann & Hendriks (2012) speech-presence-probability noise PSD estimator
    and Ephraim-Malah LSA with decision-directed a-priori SNR.
    """

    def __init__(self, strength: float = 1.0, n_fft=960, hop=480):
        self.stft = Stft(n_fft, hop)
        self.hop = hop
        self.noise = None
        self.prev_gain_spec = None
        self.spp_smooth = None
        self.frames = 0
        self.set_strength(strength)

    @property
    def latency(self) -> int:
        return self.stft.latency

    def set_strength(self, s: float) -> None:
        s = min(max(float(s), 0.0), 1.0)
        self.gmin = 10 ** (-(6 + 24 * s) / 20)

    def reset(self) -> None:
        self.__init__(1.0, self.stft.n_fft, self.hop)

    def process_hop(self, x: np.ndarray) -> np.ndarray:
        X = self.stft.analysis(x)
        P = (X.real ** 2 + X.imag ** 2) + 1e-12
        if self.noise is None:
            self.noise = P.copy()
            self.prev_gain_spec = P.copy()
            self.spp_smooth = np.zeros_like(P)
        self.frames += 1
        if self.frames < 10:  # bootstrap from the first 100 ms
            self.noise = 0.7 * self.noise + 0.3 * P
        xi_h1 = 10 ** (15 / 10)
        post = P / self.noise
        spp = 1.0 / (1.0 + (1 + xi_h1) * np.exp(-post * xi_h1 / (1 + xi_h1)))
        self.spp_smooth = 0.9 * self.spp_smooth + 0.1 * spp
        spp = np.where(self.spp_smooth > 0.99, np.minimum(spp, 0.99), spp)
        noise_inst = spp * self.noise + (1 - spp) * P
        self.noise = 0.8 * self.noise + 0.2 * noise_inst
        gamma = P / self.noise
        xi = 0.98 * self.prev_gain_spec / self.noise + 0.02 * np.maximum(gamma - 1, 0)
        xi = np.maximum(xi, 10 ** (-25 / 10))
        v = xi / (1 + xi) * gamma
        g = xi / (1 + xi) * np.exp(0.5 * exp1(np.maximum(v, 1e-8)))
        g = np.clip(g, self.gmin, 1.0)
        self.prev_gain_spec = (g ** 2) * P
        return self.stft.synthesis(X * g)


# -------------------------------------------------- late reverb suppressor
class DereverbSuppressor:
    """Statistical late-reverberation suppression (Lebart / Habets model)
    with blind RT60 tracking from free-decay segments.
    """

    def __init__(self, strength: float = 0.8, n_fft=1024, hop=240):
        self.stft = Stft(n_fft, hop)
        self.hop = hop
        self.dt = hop / SR
        self.rt60 = 0.5
        self.rt60_hist: list[float] = []
        self.t_late = 0.05  # seconds after direct sound considered "late"
        self.nd = max(1, int(round(self.t_late / self.dt)))
        self.hist: list[np.ndarray] = []
        self.psd = None
        self.prev_clean = None
        self.env_db: list[float] = []
        self.set_strength(strength)

    @property
    def latency(self) -> int:
        return self.stft.latency

    def set_strength(self, s: float) -> None:
        s = min(max(float(s), 0.0), 1.0)
        self.strength = s
        self.beta = 0.6 + 1.0 * s
        self.gmin = 10 ** (-(4 + 16 * s) / 20)

    def reset(self) -> None:
        self.__init__(self.strength, self.stft.n_fft, self.hop)

    def _track_rt60(self, frame_db: float) -> None:
        self.env_db.append(frame_db)
        win = int(0.25 / self.dt)
        if len(self.env_db) > win * 4:
            self.env_db = self.env_db[-win * 4:]
        if len(self.env_db) < win:
            return
        seg = np.asarray(self.env_db[-win:])
        d = np.diff(seg)
        # free decay: monotonic-ish fall of >= 15 dB over the window, starting loud
        if seg[0] > -50 and seg[0] - seg[-1] > 15 and np.mean(d < 0.5) > 0.9:
            t = np.arange(win) * self.dt
            slope = np.polyfit(t, seg, 1)[0]  # dB/s, negative
            if slope < -20:
                rt = float(np.clip(-60.0 / slope, 0.15, 1.6))
                self.rt60_hist.append(rt)
                self.rt60_hist = self.rt60_hist[-30:]
                self.rt60 = float(np.median(self.rt60_hist))
                self.env_db = []

    def process_hop(self, x: np.ndarray) -> np.ndarray:
        X = self.stft.analysis(x)
        P = X.real ** 2 + X.imag ** 2 + 1e-12
        self._track_rt60(10 * math.log10(float(P.mean()) + 1e-12))
        if self.psd is None:
            self.psd = P.copy()
            self.prev_clean = P.copy()
        self.psd = 0.6 * self.psd + 0.4 * P
        self.hist.append(self.psd.copy())
        if len(self.hist) > self.nd + 1:
            self.hist.pop(0)
        delta = 3 * math.log(10) / max(self.rt60, 0.1)
        late = math.exp(-2 * delta * self.t_late) * self.hist[0]
        # a-posteriori / a-priori SIR (decision directed)
        gamma = P / (late + 1e-12)
        xi = 0.9 * self.prev_clean / (late + 1e-12) + 0.1 * np.maximum(gamma - 1, 0)
        g = xi / (1 + xi)
        g = np.maximum(1 - self.beta * (1 - g), self.gmin)
        g = np.clip(g, self.gmin, 1.0)
        self.prev_clean = (g ** 2) * P
        return self.stft.synthesis(X * g)


class OnlineWPE:
    """Recursive-least-squares weighted prediction error dereverberation
    (Yoshioka & Nakatani), single channel, vectorised over frequency bins."""

    def __init__(self, n_fft=960, hop=480, taps=8, delay=2, alpha=0.995):
        self.stft = Stft(n_fft, hop)
        self.hop = hop
        self.K, self.D, self.alpha = taps, delay, alpha
        self.F = n_fft // 2 + 1
        self.amount = 1.0
        self.reset()

    @property
    def latency(self) -> int:
        return self.stft.latency

    def reset(self) -> None:
        self.buf = np.zeros((self.F, self.K + self.D), np.complex128)
        self.P = np.tile(np.eye(self.K, dtype=np.complex128) * 1e2, (self.F, 1, 1))
        self.g = np.zeros((self.F, self.K), np.complex128)
        self.lam = None

    def process_hop(self, x: np.ndarray) -> np.ndarray:
        X = self.stft.analysis(x).astype(np.complex128)
        xt = self.buf[:, self.D:]
        pw = X.real ** 2 + X.imag ** 2
        self.lam = pw if self.lam is None else 0.5 * self.lam + 0.5 * pw
        lam = np.maximum(self.lam, 1e-10)
        Px = np.einsum("fij,fj->fi", self.P, xt)
        den = self.alpha * lam + np.einsum("fi,fi->f", xt.conj(), Px).real
        k = Px / den[:, None]
        pred = np.einsum("fi,fi->f", self.g.conj(), xt)
        e = X - pred
        self.g += k * e.conj()[:, None]
        self.P = (self.P - np.einsum("fi,fj->fij", k, np.einsum("fi,fij->fj", xt.conj(), self.P))) / self.alpha
        if not np.all(np.isfinite(self.P)):
            self.reset()
        self.buf = np.roll(self.buf, 1, axis=1)
        self.buf[:, 0] = X
        out = X - self.amount * pred
        return self.stft.synthesis(out.astype(np.complex64))


def rms_db(x: np.ndarray) -> float:
    return 10 * math.log10(float(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def peak_db(x: np.ndarray) -> float:
    return 20 * math.log10(float(np.max(np.abs(x))) + 1e-12) if len(x) else -120.0
