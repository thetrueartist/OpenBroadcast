"""VCTK (CC BY 4.0, 48 kHz, studio-dry) loader and on-the-fly reverberant mixtures."""
from __future__ import annotations

import glob
import io
import os

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, lfilter

from common import SR
from rooms import random_rir


def _trim(x: np.ndarray, thresh_db: float = -45.0) -> np.ndarray:
    frame = 480
    n = len(x) // frame
    if n < 4:
        return x
    e = 10 * np.log10(np.mean(x[:n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    ref = np.max(e)
    idx = np.where(e > ref + thresh_db)[0]
    if len(idx) == 0:
        return x
    a = max(0, (idx[0] - 10) * frame)
    b = min(len(x), (idx[-1] + 10) * frame)
    return x[a:b]


def load_vctk(shard_glob: str, max_utts: int = 12000, mic: str = "mic1"):
    """Returns {speaker: [int16 arrays]} from Hugging Face VCTK parquet shards."""
    import pyarrow.parquet as pq
    out: dict[str, list[np.ndarray]] = {}
    n = 0
    paths = sorted(glob.glob(shard_glob))
    per_shard = max(1, max_utts // max(1, len(paths)))
    for path in paths:
        t = pq.read_table(path, columns=["speaker_id", "audio", "mic_id"])
        rows = t.to_pylist()
        np.random.default_rng(len(rows)).shuffle(rows)
        taken = 0
        for row in rows:
            if taken >= per_shard:
                break
            if mic and row.get("mic_id") and row["mic_id"] != mic:
                continue
            x, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != SR:
                continue
            x = _trim(x)
            if len(x) < SR:
                continue
            out.setdefault(row["speaker_id"], []).append((x * 32767).astype(np.int16))
            n += 1
            taken += 1
    return out


def pink_noise(n: int, rng) -> np.ndarray:
    w = rng.standard_normal(n)
    return lfilter([0.049922035, -0.095993537, 0.050612699, -0.004408786],
                   [1, -2.494956002, 2.017265875, -0.522189400], w).astype(np.float32)


class Mixer:
    def __init__(self, speakers: dict, seconds: float = 3.0, seed: int = 0, p_dry: float = 0.15):
        self.items = [u for us in speakers.values() for u in us]
        self.n = int(seconds * SR)
        self.rng = np.random.default_rng(seed)
        self.p_dry = p_dry

    def _speech(self) -> np.ndarray:
        parts = []
        total = 0
        while total < self.n + SR:
            u = self.items[self.rng.integers(len(self.items))].astype(np.float32) / 32767
            parts.append(u)
            total += len(u)
        x = np.concatenate(parts)
        s = self.rng.integers(0, len(x) - self.n - SR // 2)
        return x[s:s + self.n + SR // 2]

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        dry = self._speech()
        if self.rng.random() < self.p_dry:
            rev = dry.copy()
            tgt = dry.copy()
        else:
            rir, early = random_rir(self.rng)
            rev = fftconvolve(dry, rir)[:len(dry)].astype(np.float32)
            tgt = fftconvolve(dry, early)[:len(dry)].astype(np.float32)
        # drop the first half second so the reverb tail is already "running"
        cut = SR // 2
        rev, tgt = rev[cut:cut + self.n], tgt[cut:cut + self.n]
        # light residual noise (the model runs after noise removal)
        if self.rng.random() < 0.7:
            noise = pink_noise(self.n, self.rng) if self.rng.random() < 0.5 else \
                self.rng.standard_normal(self.n).astype(np.float32)
            snr = self.rng.uniform(25, 55)
            noise *= np.sqrt(np.mean(rev ** 2) / (np.mean(noise ** 2) + 1e-12)) / (10 ** (snr / 20))
            rev = rev + noise
        g = 10 ** (self.rng.uniform(-30, -3) / 20) / (np.max(np.abs(rev)) + 1e-6)
        return (rev * g).astype(np.float32), (tgt * g).astype(np.float32)


def split_speakers(speakers: dict, n_val: int = 4, seed: int = 1):
    keys = sorted(speakers)
    rng = np.random.default_rng(seed)
    val = set(rng.choice(keys, size=min(n_val, len(keys) // 5 or 1), replace=False).tolist())
    return ({k: v for k, v in speakers.items() if k not in val}, {k: v for k, v in speakers.items() if k in val})


if __name__ == "__main__":
    import sys
    sp = load_vctk(os.path.join(sys.argv[1], "*.parquet"), max_utts=200)
    print({k: len(v) for k, v in sp.items()})
    m = Mixer(sp)
    r, t = m.sample()
    print(r.shape, t.shape, float(np.abs(r).max()))
