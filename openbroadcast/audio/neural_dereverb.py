"""Streaming neural room-echo removal (our own model, trained on VCTK +
synthetic rooms; see training/dereverb). Runs per 10 ms hop on the CPU."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.log import get_logger
from .dfn import StftState

log = get_logger("audio.dereverb")

MODEL_PATH = Path(__file__).resolve().parents[1] / "assets" / "models" / "room_echo_gru.onnx"


def available() -> bool:
    return MODEL_PATH.is_file()


class NeuralDereverb:
    hop = 480

    def __init__(self, session_factory, path: Optional[Path] = None):
        self.sess = session_factory(str(path or MODEL_PATH))
        meta = self.sess.get_modelmeta().custom_metadata_map
        widths = np.asarray(json.loads(meta["bands"]), np.int64)
        self.n_bands = len(widths)
        self.band_idx = np.repeat(np.arange(self.n_bands), widths)
        self.inv_count = (1.0 / widths).astype(np.float32)
        self.alpha = np.float32(float(meta.get("norm_alpha", 0.99)))
        self.lookahead = int(meta.get("lookahead", 1))
        self.layers = int(meta.get("layers", 2))
        self.hidden = int(meta.get("hidden", 128))
        self.strength = 1.0
        self.reset()

    @property
    def latency(self) -> int:
        return 480 + self.lookahead * self.hop

    def reset(self) -> None:
        self.stft = StftState()
        self.h = np.zeros((self.layers, 1, self.hidden), np.float32)
        self.mean = np.full(self.n_bands, -60.0, np.float32)
        self.prev: list[np.ndarray] = []

    def set_strength(self, s: float) -> None:
        self.strength = float(min(max(s, 0.0), 1.0))

    def process_hop(self, x: np.ndarray) -> np.ndarray:
        X = self.stft.analysis(x)
        p = (X.real ** 2 + X.imag ** 2).astype(np.float32)
        band = np.bincount(self.band_idx, weights=p, minlength=self.n_bands).astype(np.float32) * self.inv_count
        db = 10.0 * np.log10(band + 1e-10)
        self.mean = self.alpha * self.mean + (1 - self.alpha) * db
        feat = ((db - self.mean) / 40.0).astype(np.float32)[None, None]
        g, self.h = self.sess.run(None, {"feat": feat, "h_in": self.h})
        g = np.asarray(g).reshape(-1)
        if self.strength < 1.0:
            g = 1.0 - self.strength * (1.0 - g)
        self.prev.append(X)
        if len(self.prev) <= self.lookahead:
            return self.stft.synthesis(np.zeros_like(X))
        target = self.prev.pop(0)
        return self.stft.synthesis((target * g[self.band_idx]).astype(np.complex64))
