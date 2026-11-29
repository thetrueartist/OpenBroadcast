"""Causal GRU band-gain dereverberation network (PyTorch, training only)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from common import BINS, HIDDEN, HOP, LAYERS, LOOKAHEAD, N_BANDS, N_FFT, NORM_ALPHA, band_index, vorbis_window

WNORM = 1.0 / (N_FFT ** 2 / (2 * HOP))


class Frontend(nn.Module):
    """STFT identical to the app's streaming analysis + normalised log band power."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.from_numpy(vorbis_window()))
        idx = torch.from_numpy(band_index())
        self.register_buffer("band_idx", idx)
        counts = torch.bincount(idx, minlength=N_BANDS).float()
        self.register_buffer("inv_count", 1.0 / counts)

    def stft(self, x: torch.Tensor) -> torch.Tensor:
        # app framing: frame t covers [t*HOP - HOP, t*HOP + HOP)
        x = torch.nn.functional.pad(x, (HOP, 0))
        frames = x.unfold(-1, N_FFT, HOP) * self.window
        return torch.fft.rfft(frames, dim=-1) * WNORM  # [B, T, BINS]

    def band_power(self, spec: torch.Tensor) -> torch.Tensor:
        p = spec.real ** 2 + spec.imag ** 2
        out = torch.zeros(*p.shape[:-1], N_BANDS, device=p.device, dtype=p.dtype)
        out.index_add_(-1, self.band_idx, p)
        return out * self.inv_count

    def features(self, spec: torch.Tensor) -> torch.Tensor:
        db = 10 * torch.log10(self.band_power(spec) + 1e-10)
        m = torch.full_like(db[:, 0], -60.0)
        feats = []
        for t in range(db.shape[1]):
            m = NORM_ALPHA * m + (1 - NORM_ALPHA) * db[:, t]
            feats.append((db[:, t] - m) / 40.0)
        return torch.stack(feats, dim=1)


class DereverbNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(N_BANDS, HIDDEN), nn.ReLU())
        self.gru = nn.GRU(HIDDEN, HIDDEN, num_layers=LAYERS, batch_first=True)
        self.out = nn.Linear(HIDDEN, N_BANDS)

    def forward(self, feats: torch.Tensor, h: torch.Tensor | None = None):
        y, h = self.gru(self.inp(feats), h)
        return torch.sigmoid(self.out(y)), h


class Trainer(nn.Module):
    def __init__(self):
        super().__init__()
        self.fe = Frontend()
        self.net = DereverbNet()

    def forward(self, rev: torch.Tensor, tgt: torch.Tensor):
        X = self.fe.stft(rev)
        S = self.fe.stft(tgt)
        g, _ = self.net(self.fe.features(X))
        G = g[..., self.fe.band_idx]  # [B, T, BINS]
        # one frame of look-ahead: gains computed at t are applied to frame t-LOOKAHEAD
        Xd = X[:, :-LOOKAHEAD] if LOOKAHEAD else X
        Sd = S[:, :-LOOKAHEAD] if LOOKAHEAD else S
        G = G[:, LOOKAHEAD:]
        y_mag = G * Xd.abs()
        c = 0.3
        loss_mag = torch.mean((y_mag.clamp_min(1e-8) ** c - Sd.abs().clamp_min(1e-8) ** c) ** 2)
        # complex-compressed term keeps phase-consistent energy (phase taken from the input)
        unit = Xd / Xd.abs().clamp_min(1e-8)
        y_c = (y_mag.clamp_min(1e-8) ** c) * unit
        s_c = (Sd.abs().clamp_min(1e-8) ** c) * (Sd / Sd.abs().clamp_min(1e-8))
        loss_cplx = torch.mean((y_c - s_c).abs() ** 2)
        return 0.7 * loss_mag + 0.3 * loss_cplx, g


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    t = Trainer()
    print("params", count_params(t.net))
    x = torch.randn(2, 48000 * 2) * 0.1
    loss, g = t(x, x)
    print(loss.item(), g.shape, np.isfinite(loss.item()))
