import numpy as np
import pytest

from openbroadcast.audio import dfn, dsp
from openbroadcast.audio.effects import process_offline

SR = 48000


def _speechlike(n, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    env = (np.sin(2 * np.pi * 2 * t) > 0).astype(np.float32)
    x = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((140, 280, 420, 560, 700, 840), 1))
    return (0.2 * x * env).astype(np.float32), rng


def test_erb_widths_sum():
    w = dfn.erb_band_widths()
    assert w.sum() == 481 and len(w) == 32 and w.min() >= 2


def test_dfn_stft_perfect_reconstruction():
    st = dfn.StftState()
    x = np.random.default_rng(1).standard_normal(48000).astype(np.float32)
    y = np.concatenate([st.synthesis(st.analysis(x[i:i + 480])) for i in range(0, len(x), 480)])
    assert np.abs(y[480:] - x[:-480]).max() < 1e-4


def test_norm_alpha():
    assert dfn.norm_alpha() == 0.99


def test_strength_mapping():
    assert dfn.strength_to_atten_db(1.0) == 100.0
    assert 5 < dfn.strength_to_atten_db(0.0) < 10


def test_spectral_denoiser_improves_snr():
    clean, rng = _speechlike(SR * 3)
    noise = 0.05 * rng.standard_normal(clean.size).astype(np.float32)
    d = dsp.SpectralDenoiser(1.0)
    x = np.concatenate([clean + noise, np.zeros(960, np.float32)])
    y = np.concatenate([d.process_hop(x[i:i + 480]) for i in range(0, len(x) - 479, 480)])[d.latency:][:clean.size]
    err_in = np.mean(noise ** 2)
    err_out = np.mean((y[SR:] - clean[SR:y.size]) ** 2)
    assert err_out < err_in


def test_limiter_ceiling():
    lim = dsp.Limiter(-1.0)
    x = (np.sin(np.arange(4800) * 0.05) * 3).astype(np.float32)
    y = np.concatenate([lim(x[i:i + 480]) for i in range(0, 4800, 480)])
    assert np.abs(y).max() <= 10 ** (-1 / 20) + 1e-3


def test_wpe_stable():
    w = dsp.OnlineWPE()
    x = np.random.default_rng(2).standard_normal(48000).astype(np.float32) * 0.1
    y = np.concatenate([w.process_hop(x[i:i + 480]) for i in range(0, len(x), 480)])
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize("fx", [{"room_echo_removal": {"strength": 0.8}},
                                {"studio_voice": {"micProfile": "bright"}},
                                {"noise_removal": {"strength": 0.7}}])
def test_offline_chain_shapes(fx, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    clean, _ = _speechlike(SR)
    y = process_offline(clean, fx)
    assert y.shape == clean.shape and np.all(np.isfinite(y))


def test_samples():
    from openbroadcast.audio.samples import SCENES, make_scene
    for s in SCENES:
        a = make_scene(s, 1.0)
        assert a.size == SR and np.abs(a).max() <= 1.0


def test_live_monitor_plays_what_the_route_produces_in_order_and_never_lags_far():
    import numpy as np
    from openbroadcast.audio.engine import SR, LiveMonitor
    m = LiveMonitor(max_ms=20)                       # 960 samples at most in the queue
    raw, proc = np.full(480, 0.1, np.float32), np.full(480, 0.5, np.float32)
    m.tap(raw, proc)
    assert not m.fill(480).any()                     # not listening: nothing queued
    m._stream = object()                             # listening (stream stand-in)
    m.tap(raw, proc)
    m.use_processed = False
    m.tap(raw, proc)
    out = m.fill(1000)
    assert np.allclose(out[:480], 0.5) and np.allclose(out[480:960], 0.1) and not out[960:].any()
    for _ in range(10):                              # the output stalled: keep only the newest audio
        m.tap(raw, proc)
    assert m._queued <= int(SR * 0.020)
    m._stream = None
    m.stop()
    assert not m.fill(480).any()
