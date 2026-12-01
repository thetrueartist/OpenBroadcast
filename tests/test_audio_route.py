import time

import numpy as np

from openbroadcast.audio.effects import AudioChain
from openbroadcast.audio.engine import AudioRoute, BufferInjector, DriftResampler, Fifo, Recorder


def test_fifo_wraps():
    f = Fifo(1000)
    for i in range(30):
        f.write(np.full(70, i, np.float32))
    assert len(f) == 1000
    out = f.read(1000)
    assert out[-1] == 29 and out[0] == 15


def test_drift_resampler_tracks_ratio():
    r = DriftResampler()
    r.update(fill=4000, target=1440)  # too full -> consume faster
    assert r.ratio > 1.0
    y = r(np.ones(480, np.float32))
    assert len(y) < 480 and np.allclose(y, 1.0)


def test_route_processes_injected_audio(monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    chain = AudioChain("microphone")
    chain.update({"room_echo_removal": {"strength": 0.5}})
    route = AudioRoute("microphone", chain)
    rec = Recorder(5)
    route.taps.append(rec.tap)
    rec.start()
    tone = (0.3 * np.sin(np.arange(48000) * 2 * np.pi * 300 / 48000)).astype(np.float32)
    route.injector = BufferInjector(tone)
    route.start(None, None)  # no devices in CI: input open fails, null output drains
    t0 = time.time()
    while route.injector is not None and time.time() - t0 < 10:
        time.sleep(0.05)
    route.stop()
    raw, proc = rec.stop()
    assert len(raw) >= 48000 and len(proc) == len(raw)
    # the route saw the injected tone (RMS 0.21). Measured on what it recorded, not on its smoothed
    # level meter, which decays to the real microphone's silence once injection ends on a machine
    # with a working audio device
    assert np.sqrt(np.mean(raw[:48000] ** 2)) > 0.15
    assert np.sqrt(np.mean(proc[:48000] ** 2)) > 0.01


def test_stereo_side_processing(monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    chain = AudioChain("speaker")
    route = AudioRoute("speaker", chain, stereo=True)
    # no effects: side passes through untouched, gain 1
    side = np.random.default_rng(0).standard_normal(480).astype(np.float32)
    mid = np.ones(480, np.float32)
    assert np.allclose(route._process_side(mid, mid, side), side)
    # an effect that removes most energy pulls the side channel down too, after its latency
    chain.update({"speaker_echo_removal": {"strength": 1.0}})
    lat = chain.latency
    outs = [route._process_side(mid, mid * 0.1, side) for _ in range(lat // 480 + 20)]
    assert np.abs(outs[-1]).mean() < 0.3 * np.abs(side).mean()


def test_stereo_output_callback():
    route = AudioRoute("speaker", AudioChain("speaker"), stereo=True)
    route.out_fifo.write(np.full(480, 0.5, np.float32))
    route.side_out.write(np.full(480, 0.25, np.float32))
    out = np.zeros((480, 2), np.float32)
    route._out_cb(out, 480, None, None)
    assert np.allclose(out[:, 0], 0.75) and np.allclose(out[:, 1], 0.25)
