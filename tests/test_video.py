import numpy as np

from openbroadcast.video import effects as fx
from openbroadcast.video.vision import VisionHub


def _frame(w=320, h=180):
    yy, xx = np.mgrid[0:h, 0:w]
    f = np.dstack([(xx * 255 / w), (yy * 255 / h), np.full_like(xx, 128)]).astype(np.uint8)
    return f


def test_vsr_sizes():
    assert fx.vsr_output_size(1280, 720, 0, 1440) == (2560, 1440)
    assert fx.vsr_output_size(1920, 1080, 0, 720) is None  # downscale rejected
    assert fx.vsr_output_size(1920, 1080, 0, 2160) == (3840, 2160)
    assert fx.vsr_output_size(1080, 1920, 0, 2160) == (2160, 3840)  # portrait tiers name the short edge
    assert fx.vsr_output_size(1280, 720, 4096, 2304) is None  # short edge > 2160


def test_effects_run_without_models(monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    hub = VisionHub()
    f = _frame()
    for eid, params in [("video_noise_removal", {"strength": 0.7}), ("vignette", {"strength": 0.8}),
                        ("auto_frame", {"zoom": 0.5}), ("video_super_resolution", {"outputHeight": 360})]:
        e = fx.create_effect(eid)
        e.configure(params)
        out = e.process(f, hub.context(f))
        assert out.dtype == np.uint8 and out.ndim == 3


def test_vignette_darkens_corners():
    e = fx.Vignette()
    e.configure({"strength": 1.0, "faceTracking": False})
    f = np.full((180, 320, 3), 200, np.uint8)
    out = e.process(f, VisionHub().context(f))
    assert out[0, 0].mean() < out[90, 160].mean()


def test_frame_interpolation_midpoint():
    rng = np.random.default_rng(0)
    base = (rng.random((180, 320, 3)) * 255).astype(np.uint8)
    import cv2
    base = cv2.GaussianBlur(base, (0, 0), 3)
    f1 = np.roll(base, 8, axis=1)
    mid = fx.FrameInterpolator("quality").interpolate(base, f1, [0.5])[0]
    gt = np.roll(base, 4, axis=1)
    err = np.abs(mid.astype(float) - gt)[:, 20:-20].mean()
    blend = np.abs((base.astype(float) + f1) / 2 - gt)[:, 20:-20].mean()
    assert err < blend * 0.6


def test_cas_preserves_range():
    f = _frame().astype(np.float32)
    out = fx.contrast_adaptive_sharpen(f, 0.8)
    assert out.shape == f.shape and out.min() >= 0 and out.max() <= 255.5


def test_kelvin_luminance_normalised():
    for k in (2900, 5000, 7200):
        bgr = fx.kelvin_to_rgb(k)
        lum = 0.2126 * bgr[2] + 0.7152 * bgr[1] + 0.0722 * bgr[0]
        assert abs(lum - 1.0) < 1e-3
    assert fx.kelvin_to_rgb(2900)[2] > fx.kelvin_to_rgb(7200)[2]  # warm has more red


def test_vsr_live_without_gpu_falls_back(monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_OFFLINE", "1")
    from openbroadcast.core import inference
    monkeypatch.setattr(inference, "gpu_provider", lambda: None)
    sr = fx.SuperResolution(realtime=True)
    sr.configure({"outputHeight": 360, "mode": "quality"})
    out = sr.process(_frame(), None)
    assert out.shape == (360, 640, 3) and not sr.using_ai
