import cv2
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


def test_auto_frame_zooms_enough_to_see_and_says_what_it_is_doing():
    """To 1.1.20 a face a quarter of the picture's height gave a crop of 1.3 times at the middle of
    the Zoom setting, and the effect did not say whether it had found a face at all."""
    from openbroadcast.video import effects as fx
    from openbroadcast.video.vision import Face
    af = fx.create_effect("auto_frame")
    af.configure({"zoom": 0.5})
    h, w = 720, 1280
    face = Face(np.array([560, 200, 140, 180], np.float32), np.zeros((5, 2), np.float32), 1.0)   # a quarter of the height
    cx, cy, crop_h = af.target(face, w, h)
    assert 1.55 < h / crop_h < 1.75                        # 0.25 / 0.41
    af.configure({"zoom": 1.0})
    assert 2.5 < h / af.target(face, w, h)[2] < 2.8        # 0.25 / 0.66
    af.configure({"zoom": 0.0})
    assert h / af.target(face, w, h)[2] == 1.0             # the widest setting still shows the whole picture
    assert af.doing(None, h) == "no face found"
    af.state = np.array([640, 360, 450], np.float32)
    assert af.doing(face, h) == "zoom 1.6x"


def test_the_open_upscaler_gives_way_when_it_cannot_keep_up_with_a_camera():
    """1.1.20, a 1080p camera upscaled to 3840x2160 while NVIDIA's SuperRes was loading: 147 ms a
    frame in OpenBroadcast's sharpened upscale, under five frames a second for the whole camera."""
    from openbroadcast.video import effects as fx

    class Ctx:
        hub = None
    sr = fx.create_effect("video_super_resolution")
    sr.realtime = True
    sr.ai_disabled = True
    sr.configure({"outputHeight": 144, "mode": "quality"})
    sr.open_budget_ms = 0.0                                # every frame is over the budget
    frame = np.random.default_rng(2).integers(0, 255, (72, 128, 3), dtype=np.uint8)
    outs = [sr.process(frame, Ctx()) for _ in range(7)]
    assert all(o.shape == (144, 256, 3) for o in outs)
    assert sr.fast > 0                                     # after five slow frames: a plain resize
    assert np.array_equal(outs[-1], cv2.resize(frame, (256, 144), interpolation=cv2.INTER_LINEAR))
    assert "plain resize" in (sr.last_engine or {}).get("detail", "")
    sr.configure({"outputHeight": 144, "mode": "quality"})  # a new setting is tried properly again
    assert sr.fast == 0
    sr.realtime = False                                    # a file is never hurried
    sr.open_budget_ms = 0.0
    for _ in range(7):
        sr.process(frame, Ctx())
    assert sr.fast == 0
