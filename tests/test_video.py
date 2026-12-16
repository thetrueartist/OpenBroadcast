import cv2
import time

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


def test_live_noise_removal_gives_nvidias_model_a_smaller_picture_when_it_cannot_keep_up(monkeypatch):
    """RX 9070 XT: NVIDIA's Denoising takes 89 ms a 1920x1080 frame, 11 frames a second for the
    whole camera. Live, the effect steps down and says so. How far is the user's choice, because it
    shows: 1.1.22 to 1.1.24 measured against thirty frames a second whatever the camera sent,
    counted their own resizing in NVIDIA's time, and went down to 640x360 of a 1080p camera, which
    looked worse with the effect than without. A file is never hurried."""
    from openbroadcast.core import catalog, engines
    from openbroadcast.video import effects as fx
    from openbroadcast.video import pipeline

    class Maxine:
        def __init__(self):
            self.sizes: list = []

        def denoise(self, frame, strength):
            self.sizes.append(frame.shape[:2])
            return frame

    class Hub:
        nvidia_requested, strict = True, False
        maxine = Maxine()

    class Ctx:
        hub = Hub()

    def effect(detail=None):
        nr = fx.create_effect("video_noise_removal")
        nr.SLOW_FRAMES = 3
        nr.configure({"strength": 0.0, **({"detail": detail} if detail else {})})
        return nr
    frame = np.zeros((1080, 1920, 3), np.uint8)

    # Balanced, the default: 720 lines of a 1080p camera, and never less
    nr = effect()
    assert nr.detail == "balanced" == catalog.BY_ID["video_noise_removal"].defaults()["detail"]
    assert nr.chain_steps(1920, 1080)["steps"][0][0] == "denoise"
    for _ in range(2):
        nr.took(89.0, 1920, 1080)
    nr.took(20.0, 1920, 1080)                              # one quick frame: the count starts again
    for _ in range(2):
        nr.took(89.0, 1920, 1080)
    assert nr.height == 0
    nr.took(89.0, 1920, 1080)                              # three slow frames running
    assert nr.height == 720
    assert nr.chain_steps(1920, 1080) is None              # on its own from now on, resized here
    out = nr.process(frame, Ctx())
    assert out.shape == frame.shape and Hub.maxine.sizes[-1] == (720, 1280)
    detail = nr.last_engine["detail"]
    assert nr.last_engine["engine"] == engines.NVIDIA and "1280x720" in detail and "89 ms a frame at 1920x1080" in detail
    for _ in range(12):
        nr.took(60.0, 1920, 1080)                          # still slower than the camera: no smaller for that
    assert nr.height == 720
    # Switched off and on again: the smaller picture is kept. NVIDIA's runtime keeps one size of
    # a model, so the frame's own size tried again is a model load, a second of slow frames, and
    # the smaller size loaded again.
    nr.reset()
    assert nr.chain_steps(1920, 1080) is None
    nr.process(frame, Ctx())
    assert Hub.maxine.sizes[-1] == (720, 1280)
    # a 1280x720 camera has nothing between its own size and too small: its own size
    assert nr.chain_steps(1280, 720) is not None
    for _ in range(12):
        nr.took(44.0, 1280, 720)
    assert nr.height == 0 and nr.chain_steps(1280, 720) is not None

    # Fast: down to 540 lines, never to 360
    nr = effect("fast")
    for _ in range(3):
        nr.took(89.0, 1920, 1080)
    assert nr.height == 540                                # 720 lines would take 40 ms, 540 take 22
    for _ in range(12):
        nr.took(60.0, 1920, 1080)
    assert nr.height == 540
    for _ in range(3):
        nr.took(44.0, 1280, 720)
    assert nr.height == 540 and nr.chain_steps(1280, 720) is None
    # Full: the frame's own size, however long it takes
    nr = effect("full")
    for _ in range(12):
        nr.took(500.0, 1920, 1080)
    assert nr.height == 0 and nr.chain_steps(1920, 1080) is not None
    # another choice starts from the frame's own size again
    nr = effect("fast")
    for _ in range(3):
        nr.took(89.0, 1920, 1080)
    assert nr.height == 540
    nr.configure({"strength": 0.0, "detail": "balanced"})
    assert nr.chain_steps(1920, 1080) is not None and nr.height == 0
    nr.configure({"strength": 1.0, "detail": "balanced"})  # a strength is no reason to
    for _ in range(3):
        nr.took(89.0, 1920, 1080)
    nr.configure({"strength": 0.0, "detail": "balanced"})
    assert nr.height == 720

    # Against what the camera sends, not against thirty frames a second: a webcam in low light
    # delivers 12.5, and 44 ms a frame keeps up with that
    assert pipeline.frame_budget_ms(12.5, 30) == 80.0 and pipeline.frame_budget_ms(25.0, 30) == 40.0
    assert round(pipeline.frame_budget_ms(0.0, 30), 1) == 33.3 == round(pipeline.frame_budget_ms(60.0, 60), 1)
    assert pipeline.frame_budget_ms(3.0, 30) == 100.0
    nr = effect("fast")
    nr.frame_budget_ms = 80.0
    for _ in range(12):
        nr.took(44.0, 1280, 720)
    assert nr.height == 0
    runner = pipeline.EffectRunner(realtime=True)
    runner.hub.nvidia_requested, runner.hub.maxine = True, Hub.maxine
    runner.update({"video_noise_removal": {"strength": 0.0}})
    runner.frame_budget_ms = 80.0
    runner.process(np.zeros((72, 128, 3), np.uint8))
    assert runner.effect("video_noise_removal").frame_budget_ms == 80.0    # the runner hands it on

    # NVIDIA's time is NVIDIA's call: the resizing here on either side of it is not counted
    nr = effect("fast")
    for _ in range(3):
        nr.took(50.0, 1920, 1080)
    assert nr.height == 720
    real = fx.cv2.resize

    def slow_resize(*a, **k):
        time.sleep(0.06)
        return real(*a, **k)
    monkeypatch.setattr(fx.cv2, "resize", slow_resize)
    for _ in range(4):
        nr.process(frame, Ctx())                           # 120 ms of resizing a frame, no time in NVIDIA's call
    assert nr.height == 720

    # a file: never
    nf = effect("fast")
    nf.realtime = False
    for _ in range(10):
        nf.took(500.0, 1920, 1080)
    assert nf.height == 0 and nf.chain_steps(1920, 1080) is not None


def test_the_key_light_relights_the_subject_and_nothing_else():
    """The key light changes the picture where the matte is and nowhere else, gives the same
    picture (to a level) from NVIDIA's matte in bytes as from the float one, and does not write
    into the frame it is given."""
    from openbroadcast.video.vision import Face
    h, w = 360, 640
    rng = np.random.default_rng(5)
    f = cv2.GaussianBlur(rng.integers(20, 120, (h, w, 3), dtype=np.uint8), (0, 0), 2)
    m8 = np.zeros((h, w), np.uint8)
    cv2.ellipse(m8, (w // 2, h // 2), (w // 6, h // 3), 0, 0, 360, 255, -1)
    face = Face(np.array([w * 0.42, h * 0.25, w * 0.16, h * 0.3], np.float32), np.zeros((5, 2), np.float32), 0.9)

    class Ctx:
        def __init__(self, bytes_matte, a_face=face):
            self.bytes_matte, self.face = bytes_matte, a_face

        def matte8(self):
            return m8 if self.bytes_matte else None

        def mask(self):
            return m8.astype(np.float32) / 255.0

        def primary_face(self):
            return self.face
    kl = fx.create_effect("virtual_key_light")
    kl.configure({"strength": 1.0, "warmth": 0.8})
    before = f.copy()
    out = kl.process(f, Ctx(False))
    np.testing.assert_array_equal(f, before)
    far = cv2.erode(255 - m8, np.ones((31, 31), np.uint8)) > 0           # well outside the subject
    inside = cv2.erode(m8, np.ones((31, 31), np.uint8)) > 0
    np.testing.assert_array_equal(out[far], f[far])
    assert out[inside].astype(float).mean() > f[inside].astype(float).mean() + 5      # a dim face is lit
    for a_face in (face, None):
        a = kl.process(f, Ctx(False, a_face)).astype(int)
        b = kl.process(f, Ctx(True, a_face)).astype(int)
        assert np.abs(a - b).max() <= 1
    # a highlight one pixel wide on a dim subject is too fine for the working picture to see: the
    # gain there takes it past white, where the product saturates (one that wrapped would turn it dark)
    spot = f.copy()
    spot[h // 2 + 40:h // 2 + 90, w // 2] = 252
    lit = kl.process(spot, Ctx(True))
    line = lit[h // 2 + 45:h // 2 + 85, w // 2]
    assert line[..., 2].min() == 255 and line.min() >= 200               # (the light is warm: red leads)
