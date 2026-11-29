"""Built-in virtual backgrounds, generated procedurally on first run."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .paths import data_dir

W, H = 1920, 1080


def _grad(c0, c1, angle=0.4):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (xx / W * np.cos(angle) + yy / H * np.sin(angle))
    t = (t - t.min()) / (t.max() - t.min())
    c0, c1 = np.array(c0, np.float32), np.array(c1, np.float32)
    return c0 * (1 - t[..., None]) + c1 * t[..., None]


def _bokeh(img, n, colors, rmin, rmax, seed, blur=18):
    import cv2
    rng = np.random.default_rng(seed)
    layer = np.zeros_like(img)
    for _ in range(n):
        x, y = int(rng.uniform(0, W)), int(rng.uniform(0, H * 0.9))
        r = int(rng.uniform(rmin, rmax))
        col = np.array(colors[rng.integers(len(colors))], np.float32) * rng.uniform(0.4, 1.0)
        cv2.circle(layer, (x, y), r, col.tolist(), -1, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), blur)
    return np.clip(img + layer * 0.55, 0, 255)


def generate(force: bool = False) -> list[str]:
    import cv2
    out_dir = data_dir() / "backgrounds"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "studio_ember.png": lambda: _bokeh(_grad((22, 18, 40), (40, 30, 120), 0.9), 50,
                                           [(60, 90, 255), (40, 140, 255), (90, 60, 200)], 20, 90, 1),
        "midnight_bokeh.png": lambda: _bokeh(_grad((50, 20, 10), (20, 10, 8), 1.2), 90,
                                             [(255, 200, 120), (200, 120, 255), (120, 220, 255)], 15, 70, 2, 14),
        "soft_daylight.png": lambda: _bokeh(_grad((210, 200, 185), (160, 175, 190), 0.3), 30,
                                            [(255, 255, 255), (230, 240, 255)], 60, 200, 3, 40),
        "deep_space.png": lambda: _bokeh(_grad((40, 12, 20), (12, 8, 10), 0.7), 160,
                                         [(255, 255, 255), (255, 210, 180), (200, 200, 255)], 2, 6, 4, 2),
        "forest_mist.png": lambda: _bokeh(_grad((70, 110, 60), (140, 170, 150), 1.4), 40,
                                          [(160, 220, 180), (200, 240, 220)], 40, 140, 5, 36),
    }
    paths = []
    for name, fn in specs.items():
        p = out_dir / name
        if force or not p.exists():
            try:
                cv2.imwrite(str(p), fn().astype(np.uint8))
            except Exception:  # noqa: BLE001
                continue
        paths.append(str(p))
    return paths


def builtin_paths() -> list[str]:
    d = data_dir() / "backgrounds"
    return sorted(str(p) for p in Path(d).glob("*.png")) if d.exists() else []
