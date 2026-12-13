"""Open model registry, download + checksum verification.

All models are open-licensed and fetched from their upstream hosts on first
use; the Windows build bundles DEFAULT_SET. Optional models (Robust Video Matting, GPL-3.0) are
neither bundled nor fetched automatically: only the user's explicit download from the AI models
dialog fetches them. Nothing here is NVIDIA code or NVIDIA weights.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .log import get_logger
from .paths import bundled_models_dir, models_dir

log = get_logger("models")

HF = "https://huggingface.co"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    url: str
    sha256: str
    size: int
    license: str
    purpose: str
    optional: bool = False
    group: str = ""


MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    ModelSpec("dfn3_enc", "dfn3/enc.onnx", f"{HF}/tuuhin/deepfilternet3-onnx/resolve/31f1dc1b94b6ed0779cab3fc7f74df789d9f6fd7/enc.onnx",
              "403e5139ffe581d02ebbffd893d55d41dcda636a33f197dbe6d2435d53570e90", 1954583,
              "MIT OR Apache-2.0 (DeepFilterNet3, H. Schroeter et al.)", "Noise removal / Studio voice", group="dfn3"),
    ModelSpec("dfn3_erb_dec", "dfn3/erb_dec.onnx", f"{HF}/tuuhin/deepfilternet3-onnx/resolve/31f1dc1b94b6ed0779cab3fc7f74df789d9f6fd7/erb_dec.onnx",
              "911b07a1637fa3046f79d0398a44c03a48773405da75b935902e3730c30d5385", 3293339,
              "MIT OR Apache-2.0 (DeepFilterNet3, H. Schroeter et al.)", "Noise removal / Studio voice", group="dfn3"),
    ModelSpec("dfn3_df_dec", "dfn3/df_dec.onnx", f"{HF}/tuuhin/deepfilternet3-onnx/resolve/31f1dc1b94b6ed0779cab3fc7f74df789d9f6fd7/df_dec.onnx",
              "bc7de8974bb3ffe0cf8e86c6c43362a52454b14497469e17be5ed893b00fe9d2", 3341525,
              "MIT OR Apache-2.0 (DeepFilterNet3, H. Schroeter et al.)", "Noise removal / Studio voice", group="dfn3"),
    ModelSpec("yunet", "face/face_detection_yunet_2023mar.onnx",
              f"{HF}/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx",
              "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", 232589,
              "MIT (OpenCV Zoo YuNet)", "Face detection (auto frame, vignette, key light, eye contact)"),
    ModelSpec("face_landmarks", "face/face_landmarks_detector.onnx",
              f"{HF}/t9749/mediapipe-face-landmarker-onnx/resolve/5c3cc92b90fee044d05504404ed52983b3fd8eab/face_landmarks_detector.onnx",
              "3cdfb2d9d9b3cfea1420e399e4a580b020083f91440ca68d3682bd0f2626a2e3", 4921016,
              "Apache-2.0 (Google MediaPipe Face Landmarker)", "478-point face mesh with iris (eye contact)"),
    ModelSpec("modnet", "seg/modnet.onnx", f"{HF}/Xenova/modnet/resolve/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx",
              "07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9", 25888640,
              "Apache-2.0 (MODNet, ZHKKKe)", "Portrait matting (background effects, performance mode)"),
    ModelSpec("realesr_x4v3", "sr/realesr-general-x4v3.onnx",
              f"{HF}/JoPmt/Real_Esrgan_x2_Onnx_Tflite_Tfjs/resolve/6f8b8b64f28bb8a75bb6637e209584a3d39b8a6a/ano_test/realesr-general-x4v3.onnx",
              "bf44aff5d58baa77945f3c090e790e4847d45ee84e28a391b90966e7e48a5b0a", 4871786,
              "BSD-3-Clause (Real-ESRGAN general-x4v3, X. Wang et al.)", "AI video super resolution (quality mode)"),
    ModelSpec("rvm", "seg/rvm_mobilenetv3_fp32.onnx",
              "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
              "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828", 14975696,
              "GPL-3.0 (Robust Video Matting, PeterL1n)", "Temporal video matting (background effects, quality mode)",
              optional=True),
]}

#: what the installer bundles and "Download all" fetches: every model that is not optional
DEFAULT_SET = [k for k, m in MODELS.items() if not m.optional]

_lock = threading.Lock()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _candidates(spec: ModelSpec) -> list[Path]:
    return [models_dir() / spec.filename, bundled_models_dir() / spec.filename]


#: (path, size, mtime) of files already checked against their pinned hash in this process
_verified: dict[tuple, bool] = {}


def _matches(p: Path, spec: ModelSpec) -> bool:
    """Whether p is the pinned file: right size and SHA-256. The hash is computed once per file
    version per run (a few hundred milliseconds for all models), so a file changed on disk after
    its download is never loaded."""
    try:
        st = p.stat()
    except OSError:
        return False
    if st.st_size != spec.size:
        return False
    k = (str(p), st.st_size, st.st_mtime_ns)
    if k not in _verified:
        _verified[k] = sha256_file(p) == spec.sha256
        if not _verified[k]:
            log.warning("%s does not match its pinned SHA-256; not using it", p)
    return _verified[k]


def model_path(key: str) -> Optional[Path]:
    """Return a local path if the model exists and matches its pin (does not download)."""
    spec = MODELS[key]
    for p in _candidates(spec):
        if p.is_file() and _matches(p, spec):
            return p
    return None


def is_available(key: str) -> bool:
    return model_path(key) is not None


def ensure(key: str, progress: Optional[Callable[[str, int, int], None]] = None,
           allow_download: bool = True) -> Optional[Path]:
    """Return the local path of a model, downloading and verifying it if needed."""
    p = model_path(key)
    if p is not None:
        return p
    if not allow_download or os.environ.get("OPENBROADCAST_OFFLINE"):
        return None
    spec = MODELS[key]
    with _lock:
        p = model_path(key)
        if p is not None:
            return p
        dest = models_dir() / spec.filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading %s (%s) from %s", key, spec.license, spec.url)
        fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
        os.close(fd)
        try:
            req = urllib.request.Request(spec.url, headers={"User-Agent": "openbroadcast-model-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as out:
                total = int(r.headers.get("Content-Length") or spec.size)
                done = 0
                h = hashlib.sha256()
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if progress:
                        progress(key, done, total)
            digest = h.hexdigest()
            if digest != spec.sha256:
                raise IOError(f"checksum mismatch for {key}: {digest}")
            shutil.move(tmp, dest)
            log.info("Model %s ready at %s", key, dest)
            return dest
        except Exception as e:  # noqa: BLE001
            log.error("Failed to download %s: %s", key, e)
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return None


def ensure_all(keys: Optional[list[str]] = None, progress=None) -> dict[str, Optional[Path]]:
    return {k: ensure(k, progress) for k in (keys or DEFAULT_SET)}


@dataclass
class ModelStatus:
    key: str
    available: bool
    path: Optional[str]
    size: int
    license: str
    purpose: str
    optional: bool = False
    extra: dict = field(default_factory=dict)


def status() -> list[ModelStatus]:
    out = []
    for k, s in MODELS.items():
        p = model_path(k)
        out.append(ModelStatus(k, p is not None, str(p) if p else None, s.size, s.license, s.purpose, s.optional))
    return out
