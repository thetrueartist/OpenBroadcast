"""Offline checks of compat/video_matrix.py: output comparison and the report. No GPU, no NVIDIA files."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compat"))
import video_matrix as vm  # noqa: E402


def _pnm(path: Path, img: np.ndarray) -> Path:
    h, w = img.shape[:2]
    magic = b"P6" if img.ndim == 3 else b"P5"
    path.write_bytes(magic + f"\n# comment\n{w} {h}\n255\n".encode() + img.astype(np.uint8).tobytes())
    return path


def test_configurations_cover_every_effect_of_both_runtimes():
    effects = {e for _k, _n, e, _a in vm.CONFIGS}
    assert effects == {"GreenScreen", "BackgroundBlur", "Denoising", "SuperRes", "ArtifactReduction",
                       "Upscale", "FaceBoxDetection", "LandmarkDetection", "GazeRedirection",
                       "BodyDetection", "BodyPoseEstimation", "FaceExpressions"}
    assert len({n for _k, n, _e, _a in vm.CONFIGS}) == len(vm.CONFIGS)
    assert all(n.split("_")[0] in vm.FEATURE for _k, n, _e, _a in vm.CONFIGS)


def test_image_comparison_reports_psnr_and_mask_iou(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (20, 30, 3))
    b = a.copy()
    b[0, 0, 0] = (b[0, 0, 0] + 10) % 256
    r = vm.compare_images(_pnm(tmp_path / "a.ppm", a), _pnm(tmp_path / "b.ppm", b), mask=False)
    assert r["max_abs_diff"] == 10 and r["psnr_db"] > 50
    assert vm.compare_images(tmp_path / "a.ppm", tmp_path / "a.ppm", mask=False)["psnr_db"] == "identical"
    m1 = np.zeros((10, 10), np.uint8)
    m1[:5] = 255
    m2 = np.zeros((10, 10), np.uint8)
    m2[:, :5] = 255
    r = vm.compare_images(_pnm(tmp_path / "m1.pgm", m1), _pnm(tmp_path / "m2.pgm", m2), mask=True)
    assert r["mask_iou"] == round(25 / 75, 4)


def test_ar_comparison_measures_box_overlap_and_landmark_error(tmp_path):
    base = {"feature": "LandmarkDetection", "boxes": [[10, 10, 100, 100]], "points": [[0, 0], [3, 4]],
            "confidence": [1, 1], "keypoints3d": [], "expressions": [], "gaze": [0, 0],
            "head_translation": [0, 0, 0]}
    other = dict(base, boxes=[[60, 10, 100, 100]], points=[[0, 0], [0, 0]])
    (tmp_path / "a.json").write_text(json.dumps(base))
    (tmp_path / "b.json").write_text(json.dumps(other))
    r = vm.compare_ar(tmp_path / "a.json", tmp_path / "b.json")
    assert r["box_iou"] == round(5000 / 15000, 4)
    assert r["points_mean_error"] == 2.5 and r["points_max_error"] == 5.0


def test_report_flags_a_missing_face_and_lists_every_run():
    runs = [{"name": "facebox", "ok": True, "ms_per_frame": 3.2, "first_failure": None},
            {"name": "greenscreen_m0", "ok": False, "ms_per_frame": None,
             "first_failure": {"step": "NvVFX_Load", "error": "CUDA error"}}]
    text = vm.report({"native": False, "input": None, "runs": runs})
    assert "no face" in text and "| facebox | auto frame | ok | 3.2 |" in text
    assert "FAILED" in text and "NvVFX_Load" in text


def test_harness_lookup_prefers_an_explicit_folder(tmp_path):
    for k in ("vfx", "ar"):
        (tmp_path / f"{k}_harness.exe").write_bytes(b"MZ")
    found = vm.harnesses(tmp_path / "work", str(tmp_path))
    assert found == {"vfx": tmp_path / "vfx_harness.exe", "ar": tmp_path / "ar_harness.exe"}


def _fake_harness(lines: list[dict]) -> list[str]:
    body = "\n".join(f"print({json.dumps(json.dumps(x))})" for x in lines)
    return [sys.executable, "-c", body]


def test_a_gpu_result_that_differs_from_the_cpu_check_fails_the_configuration(tmp_path):
    good = {"step": "check composite gpu", "ok": True, "match": True, "max_abs_diff": 1,
            "over_tolerance": 0, "tolerance": 2}
    bad = dict(good, step="check removal", match=False, max_abs_diff=40, over_tolerance=12)
    result = {"step": "result", "ok": True, "effect": "GreenScreen"}
    r = vm.run_one(_fake_harness([good, result]) + ["--composite"], {}, tmp_path, "a", 60)
    assert r["ok"] and len(r["checks"]) == 1
    r = vm.run_one(_fake_harness([good, bad, result]), {}, tmp_path, "b", 60)
    assert not r["ok"] and r["first_failure"]["step"] == "check removal"
    assert "up to 40" in r["first_failure"]["error"]
    # an older harness ignores --composite: no checks at all must not pass as a composite run
    r = vm.run_one(_fake_harness([result]) + ["--composite"], {}, tmp_path, "c", 60)
    assert not r["ok"] and "rebuild" in r["first_failure"]["error"]


def test_compositing_has_its_own_configuration():
    comp = [a for _k, n, e, a in vm.CONFIGS if n == "greenscreen_composite"]
    assert comp and "--composite" in comp[0] and vm.FEATURE["greenscreen"].startswith("background")


def test_report_lists_the_effect_stacks():
    stacks = [{"name": "stack_camera_blur", "status": "ok", "frame_ms": {"median": 21.5}, "realtime_30fps": True,
               "replay": {"denoise": {"identical": True}, "matte": {"identical": True}}},
              {"name": "stack_camera_replace", "status": "differs", "error": "a stage alone gave different output",
               "frame_ms": {"median": 40.0}, "realtime_30fps": False,
               "replay": {"denoise": {"identical": False}, "matte": {"identical": True}}}]
    text = vm.report({"native": False, "input": "x.ppm", "runs": [], "stacks": stacks})
    assert "## Effects together" in text
    assert "| stack_camera_blur | ok  | 21.5 | yes | none |" in text
    assert "| stack_camera_replace | differs a stage alone gave different output | 40.0 | no | denoise |" in text
