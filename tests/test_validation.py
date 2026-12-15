"""The in-app hardware test's runner, with the worker's test stand-in and the translator's
interpreter mode. These check the runner's bookkeeping (stages, resume, reporting, export); every
result they produce is labelled not hardware evidence, and the tests check that it is."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

from openbroadcast.nvidia.worker.client import LaunchSpec, default_command
from openbroadcast.validation import runner

ROOT = Path(__file__).resolve().parents[1]

#: stands in for `sasslift hw-validate --simulate`: writes the results file the stage reads
FAKE_HW_VALIDATE = r"""
import json, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
kernels = [{"name": f"k{i}", "status": "ok"} for i in range(93)] + [{"name": "k93", "status": "ok_within_tolerance"}]
(out / "results.json").write_text(json.dumps({"simulated": True, "kernels": kernels}))
"""


def _spec():
    return LaunchSpec(default_command(), {"OPENBROADCAST_WORKER_FAKE": "1", "PYTHONPATH": str(ROOT)}, str(ROOT))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENBROADCAST_GPU_VENDOR", "nvidia")
    rt = tmp_path / "home" / "runtimes"            # where the app accepts runtimes (trusted_location)
    for k in ("afx", "vfx"):
        (rt / k / "models").mkdir(parents=True)
    return {"nvidia_afx_dir": str(rt / "afx"), "nvidia_vfx_dir": str(rt / "vfx")}


def test_stand_in_results_are_never_reported_as_hardware(tmp_path, setup):
    logs = []
    r = runner.Run(tmp_path / "run", setup, logs.append, launch=_spec)
    st = r.run(stages=("environment", "gpu", "inference", "combined", "report"))
    s = st["stages"]
    assert s["gpu"]["status"] == "not_hardware"
    assert s["inference"]["status"] == "not_hardware"
    assert s["combined"]["status"] == "not_hardware"
    inf = s["inference"]["details"]
    assert inf["noise_removal"]["timing"]["calls"] > 100          # the whole clip went through the worker
    assert inf["ar"]["status"] == "skipped"
    comb = s["combined"]["details"]["audio_noise_and_echo"]
    assert all(v["engine"] == "nvidia-maxine" for v in comb["engines"].values())   # the stand-in's proxies
    report = (tmp_path / "run" / "report.md").read_text()
    rows = {ln.split("|")[1].strip(): ln for ln in report.splitlines() if ln.startswith("| ")}
    for stage in ("gpu", "inference", "combined"):      # the stages that need a GPU
        assert "not hardware evidence" in rows[stage] and "| passed |" not in rows[stage]


def test_translator_stage_reads_the_corpus_results(tmp_path, setup):
    script = tmp_path / "fake_hw_validate.py"
    script.write_text(FAKE_HW_VALIDATE)
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=_spec, translator_cmd=[sys.executable, str(script)])
    res = r._stage_translator()
    assert res["status"] == "not_hardware" and "SIMULATED" in res["summary"]
    assert res["details"]["counts"] == {"ok": 93, "ok_within_tolerance": 1}
    assert "94/94" in res["summary"]


_CORPUS_ERRORS = [
    {"name": "directed_conversions", "status": "WRONG_RESULT",
     "detail": "l: 6/3072 elements differ, first at [11]: np.uint32(0) vs np.uint32(2147483648)"},
    {"name": "sin_after_division", "status": "WRONG_RESULT", "detail": "out: max relative error 2.394e-05"},
    {"name": "atomic_return", "status": "WRONG_RESULT",
     "detail": "acc: 1/64 elements differ, first at [1]: np.int32(-3129) vs np.int32(1989)"},
    {"name": "atomic_return@gshared", "status": "WRONG_RESULT", "shared_in_global": True,
     "detail": "acc: 1/64 elements differ, first at [1]: np.int32(-3129) vs np.int32(77)"},
]


def _translator_stage(tmp_path, setup, kernels, build, name="run"):
    script = tmp_path / f"{name}.py"
    script.write_text("import json, sys\nfrom pathlib import Path\n"
                      "out = Path(sys.argv[sys.argv.index('--out') + 1]); out.mkdir(parents=True, exist_ok=True)\n"
                      f"(out / 'results.json').write_text(json.dumps({{'simulated': False, 'kernels': {kernels!r}}}))\n"
                      .replace("True", "True").replace("true", "True"))
    r = runner.Run(tmp_path / name, setup, lambda m: None, launch=_spec, translator_cmd=[sys.executable, str(script)])
    r.translator_build = build
    return r, r._stage_translator()


def test_a_kernel_the_corpus_gets_wrong_is_named_and_not_held_against_the_gpu(tmp_path, setup):
    """Four expected outputs of the pinned translator build's corpus are wrong (a NaN as a 64-bit
    integer, a sum judged where it cancels, a cell every thread writes). A GPU that differs in
    exactly those ways passes, and the summary and the report say which and why."""
    good = [{"name": f"k{i}", "status": "ok"} for i in range(99)]
    r, res = _translator_stage(tmp_path, setup, good + _CORPUS_ERRORS, "ba218da0ace896278dca57e1ea44d4d01f0a1f5a")
    assert res["status"] == "pass"
    assert "99/103 kernels as expected" in res["summary"]
    assert "4 of the others are errors of the test itself, not of the GPU" in res["summary"]
    assert res["details"]["failures"] == []
    assert [e["name"] for e in res["details"]["corpus_errors"]] == [k["name"] for k in _CORPUS_ERRORS]
    assert all(e["why"] for e in res["details"]["corpus_errors"])
    state = {"app": "t", "started": "now", "stages": {"translator": res}}
    report = runner.write_report(tmp_path / "run", state).read_text(encoding="utf-8")
    assert "## translator" in report and "Why the test is wrong" in report
    assert "| directed_conversions | l: 6/3072 elements differ" in report
    assert "did not give the expected output" not in report


@pytest.mark.parametrize("change", [
    # the same kernel differing in another way
    {"name": "directed_conversions", "status": "WRONG_RESULT", "detail": "l: 7/3072 elements differ, first at [11]: np.uint32(0) vs np.uint32(2147483648)"},
    {"name": "directed_conversions", "status": "WRONG_RESULT", "detail": "h: 6/512 elements differ, first at [3]: np.uint32(1) vs np.uint32(2)"},
    {"name": "sin_after_division", "status": "WRONG_RESULT", "detail": "out: max relative error 2.394e-03"},
    {"name": "sin_after_division", "status": "gpu_error", "detail": "out: max relative error 2.394e-05"},
    {"name": "atomic_return", "status": "WRONG_RESULT", "detail": "out: 3/64 elements differ, first at [1]: np.int32(1) vs np.int32(2)"},
    # another kernel
    {"name": "float_to_int", "status": "WRONG_RESULT", "detail": "out: 1/2560 elements differ, first at [694]: np.int32(0) vs np.int32(1)"},
])
def test_anything_else_such_a_kernel_does_is_a_failure(tmp_path, setup, change):
    kernels = [{"name": "k0", "status": "ok"}] + [k for k in _CORPUS_ERRORS if k["name"] != change["name"]] + [change]
    r, res = _translator_stage(tmp_path, setup, kernels, "ba218da0ace896278dca57e1ea44d4d01f0a1f5a")
    assert res["status"] == "fail"
    assert [k["name"] for k in res["details"]["failures"]] == [change["name"]]
    report = runner.write_report(tmp_path / "run", {"app": "t", "started": "now", "stages": {"translator": res}})
    assert "did not give the expected output" in report.read_text(encoding="utf-8")


def test_a_corpus_error_belongs_to_one_translator_build(tmp_path, setup):
    """The list is for the build whose corpus has the errors: with any other build, or one that
    cannot be told, the same results are failures."""
    kernels = [{"name": "k0", "status": "ok"}] + _CORPUS_ERRORS
    for i, build in enumerate(("", "0123456789abcdef0123", "ba218da0")):
        _, res = _translator_stage(tmp_path, setup, kernels, build, name=f"run{i}")
        assert res["status"] == "fail" and len(res["details"]["failures"]) == 4, build
        assert res["details"]["corpus_errors"] == []
    assert set(runner.CORPUS_ERRATA) == {"ba218da0ace8"}


def test_the_corpus_errors_are_those_of_the_pinned_translator():
    """When the pin moves to a build with the corrected corpus the list has to go with it."""
    import json
    pin = json.loads((Path(runner.__file__).resolve().parents[2] / "translator" / "PIN.json").read_text())
    assert set(runner.CORPUS_ERRATA) <= {pin["commit"][:12]}


def test_under_zluda_the_translator_stage_also_runs_the_shared_memory_variants(tmp_path, setup, monkeypatch):
    """Through ZLUDA the corpus's kernels that use shared memory run once more as the variants with
    that memory in global memory; one that ran on ordinary shared memory instead is a failure."""
    script = tmp_path / "fake_hw_validate.py"
    script.write_text(r"""
import json, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
asked = "--shared-in-global" in sys.argv
kernels = [{"name": f"k{i}", "status": "ok"} for i in range(5)]
if asked:
    kernels += [{"name": "k0@gshared", "status": "ok", "shared_in_global": True, "variant_launched": True},
                {"name": "k1@gshared", "status": "VARIANT_NOT_USED", "shared_in_global": True}]
(out / "results.json").write_text(json.dumps({"simulated": False, "kernels": kernels}))
""")
    direct = runner.Run(tmp_path / "direct", setup, lambda m: None, launch=_spec,
                        translator_cmd=[sys.executable, str(script)])._stage_translator()
    assert direct["status"] == "pass" and direct["details"]["shared_in_global"] == {"run": 0, "as_expected": 0}
    assert "global memory" not in direct["summary"]

    def zluda():
        spec = _spec()
        return LaunchSpec(spec.command, spec.env, spec.cwd, via="zluda")
    res = runner.Run(tmp_path / "zluda", setup, lambda m: None, launch=zluda,
                     translator_cmd=[sys.executable, str(script)])._stage_translator()
    assert res["status"] == "fail" and "with shared memory in global memory: 1/2" in res["summary"]
    assert res["details"]["shared_in_global"] == {"run": 2, "as_expected": 1}
    assert [k["name"] for k in res["details"]["failures"]] == ["k1@gshared"]


def test_runs_resume_after_the_last_finished_stage(tmp_path, setup):
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=_spec)
    r.run(stages=("environment",))
    calls = []
    r2 = runner.Run(tmp_path / "run", setup, calls.append, launch=_spec)
    r2.run(stages=("environment", "report"))
    assert any("done in an earlier run" in c for c in calls)
    r2.rerun("environment")
    assert not r2.done("environment")


def test_export_removes_personal_details(tmp_path, setup, monkeypatch):
    monkeypatch.setenv("USERNAME", "zelda")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    home = str(Path.home())
    (run_dir / "worker.log").write_text(f"loaded {home}/AppData/x.dll for zelda; zeldas stay\n")
    (run_dir / "audio").mkdir()
    (run_dir / "audio" / "x.wav").write_bytes(b"RIFF")
    z = runner.export(run_dir)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        log = zf.read("worker.log").decode()
    assert "audio/x.wav" not in names
    assert home not in log and "zelda " not in log and "zeldas" in log


def test_the_export_has_the_tests_own_pictures_and_no_others(tmp_path, setup):
    """What NVIDIA's models made of the drawn test frame, to compare with the same frame run offline."""
    run_dir = tmp_path / "run"
    (run_dir / "video").mkdir(parents=True)
    (run_dir / "video" / "denoise.png").write_bytes(b"\x89PNG picture")
    (run_dir / "video" / "notes.bin").write_bytes(b"x")
    (run_dir / "camera").mkdir()
    (run_dir / "camera" / "frame.png").write_bytes(b"\x89PNG of a room")
    (run_dir / "frame.png").write_bytes(b"\x89PNG elsewhere")
    with zipfile.ZipFile(runner.export(run_dir)) as zf:
        names = zf.namelist()
        assert zf.read("video/denoise.png") == b"\x89PNG picture"
    assert [n for n in names if not n.endswith((".md", ".json", ".jsonl", ".txt", ".log", ".csv"))] == ["video/denoise.png"]


def test_a_failing_stage_is_recorded_and_the_run_goes_on(tmp_path, setup):
    def broken():
        raise RuntimeError("no worker")
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=broken)
    st = r.run(stages=("gpu", "report"))
    assert st["stages"]["gpu"]["status"] == "error" and "no worker" in st["stages"]["gpu"]["summary"]
    assert json.loads((tmp_path / "run" / "results.json").read_text())["stages"]["report"]["status"] == "pass"


def test_the_corpus_stage_runs_without_launch_checking(tmp_path, setup):
    """A recorded run waits for the GPU after every launch. That is for finding which launch of
    NVIDIA's runtime faults; for the corpus it made the stage last over an hour on an RX 9070 XT
    (170 to 210 ms a launch, 200 timed launches for each of 103 kernels)."""
    script = tmp_path / "fake_hw_validate.py"
    script.write_text(r"""
import json, os, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
(out / "env.json").write_text(json.dumps({k: os.environ.get(k) for k in
                                         ("ZLUDA_CHECK_LAUNCHES", "ZLUDA_LOG_DIR", "ZLUDA_CC")}))
(out / "results.json").write_text(json.dumps({"simulated": True, "kernels": [{"name": "k0", "status": "ok"}]}))
""")

    def recorded():
        spec = _spec()
        return LaunchSpec(spec.command, {**spec.env, "ZLUDA_CHECK_LAUNCHES": "1", "ZLUDA_LOG_DIR": str(tmp_path / "t"),
                                         "ZLUDA_CC": "8.6"}, spec.cwd, via="zluda")
    runner.Run(tmp_path / "run", setup, lambda m: None, launch=recorded,
               translator_cmd=[sys.executable, str(script)])._stage_translator()
    env = json.loads((tmp_path / "run" / "translator" / "env.json").read_text())
    assert env == {"ZLUDA_CHECK_LAUNCHES": None, "ZLUDA_LOG_DIR": None, "ZLUDA_CC": "8.6"}


def test_the_performance_stage_times_what_a_user_switches_on(tmp_path, setup, monkeypatch):
    """In a worker that records nothing, through the application's runner; with the stand-in the
    figures are not hardware evidence, and say so."""
    monkeypatch.setattr(runner, "PERFORMANCE_FRAMES", 5)
    monkeypatch.setattr(runner, "PERFORMANCE_SIZES", ((320, 180),))
    started = []

    def recorded():
        spec = _spec()
        spec = LaunchSpec(spec.command, {**spec.env, "ZLUDA_CHECK_LAUNCHES": "1"}, spec.cwd, via="zluda")
        started.append(spec)
        return spec
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=recorded)
    try:
        res = r._performance()
    finally:
        if r.client is not None:
            r.client.stop()
    assert "ZLUDA_CHECK_LAUNCHES" not in r.client.launch.env      # the worker it timed recorded nothing
    assert res["status"] == "not_hardware"
    d = res["details"]
    blur = d["background_blur_180p"]
    assert blur["status"] == "not_hardware" and blur["fps"] > 0 and blur["timing"]["calls"] == 5
    assert blur["engines"] == {"background_blur": "nvidia-maxine"}
    assert blur["worker_ms_per_frame"]["video"]["frames"] == 5     # the worker's own account of those frames
    assert d["noise_removal_and_blur_180p"]["engines"] == {"video_noise_removal": "nvidia-maxine",
                                                          "background_blur": "nvidia-maxine"}
    assert d["eye_contact_180p"]["status"] == "skipped"            # no AR runtime in this set-up
    assert d["audio_noise_and_echo"]["timing"]["calls"] == 500
    state = {"app": "x", "started": "now", "stages": {"performance": res}}
    report = runner.write_report(tmp_path / "run", state).read_text()
    assert "## performance" in report and "| background_blur_180p | not hardware evidence" in report


@pytest.mark.parametrize("single", [False, True])
def test_the_performance_stage_runs_eye_contact_in_a_worker_of_its_own_as_the_application_does(
        tmp_path, setup, monkeypatch, single):
    """The application has a worker process for each of NVIDIA's runtimes: eye contact beside a
    video effect is two processes sharing the GPU, and that is what is timed. Set to one process,
    it is timed in one."""
    monkeypatch.setattr(runner, "PERFORMANCE_FRAMES", 3)
    monkeypatch.setattr(runner, "PERFORMANCE_SIZES", ((320, 180),))
    monkeypatch.setattr(runner, "PROFILE_FRAMES", 1)
    monkeypatch.setattr(runner, "PROFILE_SETTLE", 0.0)
    ar = tmp_path / "home" / "runtimes" / "ar"
    (ar / "models").mkdir(parents=True)
    started = []

    def launch():
        started.append(1)
        return _spec()
    r = runner.Run(tmp_path / "run", {**setup, "nvidia_ar_dir": str(ar), "nvidia_single_worker": single},
                   lambda m: None, launch=launch)
    try:
        res = r._performance()
    finally:
        if r.client is not None:
            r.client.stop()
    d = res["details"]
    both, eye, blur = d["blur_and_eye_contact_180p"], d["eye_contact_180p"], d["background_blur_180p"]
    assert both["status"] == eye["status"] == "not_hardware" and both["fps"] > 0
    assert both["engines"] == {"background_blur": "nvidia-maxine", "eye_contact": "nvidia-maxine"}
    assert both["worker_ms_per_frame"]["video"]["frames"] == both["worker_ms_per_frame"]["ar"]["frames"] == 3
    assert (both["processes"], eye["processes"], blur["processes"]) == ((1 if single else 2), 1, 1)
    assert (tmp_path / "run" / "worker-ar.log").is_file() is (not single)
    profiles = sum(1 for k in d if k.startswith("profile_"))
    assert len(started) == (1 if single else 2) + profiles            # and none of them is left running
    report = runner.write_report(tmp_path / "run", {"app": "x", "started": "now", "stages": {"performance": res}}).read_text()
    assert ("two worker processes" in report) is (not single)
    with zipfile.ZipFile(runner.export(tmp_path / "run")) as zf:
        assert ("worker-ar.log" in zf.namelist()) is (not single)


def test_the_performance_stage_times_noise_removal_as_a_user_ends_up_with_it(tmp_path, setup, monkeypatch):
    """Live noise removal gives NVIDIA's model a smaller picture when its frames take too long, and
    the model is then loaded at that size. Inside the frames that were timed, that made a figure of
    two sizes and a model load; and the case after it sent the frame's own size as an ordinary
    frame, NVIDIA's runtime loaded the model again inside it, and the case failed as "busy". The
    stage lets the effect choose first, and a model at another size is loaded as a load."""
    from openbroadcast.nvidia.worker import client as wc
    from openbroadcast.video import effects as fx
    monkeypatch.setattr(runner, "PERFORMANCE_FRAMES", 4)
    monkeypatch.setattr(runner, "PERFORMANCE_SIZES", ((1280, 720),))
    monkeypatch.setattr(runner, "PROFILE_FRAMES", 1)
    monkeypatch.setattr(runner, "PROFILE_SETTLE", 0.0)
    monkeypatch.setattr(fx.VideoNoiseRemoval, "SLOW_FRAMES", 3)
    monkeypatch.setattr(wc, "FRAME_TIMEOUT", 0.25)         # a frame may take less than a load does

    def slow():                                            # 50 ms a frame: more than a live frame has
        spec = _spec()
        return LaunchSpec(spec.command, {**spec.env, "OPENBROADCAST_WORKER_FAKE_FRAME": "0.05",
                                         "OPENBROADCAST_WORKER_FAKE_LOAD": "0.5"}, spec.cwd)
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=slow)
    try:
        res = r._performance()
    finally:
        if r.client is not None:
            r.client.stop()
    d = res["details"]
    alone, both = d["noise_removal_720p"], d["noise_removal_and_blur_720p"]
    assert alone["status"] == "not_hardware", alone
    assert "Denoising at 640x360" in alone["ran"]["video_noise_removal"]      # what the four frames were
    assert alone["timing"]["calls"] == 4 and alone["timing"]["max_ms"] < 250  # and no model load among them
    assert both["status"] == "not_hardware", both                              # the model at 720 lines again: a load
    assert both["engines"] == {"video_noise_removal": "nvidia-maxine", "background_blur": "nvidia-maxine"}
    assert both["timing"]["max_ms"] < 250


def test_the_profile_says_which_kernels_a_frame_goes_to(tmp_path, setup, monkeypatch):
    """Each model a few frames in a worker of its own with ZLUDA's launch profile on. The stand-in
    writes the profile's lines as ZLUDA does: a launch of one kernel a frame, a millisecond each."""
    monkeypatch.setattr(runner, "PERFORMANCE_FRAMES", 2)
    monkeypatch.setattr(runner, "PERFORMANCE_SIZES", ((320, 180),))
    monkeypatch.setattr(runner, "PROFILE_FRAMES", 4)
    monkeypatch.setattr(runner, "PROFILE_SETTLE", 0.0)
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=_spec)
    try:
        res = r._performance()
    finally:
        if r.client is not None:
            r.client.stop()
    assert "ZLUDA_PROFILE_LAUNCHES" not in r.client.launch.env     # the worker that was timed waits for nothing
    d = res["details"]
    blur = d["profile_background_blur_180p"]
    assert blur["status"] == "not_hardware" and blur["frames"] == 4
    # two frames before the four that count, and one after: only the four are in the figures
    assert (blur["launches_per_frame"], blur["wait_ms_per_frame"], blur["call_ms_per_frame"]) == (1.0, 1.0, 0.01)
    assert blur["kernels"] == [{"kernel": "fake_matte", "grid": [4, 1, 1], "block": [64, 1, 1],
                                "launches": 1.0, "wait_ms": 1.0, "call_ms": 0.01}]
    assert [k["kernel"] for k in d["profile_noise_removal_180p"]["kernels"]] == ["fake_denoise"]
    assert "profile_eye_contact_180p" not in d                     # no AR runtime in this set-up
    assert res["status"] == "not_hardware" and "fps" in res["summary"]
    lines = (tmp_path / "run" / "profile" / "background_blur.jsonl").read_text().splitlines()
    assert len(lines) == 7 and json.loads(lines[-1])["launches"] == 7
    state = {"app": "x", "started": "now", "stages": {"performance": res}}
    report = runner.write_report(tmp_path / "run", state).read_text()
    assert "### background_blur_180p: where the GPU's time goes" in report
    assert "In a frame: 1 launches, 0.01 ms in the launch calls and 1 ms waiting for the GPU" in report
    assert "| `fake_matte` | 4x1x1 | 64x1x1 | 1 | 1 | 0.01 |" in report
    assert "| profile_" not in report                              # not a row of the frames-a-second table
    with zipfile.ZipFile(runner.export(tmp_path / "run")) as zf:
        assert "profile/background_blur.jsonl" in zf.namelist()


def test_no_profile_without_zluda(tmp_path, setup, monkeypatch):
    """On an NVIDIA GPU nothing writes a profile: the cases are not run, and that is not a failure."""
    monkeypatch.setattr(runner, "PERFORMANCE_FRAMES", 2)
    monkeypatch.setattr(runner, "PERFORMANCE_SIZES", ((320, 180),))
    monkeypatch.setattr(runner, "PROFILE_FRAMES", 2)
    monkeypatch.setattr(runner, "PROFILE_SETTLE", 0.0)
    monkeypatch.setattr(runner, "_PROFILE_ENV", "NOT_ZLUDAS")
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=_spec)
    try:
        res = r._performance()
    finally:
        if r.client is not None:
            r.client.stop()
    p = res["details"]["profile_background_blur_180p"]
    assert p["status"] == "skipped" and "no launch profile" in p["why"]
    assert res["status"] == "not_hardware"
    report = runner.write_report(tmp_path / "run", {"app": "x", "started": "now", "stages": {"performance": res}}).read_text()
    assert "not run: no launch profile was written" in report


def test_a_profile_is_the_difference_of_two_lines(tmp_path):
    k = lambda name, n, wait, call=0.0, grid=(1, 1, 1): {"kernel": name, "grid": list(grid), "block": [8, 1, 1],
                                                         "launches": n, "wait_ms": wait, "call_ms": call}
    before = {"launches": 12, "wait_ms": 100.0, "call_ms": 1.0, "shapes": 3, "captured": 2,
              "kernels": [k("load_only", 10, 90.0), k("conv", 2, 10.0, 1.0)]}
    after = {"launches": 52, "wait_ms": 500.0, "call_ms": 5.0, "shapes": 4, "captured": 2,
             "kernels": [k("conv", 22, 310.0, 3.0), k("load_only", 10, 90.0), k("late", 10, 60.0, 1.0),
                         k("conv", 10, 40.0, 1.0, grid=(2, 1, 1))]}
    got = runner._profile_per_frame(before, after, 10)
    assert (got["launches_per_frame"], got["wait_ms_per_frame"], got["call_ms_per_frame"]) == (4.0, 40.0, 0.4)
    assert got["captured_launches"] == 0 and got["shapes"] == 4
    # longest first; the same kernel at another grid is another row; what only ran before is left out;
    # one the first line did not name counts from zero
    assert got["kernels"] == [
        {"kernel": "conv", "grid": [1, 1, 1], "block": [8, 1, 1], "launches": 2.0, "wait_ms": 30.0, "call_ms": 0.2},
        {"kernel": "late", "grid": [1, 1, 1], "block": [8, 1, 1], "launches": 1.0, "wait_ms": 6.0, "call_ms": 0.1},
        {"kernel": "conv", "grid": [2, 1, 1], "block": [8, 1, 1], "launches": 1.0, "wait_ms": 4.0, "call_ms": 0.1}]
    assert len(runner._profile_per_frame(before, after, 10, most=2)["kernels"]) == 2

    log = tmp_path / "log.jsonl"
    first = json.dumps({"status": "launch_profile", "launches": 1})
    log.write_text(first + "\n" + '{"status":"translated","note":"launch_profile"}\n' + '{"status":"launch_profile", broken\n'
                   + json.dumps({"status": "launch_profile", "launches": 2}) + "\n")
    assert runner._profile_line(log, 0)["launches"] == 1
    assert runner._profile_line(log, len(first) + 1)["launches"] == 2      # other lines and a torn one are passed over
    assert runner._profile_line(log, log.stat().st_size) is None
    assert runner._profile_line(tmp_path / "none.jsonl", 0) is None


def test_one_failed_video_check_does_not_hide_the_others(tmp_path, setup, monkeypatch):
    """1.1.19: blur failed, and compositing over a picture and over a colour were never tried."""
    from openbroadcast.nvidia.worker import client as wc

    def blur(self, frame, matte, strength):
        raise wc.WorkerError("NvVFXError: NvVFX_SetString(ModelDir) failed: NvCV status -2")
    monkeypatch.setattr(wc.VideoProxy, "blur", blur)
    monkeypatch.setattr(runner, "FRAME_CALLS", 2)
    monkeypatch.setattr(runner, "AUDIO_SECONDS", 0.2)
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=_spec)
    try:
        d = r._inference()["details"]
    finally:
        if r.client is not None:
            r.client.stop()
    assert d["video_blur"]["status"] == "fail" and "ModelDir" in d["video_blur"]["why"]
    assert {"video_matte", "video_denoise", "video_composite", "video_remove"} <= set(d)
    assert all(d[k]["status"] == "not_hardware" for k in ("video_matte", "video_composite", "video_remove"))


def test_the_export_has_the_applications_own_log(tmp_path, setup, monkeypatch):
    from openbroadcast.core.paths import logs_dir
    logs_dir().mkdir(parents=True, exist_ok=True)
    (logs_dir() / "openbroadcast.log").write_text("camera 1280x720@30: 29.9 fps in, 29.9 fps out\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with zipfile.ZipFile(runner.export(run_dir)) as zf:
        assert "29.9 fps out" in zf.read("app-logs/openbroadcast.log").decode()
