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


def test_a_failing_stage_is_recorded_and_the_run_goes_on(tmp_path, setup):
    def broken():
        raise RuntimeError("no worker")
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=broken)
    st = r.run(stages=("gpu", "report"))
    assert st["stages"]["gpu"]["status"] == "error" and "no worker" in st["stages"]["gpu"]["summary"]
    assert json.loads((tmp_path / "run" / "results.json").read_text())["stages"]["report"]["status"] == "pass"
