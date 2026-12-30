"""The in-app hardware test's runner, with the worker's test stand-in and the translator's
interpreter mode. These check the runner's bookkeeping (stages, resume, reporting, export); every
result they produce is labelled not hardware evidence, and the tests check that it is."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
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


# -- 1.1.22 on an RX 9070 XT: the computer went down while the export was being written -------------

def _run_dir_with_logs(tmp_path, monkeypatch):
    """A finished run's folder and the application's logs, as export() finds them."""
    monkeypatch.setenv("OPENBROADCAST_HOME", str(tmp_path / "home"))
    run_dir = tmp_path / "run"
    (run_dir / "gpu").mkdir(parents=True)
    (run_dir / "video").mkdir()
    for name, text in (("report.md", "# report\n"), ("results.json", "{}"), ("state.json", "{}"),
                       ("worker.log", "worker 1 listening\n"), ("gpu/performance.csv", "a,b\n1,2\n")):
        (run_dir / name).write_text(text)
    (run_dir / "video" / "matte.png").write_bytes(b"\x89PNG picture")
    logs = runner.logs_dir()
    (logs / "openbroadcast.log").write_text("12:00:00 engine: started\n")
    (logs / "nvidia-worker-vfx.log").write_text("worker 2 listening\n")
    (logs / "translator.jsonl").write_text('{"status": "reused"}\n')
    return run_dir


def test_the_export_writes_the_report_and_the_applications_logs_first_and_each_to_the_disk(tmp_path, setup, monkeypatch):
    """The export of 1.1.22's run ended with the computer going down: a zip with no directory,
    holding the test's files up to its worker log and none of the application's own logs, which
    were to be written after them and are where the reason would have been. The report and the
    application's logs go in first, and each file is on the disk before the next is read."""
    run_dir = _run_dir_with_logs(tmp_path, monkeypatch)
    synced = []
    real = os.fsync
    monkeypatch.setattr(runner.os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    said = []
    z = runner.export(run_dir, progress=said.append)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
    assert names[:3] == ["report.md", "results.json", "state.json"]
    assert names[3:6] == ["app-logs/openbroadcast.log", "app-logs/nvidia-worker-vfx.log", "app-logs/translator.jsonl"]
    assert names[6:] == ["gpu/performance.csv", "worker.log", "video/matte.png"]
    by_file = sorted(synced.count(fd) for fd in set(synced))
    assert len(names) in by_file                           # the zip: once for every file in it
    assert said[:2] == ["Windows' record of crashes and display driver resets", "the report and the application's logs"]


def test_a_very_long_log_is_exported_by_its_end(tmp_path, setup, monkeypatch):
    """The translator's log had grown to 33 MB: read whole, with every name removed from it, in
    the interface's thread. The export has the latest lines of a log that long, and says so."""
    run_dir = _run_dir_with_logs(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, "EXPORT_TAIL", 4000)
    lines = [f"line {i:05d} of the translator's log" for i in range(1000)]
    (runner.logs_dir() / "translator.jsonl").write_text("\n".join(lines) + "\n")
    with zipfile.ZipFile(runner.export(run_dir)) as zf:
        got = zf.read("app-logs/translator.jsonl").decode().splitlines()
        whole = zf.read("worker.log").decode()
    assert got[0].startswith("[the first 0 MB of this file's 0 MB are left out]")
    assert got[-1] == lines[-1] and got[1] in lines and lines[0] not in got      # whole lines, the last ones
    assert 100 < len(got) < 140
    assert whole == "worker 1 listening\n"                # a short one is all there
    (run_dir / "worker.log").write_bytes(b"one\r\ntwo\rthree\n")          # as Windows writes a log
    with zipfile.ZipFile(runner.export(run_dir)) as zf:
        assert zf.read("worker.log") == b"one\ntwo\nthree\n"


def test_a_source_that_cannot_be_read_does_not_lose_the_rest(tmp_path, setup, monkeypatch):
    run_dir = _run_dir_with_logs(tmp_path, monkeypatch)
    real = runner._export_text

    def refuse(f, pats):
        if f.name == "openbroadcast.log":
            raise PermissionError("in use by another process")
        return real(f, pats)
    monkeypatch.setattr(runner, "_export_text", refuse)
    with zipfile.ZipFile(runner.export(run_dir)) as zf:
        names = zf.namelist()
        notes = zf.read("export-notes.txt").decode()
    assert "app-logs/openbroadcast.log" not in names and "app-logs/translator.jsonl" in names
    assert "worker.log" in names and "video/matte.png" in names
    assert "app-logs/openbroadcast.log: PermissionError: in use by another process" in notes


def test_an_export_says_on_the_disk_what_it_is_about_to_do_and_the_next_one_where_the_last_stopped(
        tmp_path, setup, monkeypatch, caplog):
    """The computer went down under 1.1.22's export twice, and nothing was left that said at what.
    Every step is written to a trail, and on the disk, before it is taken. An export that finds
    the trail of one that did not finish puts it at the front of its zip, and says so in the log."""
    import logging
    run_dir = _run_dir_with_logs(tmp_path, monkeypatch)
    assert runner.unfinished_export() == ""
    runner.export(run_dir)
    trail = runner.progress_file().read_text().splitlines()
    assert trail[-1].endswith("finished") and runner.unfinished_export() == ""
    steps = [ln.split(" ", 2)[2] for ln in trail]
    assert steps[0].startswith("export of run by ")
    assert steps.index("reading system-events.txt") < steps.index("reading report.md") < steps.index(
        "reading app-logs/openbroadcast.log") < steps.index("reading worker.log") < steps.index("closing the zip")

    real = runner._export_text

    class Down(BaseException):                             # nothing catches it: as the computer going down
        pass

    def dies(f, pats):
        if f.name == "worker.log":
            raise Down()
        return real(f, pats)
    monkeypatch.setattr(runner, "_export_text", dies)
    with pytest.raises(Down):
        runner.export(run_dir)
    assert runner.progress_file().read_text().splitlines()[-1].endswith("reading worker.log")
    stopped = runner.unfinished_export()
    assert stopped and "reading worker.log" in stopped

    monkeypatch.setattr(runner, "_export_text", real)
    with caplog.at_level(logging.WARNING, logger="openbroadcast.validation"):
        z = runner.export(run_dir)
    assert any("the last export did not finish; it stopped after:" in r.getMessage() and "reading worker.log"
               in r.getMessage() for r in caplog.records)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        assert zf.read("last-export-progress.txt").decode().strip().endswith("reading worker.log")
    assert names[0] == "last-export-progress.txt" and names[1] == "report.md"
    assert runner.unfinished_export() == ""                # this one finished
    with zipfile.ZipFile(runner.export(run_dir)) as zf:
        assert "last-export-progress.txt" not in zf.namelist()


SYSTEM_LOG = """Event[0]:
  Log Name: System
  Source: Microsoft-Windows-Kernel-Power
  Date: 2026-12-15T15:21:40.000
  Event ID: 41
  Level: Critical
  Computer: STUDIO-PC
  Description:
The system has rebooted without cleanly shutting down first.

Event[1]:
  Log Name: System
  Source: Display
  Date: 2026-12-15T15:20:11.000
  Event ID: 4101
  Computer: STUDIO-PC
  Description:
Display driver amdkmdag stopped responding and has successfully recovered.
"""
APPLICATION_LOG = """Event[0]:
  Log Name: Application
  Source: Application Error
  Event ID: 1000
  Description:
Faulting application name: chrome.exe, version: 1.2.3

Event[1]:
  Log Name: Application
  Source: Application Error
  Event ID: 1000
  Description:
Faulting application name: OpenBroadcastCLI.exe, faulting module name: amdhip64_7.dll

Event[2]:
  Log Name: Application
  Source: Windows Error Reporting
  Event ID: 1001
  Description:
Fault bucket LKD_0x141_Tdr:6_IMAGE_amdkmdag.sys, type 0. Event Name: LiveKernelEvent
"""


def test_the_export_has_what_windows_recorded_about_the_computer_going_down(tmp_path, setup, monkeypatch):
    """When a test ends with the computer down, the reason is in Windows' own logs: a stop error, a
    restart no shutdown came before, the display driver reset, a crash of one of this
    application's processes. Those of the last week are in the export, and no other program's."""
    run_dir = _run_dir_with_logs(tmp_path, monkeypatch)
    monkeypatch.setenv("COMPUTERNAME", "STUDIO-PC")
    asked = []

    def wevtutil(log, query, count=40):
        asked.append((log, query))
        return SYSTEM_LOG if log == "System" else APPLICATION_LOG
    monkeypatch.setattr(runner, "_wevtutil", wevtutil)
    with zipfile.ZipFile(runner.export(run_dir)) as zf:
        names = zf.namelist()
        ev = zf.read("system-events.txt").decode()
    assert names[0] == "system-events.txt"                 # before anything else: it is why the last one stopped
    assert [a[0] for a in asked] == ["System", "Application"]
    assert "EventID=41" in asked[0][1] and "EventID=4101" in asked[0][1] and "604800000" in asked[0][1]
    assert "rebooted without cleanly shutting down" in ev and "amdkmdag stopped responding" in ev
    assert "OpenBroadcastCLI.exe" in ev and "LiveKernelEvent" in ev
    assert "chrome.exe" not in ev                          # another program's crash is not ours to share
    assert "STUDIO-PC" not in ev and "<redacted>" in ev    # nor the computer's name
    # nothing recorded, or not Windows: no empty file
    monkeypatch.setattr(runner, "_wevtutil", lambda log, query, count=40: "")
    with zipfile.ZipFile(runner.export(run_dir)) as zf:
        assert "system-events.txt" not in zf.namelist()
    assert runner._wevtutil.__name__ == "<lambda>" and runner.system_events() == ""


def test_an_export_that_was_cut_short_can_still_be_read(tmp_path, setup, monkeypatch):
    """A zip's list of contents is written last, so an export the computer went down under opens
    in no program. Every file that was written completely is still in it, behind its own header:
    scripts/recover_export.py reads them out. As 1.1.22's export was read."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import recover_export
    finally:
        sys.path.pop(0)
    run_dir = _run_dir_with_logs(tmp_path, monkeypatch)
    (runner.logs_dir() / "openbroadcast.log").write_text("the application's log\n" * 500)
    whole = runner.export(run_dir).read_bytes()
    with zipfile.ZipFile(runner.export(run_dir)) as zf:
        names = zf.namelist()
        offsets = {i.filename: i.header_offset for i in zf.infolist()}
    cut = tmp_path / "cut.zip"
    cut.write_bytes(whole[:offsets["worker.log"] + 40])     # down while the seventh file was being written
    with pytest.raises(zipfile.BadZipFile):
        zipfile.ZipFile(cut)
    found = recover_export.recover(cut, tmp_path / "out")
    got = {name: state for name, _size, state in found}
    before = names[:names.index("worker.log")]
    assert [n for n, st in got.items() if st == "ok"] == before
    assert before[:4] == ["report.md", "results.json", "state.json", "app-logs/openbroadcast.log"]
    assert (tmp_path / "out" / "app-logs" / "openbroadcast.log").read_text() == "the application's log\n" * 500
    assert got.get("worker.log", "cut off") != "ok"
    # a member that names a path outside the folder is not written there
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../outside.txt", "x")
        zf.writestr("inside.txt", "y")
    found = dict((n, st) for n, _s, st in recover_export.recover(evil, tmp_path / "safe"))
    assert found["../outside.txt"].startswith("not written") and found["inside.txt"] == "ok"
    assert not (tmp_path / "outside.txt").exists() and (tmp_path / "safe" / "inside.txt").read_text() == "y"


def test_the_gpu_counters_say_what_else_used_the_gpu_and_the_computers_memory(tmp_path):
    """1.1.22's test timed NVIDIA's models while the application's own effects took 40% of the GPU:
    its figures were that much short, and nothing in the report said so. The counters name the
    processes that were there before a stage started (not its own workers, which start after) and
    what they took; and the computer's memory, which a GPU out of its own borrows."""
    from openbroadcast.validation import gpu_monitor
    host = "\\\\PC"
    head = [f"{host}\\GPU Adapter Memory(luid_0x0_0x1AD85_phys_0)\\Dedicated Usage",
            f"{host}\\GPU Adapter Memory(luid_0x0_0x1AD85_phys_0)\\Shared Usage",
            f"{host}\\GPU Engine(pid_5868_luid_0x0_0x1AD85_phys_0_eng_2_engtype_Compute 0)\\Utilization Percentage",
            f"{host}\\GPU Engine(pid_5868_luid_0x0_0x1AD85_phys_0_eng_0_engtype_3D)\\Utilization Percentage",
            f"{host}\\GPU Engine(pid_77_luid_0x0_0x1AD85_phys_0_eng_2_engtype_Compute 0)\\Utilization Percentage",
            f"{host}\\Memory\\Available MBytes", f"{host}\\Memory\\% Committed Bytes In Use"]
    rows = [["t0", str(5 << 30), str(1 << 30), "20", "3", "0.2", "9000", "61.5"],
            ["t1", str(11 << 30), str(3 << 30), "40", "1", " ", "2100", "93.25"],
            ["t2", str(6 << 30), "0", "30", "0", "0.4", "7000", "70"]]
    f = tmp_path / "gpu.csv"
    with open(f, "w", newline="") as fh:
        csv.writer(fh, quoting=csv.QUOTE_ALL).writerows([["(PDH-CSV 4.0)"] + head] + rows)
    s = gpu_monitor.summarise(f)
    assert s["peak_dedicated_vram_mib"] == {"0x0_0x1AD85": 11264.0}
    assert s["peak_shared_gpu_memory_mib"] == {"0x0_0x1AD85": 3072.0}
    assert s["system_memory"] == {"least_available_mib": 2100, "peak_committed_percent": 93.2}
    assert s["other_processes_on_compute"] == {"mean_percent": 30.0, "processes": [
        {"pid": 5868, "mean_percent": 30.0, "peak_percent": 40.0}]}       # pid 77 took nothing worth naming
    assert r"\Memory\Available MBytes" in gpu_monitor.COUNTERS
    # and the report says it in words, where the figures are read
    state = {"app": "x", "started": "now", "stages": {"performance": {
        "status": "pass", "summary": "", "details": {"gpu": s, "background_blur_720p": {"status": "pass", "fps": 76.1}}}}}
    (tmp_path / "run").mkdir()
    report = runner.write_report(tmp_path / "run", state).read_text()
    assert ("other programs used 30% of the GPU's compute engine on average (the busiest, process 5868: 30%, "
            "at most 40%). Its timings are short by what they took.") in report
    assert "The computer's memory was nearly used up during this stage: 2100 MiB free at the least, 93.2%" in report
    assert "The GPU borrowed up to 3072 MiB of the computer's memory" in report
    quiet = {"samples": 3, "system_memory": {"least_available_mib": 20000, "peak_committed_percent": 41.0},
             "other_processes_on_compute": {"mean_percent": 1.5, "processes": [{"pid": 1, "mean_percent": 1.5, "peak_percent": 3}]}}
    assert runner._counter_notes(quiet) == []              # nothing worth a sentence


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


def _matrix_run(tmp_path, setup, monkeypatch, setting_on: bool):
    """The matrix stage with the stand-in worker, recording each worker's environment."""
    from openbroadcast.nvidia.worker import client as wc
    monkeypatch.setattr(runner, "PERFORMANCE_SIZES", ((320, 180), (480, 270)))
    monkeypatch.setattr(runner, "MATRIX_CALLS", 2)
    monkeypatch.setattr(runner, "WARM_SECONDS", 0.02)
    monkeypatch.setattr(runner, "_test_frame", lambda w=320, h=180: np.zeros((h, w, 3), np.uint8) + 60)
    envs = []
    start = wc.WorkerClient.start

    def recorded(self, *a, **k):
        envs.append(dict(self.launch.env))
        return start(self, *a, **k)
    monkeypatch.setattr(wc.WorkerClient, "start", recorded)

    def launch():
        spec = _spec()
        # the application's worker, as started with the setting on
        env = {**spec.env, "ZLUDA_WMMA": "1"} if setting_on else spec.env
        return LaunchSpec(spec.command, env, spec.cwd)
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=launch)
    return r, r._matrix(), envs


@pytest.mark.parametrize("setting_on", [False, True])
def test_the_matrix_stage_runs_each_model_with_and_without_rdna4s_matrix_instructions(
        tmp_path, setup, monkeypatch, setting_on):
    """A pass each way that loads and compiles, then the ways in turns, each pass a new worker with or
    without ZLUDA_WMMA whatever the setting is; every pass's output compared byte for byte. The
    stand-in's figures are not hardware evidence."""
    r, res, envs = _matrix_run(tmp_path, setup, monkeypatch, setting_on)
    assert [e.get("ZLUDA_WMMA") for e in envs] == [None, "1", "1", None, None, "1"]
    assert res["status"] == "not_hardware"
    d = res["details"]
    assert set(d) >= {"denoise_720p", "denoise_270p", "matte", "superres", "audio_noise_removal"}
    assert "eye_contact" not in d                                  # no AR runtime in this set-up
    for v in d.values():
        assert v["status"] == "not_hardware" and v["same_output"] and v["repeatable"]
        # what loads the model is never among the passes that are timed
        assert len(v["emulated"]["passes_ms"]) == len(v["matrix"]["passes_ms"]) == 2
        assert v["speed"] in ("same code", "faster", "slower", "no clear difference")
    assert d["superres"]["speed"] == d["audio_noise_removal"]["speed"] == "same code"
    assert res["summary"].startswith(f"{len(d)}/{len(d)} outputs the same byte for byte")
    report = runner.write_report(tmp_path / "run", {"app": "x", "started": "now", "stages": {"matrix": res}}).read_text()
    assert "## RDNA4 matrix instructions" in report and "| denoise_720p | not hardware evidence (test stand-in) | yes |" in report


def test_a_model_that_carries_something_from_frame_to_frame_is_not_taken_for_one_that_changes(
        tmp_path, setup, monkeypatch):
    """NVIDIA's noise removal, matte and audio models give another output for the same input again: in
    1.1.27's run on an RX 9070 XT "a model gave two outputs for one input" for four of the seven, all of
    them right. The stage compares what the passes gave after as many frames."""
    monkeypatch.setenv("OPENBROADCAST_WORKER_FAKE", "1")
    monkeypatch.setenv("OPENBROADCAST_WORKER_FAKE_STATE", "1")
    kept = []
    real = runner.Run._matrix_pass
    monkeypatch.setattr(runner.Run, "_matrix_pass", lambda *a: kept.append(real(*a)) or kept[-1])
    _, res, _ = _matrix_run(tmp_path, setup, monkeypatch, False)
    for name in ("denoise_720p", "denoise_270p", "audio_noise_removal"):
        assert not runner._same_output(kept[0][0][name]["out"], kept[0][0][name]["again"])
    assert len(kept) == 6 and all(v["same_output"] and v["repeatable"] for v in res["details"].values())


@pytest.mark.parametrize("only_once_warm", [False, True])
def test_a_model_whose_output_changes_with_the_matrix_instructions_fails_the_stage(
        tmp_path, setup, monkeypatch, only_once_warm):
    real_pass = runner.Run._matrix_pass

    def another_output(self, way, timed, cases, rts):
        out, fake = real_pass(self, way, timed, cases, rts)
        for r in out.values() if way == "matrix" else ():
            # every output of theirs, or only what a later pass gives after the first call
            for k in ("again",) if only_once_warm else ("out", "again"):
                if timed or not only_once_warm:
                    r[k] = np.asarray(r[k]).copy()
                    r[k].flat[-1] += 1
        return out, fake
    monkeypatch.setattr(runner.Run, "_matrix_pass", another_output)
    monkeypatch.setenv("OPENBROADCAST_WORKER_FAKE", "1")
    r, res, _ = _matrix_run(tmp_path, setup, monkeypatch, False)
    # the stand-in is never hardware evidence, so check the verdict the stage would give on a GPU
    assert all(not v["same_output"] for v in res["details"].values())
    report = runner.write_report(tmp_path / "run", {"app": "x", "started": "now", "stages": {"matrix": res}}).read_text()
    assert all(v["repeatable"] != only_once_warm for v in res["details"].values())
    note = " (one way gave two outputs for the same frames)" if only_once_warm else ""
    assert f"| denoise_720p | not hardware evidence (test stand-in) | NO{note} |" in report


def _speeds(**passes):
    d = {k: {"emulated": {"passes_ms": e}, "matrix": {"passes_ms": m}} for k, (e, m) in passes.items()}
    return d, runner._matrix_speeds(d)["error"]


def test_a_model_is_faster_or_slower_only_beyond_what_the_same_code_measures():
    # 1.1.27 on an RX 9070 XT, one pass each way: SuperRes has none of the multiplies, and measured
    # 1.8 times slower. Nothing smaller than that says anything about the others.
    d, error = _speeds(superres=([10.755], [19.317]), audio_noise_removal=([240.8], [322.909]),
                       denoise_720p=([41.487], [24.795]), denoise_1080p=([96.637], [42.162]),
                       face_boxes=([2.939], [4.994]), matte=([12.542], [26.116]))
    assert error == 1.8
    assert {k: v["speed"] for k, v in d.items()} == {
        "superres": "same code", "audio_noise_removal": "same code", "denoise_720p": "no clear difference",
        "denoise_1080p": "faster", "face_boxes": "no clear difference", "matte": "slower"}
    # passes that agree, and a control that does: a small difference is one
    d, error = _speeds(superres=([10.0, 10.1], [10.1, 10.0]), a=([12.0, 12.1], [10.0, 10.1]),
                       b=([10.0, 10.1], [12.0, 12.1]), overlapping=([10.0, 13.0], [9.0, 10.5]))
    assert error == 1.01 and [d[k]["speed"] for k in ("a", "b", "overlapping")] == [
        "faster", "slower", "no clear difference"]
    # a control whose own two passes are apart says as much
    d, error = _speeds(superres=([10.0, 20.0], [15.0, 15.0]), a=([15.0, 15.1], [10.0, 10.1]))
    assert error == 2.0 and d["a"]["speed"] == "no clear difference"
    # without a control nothing is known of the error
    d, error = _speeds(a=([20.0, 20.1], [10.0, 10.1]))
    assert error is None and d["a"]["speed"] == "no clear difference"


def test_a_model_is_warm_before_it_is_timed():
    calls = []
    t = time.monotonic()
    runner._warm(lambda: calls.append(time.sleep(0.002)), 0.05)
    assert time.monotonic() - t >= 0.05 and len(calls) > 1
    calls.clear()
    runner._warm(lambda: calls.append(1), 0.0)
    assert not calls


def test_outputs_are_the_same_only_to_the_bit():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert runner._same_output(a, a.copy())
    b = a.copy()
    b[1, 2] = np.nextafter(b[1, 2], np.float32(100))
    assert not runner._same_output(a, b)                            # one unit in the last place
    assert not runner._same_output(a, a.astype(np.float64))         # the same values in another type
    assert not runner._same_output(a, a.reshape(4, 3))
    assert runner._same_output([[1, 2, 3, 4]], [[1, 2, 3, 4]]) and not runner._same_output([[1, 2, 3, 4]], [])


def test_the_matrix_stage_is_a_stage_of_its_own_before_the_report():
    assert runner.STAGES[-2:] == ("matrix", "report")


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
    monkeypatch.setattr(runner, "PERFORMANCE_SIZES", ((1920, 1080),))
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
    alone, both = d["noise_removal_1080p"], d["noise_removal_and_blur_1080p"]
    assert alone["status"] == "not_hardware", alone
    # what the four frames were: 720 lines, the least the effect's own default gives NVIDIA's model
    assert "Denoising at 1280x720" in alone["ran"]["video_noise_removal"]
    assert alone["timing"]["calls"] == 4 and alone["timing"]["max_ms"] < 250  # and no model load among them
    assert both["status"] == "not_hardware", both                              # the model at 720 lines again: a load
    assert both["engines"] == {"video_noise_removal": "nvidia-maxine", "background_blur": "nvidia-maxine"}
    assert both["timing"]["max_ms"] < 250
    assert "Denoising at 1280x720" in both["ran"]["video_noise_removal"]


def test_the_audio_timing_waits_out_its_own_models_first_blocks(tmp_path, setup, monkeypatch):
    """1.1.24 on an RX 9070 XT: every NVIDIA model ran and the performance stage was FAILED, for one
    line, "audio_noise_and_echo: NVIDIA's runtime is loading a model". The test had asked for a
    block in the moments after its own model's load, when a block that is not answered in 20 ms is
    told to come back, as the microphone's is. The test waits; a live caller is what does not."""
    monkeypatch.setattr(runner, "PERFORMANCE_FRAMES", 2)
    monkeypatch.setattr(runner, "PERFORMANCE_SIZES", ((320, 180),))
    monkeypatch.setattr(runner, "PROFILE_FRAMES", 1)
    monkeypatch.setattr(runner, "PROFILE_SETTLE", 0.0)

    def slow_start():
        spec = _spec()
        return LaunchSpec(spec.command, {**spec.env, "OPENBROADCAST_WORKER_FAKE_AUDIO_WARMUP": "0.08"}, spec.cwd)
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=slow_start)
    try:
        res = r._performance()
    finally:
        if r.client is not None:
            r.client.stop()
    audio = res["details"]["audio_noise_and_echo"]
    assert audio["status"] == "not_hardware", audio        # "fail: NVIDIA's runtime is loading a model" before
    assert audio["timing"]["calls"] == 500 and "late_blocks" not in audio
    assert res["status"] == "not_hardware"


def test_the_tests_own_workers_are_not_other_programs_on_the_gpu(tmp_path, setup, monkeypatch):
    """typeperf lists the processes that are there when it starts, and it starts late enough, now
    and then, to list a worker the stage has just started: 1.1.24's report said another program
    had taken 26% of the GPU during the performance stage, and it was the stage's own worker."""
    from openbroadcast.nvidia.worker.client import WorkerClient
    from openbroadcast.validation import gpu_monitor
    host = "\\\\PC"
    head = [f"{host}\\GPU Engine(pid_21596_luid_0x0_0x1AB8C_phys_0_eng_2_engtype_Compute 0)\\Utilization Percentage",
            f"{host}\\GPU Engine(pid_300_luid_0x0_0x1AB8C_phys_0_eng_2_engtype_Compute 0)\\Utilization Percentage"]
    f = tmp_path / "gpu.csv"
    with open(f, "w", newline="") as fh:
        csv.writer(fh, quoting=csv.QUOTE_ALL).writerows([["(PDH-CSV 4.0)"] + head, ["t0", "30", "8"], ["t1", "20", "12"]])
    assert [p["pid"] for p in gpu_monitor.summarise(f)["other_processes_on_compute"]["processes"]] == [21596, 300]
    mine = gpu_monitor.summarise(f, own_pids={21596})["other_processes_on_compute"]
    assert mine == {"mean_percent": 10.0, "processes": [{"pid": 300, "mean_percent": 10.0, "peak_percent": 12.0}]}
    assert "other_processes_on_compute" not in gpu_monitor.summarise(f, own_pids={21596, 300})
    # a stage passes the workers it started itself, and no others
    seen = {}

    class Sampler:
        def __init__(self, path):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def summary(self, own_pids=()):
            seen["own"] = set(own_pids)
            return {}
    monkeypatch.setattr(gpu_monitor, "GpuSampler", Sampler)
    WorkerClient.started_pids.add(4242)                    # the application's own, started before the stage
    r = runner.Run(tmp_path / "run", setup, lambda m: None, launch=_spec)

    def stage():
        c = r._worker()
        seen["worker"] = {c.proc.pid, c.hello["pid"]}
        return {"status": "pass"}
    try:
        r._sampled("x", stage)
        assert seen["own"] == seen["worker"] and 4242 not in seen["own"]
        # the next stage uses the worker this one started: it is still the test's own (1.1.25's
        # report said of it "other programs used 12.1% of the GPU's compute engine")
        seen.pop("own")
        r._sampled("y", lambda: {"status": "pass"})
        assert seen["own"] == seen["worker"]
    finally:
        r.client.stop()
    # Windows hands a process id out again: a worker of the test with the id a worker of the
    # application had before the test began is the test's
    earlier = sorted(seen["worker"])
    r2 = runner.Run(tmp_path / "run2", setup, lambda m: None, launch=_spec)
    WorkerClient.started_log.extend(earlier)               # (as WorkerClient.start records them)
    r2._sampled("z", lambda: {"status": "pass"})
    assert seen["own"] == set(earlier)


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
