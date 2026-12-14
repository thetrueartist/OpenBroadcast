"""Tests for compat/mockhip (AMD's HIP runtime with no GPU, for running the ZLUDA build itself under Wine)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / "compat" / "mockhip"
sys.path.insert(0, str(MOCK))

import run_zluda  # noqa: E402


def test_every_function_the_zluda_build_imports_is_there():
    """The functions nvcuda.dll imports from amdhip64_7.dll (its delay-import table, listed in
    imports.txt): one missing and the first call of it ends the process."""
    src = (MOCK / "mockhip.c").read_text()
    have = set(re.findall(r"^HIPAPI hipError_t (hip\w+)", src, re.M)) | set(re.findall(r"^(?:SYNC_COPY|SYNC_FILL|UNSUPPORTED)\((hip\w+)", src, re.M))
    need = set((MOCK / "imports.txt").read_text().split())
    assert len(need) > 100
    assert need <= have, sorted(need - have)


def test_summary_tells_zludas_probes_from_refusals(tmp_path):
    log = tmp_path / "mockhip.log"
    rows = [
        "module\tid=1\tsize=10\tmach=0x4e\tdump=",
        "function\tmod=1\tk1\tlds=0\tkernarg=8",
        "refused\thipModuleGetFunction\t500\tmod=1\tk1__gshared\tno such kernel in the code object",      # a probe
        "function\tmod=2\tk2\tlds=0\tkernarg=8",
        "function\tmod=2\tk2__gshared\tlds=0\tkernarg=8",
        "refused\thipFuncSetAttribute\t1\tk2\tmax dynamic shared 73728 with 0 of its own",                  # ZLUDA has the variant
        "refused\thipModuleGetFunction\t500\tmod=3\tk3\tno such kernel in the code object",                 # the empty lazy module
        "function\tmod=4\tk3\tlds=0\tkernarg=8",
        "refused\thipModuleGetFunction\t500\tmod=5\tk4\tno such kernel in the code object",                 # nowhere: a failure
        "refused\thipFuncSetAttribute\t1\tk1\tmax dynamic shared 73728 with 0 of its own",                  # no variant: a failure
        "launch\tstream=1\tk1 grid=1,1,1 block=1,1,1 smem=0",
        "capture_end\tstream=3\tnodes=80\tjoined_streams=0",
        "graph_launch\tnodes=80\tkernels=70\tcopies=4",
        "fatal\tshared memory over the block's limit\tk9 grid=1,1,1 block=1,1,1 smem=70000\town=0",
    ]
    log.write_text("".join(f"{n}\t1\t{row}\n" for n, row in enumerate(rows, 1)))
    s = run_zluda.summarise(log)
    assert s["modules"] == 1 and s["functions"] == 4 and s["launches"] == 1 and s["graph_launches"] == 1
    assert s["probes"] == 3
    assert [r.split("\t")[0:2] + [r.split("\t")[3] if "GetFunction" in r else r.split("\t")[2]] for r in s["refused"]] == [
        ["hipModuleGetFunction", "500", "k4"], ["hipFuncSetAttribute", "1", "k1"]]
    assert len(s["fatal"]) == 1 and s["captures"] == ["stream=3\tnodes=80\tjoined_streams=0"]


def test_the_summary_covers_every_process_and_keeps_them_apart(tmp_path):
    """The application runs NVIDIA's runtimes in worker processes, one after another. Each one's
    calls are in the log (it is appended to), and a kernel found in one process does not explain a
    refused look-up in another."""
    log = tmp_path / "mockhip.log"
    first = ["process\t100", "function\tmod=1\tk1\tlds=0\tkernarg=8", "launch\tstream=1\tk1 grid=1,1,1 block=1,1,1 smem=0",
             "fatal\tshared memory over the block's limit\tk1 grid=1,1,1 block=1,1,1 smem=70000\town=0"]
    second = ["process\t200", "refused\thipModuleGetFunction\t500\tmod=1\tk1\tno such kernel in the code object",
              "launch\tstream=1\tk2 grid=1,1,1 block=1,1,1 smem=0"]
    log.write_text("".join(f"{n}\t1\t{row}\n" for n, row in enumerate(first + second)))
    s = run_zluda.summarise(log)
    assert s["processes"] == 2 and s["launches"] == 2 and s["kernels_launched"] == 2
    assert len(s["fatal"]) == 1                                   # the first process's, not lost with the second's start
    assert len(s["refused"]) == 1 and s["probes"] == 0            # k1 was found in the other process only
    assert "fopen(path, \"a\")" in (MOCK / "mockhip.c").read_text()


def wine() -> str | None:
    sys.path.insert(0, str(ROOT / "compat" / "mockcuda" / "exec"))
    import common
    if not shutil.which("x86_64-w64-mingw32-gcc"):
        return None
    return common.WINE if (shutil.which(common.WINE) or Path(common.WINE).is_file()) else None


@pytest.fixture(scope="module")
def rules(tmp_path_factory):
    """The mock and the program that drives it, built once."""
    if wine() is None:
        pytest.skip("needs MinGW-w64 and Wine")
    import common
    d = tmp_path_factory.mktemp("mockhip")
    run_zluda.build_mock(d)
    subprocess.run(["x86_64-w64-mingw32-gcc", "-O2", "-o", str(d / "rules.exe"), str(MOCK / "tests" / "rules.c")], check=True)
    env = common.wine_env({"WINEPREFIX": os.environ.get("WINEPREFIX") or str(common.work_dir() / "prefix")})
    common.wine_prefix(env)

    def run(scenario: str) -> tuple[int, str, str]:
        log = d / f"{scenario}.log"
        p = subprocess.run([common.WINE, "rules.exe", scenario], cwd=d, env={**env, "MOCKHIP_LOG": f"{scenario}.log"},
                           capture_output=True, text=True, timeout=300)
        return p.returncode, p.stdout, log.read_text() if log.exists() else ""
    return run


@pytest.mark.parametrize("scenario", ["one_stream", "synchronous_copy", "waits", "modes", "fork_join", "unjoined", "image"])
def test_hip_rules(rules, scenario):
    """hipamd's rules for stream capture, as mockhip models them: what is recorded and when it runs,
    what invalidates a capture, who may end it, and when the streams of one were not joined."""
    rc, out, _ = rules(scenario)
    assert rc == 0 and "FAIL" not in out and out.count("ok ") >= 2, out


def test_a_cycle_of_joined_streams_does_not_end(rules):
    """Three streams of a capture that wait for each other in a cycle: Stream::EndCapture follows
    them for ever. The mock ends the process there with a `fatal` line; on an RX 9070 XT amdhip64
    overflowed its stack at the same call (NVIDIA's combined noise and echo model, seven streams)."""
    rc, out, log = rules("cycle")
    assert rc == 87, out
    assert "ending" in out and "returned from" not in out
    assert "fatal\thipStreamEndCapture does not return" in log
