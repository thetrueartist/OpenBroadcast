"""The probe that reads RDNA4's matrix instruction layout off a GPU (openbroadcast/validation/
matrix_probe.py), against a stand-in for AMD's runtime that computes the instruction in numpy
under a layout the probe is not told."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from openbroadcast.validation import matrix_probe as mp

ROOT = Path(__file__).resolve().parents[1]


def plain_layout() -> dict:
    a, b, d = [], [], []
    for lane in range(32):
        for e in range(8):
            a.append([lane % 16, 8 * (lane // 16) + e])
            b.append([8 * (lane // 16) + e, lane % 16])
            d.append([8 * (lane // 16) + e, lane % 16])
    return {"a": a, "b": b, "d": d}


def scrambled_layout(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    cells = [[r, q] for r in range(16) for q in range(16)]
    return {x: [cells[i] for i in rng.permutation(256)] for x in "abd"}


class FakeHip:
    """AMD's runtime as the probe uses it; a launch is the instruction, computed under `tables`."""

    def __init__(self, tables: dict, wrong: str = "", lanes=None, signs_swapped: bool = False):
        self.signs_swapped = signs_swapped
        self.tables, self.wrong, self.lanes = tables, wrong, lanes
        self.launches = 0

    def load(self, image):
        assert image[:4] == b"\x7fELF"
        return "module"

    def function(self, mod, name):
        if name not in ("iu8_uu", "iu8_ss", "f32_f16", "f32_bf16"):
            raise mp.ProbeError(f"hipModuleGetFunction({name}) failed: hipError 500")
        return name

    def alloc(self, n):
        return bytearray(n)

    def write(self, dev, data):
        raw = np.ascontiguousarray(data).tobytes()
        dev[:len(raw)] = raw

    def read(self, dev, n):
        return np.frombuffer(bytes(dev[:n]), np.uint8).copy()

    def launch(self, fn, pointers):
        self.launches += 1
        a, b, c, d, lane = pointers
        ra, rb = (np.frombuffer(bytes(x), np.uint8).reshape(32, 16) for x in (a, b))
        if fn.startswith("iu8"):
            dt = np.uint8 if (fn == "iu8_uu") != self.signs_swapped else np.int8
            va, vb = (r[:, :8].copy().view(dt).astype(np.float64).reshape(-1) for r in (ra, rb))
            vc = np.frombuffer(bytes(c), np.int32).astype(np.float64)
        else:
            if fn == "f32_f16":
                va, vb = (r.copy().view(np.float16).astype(np.float64).reshape(-1) for r in (ra, rb))
            else:
                va, vb = ((r.copy().view(np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(-1)
                          for r in (ra, rb))
            vc = np.frombuffer(bytes(c), np.float32).astype(np.float64)
        ma, mb, mc = mp.matrices(self.tables, va, vb, vc)
        md = ma @ mb + mc
        if self.wrong == "transposed":
            md = ma @ mb.T + mc
        out = np.array([md[i, j] for i, j in self.tables["d"]])
        if self.wrong == "nothing":
            out[:] = 0
        if self.wrong == "signed as unsigned" and fn == "iu8_ss":
            out = out + 1
        d[:] = out.astype(np.int32 if fn.startswith("iu8") else np.float32).tobytes()
        lane[:] = np.asarray(self.lanes if self.lanes is not None else range(32), np.int32).tobytes()


IMAGE = (ROOT / "compat" / "matrix_probe" / "matrix_probe_gfx1201.co").read_bytes()


def same_structure(got: dict, want: dict) -> bool:
    """The tables are the same multiply: equal up to how rows, columns and k are numbered."""
    def relabel(pairs_got, pairs_want, axis):
        m = {}
        return all(m.setdefault(g[axis], w[axis]) == w[axis] for g, w in zip(pairs_got, pairs_want)) and \
            len(set(m.values())) == len(m)
    return (relabel(got["a"], want["a"], 0) and relabel(got["d"], want["d"], 0)
            and relabel(got["a"], want["a"], 1) and relabel(got["b"], want["b"], 0)
            and relabel(got["b"], want["b"], 1) and relabel(got["d"], want["d"], 1))


@pytest.mark.parametrize("secret", [plain_layout(), scrambled_layout(1), scrambled_layout(2)], ids=["plain", "scrambled1", "scrambled2"])
def test_the_probe_reads_the_layout_it_is_not_told(secret):
    hip = FakeHip(secret)
    res = mp.probe(hip, IMAGE)
    assert res["status"] == "pass" and "iu8, f16, bf16" in res["summary"], res["summary"]
    for kind, r in res["kinds"].items():
        assert r["verified"] and r["max_error"] == 0.0 and r["lanes_in_thread_order"], kind
        assert same_structure(r, secret), kind
        assert ("does NOT hold" in r["plain"]) == (secret != plain_layout())
    assert res["kinds"]["iu8"]["a"] == res["kinds"]["f16"]["a"]
    json.dumps(res)                                         # a report can carry it


def test_the_plain_layout_keeps_its_numbering():
    r = mp.probe(FakeHip(plain_layout()), IMAGE, kinds=("iu8",))["kinds"]["iu8"]
    assert {x: r[x] for x in "abd"} == plain_layout()


@pytest.mark.parametrize("wrong, says", [("nothing", "reached 0 elements"), ("signed as unsigned", "")])
def test_an_instruction_that_is_not_what_the_tables_say_is_not_confirmed(wrong, says):
    """Tables are only reported as confirmed when a multiply of random matrices comes out by them."""
    res = mp.probe(FakeHip(scrambled_layout(3), wrong=wrong), IMAGE, kinds=("iu8",))
    r = res["kinds"]["iu8"]
    assert res["status"] == "fail" and "not for iu8" in res["summary"]
    if says:
        assert says in r["error"]
    else:
        assert r["verified"] is False and r["max_error"] == 1.0


def test_a_multiply_laid_out_another_way_is_read_as_what_it_is():
    """A x B-transposed is a 16x16 multiply too, under other tables: the probe reports those, and
    they are confirmed (it assumes nothing about which register holds what)."""
    res = mp.probe(FakeHip(plain_layout(), wrong="transposed"), IMAGE, kinds=("iu8",))
    r = res["kinds"]["iu8"]
    assert res["status"] == "pass" and r["verified"] and "does NOT hold" in r["plain"]


def test_threads_that_are_not_in_lane_order_are_reported():
    lanes = list(range(31, -1, -1))
    r = mp.probe(FakeHip(plain_layout(), lanes=lanes), IMAGE, kinds=("f16",))["kinds"]["f16"]
    assert r["lanes_in_thread_order"] is False and r["lanes"] == lanes and r["verified"]


def test_the_command_reports_a_missing_runtime_as_skipped(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert mp.main(["--hip", str(tmp_path), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["status"] == "skipped" and "HIP runtime is not in" in res["summary"]
    assert mp.main(["--hip", str(tmp_path), "--object", str(tmp_path / "none.co")]) == 0
    assert "code object is not in this build" in json.loads(capsys.readouterr().out)["summary"]


def test_the_checked_in_code_object_is_the_recorded_one():
    """The object the application ships is the one probe.ll was built to (build.py --check rebuilds
    it where LLVM 20 is installed), and has the four kernels."""
    folder = ROOT / "compat" / "matrix_probe"
    digest, name = (folder / "SHA256SUMS").read_text().split()
    assert name == "matrix_probe_gfx1201.co" and hashlib.sha256(IMAGE).hexdigest() == digest
    assert mp.code_object() == folder / name
    for kernel in (b"iu8_uu", b"iu8_ss", b"f32_f16", b"f32_bf16"):
        assert kernel + b"\x00" in IMAGE and kernel + b".kd\x00" in IMAGE
    assert IMAGE[18:20] == (224).to_bytes(2, "little")      # EM_AMDGPU


def test_the_hardware_test_runs_the_probe_apart_and_writes_down_whatever_happens(tmp_path, monkeypatch):
    """The probe is a process of its own at the end of the performance stage. A stand-in worker, a
    missing runtime, a probe that hangs or dies: each is a line in the result, never an exception
    and never the stage's status."""
    import sys
    from openbroadcast.validation import runner
    hip = tmp_path / "hip"
    (hip / "bin").mkdir(parents=True)
    r = runner.Run(tmp_path / "run", {"hip_dir": str(hip)}, lambda m: None)
    assert r._matrix_probe(fake=True) == {"status": "skipped", "summary": "the stand-in worker has no GPU"}
    res = r._matrix_probe(fake=False)                    # the real command: no runtime in that folder
    assert res["status"] == "skipped" and "HIP runtime" in res["summary"], res
    assert runner.Run(tmp_path / "run2", {"hip_dir": str(tmp_path / "none")}, lambda m: None)._matrix_probe(False)[
        "summary"] == "AMD's HIP runtime is not set up"
    monkeypatch.setattr(runner.Run, "_probe_command",
                        staticmethod(lambda: [sys.executable, "-c", "import time; time.sleep(30)"]))
    monkeypatch.setattr(runner.Run, "MATRIX_PROBE_TIMEOUT", 0.5)
    assert r._matrix_probe(False) == {"status": "fail", "summary": "the probe did not finish in 0.5 s"}
    monkeypatch.setattr(runner.Run, "MATRIX_PROBE_TIMEOUT", 30.0)
    monkeypatch.setattr(runner.Run, "_probe_command", staticmethod(
        lambda: [sys.executable, "-c", "import sys; sys.stderr.write('access violation\\n'); sys.exit(3)"]))
    res = r._matrix_probe(False)
    assert res["status"] == "fail" and "exit code 3" in res["summary"] and "access violation" in res["summary"]
    monkeypatch.setattr(runner.Run, "_probe_command", staticmethod(lambda: [sys.executable, "-c", (
        "import sys, json; open(sys.argv[sys.argv.index('--out') + 1], 'w').write(json.dumps("
        "{'status': 'pass', 'summary': 'layout read and confirmed for iu8', 'kinds': {'iu8': "
        "{'verified': True, 'plain': 'A: plain', 'lanes_in_thread_order': True}, 'f16': {'error': 'no rows'}}}))")]))
    res = r._matrix_probe(False)
    assert res["status"] == "pass" and res["kinds"]["iu8"]["verified"]
    # in the report: a section of its own under the performance stage, and not a row of its table
    state = {"app": "x", "started": "now", "stages": {"performance": {"status": "pass", "summary": "", "seconds": 1.0,
             "details": {"matrix_instructions": res}}}}
    runner.write_report(tmp_path / "run", state)
    text = (tmp_path / "run" / "report.md").read_text(encoding="utf-8")
    assert "### The GPU's matrix instructions" in text and "layout read and confirmed for iu8" in text
    assert "* `iu8`: confirmed by a multiply of random matrices; A: plain" in text and "* `f16`: no rows" in text
    assert "| matrix_instructions |" not in text


def test_sign_operands_that_mean_the_opposite_are_seen_and_the_layout_still_read():
    """If the instruction's sign operands are the other way round from what LLVM's description says,
    the kernel built as unsigned reads signed bytes: the layout is read all the same, and the
    result says which kernel read what."""
    r = mp.probe(FakeHip(scrambled_layout(4)), IMAGE, kinds=("iu8",))["kinds"]["iu8"]
    assert r["unsigned_kernel_reads_bytes_as"] == "unsigned" and r["signed_kernel_reads_bytes_as"] == "signed"
    assert "signs" not in r
    secret = scrambled_layout(5)
    res = mp.probe(FakeHip(secret, signs_swapped=True), IMAGE, kinds=("iu8",))
    r = res["kinds"]["iu8"]
    assert r["unsigned_kernel_reads_bytes_as"] == "signed" and r["signed_kernel_reads_bytes_as"] == "unsigned"
    assert res["status"] == "pass" and r["verified"] and "opposite" in r["signs"] and same_structure(r, secret)
