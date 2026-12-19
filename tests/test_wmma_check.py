"""The lane-by-lane interpreter for ZLUDA's RDNA4 matrix path (compat/matrix_probe/simt_ir.py) against
numpy, and, with ZOC set to a ZLUDA build that has patch 0014, the path itself on the test kernels
(compat/matrix_probe/wmma_check.py). Neither is GPU validation."""
from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "compat" / "matrix_probe"))
import simt_ir  # noqa: E402
import wmma_check  # noqa: E402


def _bytes(words, signed=True):
    """32 lanes x k words -> 32 x 4k bytes."""
    a = np.array(words, dtype=np.uint32).view(np.uint8).reshape(len(words), -1)
    return a.view(np.int8).astype(np.int64) if signed else a.astype(np.int64)


def test_the_interpreters_wmma_is_rdna4s_layout_as_the_probe_read_it():
    """A: lane L row L % 16, k = 8 * (L // 16) + byte; B the same with the column; C, D: lane L
    column L % 16, register j row 8 * (L // 16) + j."""
    rng = random.Random(1)
    a = [[rng.getrandbits(32) for _ in range(2)] for _ in range(32)]
    b = [[rng.getrandbits(32) for _ in range(2)] for _ in range(32)]
    c = [[rng.randrange(-1000, 1000) & 0xFFFFFFFF for _ in range(8)] for _ in range(32)]
    for sa, sb in ((True, True), (False, True), (True, False)):
        A, B = np.zeros((16, 16), np.int64), np.zeros((16, 16), np.int64)
        ab, bb = _bytes(a, sa), _bytes(b, sb)
        C = np.zeros((16, 16), np.int64)
        for lane in range(32):
            for e in range(8):
                A[lane % 16, 8 * (lane // 16) + e] = ab[lane, e]
                B[8 * (lane // 16) + e, lane % 16] = bb[lane, e]
                C[8 * (lane // 16) + e, lane % 16] = np.int32(np.uint32(c[lane][e]))
        D = (A @ B + C).astype(np.int64)
        d = simt_ir.wmma_iu8_gfx12(a, b, c, sa, sb)
        for lane in range(32):
            for j in range(8):
                assert d[lane][j] == int(D[8 * (lane // 16) + j, lane % 16]) & 0xFFFFFFFF


def test_the_reference_mma_is_nvidias_fragment_layout():
    """mma.m16n8k32 .s8 (PTX ISA): lane l, g = l // 4, t = l % 4; A a0 row g k 4t.., a1 row g + 8,
    a2 row g k 16 + 4t.., a3 row g + 8; B b0 k 4t.. column g, b1 k 16 + 4t..; C c0 row g column 2t,
    c1 column 2t + 1, c2 and c3 row g + 8."""
    rng = random.Random(2)
    A = np.array([[rng.randrange(-128, 128) for _ in range(32)] for _ in range(16)])
    B = np.array([[rng.randrange(-128, 128) for _ in range(8)] for _ in range(32)])
    C = np.array([[rng.randrange(-5000, 5000) for _ in range(8)] for _ in range(16)])
    pack = lambda xs: sum((x & 0xFF) << (8 * i) for i, x in enumerate(xs))
    a, b, c = [], [], []
    for lane in range(32):
        g, t = lane // 4, lane % 4
        a.append([pack(A[g, 4 * t:4 * t + 4]), pack(A[g + 8, 4 * t:4 * t + 4]),
                  pack(A[g, 16 + 4 * t:20 + 4 * t]), pack(A[g + 8, 16 + 4 * t:20 + 4 * t])])
        b.append([pack(B[4 * t:4 * t + 4, g]), pack(B[16 + 4 * t:20 + 4 * t, g])])
        c.append([int(C[g, 2 * t]) & 0xFFFFFFFF, int(C[g, 2 * t + 1]) & 0xFFFFFFFF,
                  int(C[g + 8, 2 * t]) & 0xFFFFFFFF, int(C[g + 8, 2 * t + 1]) & 0xFFFFFFFF])
    D = A @ B + C
    d = simt_ir.mma_m16n8k32_s8(a, b, c)
    for lane in range(32):
        g, t = lane // 4, lane % 4
        assert d[lane] == [int(D[g, 2 * t]) & 0xFFFFFFFF, int(D[g, 2 * t + 1]) & 0xFFFFFFFF,
                           int(D[g + 8, 2 * t]) & 0xFFFFFFFF, int(D[g + 8, 2 * t + 1]) & 0xFFFFFFFF]


def test_the_interpreter_refuses_what_it_does_not_model():
    ir = """define amdgpu_kernel void @k(ptr addrspace(1) %p) {
  %l = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %c = icmp ult i32 %l, 16
  br i1 %c, label %a, label %b
a:
  ret void
b:
  ret void
}"""
    with pytest.raises(simt_ir.IRError, match="diverges"):
        simt_ir.run(ir, "k", {0: bytearray(4)})


def _zoc_with_the_path():
    zoc = os.environ.get("ZOC")
    if not zoc or not Path(zoc).is_file():
        return None
    return zoc


@pytest.mark.skipif(_zoc_with_the_path() is None, reason="needs ZOC: a ZLUDA build with patch 0014")
def test_zludas_rdna4_path_gives_nvidias_results_and_keeps_the_accumulators(tmp_path):
    zoc = _zoc_with_the_path()
    probe = tmp_path / "probe.ptx"
    probe.write_text(wmma_check.loop_ptx())
    p = subprocess.run([zoc, "--arch=gfx1201", f"--output-dir={tmp_path / 'p'}", str(probe)],
                       capture_output=True, text=True, env={**os.environ, "ZLUDA_WMMA": "1"})
    asm = tmp_path / "p" / "probe.asm"
    if p.returncode or not asm.is_file() or "v_wmma" not in asm.read_text():
        pytest.skip("this zoc has no RDNA4 matrix path (patch 0014)")
    lines = []
    assert wmma_check.run(zoc, tmp_path / "k", lines.append), "\n".join(lines)
