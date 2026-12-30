"""The lane-by-lane interpreter for ZLUDA's RDNA4 matrix path (compat/matrix_probe/simt_ir.py) against
numpy, and, with ZOC set to a ZLUDA build that has patches 0014 and 0015, the path itself on the test kernels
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
import wmma_fuzz  # noqa: E402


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


DIVERGE = """define amdgpu_kernel void @k(ptr addrspace(1) %p, ptr addrspace(1) %q) {
  %l = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %at = getelementptr i32, ptr addrspace(1) %p, i32 %l
  %to = getelementptr i32, ptr addrspace(1) %q, i32 %l
  br label %loop
loop:
  %i = phi i32 [ 0, %0 ], [ %next, %turn ]
  %sum = phi i32 [ 0, %0 ], [ %more, %turn ]
  %more = add i32 %sum, %l
  %odd = and i32 %l, 1
  %isodd = icmp eq i32 %odd, 1
  br i1 %isodd, label %some, label %turn
some:
  %n = add i32 %l, 1
  %na = shl i32 %n, 2
  %seen = call i32 @llvm.amdgcn.ds.bpermute(i32 %na, i32 7)
  store i32 %seen, ptr addrspace(1) %to, align 4
  br label %turn
turn:
  %next = add i32 %i, 1
  %own = and i32 %l, 3
  %stay = icmp ult i32 %i, %own
  br i1 %stay, label %loop, label %done
done:
  %all = shl i32 %n2, 2
  %last = call i32 @llvm.amdgcn.ds.bpermute(i32 %all, i32 %more)
  store i32 %last, ptr addrspace(1) %at, align 4
  ret void
}"""


def test_lanes_that_part_wait_for_each_other_and_keep_what_they_had():
    """Lane L goes round L % 4 + 1 times, and through a block of its own if it is odd. In that block a
    permute reads 0 from the even lanes, which do not run it; after the loop, which the lanes leave one
    by one, a permute reads every lane's own last sum."""
    ir = DIVERGE.replace("%n2", "%swap").replace("done:\n", "done:\n  %swap = xor i32 %l, 5\n")
    p, q = bytearray(128), bytearray(b"\xff" * 128)
    simt_ir.run(ir, "k", {0: p, 1: q})
    p, q = np.frombuffer(p, np.uint32), np.frombuffer(q, np.uint32)
    assert p.tolist() == [(lane ^ 5) * (((lane ^ 5) & 3) + 1) for lane in range(32)]
    # an odd lane reads its even neighbour, which is not there: 0; the even lanes store nothing
    assert q.tolist() == [0 if lane & 1 else 0xFFFFFFFF for lane in range(32)]


def test_the_interpreter_refuses_what_it_does_not_model():
    zeros = "<2 x i32> zeroinitializer"
    part = f"""define amdgpu_kernel void @k(ptr addrspace(1) %p) {{
  %l = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %c = icmp ult i32 %l, 31
  br i1 %c, label %a, label %b
a:
  %d = call <8 x i32> @llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v2i32(i1 true, {zeros}, i1 true, {zeros}, <8 x i32> zeroinitializer, i1 false)
  br label %b
b:
  ret void
}}"""
    with pytest.raises(simt_ir.IRError, match="a matrix multiply that 31 of the 32 lanes run"):
        simt_ir.run(part, "k", {0: bytearray(4)})
    two_ways_in = """define amdgpu_kernel void @k(ptr addrspace(1) %p) {
  %l = call i32 @llvm.amdgcn.mbcnt.lo(i32 -1, i32 0)
  %c = icmp ult i32 %l, 16
  br i1 %c, label %a, label %b
a:
  br i1 %c, label %b, label %end
b:
  br i1 %c, label %a, label %end
end:
  ret void
}"""
    with pytest.raises(simt_ir.IRError, match="two ways in"):
        simt_ir.run(two_ways_in, "k", {0: bytearray(4)})
    with pytest.raises(simt_ir.IRError, match="instruction fadd"):
        simt_ir.run("define amdgpu_kernel void @k(ptr addrspace(1) %p) {\n  %x = fadd float 1.0, 2.0\n  ret void\n}",
                    "k", {0: bytearray(4)})


def _zoc_with_the_path():
    zoc = os.environ.get("ZOC")
    if not zoc or not Path(zoc).is_file():
        return None
    return zoc


@pytest.mark.skipif(_zoc_with_the_path() is None, reason="needs ZOC: a ZLUDA build with patches 0014 and 0015")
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


def test_the_random_kernels_model_knows_a_program_that_is_not_one():
    """A way through a kernel in which some multiply misses a lane is not run: no pass has to be right
    for it. What is kept has all 32 lanes at every multiply, and the same seed gives the same kernel."""
    kept = 0
    for seed in range(1, 30):
        g = wmma_fuzz.Gen(seed)
        assert wmma_fuzz.ptx(g) == wmma_fuzz.ptx(wmma_fuzz.Gen(seed))
        for m in wmma_fuzz.ways(g, random.Random(seed), 2, tries=40):
            assert m.mms > 0
            kept += 1
    assert kept > 20
    g = wmma_fuzz.Gen(1)
    g.sites, g.body = [("D", ())], [("IF", 0, [("M", 0, 0, 0, 0)], [])]
    half = [int(lane < 16) for lane in range(32)] * wmma_fuzz.K ** 3
    with pytest.raises(wmma_fuzz.Illegal):
        wmma_fuzz.Model(g, None, 0, half)


@pytest.mark.skipif(_zoc_with_the_path() is None, reason="needs ZOC: a ZLUDA build with patches 0014 and 0015")
def test_random_kernels_give_what_nvidias_instruction_gives():
    lines = []
    res = wmma_fuzz.run(_zoc_with_the_path(), seed=1, kernels=25, log=lines.append)
    assert not res["wrong"], "\n".join(lines)
    assert res["after_lanes_parted"] > 20
