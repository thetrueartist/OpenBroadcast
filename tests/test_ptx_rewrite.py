"""Tests for compat/sasslift/ptx_rewrite.py, which rewrites the PTX forms ZLUDA cannot parse.

The equivalence of the rewritten wmma and red with ptxas's own lowering is checked by the
differential kernels in testkernels.py (wmma_products, wmma_memory, wmma_matmul, reductions);
these tests cover the text handling and run the interpreter on small hand-written modules.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SL = ROOT / "compat" / "sasslift"
sys.path.insert(0, str(SL))

import ptx_rewrite as rw  # noqa: E402
import ptxinterp  # noqa: E402

HEADER = ".version 8.1\n.target sm_86\n.address_size 64\n"


def test_detection():
    assert rw.needs_rewrite("\twmma.mma.sync.aligned.row.col.m16n16k16.f16.f16 {%r1}, {%r2}, {%r3}, {%r4};")
    assert rw.needs_rewrite("  @%p1 red.global.add.noftz.f16x2 [%rd1], %r2;")
    assert not rw.needs_rewrite("  redux.sync.add.s32 %r1, %r2, -1;")
    assert not rw.needs_rewrite("  ld.global.u32 %r1, [%rd1]; // red.x")


def test_red_becomes_atom_with_scratch():
    ptx, counts = rw.rewrite("\tred.global.add.noftz.f16x2 [%rd281], %r5897;\n")
    assert counts == {"red.global.add.noftz.f16x2": 1}
    assert "atom.global.add.noftz.f16x2 %__rw_red, [%rd281], %r5897;" in ptx
    assert ".reg .f16x2 %__rw_red;" in ptx
    assert "\tred." not in ptx


def test_predicated_statement_is_skipped_with_a_branch():
    ptx, _ = rw.rewrite("\t@!%p3 red.global.add.u32 [%rd1], %r2;\n")
    assert "@%p3 bra $__rw_skip_0;" in ptx
    assert ptx.rstrip().endswith("$__rw_skip_0:")


def test_unsupported_forms_are_refused():
    with pytest.raises(rw.Unsupported):
        rw.rewrite("\twmma.mma.sync.aligned.row.col.m16n16k16.f32.bf16.bf16.f32 {%f1}, {%r1}, {%r2}, {%f2};\n")
    with pytest.raises(rw.Unsupported):   # wrong fragment size
        rw.rewrite("\twmma.load.c.sync.aligned.row.m16n16k16.shared.f16 {%r1, %r2}, [%r3], 16;\n")
    with pytest.raises(rw.Unsupported):   # address register of unknown width
        rw.rewrite("\twmma.load.c.sync.aligned.row.m16n16k16.shared.f16 {%r1, %r2, %r3, %r4}, [%q9], 16;\n")


def test_register_widths_from_declarations():
    regs = rw.Registers(".reg .b32 %r<10>;\n.reg .b64 %rd<4>;\n.reg .b64 base, other;\n")
    assert regs.width("%r7") == 32 and regs.width("%rd3") == 64 and regs.width("base") == 64
    assert regs.width("%f1") is None


def test_fragment_tables_cover_each_shape():
    for shape in rw.SHAPES:
        assert len(rw.fragment(shape, "a", "f16")) == 8
        assert len(rw.fragment(shape, "b", "f16")) == 8
        assert len(rw.fragment(shape, "c", "f16")) == 4
        assert len(rw.fragment(shape, "c", "f32")) == 8
        # every element of C/D appears exactly once across the warp
        rows, cols = rw.matrix_dims(shape, "c")
        seen = set()
        for lane in range(32):
            g, q2 = lane >> 2, 2 * (lane & 3)
            for spec in rw.fragment(shape, "c", "f32"):
                _, base, elems = spec
                for dr, dc in elems:
                    r, c = (g + dr, q2 + dc) if base == "P" else (q2 + dr, g + dc)
                    seen.add((r, c))
        assert seen == {(r, c) for r in range(rows) for c in range(cols)}


def _run_one_warp(ptx: str, inputs: dict[str, np.ndarray], outputs: dict[str, int]):
    mem = ptxinterp.Memory()
    params, addrs = {}, {}
    for name, arr in inputs.items():
        addrs[name] = mem.alloc(arr.nbytes)
        mem.write(addrs[name], arr.tobytes())
        params[name] = int(addrs[name]).to_bytes(8, "little")
    for name, nbytes in outputs.items():
        addrs[name] = mem.alloc(nbytes)
        mem.write(addrs[name], bytes(nbytes))
        params[name] = int(addrs[name]).to_bytes(8, "little")
    ptxinterp.run_kernel_warp(ptx, params, mem, (1, 1, 1), (32, 1, 1))
    return {k: mem.read(addrs[k], n) for k, n in outputs.items()}


def test_load_mma_store_computes_the_product():
    """wmma.load a/b/c, mma and store.d rewritten and run: D = A @ B + C for m16n16k16."""
    rng = np.random.default_rng(5)
    a = rng.integers(-3, 4, (16, 16)).astype(np.float16)
    b = rng.integers(-3, 4, (16, 16)).astype(np.float16)
    c = rng.integers(-8, 9, (16, 16)).astype(np.float32)
    src = HEADER + """
.visible .entry k(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u64 pd) {
 .reg .b32 %r<8>, %s<8>;
 .reg .f32 %f<8>, %e<8>;
 .reg .b64 %rd<5>;
 ld.param.u64 %rd1, [pa]; ld.param.u64 %rd2, [pb]; ld.param.u64 %rd3, [pc]; ld.param.u64 %rd4, [pd];
 wmma.load.a.sync.aligned.row.m16n16k16.global.f16 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd1], 16;
 wmma.load.b.sync.aligned.col.m16n16k16.global.f16 {%s0,%s1,%s2,%s3,%s4,%s5,%s6,%s7}, [%rd2], 16;
 wmma.load.c.sync.aligned.row.m16n16k16.global.f32 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7}, [%rd3], 16;
 wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%e0,%e1,%e2,%e3,%e4,%e5,%e6,%e7}, {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, {%s0,%s1,%s2,%s3,%s4,%s5,%s6,%s7}, {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7};
 wmma.store.d.sync.aligned.col.m16n16k16.global.f32 [%rd4], {%e0,%e1,%e2,%e3,%e4,%e5,%e6,%e7}, 16;
}
"""
    ptx, counts = rw.rewrite(src)
    assert sum(counts.values()) == 5
    out = _run_one_warp(ptx, {"pa": a, "pb": b.T.copy(), "pc": c}, {"pd": 16 * 16 * 4})
    d = np.frombuffer(out["pd"], np.float32).reshape(16, 16).T     # stored column-major
    want = a.astype(np.float64) @ b.astype(np.float64) + c
    assert np.array_equal(d, want.astype(np.float32))


def test_driver_protocol_rewrites_ptx_text(tmp_path):
    src = HEADER + """
.visible .entry k(.param .u64 p) {
 .reg .b64 %rd<2>;
 .reg .b32 %r<2>;
 ld.param.u64 %rd1, [p];
 mov.u32 %r1, 1;
 red.global.add.u32 [%rd1], %r1;
}
"""
    r = subprocess.run([sys.executable, str(SL / "translate_module.py"), "--stdin"], input=src.encode(),
                       capture_output=True)
    assert r.returncode == 0, r.stderr
    assert b"atom.global.add.u32" in r.stdout and b'"status":"rewritten"' in r.stderr
    plain = src.replace(" red.global.add.u32 [%rd1], %r1;\n", "")
    r = subprocess.run([sys.executable, str(SL / "translate_module.py"), "--stdin"], input=plain.encode(),
                       capture_output=True)
    assert r.returncode == 30          # PTX with nothing to rewrite: the driver uses it as it is
