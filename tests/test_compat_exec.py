"""Tests for compat/mockcuda/exec (the mock driver's executing mode: kernels run on the CPU from ZLUDA's IR).

The converter's rules are tested as text. The runs need the whole toolchain (the patched ZLUDA's
zoc in ZOC, clang 20, MinGW-w64, Wine and the translator's Python package) and are skipped without it.
"""
from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXEC = ROOT / "compat" / "mockcuda" / "exec"
sys.path.insert(0, str(EXEC))
sys.path.insert(0, str(ROOT / "compat"))

import ir_host  # noqa: E402


def test_a_division_by_zero_does_not_trap():
    """A GPU's integer division by zero gives a value; the host's would end the process."""
    text = ir_host.guard_divisions("  %q = udiv i32 %a, %b\n  %r = srem i64 %c, 7\n  %s = sdiv i64 %c, %d\n")
    assert "udiv i32 %a, %b" not in text and "sdiv i64 %c, %d" not in text
    assert "srem i64 %c, 7" in text, "a non-zero constant divisor is left alone"


def test_a_divisor_ends_with_its_line():
    """The instruction after a division need not have a comma: it is not part of the divisor."""
    text = ir_host.guard_divisions("  %q = udiv i32 %a, %b\n  %f = sitofp i32 %q to double\n  ret void\n")
    assert "  %q = call i32 @zlh_udiv_i32(i32 %a, i32 %b)\n  %f = sitofp i32 %q to double\n  ret void\n" in text


def test_float_to_integer_conversions_saturate():
    """AMD's conversions clamp (and send NaN to zero): LLVM's fptoui/fptosi are undefined out of range."""
    text = ir_host.saturate_conversions("  %x = fptoui float %f to i32\n  %y = fptosi double %g to i64\n")
    assert "@llvm.fptoui.sat.i32.f32(float %f)" in text
    assert "@llvm.fptosi.sat.i64.f64(double %g)" in text
    assert not re.search(r"= fpto[us]i ", text)


def test_float_literals_are_rewritten_for_the_older_assembler():
    line = ir_host.old_fp_literals("  %a = fadd float %x, f0x3F800000")
    assert "f0x" not in line and "0x3FF0000000000000" in line
    assert struct.unpack("<d", bytes.fromhex(ir_host.old_fp_literals("  %b = fmul double %x, +inf").split("0x")[1])[::-1])[0] == float("inf")
    assert ir_host.old_fp_literals("  %c = add i32 %x, 5") == "  %c = add i32 %x, 5"


def test_shared_memory_accesses_are_found():
    """A thread yields to its warp at each of them: hand-tuned kernels rely on the lanes running in step."""
    assert ir_host.SHARED_ACCESS.search("  %v = load float, ptr addrspace(3) %p, align 4")
    assert ir_host.SHARED_ACCESS.search("  store i32 %v, ptr addrspace(3) @buf, align 4")
    assert not ir_host.SHARED_ACCESS.search("  %v = load float, ptr addrspace(1) %p, align 4")
    assert not ir_host.SHARED_ACCESS.search("  %q = getelementptr i8, ptr addrspace(3) %p, i64 4")


def test_only_the_gpu_only_parts_of_the_libraries_are_replaced():
    for name in ("__ockl_get_local_id", "__zluda_ptx_impl_tex_2d_v4f_s32", "__zluda_ptx_impl___assertfail"):
        assert ir_host.RUNTIME.match(name), name
    for name in ("__zluda_ptx_impl_sqrt_approx_f32", "__zluda_ptx_impl_mma_sync_aligned_m16n8k16_row_col_s32_s8_s8_s32",
                 "__zluda_ptx_impl_bfe_u32"):
        assert not ir_host.RUNTIME.match(name), name


def test_the_builder_reads_images_as_the_patched_loader_does():
    pytest.importorskip("sasslift")
    import builder
    assert builder.needs_rewrite("\twmma.load.a.sync.aligned.row.m16n16k16.global.f16 {%r1}, [%rd1];")
    assert builder.needs_rewrite("@%p1 red.global.add.u32 [%rd1], %r2;")
    assert builder.needs_rewrite(".shared .align 4 .b8 buf[64];")
    assert not builder.needs_rewrite("\tadd.s32 %r1, %r2, %r3; // .shared in a comment")
    ptx, sass = builder.split_image(b".version 7.0\n.target sm_80\n\0trailing")
    assert ptx == [".version 7.0\n.target sm_80\n"] and sass == []
    elf = bytearray(64)
    elf[:4] = b"\x7fELF"
    elf[48] = 86
    assert builder.split_image(bytes(elf)) == ([], [bytes(elf)])
    elf[48] = 75
    assert builder.split_image(bytes(elf)) == ([], []), "machine code for another architecture is not used"
    assert not builder.is_lazy(bytes(elf))


def toolchain() -> dict | None:
    zoc = os.environ.get("ZOC", "")
    if not (zoc and Path(zoc).is_file()):
        return None
    for tool in ("clang-20", "x86_64-w64-mingw32-gcc"):
        if not shutil.which(tool):
            return None
    try:
        import sasslift  # noqa: F401
    except ImportError:
        return None
    import common
    if not (shutil.which(common.WINE) or Path(common.WINE).is_file()):
        return None
    return dict(os.environ)


needs_toolchain = pytest.mark.skipif(toolchain() is None, reason="needs ZOC, clang-20, MinGW-w64, Wine and the translator's package")


@needs_toolchain
def test_tensor_core_multiplies_match_the_ptx_isa(tmp_path):
    """ZLUDA's int8 mma code gives A*B+C for the ISA's fragment layouts, and the driver's one-exchange
    version gives ZLUDA's result (also for the f16 forms)."""
    r = subprocess.run([sys.executable, str(EXEC / "mma_check.py"), str(tmp_path)], capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("PASS") == 8 and "NO" not in r.stdout


@needs_toolchain
def test_corpus_kernels_run_to_their_expected_outputs(tmp_path):
    """Lifted machine code, rewritten PTX and the shared-memory-in-global variants, executed: barriers,
    warp shuffles, shared memory, tensor cores."""
    names = "saxpy,shared_tile,warp_shuffle,tensor_cores,wmma_matmul,async_copy"
    r = subprocess.run([sys.executable, str(EXEC / "corpus.py"), str(tmp_path), "--only", names, "--jobs", "2"],
                       capture_output=True, text=True, timeout=3000)
    last = r.stdout.strip().splitlines()[-1]
    assert r.returncode == 0 and re.fullmatch(r"\d+ runs: \{'ok': \d+\}", last), r.stdout[-2000:] + r.stderr[-2000:]
    assert int(last.split()[0]) >= len(names.split(","))
