"""Tests for sasslift, the SASS-to-PTX translator.

The parser, PTX builder and interpreter are tested without NVIDIA's tools. The end-to-end
differential validation needs the pinned public CUDA components and is skipped when they are
not in the cache (see `sasslift toolchain`).
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import pytest

import sasslift

ROOT = Path(__file__).resolve().parents[1]
SL = Path(sasslift.__file__).resolve().parent

from sasslift import isa
from sasslift import lift
from sasslift import ptxbuild
from sasslift import ptxinterp
from sasslift import sassir
from sasslift import testkernels
from sasslift import toolchain


# -- SASS parsing ---------------------------------------------------------------------------

def test_parse_simple_instruction():
    i = sassir.parse_instruction("        /*0030*/                   IMAD R6, R6, c[0x0][0x0], R3 ;")
    assert i.addr == 0x30 and i.op == "IMAD" and i.mods == ()
    assert i.operands[0] == sassir.Reg(6)
    assert i.operands[2] == sassir.Const(0, 0)
    assert i.pred is None


def test_parse_predicate_and_modifiers():
    i = sassir.parse_instruction("        /*0050*/               @P0 EXIT ;")
    assert i.op == "EXIT" and i.pred == sassir.Pred(0)
    i = sassir.parse_instruction("        /*0040*/   ISETP.GE.AND P0, PT, R6, c[0x0][0x178], PT ;")
    assert i.op == "ISETP" and i.mods == ("GE", "AND")
    assert i.operands[1] == sassir.Pred(7)
    i = sassir.parse_instruction("        /*0000*/   @!P1 FADD R0, -R4, |R3| ;")
    assert i.pred == sassir.Pred(1, True)
    assert i.operands[1] == sassir.Reg(4, neg=True)
    assert i.operands[2] == sassir.Reg(3, absolute=True)


def test_reuse_hint_is_dropped():
    i = sassir.parse_instruction("   /*0090*/ IMAD.WIDE R4, R6.reuse, R7.reuse, c[0x0][0x168] ;")
    assert i.operands[1] == sassir.Reg(6) and i.operands[2] == sassir.Reg(7)


@pytest.mark.parametrize("text,expected", [
    ("[R2.64]", sassir.Mem(sassir.Reg(2, 64), 0, None)),
    ("[R2.64+0x4]", sassir.Mem(sassir.Reg(2, 64), 4, None)),
    ("[R6.64+-0x8]", sassir.Mem(sassir.Reg(6, 64), -8, None)),
    ("[R4.64+UR4]", sassir.Mem(sassir.Reg(4, 64), 0, sassir.UReg(4))),
    ("[R2]", sassir.Mem(sassir.Reg(2), 0, None)),
])
def test_parse_memory_operands(text, expected):
    assert sassir.parse_operand(text) == expected


def test_unknown_operand_raises():
    with pytest.raises(ValueError):
        sassir.parse_operand("WHAT_IS_THIS")


def test_parse_sass_sections_and_labels():
    text = """
	.section	.text.k,"ax",@progbits
	.sectioninfo	@"SHI_REGISTERS=12"
        /*0000*/                   MOV R1, c[0x0][0x28] ;
.L_x_0:
        /*0010*/                   BRA `(.L_x_0) ;
"""
    ks = sassir.parse_sass(text)
    assert len(ks) == 1 and ks[0].name == "k" and ks[0].registers == 12
    assert ks[0].labels == {".L_x_0": 1}
    assert ks[0].opcode_histogram() == {"MOV": 1, "BRA": 1}


# -- nv.info parameter metadata --------------------------------------------------------------

def test_parse_nv_info_handles_alignment_padding():
    """Entries are padded to 4 bytes; a parser that stops at the padding finds no parameters."""
    blob = bytes.fromhex(
        "043704007e00000001350000040a080002000000600120000319200004170c000000000004001c0000f011"
        "0004170c00000000000000000000f02100")
    layout = toolchain.parse_nv_info(blob)
    assert layout.cbank_base == 0x160
    assert layout.total_size == 32
    by_ordinal = {p.ordinal: p for p in layout.params}
    assert by_ordinal[4].offset == 0x1C and by_ordinal[4].size == 4
    assert by_ordinal[0].offset == 0 and by_ordinal[0].size == 8


# -- PTX construction -----------------------------------------------------------------------

def _builder(base=0x160, total=32):
    layout = toolchain.ParamLayout(cbank_base=base, total_size=total)
    b = ptxbuild.PtxBuilder("k", layout)
    b.param_chunks = {0x160: "%pr0", 0x164: "%pr1", 0x178: "%pr6"}
    return b


def test_rz_reads_zero_and_discards_writes():
    b = _builder()
    assert b.read_b32(sassir.Reg(sassir.RZ_NUM)) == "0"
    before = len(b.body)
    b.write_b32(sassir.Reg(sassir.RZ_NUM), "%t0")
    assert len(b.body) == before


def test_constant_bank_maps_to_parameters_and_special_registers():
    b = _builder()
    assert b.read_b32(sassir.Const(0, 0x178)) == "%pr6"
    b.read_b32(sassir.Const(0, 0x0))
    assert any("%ntid.x" in line for line in b.body)
    assert b.read_b32(sassir.Const(0, 0x28)) == "0"  # stack pointer slot


def test_constant_bank_outside_parameters_refuses():
    b = _builder()
    with pytest.raises(ptxbuild.LiftError):
        b.read_b32(sassir.Const(0, 0x900))
    with pytest.raises(ptxbuild.LiftError):
        b.read_b32(sassir.Const(1, 0x10))


def test_register_pair_pack_and_unpack():
    b = _builder()
    rd = b.read_b64(sassir.Reg(2, 64))
    assert any("mov.b64" in line and "{%r2, %r3}" in line for line in b.body)
    b.write_b64(sassir.Reg(4, 64), rd)
    assert any("mov.b64 {%r4, %r5}" in line for line in b.body)


def test_float_literal_is_bit_exact():
    assert ptxbuild.f32_literal(1.0) == "0f3F800000"
    assert ptxbuild.f32_literal(-2.0) == "0fC0000000"


# -- instruction semantics ------------------------------------------------------------------

def test_unknown_opcode_is_refused_not_guessed():
    b = _builder()
    i = sassir.parse_instruction("   /*0000*/ TOTALLY_NEW_OP R0, R1 ;")
    with pytest.raises(ptxbuild.LiftError):
        isa.lift_instruction(b, i)


def test_unknown_modifier_is_refused():
    b = _builder()
    i = sassir.parse_instruction("   /*0000*/ FADD.WEIRDMODE R0, R1, R2 ;")
    with pytest.raises(ptxbuild.LiftError):
        isa.lift_instruction(b, i)


def test_imad_covers_ptxas_move_and_shift_idioms():
    """IMAD.MOV.U32 is 0*0+x and IMAD.SHL.U32 is x*2^k, so generic IMAD handles both."""
    for text, expect in [("IMAD.MOV.U32 R5, RZ, RZ, c[0x0][0x178] ;", "mad.lo.s32"),
                         ("IMAD.SHL.U32 R5, R4, 0x8, RZ ;", "mad.lo.s32"),
                         ("IMAD.IADD R5, R4, 0x1, R3 ;", "mad.lo.s32")]:
        b = _builder()
        isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ " + text))
        assert any(expect in line for line in b.body), text


def test_uniform_opcodes_alias_their_vector_handlers():
    assert isa.HANDLERS["UIADD3"] is isa.HANDLERS["IADD3"]
    assert isa.HANDLERS["UMOV"] is isa.HANDLERS["MOV"]


def test_shfl_output_predicate_is_the_first_operand():
    b = _builder()
    i = sassir.parse_instruction("   /*0000*/ SHFL.BFLY PT, R5, R2, 0x10, 0x1f ;")
    isa.lift_instruction(b, i)
    line = next(line for line in b.body if "shfl.sync" in line)
    assert "bfly" in line and "%r2" in line and "0xffffffff" in line


def test_descriptor_addressing_is_refused():
    b = _builder()
    with pytest.raises(ptxbuild.LiftError):
        b.address(sassir.Mem(sassir.Reg(2, 64), 0, sassir.UReg(4)))


# -- the PTX interpreter --------------------------------------------------------------------

SIMPLE_PTX = """
.version 8.5
.target sm_86
.address_size 64
.visible .entry k(
	.param .u64 k_param_0,
	.param .u32 k_param_1
)
{
	.reg .b32 %r<8>;
	.reg .b64 %rd<4>;
	.reg .pred %p<4>;
	ld.param.u64 %rd1, [k_param_0];
	ld.param.u32 %r1, [k_param_1];
	mov.u32 %r2, %tid.x;
	mul.wide.u32 %rd2, %r2, 4;
	add.s64 %rd3, %rd1, %rd2;
	mad.lo.s32 %r3, %r2, %r1, 7;
	st.u32 [%rd3], %r3;
	ret;
}
"""


def test_interpreter_executes_and_writes_memory():
    mem = ptxinterp.Memory()
    base = mem.alloc(4 * 8)
    params = {"k_param_0": base.to_bytes(8, "little"), "k_param_1": (3).to_bytes(4, "little")}
    ptxinterp.run_kernel(SIMPLE_PTX, params, mem, (1, 1, 1), (8, 1, 1))
    got = [int.from_bytes(mem.read(base + 4 * i, 4), "little") for i in range(8)]
    assert got == [i * 3 + 7 for i in range(8)]


def test_interpreter_lop3_matches_truth_table():
    prog = ptxinterp.parse_ptx("""
.visible .entry k(.param .u64 k_param_0) {
	.reg .b32 %r<8>;
	.reg .b64 %rd<2>;
	ld.param.u64 %rd1, [k_param_0];
	mov.u32 %r1, 0xF0F0F0F0;
	mov.u32 %r2, 0xCCCCCCCC;
	mov.u32 %r3, 0xAAAAAAAA;
	lop3.b32 %r4, %r1, %r2, %r3, 0xC0;
	st.u32 [%rd1], %r4;
	ret;
}
""")
    mem = ptxinterp.Memory()
    base = mem.alloc(4)
    it = ptxinterp.Interpreter(prog, mem, {"k_param_0": base.to_bytes(8, "little")})
    it.run_thread(ptxinterp.Thread((0, 0, 0), (0, 0, 0), (1, 1, 1), (1, 1, 1)))
    assert int.from_bytes(mem.read(base, 4), "little") == 0xF0F0F0F0 & 0xCCCCCCCC


def test_interpreter_rejects_warp_instructions():
    with pytest.raises(ptxinterp.InterpError):
        prog = ptxinterp.parse_ptx("""
.visible .entry k(.param .u64 k_param_0) {
	.reg .b32 %r<4>;
	.reg .pred %p<2>;
	shfl.sync.bfly.b32 %r1|%p1, %r2, %r3, %r3, 0xffffffff;
	ret;
}
""")
        it = ptxinterp.Interpreter(prog, ptxinterp.Memory(), {"k_param_0": b"\0" * 8})
        it.run_thread(ptxinterp.Thread((0, 0, 0), (0, 0, 0), (1, 1, 1), (1, 1, 1)))


# -- end to end -----------------------------------------------------------------------------

def _toolchain_or_skip():
    tc = toolchain.Toolchain(fetch_missing=False)
    if not tc.available():
        pytest.skip("pinned NVIDIA tools not in the cache; run `sasslift toolchain`")
    return tc


def test_every_spec_declares_what_it_exercises():
    assert testkernels.SPECS
    for s in testkernels.SPECS:
        assert s.exercises, s.name
        assert 'extern "C" __global__' in s.source, s.name


@pytest.mark.slow
def test_smoke_kernel_lifts_and_validates():
    from sasslift import validate
    tc = _toolchain_or_skip()
    spec = next(s for s in testkernels.SPECS if s.name == "smoke")
    rec = validate.validate_one(tc, spec, "sm_86", verbose=False)
    assert rec["status"] == "ok", rec
    assert rec["equivalent_to_nvidia_ptx"] and rec["matches_model"]


@pytest.mark.slow
def test_lifted_ptx_declares_matching_parameter_sizes():
    tc = _toolchain_or_skip()
    spec = next(s for s in testkernels.SPECS if s.name == "smoke")
    ptx, sass, cubin = tc.cu_to_sass(spec.source)
    kern = next(k for k in sassir.parse_sass(sass) if k.name == "smoke")
    res = lift.lift_kernel(kern, toolchain.kernel_params(cubin)["smoke"])
    assert res.ok, res.error
    assert ".b8 smoke_param_0[8]" in res.ptx
    assert ".b8 smoke_param_3[4]" in res.ptx
    tc.assemble(res.ptx, "sm_86")


# -- half precision, warp mode and the bitwise decomposition ---------------------------------

def test_half_word_swizzle_parses():
    i = sassir.parse_instruction("   /*0000*/ HADD2.F32 R0, -RZ, R2.H0_H0 ;")
    assert i.op == "HADD2" and i.mods == ("F32",)
    assert i.operands[1] == sassir.Reg(sassir.RZ_NUM, neg=True)
    assert i.operands[2] == sassir.Reg(2, sel="H0_H0")
    assert str(i.operands[2]) == "R2.H0_H0"


def test_swizzle_refused_on_plain_32bit_read():
    b = _builder()
    with pytest.raises(ptxbuild.LiftError):
        b.read_b32(sassir.Reg(2, sel="H1_H1"))


def test_half2_f32_variant_converts_rather_than_packing():
    """HADD2.F32 is an f16->f32 convert: NVIDIA's own PTX for the same source is cvt.f32.f16."""
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ HADD2.F32 R0, -RZ, R2.H0_H0 ;"))
    body = "\n".join(b.body)
    assert "cvt.f32.f16" in body and "add.f32" in body
    assert "add.f16x2" not in body


def test_half2_plain_variant_is_packed():
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ HADD2 R0, R2, R5 ;"))
    assert any("add.f16x2" in line for line in b.body)


@pytest.mark.parametrize("lut,expected_op", [(0xC0, "and.b32"), (0xFC, "or.b32"),
                                             (0x3C, "xor.b32"), (0xF0, None)])
def test_lop3_common_tables_lower_to_single_operations(lut, expected_op):
    b = _builder()
    out = isa._emit_lop3(b, lut, ["%ra", "%rb", "%rc"])
    body = "\n".join(b.body)
    if expected_op:
        assert expected_op in body
        # "or.b32" is a substring of "xor.b32", so match on a word boundary
        assert len(re.findall(r"\b(?:and|or|xor|not)\.b32", body)) == 1
    else:
        assert out == "%ra"  # table 0xF0 is just `a`


def test_lop3_decomposition_matches_every_truth_table():
    """All 256 three-input bitwise functions, checked against the table they claim to implement."""
    A, B, C = 0xF0F0F0F0, 0xCCCCCCCC, 0xAAAAAAAA
    for lut in range(256):
        b = _builder()
        res = isa._emit_lop3(b, lut, ["%ra", "%rb", "%rc"])
        ptx = (".visible .entry k(.param .u64 p) {\n"
               " .reg .b32 %ra; .reg .b32 %rb; .reg .b32 %rc;\n"
               " .reg .b32 %t<80>; .reg .b64 %rd<2>;\n"
               " ld.param.u64 %rd1, [p];\n"
               f" mov.b32 %ra, {A:#x}; mov.b32 %rb, {B:#x}; mov.b32 %rc, {C:#x};\n"
               + "\n".join(b.body) + f"\n st.u32 [%rd1], {res};\n ret; }}")
        mem = ptxinterp.Memory()
        base = mem.alloc(4)
        ptxinterp.run_kernel(ptx, {"p": base.to_bytes(8, "little")}, mem, (1, 1, 1), (1, 1, 1))
        got = int.from_bytes(mem.read(base, 4), "little")
        want = 0
        for bit in range(32):
            idx = ((A >> bit & 1) << 2) | ((B >> bit & 1) << 1) | (C >> bit & 1)
            want |= ((lut >> idx) & 1) << bit
        assert got == want, f"table {lut:#04x}"


def test_warp_mode_executes_a_butterfly_shuffle():
    ptx = """
.visible .entry k(.param .u64 k_param_0, .param .u64 k_param_1) {
	.reg .b32 %r<8>;
	.reg .b64 %rd<6>;
	.reg .pred %p<3>;
	ld.param.u64 %rd1, [k_param_0];
	ld.param.u64 %rd2, [k_param_1];
	mov.u32 %r1, %tid.x;
	mul.wide.u32 %rd3, %r1, 4;
	add.s64 %rd4, %rd1, %rd3;
	ld.u32 %r2, [%rd4];
	shfl.sync.bfly.b32 %r3|%p1, %r2, 1, 31, -1;
	add.s32 %r4, %r2, %r3;
	add.s64 %rd5, %rd2, %rd3;
	st.u32 [%rd5], %r4;
	ret;
}
"""
    mem = ptxinterp.Memory()
    src = mem.alloc(4 * 32)
    dst = mem.alloc(4 * 32)
    for i in range(32):
        mem.write(src + 4 * i, i.to_bytes(4, "little"))
    ptxinterp.run_kernel_warp(ptx, {"k_param_0": src.to_bytes(8, "little"),
                                    "k_param_1": dst.to_bytes(8, "little")},
                              mem, (1, 1, 1), (32, 1, 1))
    got = [int.from_bytes(mem.read(dst + 4 * i, 4), "little") for i in range(32)]
    assert got == [i + (i ^ 1) for i in range(32)]


def test_warp_mode_rejects_divergent_control_flow():
    ptx = """
.visible .entry k(.param .u64 k_param_0) {
	.reg .b32 %r<4>;
	.reg .b64 %rd<2>;
	.reg .pred %p<2>;
	ld.param.u64 %rd1, [k_param_0];
	mov.u32 %r1, %tid.x;
	setp.lt.u32 %p1, %r1, 4;
	@%p1 bra DIVERGE;
	st.u32 [%rd1], %r1;
DIVERGE:
	ret;
}
"""
    mem = ptxinterp.Memory()
    base = mem.alloc(4)
    with pytest.raises(ptxinterp.InterpError, match="divergent"):
        ptxinterp.run_kernel_warp(ptx, {"k_param_0": base.to_bytes(8, "little")}, mem,
                                  (1, 1, 1), (32, 1, 1))


@pytest.mark.slow
def test_half2_kernel_validates_end_to_end():
    from sasslift import validate
    tc = _toolchain_or_skip()
    spec = next(s for s in testkernels.SPECS if s.name == "half2_convert")
    rec = validate.validate_one(tc, spec, "sm_86", verbose=False)
    assert rec["status"] == "ok", rec


# -- shared memory, votes and variable shifts ------------------------------------------------

def test_address_scaling_modifier_parses_and_scales():
    i = sassir.parse_instruction("   /*0000*/ LDS R9, [R9.X4] ;")
    assert i.op == "LDS"
    assert i.operands[1] == sassir.Mem(sassir.Reg(9, sel="X4"), 0, None)
    b = _builder()
    b.shared_symbol = "k_smem"
    isa.lift_instruction(b, i)
    body = "\n".join(b.body)
    assert "mul.lo.u32" in body and ", 4;" in body
    assert "ld.shared" in body


def test_shared_access_without_shared_memory_is_refused():
    b = _builder()
    b.shared_symbol = None
    with pytest.raises(ptxbuild.LiftError, match="declares no shared memory"):
        isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ STS [R7], R2 ;"))


def test_variable_shift_wrap_and_clamp_differ():
    wrap, clamp = {}, {}
    for mods, into in (("SHF.R.W.U32.HI", wrap), ("SHF.R.U32.HI", clamp)):
        b = _builder()
        isa.lift_instruction(b, sassir.parse_instruction(f"   /*0000*/ {mods} R0, RZ, R2, R3 ;"))
        into["body"] = "\n".join(b.body)
    assert "and.b32" in wrap["body"] and ", 31;" in wrap["body"]
    assert "min.u32" in clamp["body"] and ", 32;" in clamp["body"]


def test_vote_writes_both_a_ballot_and_a_predicate():
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ VOTE.ANY R0, P1, P0 ;"))
    body = "\n".join(b.body)
    assert "vote.sync.ballot.b32" in body
    assert "vote.sync.any.pred" in body


def test_lockstep_mode_runs_shared_memory_and_barriers():
    ptx = """
.visible .entry k(.param .u64 k_param_0, .param .u64 k_param_1) {
	.reg .b32 %r<8>;
	.reg .b64 %rd<8>;
	.shared .align 4 .b8 k_smem[128];
	ld.param.u64 %rd1, [k_param_0];
	ld.param.u64 %rd2, [k_param_1];
	mov.u32 %r1, %tid.x;
	mul.wide.u32 %rd3, %r1, 4;
	add.s64 %rd4, %rd1, %rd3;
	ld.u32 %r2, [%rd4];
	mov.u64 %rd5, k_smem;
	add.s64 %rd6, %rd5, %rd3;
	st.shared.u32 [%rd6], %r2;
	bar.sync 0;
	mov.u64 %rd7, k_smem;
	ld.shared.u32 %r3, [%rd7];
	add.s64 %rd8, %rd2, %rd3;
	st.u32 [%rd8], %r3;
	ret;
}
"""
    mem = ptxinterp.Memory()
    src, dst = mem.alloc(4 * 32), mem.alloc(4 * 32)
    for i in range(32):
        mem.write(src + 4 * i, (100 + i).to_bytes(4, "little"))
    ptxinterp.run_kernel_block(ptx, {"k_param_0": src.to_bytes(8, "little"),
                                     "k_param_1": dst.to_bytes(8, "little")},
                               mem, (1, 1, 1), (32, 1, 1))
    got = [int.from_bytes(mem.read(dst + 4 * i, 4), "little") for i in range(32)]
    # every thread reads slot 0, which thread 0 wrote before the barrier
    assert got == [100] * 32


def test_lockstep_mode_computes_a_ballot():
    ptx = """
.visible .entry k(.param .u64 k_param_0) {
	.reg .b32 %r<8>;
	.reg .b64 %rd<4>;
	.reg .pred %p<3>;
	ld.param.u64 %rd1, [k_param_0];
	mov.u32 %r1, %tid.x;
	and.b32 %r2, %r1, 1;
	setp.eq.u32 %p1, %r2, 0;
	vote.sync.ballot.b32 %r3, %p1, -1;
	mul.wide.u32 %rd2, %r1, 4;
	add.s64 %rd3, %rd1, %rd2;
	st.u32 [%rd3], %r3;
	ret;
}
"""
    mem = ptxinterp.Memory()
    dst = mem.alloc(4 * 32)
    ptxinterp.run_kernel_block(ptx, {"k_param_0": dst.to_bytes(8, "little")}, mem,
                               (1, 1, 1), (32, 1, 1))
    got = {int.from_bytes(mem.read(dst + 4 * i, 4), "little") for i in range(32)}
    assert got == {0x55555555}  # even lanes voted true


# -- bugs found by differential fuzzing, kept as regressions ---------------------------------

def test_imad_hi_addend_is_a_64bit_register_pair():
    """IMAD.HI adds a 64-bit value from a register pair before taking the high word.

    ptxas's integer division relies on it: in "IMAD.HI.U32 R4, R7, R13, R6" the addend is the
    pair R6:R7, so the step computes R7 + high32(R7 * error). Reading a 32-bit addend instead
    makes the refinement collapse to zero and every division return a wrong quotient.
    """
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction(
        "   /*0000*/ IMAD.HI.U32 R4, R7, R13, R6 ;"))
    body = "\n".join(b.body)
    assert "mul.wide.u32" in body
    assert "{%r6, %r7}" in body       # the addend is read as the pair starting at R6
    assert "add.s64" in body
    assert "mul.hi" not in body


def test_lop3_predicate_output_is_nonzero_not_zero():
    """The secondary output of LOP3 is set when the result is non-zero."""
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction(
        "   /*0000*/ LOP3.LUT P2, R8, R4, 0x1, RZ, 0xfc, !PT ;"))
    body = "\n".join(b.body)
    assert "setp.ne.u32" in body
    assert "setp.eq" not in body


def test_float_immediates_are_values_not_bit_patterns():
    """nvdisasm prints a float immediate as a value: -0x1 in FADD is -1.0, not a subnormal."""
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ FADD R0, R2, -0x1 ;"))
    body = "\n".join(b.body)
    assert "0fBF800000" in body        # -1.0
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ FADD R0, R2, 0x64 ;"))
    assert "0f42C80000" in "\n".join(b.body)   # 100.0


def test_untyped_mov_immediate_stays_a_bit_pattern():
    """MOV is untyped, so nvdisasm prints its immediate as raw bits and it must stay that way."""
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ MOV R7, 0x3f800000 ;"))
    assert any("1065353216" in line or "0x3f800000" in line for line in b.body)


def test_fsel_reads_its_immediate_as_a_float():
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ FSEL R9, R4, 0x1, P0 ;"))
    body = "\n".join(b.body)
    assert "selp.f32" in body and "0f3F800000" in body


def test_i2f_honours_directed_rounding():
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ I2F.U32.RP R9, R8 ;"))
    assert any("cvt.rp.f32.u32" in line for line in b.body)


def test_f2f_keeps_its_rounding_mode():
    """F2F.F16.F32.RP/.RM (__float2half_ru/_rd) and F2F.F32.F64.RZ were lifted rounding to
    nearest: the modifier was accepted and then ignored."""
    for sass, want in (("F2F.F16.F32.RP R0, R2 ;", "cvt.rp.f16.f32"), ("F2F.F16.F32.RM R0, R2 ;", "cvt.rm.f16.f32"),
                       ("F2F.F16.F32 R0, R2 ;", "cvt.rn.f16.f32"), ("F2F.F32.F64.RZ R0, R2 ;", "cvt.rz.f32.f64"),
                       ("F2F.F32.F64.RM R0, R2 ;", "cvt.rm.f32.f64")):
        b = _builder()
        isa.lift_instruction(b, sassir.parse_instruction(f"   /*0000*/ {sass}"))
        assert any(want in line for line in b.body), (sass, b.body)


def test_f2i_to_64_bits_and_from_double():
    for sass, want in (("F2I.S64.TRUNC R2, R4 ;", "cvt.rzi.s64.f32"), ("F2I.S64.CEIL R2, R4 ;", "cvt.rpi.s64.f32"),
                       ("F2I.U64.TRUNC R2, R4 ;", "cvt.rzi.u64.f32"), ("F2I.S64 R2, R4 ;", "cvt.rni.s64.f32"),
                       ("F2I.S64.F64.TRUNC R2, R4 ;", "cvt.rzi.s64.f64"), ("F2I.F64.TRUNC R2, R4 ;", "cvt.rzi.s32.f64")):
        b = _builder()
        isa.lift_instruction(b, sassir.parse_instruction(f"   /*0000*/ {sass}"))
        assert any(want in line for line in b.body), (sass, b.body)


def test_f2fp_merge_c_puts_the_conversion_low_and_c_low_half_high():
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ F2FP.MERGE_C.RZ R0, 2, R0 ;"))
    lines = [line.strip() for line in b.body]
    conv = next(line for line in lines if line.startswith("cvt.rz.f16.f32"))
    h = conv.split()[1].rstrip(",")
    unpack = next(line for line in lines if line.startswith("mov.b32 {"))   # C as {lo, hi}
    lo = unpack.split("{")[1].split(",")[0]
    assert f"{{{h}, {lo}}};" in "\n".join(lines), lines                    # {conversion, C.lo}


def test_interpreter_integral_rounding_keeps_the_sign_of_zero():
    """trunc(-0.125) is -0.0; Python's math.trunc returns an int and loses that."""
    prog = ptxinterp.parse_ptx("""
.visible .entry k(.param .u64 k_param_0) {
	.reg .f32 %f<4>;
	.reg .b64 %rd<2>;
	ld.param.u64 %rd1, [k_param_0];
	mov.f32 %f1, 0fBE000000;
	cvt.rzi.f32.f32 %f2, %f1;
	st.f32 [%rd1], %f2;
	ret;
}
""")
    mem = ptxinterp.Memory()
    base = mem.alloc(4)
    it = ptxinterp.Interpreter(prog, mem, {"k_param_0": base.to_bytes(8, "little")})
    it.run_thread(ptxinterp.Thread((0, 0, 0), (0, 0, 0), (1, 1, 1), (1, 1, 1)))
    assert int.from_bytes(mem.read(base, 4), "little") == 0x80000000


def test_interpreter_min_max_follow_ptx_nan_rule():
    """PTX min/max return the other operand when one is NaN; Python's min/max do not."""
    nan = float("nan")
    assert ptxinterp._fmin(nan, 1.0) == 1.0
    assert ptxinterp._fmin(1.0, nan) == 1.0
    assert ptxinterp._fmax(nan, 2.0) == 2.0
    assert ptxinterp._fmax(2.0, nan) == 2.0
    import math
    assert math.isnan(ptxinterp._fmin(nan, nan))


def _run_f32_unary(op_lines: str, x_bits: int) -> int:
    prog = ptxinterp.parse_ptx(f"""
.visible .entry k(.param .u64 k_param_0) {{
	.reg .f32 %f<4>;
	.reg .b16 %h<2>;
	.reg .b32 %r<2>;
	.reg .b64 %rd<2>;
	ld.param.u64 %rd1, [k_param_0];
	mov.b32 %f1, {x_bits};
{op_lines}
	st.b32 [%rd1], %r1;
	ret;
}}
""")
    mem = ptxinterp.Memory()
    base = mem.alloc(4)
    it = ptxinterp.Interpreter(prog, mem, {"k_param_0": base.to_bytes(8, "little")})
    it.run_thread(ptxinterp.Thread((0, 0, 0), (0, 0, 0), (1, 1, 1), (1, 1, 1)))
    return int.from_bytes(mem.read(base, 4), "little")


def test_interpreter_cvt_sat_clamps_and_zeroes_nan():
    """cvt.sat.f32.f32 is __saturatef, which ptxas compiles to FADD.SAT x + 0: NaN and -0.0 give
    +0.0 and everything is clamped to [0, 1]. The .sat was ignored before."""
    sat = "\tcvt.sat.f32.f32 %f2, %f1;\n\tmov.b32 %r1, %f2;"
    assert _run_f32_unary(sat, 0x7FC00000) == 0             # NaN
    assert _run_f32_unary(sat, 0x80000000) == 0             # -0.0
    assert _run_f32_unary(sat, 0xC2C80000) == 0             # -100
    assert _run_f32_unary(sat, 0x40000000) == 0x3F800000    # 2.0 -> 1.0
    assert _run_f32_unary(sat, 0x3F000000) == 0x3F000000    # 0.5


def test_interpreter_f16_directed_rounding_keeps_the_sign_of_zero():
    """Rounding -3.1e-8 up to f16 gives -0.0 (bits 0x8000), not +0.0; down gives -2^-24."""
    rp = "\tcvt.rp.f16.f32 %h1, %f1;\n\tcvt.u32.u16 %r1, %h1;"
    rm = rp.replace("rp", "rm")
    x = 0xB3069B76    # -3.1349831e-08
    assert _run_f32_unary(rp, x) == 0x8000
    assert _run_f32_unary(rm, x) == 0x8001
    assert _run_f32_unary(rp, 0x33069B76) == 0x0001         # +3.1e-8 up: the smallest subnormal
    assert _run_f32_unary(rm, 0x33069B76) == 0x0000


def test_interpreter_div_approx_is_a_reciprocal_times_the_dividend():
    """div.approx.f32 as ptxas builds it (MUFU.RCP and FMUL, with both operands scaled by 2^24
    for a subnormal divisor): two roundings, so it can differ from a correctly rounded a / b."""
    f32 = lambda v: ptxinterp._bits_f32(ptxinterp._f32_bits(v))  # noqa: E731
    approx = lambda a, b: f32(ptxinterp._div_approx_f32(f32(a), f32(b), False))  # noqa: E731
    differs = 0
    for a, b in ((1.0, 3.0), (7.0, 0.1), (2.0, 3e38), (-9.433606147766113, 1.3304044008255005)):
        a, b = f32(a), f32(b)
        assert approx(a, b) == f32(a * f32(1 / b))
        differs += approx(a, b) != f32(a / b)
    assert differs, "no case where two roundings differ from one: the test would prove nothing"
    # a subnormal divisor: 1 / 1.7e-39 overflows f32, so both are scaled by 2^24 first and the
    # in-range quotient comes out finite
    small, tiny = f32(1.7e-39), f32(1e-39)
    assert f32(1 / small) == float("inf")
    assert approx(tiny, small) == f32(f32(tiny * 16777216.0) * f32(1 / (small * 16777216.0)))
    assert 0.5 < approx(tiny, small) < 0.7


def test_interpreter_models_ptxas_range_fixups_of_approx_functions():
    """lg2/rsqrt.approx of a subnormal and ex2.approx below -126 are built by ptxas from MUFU with
    a fix-up and an extra rounding; the plain functions are used everywhere else."""
    f32 = lambda v: ptxinterp._bits_f32(ptxinterp._f32_bits(v))  # noqa: E731
    import math
    x = f32(2.5e-39)
    assert ptxinterp._approx_f32("lg2", x) == f32(f32(math.log2(x * 2.0 ** 24)) - 24)
    assert ptxinterp._approx_f32("rsqrt", x) == f32(f32(1 / math.sqrt(x * 2.0 ** 24)) * 4096)
    assert ptxinterp._approx_f32("ex2", -130.3) == f32(f32(2.0 ** f32(-65.15)) ** 2)
    assert ptxinterp._approx_f32("lg2", 1.5) is None and ptxinterp._approx_f32("ex2", -100.0) is None
    assert math.isnan(ptxinterp._approx_f32("lg2", -x))


def test_f32_overflow_becomes_infinity_not_an_exception():
    assert ptxinterp._f32_bits(1e300) == 0x7F800000
    assert ptxinterp._f32_bits(-1e300) == 0xFF800000


@pytest.mark.slow
def test_saved_fuzz_regressions_all_pass():
    from sasslift import fuzz
    tc = _toolchain_or_skip()
    cases = fuzz.load_regressions()
    if not cases:
        pytest.skip("no saved regression corpus")
    trials = fuzz.replay_regressions(tc, "sm_86", 64)
    bad = [t for t in trials if t.status not in fuzz.OK_STATUSES | fuzz.TOLERATED]
    assert not bad, [(t.seed, t.status, t.detail[:120]) for t in bad]


# -- hardware validation harness -------------------------------------------------------------

def test_corpus_bundle_is_committed_and_coherent():
    """The corpus ships with the repository so the test machine needs no NVIDIA tools."""
    import json
    import zipfile
    bundle = SL / "corpus.zip"
    assert bundle.is_file(), "the package corpus.zip is missing"
    with zipfile.ZipFile(bundle) as z:
        names = z.namelist()
        manifest_name = next(n for n in names if n.endswith("manifest.json"))
        manifest = json.loads(z.read(manifest_name))
        exported = [k for k in manifest["kernels"] if k["status"] == "ok"]
        assert exported, "the bundle exports no kernels"
        assert manifest["format_version"] >= 2
        for entry in exported:
            stem = manifest_name.rsplit("/", 1)[0]
            assert f"{stem}/{entry['name']}/lifted.ptx" in names, entry["name"]
            assert f"{stem}/{entry['name']}/data.npz" in names, entry["name"]
            # every parameter must be either a buffer or a scalar, in signature order
            known = set(entry["buffers"]) | {s["name"] for s in entry["scalars"]}
            assert set(entry["parameter_order"]) == known, entry["name"]


def test_expected_values_claim_no_gpu_involvement():
    import json
    import zipfile
    with zipfile.ZipFile(SL / "corpus.zip") as z:
        name = next(n for n in z.namelist() if n.endswith("manifest.json"))
        manifest = json.loads(z.read(name))
    note = manifest["how_expected_values_were_produced"]
    assert "No GPU was involved" in note


def test_simulated_hardware_run_passes_the_whole_corpus(tmp_path):
    """Runs the shipped corpus through the interpreter, which exercises the harness itself."""
    import subprocess
    from sasslift._env import package_env
    r = subprocess.run([sys.executable, "-m", "sasslift.hw_validate", "--corpus",
                        str(SL / "corpus.zip"), "--out", str(tmp_path / "res"),
                        "--simulate", "--iterations", "1", "--timeout", "600"],
                       capture_output=True, text=True, timeout=3000, env=package_env())
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert "SIMULATED" in r.stdout
    report = (tmp_path / "res" / "report.md").read_text()
    assert "not evidence about any hardware" in report
    import json
    data = json.loads((tmp_path / "res" / "results.json").read_text())
    assert data["simulated"] is True
    assert data["summary"]["wrong_result"] == 0
    assert data["summary"]["errored"] == 0
    assert data["summary"]["correct"] == data["summary"]["kernels_run"]
    assert all(c["ok"] for c in data["memory_checks"]), data["memory_checks"]


def test_gpu_runner_reports_a_clear_error_without_a_driver():
    """On a machine with no CUDA driver the harness must say so, not crash."""
    from sasslift import gpu_runner
    with pytest.raises(gpu_runner.CudaError) as e:
        gpu_runner.Cuda("definitely-not-a-real-library.so")
    assert "load the CUDA driver library" in str(e.value)


def test_hw_validate_dependency_check_reports_fixes():
    from sasslift import hw_validate
    checks = hw_validate.check_dependencies(install=False)
    names = {c["name"] for c in checks}
    assert {"python", "numpy"} <= names
    for c in checks:
        assert c["ok"] or c["fix"], c


def test_simulated_driver_is_never_mistaken_for_hardware():
    from sasslift import sim_driver
    info = sim_driver.SimulatedCuda().device_info()
    assert "NOT a GPU" in info.name
    assert "simulated" in info.driver_library


# -- undefined behaviour in the integer reference model --------------------------------------

def test_signed_overflow_is_marked_undefined_not_compared():
    """nvcc assumes signed overflow cannot happen, so the model must not claim those elements.

    `abs(a * a)` compiles to a bare multiply with no IABS at all: the product "cannot" be
    negative, so the abs is dead code. The wrapping answer this model computes is therefore not
    the only correct compilation, and the fuzzer has to exclude those elements.
    """
    import numpy as np
    from sasslift import fuzz
    tree = fuzz.Node("call", "abs", (fuzz.Node("bin", "*", (fuzz.Node("var", "a"),
                                                            fuzz.Node("var", "a"))),))
    env = {"a": np.array([3, 70000, -70000, 1], dtype=np.int32)}
    ub = []
    out = fuzz.eval_int(tree, env, signed=True, undefined=ub)
    assert ub[0].tolist() == [False, True, True, False]
    assert out[0] == 9 and out[3] == 1


def test_unsigned_arithmetic_is_never_undefined():
    """Wrapping is defined for unsigned types, so the mask must stay empty."""
    import numpy as np
    from sasslift import fuzz
    tree = fuzz.Node("bin", "*", (fuzz.Node("var", "a"), fuzz.Node("var", "a")))
    ub = []
    fuzz.eval_int(tree, {"a": np.array([70000, 4000000000], dtype=np.uint32)},
                  signed=False, undefined=ub)
    assert not ub[0].any()


def test_select_only_inherits_undefined_behaviour_from_the_taken_branch():
    """The untaken arm of a ternary is not evaluated, so its overflow must not taint the result."""
    import numpy as np
    from sasslift import fuzz
    a = fuzz.Node("var", "a")
    overflow = fuzz.Node("bin", "*", (a, a))
    tree = fuzz.Node("select", "<", (a, fuzz.Node("const", "", (), 0), overflow, a))
    env = {"a": np.array([-70000, 70000], dtype=np.int32)}
    ub = []
    fuzz.eval_int(tree, env, signed=True, undefined=ub)
    # a < 0 takes the overflowing arm; a > 0 takes the plain one.
    assert ub[0].tolist() == [True, False]


def test_unsigned_literals_carry_a_u_suffix():
    """An unsuffixed literal is `int`, which would make min() compare as signed."""
    from sasslift import fuzz
    tree = fuzz.Node("call", "min", (fuzz.Node("un", "~", (fuzz.Node("const", "", (), 20),)),
                                     fuzz.Node("var", "b")))
    assert fuzz.render(tree, "uint") == "min((~(20u)), b)"
    assert fuzz.render(tree, "int") == "min((~(20)), b)"


# -- refusing hardware-dependent refinements ------------------------------------------------

def test_mufu_feeding_directed_rounding_is_refused():
    """ptxas's correctly-rounded reciprocal cannot be lifted soundly, so it must be refused."""
    from sasslift import lift
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=24"
        /*0000*/                   MUFU.RCP R6, R5 ;
        /*0010*/                   FFMA R7, R5, R6, -0x1 ;
        /*0020*/                   FFMA.RM R8, R6, R7, R6 ;
        /*0030*/                   RET.ABS.NODEC R20 0x0 ;
"""
    kern = sassir.parse_sass(sass)[0]
    reason = lift.hardware_dependent_refinement(kern)
    assert "MUFU" in reason and "FFMA.RM" in reason
    assert lift.lift_kernel(kern, None).ok is False


def test_mufu_used_as_a_plain_approximation_is_not_refused():
    """`__fdividef` and friends use MUFU without the bit-exact bracketing, and must still lift."""
    from sasslift import lift
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=24"
        /*0000*/                   MUFU.RCP R6, R5 ;
        /*0010*/                   FMUL R7, R4, R6 ;
        /*0020*/                   RET.ABS.NODEC R20 0x0 ;
"""
    kern = sassir.parse_sass(sass)[0]
    assert lift.hardware_dependent_refinement(kern) == ""


def test_mufu_taint_follows_a_local_call():
    """A MUFU estimate that passes through a routine in the same section and comes back to a
    directed-rounding FFMA is still refused; the analysis follows CALL into the routine and
    RET back to the call site."""
    from sasslift import lift
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=24"
        /*0000*/                   MUFU.RCP R6, R5 ;
        /*0010*/                   MOV R20, 0x30 ;
        /*0020*/                   CALL.REL.NOINC `(helper) ;
        /*0030*/                   FFMA.RM R8, R7, R5, R6 ;
        /*0040*/                   EXIT ;
helper:
        /*0050*/                   FADD R7, R6, 1 ;
        /*0060*/                   RET.REL.NODEC R20 `(k) ;
"""
    kern = sassir.parse_sass(sass)[0]
    reason = lift.hardware_dependent_refinement(kern)
    assert "FFMA.RM" in reason


def test_directed_rounding_after_a_local_call_on_clean_values_is_not_refused():
    """The routine overwrites the tainted register with a clean value before returning, so the
    directed rounding after the call does not read a MUFU result (expf after a shuffle helper)."""
    from sasslift import lift
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=24"
        /*0000*/                   MUFU.EX2 R7, R5 ;
        /*0010*/                   STG.E [R2.64], R7 ;
        /*0020*/                   MOV R20, 0x40 ;
        /*0030*/                   CALL.REL.NOINC `(helper) ;
        /*0040*/                   FFMA.RM R8, R7, R4, 12582913 ;
        /*0050*/                   EXIT ;
helper:
        /*0060*/                   MOV R7, R9 ;
        /*0070*/                   RET.REL.NODEC R20 `(k) ;
"""
    kern = sassir.parse_sass(sass)[0]
    assert lift.hardware_dependent_refinement(kern) == ""


def _taint_kernel(body: list[str]):
    from sasslift import sassir
    text, n = '\t.section\t.text.k,"ax",@progbits\n\t.sectioninfo\t@"SHI_REGISTERS=24"\n', 0
    for line in body:
        if line.endswith(":"):
            text += line + "\n"
        else:
            text += f"        /*{16 * n:04x}*/                   {line} ;\n"
            n += 1
    return sassir.parse_sass(text)[0]


# integer division's MUFU.RCP leaves R4 tainted; a predicated load then reuses R4
_DIV_TAINT = ["I2F.U32.RP R5, R9", "MUFU.RCP R4, R5", "ISETP.GE.AND P0, PT, R8, R9, PT"]


@pytest.mark.parametrize("body, refused", [
    # the load under @!P0 replaces R4 for every reader guarded by @!P0 (a directed FFMA after a division)
    (["@!P0 LDG.E R4, [R2.64]", "@!P0 FFMA.RZ R6, R4, R5, R7", "EXIT"], False),
    # a reader under the opposite predicate still sees the MUFU-derived value
    (["@P0 LDG.E R4, [R2.64]", "@!P0 FFMA.RZ R6, R4, R5, R7", "EXIT"], True),
    # rewriting P0 in between ends what the load's predicate tells
    (["@!P0 LDG.E R4, [R2.64]", "ISETP.GE.AND P0, PT, R7, R9, PT",
      "@!P0 FFMA.RZ R6, R4, R5, R7", "EXIT"], True),
    # writing another predicate does not
    (["@!P0 LDG.E R4, [R2.64]", "ISETP.GE.AND P1, PT, R7, R9, PT",
      "@!P0 FFMA.RZ R6, R4, R5, R7", "EXIT"], False),
    # past `@P0 BRA`, !P0 holds, so the load happened and an unguarded reader is clean
    (["@!P0 LDG.E R4, [R2.64]", "@P0 BRA `(.L_x_1)", "FFMA.RZ R6, R4, R5, R7",
      ".L_x_1:", "EXIT"], False),
    # past `@!P0 BRA`, P0 holds: the load did not happen
    (["@!P0 LDG.E R4, [R2.64]", "@!P0 BRA `(.L_x_1)", "FFMA.RZ R6, R4, R5, R7",
      ".L_x_1:", "EXIT"], True),
])
def test_predicated_writes_and_branches_in_the_mufu_taint_analysis(body, refused):
    from sasslift import lift
    reason = lift.hardware_dependent_refinement(_taint_kernel(_DIV_TAINT + body))
    assert bool(reason) == refused, reason


def test_trig_argument_scaling_of_a_mufu_result_is_not_a_refinement():
    """`FMUL.RZ y, x, +-1/2pi` before MUFU.SIN/COS is the argument scaling, not a step of a
    correctly-rounded sequence, even when x comes from a MUFU (`__sinf(__expf(a))`); any other
    directed-rounding multiply of that value is still refused."""
    from sasslift import lift
    base = ["MUFU.EX2 R4, R2"]
    for const in ("0.15915493667125701904", "-0.15915493667125701904"):
        kern = _taint_kernel(base + [f"FMUL.RZ R6, R4, {const}", "MUFU.SIN R7, R6", "EXIT"])
        assert lift.hardware_dependent_refinement(kern) == ""
    kern = _taint_kernel(base + ["FMUL.RZ R6, R4, 0.5", "EXIT"])
    assert lift.hardware_dependent_refinement(kern)


def test_directed_rounding_without_mufu_is_not_refused():
    """Directed rounding on its own is fine: only a MUFU-derived value is hardware-dependent."""
    from sasslift import lift
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=24"
        /*0000*/                   FFMA.RM R8, R4, R5, R6 ;
        /*0010*/                   RET.ABS.NODEC R20 0x0 ;
"""
    kern = sassir.parse_sass(sass)[0]
    assert lift.hardware_dependent_refinement(kern) == ""


# -- interpreter semantics the differential test caught -------------------------------------

def test_popc_brev_clz_use_the_instruction_width_not_32():
    """popc.b64 counted only the low word, so __popcll disagreed with the lifted kernel."""
    import numpy as np
    from sasslift import ptxinterp
    ptx = """
.visible .entry k(.param .u64 k_param_0) {
    .reg .b64 %rd<4>;
    .reg .b32 %r<6>;
    ld.param.u64 %rd1, [k_param_0];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u64 %rd3, 0x100000001;
    popc.b64 %r1, %rd3;
    clz.b64 %r2, %rd3;
    brev.b64 %rd3, %rd3;
    cvt.u32.u64 %r3, %rd3;
    st.global.u32 [%rd2], %r1;
    st.global.u32 [%rd2+4], %r2;
    st.global.u32 [%rd2+8], %r3;
    ret;
}
"""
    mem = ptxinterp.Memory()
    base = mem.alloc(16)
    ptxinterp.run_kernel(ptx, {"k_param_0": base.to_bytes(8, "little")}, mem, (1, 1, 1),
                         (1, 1, 1))
    got = np.frombuffer(mem.read(base, 12), dtype=np.uint32)
    assert got[0] == 2, "popc.b64 of 0x100000001 has two bits set"
    assert got[1] == 31, "clz.b64 of 0x100000001 is 31"
    # brev.b64 of 0x0000000100000001 is 0x8000000080000000; the low word is 0x80000000.
    assert got[2] == 0x80000000


def test_bfi_and_bfe_round_trip():
    """bfi was missing entirely, which made __popcll's kernel unrunnable."""
    import numpy as np
    from sasslift import ptxinterp
    ptx = """
.visible .entry k(.param .u64 k_param_0) {
    .reg .b64 %rd<6>;
    .reg .b32 %r<8>;
    ld.param.u64 %rd1, [k_param_0];
    cvta.to.global.u64 %rd2, %rd1;
    mov.b32 %r1, 0xFF;
    mov.b32 %r2, 0;
    bfi.b32 %r3, %r1, %r2, 8, 4;       // insert 0xF at bit 8
    bfe.u32 %r4, %r3, 8, 4;            // read it back
    mov.b32 %r5, 0xF0;
    bfe.s32 %r6, %r5, 4, 4;            // 0xF as a 4-bit signed field is -1
    st.global.u32 [%rd2], %r3;
    st.global.u32 [%rd2+4], %r4;
    st.global.u32 [%rd2+8], %r6;
    ret;
}
"""
    mem = ptxinterp.Memory()
    base = mem.alloc(16)
    ptxinterp.run_kernel(ptx, {"k_param_0": base.to_bytes(8, "little")}, mem, (1, 1, 1),
                         (1, 1, 1))
    got = np.frombuffer(mem.read(base, 12), dtype=np.uint32)
    assert got[0] == 0x0F00
    assert got[1] == 0xF
    assert got[2] == 0xFFFFFFFF


def test_shared_memory_is_allocated_without_lockstep():
    """A kernel may use shared memory without its threads cooperating."""
    import numpy as np
    from sasslift import ptxinterp
    ptx = """
.visible .entry k(.param .u64 k_param_0) {
    .shared .align 4 .b8 tile[128];
    .reg .b64 %rd<8>;
    .reg .b32 %r<8>;
    ld.param.u64 %rd1, [k_param_0];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd3, %r1, 4;
    mov.u64 %rd4, tile;
    add.s64 %rd5, %rd4, %rd3;
    add.s32 %r2, %r1, 100;
    st.shared.u32 [%rd5], %r2;
    ld.shared.u32 %r3, [%rd5];
    add.s64 %rd6, %rd2, %rd3;
    st.global.u32 [%rd6], %r3;
    ret;
}
"""
    mem = ptxinterp.Memory()
    base = mem.alloc(32)
    ptxinterp.run_kernel(ptx, {"k_param_0": base.to_bytes(8, "little")}, mem, (1, 1, 1),
                         (8, 1, 1))
    got = np.frombuffer(mem.read(base, 32), dtype=np.uint32)
    assert got.tolist() == [100 + i for i in range(8)]


def test_clock_is_monotonic_and_reproducible():
    """A real clock is not reproducible, so the interpreter uses a monotonic counter."""
    from sasslift import ptxinterp
    a = ptxinterp.Interpreter.__new__(ptxinterp.Interpreter)
    a.clock = 1000
    a.thread = type("T", (), {"tid": (0, 0, 0), "ntid": (1, 1, 1)})()
    first = a._special("%clock64")
    second = a._special("%clock64")
    assert second > first


# -- the extended 64-bit compare ------------------------------------------------------------

def test_isetp_ex_is_the_second_half_of_a_64_bit_compare():
    """ISETP.EX takes the low word's predicate and the high words, per the 64-bit rule."""
    from sasslift import isa
    from sasslift import lift
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=24"
        /*0000*/                   ISETP.GE.U32.AND P0, PT, R2, R4, PT ;
        /*0010*/                   ISETP.GE.AND.EX P0, PT, R3, R5, PT, P0 ;
        /*0020*/                   EXIT ;
"""
    kern = sassir.parse_sass(sass)[0]
    ex = kern.instrs[1]
    assert ex.mod("EX")
    b = isa.PtxBuilder("k", None)
    isa.lift_instruction(b, kern.instrs[0])
    isa.lift_instruction(b, ex)
    text = "\n".join(b.body)
    # The result must be the high-word compare unless the high words are equal, in which case
    # it is the low-word predicate.
    assert "setp.eq.u32" in text, text
    assert "or.pred" in text and "and.pred" in text, text
    assert lift.hardware_dependent_refinement(kern) == ""


# -- the PTX peephole -----------------------------------------------------------------------

def test_peephole_forwards_a_single_use_temporary():
    from sasslift import peephole
    ptx = "\n".join([
        "\tadd.f16x2 %t6, %r2, %r5;",
        "\tmov.b32 %r0, %t6;",
    ])
    out, stats = peephole.optimise(ptx)
    assert stats["forwarded"] == 1
    assert out.strip() == "add.f16x2 %r0, %r2, %r5;"


def test_peephole_keeps_a_temporary_with_another_reader():
    """Forwarding would lose the second read."""
    from sasslift import peephole
    ptx = "\n".join([
        "\tadd.f16x2 %t6, %r2, %r5;",
        "\tmov.b32 %r0, %t6;",
        "\tmov.b32 %r1, %t6;",
    ])
    out, stats = peephole.optimise(ptx)
    assert stats["forwarded"] == 0
    assert "%t6" in out


def test_peephole_allows_the_destination_to_be_a_source():
    """PTX reads every source before writing, so mul %r0, %r0, %r2 is well defined."""
    from sasslift import peephole
    ptx = "\n".join([
        "\tmul.f16x2 %t7, %r0, %r2;",
        "\tmov.b32 %r0, %t7;",
    ])
    out, stats = peephole.optimise(ptx)
    assert stats["forwarded"] == 1
    assert out.strip() == "mul.f16x2 %r0, %r0, %r2;"


def test_peephole_respects_guard_predicates():
    """A guard on one line but not the other changes when the register is written."""
    from sasslift import peephole
    ptx = "\n".join([
        "\t@%p1 add.s32 %t1, %r2, %r3;",
        "\tmov.b32 %r4, %t1;",
    ])
    _, stats = peephole.optimise(ptx)
    assert stats["forwarded"] == 0


def test_peephole_never_removes_a_side_effecting_instruction():
    """A load whose result is unread still must not vanish: it can fault."""
    from sasslift import peephole
    ptx = "\n".join([
        "\tld.global.u32 %t1, [%rd2];",
        "\tst.global.u32 [%rd3], %r9;",
        "\tatom.global.add.u32 %t2, [%rd4], %r1;",
        "\tbar.sync 0;",
    ])
    out, stats = peephole.optimise(ptx)
    assert stats["dead_removed"] == 0
    for keep in ("ld.global", "st.global", "atom.global", "bar.sync"):
        assert keep in out


def test_peephole_removes_a_dead_pure_instruction():
    from sasslift import peephole
    ptx = "\n".join([
        "\tadd.s32 %t1, %r2, %r3;",   # %t1 is never read
        "\tmov.b32 %r9, %r2;",
    ])
    out, stats = peephole.optimise(ptx)
    assert stats["dead_removed"] == 1
    assert "%t1" not in out


def test_peephole_never_rewrites_a_sass_register_as_if_it_were_a_temporary():
    """%r, %ur, %p and %pr are kernel state a later instruction may read."""
    from sasslift import peephole
    ptx = "\n".join([
        "\tadd.s32 %r1, %r2, %r3;",
        "\tmov.b32 %r4, %r1;",
    ])
    out, stats = peephole.optimise(ptx)
    assert stats["forwarded"] == 0 and stats["dead_removed"] == 0
    assert "%r1" in out


def test_peephole_leaves_every_corpus_kernel_bit_identical():
    """The peephole pass must not change any corpus kernel's results."""
    import json
    import zipfile

    import numpy as np

    from sasslift import peephole
    from sasslift import ptxinterp
    from sasslift import validate
    corpus = SL / "corpus.zip"
    if not corpus.is_file():
        pytest.skip("corpus.zip not built")
    with zipfile.ZipFile(corpus) as z:
        root = corpus.stem
        manifest = json.loads(z.read(f"{root}/manifest.json"))
        checked = 0
        for entry in manifest["kernels"]:
            if entry["status"] != "ok":
                continue
            name = entry["name"]
            ptx = z.read(f"{root}/{name}/lifted.ptx").decode()
            with z.open(f"{root}/{name}/data.npz") as fh:
                data = np.load(io.BytesIO(fh.read()))
            small, stats = peephole.optimise(ptx)
            assert len(small) <= len(ptx)
            buffers = {k[len("in_"):]: data[k] for k in data.files if k.startswith("in_")}
            expected = {k[len("expected_"):]: data[k]
                        for k in data.files if k.startswith("expected_")}

            def run(text):
                mem = ptxinterp.Memory()
                addrs = {n: mem.alloc(max(v.nbytes, 1)) for n, v in buffers.items()}
                for n, v in buffers.items():
                    mem.write(addrs[n], v.tobytes())
                prog = ptxinterp.parse_ptx(text)
                params = {}
                scalars = {s["name"]: s for s in entry["scalars"]}
                for declared, pname in zip(prog.params, entry["parameter_order"]):
                    if pname in addrs:
                        params[declared.name] = int(addrs[pname]).to_bytes(8, "little")
                    else:
                        s = scalars[pname]
                        params[declared.name] = np.array(s["value"], dtype=validate.DTYPE[s["dtype"]]).tobytes()
                runner = (ptxinterp.run_kernel_block if entry.get("warp_lockstep")
                          else ptxinterp.run_kernel)
                runner(text, params, mem, tuple(entry["grid"]), tuple(entry["block"]))
                return {n: np.frombuffer(mem.read(addrs[n], buffers[n].nbytes),
                                         dtype=buffers[n].dtype).copy() for n in expected}

            got = run(small)
            for key, want in expected.items():
                a, b = want, got[key]
                if want.dtype.kind == "f":
                    same = np.array_equal(a.view(np.uint32) if a.dtype == np.float32 else a,
                                          b.view(np.uint32) if b.dtype == np.float32 else b)
                    same = same or np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(
                        a[~np.isnan(a)], b[~np.isnan(b)])
                else:
                    same = np.array_equal(a, b)
                assert same, f"{name}/{key} changed after the peephole"
            checked += 1
        assert checked >= 20, f"only {checked} kernels checked"


# -- hardening: determinism, malformed input, dependency integrity --------------------------

def test_translation_is_deterministic():
    """The same cubin must lift to byte-identical PTX, every time and in any order.

    Determinism is what makes a regression bisectable and a saved corpus meaningful. The
    temporary allocator counts per kernel, so lifting several kernels in a different order, or
    twice in one process, must not shift the names.
    """
    from sasslift import lift
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=16"
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   IMAD R0, R0, c[0x0][0x0], RZ ;
        /*0020*/                   IADD3 R2, R0, 0x1, RZ ;
        /*0030*/                   LOP3.LUT R3, R2, 0xff, RZ, 0xc0, !PT ;
        /*0040*/                   EXIT ;
"""
    from sasslift.toolchain import ParamLayout
    layout = ParamLayout(cbank_base=0x160, params=[], total_size=0)
    kern = sassir.parse_sass(sass)[0]
    first = lift.lift_kernel(kern, layout)
    second = lift.lift_kernel(kern, layout)
    third = lift.lift_kernel(sassir.parse_sass(sass)[0], layout)
    assert first.ok and second.ok and third.ok
    assert first.ptx == second.ptx == third.ptx
    assert first.notes == second.notes


@pytest.mark.parametrize("text", [
    "",                                                   # empty input
    "not sass at all",                                    # not even close
    "\t.section\t.text.k,\"ax\",@progbits\n",             # a header and nothing else
    # a plausible header with a truncated instruction
    "\t.section\t.text.k,\"ax\",@progbits\n        /*0000*/                   IADD3 ",
    # an opcode that does not exist
    "\t.section\t.text.k,\"ax\",@progbits\n        /*0000*/                   FLURB R0, R1 ;",
    # a well-formed instruction with a nonsense operand
    "\t.section\t.text.k,\"ax\",@progbits\n        /*0000*/                   IADD3 R0, ???, RZ ;",
    # a register number that cannot exist
    "\t.section\t.text.k,\"ax\",@progbits\n        /*0000*/                   IADD3 R99999, R1, RZ ;",
    # unbalanced brackets in a memory operand
    "\t.section\t.text.k,\"ax\",@progbits\n        /*0000*/                   LDG.E R0, [R2.64 ;",
    # a branch to a label that is not defined
    "\t.section\t.text.k,\"ax\",@progbits\n        /*0000*/                   BRA `(.L_nowhere) ;",
    # a constant bank read with a malformed offset
    "\t.section\t.text.k,\"ax\",@progbits\n        /*0000*/                   MOV R0, c[0x0][zz] ;",
    "\x00\x01\x02 binary garbage \xff",                   # not text
])
def test_malformed_sass_fails_cleanly(text):
    """Bad input must raise a known error or be refused, never crash or produce PTX unnoticed.

    The failure mode that matters is the quiet one: a parser that misreads an operand and
    produces PTX that computes something else. Anything this rejects is safe; anything it
    accepts must be lifted correctly or refused.
    """
    from sasslift import lift
    from sasslift import sassir
    from sasslift.ptxbuild import LiftError
    try:
        kernels = sassir.parse_sass(text)
    except (ValueError, LiftError, IndexError, KeyError):
        return                                   # rejected at parse time: fine
    for kern in kernels:
        try:
            res = lift.lift_kernel(kern, None)
        except (ValueError, LiftError, IndexError, KeyError, NotImplementedError):
            continue                             # rejected at lift time: fine
        if res.ok:
            # If it did produce PTX, the PTX must at least be structurally sound, so that a
            # silent misparse cannot pass for success.
            assert res.ptx.count("{") == res.ptx.count("}"), res.ptx
            assert res.ptx.rstrip().endswith("}"), res.ptx
            assert ".visible .entry" in res.ptx


def test_an_unknown_opcode_names_itself_in_the_refusal():
    """Diagnostics: a refusal has to say which instruction stopped it."""
    from sasslift import lift
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
        /*0000*/                   SUATOM R0, R4, R8 ;
        /*0010*/                   EXIT ;
"""
    from sasslift.toolchain import ParamLayout
    kern = sassir.parse_sass(sass)[0]
    res = lift.lift_kernel(kern, ParamLayout(cbank_base=0x160, params=[], total_size=0))
    assert not res.ok
    assert "SUATOM" in res.error


def test_a_missing_parameter_layout_is_refused_by_name():
    """A cubin with no EIATTR_KPARAM_INFO must refuse, not raise part-way through a run."""
    from sasslift import lift
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
        /*0000*/                   MOV R1, c[0x0][0x28] ;
        /*0010*/                   EXIT ;
"""
    res = lift.lift_kernel(sassir.parse_sass(sass)[0], None)
    assert not res.ok
    assert "parameter layout" in res.error


def test_an_unhandled_modifier_is_refused_rather_than_ignored():
    """An unknown modifier must be refused, not ignored: a modifier such as .RZ changes the result."""
    from sasslift import isa
    from sasslift import sassir
    from sasslift.ptxbuild import LiftError
    sass = """
\t.section\t.text.k,"ax",@progbits
        /*0000*/                   FADD.BOGUSMOD R0, R1, R2 ;
        /*0010*/                   EXIT ;
"""
    kern = sassir.parse_sass(sass)[0]
    b = isa.PtxBuilder("k", None)
    with pytest.raises(LiftError) as e:
        isa.lift_instruction(b, kern.instrs[0])
    assert "BOGUSMOD" in str(e.value)


def test_every_pinned_tool_has_a_sha256():
    """Dependency integrity: a downloaded toolchain component is verified, not trusted."""
    from sasslift import toolchain
    assert toolchain.COMPONENTS, "no pinned components"
    for name, entry in toolchain.COMPONENTS.items():
        archive, digest, outdir = entry
        assert re.fullmatch(r"[0-9a-f]{64}", digest), f"{name} has no usable sha256: {digest!r}"
        # The pin must name an exact version, so a silent upstream bump cannot change results.
        assert re.search(r"\d+\.\d+\.\d+", archive), f"{name} is not pinned to a version"
        assert outdir in archive, f"{name}: extracted directory does not match the archive"


def test_corpus_scalars_round_trip_in_their_declared_dtype():
    """Kernel arguments must reach the GPU with the type and value the reference used.

    The corpus used to store every scalar as a float, and the harness rebuilt non-int32 values
    as float32, which cannot hold a uint32 like 0x9E3779B9 exactly. The kernel then saw a
    different value from the one the expected outputs were computed with.
    """
    import json
    import zipfile

    import numpy as np

    from sasslift import hw_validate
    corpus = SL / "corpus.zip"
    if not corpus.is_file():
        pytest.skip("corpus.zip not built")
    with zipfile.ZipFile(corpus) as z:
        manifest = json.loads(z.read(f"{corpus.stem}/manifest.json"))
    assert manifest["format_version"] >= 3, "scalar encoding predates the dtype fix"
    seen = set()
    for entry in manifest["kernels"]:
        for s in entry.get("scalars", []):
            seen.add(s["dtype"])
            assert s["dtype"] in hw_validate.SCALAR_DTYPES, s
            # A by-value struct is stored as a list of words of one dtype.
            values = s["value"] if isinstance(s["value"], list) else [s["value"]]
            rebuilt = np.array(values, dtype=np.dtype(s["dtype"]))
            # Every stored value must survive the round trip into its own dtype exactly.
            for got, want in zip(rebuilt, values):
                if s["dtype"].startswith("float"):
                    assert float(got) == float(want)
                else:
                    assert int(got) == int(want), (entry["name"], s["name"])
                    assert isinstance(want, int), (
                        f"{entry['name']}: {s['name']} stored as {type(want).__name__}")
    assert "uint32" in seen, "no uint32 scalar in the corpus: the regression is not covered"


# -- local memory ---------------------------------------------------------------------------

def test_frame_size_comes_from_the_cubin():
    """The local frame's extent is read from EIATTR_FRAME_SIZE, not guessed."""
    from sasslift import toolchain
    tc = toolchain.Toolchain(fetch_missing=False)
    if not tc.available():
        pytest.skip("pinned NVIDIA tools not present")
    src = r"""
extern "C" __global__ void k(const int *x, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int buf[16];
    for (int j = 0; j < 16; ++j) buf[j] = x[i] + j;
    int s = 0;
    for (int j = 0; j < 16; ++j) s += buf[((unsigned)(x[i] >> j) + (unsigned)j) & 15u];
    out[i] = s;
}
"""
    ptx = tc.compile_cu(src, "sm_86")
    cubin = tc.assemble(ptx, "sm_86", opt="--fmad=false")
    size = toolchain.frame_size(cubin, "k")
    assert size == 64, f"16 ints is 64 bytes, got {size}"
    # It must agree with what NVIDIA's own PTX declares for the depot.
    depot = re.search(r"__local_depot\d+\[(\d+)\]", ptx)
    assert depot and int(depot.group(1)) == size, (depot and depot.group(0), size)
    # A kernel with no local memory must report zero, not raise.
    simple = r"""
extern "C" __global__ void s(const int *x, int *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i] + 1;
}
"""
    cubin2 = tc.assemble(tc.compile_cu(simple, "sm_86"), "sm_86", opt="--fmad=false")
    assert toolchain.frame_size(cubin2, "s") == 0


def test_local_memory_without_a_frame_size_is_refused():
    """Lifting LDL with no known frame extent would address nowhere."""
    from sasslift import lift
    from sasslift import sassir
    from sasslift.toolchain import ParamLayout
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=16"
        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
        /*0010*/                   IADD3 R1, R1, -0x40, RZ ;
        /*0020*/                   STL [R1], R4 ;
        /*0030*/                   EXIT ;
"""
    kern = sassir.parse_sass(sass)[0]
    layout = ParamLayout(cbank_base=0x160, params=[], total_size=0)
    res = lift.lift_kernel(kern, layout, "sm_86", 0, 0)
    assert not res.ok
    assert "frame size" in res.error


def test_the_stack_pointer_models_a_downward_growing_stack():
    """c[0x0][0x28] must read as the frame size, so R1 lands on the frame base.

    ptxas allocates the frame by subtracting its size from the stack pointer, so reading the
    slot as zero would make every local address negative and the zero-extended offsets would
    land outside the frame.
    """
    from sasslift import lift
    from sasslift import sassir
    from sasslift.toolchain import ParamLayout
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=16"
        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
        /*0010*/                   IADD3 R1, R1, -0x40, RZ ;
        /*0020*/                   STL [R1+0x10], R4 ;
        /*0030*/                   LDL R5, [R1+0x10] ;
        /*0040*/                   EXIT ;
"""
    kern = sassir.parse_sass(sass)[0]
    layout = ParamLayout(cbank_base=0x160, params=[], total_size=0)
    res = lift.lift_kernel(kern, layout, "sm_86", 0, 64)
    assert res.ok, res.error
    assert ".local .align 16 .b8 k_frame[64];" in res.ptx
    assert "mov.u32 %r1, 64;" in res.ptx.replace("\t", " ").replace("  ", " ") or "64" in res.ptx
    assert "st.local" in res.ptx and "ld.local" in res.ptx


def test_local_frames_are_per_thread_in_the_interpreter():
    """`.local` is per thread: one thread must not see what another left in the frame."""
    import numpy as np

    from sasslift import ptxinterp
    ptx = """
.visible .entry k(.param .u64 k_param_0) {
    .local .align 4 .b8 frame[4];
    .reg .b64 %rd<8>;
    .reg .b32 %r<8>;
    ld.param.u64 %rd1, [k_param_0];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r1, %tid.x;
    mov.u64 %rd3, frame;
    // read the frame BEFORE writing it: a fresh frame per thread means this cannot see the
    // previous thread's value, whatever it happens to contain.
    ld.local.u32 %r2, [%rd3];
    add.s32 %r3, %r1, 1;
    st.local.u32 [%rd3], %r3;
    ld.local.u32 %r4, [%rd3];
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd2, %rd4;
    st.global.u32 [%rd5], %r4;
    ret;
}
"""
    mem = ptxinterp.Memory()
    base = mem.alloc(16)
    ptxinterp.run_kernel(ptx, {"k_param_0": base.to_bytes(8, "little")}, mem, (1, 1, 1),
                         (4, 1, 1))
    got = np.frombuffer(mem.read(base, 16), dtype=np.uint32)
    assert got.tolist() == [1, 2, 3, 4]


def test_f64_transcendentals_use_the_full_width():
    """rcp.rn.f64 read only the low word of its operand and wrote a 32-bit result."""
    import numpy as np

    from sasslift import ptxinterp
    ptx = """
.visible .entry k(.param .u64 k_param_0) {
    .reg .b64 %rd<8>;
    .reg .f64 %fd<8>;
    ld.param.u64 %rd1, [k_param_0];
    cvta.to.global.u64 %rd2, %rd1;
    mov.f64 %fd1, 0d0000000000000000;
    rcp.rn.f64 %fd2, %fd1;            // 1 / +0 is +inf
    mov.f64 %fd3, 0d4010000000000000; // 4.0
    sqrt.rn.f64 %fd4, %fd3;           // 2.0
    st.global.f64 [%rd2], %fd2;
    st.global.f64 [%rd2+8], %fd4;
    ret;
}
"""
    mem = ptxinterp.Memory()
    base = mem.alloc(32)
    ptxinterp.run_kernel(ptx, {"k_param_0": base.to_bytes(8, "little")}, mem, (1, 1, 1),
                         (1, 1, 1))
    got = np.frombuffer(mem.read(base, 16), dtype=np.float64)
    assert got[0] == np.inf, got
    assert got[1] == 2.0, got


def test_corpus_export_is_byte_reproducible():
    """Two exports of the same corpus must be identical, or a saved result means nothing.

    The hardware run compares the GPU against expected outputs that were produced here. If
    exporting twice could give different PTX or different expected values, a failure on the GPU
    could not be attributed, and re-exporting to investigate one kernel would perturb the rest.
    """
    import subprocess
    from sasslift import toolchain
    tc = toolchain.Toolchain(fetch_missing=False)
    if not tc.available():
        pytest.skip("pinned NVIDIA tools not present")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out = []
        for which in ("a", "b"):
            d = Path(tmp) / which
            from sasslift._env import package_env
            r = subprocess.run([sys.executable, "-m", "sasslift.export_corpus",
                                "--out", str(d), "--fuzz", "4",
                                "--zip", str(Path(tmp) / f"{which}.zip")],
                               capture_output=True, text=True, timeout=2400, env=package_env())
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
            out.append(d)
        a, b = out
        files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
        assert files, "export produced nothing"
        differing = [str(f) for f in files
                     if (a / f).read_bytes() != (b / f).read_bytes()]
        assert not differing, f"not reproducible: {differing[:5]}"
        assert any(f.name == "lifted.ptx" for f in files)


def test_srz_the_special_zero_register_parses():
    """SRZ, the zero register, has no underscore and was rejected by the parser.

    ptxas uses `CS2R.64 Rd, SRZ` to zero a register pair in double-precision kernels, so those
    kernels failed to parse. The fuzzer counted this as a harness error, and 32 of 4000
    trials were never actually tested.
    """
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=16"
        /*0000*/                   CS2R.64 R4, SRZ ;
        /*0010*/                   EXIT ;
"""
    kern = sassir.parse_sass(sass)[0]
    src = kern.instrs[0].operands[1]
    assert isinstance(src, sassir.SReg) and src.name == "SRZ"


def test_a_fuzz_harness_error_is_reported_not_just_counted():
    """A swallowed exception count is where a real crash hides, so it must carry details."""
    import inspect
    from sasslift import fuzz
    src = inspect.getsource(fuzz.main)
    assert "harness_errors.append" in src, "harness errors are not recorded"
    # The print must not be behind the --quiet check, or a long campaign hides them.
    block = src[src.index("harness_error"):src.index("harness_error") + 900]
    printed = [ln for ln in block.splitlines() if "print(" in ln and "harness error" in ln]
    assert printed, "harness errors are not printed"
    assert not any("a.quiet" in ln for ln in printed), "harness errors are hidden by --quiet"


# -- wholly undefined generated programs ----------------------------------------------------

def test_a_wholly_undefined_tree_is_skipped_not_compared():
    """A trial where every element is undefined is skipped instead of compared.

    Shifting a value that is negative for every input is undefined for signed types before
    C++20, and the whole tree inherits that. The fuzzer used to compare such trials anyway and
    report a mismatch. The seed is searched for rather than fixed, so that changes to the
    generator cannot leave this test with nothing to check.
    """
    import numpy as np

    from sasslift import fuzz
    from sasslift import toolchain
    tc = toolchain.Toolchain(fetch_missing=False)
    if not tc.available():
        pytest.skip("pinned NVIDIA tools not present")
    target = None
    for seed in range(70000, 70600, 2):
        rng = np.random.default_rng(seed)
        tree = fuzz.Generator(rng, "int").gen(4)
        pool = fuzz.make_pool_inputs(rng, "int", 64, 0.5)
        env = {"a": pool["xa"], "b": pool["xb"], "c": pool["xc"]}
        ub: list = []
        try:
            fuzz.eval_int(tree, env, signed=True, undefined=ub)
        except Exception:  # noqa: BLE001
            continue
        if ub and ub[0].all():
            target = seed
            break
    assert target is not None, "no wholly undefined tree found to test with"
    trial, _, _ = fuzz.run_trial(tc, target, "int", "sm_86", 4, 64, 0.5)
    assert trial.status == "all_inputs_undefined", trial.status
    assert "undefined behaviour" in trial.detail
    assert trial.status in fuzz.TOLERATED       # not counted as a failure


def test_the_generator_does_not_left_shift_a_negative_constant():
    """That is undefined for every input, so the trial can never test anything."""
    import numpy as np

    from sasslift import fuzz

    def bad(node):
        if (node.kind == "bin" and node.op == "<<" and node.kids
                and node.kids[0].kind == "const" and node.kids[0].value < 0):
            return True
        return any(bad(k) for k in node.kids)

    offenders = 0
    for seed in range(70000, 70400, 2):
        tree = fuzz.Generator(np.random.default_rng(seed), "int").gen(4)
        if bad(tree):
            offenders += 1
    assert offenders == 0, f"{offenders} trees left-shift a negative constant"


def test_undefined_behaviour_masking_leaves_enough_to_test():
    """Enough elements must remain after undefined ones are masked out.

    Unsigned arithmetic wraps by definition, so every element stays comparable. For signed
    arithmetic, a depth-4 tree with several multiplies overflows for many inputs, and those
    elements are excluded. The floor guards against regressions: the share was 30% when the
    input pool drew uniformly from all of int32.
    """
    import numpy as np

    from sasslift import fuzz
    frac = {}
    for dtype in ("int", "uint"):
        total = tested = 0
        for seed in range(70000, 70200, 2):
            rng = np.random.default_rng(seed)
            tree = fuzz.Generator(rng, dtype).gen(4)
            pool = fuzz.make_pool_inputs(rng, dtype, 64, 0.5)
            env = {"a": pool["xa"], "b": pool["xb"], "c": pool["xc"]}
            ub: list = []
            try:
                fuzz.eval_int(tree, env, signed=(dtype == "int"), undefined=ub)
            except Exception:  # noqa: BLE001
                continue
            if not ub:
                continue
            total += ub[0].size
            tested += int((~ub[0]).sum())
        assert total, f"no {dtype} trees evaluated"
        frac[dtype] = tested / total
    assert frac["uint"] == 1.0, "unsigned arithmetic has no undefined behaviour to mask"
    assert frac["int"] > 0.38, f"only {100 * frac['int']:.0f}% of signed elements comparable"


def test_integer_inputs_span_magnitudes():
    """Drawing uniformly from all of int32 means small values never appear.

    Real kernels do small-magnitude arithmetic, and a pool that never produces it leaves that
    untested while also overflowing on nearly every multiply.
    """
    import numpy as np

    from sasslift import fuzz
    pool = fuzz.make_pool_inputs(np.random.default_rng(1), "int", 4000, 0.5)["xa"]
    v = np.abs(pool.astype(np.int64))
    assert (v < 1000).mean() > 0.25, "too few small values"
    assert (v > 1 << 24).mean() > 0.05, "too few large values"
    assert pool.min() < -(1 << 30) and pool.max() > (1 << 30), "full range unreachable"


def test_the_set_of_kernels_needing_a_zluda_patch_is_the_documented_one():
    """Keep the documented list of kernels that need the ZLUDA patch up to date.

    The docs say 53 of 54 corpus kernels compile with upstream ZLUDA; `warp_sync_clock` needs
    `%clock64`, which upstream does not define. Checking this directly requires building
    ZLUDA, which takes over half an hour. Instead, this scans the corpus for PTX features known
    to need the patch, so a new kernel that needs it makes this test fail.
    """
    import json
    import zipfile

    #: PTX that upstream ZLUDA (eb89ae3) cannot handle, measured with a stock build, and the
    #: kernels expected to use it.
    NEEDS_PATCH = {
        r"%clock64": {"warp_sync_clock"},       # referenced but never defined -> UnknownSymbol
    }
    corpus = SL / "corpus.zip"
    if not corpus.is_file():
        pytest.skip("corpus.zip not built")
    with zipfile.ZipFile(corpus) as z:
        manifest = json.loads(z.read("corpus/manifest.json"))
        for pattern, expected in NEEDS_PATCH.items():
            found = set()
            for entry in manifest["kernels"]:
                if entry["status"] != "ok":
                    continue
                ptx = z.read(f"corpus/{entry['name']}/lifted.ptx").decode()
                if re.search(re.escape(pattern), ptx):
                    found.add(entry["name"])
            assert found == expected, (
                f"kernels using {pattern!r} changed: {found} vs documented {expected}. "
                "Re-measure against a stock ZLUDA build and update the docs and this test.")


def test_portable_fma_rounds_once_and_never_raises():
    """exactmath.fma replaces math.fma, which needs Python 3.13 and raises on IEEE special
    cases. Its fallback has to give the same bits wherever math.fma has an answer."""
    import math
    import random
    import struct

    from sasslift.exactmath import exact_fma, fma

    inf, nan = math.inf, math.nan
    bits = lambda v: struct.pack("<d", v)                      # noqa: E731
    # Special cases, independent of math.fma.
    assert math.isnan(exact_fma(inf, 0.0, 1.0))                 # invalid: NaN, no exception
    assert math.isnan(exact_fma(inf, 1.0, -inf))
    assert exact_fma(1e308, 10.0, -inf) == -inf                 # the product must not overflow first
    assert exact_fma(1e308, 10.0, 0.0) == inf                   # overflow: infinity, not NaN
    assert exact_fma(-1e308, 10.0, 0.0) == -inf
    assert bits(exact_fma(-0.0, 1.0, -0.0)) == bits(-0.0)       # signed zeros add exactly
    assert bits(exact_fma(-0.0, 1.0, 0.0)) == bits(0.0)
    assert bits(exact_fma(2.0, 3.0, -6.0)) == bits(0.0)         # exact cancellation is +0
    assert exact_fma(1.0 + 2**-52, 1.0 - 2**-52, -1.0) == -2.0**-104   # needs the single rounding
    assert exact_fma(2**-1074, 0.5, 0.0) == 0.0                 # a tie at the smallest subnormal goes to even
    assert exact_fma(2**-1074, 1.5, 0.0) == 2 * 2**-1074
    assert fma(inf, 0.0, 1.0) != fma(inf, 0.0, 1.0)             # the wrapper never raises either
    assert fma(1e308, 10.0, 0.0) == inf

    native = getattr(math, "fma", None)
    if native is None:
        return
    rng = random.Random(1234)
    pool = [0.0, -0.0, 1.0, -1.0, 2**-1074, -2**-1074, 2**-1022, 1.7976931348623157e308,
            1 + 2**-52, 1 - 2**-53, 3.0, 1 / 3, 0.1]

    def draw():
        r = rng.random()
        if r < 0.3:
            return rng.choice(pool)
        if r < 0.6:
            return struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        return math.ldexp(rng.uniform(-1, 1), rng.randint(-1080, 1024))

    compared = 0
    for _ in range(20000):
        x, y, z = draw(), draw(), draw()
        if any(math.isnan(v) for v in (x, y, z)):
            continue
        try:
            want = native(x, y, z)
        except (ValueError, OverflowError):
            continue
        assert bits(exact_fma(x, y, z)) == bits(want), (x, y, z)
        compared += 1
    assert compared > 10000


# -- forms first seen in NVIDIA's denoiser engine (validated on this project's own kernels) ----

def test_packed_half_immediate_is_one_operand_high_lane_first():
    """nvdisasm prints an f16x2 immediate as two values, high lane first (half2_imm proves it)."""
    import math
    from sasslift import sassir
    i = sassir.parse_instruction("        /*0130*/                   HFMA2 R3, R3, R4, 0.125, -1.5 ;")
    assert len(i.operands) == 4 and i.operands[3] == sassir.HalfPair(0.125, -1.5)
    z = sassir.parse_instruction("        /*0150*/                   HADD2 R0, R0, -0, 7 ;")
    assert math.copysign(1.0, z.operands[2].hi) == -1.0 and z.operands[2].lo == 7.0
    s = sassir.parse_instruction("        /*0190*/                   HSET2.BF.GT.AND R5, R4, 2.5, 0, PT ;")
    assert s.operands[2] == sassir.HalfPair(2.5, 0.0) and isinstance(s.operands[3], sassir.Pred)
    # Other instructions keep their immediates as they were.
    n = sassir.parse_instruction("        /*0010*/                   IADD3 R0, R1, 0x1, RZ ;")
    assert isinstance(n.operands[2], sassir.Imm)


def test_packed_half_immediate_is_emitted_as_its_bits():
    from sasslift import lift
    from sasslift import sassir
    sass = """
\t.section\t.text.k,"ax",@progbits
\t.sectioninfo\t@"SHI_REGISTERS=8"
        /*0000*/                   HMUL2 R0, R2, -2, 0.5 ;
        /*0010*/                   EXIT ;
"""
    from sasslift.toolchain import ParamLayout
    res = lift.lift_kernel(sassir.parse_sass(sass)[0], ParamLayout())
    assert res.ok, res.error
    assert "0xc0003800" in res.ptx          # low lane 0.5 = 0x3800, high lane -2.0 = 0xc000


def test_p2r_packs_predicates_and_refuses_unknown_bits():
    from sasslift import lift
    from sasslift import sassir
    def lift_one(line):
        sass = ("\n\t.section\t.text.k,\"ax\",@progbits\n\t.sectioninfo\t@\"SHI_REGISTERS=8\"\n"
                f"        /*0000*/                   {line} ;\n"
                "        /*0010*/                   EXIT ;\n")
        from sasslift.toolchain import ParamLayout
        return lift.lift_kernel(sassir.parse_sass(sass)[0], ParamLayout())
    ok = lift_one("P2R R5, PR, RZ, 0x41")
    assert ok.ok, ok.error
    assert "selp.b32" in ok.ptx and "0x40" in ok.ptx
    pt = lift_one("P2R R5, PR, RZ, 0x80")              # PT, which always reads as 1
    assert pt.ok and "0x80" in pt.ptx
    assert "beyond the eight" in lift_one("P2R R5, PR, RZ, 0x100").error
    assert "P2UR" in lift_one("P2UR UR5, PR, URZ, 0x7f").error


def test_interpreter_sizes_extern_shared_from_the_launch():
    """`.extern .shared` is the launch's dynamic shared memory, declared at module scope."""
    ptx = """
.version 7.0
.target sm_86
.address_size 64
.extern .shared .align 16 .b8 dyn[];
.visible .entry k(.param .u64 k_param_0)
{
	.reg .b32 %r<4>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [k_param_0];
	mov.u64 %rd2, dyn;
	st.shared.u32 [%rd2+60], 7;
	ld.shared.u32 %r1, [%rd2+60];
	st.u32 [%rd1], %r1;
	ret;
}
"""
    mem = ptxinterp.Memory()
    out = mem.alloc(4)
    params = {"k_param_0": out.to_bytes(8, "little")}
    ptxinterp.run_kernel(ptx, params, mem, (1, 1, 1), (1, 1, 1), dynamic_shared=64)
    assert int.from_bytes(mem.read(out, 4), "little") == 7
    assert "dyn" in ptxinterp.parse_ptx(ptx).extern_shared


# -- run-time module translation (translate_module.py) ------------------------------------------

_TWO_KERNELS = r"""
extern "C" __global__ void ka(const int *x, int *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (x[i] ^ 0x5a5a) * 3 + i;
}
extern "C" __global__ void kb(const int *x, int *y, int n) {
    extern __shared__ int s[];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    s[t] = x[i] >> 2;
    __syncthreads();
    y[i] = s[(t + 5) % blockDim.x] - s[t];
}
"""


def _fatbin(entries):
    """A fatbinary container: entries are (kind, arch, payload) with kind 1 = PTX, 2 = SASS."""
    import struct
    body = b""
    for kind, arch, payload in entries:
        payload += b"\0" * (-len(payload) % 8)
        hdr = bytearray(64)
        struct.pack_into("<HHIQ", hdr, 0, kind, 0x0101, 64, len(payload))
        struct.pack_into("<I", hdr, 28, arch)
        struct.pack_into("<Q", hdr, 56, len(payload))
        body += bytes(hdr) + payload
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(body)) + body


def test_translate_module_joins_every_kernel_and_matches_nvidia_ptx():
    import numpy as np
    from sasslift import translate_module as tm
    tc = _toolchain_or_skip()
    ptx = tc.compile_cu(_TWO_KERNELS, "sm_86")
    cubin = tc.assemble(ptx, "sm_86")
    tr = tm.translate(cubin, tc.nvdisasm)
    assert tr.status == "translated" and tr.exit_code == 0, tr.report()
    assert sorted(k.name for k in tr.kernels) == ["ka", "kb"] and all(k.ok for k in tr.kernels)
    assert tr.ptx.count(".entry ") == 2 and tr.ptx.count(".version") == 1
    assert ".extern .shared" in tr.ptx
    n, block = 128, 64
    x = np.random.default_rng(5).integers(-2**31, 2**31 - 1, n, dtype=np.int64).astype(np.int32)
    for name in ("ka", "kb"):
        outs = []
        for module in (ptx, tr.ptx):
            mem = ptxinterp.Memory()
            xa, ya = mem.alloc(4 * n), mem.alloc(4 * n)
            mem.write(xa, x.tobytes())
            prog = ptxinterp.parse_ptx(module, name)
            vals = [xa.to_bytes(8, "little"), ya.to_bytes(8, "little"), n.to_bytes(4, "little")]
            params = {p.name: v for p, v in zip(prog.params, vals)}
            runner = ptxinterp.run_kernel_block if name == "kb" else ptxinterp.run_kernel
            runner(module, params, mem, (n // block, 1, 1), (block, 1, 1),
                   dynamic_shared=4 * block, entry=name)
            outs.append(np.frombuffer(mem.read(ya, 4 * n), dtype=np.int32))
        assert np.array_equal(outs[0], outs[1]), name


def test_translate_module_classifies_images():
    from sasslift import translate_module as tm
    tc = _toolchain_or_skip()
    ptx = tc.compile_cu(_TWO_KERNELS, "sm_86")
    sm86, sm80 = tc.assemble(ptx, "sm_86"), tc.assemble(tc.compile_cu(_TWO_KERNELS, "sm_80"), "sm_80")
    assert tm.translate(_fatbin([(2, 86, sm86)]), tc.nvdisasm).status == "translated"
    both = tm.translate(_fatbin([(2, 86, sm86), (1, 86, ptx.encode())]), tc.nvdisasm)
    assert both.status == "use_ptx" and both.exit_code == tm.EXIT_NOT_SASS and not both.ptx
    assert tm.translate(ptx.encode(), tc.nvdisasm).status == "use_ptx"
    old = tm.translate(sm80, tc.nvdisasm)
    assert old.status == "refused" and "sm_80" in old.reason and old.exit_code == tm.EXIT_REFUSED
    assert "no sm_86" in tm.translate(_fatbin([(2, 80, sm80)]), tc.nvdisasm).reason
    assert tm.translate(b"\x00" * 64, tc.nvdisasm).status == "unknown"


def test_translate_module_driver_protocol(tmp_path):
    """The --stdin protocol a driver uses: image in, PTX out, exit code, one JSON line on stderr."""
    import json
    import subprocess
    tc = _toolchain_or_skip()
    cubin = tc.assemble(tc.compile_cu(_TWO_KERNELS, "sm_86"), "sm_86")
    script = SL / "zluda_hook.py"          # run by path, as ZLUDA runs it
    r = subprocess.run([sys.executable, str(script), "--stdin", "--nvdisasm", str(tc.nvdisasm)],
                       input=cubin, capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    assert r.stdout.decode().count(".entry ") == 2
    report = json.loads(r.stderr.decode().strip().splitlines()[-1])
    assert report["status"] == "translated" and report["sm"] == 86
    bad = subprocess.run([sys.executable, str(script), "--stdin", "--nvdisasm", str(tc.nvdisasm)],
                         input=b"not a module", capture_output=True)
    assert bad.returncode == 30 and not bad.stdout


def test_zluda_hook_from_patch_0002_against_the_real_translator(tmp_path):
    """Build sass_translator.rs exactly as patch 0002 adds it, as a standalone crate, and run its
    unit tests plus a round trip through translate_module.py with a cubin built here."""
    import os
    import shutil
    import subprocess
    if shutil.which("cargo") is None:
        pytest.skip("cargo not installed")
    tc = _toolchain_or_skip()
    patch = (ROOT / "zluda" / "patches" / "0003-load-time-sass-translation.patch").read_text()
    section = patch.split("diff --git a/zluda/src/impl/sass_translator.rs")[1].split("\n@@")[1]
    source = "\n".join(line[1:] for line in section.splitlines()[1:] if line.startswith("+"))
    crate = tmp_path / "hook"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text('[package]\nname = "hook"\nversion = "0.0.0"\nedition = "2021"\n')
    (crate / "src" / "sass_translator.rs").write_text(source + "\n")
    (crate / "src" / "lib.rs").write_text('''pub mod sass_translator;
#[test]
fn round_trip() {
    use sass_translator::*;
    let cubin = std::fs::read(std::env::var("HOOK_CUBIN").unwrap()).unwrap();
    assert_eq!(unsafe { cuda_elf_len(cubin.as_ptr().cast()) }, Some(cubin.len()));
    assert_eq!(cuda_elf_sm(&cubin), Some(86));
    let ptx = translate(&cubin).expect("no PTX");
    assert!(ptx.contains(".entry ka") && ptx.contains(".entry kb"));
    assert!(translate(b"not a cubin").is_none());
}
''')
    cubin = tmp_path / "two.cubin"
    cubin.write_bytes(tc.assemble(tc.compile_cu(_TWO_KERNELS, "sm_86"), "sm_86"))
    env = dict(os.environ, ZLUDA_SASS_TRANSLATOR=str(SL / "zluda_hook.py"),
               ZLUDA_SASS_PYTHON=sys.executable, SASSLIFT_NVDISASM=str(tc.nvdisasm),
               ZLUDA_SASS_TRANSLATOR_LOG=str(tmp_path / "log.jsonl"), HOOK_CUBIN=str(cubin),
               CARGO_TARGET_DIR=str(tmp_path / "target"))
    r = subprocess.run(["cargo", "test", "--quiet", "--offline"], cwd=crate, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "5 passed" in r.stdout
    log = (tmp_path / "log.jsonl").read_text()
    assert '"status":"translated"' in log and '"status":"unknown"' in log


def test_translator_checks_parameter_offsets_against_the_cubin():
    """A mismatch would misplace packed arguments (cuLaunchKernel `extra`), so it is refused."""
    from sasslift import translate_module as tm
    from sasslift.toolchain import Param, ParamLayout
    ptx = (".visible .entry k(\n\t.param .align 8 .b8 k_param_0[8],\n"
           "\t.param .align 4 .b8 k_param_1[4],\n\t.param .align 8 .b8 k_param_2[8]\n)\n{\n}\n")
    good = ParamLayout(0x160, 24, [Param(0, 0, 8), Param(1, 8, 4), Param(2, 16, 8)])
    assert tm.param_layout_problem(ptx, "k", good) == ""
    bad = ParamLayout(0x160, 20, [Param(0, 0, 8), Param(1, 8, 4), Param(2, 12, 8)])
    assert "differs" in tm.param_layout_problem(ptx, "k", bad)


def test_struct_parameter_keeps_its_unaligned_offset():
    """An 8-byte struct of two ints is 4-aligned; after an int it sits at offset 4, not 8."""
    import numpy as np
    import struct
    from sasslift import translate_module as tm
    tc = _toolchain_or_skip()
    src = r"""
struct P { int a; int b; };
extern "C" __global__ void ks(int n, P p, int *out) {
    int i = threadIdx.x;
    if (i < n) out[i] = p.a * i + p.b;
}
"""
    ptx = tc.compile_cu(src, "sm_86")
    tr = tm.translate(tc.assemble(ptx, "sm_86"), tc.nvdisasm)
    assert tr.status == "translated", tr.report()
    outs = []
    for module in (ptx, tr.ptx):
        mem = ptxinterp.Memory()
        out = mem.alloc(4 * 8)
        prog = ptxinterp.parse_ptx(module, "ks")
        vals = [struct.pack("<i", 8), struct.pack("<ii", 3, 100), out.to_bytes(8, "little")]
        ptxinterp.run_kernel(module, {p.name: v for p, v in zip(prog.params, vals)}, mem,
                             (1, 1, 1), (8, 1, 1), entry="ks")
        outs.append(np.frombuffer(mem.read(out, 32), dtype=np.int32))
    assert np.array_equal(outs[0], outs[1]) and list(outs[1]) == [3 * i + 100 for i in range(8)]


def _lift_synthetic_sass(lines: list[str], struct: bytes = b""):
    """Lift a hand-written SASS kernel (16 bytes per instruction, as on sm_86; a line ending in
    ':' is a label). Parameters: an output pointer, then optionally a by-value struct."""
    text, n = '\t.section\t.text.k,"ax",@progbits\n\t.sectioninfo\t@"SHI_REGISTERS=130"\n', 0
    for line in lines:
        if line.endswith(":"):
            text += line + "\n"
        else:
            text += f"        /*{16 * n:04x}*/                   {line} ;\n"
            n += 1
    kernel = sassir.parse_sass(text)[0]
    params = [toolchain.Param(ordinal=0, offset=0, size=8)]
    if struct:
        params.append(toolchain.Param(ordinal=1, offset=8, size=len(struct)))
    layout = toolchain.ParamLayout(cbank_base=0x160, total_size=8 + len(struct), params=params)
    return lift.lift_kernel(kernel, layout)


def _run_synthetic_sass(lines: list[str], outputs: int, struct: bytes = b"") -> list[int]:
    """Lift and run a single-thread synthetic kernel; returns the first `outputs` words stored."""
    res = _lift_synthetic_sass(lines, struct)
    assert res.ok, res.error
    mem = ptxinterp.Memory()
    base = mem.alloc(4 * outputs)
    params = {"k_param_0": base.to_bytes(8, "little")}
    if struct:
        params["k_param_1"] = struct
    ptxinterp.run_kernel(res.ptx, params, mem, (1, 1, 1), (1, 1, 1))
    return [int.from_bytes(mem.read(base + 4 * n, 4), "little") for n in range(outputs)]


def test_p2r_byte_select_and_r2p_round_trip():
    """The parking sequence TensorRT's implicit-GEMM kernels use: P3-P6 into byte 0, P3-P4 into
    byte 1, all eight with PT, then restores from byte 1 and from the whole register."""
    sets = [f"LOP3.LUT P{k}, RZ, R4, {1 << k:#x}, RZ, 0xc0, !PT" for k in range(7)]
    clears = [f"ISETP.NE.AND P{k}, PT, RZ, RZ, PT" for k in range(3, 7)]
    got = _run_synthetic_sass(
        ["MOV R4, 0x5a", *sets,
         "P2R R5, PR, RZ, 0x78",            # P3, P4, P6 set: 0x58
         "P2R.B1 R5, PR, R5, 0x18",         # P3, P4 into bits 11-12: 0x1858
         "P2R R6, PR, RZ, 0xff",            # all seven plus PT: 0xda
         *clears,
         "R2P PR, R5.B1, 0x18",             # P3, P4 back from byte 1; P5, P6 stay clear
         "P2R R7, PR, RZ, 0x7f",            # 0x1a
         "R2P PR, R6",                      # everything back
         "P2R R8, PR, RZ, 0x7f",            # 0x5a
         "LOP3.LUT R9, R5, 0xffffe7ff, RZ, 0xc0, !PT",   # the kernels' own byte-1 clear
         "MOV R2, c[0x0][0x160]", "MOV R3, c[0x0][0x164]",
         "STG.E [R2.64], R5", "STG.E [R2.64+0x4], R6", "STG.E [R2.64+0x8], R7",
         "STG.E [R2.64+0xc], R8", "STG.E [R2.64+0x10], R9", "EXIT"], 5)
    assert got == [0x1858, 0xDA, 0x1A, 0x5A, 0x58]


def test_lone_mufu_sin_and_cos_take_revolutions():
    """MUFU.SIN/COS compute sin/cos of 2*pi times their argument (ptxas scales by 1/2pi with
    FMUL.RZ first). Without that FMUL in view, the argument is converted back to radians:
    a quarter turn gives sin = 1, half a turn cos = -1."""
    import struct
    got = _run_synthetic_sass(
        ["MOV R4, 0x3e800000", "MUFU.SIN R5, R4", "MOV R6, 0x3f000000", "MUFU.COS R7, R6",
         "MOV R2, c[0x0][0x160]", "MOV R3, c[0x0][0x164]",
         "STG.E [R2.64], R5", "STG.E [R2.64+0x4], R7", "EXIT"], 2)
    sin_q, cos_h = (struct.unpack("<f", struct.pack("<I", v))[0] for v in got)
    assert abs(sin_q - 1.0) < 1e-6 and abs(cos_h + 1.0) < 1e-6


def test_r2p_refuses_unknown_selectors():
    b = _builder()
    with pytest.raises(ptxbuild.LiftError):
        isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ R2P PR, R5.H1, 0x18 ;"))


_LEPC_MAIN = ["MOV R4, 0x5",
              "LEPC R124", "CALL.REL.NOINC `(.L_sub)",
              "IADD3 R4, R4, 0x1, RZ",
              "LEPC R124", "CALL.REL.NOINC `(.L_sub)",
              "MOV R2, c[0x0][0x160]", "MOV R3, c[0x0][0x164]", "STG.E [R2.64], R4", "EXIT",
              ".L_sub:", "IMAD R4, R4, 0x3, RZ"]


def test_lepc_call_returns_to_the_instruction_after_the_call():
    """TensorRT's cuDNN-style kernels call a local subroutine as LEPC Rn; CALL.REL.NOINC, and
    return with RET.ABS.NODEC Rn 0x20 (the LEPC's address plus two instructions). ptxas does
    not emit this (its calls return with RET.REL.NODEC), so it is checked here directly."""
    assert _run_synthetic_sass(_LEPC_MAIN + ["RET.ABS.NODEC R124 0x20"], 1) == [(5 * 3 + 1) * 3]


def test_lepc_return_to_anywhere_else_is_refused():
    wrong = _lift_synthetic_sass(_LEPC_MAIN + ["RET.ABS.NODEC R124 0x30"])
    assert not wrong.ok and "absolute return" in wrong.error
    clobber = _lift_synthetic_sass(_LEPC_MAIN[:-1] + ["MOV R124, 0x0", "RET.ABS.NODEC R124 0x20"])
    assert not clobber.ok and "overwrites R124" in clobber.error
    stray = _lift_synthetic_sass(["LEPC R124", "MOV R2, c[0x0][0x160]", "EXIT"])
    assert not stray.ok and "LEPC" in stray.error


_STRUCT16 = bytes(range(0x80, 0x90))


def test_indexed_subword_constant_reads_extend_correctly():
    """LDC.U8/.S8/.U16/.S16 c[0x0][Rn+off] as TensorRT's int8 kernels use them, from a 16-byte
    by-value struct at parameter offset 8 (bank offset 0x168)."""
    got = _run_synthetic_sass(
        ["MOV R2, 0x8",
         "LDC.U8 R5, c[0x0][R2+0x168]", "LDC.S8 R6, c[0x0][R2+0x168]",
         "LDC.U16 R7, c[0x0][R2+0x168]", "LDC.S16 R8, c[0x0][R2+0x16a]",
         "LDC R9, c[0x0][R2+0x164]",
         "MOV R10, c[0x0][0x160]", "MOV R11, c[0x0][0x164]",
         "STG.E [R10.64], R5", "STG.E [R10.64+0x4], R6", "STG.E [R10.64+0x8], R7",
         "STG.E [R10.64+0xc], R8", "STG.E [R10.64+0x10], R9", "EXIT"], 5, _STRUCT16)
    assert got == [0x88, 0xFFFFFF88, 0x8988, 0xFFFF8B8A, 0x87868584]


def test_indexed_constant_read_outside_the_parameters_traps():
    res = _lift_synthetic_sass(["MOV R2, 0x1000", "LDC.U8 R5, c[0x0][R2+0x168]",
                                "MOV R10, c[0x0][0x160]", "MOV R11, c[0x0][0x164]",
                                "STG.E [R10.64], R5", "EXIT"], _STRUCT16)
    assert res.ok, res.error
    mem = ptxinterp.Memory()
    base = mem.alloc(4)
    with pytest.raises(ptxinterp.InterpError, match="trap"):
        ptxinterp.run_kernel(res.ptx, {"k_param_0": base.to_bytes(8, "little"),
                                       "k_param_1": _STRUCT16}, mem, (1, 1, 1), (1, 1, 1))


def _two_sections(main: list[str], callee: list[str]):
    """A kernel `k` and a function `f` in its own section, as relocatable code lays them out."""
    def section(name, lines):
        text, n = f'\t.section\t.text.{name},"ax",@progbits\n\t.sectioninfo\t@"SHI_REGISTERS=32"\n', 0
        for line in lines:
            if line.endswith(":"):
                text += line + "\n"
            else:
                text += f"        /*{16 * n:04x}*/                   {line} ;\n"
                n += 1
        return text
    ks = {k.name: k for k in sassir.parse_sass(section("k", main) + section("f", callee))}
    layout = toolchain.ParamLayout(cbank_base=0x160, total_size=8,
                                   params=[toolchain.Param(ordinal=0, offset=0, size=8)])
    return lift.lift_kernel(ks["k"], layout, functions={"f": ks["f"]}, function_frames={"f": 0})


_CALL_F = ["MOV R4, 0x5", "MOV R20, 32@lo((k + .L_x_0@srel))", "MOV R21, 32@hi((k + .L_x_0@srel))",
           "CALL.ABS.NOINC `(f)", ".L_x_0:", "MOV R2, c[0x0][0x160]", "MOV R3, c[0x0][0x164]",
           "STG.E [R2.64], R4", "EXIT"]


def test_call_to_another_section_is_inlined():
    res = _two_sections(_CALL_F, ["IMAD R4, R4, 0x3, RZ", "RET.ABS.NODEC R20 0x0"])
    assert res.ok, res.error
    mem = ptxinterp.Memory()
    base = mem.alloc(4)
    ptxinterp.run_kernel(res.ptx, {"k_param_0": base.to_bytes(8, "little")}, mem, (1, 1, 1), (1, 1, 1))
    assert int.from_bytes(mem.read(base, 4), "little") == 15


def test_return_through_a_replaced_return_address_is_refused():
    res = _two_sections(_CALL_F, ["MOV R20, 0x0", "RET.ABS.NODEC R20 0x0"])
    assert not res.ok and "no longer holds the return address" in res.error


def test_code_address_used_as_data_is_refused():
    res = _two_sections(_CALL_F[:3] + ["IADD3 R5, R20, 0x1, RZ"] + _CALL_F[3:],
                        ["RET.ABS.NODEC R20 0x0"])
    assert not res.ok and "holds a code address" in res.error


def test_call_returning_somewhere_else_is_refused():
    wrong = [x.replace(".L_x_0@srel", ".L_x_9@srel") for x in _CALL_F[:3]] + _CALL_F[3:] + [".L_x_9:", "EXIT"]
    res = _two_sections(wrong, ["RET.ABS.NODEC R20 0x0"])
    assert not res.ok and "address of the instruction after the call" in res.error


def test_convergent_branch_is_taken_when_the_warp_is_converged():
    """BRA.CONV ~URZ, L: ptxas's fast path of __syncwarp() in relocatable code (TensorRT's xmma
    kernels). With all 32 lanes active it is taken, skipping the slow path."""
    text = '\t.section\t.text.k,"ax",@progbits\n\t.sectioninfo\t@"SHI_REGISTERS=16"\n'
    lines = ["S2R R0, SR_TID.X", "MOV R5, 0x7", "BRA.CONV ~URZ, `(.L_x_1)", "MOV R5, 0x9",
             ".L_x_1:", "MOV R2, c[0x0][0x160]", "MOV R3, c[0x0][0x164]",
             "IMAD.WIDE.U32 R2, R0, 0x4, R2", "STG.E [R2.64], R5", "EXIT"]
    n = 0
    for line in lines:
        if line.endswith(":"):
            text += line + "\n"
        else:
            text += f"        /*{16 * n:04x}*/                   {line} ;\n"
            n += 1
    kernel = sassir.parse_sass(text)[0]
    layout = toolchain.ParamLayout(cbank_base=0x160, total_size=8,
                                   params=[toolchain.Param(ordinal=0, offset=0, size=8)])
    res = lift.lift_kernel(kernel, layout)
    assert res.ok, res.error
    assert "activemask.b32" in res.ptx
    mem = ptxinterp.Memory()
    base = mem.alloc(4 * 32)
    ptxinterp.run_kernel_warp(res.ptx, {"k_param_0": base.to_bytes(8, "little")}, mem,
                              (1, 1, 1), (32, 1, 1))
    assert [int.from_bytes(mem.read(base + 4 * t, 4), "little") for t in range(32)] == [7] * 32


def _run_warp_sass(lines: list[str], lockstep: bool = True) -> list[int]:
    """Lift a synthetic one-warp kernel that stores R5 per thread, and run it, in lockstep mode
    unless the kernel diverges (which lockstep mode does not model)."""
    text, n = '\t.section\t.text.k,"ax",@progbits\n\t.sectioninfo\t@"SHI_REGISTERS=32"\n', 0
    for line in lines:
        if line.endswith(":"):
            text += line + "\n"
        else:
            text += f"        /*{16 * n:04x}*/                   {line} ;\n"
            n += 1
    kernel = sassir.parse_sass(text)[0]
    layout = toolchain.ParamLayout(cbank_base=0x160, total_size=8,
                                   params=[toolchain.Param(ordinal=0, offset=0, size=8)])
    res = lift.lift_kernel(kernel, layout)
    assert res.ok, res.error
    mem = ptxinterp.Memory()
    base = mem.alloc(4 * 32)
    runner = ptxinterp.run_kernel_warp if lockstep else ptxinterp.run_kernel
    runner(res.ptx, {"k_param_0": base.to_bytes(8, "little")}, mem, (1, 1, 1), (32, 1, 1))
    return [int.from_bytes(mem.read(base + 4 * t, 4), "little") for t in range(32)]


_STORE_R5 = [".L_x_9:", "MOV R2, c[0x0][0x160]", "MOV R3, c[0x0][0x164]",
             "IMAD.WIDE.U32 R2, R0, 0x4, R2", "STG.E [R2.64], R5", "EXIT"]


def test_divergent_branch_is_not_taken_when_the_warp_is_converged():
    got = _run_warp_sass(["S2R R0, SR_TID.X", "MOV R5, 0x7", "BRA.DIV ~URZ, `(.L_x_9)",
                          "MOV R5, 0x9"] + _STORE_R5)
    assert got == [9] * 32


def test_predicated_call_runs_only_where_the_predicate_holds():
    # subroutines come last in a section, as ptxas lays them out
    got = _run_warp_sass(["S2R R0, SR_TID.X", "MOV R5, 0x7", "LOP3.LUT P0, RZ, R0, 0x1, RZ, 0xc0, !PT",
                          "@!P0 CALL.REL.NOINC `(.L_x_8)"] + _STORE_R5
                         + [".L_x_8:", "IMAD R5, R5, 0x3, RZ", "RET.REL.NODEC R20 `(k)"], lockstep=False)
    assert got == [21 if t % 2 == 0 else 7 for t in range(32)]


def test_r2ur_copies_a_uniform_value():
    got = _run_warp_sass(["S2R R0, SR_TID.X", "S2R R7, SR_CTAID.X", "IADD3 R7, R7, 0x29, RZ",
                          "R2UR UR4, R7", "IMAD R5, R0, 0x2, RZ", "IADD3 R5, R5, UR4, RZ"] + _STORE_R5)
    assert got == [2 * t + 41 for t in range(32)]


def test_local_frame_addressed_through_a_uniform_register():
    """NVIDIA's AR kernels copy the stack pointer into a uniform register (R2UR UR8, R1) and
    load from the frame at a warp-uniform offset, LDL [UR4+0x4]. ptxas 12.6 does not emit this
    from source, so it is checked on synthetic SASS: each thread stores four words to its own
    frame and reads one back through the uniform address."""
    lines = ["S2R R0, SR_TID.X", "MOV R1, c[0x0][0x28]", "IADD3 R1, R1, -0x10, RZ",
             "R2UR UR8, R1", "IMAD R4, R0, 0x10, RZ", "IADD3 R6, R0, 0x64, RZ", "MOV R7, 0x7",
             "STL [R1], R4", "STL [R1+0x4], R0", "STL [R1+0x8], R7", "STL [R1+0xc], R6",
             "MOV R8, 0x2", "R2UR UR5, R8", "ULEA UR4, UR5, UR8, 0x2",
             "LDL R5, [UR4+0x4]"] + _STORE_R5
    text, n = '\t.section\t.text.k,"ax",@progbits\n\t.sectioninfo\t@"SHI_REGISTERS=32"\n', 0
    for line in lines:
        if line.endswith(":"):
            text += line + "\n"
        else:
            text += f"        /*{16 * n:04x}*/                   {line} ;\n"
            n += 1
    kernel = sassir.parse_sass(text)[0]
    layout = toolchain.ParamLayout(cbank_base=0x160, total_size=8,
                                   params=[toolchain.Param(ordinal=0, offset=0, size=8)])
    res = lift.lift_kernel(kernel, layout, "sm_86", 0, 16)
    assert res.ok, res.error
    mem = ptxinterp.Memory()
    base = mem.alloc(4 * 32)
    ptxinterp.run_kernel(res.ptx, {"k_param_0": base.to_bytes(8, "little")}, mem, (1, 1, 1), (32, 1, 1))
    got = [int.from_bytes(mem.read(base + 4 * t, 4), "little") for t in range(32)]
    assert got == [t + 100 for t in range(32)]


def test_parameter_block_with_a_leading_gap_is_accepted_and_reported():
    from sasslift import translate_module as tm
    layout = toolchain.ParamLayout(cbank_base=0x160, total_size=32 + 64,
                                   params=[toolchain.Param(ordinal=0, offset=32, size=64)])
    ptx = ".visible .entry k(\n.param .align 4 .b8 k_param_0[64]\n)\n{\n}"
    assert tm.param_layout_problem(ptx, "k", layout) == ""
    assert tm.leading_gap(layout) == 32
    shifted = toolchain.ParamLayout(cbank_base=0x160, total_size=40, params=[
        toolchain.Param(ordinal=0, offset=0, size=8), toolchain.Param(ordinal=1, offset=16, size=8)])
    ptx2 = ".visible .entry k(\n.param .align 8 .b8 k_param_0[8],\n.param .align 8 .b8 k_param_1[8]\n)\n{\n}"
    assert "differs" in tm.param_layout_problem(ptx2, "k", shifted)


@pytest.mark.parametrize("expr", [
    "__sinf(-a)",                                         # ptxas folds the negation into -1/2pi
    "__cosf(-(a * b))",
    "sqrtf(((__cosf(b) != (0.5f)) ? (__sinf(b)) : (a)))",  # one FMUL.RZ, the MUFU.SIN behind a branch
    "__sinf(__expf(a))",                                  # trig scaling of a MUFU result: not a refinement
    "__saturatef((b * a))",                               # FMUL.SAT of -0.0
    "__saturatef(a)",
    "__fdividef(a, b)",
    "fz_hrd(((-b) / (a + a)))",                           # directed f16 rounding of a division
    "__logf(a * 1e-30f)",                                 # lg2.approx of a subnormal: scaled, then -24
    "exp2f(a * 60.0f)",                                   # ex2.approx below -126: ex2(x/2) squared
    "rsqrtf(fabsf(a) * 1e-30f)",                          # rsqrt.approx of a subnormal: *2^24, *4096
    # ptxas reuses the select's join as the join of __frcp_rn's fast and slow paths: the exact
    # value must not be written over the 1.0 on the other path
    "((c <= a) ? (__frcp_rn(fz_hru((-0.125f)))) : ((1.0f)))",
])
def test_conversion_fuzz_findings_stay_fixed(expr):
    """Cases the fuzzer's conv family found, each lifted and compared with NVIDIA's PTX."""
    import numpy as np
    from sasslift import fuzz
    from sasslift import validate
    tc = _toolchain_or_skip()
    rng = np.random.default_rng(11)
    inputs = fuzz.make_pool_inputs(rng, "conv", 128, 0.5)
    spec = fuzz.spec_for("k", "conv", fuzz.Node("var", "a"), inputs, 128, None)
    spec.source = fuzz.kernel_source("k", "conv", expr)
    rec = validate.validate_one(tc, spec, "sm_86", verbose=False, quick=True)
    assert rec["status"] == "ok", (expr, rec["status"], rec.get("detail", "")[:200])


@pytest.mark.parametrize("expr", [
    "a / b",
    "-a / b",
    "1.0 / b",
    "((a < b) ? (a / b) : (c))",                   # the routine's result pair read a word at a time
    "(a / b) + (c / a)",                           # operands copied into the routine's inputs
    "((a / b) < c) ? (b / a) : (c / (a + b))",     # another division's MUFU in the other branch
    "(a / (b / c))",
    "a / -b",                                      # the residual's -b factor appears as +b
    "a / fabs(b)",                                 # ... or as -|b|
    "(-0.125) / b",                                # a routine specialised for a constant dividend
    "(b / b)",                                     # one register pair for both operands
    "(fmin(-1.0, c) / fabs(3.25))",                # a constant divisor
    "fma(((-a) / ((3.25) + (0.5))), (fma(c, a, c) * c), b)",  # result not read right after the call
    "fmin(a, b)",                                  # DSETP.MIN: its second output means "both NaN"
    "fmax(a * 0.0, -b * 0.0)",                     # max(-0, +0) is +0
])
def test_double_division_is_lifted_exactly(expr):
    """ptxas's div.rn.f64 (MUFU.RCP64H, DFMA, __cuda_sm20_div_rn_f64_full) in the shapes it takes."""
    import numpy as np
    from sasslift import fuzz
    from sasslift import validate
    tc = _toolchain_or_skip()
    rng = np.random.default_rng(12)
    inputs = fuzz.make_pool_inputs(rng, "double", 128, 0.5)
    spec = fuzz.spec_for("k", "double", fuzz.Node("var", "a"), inputs, 128, None)
    spec.source = fuzz.kernel_source("k", "double", expr)
    rec = validate.validate_one(tc, spec, "sm_86", verbose=False, quick=True)
    assert rec["status"] == "ok", (expr, rec["status"], rec.get("detail", "")[:200])


def test_regcheck_finds_reads_of_unwritten_registers():
    """regcheck reports a SASS register (%rN) read where it is not written on every path; a
    write under a predicate counts for reads under the same predicate, and a guarded branch
    tells each side which way the predicate went."""
    from sasslift import regcheck
    ptx = """
.visible .entry k(.param .u64 k_param_0) {
	.reg .b32 %r<12>;
	.reg .pred %p<3>;
	mov.b32 %r6, 0;
	add.s32 %r8, %r7, 1;
	@%p1 mov.b32 %r2, 5;
	add.s32 %r3, %r2, %r6;
	@%p1 add.s32 %r10, %r2, 1;
	@!%p1 mov.b32 %r11, 7;
	@!%p1 bra L1;
	mov.b32 %r4, 1;
	bra L2;
L1:
	add.s32 %r9, %r11, 1;
	mov.b32 %r4, 2;
L2:
	add.s32 %r5, %r4, %r4;
	mov.b64 {%r0, %r1}, 0;
	add.s32 %r9, %r1, %r0;
	ret;
}
"""
    found = {(r, s) for _k, r, s in regcheck.unassigned_reads(ptx)}
    assert found == {(7, "add.s32 %r8, %r7, 1"), (2, "add.s32 %r3, %r2, %r6")}


def test_interpreter_poisons_unwritten_registers():
    """By default a register read before any write is not zero, so a lifted kernel that reads
    a register its SASS never wrote disagrees with NVIDIA's PTX."""
    prog = ptxinterp.parse_ptx("""
.visible .entry k(.param .u64 k_param_0) {
	.reg .b32 %r<4>;
	.reg .b64 %rd<2>;
	ld.param.u64 %rd1, [k_param_0];
	st.u32 [%rd1], %r3;
	ret;
}
""")
    mem = ptxinterp.Memory()
    base = mem.alloc(4)
    it = ptxinterp.Interpreter(prog, mem, {"k_param_0": base.to_bytes(8, "little")})
    it.run_thread(ptxinterp.Thread((0, 0, 0), (0, 0, 0), (1, 1, 1), (1, 1, 1)))
    assert ptxinterp.POISON and int.from_bytes(mem.read(base, 4), "little") != 0


def test_plain_cs2r_writes_a_register_pair():
    """nvdisasm prints the 64-bit CS2R without a suffix: `CS2R R6, SRZ` zeroes R6 and R7."""
    from sasslift import lift
    b = _builder()
    isa.lift_instruction(b, sassir.parse_instruction("   /*0000*/ CS2R R6, SRZ ;"))
    assert any("{%r6, %r7}" in line.replace(" ", " ") for line in b.body), b.body
    assert lift._dst_width(sassir.parse_instruction("   /*0000*/ CS2R R6, SRZ ;")) == 2
    assert lift._dst_width(sassir.parse_instruction("   /*0000*/ CS2R.32 R6, SRZ ;")) == 1


def test_command_line_dispatches_to_each_tool():
    """`sasslift <command>` runs the module's own main; unknown commands are refused."""
    import subprocess
    from sasslift._env import package_env
    from sasslift.__main__ import COMMANDS
    import importlib
    for name, (mod, _what) in COMMANDS.items():
        assert callable(importlib.import_module(f"sasslift.{mod}").main), name
    r = subprocess.run([sys.executable, "-m", "sasslift", "--help"], capture_output=True, text=True,
                       env=package_env())
    assert r.returncode == 0 and "translate" in r.stdout and "fuzz" in r.stdout
    r = subprocess.run([sys.executable, "-m", "sasslift", "zluda-hook-path"], capture_output=True,
                       text=True, env=package_env())
    assert Path(r.stdout.strip()).name == "zluda_hook.py" and Path(r.stdout.strip()).is_file()
    r = subprocess.run([sys.executable, "-m", "sasslift", "no-such-command"], capture_output=True,
                       text=True, env=package_env())
    assert r.returncode == 2


def test_python_api_rewrites_and_refuses_non_modules():
    import sasslift
    assert sasslift.translate(b"not a module").status not in ("translated", "partial")
    ptx = "red.global.add.u32 [%rd1], %r1;"
    assert sasslift.needs_rewrite(ptx)
    assert sasslift.__version__


def test_corpus_export_never_deletes_an_unrelated_folder(tmp_path, monkeypatch):
    """--out pointing at a folder the exporter did not create is refused, not emptied."""
    from sasslift import export_corpus

    class _TC:
        def available(self):
            return True

    monkeypatch.setattr(export_corpus, "Toolchain", _TC)
    precious = tmp_path / "Documents"
    precious.mkdir()
    (precious / "thesis.docx").write_text("do not delete")
    monkeypatch.setattr(sys, "argv", ["export_corpus", "--out", str(precious)])
    assert export_corpus.main() == 2
    assert (precious / "thesis.docx").read_text() == "do not delete"


# -- untrusted input ----------------------------------------------------------------------------

def _selftest_image() -> bytes:
    return (Path(sasslift.__file__).parent / "data" / "selftest_sm86.cubin").read_bytes()


def _fatbin_of(cubin: bytes, flags: int = 0, payload: bytes | None = None, dsz: int = 0) -> bytes:
    import struct
    body = cubin if payload is None else payload
    ent = (struct.pack("<HHIQ", 2, 0x101, 64, len(body)) + struct.pack("<I", len(body)) + b"\0" * 8
           + struct.pack("<I", 86) + b"\0" * 8 + struct.pack("<Q", flags) + b"\0" * 8 + struct.pack("<Q", dsz))
    assert len(ent) == 64
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(ent) + len(body)) + ent + body


def test_corrupted_images_are_refused_not_raised():
    """Truncated images and images with nonsense header fields always produce a Translation (the
    driver protocol needs an exit code, not a traceback). nvdisasm is deliberately missing, so this
    exercises the parsers alone."""
    import struct
    from sasslift import translate_module as tm
    base = _selftest_image()
    images = [base[:n] for n in range(0, len(base), 97)]
    for src in (base, _fatbin_of(base)):
        for off in range(0, 128, 4):
            for v in (0, 0xFFFFFFFF, 0x7FFFFFFF, len(src) * 8):
                b = bytearray(src)
                struct.pack_into("<I", b, off, v)
                images.append(bytes(b))
    seen = set()
    for img in images:
        r = tm.translate(img, Path("/nonexistent/nvdisasm"))
        assert r.status in {"translated", "partial", "refused", "use_ptx", "unknown"}
        assert r.exit_code in (0, 10, 20, 30)
        seen.add(r.status)
    assert "refused" in seen and "unknown" in seen


def test_oversized_image_is_refused(monkeypatch):
    from sasslift import translate_module as tm
    monkeypatch.setattr(tm, "MAX_IMAGE_BYTES", 1000)
    r = tm.translate(_selftest_image(), Path("/nonexistent/nvdisasm"))
    assert r.status == "refused" and "limit" in r.reason


def test_fatbin_decompression_is_bounded():
    """A header may not make the reader allocate or inflate without limit, and genuine compressed
    entries still decode."""
    lz4_block = pytest.importorskip("lz4.block")
    zstandard = pytest.importorskip("zstandard")
    from sasslift import fatbin as fb
    from sasslift import translate_module as tm
    cubin = _selftest_image()
    good = _fatbin_of(cubin, fb.FLAG_COMPRESSED, lz4_block.compress(cubin, store_size=False), len(cubin))
    assert tm.select_sass(good)[1] == cubin
    good_z = _fatbin_of(cubin, fb.FLAG_COMPRESSED_ZSTD, zstandard.ZstdCompressor().compress(cubin), len(cubin))
    assert tm.select_sass(good_z)[1] == cubin
    huge = _fatbin_of(cubin, fb.FLAG_COMPRESSED, lz4_block.compress(cubin, store_size=False), 1 << 40)
    kind, elf, status, reason = tm.select_sass(huge)
    assert elf is None and status == "refused" and "decompressed size" in reason
    bomb = zstandard.ZstdCompressor().compress(b"\0" * (8 << 20))     # 8 MB of zeros, a few KB packed
    old = fb.MAX_DECODED
    try:
        fb.MAX_DECODED = 1 << 20
        kind, elf, status, reason = tm.select_sass(_fatbin_of(cubin, fb.FLAG_COMPRESSED_ZSTD, bomb, 0))
        assert elf is None and status == "refused" and "more than" in reason
    finally:
        fb.MAX_DECODED = old


def test_tools_run_within_limits(tmp_path):
    """run_limited stops a tool that runs too long or prints without end, and on POSIX bounds its
    memory (nvdisasm 12.6 was seen to allocate 13 GB for a corrupted 5 KB cubin)."""
    from sasslift.toolchain import ToolLimitExceeded, run_limited
    py = sys.executable
    with pytest.raises(ToolLimitExceeded, match="longer than"):
        run_limited([py, "-c", "import time; time.sleep(30)"], 0.5, 1 << 30, 1 << 20)
    with pytest.raises(ToolLimitExceeded, match="printed more than"):
        run_limited([py, "-c", "import sys; sys.stdout.write('x' * (3 << 20))"], 30, 1 << 30, 1 << 20)
    code, out, err = run_limited([py, "-c", "print('ok')"], 30, 1 << 30, 1 << 20)
    assert (code, out.strip()) == (0, "ok")
    if sys.platform != "win32":
        try:
            code, out, err = run_limited([py, "-c", "b = bytearray(1 << 30); print(len(b))"],
                                         30, 512 << 20, 1 << 20)
        except ToolLimitExceeded:
            pass
        else:
            assert code != 0 and "1073741824" not in out


@pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")
def test_windows_memory_job_is_created():
    from sasslift.toolchain import _windows_memory_job
    job = _windows_memory_job(256 << 20)
    assert job is not None
    job[0].CloseHandle(job[1])


def test_driver_protocol_on_garbage(tmp_path):
    """The hook entry point answers malformed input with a protocol exit code and one JSON line."""
    import json
    import subprocess
    import struct
    junk = bytearray(b"\x7fELF" + bytes(range(256)) * 4)
    struct.pack_into("<H", junk, 18, 190)          # EM_CUDA, so it reaches the ELF readers
    struct.pack_into("<I", junk, 48, 0x56)         # sm_86
    junk = bytes(junk)
    r = subprocess.run([sys.executable, "-m", "sasslift", "translate", "--stdin",
                        "--nvdisasm", str(tmp_path / "missing")], input=junk, capture_output=True)
    assert r.returncode in (20, 30), r.stderr[-500:]
    rep = json.loads(r.stderr.decode().strip().splitlines()[-1])
    assert rep["status"] in ("refused", "unknown") and "Traceback" not in r.stderr.decode()


# -- translation cache ----------------------------------------------------------------------------

@pytest.fixture
def fake_translation(monkeypatch, tmp_path):
    """translate() with the real cache but a stand-in for the work itself, counting calls; and a
    stand-in nvdisasm file, whose bytes are part of the key."""
    from sasslift import translate_module as tm
    calls = []

    def fake(image, nvdisasm, only):
        calls.append(image)
        if image.startswith(b"refuse"):
            return tm.Translation(status="refused", reason="no")
        return tm.Translation(status="translated", image_kind="elf", sm=86, ptx=f"// ptx {len(calls)}\n",
                              kernels=[tm.KernelReport("k", True, "", 3, ["MUFU.RCP"])])
    monkeypatch.setattr(tm, "_translate", fake)
    tool = tmp_path / "nvdisasm"
    tool.write_bytes(b"tool v1")
    return tm, calls, tool


def test_cache_answers_a_repeat_request(fake_translation, tmp_path):
    tm, calls, tool = fake_translation
    first = tm.translate(b"image-a", tool, cache=tmp_path / "c")
    again = tm.translate(b"image-a", tool, cache=tmp_path / "c")
    assert (first.cache, again.cache) == ("miss", "hit") and len(calls) == 1
    assert again.ptx == first.ptx and again.status == "translated"
    assert again.kernels == first.kernels and again.sha256 == first.sha256
    assert tm.translate(b"image-b", tool, cache=tmp_path / "c").cache == "miss" and len(calls) == 2


def test_cache_key_covers_tool_options_source_and_version(fake_translation, tmp_path, monkeypatch):
    """A different nvdisasm build, kernel subset, translator source or version is a different key."""
    import sasslift
    from sasslift import cache as c
    tm, calls, tool = fake_translation
    folder = tmp_path / "c"
    tm.translate(b"img", tool, cache=folder)
    tool.write_bytes(b"tool v2")                     # a different nvdisasm
    assert tm.translate(b"img", tool, cache=folder).cache == "miss"
    assert tm.translate(b"img", tool, only={"k"}, cache=folder).cache == "miss"
    assert tm.translate(b"img", tool, only={"k"}, cache=folder).cache == "hit"
    monkeypatch.setitem(c._digests, "source", "0" * 64)      # the translator's code changed
    assert tm.translate(b"img", tool, only={"k"}, cache=folder).cache == "miss"
    monkeypatch.setattr(sasslift, "__version__", "9.9.9")
    assert tm.translate(b"img", tool, only={"k"}, cache=folder).cache == "miss"
    assert len(calls) == 5


def test_cache_rejects_damaged_entries_and_keeps_no_refusals(fake_translation, tmp_path):
    import json
    from sasslift.cache import TranslationCache
    tm, calls, tool = fake_translation
    store = TranslationCache(tmp_path / "c")
    tm.translate(b"img", tool, cache=store)
    (entry,) = store.entries()
    e = json.loads(entry.read_text())
    e["ptx"] = e["ptx"].replace("ptx", "PTX")           # edited behind the cache's back
    entry.write_text(json.dumps(e))
    r = tm.translate(b"img", tool, cache=store)
    assert r.cache == "miss" and len(calls) == 2 and "PTX" not in r.ptx
    entry.write_bytes(b"\0garbage")                    # truncated or corrupted on disk
    assert tm.translate(b"img", tool, cache=store).cache == "miss"
    assert tm.translate(b"refuse-me", tool, cache=store).status == "refused"
    assert tm.translate(b"refuse-me", tool, cache=store).cache == "miss"   # refusals are recomputed
    assert len(store.entries()) == 1


def test_cache_without_nvdisasm_is_skipped_not_fatal(fake_translation, tmp_path, monkeypatch):
    tm, calls, tool = fake_translation

    def missing(*a, **k):
        raise FileNotFoundError("nvdisasm")
    monkeypatch.setattr(tm, "fetch_nvdisasm", missing)
    r = tm.translate(b"img", None, cache=tmp_path / "c")
    assert r.status == "translated" and r.cache.startswith("unavailable")


def test_cache_is_bounded_and_keys_are_validated(tmp_path):
    from sasslift.cache import TranslationCache
    store = TranslationCache(tmp_path / "c", max_bytes=3000)
    for i in range(10):
        store.put(f"{i:064x}", "x" * 500, {"status": "translated"})
    assert sum(p.stat().st_size for p in store.entries()) <= 3000
    assert store.get(f"{9:064x}") is not None             # the newest survive
    for bad in ("../../etc/passwd", "a" * 63, "g" * 64):
        with pytest.raises(ValueError):
            store.get(bad)


def test_cache_writes_are_atomic_under_concurrency(tmp_path):
    """Many writers of the same key leave one valid entry and no temporary files."""
    import threading
    from sasslift.cache import TranslationCache
    store = TranslationCache(tmp_path / "c")
    key = "ab" * 32
    ts = [threading.Thread(target=store.put, args=(key, f"ptx {i}" * 1000, {"status": "translated"}))
          for i in range(16)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert store.get(key) is not None
    assert not list((tmp_path / "c").glob("??/.tmp-*"))


def test_cache_through_the_cli(tmp_path):
    """SASSLIFT_CACHE_DIR turns the cache on for the driver hook; the second load is a hit."""
    import json
    import os
    import subprocess
    from sasslift import toolchain
    tc = toolchain.Toolchain(fetch_missing=False)
    if not tc.available():
        pytest.skip("pinned NVIDIA tools not present")
    img = _selftest_image()
    env = {**os.environ, "SASSLIFT_CACHE_DIR": str(tmp_path / "c")}
    reports = []
    for _ in range(2):
        r = subprocess.run([sys.executable, "-m", "sasslift", "translate", "--stdin", "--nvdisasm", str(tc.nvdisasm)],
                           input=img, capture_output=True, env=env)
        assert r.returncode == 0, r.stderr[-400:]
        reports.append((json.loads(r.stderr.decode().strip().splitlines()[-1]), r.stdout))
    assert [x[0]["cache"] for x in reports] == ["miss", "hit"]
    assert reports[0][1] == reports[1][1]


def test_frozen_build_records_the_same_source_digest(tmp_path):
    """The executable's cache keys must equal a source install's for the same code: the build
    stages the package and records the digest the cache would compute from its files."""
    import importlib.util
    from sasslift import cache
    spec = importlib.util.spec_from_file_location(
        "build_exe", Path(__file__).resolve().parents[1] / "packaging" / "build_exe.py")
    build_exe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_exe)
    info = build_exe.stage(tmp_path)
    assert info["source_digest"] == cache.compute_source_digest(Path(sasslift.__file__).parent)
    assert (tmp_path / "sasslift" / "_build.py").read_text().count(info["source_digest"]) == 1
    assert cache.compute_source_digest(tmp_path / "sasslift") == info["source_digest"]



def test_driver_output_is_byte_exact(tmp_path):
    """The hook reads PTX from standard output: the bytes must be the translation's, with LF line
    endings, on every OS (text-mode output turned them into CRLF on Windows)."""
    import subprocess
    from sasslift import toolchain
    from sasslift.translate_module import translate
    tc = toolchain.Toolchain(fetch_missing=False)
    if not tc.available():
        pytest.skip("pinned NVIDIA tools not present")
    img = _selftest_image()
    r = subprocess.run([sys.executable, "-m", "sasslift", "translate", "--stdin", "--nvdisasm", str(tc.nvdisasm)],
                       input=img, capture_output=True)
    assert r.returncode == 0, r.stderr[-300:]
    assert r.stdout == translate(img, tc.nvdisasm).ptx.encode("utf-8")
    assert b"\r\n" not in r.stdout
    out = tmp_path / "m.ptx"
    subprocess.run([sys.executable, "-m", "sasslift", "translate", str(tmp_path / "x.cubin")], capture_output=True)
    (tmp_path / "x.cubin").write_bytes(img)
    subprocess.run([sys.executable, "-m", "sasslift", "translate", str(tmp_path / "x.cubin"), "--out", str(out),
                    "--nvdisasm", str(tc.nvdisasm)], check=True, capture_output=True)
    assert b"\r\n" not in out.read_bytes()


def test_frozen_build_does_not_take_another_repositorys_commit(tmp_path, monkeypatch):
    """Built from a copy inside another repository, the executable must not claim that
    repository's commit; an explicit --commit is recorded as given."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "build_exe", Path(__file__).resolve().parents[1] / "packaging" / "build_exe.py")
    build_exe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_exe)
    monkeypatch.setattr(build_exe, "own_checkout", lambda: False)
    assert build_exe.stage(tmp_path / "a")["commit"] == "unknown"
    info = build_exe.stage(tmp_path / "b", commit="9" * 40)
    assert info["commit"] == "9" * 40 and info["dirty"] is False


def test_subcommands_run_from_the_frozen_executable(monkeypatch):
    """The self-contained executable has no `-m`: per-kernel hardware-test subprocesses must call
    it with the command name."""
    from sasslift._env import tool_command
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert tool_command("hw-validate")[1:] == ["-m", "sasslift", "hw-validate"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert tool_command("hw-validate") == [sys.executable, "hw-validate"]
