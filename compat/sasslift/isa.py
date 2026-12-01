"""Ampere (sm_86) SASS instruction semantics, as PTX emission.

One handler per opcode. NVIDIA publishes no SASS semantics, so every handler here is a
hypothesis about behaviour that `validate.py` checks empirically: the same self-authored CUDA
source is compiled to both SASS and NVIDIA's own PTX, the SASS is lifted, and the two PTX
programs must produce bit-identical results on random inputs.

Rules this file follows:

  * Never guess. An unhandled opcode, modifier or operand form raises `LiftError`, which the
    lifter turns into a refusal to translate the kernel. A wrong guess about an undocumented
    instruction yields a kernel that silently computes the wrong answer, which is worse.
  * Modifiers that only affect scheduling, caching or coherence (`.reuse`, `.CONSTANT`,
    `.STRONG`, `.SYS`, `.PRIVATE`) are dropped, and the drop is recorded in `notes`. They do
    not change the values a single kernel computes; they do affect cross-thread visibility, so
    the limitation is documented rather than hidden.
  * ptxas idioms need no special cases. `IMAD.MOV.U32 Rd, RZ, RZ, x` is just `0*0+x`, and
    `IMAD.SHL.U32 Rd, Ra, 0x8, RZ` is `Ra*8+0`, so a correct generic `IMAD` covers both.
"""
from __future__ import annotations

import struct
from typing import Callable

from ptxbuild import LiftError, PtxBuilder, f32_literal
import sassir  # noqa: E402
from sassir import RZ_NUM, Const, Imm, Instr, Label, Mem, Pred, PredFile, Reg, SReg, UReg

Handler = Callable[[PtxBuilder, Instr], None]
HANDLERS: dict[str, Handler] = {}

# Modifiers with no effect on computed values. LTC64B/128B/256B are the L2 prefetch-size hints
# of PTX ld.global.L2::64B/128B/256B (validated by the l2_prefetch_hints kernel).
IGNORED_MODS = {
    "E", "CONSTANT", "STRONG", "WEAK", "SYS", "GPU", "CTA", "PRIVATE", "NA", "EF", "EL", "LU",
    "EU", "NC", "RCP", "TRUNC_NOEXCEPT", "SAT_NOEXCEPT", "LTC64B", "LTC128B", "LTC256B",
}
EXIT_LABEL = "$L_sasslift_exit"


def handler(*ops: str):
    def deco(fn: Handler) -> Handler:
        for o in ops:
            HANDLERS[o] = fn
        return fn
    return deco


def _guard_predicate(b: PtxBuilder, guard: str | None, first_line: int) -> None:
    """Apply a SASS instruction-level predicate to everything the handler emitted.

    PTX takes an optional guard predicate on any instruction, so SASS predication maps straight
    onto it. Lowering it to a branch instead would invent control flow that is not in the
    original: it costs instructions, and it turns predicated execution into real divergence,
    which a lockstep interpreter must then reject. Predicating every line the handler produced
    is safe because all of a predicated instruction's effects are conditional, so the
    temporaries it computes are simply left unset.
    """
    if guard is None:
        return
    for idx in range(first_line, len(b.body)):
        line = b.body[idx]
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.endswith(":"):
            continue
        if stripped.startswith("@"):
            continue
        b.body[idx] = f"\t@{guard} {stripped}"


def _drop_trailing_preds(i: Instr) -> tuple:
    """Strip trailing PT/!PT predicate operands (discarded secondary outputs)."""
    ops = list(i.operands)
    while ops and isinstance(ops[-1], Pred) and ops[-1].num == 7:
        ops.pop()
    return tuple(ops)


def _check_mods(i: Instr, known: set[str]) -> list[str]:
    unknown = [m for m in i.mods if m not in known and m not in IGNORED_MODS]
    if unknown:
        raise LiftError(f"{i.op}: unhandled modifier(s) {'.'.join(unknown)} in {i.key}")
    return [m for m in i.mods if m in IGNORED_MODS]


# -- moves and special registers ------------------------------------------------------------

@handler("MOV")
def _mov(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, {"32I"})
    ops = _drop_trailing_preds(i)
    if len(ops) != 2:
        raise LiftError(f"MOV with {len(ops)} operands")
    b.write_b32(ops[0], b.read_b32(ops[1]))


@handler("S2R", "S2UR")
def _s2r(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, set())
    dst, src = i.operands[0], i.operands[1]
    if not isinstance(src, SReg):
        raise LiftError(f"{i.op} from {src!r}")
    half = _sreg_half(b, src)
    b.write_b32(dst, half if half is not None else b.read_b32(src))


def _sreg_half(b: PtxBuilder, src) -> str | None:
    """Read one 32-bit half of a special register that PTX only exposes as 64 bits.

    Used for clock64(): SASS reads SR_CLOCKLO and SR_CLOCKHI separately, while PTX only has
    %clock64. Each half is taken from its own %clock64 read, as in the SASS.
    """
    from ptxbuild import SREG_HALVES
    entry = SREG_HALVES.get(getattr(src, "name", ""))
    if entry is None:
        return None
    reg, shift = entry
    wide = b.tmp_b64()
    b.emit(f"mov.u64 {wide}, {reg};")
    if shift:
        b.emit(f"shr.u64 {wide}, {wide}, {shift};")
    out = b.tmp_b32()
    b.emit(f"cvt.u32.u64 {out}, {wide};")
    return out


@handler("CS2R")
def _cs2r(b: PtxBuilder, i: Instr) -> None:
    """Constant special register read into a register PAIR: nvdisasm prints the 64-bit form with
    no suffix (`CS2R R6, SRZ` zeroes R6 and R7; ptxas then reads R7 as the high word of a double
    zero) and the 32-bit one as CS2R.32. Both clock() and clock64() compile to `CS2R Rn,
    SR_CLOCKLO`, the former using only the low word. Treating the plain form as 32-bit left the
    high register stale, which the interpreter, starting every register at zero, did not show."""
    _check_mods(i, {"32", "64"})
    wide = not i.mod("32")
    dst, src = i.operands[0], i.operands[1]
    if isinstance(src, SReg) and src.name in ("SR_CLOCKLO", "SR_CLOCK", "SR_GLOBALTIMERLO"):
        # CS2R.64 of the clock reads the whole 64-bit counter into a register pair.
        reg = "%clock64" if src.name != "SR_GLOBALTIMERLO" else "%globaltimer"
        val = b.tmp_b64()
        b.emit(f"mov.u64 {val}, {reg};")
        if wide:
            b.write_b64(dst, val)
        else:
            out = b.tmp_b32()
            b.emit(f"cvt.u32.u64 {out}, {val};")
            b.write_b32(dst, out)
        b.notes.append(f"{i.key}: reads the hardware clock, which is not reproducible")
        return
    if isinstance(src, SReg) and src.name in ("SRZ", "SR_ZERO"):
        if wide:
            rd = b.tmp_b64()
            b.emit(f"mov.u64 {rd}, 0;")
            b.write_b64(dst, rd)
        else:
            b.write_b32(dst, "0")
        return
    raise LiftError(f"CS2R from {src!r}")


def _const_subword(i: Instr) -> str:
    """The PTX type of a sub-word constant load (u8, s8, u16, s16), or ""."""
    kinds = [m for m in i.mods if m in ("U8", "S8", "U16", "S16")]
    if len(kinds) > 1:
        raise LiftError(f"two sub-word types on {i}")
    return kinds[0].lower() if kinds else ""


@handler("ULDC")
def _uldc(b: PtxBuilder, i: Instr) -> None:
    """Uniform load from the constant bank."""
    _check_mods(i, {"64", "32", "U8", "S8", "U16", "S16"})
    dst, src = i.operands[0], i.operands[1]
    if isinstance(src, sassir.ConstIdx):      # c[0x0][URn+off]: the same indexed read as LDC's
        return _ldc(b, i)
    if not isinstance(src, Const):
        raise LiftError(f"ULDC from {src!r}")
    kind = _const_subword(i)
    if kind:
        b.write_b32(dst, b.read_const_subword(src, kind))
    elif i.mod("64"):
        b.write_b64(dst, b.read_b64(src))
    else:
        b.write_b32(dst, b.read_b32(src))


@handler("LDC")
def _ldc(b: PtxBuilder, i: Instr) -> None:
    """Load from a constant bank: a fixed offset (like ULDC) or a register-indexed one,
    c[0x0][Rn+off], which ptxas uses to index an array inside a by-value struct parameter."""
    _check_mods(i, {"64", "32", "U8", "S8", "U16", "S16"})
    dst, src = i.operands[0], i.operands[1]
    kind = _const_subword(i)
    if isinstance(src, sassir.ConstIdx):
        if kind:
            b.write_b32(dst, b.read_const_indexed(src, 8 if kind[1:] == "8" else 16, kind))
        elif i.mod("64"):
            b.write_b64(dst, b.read_const_indexed(src, 64))
        else:
            b.write_b32(dst, b.read_const_indexed(src, 32))
        return
    if not isinstance(src, Const):
        raise LiftError(f"LDC from {src!r}")
    if kind:
        b.write_b32(dst, b.read_const_subword(src, kind))
    elif i.mod("64"):
        b.write_b64(dst, b.read_b64(src))
    else:
        b.write_b32(dst, b.read_b32(src))


@handler("IDP")
def _idp(b: PtxBuilder, i: Instr) -> None:
    """Integer dot product: IDP.4A (four 8-bit products, PTX dp4a) and IDP.2A.LO/HI (two
    16x8-bit products, PTX dp2a.lo/hi). The two type modifiers give the signedness of a and b."""
    kinds = [m for m in i.mods if m in ("S8", "U8", "S16", "U16")]
    _check_mods(i, {"4A", "2A", "LO", "HI", "S8", "U8", "S16", "U16"})
    if len(kinds) != 2:
        raise LiftError(f"IDP without two operand types: {i}")
    ta, tb = ("s32" if k.startswith("S") else "u32" for k in kinds)
    dst, a, c, acc = _drop_trailing_preds(i)[:4]
    t = b.tmp_b32()
    if i.mod("4A"):
        if kinds[0] not in ("S8", "U8"):
            raise LiftError(f"IDP.4A with {kinds[0]} a")
        b.emit(f"dp4a.{ta}.{tb} {t}, {b.materialize(b.read_b32(a))}, {b.materialize(b.read_b32(c))}, "
               f"{b.materialize(b.read_b32(acc))};")
    elif i.mod("2A"):
        half = "hi" if i.mod("HI") else "lo"
        b.emit(f"dp2a.{half}.{ta}.{tb} {t}, {b.materialize(b.read_b32(a))}, "
               f"{b.materialize(b.read_b32(c))}, {b.materialize(b.read_b32(acc))};")
    else:
        raise LiftError(f"IDP form not modelled: {i}")
    b.write_b32(dst, t)


@handler("BMSK")
def _bmsk(b: PtxBuilder, i: Instr) -> None:
    """Bit-field mask: `width` ones starting at bit `pos` (PTX bmsk). BMSK clamps pos and width
    to 32, BMSK.W wraps them modulo 32. Emitted as shifts rather than PTX bmsk: ZLUDA parses only
    bmsk.clamp and lowers it to AMD's v_bfm, which wraps, so the two modes would differ once
    either operand reaches 32. PTX defines shl by 32 or more as 0, which ZLUDA follows."""
    _check_mods(i, {"W"})
    dst, pos, width = _drop_trailing_preds(i)[:3]
    a, w = b.read_b32(pos), b.read_b32(width)
    a1, w1, s = b.tmp_b32(), b.tmp_b32(), b.tmp_b32()
    if i.mod("W"):
        b.emit(f"and.b32 {a1}, {a}, 31;")
        b.emit(f"and.b32 {w1}, {w}, 31;")
    else:
        b.emit(f"min.u32 {a1}, {a}, 32;")
        b.emit(f"min.u32 {w1}, {w}, 32;")
    b.emit(f"add.u32 {s}, {a1}, {w1};")
    lo, hi, t = b.tmp_b32(), b.tmp_b32(), b.tmp_b32()
    b.emit(f"shl.b32 {lo}, -1, {a1};")        # ones from pos upward (0 when pos is 32)
    b.emit(f"shl.b32 {hi}, -1, {s};")         # ones from pos + width upward (0 from 32)
    b.emit(f"not.b32 {hi}, {hi};")
    b.emit(f"and.b32 {t}, {lo}, {hi};")
    b.write_b32(dst, t)


@handler("SEL")
def _sel(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, set())
    dst, a, c, p = i.operands[0], i.operands[1], i.operands[2], i.operands[3]
    if not isinstance(p, Pred):
        raise LiftError("SEL without a predicate selector")
    t = b.tmp_b32()
    b.emit(f"selp.b32 {t}, {b.read_b32(a)}, {b.read_b32(c)}, {b.read_pred(p)};")
    b.write_b32(dst, t)


@handler("PRMT")
def _prmt(b: PtxBuilder, i: Instr) -> None:
    """Byte permute. SASS (lo, selector, hi) -> PTX prmt.b32 d, lo, hi, selector."""
    _check_mods(i, set())  # .F4E/.B4E/.RC8/.ECL/.ECR/.RC16 modes are not modelled
    ops = _drop_trailing_preds(i)
    dst, lo, sel, hi = ops[0], ops[1], ops[2], ops[3]
    t = b.tmp_b32()
    b.emit(f"prmt.b32 {t}, {b.read_b32(lo)}, {b.read_b32(hi)}, {b.read_b32(sel)};")
    b.write_b32(dst, t)


# -- integer arithmetic ---------------------------------------------------------------------

@handler("IMAD")
def _imad(b: PtxBuilder, i: Instr) -> None:
    """d = a*b + c, in the width the modifiers select.

    Covers ptxas's MOV/IADD/SHL idioms for free. `.WIDE` makes it a 32x32->64 multiply-add into
    a register pair; `.HI` keeps the high half of the 32-bit product; `.X` adds a carry-in.
    """
    known = {"WIDE", "HI", "U32", "X", "MOV", "IADD", "SHL", "SP"}
    _check_mods(i, known)
    if i.mod("SP"):
        raise LiftError("IMAD.SP (sparse) is not modelled")
    ops = list(i.operands)
    dst = ops[0]
    carry_out: Pred | None = None
    if len(ops) > 1 and isinstance(ops[1], Pred):
        carry_out = ops[1]
        ops.pop(1)
    srcs = ops[1:]
    carry_in: Pred | None = None
    if srcs and isinstance(srcs[-1], Pred):
        carry_in = srcs.pop()
    if len(srcs) != 3:
        raise LiftError(f"IMAD with {len(srcs)} value sources: {i}")
    a, m, c = srcs
    unsigned = i.mod("U32")
    if i.mod("X") and carry_in is None:
        raise LiftError("IMAD.X without a carry-in predicate")

    if i.mod("WIDE"):
        sfx = "u32" if unsigned else "s32"
        prod = b.tmp_b64()
        b.emit(f"mul.wide.{sfx} {prod}, {b.read_b32(a)}, {b.read_b32(m)};")
        acc = b.read_b64(c)
        total = b.tmp_b64()
        b.emit(f"add.s64 {total}, {prod}, {acc};")
        if carry_in is not None:
            ci = b.tmp_b64()
            b.emit(f"selp.u64 {ci}, 1, 0, {b.read_pred(carry_in)};")
            t2 = b.tmp_b64()
            b.emit(f"add.s64 {t2}, {total}, {ci};")
            total = t2
        if carry_out is not None and carry_out.num != 7:
            raise LiftError("IMAD.WIDE with a carry-out predicate")
        b.write_b64(dst, total)
        return

    if i.mod("HI"):
        # The addend of IMAD.HI is a 64-BIT value held in the aligned register pair starting at
        # the named register, added to the full 64-bit product before the high word is taken:
        #   d = high32(a * b + {c+1, c})
        # Treating it as a 32-bit addend of the high word instead makes the Newton refinement in
        # ptxas's integer division collapse, which is how differential fuzzing found this: the
        # refinement step "IMAD.HI.U32 R4, R7, R13, R6" relies on R7 being the high half of the
        # pair R6:R7, so that R4 = R7 + high32(R7 * error).
        sfx = "u32" if unsigned else "s32"
        prod = b.tmp_b64()
        b.emit(f"mul.wide.{sfx} {prod}, {b.read_b32(a)}, {b.read_b32(m)};")
        acc = b.read_b64(c)
        total = b.tmp_b64()
        b.emit(f"add.s64 {total}, {prod}, {acc};")
        if carry_in is not None:
            ci = b.tmp_b64()
            b.emit(f"selp.u64 {ci}, 1, 0, {b.read_pred(carry_in)};")
            t2 = b.tmp_b64()
            b.emit(f"add.s64 {t2}, {total}, {ci};")
            total = t2
        lo, hi = b.tmp_b32(), b.tmp_b32()
        b.emit(f"mov.b64 {{{lo}, {hi}}}, {total};")
        if carry_out is not None and carry_out.num != 7:
            raise LiftError("IMAD.HI with a carry-out predicate")
        b.write_b32(dst, hi)
        return

    # 32-bit low multiply-add; compute in 64 bits when a carry-out is requested
    av, mv, cv = b.read_b32(a), b.read_b32(m), b.read_b32(c)
    if carry_out is not None and carry_out.num != 7:
        a64, m64, c64 = b.tmp_b64(), b.tmp_b64(), b.tmp_b64()
        b.emit(f"cvt.u64.u32 {a64}, {av};")
        b.emit(f"cvt.u64.u32 {m64}, {mv};")
        b.emit(f"cvt.u64.u32 {c64}, {cv};")
        prod = b.tmp_b64()
        b.emit(f"mul.lo.u64 {prod}, {a64}, {m64};")
        total = b.tmp_b64()
        b.emit(f"add.s64 {total}, {prod}, {c64};")
        if carry_in is not None:
            ci = b.tmp_b64()
            b.emit(f"selp.u64 {ci}, 1, 0, {b.read_pred(carry_in)};")
            t2 = b.tmp_b64()
            b.emit(f"add.s64 {t2}, {total}, {ci};")
            total = t2
        lo, hi = b.tmp_b32(), b.tmp_b32()
        b.emit(f"mov.b64 {{{lo}, {hi}}}, {total};")
        cp = b.tmp_pred()
        b.emit(f"setp.ne.u32 {cp}, {hi}, 0;")
        b.write_pred(carry_out, cp)
        b.write_b32(dst, lo)
        return
    res = b.tmp_b32()
    b.emit(f"mad.lo.s32 {res}, {av}, {mv}, {cv};")
    if carry_in is not None:
        t = b.tmp_b32()
        b.emit(f"selp.b32 {t}, 1, 0, {b.read_pred(carry_in)};")
        t2 = b.tmp_b32()
        b.emit(f"add.s32 {t2}, {res}, {t};")
        res = t2
    b.write_b32(dst, res)


@handler("IADD3")
def _iadd3(b: PtxBuilder, i: Instr) -> None:
    """d = a + b + c with up to two carry-outs and, with `.X`, up to two carry-ins.

    Carry chaining follows the 64-bit add pattern ptxas emits:
        IADD3   R4, P0, R6, c[0x0][0x160], RZ
        IADD3.X R5, R7, c[0x0][0x164], RZ, P0, !PT
    so the first carry-out is the carry of (a+b) and the second that of (a+b)+c.
    """
    _check_mods(i, {"X"})
    ops = list(i.operands)
    dst = ops.pop(0)
    carry_outs: list[Pred] = []
    while ops and isinstance(ops[0], Pred):
        carry_outs.append(ops.pop(0))
    carry_ins: list[Pred] = []
    while ops and isinstance(ops[-1], Pred):
        carry_ins.insert(0, ops.pop())
    if len(ops) != 3:
        raise LiftError(f"IADD3 with {len(ops)} value sources: {i}")
    if i.mod("X") and not carry_ins:
        raise LiftError("IADD3.X without carry-in predicates")
    a, bb, c = (b.read_b32(o) for o in ops)
    wide = [b.tmp_b64() for _ in range(3)]
    for w, v in zip(wide, (a, bb, c)):
        b.emit(f"cvt.u64.u32 {w}, {v};")
    s1 = b.tmp_b64()
    b.emit(f"add.s64 {s1}, {wide[0]}, {wide[1]};")
    if carry_ins:
        ci = b.tmp_b64()
        b.emit(f"selp.u64 {ci}, 1, 0, {b.read_pred(carry_ins[0])};")
        t = b.tmp_b64()
        b.emit(f"add.s64 {t}, {s1}, {ci};")
        s1 = t
    lo1, hi1 = b.tmp_b32(), b.tmp_b32()
    b.emit(f"mov.b64 {{{lo1}, {hi1}}}, {s1};")
    s2 = b.tmp_b64()
    lo1w = b.tmp_b64()
    b.emit(f"cvt.u64.u32 {lo1w}, {lo1};")
    b.emit(f"add.s64 {s2}, {lo1w}, {wide[2]};")
    if len(carry_ins) > 1:
        ci = b.tmp_b64()
        b.emit(f"selp.u64 {ci}, 1, 0, {b.read_pred(carry_ins[1])};")
        t = b.tmp_b64()
        b.emit(f"add.s64 {t}, {s2}, {ci};")
        s2 = t
    lo2, hi2 = b.tmp_b32(), b.tmp_b32()
    b.emit(f"mov.b64 {{{lo2}, {hi2}}}, {s2};")
    for pred, hi in zip(carry_outs, (hi1, hi2)):
        if pred.num == 7:
            continue
        p = b.tmp_pred()
        b.emit(f"setp.ne.u32 {p}, {hi}, 0;")
        b.write_pred(pred, p)
    b.write_b32(dst, lo2)


@handler("LOP3")
def _lop3(b: PtxBuilder, i: Instr) -> None:
    """Arbitrary three-input bitwise function selected by an 8-bit truth table."""
    _check_mods(i, {"LUT"})
    ops = list(i.operands)
    # "LOP3.LUT [Pout,] Rd, a, b, c, lut [, Pin]": the predicate output, when present, precedes
    # the destination, the same ordering SHFL and VOTE use.
    pred_out: Pred | None = None
    if ops and isinstance(ops[0], Pred):
        pred_out = ops.pop(0)
    dst = ops.pop(0)
    trailing = [o for o in ops if isinstance(o, Pred)]
    ops = [o for o in ops if not isinstance(o, Pred)]
    if len(ops) != 4:
        raise LiftError(f"LOP3 with {len(ops)} sources: {i}")
    a, bb, c, lut = ops
    preds = trailing
    if not isinstance(lut, Imm):
        raise LiftError("LOP3 with a non-immediate truth table")
    srcs = [b.read_b32(o) for o in (a, bb, c)]
    t = _emit_lop3(b, int(lut.value) & 0xFF, srcs)
    if pred_out is not None and pred_out.num != 7:
        # The secondary output is set when the RESULT IS NON-ZERO, not when it is zero. ptxas
        # relies on this in integer division, where it computes the divisor with
        # "LOP3.LUT P2, R8, R4, 0x1, RZ, 0xfc" and then takes the divide-by-zero path under
        # "@!P2": P2 true means the divisor is non-zero. Getting the polarity backwards makes
        # every division return ~divisor, which is how differential fuzzing found it.
        p = b.tmp_pred()
        b.emit(f"setp.ne.u32 {p}, {t}, 0;")
        b.write_pred(pred_out, p)
    if preds and any(p.num != 7 for p in preds):
        raise LiftError("LOP3 with a predicate source")
    b.write_b32(dst, t)


# A three-input bitwise function is specified by an 8-bit truth table: output bit = table bit at
# index (a<<2)|(b<<1)|c. PTX has lop3.b32 for exactly this, but not every consumer implements it
# (ZLUDA at eb89ae3 does not), so it is decomposed here into and/or/not. These are the tables that
# ptxas actually emits often enough to be worth naming; anything else falls back to a sum of
# minterms, which is always correct and which the consuming compiler folds.
LOP3_DIRECT = {
    0xF0: "a", 0xCC: "b", 0xAA: "c",
    0x0F: "~a", 0x33: "~b", 0x55: "~c",
    0xC0: "a&b", 0xA0: "a&c", 0x88: "b&c", 0x80: "a&b&c",
    0xFC: "a|b", 0xFA: "a|c", 0xEE: "b|c", 0xFE: "a|b|c",
    0x3C: "a^b", 0x5A: "a^c", 0x66: "b^c", 0x96: "a^b^c",
    0x30: "a&~b", 0x0C: "~a&b", 0x50: "a&~c", 0x0A: "~a&c", 0x22: "~b&c", 0x44: "b&~c",
}


def _emit_lop3(b: PtxBuilder, lut: int, srcs: list[str]) -> str:
    """Materialise a three-input bitwise function, returning the register holding the result."""
    if lut == 0x00:
        return "0"
    if lut == 0xFF:
        t = b.tmp_b32()
        b.emit(f"mov.b32 {t}, -1;")
        return t
    names = dict(zip("abc", srcs))
    inverted: dict[str, str] = {}

    def value(tok: str) -> str:
        if tok.startswith("~"):
            key = tok[1:]
            if key not in inverted:
                t = b.tmp_b32()
                b.emit(f"not.b32 {t}, {b.materialize(names[key])};")
                inverted[key] = t
            return inverted[key]
        return names[tok]

    expr = LOP3_DIRECT.get(lut)
    if expr is not None:
        for op, ptx in (("^", "xor"), ("|", "or"), ("&", "and")):
            if op in expr:
                parts = expr.split(op)
                acc = b.materialize(value(parts[0]))
                for nxt in parts[1:]:
                    t = b.tmp_b32()
                    b.emit(f"{ptx}.b32 {t}, {acc}, {b.materialize(value(nxt))};")
                    acc = t
                return acc
        return b.materialize(value(expr))
    # sum of minterms
    terms = []
    for minterm in range(8):
        if not (lut >> minterm) & 1:
            continue
        literals = [tok if minterm & bit else "~" + tok
                    for tok, bit in (("a", 4), ("b", 2), ("c", 1))]
        acc = b.materialize(value(literals[0]))
        for lit in literals[1:]:
            t = b.tmp_b32()
            b.emit(f"and.b32 {t}, {acc}, {b.materialize(value(lit))};")
            acc = t
        terms.append(acc)
    acc = terms[0]
    for extra in terms[1:]:
        t = b.tmp_b32()
        b.emit(f"or.b32 {t}, {acc}, {extra};")
        acc = t
    return acc


@handler("SHF")
def _shf(b: PtxBuilder, i: Instr) -> None:
    """Funnel shift of the 64-bit pair {hi:lo} by an immediate amount.

    `SHF.L.U32 d, lo, n, hi` takes the low half of ({hi,lo} << n);
    `.HI` takes the high half; `.R` shifts right, with `.S32` making it arithmetic.
    `.W` selects wrapping of the shift amount (mod 32) rather than clamping it at 32, which is
    what distinguishes the two behaviours once the amount can reach 32.
    """
    _check_mods(i, {"L", "R", "U32", "S32", "U64", "S64", "HI", "LO", "CLAMP", "WRAP", "W"})
    ops = _drop_trailing_preds(i)
    if len(ops) != 4:
        raise LiftError(f"SHF with {len(ops)} operands")
    dst, lo, amount, hi = ops
    right = i.mod("R")
    arithmetic = i.mod("S32", "S64")
    take_high = i.mod("HI")
    wrap = i.mod("W")
    lo_v, hi_v = b.read_b32(lo), b.read_b32(hi)
    v = b.tmp_b64()
    b.emit(f"mov.b64 {v}, {{{lo_v}, {hi_v}}};")
    if isinstance(amount, Imm):
        n = int(amount.value) & 0xFF
        if wrap:
            n &= 31
        elif n > 32:
            n = 32
        shift: str | int = n
    else:
        # The `.W` modifier selects wrap (amount mod 32) over clamp (amount capped at 32), which
        # is how a variable shift amount of 32 or more is disambiguated.
        raw = b.read_b32(amount)
        eff = b.tmp_b32()
        if wrap:
            b.emit(f"and.b32 {eff}, {raw}, 31;")
        else:
            b.emit(f"min.u32 {eff}, {raw}, 32;")
        shift = eff
    shifted = b.tmp_b64()
    if right:
        b.emit(f"shr.{'s64' if arithmetic else 'u64'} {shifted}, {v}, {shift};")
    else:
        b.emit(f"shl.b64 {shifted}, {v}, {shift};")
    rlo, rhi = b.tmp_b32(), b.tmp_b32()
    b.emit(f"mov.b64 {{{rlo}, {rhi}}}, {shifted};")
    b.write_b32(dst, rhi if take_high else rlo)


@handler("LEA")
def _lea(b: PtxBuilder, i: Instr) -> None:
    """Shift-add address arithmetic: d = (a << n) + c, or the high half with `.HI`."""
    _check_mods(i, {"HI", "SX32", "X", "U32"})
    ops = list(i.operands)
    dst = ops.pop(0)
    carry_out: Pred | None = None
    if ops and isinstance(ops[0], Pred):
        carry_out = ops.pop(0)
    carry_in: Pred | None = None
    if ops and isinstance(ops[-1], Pred):
        carry_in = ops.pop()
    if i.mod("HI"):
        # LEA.HI d, a, c, hi_of_a, n : d = c + (({hi_of_a, a}) >> (32 - n))
        # The three-source form omits the high register, which then comes from sign- or
        # zero-extending the low one, exactly as .SX32 selects.
        if len(ops) == 3:
            a, c, shift = ops
            ahi = Reg(RZ_NUM) if not i.mod("SX32") else a
        elif len(ops) == 4:
            a, c, ahi, shift = ops
        else:
            raise LiftError(f"LEA.HI with {len(ops)} sources: {i}")
        if not isinstance(shift, Imm):
            raise LiftError("LEA.HI with a non-immediate shift")
        n = int(shift.value) & 0x1F
        lo_v = b.read_b32(a)
        hi_v = b.read_b32(ahi)
        if i.mod("SX32"):
            # the pair is a sign-extension of a; build it explicitly
            wide = b.tmp_b64()
            b.emit(f"cvt.s64.s32 {wide}, {lo_v};")
        else:
            wide = b.tmp_b64()
            b.emit(f"mov.b64 {wide}, {{{lo_v}, {hi_v}}};")
        sh = b.tmp_b64()
        b.emit(f"shr.{'s64' if i.mod('SX32') else 'u64'} {sh}, {wide}, {32 - n};")
        slo, shi = b.tmp_b32(), b.tmp_b32()
        b.emit(f"mov.b64 {{{slo}, {shi}}}, {sh};")
        res = b.tmp_b32()
        b.emit(f"add.s32 {res}, {slo}, {b.read_b32(c)};")
        if carry_in is not None:
            t = b.tmp_b32()
            b.emit(f"selp.b32 {t}, 1, 0, {b.read_pred(carry_in)};")
            t2 = b.tmp_b32()
            b.emit(f"add.s32 {t2}, {res}, {t};")
            res = t2
        if carry_out is not None and carry_out.num != 7:
            raise LiftError("LEA.HI with a carry-out predicate")
        b.write_b32(dst, res)
        return
    if len(ops) != 3:
        raise LiftError(f"LEA with {len(ops)} sources: {i}")
    a, c, shift = ops
    if not isinstance(shift, Imm):
        raise LiftError("LEA with a non-immediate shift")
    n = int(shift.value) & 0x1F
    av = b.read_b32(a)
    wide = b.tmp_b64()
    b.emit(f"cvt.u64.u32 {wide}, {av};")
    sh = b.tmp_b64()
    b.emit(f"shl.b64 {sh}, {wide}, {n};")
    slo, shi = b.tmp_b32(), b.tmp_b32()
    b.emit(f"mov.b64 {{{slo}, {shi}}}, {sh};")
    total = b.tmp_b64()
    cw = b.tmp_b64()
    b.emit(f"cvt.u64.u32 {cw}, {b.read_b32(c)};")
    slow = b.tmp_b64()
    b.emit(f"cvt.u64.u32 {slow}, {slo};")
    b.emit(f"add.s64 {total}, {slow}, {cw};")
    if carry_in is not None:
        ci = b.tmp_b64()
        b.emit(f"selp.u64 {ci}, 1, 0, {b.read_pred(carry_in)};")
        t = b.tmp_b64()
        b.emit(f"add.s64 {t}, {total}, {ci};")
        total = t
    tlo, thi = b.tmp_b32(), b.tmp_b32()
    b.emit(f"mov.b64 {{{tlo}, {thi}}}, {total};")
    if carry_out is not None and carry_out.num != 7:
        p = b.tmp_pred()
        b.emit(f"setp.ne.u32 {p}, {thi}, 0;")
        b.write_pred(carry_out, p)
    b.write_b32(dst, tlo)


@handler("PLOP3")
def _plop3(b: PtxBuilder, i: Instr) -> None:
    """Three-input boolean function on predicates, selected by truth tables.

    Spelled "PLOP3.LUT Pd, Pd2, Pa, Pb, Pc, lut1, lut2". The index into a table is
    (Pa << 2) | (Pb << 1) | Pc, matching LOP3's bit numbering. ptxas also uses it to
    materialise a constant predicate, as in "PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x0"
    where table 0x80 has only index 7 set, so P0 becomes true.
    """
    _check_mods(i, {"LUT"})
    ops = list(i.operands)
    preds = [o for o in ops if isinstance(o, Pred)]
    luts = [o for o in ops if isinstance(o, Imm)]
    if len(preds) < 5 or not luts:
        raise LiftError(f"PLOP3 operand shape not recognised: {i}")
    outs, srcs = preds[:len(preds) - 3], preds[-3:]
    tables = [int(x.value) & 0xFF for x in luts]
    src_vals = [b.read_pred(s) for s in srcs]
    # materialise the three sources as 0/1 integers, build the index, then select the table bit
    ints = []
    for v in src_vals:
        t32 = b.tmp_b32()
        b.emit(f"selp.b32 {t32}, 1, 0, {v};")
        ints.append(t32)
    idx = b.tmp_b32()
    sh = b.tmp_b32()
    b.emit(f"shl.b32 {sh}, {ints[0]}, 2;")
    tmp = b.tmp_b32()
    b.emit(f"shl.b32 {tmp}, {ints[1]}, 1;")
    b.emit(f"or.b32 {idx}, {sh}, {tmp};")
    idx2 = b.tmp_b32()
    b.emit(f"or.b32 {idx2}, {idx}, {ints[2]};")
    for out, table in zip(outs, tables):
        if out.num == 7:
            continue
        shifted = b.tmp_b32()
        b.emit(f"shr.u32 {shifted}, {table:#x}, {idx2};")
        bit = b.tmp_b32()
        b.emit(f"and.b32 {bit}, {shifted}, 1;")
        p = b.tmp_pred()
        b.emit(f"setp.ne.u32 {p}, {bit}, 0;")
        b.write_pred(out, p)


@handler("ISETP")
def _isetp(b: PtxBuilder, i: Instr) -> None:
    """Pd = (a cmp b) <combine> Pc, and the secondary output Pu = !(a cmp b) <combine> Pc."""
    cmps = {"EQ": "eq", "NE": "ne", "LT": "lt", "LE": "le", "GT": "gt", "GE": "ge"}
    combines = {"AND": "and", "OR": "or", "XOR": "xor"}
    _check_mods(i, set(cmps) | set(combines) | {"U32", "AND", "EX"})
    cmp = next((cmps[m] for m in i.mods if m in cmps), None)
    comb = next((combines[m] for m in i.mods if m in combines), None)
    if cmp is None or comb is None:
        raise LiftError(f"ISETP without a comparison or combine: {i.key}")
    sfx = "u32" if i.mod("U32") else "s32"
    ops = list(i.operands)
    dst = ops.pop(0)
    sec = ops.pop(0) if ops and isinstance(ops[0], Pred) else None
    if len(ops) < 3:
        raise LiftError(f"ISETP with {len(ops)} remaining operands: {i}")
    a, bb, pc = ops[0], ops[1], ops[2]
    if not isinstance(pc, Pred):
        raise LiftError("ISETP without a combining predicate")
    base = b.tmp_pred()
    b.emit(f"setp.{cmp}.{sfx} {base}, {b.read_b32(a)}, {b.read_b32(bb)};")
    if i.mod("EX"):
        # The extended form is the second half of a 64-bit compare. The first instruction
        # compares the low words unsigned into a predicate, and this one compares the high
        # words and takes that predicate as a fourth source:
        #
        #   ISETP.GE.U32.AND     P0, PT, Ra_lo, Rb_lo, PT
        #   ISETP.GE.U32.AND.EX  P0, PT, Ra_hi, Rb_hi, PT, P0
        #
        # The result is the high-word comparison unless the high words are equal, in which
        # case it is the low-word predicate. That one rule is correct for every comparison,
        # EQ and NE included: for NE, equal high words leave (lo != lo), and differing high
        # words make (hi != hi) true on their own.
        if len(ops) < 4 or not isinstance(ops[3], Pred):
            raise LiftError(f"ISETP.EX without the extension predicate: {i}")
        ext = b.read_pred(ops[3])
        same, nsame = b.tmp_pred(), b.tmp_pred()
        lo_side, hi_side, merged = b.tmp_pred(), b.tmp_pred(), b.tmp_pred()
        b.emit(f"setp.eq.u32 {same}, {b.read_b32(a)}, {b.read_b32(bb)};")
        b.emit(f"not.pred {nsame}, {same};")
        b.emit(f"and.pred {lo_side}, {same}, {ext};")
        b.emit(f"and.pred {hi_side}, {nsame}, {base};")
        b.emit(f"or.pred {merged}, {lo_side}, {hi_side};")
        base = merged
    pcv = b.read_pred(pc)
    if isinstance(dst, Pred) and dst.num != 7:
        r = b.tmp_pred()
        b.emit(f"{comb}.pred {r}, {base}, {pcv};")
        b.write_pred(dst, r)
    if sec is not None and sec.num != 7:
        nb = b.tmp_pred()
        b.emit(f"not.pred {nb}, {base};")
        r2 = b.tmp_pred()
        b.emit(f"{comb}.pred {r2}, {nb}, {pcv};")
        b.write_pred(sec, r2)


# -- fp32 -----------------------------------------------------------------------------------

@handler("FADD")
def _fadd(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, {"FTZ", "RP", "RM", "RZ", "SAT"})
    rnd = _fp_rounding(i)
    ops = _drop_trailing_preds(i)
    dst, a, c = ops[0], ops[1], ops[2]
    t = b.tmp_f32()
    # a + (-b) is a subtraction: one instruction rather than a negate and an add, and it does
    # not create a negated NaN, whose sign IEEE 754 leaves unspecified.
    suffix = (f".{rnd}{_ftz(i)}{_fp_sat(i)}.f32" if rnd != "rn"
              else f"{_ftz(i)}{_fp_sat(i)}.f32")
    if getattr(c, "neg", False) and not getattr(a, "neg", False):
        b.emit(f"sub{suffix} {t}, {b.read_f32(a)}, {b.read_f32(_without_neg(c))};")
    else:
        b.emit(f"add{suffix} {t}, {b.read_f32(a)}, {b.read_f32(c)};")
    b.write_b32(dst, t)


#: FMUL's result scaling: .D2 halves the product, .M2 doubles it, and so on (as f64 literals).
_FMUL_SCALE = {"D2": "0d3FE0000000000000", "D4": "0d3FD0000000000000", "D8": "0d3FC0000000000000",
               "M2": "0d4000000000000000", "M4": "0d4010000000000000", "M8": "0d4020000000000000"}


@handler("FMUL")
def _fmul(b: PtxBuilder, i: Instr) -> None:
    """FMUL, optionally with a power-of-two result scale (.D2/.D4/.D8, .M2/.M4/.M8).

    ptxas fuses `a * b * 0.5f` into FMUL.D2 only when contraction is allowed (not under
    --fmad=false), like FFMA: the fused form rounds once. It is lifted as exactly that: the
    product of two floats is exact in f64, so is the power-of-two scale, and one cvt rounds.
    This differs from the two separate multiplies only for products beyond FLT_MAX that the
    scale brings back into range, and for results near the subnormal boundary. That it rounds
    once is inferred from ptxas's behaviour; it has not been measured on NVIDIA hardware."""
    scales = [m for m in i.mods if m in _FMUL_SCALE]
    _check_mods(i, {"FTZ", "RP", "RM", "RZ", "SAT", *_FMUL_SCALE})
    if len(scales) > 1:
        raise LiftError(f"FMUL with two scale modifiers: {i}")
    rnd = _fp_rounding(i)
    ops = _drop_trailing_preds(i)
    dst, a, c = ops[0], ops[1], ops[2]
    if not scales:
        t = b.tmp_f32()
        suffix = (f".{rnd}{_ftz(i)}{_fp_sat(i)}.f32" if rnd != "rn"
                  else f"{_ftz(i)}{_fp_sat(i)}.f32")
        b.emit(f"mul{suffix} {t}, {b.read_f32(a)}, {b.read_f32(c)};")
        b.write_b32(dst, t)
        return
    wide = []
    for src in (a, c):
        x = b.read_f32(src)
        if i.mod("FTZ"):  # a subnormal input is read as a zero of the same sign
            flushed = b.tmp_f32()
            b.emit(f"mul.ftz.f32 {flushed}, {x}, 0f3F800000;")
            x = flushed
        d = b.tmp_f64()
        b.emit(f"cvt.f64.f32 {d}, {x};")
        wide.append(d)
    prod, scaled = b.tmp_f64(), b.tmp_f64()
    b.emit(f"mul.rn.f64 {prod}, {wide[0]}, {wide[1]};")
    b.emit(f"mul.rn.f64 {scaled}, {prod}, {_FMUL_SCALE[scales[0]]};")
    t = b.tmp_f32()
    b.emit(f"cvt.{rnd}.f32.f64 {t}, {scaled};")
    if i.mod("FTZ") or i.mod("SAT"):  # flush a subnormal result, then clamp
        fixed = b.tmp_f32()
        b.emit(f"mul{_ftz(i)}{_fp_sat(i)}.f32 {fixed}, {t}, 0f3F800000;")
        t = fixed
    b.write_b32(dst, t)


@handler("FFMA")
def _ffma(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, {"FTZ", "RP", "RM", "RZ", "SAT"})
    rnd = _fp_rounding(i)
    ops = _drop_trailing_preds(i)
    dst, a, m, c = ops[0], ops[1], ops[2], ops[3]
    t = b.tmp_f32()
    b.emit(f"fma.{rnd}{_ftz(i)}{_fp_sat(i)}.f32 {t}, {b.read_f32(a)}, {b.read_f32(m)}, "
           f"{b.read_f32(c)};")
    b.write_b32(dst, t)


@handler("FMNMX")
def _fmnmx(b: PtxBuilder, i: Instr) -> None:
    """Combined min/max: the predicate selects min when true. .NAN propagates NaN inputs (PTX
    min/max.NaN) instead of returning the other operand."""
    _check_mods(i, {"FTZ", "NAN"})
    nan = ".NaN" if i.mod("NAN") else ""
    ops = list(i.operands)
    dst, a, c, p = ops[0], ops[1], ops[2], ops[3]
    if not isinstance(p, Pred):
        raise LiftError("FMNMX without a selector predicate")
    av, cv = b.read_f32(a), b.read_f32(c)
    fixed = _constant_predicate(p)
    if fixed is not None:
        t = b.tmp_f32()
        b.emit(f"{'min' if fixed else 'max'}{_ftz(i)}{nan}.f32 {t}, {av}, {cv};")
        b.write_b32(dst, t)
        return
    mn, mx = b.tmp_f32(), b.tmp_f32()
    b.emit(f"min{_ftz(i)}{nan}.f32 {mn}, {av}, {cv};")
    b.emit(f"max{_ftz(i)}{nan}.f32 {mx}, {av}, {cv};")
    t = b.tmp_f32()
    b.emit(f"selp.f32 {t}, {mn}, {mx}, {b.read_pred(p)};")
    b.write_b32(dst, t)


@handler("IMNMX")
def _imnmx(b: PtxBuilder, i: Instr) -> None:
    """Combined integer min/max; the selector predicate picks the minimum when true."""
    _check_mods(i, {"U32", "S32"})
    ops = list(i.operands)
    dst, a, c = ops[0], ops[1], ops[2]
    p = next((o for o in ops[3:] if isinstance(o, Pred)), None)
    if p is None:
        raise LiftError("IMNMX without a selector predicate")
    sfx = "u32" if i.mod("U32") else "s32"
    av, cv = b.read_b32(a), b.read_b32(c)
    fixed = _constant_predicate(p)
    if fixed is not None:
        t = b.tmp_b32()
        b.emit(f"{'min' if fixed else 'max'}.{sfx} {t}, {av}, {cv};")
        b.write_b32(dst, t)
        return
    mn, mx = b.tmp_b32(), b.tmp_b32()
    b.emit(f"min.{sfx} {mn}, {av}, {cv};")
    b.emit(f"max.{sfx} {mx}, {av}, {cv};")
    t = b.tmp_b32()
    b.emit(f"selp.b32 {t}, {mn}, {mx}, {b.read_pred(p)};")
    b.write_b32(dst, t)


@handler("FLO")
def _flo(b: PtxBuilder, i: Instr) -> None:
    """Find leading one: the bit position of the most significant set bit.

    PTX spells this `bfind`, which returns 0xFFFFFFFF for a zero input, and `bfind.shiftamt`
    returns 31 minus that position, which is the `.SH` form.
    """
    _check_mods(i, {"U32", "S32", "SH", "NZ"})
    ops = list(i.operands)
    dst = ops.pop(0)
    pred_out = ops.pop(0) if ops and isinstance(ops[0], Pred) else None
    srcs = [o for o in ops if not isinstance(o, Pred)]
    if not srcs:
        raise LiftError(f"{i.key} without a source")
    signed = i.mod("S32")
    value = b.read_b32(srcs[0])
    # Lowered through clz rather than emitted as bfind, which fewer consumers implement.
    # PTX defines bfind as the index of the most significant set bit, with 0xFFFFFFFF when there
    # is none, and the .shiftamt form as 31 minus that index. For a signed source the magnitude
    # is used, so a negative value is complemented first.
    if signed:
        neg = b.tmp_pred()
        b.emit(f"setp.lt.s32 {neg}, {value}, 0;")
        inv = b.tmp_b32()
        b.emit(f"not.b32 {inv}, {value};")
        chosen = b.tmp_b32()
        b.emit(f"selp.b32 {chosen}, {inv}, {value}, {neg};")
        value = chosen
    lead = b.tmp_b32()
    b.emit(f"clz.b32 {lead}, {value};")
    t = b.tmp_b32()
    if i.mod("SH"):
        # clz already is the shift amount, except that a zero source must give 0xFFFFFFFF
        zero = b.tmp_pred()
        b.emit(f"setp.eq.u32 {zero}, {value}, 0;")
        b.emit(f"selp.b32 {t}, -1, {lead}, {zero};")
    else:
        # 31 - clz; clz(0) is 32, so a zero source yields -1 == 0xFFFFFFFF as PTX requires
        b.emit(f"sub.s32 {t}, 31, {lead};")
    if pred_out is not None and pred_out.num != 7:
        p = b.tmp_pred()
        b.emit(f"setp.ne.u32 {p}, {value}, 0;")
        b.write_pred(pred_out, p)
    b.write_b32(dst, t)


@handler("POPC")
def _popc(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, {"U32", "S32"})
    ops = _drop_trailing_preds(i)
    dst, a = ops[0], ops[1]
    t = b.tmp_b32()
    b.emit(f"popc.b32 {t}, {b.read_b32(a)};")
    b.write_b32(dst, t)


@handler("BREV")
def _brev(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, {"U32", "S32"})
    ops = _drop_trailing_preds(i)
    dst, a = ops[0], ops[1]
    t = b.tmp_b32()
    b.emit(f"brev.b32 {t}, {b.read_b32(a)};")
    b.write_b32(dst, t)


@handler("IABS")
def _iabs(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, {"S32", "U32"})
    ops = _drop_trailing_preds(i)
    dst, a = ops[0], ops[1]
    t = b.tmp_b32()
    b.emit(f"abs.s32 {t}, {b.read_b32(a)};")
    b.write_b32(dst, t)


@handler("FSEL")
def _fsel(b: PtxBuilder, i: Instr) -> None:
    """Float select.

    The selection itself is a bit copy, but the operands must still be read as floats, because
    an immediate in a float instruction is printed as a value rather than a bit pattern:
    `FSEL R9, R4, 0x1, P0` selects 1.0f, not the subnormal 0x00000001. Reading it as an integer
    is how differential fuzzing failed `(a != b) ? b : 1.0f`.
    """
    _check_mods(i, set())
    ops = list(i.operands)
    dst, a, c = ops[0], ops[1], ops[2]
    p = next((o for o in ops[3:] if isinstance(o, Pred)), None)
    if p is None:
        raise LiftError("FSEL without a predicate selector")
    t = b.tmp_f32()
    b.emit(f"selp.f32 {t}, {b.read_f32(a)}, {b.read_f32(c)}, {b.read_pred(p)};")
    b.write_b32(dst, t)


@handler("FRND")
def _frnd(b: PtxBuilder, i: Instr) -> None:
    """Round a float to an integral float value, keeping the float type."""
    modes = {"TRUNC": "rzi", "FLOOR": "rmi", "CEIL": "rpi", "ROUND": "rni", "RN": "rni"}
    _check_mods(i, set(modes) | {"F32", "F64", "FTZ"})
    if i.mod("F64"):
        raise LiftError("FRND.F64 is not modelled")
    mode = next((modes[m] for m in i.mods if m in modes), "rni")
    ops = _drop_trailing_preds(i)
    dst, a = ops[0], ops[1]
    t = b.tmp_f32()
    b.emit(f"cvt.{mode}{_ftz(i)}.f32.f32 {t}, {b.read_f32(a)};")
    b.write_b32(dst, t)


@handler("FCHK", "DCHK")
def _fchk(b: PtxBuilder, i: Instr) -> None:
    """The test that sends a correctly-rounded division to its slow path.

    ptxas expands `div.rn.f32` into a Newton sequence on a MUFU.RCP estimate, an FCHK, and a
    call to `__cuda_sm3x_div_rn_noftz_f32_slowpath` when FCHK is set. FCHK's exact condition is
    undocumented (it must catch zero, subnormal, infinite and NaN operands and quotients that
    would over- or underflow). The lifter does not need it: the slow-path call is replaced by an
    exact `div.rn.f32` (lift.recognise_exact_slowpaths), so FCHK is lifted as always set and
    every division takes that path. The fast path's result is then simply unused.

    Anywhere else FCHK is refused, as is DCHK (the double-precision form).
    """
    if i.op == "FCHK" and getattr(b, "fchk_takes_slow_path", False):
        dst = next((o for o in i.operands if isinstance(o, Pred)), None)
        if dst is None:
            raise LiftError(f"FCHK form not modelled: {i}")
        p = b.tmp_pred()
        b.emit(f"setp.eq.u32 {p}, 1, 1;")
        b.write_pred(dst, p)
        b.notes.append("FCHK: always takes the division slow path, which is an exact div.rn.f32")
        return
    raise LiftError(
        f"{i.key}: the condition that selects a division's slow path is undocumented, and this "
        "kernel has no recognised slow-path routine to send every division to instead. "
        "Not translated.")


@handler("FSET", "DSET")
def _fset(b: PtxBuilder, i: Instr) -> None:
    """Float comparison producing a value rather than a predicate.

    `.BF` ("boolean float") makes the result 1.0f or 0.0f; without it the result is an integer
    mask, which PTX spells as a .u32 destination.
    """
    cmps = {"EQ": "eq", "NE": "ne", "LT": "lt", "LE": "le", "GT": "gt", "GE": "ge",
            "EQU": "equ", "NEU": "neu", "LTU": "ltu", "LEU": "leu", "GTU": "gtu",
            "GEU": "geu", "NUM": "num", "NAN": "nan"}
    combines = {"AND": "and", "OR": "or", "XOR": "xor"}
    _check_mods(i, set(cmps) | set(combines) | {"BF", "FTZ", "F32", "F64"})
    if i.op == "DSET" or i.mod("F64"):
        raise LiftError(f"{i.key}: the double-precision form is not modelled")
    cmp = next((cmps[m] for m in i.mods if m in cmps), None)
    comb = next((combines[m] for m in i.mods if m in combines), None)
    if cmp is None or comb is None:
        raise LiftError(f"{i.key}: comparison or combine not recognised")
    ops = list(i.operands)
    dst, a, c = ops[0], ops[1], ops[2]
    pc = next((o for o in ops[3:] if isinstance(o, Pred)), None)
    if pc is None:
        raise LiftError(f"{i.key} without a combining predicate")
    q = b.tmp_pred()
    b.emit(f"setp.{cmp}{_ftz(i)}.f32 {q}, {b.read_f32(a)}, {b.read_f32(c)};")
    qc = b.tmp_pred()
    b.emit(f"{comb}.pred {qc}, {q}, {b.read_pred(pc)};")
    out = b.tmp_b32()
    if i.mod("BF"):
        b.emit(f"selp.b32 {out}, 0f3F800000, 0, {qc};")
    else:
        b.emit(f"selp.b32 {out}, -1, 0, {qc};")
    b.write_b32(dst, out)


@handler("FSETP")
def _fsetp(b: PtxBuilder, i: Instr) -> None:
    cmps = {"EQ": "eq", "NE": "ne", "LT": "lt", "LE": "le", "GT": "gt", "GE": "ge",
            "EQU": "equ", "NEU": "neu", "LTU": "ltu", "LEU": "leu", "GTU": "gtu",
            "GEU": "geu", "NUM": "num", "NAN": "nan"}
    combines = {"AND": "and", "OR": "or", "XOR": "xor"}
    _check_mods(i, set(cmps) | set(combines) | {"FTZ"})
    cmp = next((cmps[m] for m in i.mods if m in cmps), None)
    comb = next((combines[m] for m in i.mods if m in combines), None)
    if cmp is None or comb is None:
        raise LiftError(f"FSETP without a comparison or combine: {i.key}")
    ops = list(i.operands)
    dst = ops.pop(0)
    sec = ops.pop(0) if ops and isinstance(ops[0], Pred) else None
    a, bb, pc = ops[0], ops[1], ops[2]
    if not isinstance(pc, Pred):
        raise LiftError("FSETP without a combining predicate")
    base = b.tmp_pred()
    b.emit(f"setp.{cmp}{_ftz(i)}.f32 {base}, {b.read_f32(a)}, {b.read_f32(bb)};")
    pcv = b.read_pred(pc)
    if isinstance(dst, Pred) and dst.num != 7:
        r = b.tmp_pred()
        b.emit(f"{comb}.pred {r}, {base}, {pcv};")
        b.write_pred(dst, r)
    if sec is not None and sec.num != 7:
        nb = b.tmp_pred()
        b.emit(f"not.pred {nb}, {base};")
        r2 = b.tmp_pred()
        b.emit(f"{comb}.pred {r2}, {nb}, {pcv};")
        b.write_pred(sec, r2)


MUFU_OPS = {"RCP": "rcp.approx.f32", "RSQ": "rsqrt.approx.f32", "EX2": "ex2.approx.f32",
            "LG2": "lg2.approx.f32", "SIN": "sin.approx.f32", "COS": "cos.approx.f32",
            "SQRT": "sqrt.approx.f32", "RCP64H": None, "RSQ64H": None, "TANH": "tanh.approx.f32"}


@handler("MUFU")
def _mufu(b: PtxBuilder, i: Instr) -> None:
    """Multi-function unit: the hardware's approximate transcendentals.

    These map to PTX `.approx` forms, which are defined to be the same hardware operation, so
    the result is bit-identical on NVIDIA. On a different GPU the approximation differs; that is
    a documented numerical limitation, not a translation error.
    """
    _check_mods(i, set(MUFU_OPS) | {"FTZ"})
    if i.mod("RCP64H", "RSQ64H"):
        # The high word of an approximate reciprocal (square root) of the double whose high word
        # is the operand; its low word is not read. ptxas supplies the result's low word itself
        # and refines with DFMA. PTX's rcp/rsqrt.approx.ftz.f64 is that operation.
        b.notes.append(f"{i.key}: approximate hardware function, bit-exactness is device-specific")
        dst, a = _drop_trailing_preds(i)[:2]
        zero, lo, hi = b.tmp_b32(), b.tmp_b32(), b.tmp_b32()
        x, r = b.tmp_f64(), b.tmp_f64()
        b.emit(f"mov.b32 {zero}, 0;")
        b.emit(f"mov.b64 {x}, {{{zero}, {b.materialize(b.read_b32(a))}}};")
        b.emit(f"{'rcp' if i.mod('RCP64H') else 'rsqrt'}.approx.ftz.f64 {r}, {x};")
        b.emit(f"mov.b64 {{{lo}, {hi}}}, {r};")
        b.write_b32(dst, hi)
        return
    fn = next((MUFU_OPS[m] for m in i.mods if m in MUFU_OPS), None)
    if fn is None:
        raise LiftError(f"MUFU variant {i.key} is not modelled")
    b.notes.append(f"{i.key}: approximate hardware function, bit-exactness is device-specific")
    ops = _drop_trailing_preds(i)
    dst, a = ops[0], ops[1]
    t = b.tmp_f32()
    if i.mod("SIN", "COS"):
        # MUFU.SIN/COS take their argument in revolutions: ptxas lowers sin.approx(x) to
        # FMUL.RZ y, x, 1/2pi; MUFU.SIN y. When that pair is recognised, x itself is the PTX
        # operand; otherwise the revolutions are turned back into radians.
        pair = b.trig_sources.get(id(i))
        saved = b.trig_saved.get(pair[0]) if pair else None
        if saved is not None:
            b.emit(f"{fn} {t}, {saved};")
        else:
            rad = b.tmp_f32()
            b.emit(f"mul.rn.f32 {rad}, {b.read_f32(a)}, 0f40C90FDB;")
            b.emit(f"{fn} {t}, {rad};")
            b.notes.append(f"{i.key}: argument in revolutions converted to radians")
        b.write_b32(dst, t)
        return
    b.emit(f"{fn} {t}, {b.read_f32(a)};")
    b.write_b32(dst, t)


# -- half precision -------------------------------------------------------------------------

HALF_CMPS = {"EQ": "eq", "NE": "ne", "LT": "lt", "LE": "le", "GT": "gt", "GE": "ge",
             "EQU": "equ", "NEU": "neu", "LTU": "ltu", "LEU": "leu", "GTU": "gtu",
             "GEU": "geu", "NUM": "num", "NAN": "nan"}
HALF_COMBINES = {"AND": "and", "OR": "or", "XOR": "xor"}


@handler("HADD2", "HMUL2", "HFMA2")
def _half2_arith(b: PtxBuilder, i: Instr) -> None:
    """Packed half arithmetic, and with `.F32` the single-f32 forms.

    `.F32` does not mean an f16x2 result: it converts lane 0 of each operand to f32 and computes
    in f32, producing one float. ptxas uses it for f16->f32 conversion, where NVIDIA's own PTX
    for the same source is `cvt.f32.f16`:
        HADD2.F32 R0, -RZ, R2.H0_H0   ==   cvt.f32.f16 of R2's low half
    """
    _check_mods(i, {"F32", "FTZ", "MRG_H1", "SAT"})
    if i.mod("MRG_H1"):
        raise LiftError(f"{i.key}: merge-into-high-half form is not modelled")
    if i.mod("SAT"):
        raise LiftError(f"{i.key}.SAT is not modelled")
    ops = _drop_trailing_preds(i)
    want = 4 if i.op == "HFMA2" else 3
    if len(ops) != want:
        raise LiftError(f"{i.op} with {len(ops)} operands")
    dst, srcs = ops[0], ops[1:]
    ptx_op = {"HADD2": "add", "HMUL2": "mul", "HFMA2": "fma.rn"}[i.op]
    if i.mod("F32"):
        vals = [b.read_f16_lane0_as_f32(s) for s in srcs]
        out = b.tmp_f32()
        b.emit(f"{ptx_op}.f32 {out}, {', '.join(vals)};")
        b.write_b32(dst, out)
        return
    if (i.op == "HADD2" and getattr(srcs[1], "neg", False)
            and not getattr(srcs[0], "neg", False)):
        positive = _without_neg(srcs[1])
        vals = [b.read_f16x2(srcs[0]), b.read_f16x2(positive)]
        out = b.tmp_b32()
        b.emit(f"sub.f16x2 {out}, {vals[0]}, {vals[1]};")
        b.write_b32(dst, out)
        return
    vals = [b.read_f16x2(s) for s in srcs]
    out = b.tmp_b32()
    b.emit(f"{ptx_op}.f16x2 {out}, {', '.join(vals)};")
    b.write_b32(dst, out)


@handler("HMNMX2")
def _hmnmx2(b: PtxBuilder, i: Instr) -> None:
    """Packed half min/max; the selector predicate picks the minimum when true."""
    _check_mods(i, {"FTZ", "NAN"})
    ops = list(i.operands)
    dst, a, c = ops[0], ops[1], ops[2]
    p = next((o for o in ops[3:] if isinstance(o, Pred)), None)
    if p is None:
        raise LiftError("HMNMX2 without a selector predicate")
    av, cv = b.read_f16x2(a), b.read_f16x2(c)
    fixed = _constant_predicate(p)
    if fixed is not None:
        out = b.tmp_b32()
        b.emit(f"{'min' if fixed else 'max'}.f16x2 {out}, {av}, {cv};")
        b.write_b32(dst, out)
        return
    mn, mx = b.tmp_b32(), b.tmp_b32()
    b.emit(f"min.f16x2 {mn}, {av}, {cv};")
    b.emit(f"max.f16x2 {mx}, {av}, {cv};")
    out = b.tmp_b32()
    b.emit(f"selp.b32 {out}, {mn}, {mx}, {b.read_pred(p)};")
    b.write_b32(dst, out)


@handler("HSET2")
def _hset2(b: PtxBuilder, i: Instr) -> None:
    """Per-lane half comparison producing a value. `.BF` makes the lanes 1.0h/0.0h ("boolean
    float"); without it the lanes are integer masks, which PTX spells as a .u32 destination."""
    _check_mods(i, set(HALF_CMPS) | set(HALF_COMBINES) | {"BF", "FTZ"})
    cmp = next((HALF_CMPS[m] for m in i.mods if m in HALF_CMPS), None)
    comb = next((HALF_COMBINES[m] for m in i.mods if m in HALF_COMBINES), None)
    if cmp is None or comb is None:
        raise LiftError(f"HSET2 without a comparison or combine: {i.key}")
    ops = list(i.operands)
    dst, a, c = ops[0], ops[1], ops[2]
    pc = next((o for o in ops[3:] if isinstance(o, Pred)), None)
    if pc is None:
        raise LiftError("HSET2 without a combining predicate")
    # Lowered as two exact f32 lane comparisons rather than `set.*.f16x2`, which the PTX ISA
    # allows but not every consumer parses. Widening f16 to f32 is exact, so this is equivalent.
    pcv = b.read_pred(pc)
    # .BF ("boolean float") lanes are 1.0h / 0.0h; without it the lanes are 0xFFFF / 0x0000
    true_lane = (0x3C00, 0x3C000000) if i.mod("BF") else (0xFFFF, 0xFFFF0000)
    parts = []
    for lane in (0, 1):
        q = b.tmp_pred()
        b.emit(f"setp.{cmp}.f32 {q}, {b.read_f16_lane_as_f32(a, lane)}, "
               f"{b.read_f16_lane_as_f32(c, lane)};")
        qc = b.tmp_pred()
        b.emit(f"{comb}.pred {qc}, {q}, {pcv};")
        part = b.tmp_b32()
        b.emit(f"selp.b32 {part}, {true_lane[lane]:#x}, 0, {qc};")
        parts.append(part)
    out = b.tmp_b32()
    b.emit(f"or.b32 {out}, {parts[0]}, {parts[1]};")
    b.write_b32(dst, out)


@handler("HSETP2")
def _hsetp2(b: PtxBuilder, i: Instr) -> None:
    """Per-lane half comparison producing one predicate per lane."""
    _check_mods(i, set(HALF_CMPS) | set(HALF_COMBINES) | {"FTZ", "H_AND"})
    cmp = next((HALF_CMPS[m] for m in i.mods if m in HALF_CMPS), None)
    comb = next((HALF_COMBINES[m] for m in i.mods if m in HALF_COMBINES), None)
    if cmp is None or comb is None:
        raise LiftError(f"HSETP2 without a comparison or combine: {i.key}")
    if i.mod("H_AND"):
        raise LiftError("HSETP2.H_AND (lanes combined into one predicate) is not modelled")
    ops = list(i.operands)
    outs = []
    while ops and isinstance(ops[0], Pred):
        outs.append(ops.pop(0))
    if len(outs) != 2 or len(ops) < 2:
        raise LiftError(f"HSETP2 operand shape not recognised: {i}")
    a, c = ops[0], ops[1]
    pc = next((o for o in ops[2:] if isinstance(o, Pred)), None)
    if pc is None:
        raise LiftError("HSETP2 without a combining predicate")
    # Two exact f32 lane comparisons, for the same portability reason as HSET2.
    pcv = b.read_pred(pc)
    for lane, out in enumerate(outs):
        q = b.tmp_pred()
        b.emit(f"setp.{cmp}.f32 {q}, {b.read_f16_lane_as_f32(a, lane)}, "
               f"{b.read_f16_lane_as_f32(c, lane)};")
        qc = b.tmp_pred()
        b.emit(f"{comb}.pred {qc}, {q}, {pcv};")
        if out.num != 7:
            b.write_pred(out, qc)


@handler("F2FP")
def _f2fp(b: PtxBuilder, i: Instr) -> None:
    """Pack two f32 values into an f16x2.

    `F2FP.PACK_AB d, a, b` corresponds to PTX `cvt.rn.f16x2.f32 d, b, a`: PTX takes the operand
    that lands in the HIGH half first, which is the reverse of the SASS order. The differential
    test against NVIDIA's own PTX for __floats2half2_rn settles the direction.
    """
    _check_mods(i, {"PACK_AB", "MERGE_C", "F16", "F32", "SATFINITE", "RELU", "RZ"})
    if i.mod("SATFINITE", "RELU"):
        raise LiftError(f"{i.key} is not modelled")
    if not i.mod("PACK_AB", "MERGE_C"):
        raise LiftError(f"{i.key}: only the PACK_AB and MERGE_C forms are modelled")
    ops = _drop_trailing_preds(i)
    if len(ops) != 3:
        raise LiftError(f"F2FP with {len(ops)} operands")
    dst, a, c = ops
    out = b.tmp_b32()
    if i.mod("MERGE_C"):
        # One conversion into the low half; the high half is C's LOW half. ptxas builds
        # __halves2half2(__float2half_rz(x), __float2half_rz(y)) as MERGE_C(y, RZ) then
        # MERGE_C(x, previous), and reads x from .H0 and y from .H1 afterwards, which fixes
        # both the half and which half of C is kept.
        h, keep, drop = b._fresh("h"), b._fresh("h"), b._fresh("h")
        b.emit(f"cvt.{'rz' if i.mod('RZ') else 'rn'}.f16.f32 {h}, {b.read_f32(a)};")
        b.emit(f"mov.b32 {{{keep}, {drop}}}, {b.materialize(b.read_b32(c))};")
        b.emit(f"mov.b32 {out}, {{{h}, {keep}}};")
        b.write_b32(dst, out)
        return
    if i.mod("RZ"):
        # .RZ rounds both halves toward zero: ptxas's packing of two cvt.rz.f16.f32
        # (__float2half_rz). Emitted as those two conversions, which every consumer implements.
        lo, hi = b._fresh("h"), b._fresh("h")
        b.emit(f"cvt.rz.f16.f32 {lo}, {b.read_f32(c)};")
        b.emit(f"cvt.rz.f16.f32 {hi}, {b.read_f32(a)};")
        b.emit(f"mov.b32 {out}, {{{lo}, {hi}}};")
    else:
        b.emit(f"cvt.rn.f16x2.f32 {out}, {b.read_f32(a)}, {b.read_f32(c)};")
    b.write_b32(dst, out)


def _without_neg(op):
    """The same operand with its negation modifier removed."""
    if isinstance(op, Reg):
        return Reg(op.num, op.size, False, op.absolute, op.invert, op.sel)
    if isinstance(op, Const):
        return Const(op.bank, op.offset, op.size, False, op.absolute)
    if isinstance(op, UReg):
        return UReg(op.num, op.size, False)
    return op


def _constant_predicate(p: Pred) -> bool | None:
    """True/False when the operand is PT or !PT, else None.

    ptxas spells min and max as one combined instruction whose selector is a constant predicate,
    so resolving it here emits one operation instead of both plus a select.
    """
    if p.num == 7:
        return not p.negated
    return None


def _ftz(i: Instr) -> str:
    return ".ftz" if i.mod("FTZ") else ""


def _fp_rounding(i: Instr) -> str:
    """The PTX rounding suffix for a float instruction. ptxas uses directed rounding inside the
    correctly-rounded divide and sqrt slow paths."""
    for sass, ptx in (("RP", "rp"), ("RM", "rm"), ("RZ", "rz")):
        if i.mod(sass):
            return ptx
    return "rn"


def _fp_sat(i: Instr) -> str:
    return ".sat" if i.mod("SAT") else ""


# -- double precision -----------------------------------------------------------------------

@handler("DADD", "DMUL", "DFMA")
def _double_arith(b: PtxBuilder, i: Instr) -> None:
    """Double-precision add, multiply and fused multiply-add on aligned register pairs."""
    _check_mods(i, {"RP", "RM", "RZ"})
    rnd = _fp_rounding(i)
    ops = _drop_trailing_preds(i)
    want = 4 if i.op == "DFMA" else 3
    if len(ops) != want:
        raise LiftError(f"{i.op} with {len(ops)} operands")
    dst, srcs = ops[0], ops[1:]
    ptx_op = {"DADD": "add", "DMUL": "mul", "DFMA": "fma.rn"}[i.op]
    # a + (-b) is a subtraction, for the same reason as the f32 and f16x2 cases
    if (i.op == "DADD" and getattr(srcs[1], "neg", False)
            and not getattr(srcs[0], "neg", False)):
        vals = [b.read_f64(srcs[0]), b.read_f64(_without_neg(srcs[1]))]
        out = b.tmp_f64()
        b.emit(f"sub.f64 {out}, {vals[0]}, {vals[1]};")
        b.write_f64(dst, out)
        return
    vals = [b.read_f64(s) for s in srcs]
    out = b.tmp_f64()
    sfx = f".{rnd}.f64" if rnd != "rn" or i.op == "DFMA" else ".f64"
    b.emit(f"{ptx_op.replace('.rn', '')}{sfx} {out}, {', '.join(vals)};")
    b.write_f64(dst, out)


@handler("DSETP")
def _dsetp(b: PtxBuilder, i: Instr) -> None:
    """Double-precision compare producing predicates.

    The plain comparison forms map directly to `setp`. `.MIN` and `.MAX` are how ptxas builds
    `min.f64` and `max.f64`: the first output selects the first operand, and FSEL and SEL pick
    the high and low words of the result with it; the second output marks the case where the
    result must be NaN, which a LOP3 then forces by setting the quiet bit in the high word:

        DSETP.MIN.AND P0, P1, R4, R8, PT
        FSEL R15, R5, R9, P0            // high word: a's or b's
        SEL  R4, R4, R8, P0             // low word
        @P1 LOP3.LUT R15, R9, 0x80000, RZ, 0xfc, !PT

    So for MIN, P0 = b is NaN, or a < b, or they are equal and a is negative (min(-0, +0) is
    -0); for MAX the same with a > b and a non-negative. P1 = both are NaN (with one NaN, the
    other operand is the result). An earlier reading took P1 as the usual complement of P0, and
    no reading of P0 then matched NVIDIA's min.f64.
    """
    cmps = {"EQ": "eq", "NE": "ne", "LT": "lt", "LE": "le", "GT": "gt", "GE": "ge",
            "EQU": "equ", "NEU": "neu", "LTU": "ltu", "LEU": "leu", "GTU": "gtu",
            "GEU": "geu", "NUM": "num", "NAN": "nan"}
    combines = {"AND": "and", "OR": "or", "XOR": "xor"}
    _check_mods(i, set(cmps) | set(combines) | {"MIN", "MAX"})
    if i.mod("MIN", "MAX"):
        comb = next((combines[m] for m in i.mods if m in combines), None)
        ops = list(i.operands)
        dst = ops.pop(0)
        sec = ops.pop(0) if ops and isinstance(ops[0], Pred) else None
        a, c = ops[0], ops[1]
        pc = next((o for o in ops[2:] if isinstance(o, Pred)), None)
        if comb is None or pc is None:
            raise LiftError(f"{i.key}: min/max without a combining predicate")
        av, cv = b.tmp_f64(), b.tmp_f64()
        b.emit(f"mov.f64 {av}, {b.read_f64(a)};")
        b.emit(f"mov.f64 {cv}, {b.read_f64(c)};")
        lo, hi = b.tmp_b32(), b.tmp_b32()
        b.emit(f"mov.b64 {{{lo}, {hi}}}, {av};")
        neg = b.tmp_pred()
        b.emit(f"setp.lt.s32 {neg}, {hi}, 0;")
        if i.mod("MAX"):
            b.emit(f"not.pred {neg}, {neg};")
        order, eq, nan_a, nan_c = b.tmp_pred(), b.tmp_pred(), b.tmp_pred(), b.tmp_pred()
        b.emit(f"setp.{'lt' if i.mod('MIN') else 'gt'}.f64 {order}, {av}, {cv};")
        b.emit(f"setp.eq.f64 {eq}, {av}, {cv};")
        b.emit(f"setp.nan.f64 {nan_a}, {av}, {av};")
        b.emit(f"setp.nan.f64 {nan_c}, {cv}, {cv};")
        first = b.tmp_pred()
        b.emit(f"and.pred {first}, {eq}, {neg};")
        b.emit(f"or.pred {first}, {first}, {order};")
        b.emit(f"or.pred {first}, {first}, {nan_c};")
        pcv = b.read_pred(pc)
        if isinstance(dst, Pred) and dst.num != 7:
            r = b.tmp_pred()
            b.emit(f"{comb}.pred {r}, {first}, {pcv};")
            b.write_pred(dst, r)
        if sec is not None and sec.num != 7:
            both = b.tmp_pred()
            b.emit(f"and.pred {both}, {nan_a}, {nan_c};")
            r2 = b.tmp_pred()
            b.emit(f"{comb}.pred {r2}, {both}, {pcv};")
            b.write_pred(sec, r2)
        return
    cmp = next((cmps[m] for m in i.mods if m in cmps), None)
    comb = next((combines[m] for m in i.mods if m in combines), None)
    if cmp is None or comb is None:
        raise LiftError(f"DSETP without a comparison or combine: {i.key}")
    ops = list(i.operands)
    dst = ops.pop(0)
    sec = ops.pop(0) if ops and isinstance(ops[0], Pred) else None
    a, c = ops[0], ops[1]
    pc = next((o for o in ops[2:] if isinstance(o, Pred)), None)
    if pc is None:
        raise LiftError("DSETP without a combining predicate")
    base = b.tmp_pred()
    b.emit(f"setp.{cmp}.f64 {base}, {b.read_f64(a)}, {b.read_f64(c)};")
    pcv = b.read_pred(pc)
    if isinstance(dst, Pred) and dst.num != 7:
        r = b.tmp_pred()
        b.emit(f"{comb}.pred {r}, {base}, {pcv};")
        b.write_pred(dst, r)
    if sec is not None and sec.num != 7:
        nb = b.tmp_pred()
        b.emit(f"not.pred {nb}, {base};")
        r2 = b.tmp_pred()
        b.emit(f"{comb}.pred {r2}, {nb}, {pcv};")
        b.write_pred(sec, r2)


@handler("MUFU64H", "DRCP")
def _double_mufu(b: PtxBuilder, i: Instr) -> None:
    raise LiftError(f"{i.key}: double-precision reciprocal helpers are not modelled")


# -- conversions ----------------------------------------------------------------------------

@handler("I2F", "I2FP")
def _i2f(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, {"F32", "F16", "F64", "S32", "U32", "S64", "U64", "S16", "U16", "S8", "U8",
                    "RP", "RM", "RZ"})
    if i.mod("F16"):
        raise LiftError("I2F to f16 is not modelled")
    src_t = "u32" if i.mod("U32") else "s32"
    for m, sub in (("U16", "u16"), ("S16", "s16"), ("U8", "u8"), ("S8", "s8"), ("S64", "s64"),
                   ("U64", "u64")):
        if i.mod(m):
            src_t = sub
    # The rounding mode matters. ptxas converts a divisor with I2F.U32.RP (toward +inf) so
    # that the reciprocal estimate is never too large; the correction steps that follow only
    # ever increment, so they then reach the exact quotient.
    rounding = {"RP": "rp", "RM": "rm", "RZ": "rz"}
    mode = next((rounding[m] for m in i.mods if m in rounding), "rn")
    ops = _drop_trailing_preds(i)
    dst, a = ops[0], ops[1]
    if src_t in ("u16", "s16", "u8", "s8"):
        # A byte or half-word of the source register, chosen by a selector (R2.B3, R0.H1; none
        # means the lowest), sign- or zero-extended and converted. Every 8- and 16-bit value is
        # exact in f32, so the rounding mode cannot matter.
        if not isinstance(a, Reg) or a.neg or a.absolute or a.invert:
            raise LiftError(f"I2F.{src_t.upper()} from {a!r}")
        width = 8 if src_t.endswith("8") else 16
        sel = a.sel or ("B0" if width == 8 else "H0")
        if (width == 8 and sel not in ("B0", "B1", "B2", "B3")) or (width == 16 and sel not in ("H0", "H1")):
            raise LiftError(f"I2F.{src_t.upper()} with selector .{sel}")
        pos = int(sel[1]) * width
        whole = b.read_b32(Reg(a.num)) if not a.is_zero else "0"
        part = b.tmp_b32()
        b.emit(f"bfe.{'s32' if src_t.startswith('s') else 'u32'} {part}, {whole}, {pos}, {width};")
        t = b.tmp_f32()
        b.emit(f"cvt.rn.f32.{'s32' if src_t.startswith('s') else 'u32'} {t}, {part};")
        b.write_b32(dst, t)
        return
    # 64-bit sources (I2F.S64, I2F.F64.U64) read a register pair; .F64 writes one.
    av = b.read_b64(a) if src_t in ("s64", "u64") else b.read_b32(a)
    if i.mod("F64"):
        t = b.tmp_f64()
        b.emit(f"cvt.{mode}.f64.{src_t} {t}, {av};")
        b.write_f64(dst, t)
        return
    t = b.tmp_f32()
    b.emit(f"cvt.{mode}.f32.{src_t} {t}, {av};")
    b.write_b32(dst, t)


@handler("F2I")
def _f2i(b: PtxBuilder, i: Instr) -> None:
    """Float to integer. With no rounding modifier F2I rounds to nearest even (ptxas emits
    F2I.NTZ for cvt.rni, F2I.TRUNC.NTZ for cvt.rzi, .FLOOR/.CEIL for rmi/rpi). The result
    saturates to the destination range and NaN gives 0, as PTX's cvt does. A sub-word result is
    sign- or zero-extended into the register."""
    _check_mods(i, {"F32", "F64", "S32", "U32", "S64", "U64", "S8", "U8", "S16", "U16", "TRUNC",
                    "FLOOR", "CEIL", "ROUND", "FTZ", "NTZ"})
    rnd = {"TRUNC": "rzi", "FLOOR": "rmi", "CEIL": "rpi", "ROUND": "rni"}
    mode = next((rnd[m] for m in i.mods if m in rnd), "rni")
    dst_t = next((m.lower() for m in i.mods if m in ("S32", "U32", "S64", "U64", "S8", "U8", "S16", "U16")),
                 "s32")
    ops = _drop_trailing_preds(i)
    dst, a = ops[0], ops[1]
    if i.mod("F64") or dst_t in ("s64", "u64"):
        # A double source (F2I.F64, register pair) or a 64-bit result (F2I.S64, written to a pair).
        # PTX has no .ftz for a double source.
        src = b.read_f64(a) if i.mod("F64") else b.read_f32(a)
        ftz = "" if i.mod("F64") else _ftz(i)
        if dst_t in ("s64", "u64"):
            t = b.tmp_b64()
            b.emit(f"cvt.{mode}{ftz}.{dst_t}.{'f64' if i.mod('F64') else 'f32'} {t}, {src};")
            b.write_b64(dst, t)
            return
        if dst_t not in ("s32", "u32"):
            raise LiftError(f"{i.key}: a sub-word result from a double is not modelled")
        t = b.tmp_b32()
        b.emit(f"cvt.{mode}.{dst_t}.f64 {t}, {src};")
        b.write_b32(dst, t)
        return
    t = b.tmp_b32()
    if dst_t in ("s32", "u32"):
        b.emit(f"cvt.{mode}{_ftz(i)}.{dst_t}.f32 {t}, {b.read_f32(a)};")
    else:
        h = b._fresh("h")
        b.emit(f"cvt.{mode}{_ftz(i)}.sat.{dst_t}.f32 {h}, {b.read_f32(a)};")
        b.emit(f"cvt.{'s32' if dst_t[0] == 's' else 'u32'}.{dst_t} {t}, {h};")
    b.write_b32(dst, t)


def _pack_dst(i: Instr) -> str:
    kinds = [m for m in i.mods if m in ("S8", "U8")]
    if len(kinds) != 1:
        raise LiftError(f"packed conversion to {kinds or 'an unmodelled type'}: {i}")
    return kinds[0].lower()


@handler("I2IP")
def _i2ip(b: PtxBuilder, i: Instr) -> None:
    """Two s32 values saturated to s8/u8 and packed: d = c[15:0] << 16 | sat(a) << 8 | sat(b)
    (PTX cvt.pack.sat.s8.s32.b32 d, a, b, c, which ptxas compiles to I2IP)."""
    _check_mods(i, {"S8", "U8", "S32", "SAT"})
    if not i.mod("SAT"):
        raise LiftError(f"I2IP without .SAT is not modelled: {i}")
    dst, a, c, rest = _drop_trailing_preds(i)[:4]
    t = b.tmp_b32()
    b.emit(f"cvt.pack.sat.{_pack_dst(i)}.s32.b32 {t}, {b.materialize(b.read_b32(a))}, "
           f"{b.materialize(b.read_b32(c))}, {b.materialize(b.read_b32(rest))};")
    b.write_b32(dst, t)


@handler("F2IP")
def _f2ip(b: PtxBuilder, i: Instr) -> None:
    """Two floats converted to s8/u8 and packed like I2IP. ptxas fuses cvt.rni.s32.f32 of two
    values feeding cvt.pack.sat.s8.s32.b32 into F2IP.S8.F32.NTZ, so it is lifted as exactly
    those: round each (to nearest unless a rounding modifier says otherwise), then pack."""
    _check_mods(i, {"S8", "U8", "F32", "NTZ", "FTZ", "TRUNC", "FLOOR", "CEIL"})
    rnd = {"TRUNC": "rzi", "FLOOR": "rmi", "CEIL": "rpi"}
    mode = next((rnd[m] for m in i.mods if m in rnd), "rni")
    dst, a, c, rest = _drop_trailing_preds(i)[:4]
    ints = []
    for src in (a, c):
        t = b.tmp_b32()
        b.emit(f"cvt.{mode}{_ftz(i)}.s32.f32 {t}, {b.read_f32(src)};")
        ints.append(t)
    out = b.tmp_b32()
    b.emit(f"cvt.pack.sat.{_pack_dst(i)}.s32.b32 {out}, {ints[0]}, {ints[1]}, "
           f"{b.materialize(b.read_b32(rest))};")
    b.write_b32(dst, out)


@handler("F2F")
def _f2f(b: PtxBuilder, i: Instr) -> None:
    """Float conversions between f16, f32 and f64. The f16 result occupies the low half of the
    destination. A narrowing conversion rounds as its modifier says (.RP up, .RM down, .RZ toward
    zero, none to nearest even): __float2half_ru and friends compile to F2F.F16.F32.RP etc."""
    _check_mods(i, {"F32", "F16", "F64", "FTZ", "RP", "RM", "RZ"})
    ops = _drop_trailing_preds(i)
    dst, a = ops[0], ops[1]
    rnd = next(({"RP": "rp", "RM": "rm", "RZ": "rz"}[m] for m in i.mods if m in ("RP", "RM", "RZ")), "rn")
    if i.mod("F64"):
        order = [m for m in i.mods if m in ("F32", "F16", "F64")]
        if order[:2] == ["F64", "F32"]:      # widen f32 -> f64 (exact)
            out = b.tmp_f64()
            b.emit(f"cvt.f64.f32 {out}, {b.read_f32(a)};")
            b.write_f64(dst, out)
            return
        if order[:2] == ["F32", "F64"]:      # narrow f64 -> f32
            out = b.tmp_f32()
            b.emit(f"cvt.{rnd}{_ftz(i)}.f32.f64 {out}, {b.read_f64(a)};")
            b.write_b32(dst, out)
            return
        raise LiftError(f"F2F form {i.key} is not modelled")
    mods = [m for m in i.mods if m in ("F32", "F16")]
    if mods == ["F16", "F32"]:  # F2F.F16.F32: narrow f32 -> f16
        h = b._fresh("h")
        b.emit(f"cvt.{rnd}{_ftz(i)}.f16.f32 {h}, {b.read_f32(a)};")
        t = b.tmp_b32()
        b.emit(f"cvt.u32.u16 {t}, {h};")
        b.write_b32(dst, t)
        return
    if mods == ["F32", "F16"]:  # F2F.F32.F16: widen f16 -> f32
        src = b.read_b32(a)
        h = b._fresh("h")
        b.emit(f"cvt.u16.u32 {h}, {src};")
        t = b.tmp_f32()
        b.emit(f"cvt.f32.f16 {t}, {h};")
        b.write_b32(dst, t)
        return
    raise LiftError(f"F2F form {i.key} is not modelled")


# -- memory ---------------------------------------------------------------------------------

LOAD_WIDTHS = {"U8": ("u8", 1), "S8": ("s8", 1), "U16": ("u16", 1), "S16": ("s16", 1),
               "32": ("u32", 1), "64": ("u32", 2), "128": ("u32", 4)}


def _order(i: Instr) -> str:
    """Memory-model qualifier for a load or store. `.STRONG.GPU`/`.STRONG.SYS` accesses are
    what ld/st.relaxed.<scope> (and the load half of ld.acquire and of volatile ld.cv) compile
    to; they must not become weak accesses, which a GPU may serve from a cache that another
    block's writes do not reach (AMD's per-CU caches are not coherent). Weak and unmarked
    accesses stay plain."""
    if not i.mod("STRONG"):
        return ""
    scope = "sys" if i.mod("SYS") else "cta" if i.mod("CTA") else "gpu"
    return f".relaxed.{scope}"


def _access_width(i: Instr) -> tuple[str, int]:
    for m in i.mods:
        if m in LOAD_WIDTHS:
            return LOAD_WIDTHS[m]
    return ("u32", 1)


@handler("LDG", "LD")
def _ldg(b: PtxBuilder, i: Instr) -> None:
    """Load. Emitted as a generic-space `ld`, which is what the SASS address means.

    SASS operates on addresses after ptxas folded `cvta.to.global` away, so the pointer is a
    generic address. A generic `ld` is therefore the faithful translation and is valid whatever
    window the address falls in, where `ld.global` would be undefined outside the global window.
    """
    _check_mods(i, set(LOAD_WIDTHS) | {"U", "ZD"})
    if i.mod("ZD"):
        raise LiftError("LDG.ZD (zero-detect predicate output) is not modelled")
    ops = _drop_trailing_preds(i)
    dst, mem = ops[0], ops[1]
    if not isinstance(mem, Mem):
        raise LiftError(f"{i.op} from {mem!r}")
    ptx_t, words = _access_width(i)
    addr = b.address(mem)
    if words == 1:
        t = b.tmp_b32()
        if ptx_t in ("u8", "s8", "u16", "s16"):
            b.emit(f"ld{_order(i)}.{ptx_t} {t}, [{addr}];")  # PTX widens sub-word loads to the reg size
        else:
            b.emit(f"ld{_order(i)}.u32 {t}, [{addr}];")
        b.write_b32(dst, t)
        return
    if not isinstance(dst, Reg):
        raise LiftError("wide load into a non-register")
    regs = [b.reg(dst.num + k) for k in range(words)]
    b.emit(f"ld{_order(i)}.v{words}.u32 {{{', '.join(regs)}}}, [{addr}];")


@handler("STG", "ST")
def _stg(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, set(LOAD_WIDTHS) | {"U"})
    ops = _drop_trailing_preds(i)
    mem, src = ops[0], ops[1]
    if not isinstance(mem, Mem):
        raise LiftError(f"{i.op} to {mem!r}")
    ptx_t, words = _access_width(i)
    addr = b.address(mem)
    if words == 1:
        val = b.read_b32(src)
        st_t = {"u8": "u8", "s8": "u8", "u16": "u16", "s16": "u16"}.get(ptx_t, "u32")
        if st_t != "u32":
            t = b._fresh("h" if st_t == "u16" else "c")
            b.emit(f"cvt.u{st_t[1:]}.u32 {t}, {val};")
            b.emit(f"st{_order(i)}.{st_t} [{addr}], {t};")
        else:
            b.emit(f"st{_order(i)}.u32 [{addr}], {val};")
        return
    if not isinstance(src, Reg):
        raise LiftError("wide store from a non-register")
    regs = [b.reg(src.num + k) for k in range(words)]
    b.emit(f"st{_order(i)}.v{words}.u32 [{addr}], {{{', '.join(regs)}}};")


# -- atomics --------------------------------------------------------------------------------

ATOMIC_OPS = {"ADD": "add", "MIN": "min", "MAX": "max", "AND": "and", "OR": "or", "XOR": "xor",
              "EXCH": "exch", "CAS": "cas", "INC": "inc", "DEC": "dec"}
ATOMIC_TYPES = {"F32": "f32", "F64": "f64", "F16x2": "f16x2", "S32": "s32", "U32": "u32",
                "S64": "s64", "U64": "u64", "64": "u64", "32": "u32", "128": None}
# Scope and ordering modifiers. They do not change the value a single kernel computes, but they
# do govern visibility to other threads, so dropping them is recorded.
ATOMIC_SCOPE = {"STRONG", "WEAK", "GPU", "CTA", "SYS", "VC", "E", "RN", "FTZ", "SPIN", "PRIVATE"}


def _atomic_space(op: str) -> str:
    return "shared" if op == "ATOMS" else "global"


@handler("ATOM", "ATOMG", "ATOMS", "RED", "REDS")
def _atomic(b: PtxBuilder, i: Instr) -> None:
    """Atomic read-modify-write, and the reduction form that returns nothing.

    SASS spells the returning form "ATOMG.E.ADD.STRONG.GPU Pout, Rdst, [addr], val" and the
    non-returning one "RED.E.ADD.F32... [addr], val". Scope and ordering modifiers are dropped,
    which does not change what one kernel computes but does relax cross-thread visibility.
    """
    unknown = [m for m in i.mods
               if m not in ATOMIC_OPS and m not in ATOMIC_TYPES and m not in ATOMIC_SCOPE]
    if unknown:
        raise LiftError(f"{i.key}: unhandled atomic modifier(s) {'.'.join(unknown)}")
    if i.mod("POPC"):
        raise LiftError(f"{i.key}: the warp-aggregated POPC form is not modelled")
    kind = next((ATOMIC_OPS[m] for m in i.mods if m in ATOMIC_OPS), None)
    if kind is None:
        raise LiftError(f"{i.key}: atomic operation not recognised")
    ptx_type = next((ATOMIC_TYPES[m] for m in i.mods if m in ATOMIC_TYPES), "u32")
    if ptx_type is None:
        raise LiftError(f"{i.key}: 128-bit atomics are not modelled")
    if kind in ("and", "or", "xor", "exch", "cas") and ptx_type in ("u32", "s32"):
        ptx_type = "b32"
    elif kind in ("and", "or", "xor", "exch", "cas") and ptx_type in ("u64", "s64"):
        ptx_type = "b64"
    space = _atomic_space(i.op)
    scope_dropped = [m for m in i.mods if m in ATOMIC_SCOPE and m not in ("E", "RN", "FTZ")]
    if scope_dropped:
        b.notes.append(f"{i.key}: scope/ordering modifiers {'.'.join(scope_dropped)} dropped; "
                       "cross-thread visibility is relaxed")
    ops = list(i.operands)
    returning = i.op not in ("RED", "REDS")
    dst = None
    if returning:
        if ops and isinstance(ops[0], Pred):
            ops.pop(0)          # the predicate output reports success; unused by ptxas here
        dst = ops.pop(0)
    mem = ops.pop(0) if ops else None
    if not isinstance(mem, Mem):
        raise LiftError(f"{i.key}: expected a memory operand, got {mem!r}")
    addr = b.shared_address(mem) if space == "shared" else b.address(mem)
    width = 64 if ptx_type in ("u64", "s64", "b64", "f64") else 32
    if kind == "cas":
        if len(ops) != 2:
            raise LiftError(f"{i.key}: CAS needs a compare and a value operand")
        cmp_v, val_v = (b.read_b64(o) if width == 64 else b.read_b32(o) for o in ops)
        out = b.tmp_b64() if width == 64 else b.tmp_b32()
        b.emit(f"atom.{space}.cas.{ptx_type} {out}, [{addr}], {cmp_v}, {val_v};")
    elif kind in ("inc", "dec"):
        val_v = b.read_b32(ops[0]) if ops else "0"
        out = b.tmp_b32()
        b.emit(f"atom.{space}.{kind}.u32 {out}, [{addr}], {val_v};")
    else:
        if not ops:
            raise LiftError(f"{i.key}: missing the value operand")
        src = ops[0]
        if ptx_type == "f32":
            val_v = b.read_f32(src)
            out = b.tmp_f32()
        elif ptx_type == "f64":
            val_v = b.read_f64(src)
            out = b.tmp_f64()
        elif width == 64:
            val_v = b.read_b64(src)
            out = b.tmp_b64()
        else:
            val_v = b.read_b32(src)
            out = b.tmp_b32()
        # The non-returning form is emitted as an atomic whose result is discarded: exactly
        # equivalent, and `atom` is implemented by more PTX consumers than `red` is.
        if ptx_type == "f16x2":
            if kind != "add":
                raise LiftError(f"{i.key}: f16x2 atomic {kind} is not modelled")
            # each half rounds to nearest without flushing subnormals (no .FTZ in SASS)
            kind = "add.noftz"
        b.emit(f"atom.{space}.{kind}.{ptx_type} {out}, [{addr}], {val_v};")
        if not returning:
            return
    if dst is not None:
        if width == 64:
            if ptx_type == "f64":
                b.write_f64(dst, out)
            else:
                b.write_b64(dst, out)
        else:
            b.write_b32(dst, out)


# -- warp communication ---------------------------------------------------------------------

@handler("LDL", "STL")
def _local_access(b: PtxBuilder, i: Instr) -> None:
    """Local-memory load and store: a thread's own frame, for spills and address-taken locals.

    The same shape as LDS/STS, against `.local` rather than `.shared`. ptxas emits the wide
    `.128` forms freely when storing a whole array, so the vector widths matter here.
    """
    _check_mods(i, set(LOAD_WIDTHS) | {"U", "ZD", "LU"})
    ops = _drop_trailing_preds(i)
    if len(ops) != 2:
        raise LiftError(f"{i.op} with {len(ops)} operands")
    ptx_t, words = _access_width(i)
    if i.op == "LDL":
        dst, mem = ops
        if not isinstance(mem, Mem):
            raise LiftError(f"LDL from {mem!r}")
        addr = b.local_address(mem)
        if words == 1:
            t = b.tmp_b32()
            load_t = ptx_t if ptx_t in ("u8", "s8", "u16", "s16") else "u32"
            b.emit(f"ld.local.{load_t} {t}, [{addr}];")
            b.write_b32(dst, t)
            return
        if not isinstance(dst, Reg):
            raise LiftError("wide local load into a non-register")
        regs = [b.reg(dst.num + k) for k in range(words)]
        b.emit(f"ld.local.v{words}.u32 {{{', '.join(regs)}}}, [{addr}];")
        return
    mem, src = ops
    if not isinstance(mem, Mem):
        raise LiftError(f"STL to {mem!r}")
    addr = b.local_address(mem)
    if words == 1:
        val = b.read_b32(src)
        store_t = ptx_t if ptx_t in ("u8", "s8", "u16", "s16") else "u32"
        b.emit(f"st.local.{store_t} [{addr}], {val};")
        return
    if not isinstance(src, Reg):
        raise LiftError("wide local store from a non-register")
    regs = [b.reg(src.num + k) for k in range(words)]
    b.emit(f"st.local.v{words}.u32 [{addr}], {{{', '.join(regs)}}};")


@handler("LDS", "STS")
def _shared_access(b: PtxBuilder, i: Instr) -> None:
    """Shared-memory load and store."""
    _check_mods(i, set(LOAD_WIDTHS) | {"U", "ZD"})
    ops = _drop_trailing_preds(i)
    if len(ops) != 2:
        raise LiftError(f"{i.op} with {len(ops)} operands")
    ptx_t, words = _access_width(i)
    if i.op == "LDS":
        dst, mem = ops
        if not isinstance(mem, Mem):
            raise LiftError(f"LDS from {mem!r}")
        addr = b.shared_address(mem)
        if words == 1:
            t = b.tmp_b32()
            load_t = ptx_t if ptx_t in ("u8", "s8", "u16", "s16") else "u32"
            b.emit(f"ld.shared.{load_t} {t}, [{addr}];")
            b.write_b32(dst, t)
            return
        if not isinstance(dst, Reg):
            raise LiftError("wide shared load into a non-register")
        regs = [b.reg(dst.num + k) for k in range(words)]
        b.emit(f"ld.shared.v{words}.u32 {{{', '.join(regs)}}}, [{addr}];")
        return
    mem, src = ops
    if not isinstance(mem, Mem):
        raise LiftError(f"STS to {mem!r}")
    addr = b.shared_address(mem)
    if words == 1:
        val = b.read_b32(src)
        st_t = {"u8": "u8", "s8": "u8", "u16": "u16", "s16": "u16"}.get(ptx_t, "u32")
        if st_t != "u32":
            tmp = b._fresh("h" if st_t == "u16" else "c")
            b.emit(f"cvt.u{st_t[1:]}.u32 {tmp}, {val};")
            b.emit(f"st.shared.{st_t} [{addr}], {tmp};")
        else:
            b.emit(f"st.shared.u32 [{addr}], {val};")
        return
    if not isinstance(src, Reg):
        raise LiftError("wide shared store from a non-register")
    regs = [b.reg(src.num + k) for k in range(words)]
    b.emit(f"st.shared.v{words}.u32 [{addr}], {{{', '.join(regs)}}};")


@handler("SHFL")
def _shfl(b: PtxBuilder, i: Instr) -> None:
    """Warp shuffle. SASS has no membermask operand; the full warp is assumed active."""
    modes = {"IDX": "idx", "UP": "up", "DOWN": "down", "BFLY": "bfly"}
    _check_mods(i, set(modes))
    mode = next((modes[m] for m in i.mods if m in modes), None)
    if mode is None:
        raise LiftError(f"SHFL without a mode: {i.key}")
    ops = list(i.operands)
    # SASS spells this "SHFL.BFLY Pout, Rdst, Rval, delta, bound": the predicate comes first.
    out_pred = ops.pop(0) if ops and isinstance(ops[0], Pred) else None
    dst = ops.pop(0)
    if len(ops) < 3:
        raise LiftError(f"SHFL with {len(ops)} sources: {i}")
    val, delta, bound = ops[0], ops[1], ops[2]
    t = b.tmp_b32()
    p = b.tmp_pred()
    b.emit(f"shfl.sync.{mode}.b32 {t}|{p}, {b.read_b32(val)}, {b.read_b32(delta)}, "
           f"{b.read_b32(bound)}, 0xffffffff;")
    b.notes.append("SHFL: lifted with a full 0xffffffff member mask (SASS carries no mask)")
    if out_pred is not None and out_pred.num != 7:
        b.write_pred(out_pred, p)
    b.write_b32(dst, t)


@handler("REDUX")
def _redux(b: PtxBuilder, i: Instr) -> None:
    """Warp-level reduction into a uniform register.

    ptxas uses it to collapse a warp's contributions before a single atomic. SASS carries no
    member mask, so the full warp is assumed active, as for SHFL and VOTE.
    """
    kinds = {"ADD": "add", "MIN": "min", "MAX": "max", "AND": "and", "OR": "or", "XOR": "xor"}
    _check_mods(i, set(kinds) | {"U32", "S32"})
    # A bare REDUX is the AND reduction: in a kernel using every atomic in turn, ptxas emits
    # REDUX.ADD-less POPC, REDUX.MAX.S32, REDUX.MIN.S32, REDUX.OR, REDUX, REDUX.XOR against
    # source order atomicAdd, Max, Min, Or, And, Xor, so the unmodified form is And.
    kind = next((kinds[m] for m in i.mods if m in kinds), "and")
    sfx = "s32" if i.mod("S32") else "u32"
    if kind in ("and", "or", "xor"):
        sfx = "b32"
    ops = _drop_trailing_preds(i)
    if len(ops) < 2:
        raise LiftError(f"REDUX with {len(ops)} operands")
    dst, src = ops[0], ops[1]
    b.notes.append("REDUX: lifted with a full 0xffffffff member mask (SASS carries no mask)")
    value = b.read_b32(src)
    if kind in ("and", "or", "xor"):
        # The bitwise reductions are lowered to a shuffle butterfly rather than emitted as
        # redux.sync, which fewer consumers implement for the .b32 forms. After five xor-indexed
        # exchanges every lane holds the whole warp's reduction, and bitwise operations are
        # associative and exact, so this is equivalent and not an approximation.
        acc = value
        for delta in (16, 8, 4, 2, 1):
            partner = b.tmp_b32()
            q = b.tmp_pred()
            b.emit(f"shfl.sync.bfly.b32 {partner}|{q}, {acc}, {delta}, 31, 0xffffffff;")
            nxt = b.tmp_b32()
            b.emit(f"{kind}.b32 {nxt}, {acc}, {partner};")
            acc = nxt
        b.write_b32(dst, acc)
        return
    t = b.tmp_b32()
    b.emit(f"redux.sync.{kind}.{sfx} {t}, {value}, 0xffffffff;")
    b.write_b32(dst, t)


@handler("VOTE", "VOTEU")
def _vote(b: PtxBuilder, i: Instr) -> None:
    """Warp vote: a register receives the ballot mask and a predicate the reduced result.

    SASS carries no member mask, so the full warp is assumed active, as for SHFL.
    """
    kinds = {"ANY": "any", "ALL": "all", "EQ": "uni"}
    _check_mods(i, set(kinds))
    kind = next((kinds[m] for m in i.mods if m in kinds), None)
    if kind is None:
        raise LiftError(f"{i.key}: vote kind not recognised")
    ops = list(i.operands)
    if len(ops) < 3:
        raise LiftError(f"{i.op} with {len(ops)} operands")
    dst_reg, dst_pred, src = ops[0], ops[1], ops[2]
    if not isinstance(src, Pred):
        raise LiftError(f"{i.op} without a predicate source")
    srcv = b.read_pred(src)
    b.notes.append(f"{i.op}: lifted with a full 0xffffffff member mask (SASS carries no mask)")
    if isinstance(dst_reg, (Reg, UReg)) and not dst_reg.is_zero:
        t = b.tmp_b32()
        b.emit(f"vote.sync.ballot.b32 {t}, {srcv}, 0xffffffff;")
        b.write_b32(dst_reg, t)
    if isinstance(dst_pred, Pred) and dst_pred.num != 7:
        q = b.tmp_pred()
        b.emit(f"vote.sync.{kind}.pred {q}, {srcv}, 0xffffffff;")
        b.write_pred(dst_pred, q)


# -- control flow ---------------------------------------------------------------------------

@handler("EXIT")
def _exit(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, set())
    if i.pred is not None and not i.pred.is_true:
        if i.pred.num == 7 and i.pred.negated:
            return
        b.emit(f"@{b.read_pred(i.pred)} bra {EXIT_LABEL};")
    else:
        b.emit(f"bra {EXIT_LABEL};")


@handler("BRA")
def _bra(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, {"U", "DIV", "CONV"})
    targets = [o for o in i.operands if isinstance(o, Label)]
    if i.mod("DIV"):
        # BRA.DIV mask, target: taken when some thread in `mask` is inactive (the warp has
        # diverged), the opposite test to BRA.CONV. ptxas guards warp-synchronous shuffles with it,
        # branching to a slow path that synchronises first; both paths compute the same values.
        masks = [o for o in i.operands if isinstance(o, (Reg, UReg, Imm))]
        if len(targets) != 1 or len(masks) != 1 or (i.pred is not None and not i.pred.is_true):
            raise LiftError(f"BRA.DIV form not modelled: {i}")
        active = b.tmp_b32()
        b.emit(f"activemask.b32 {active};")
        p = b.tmp_pred()
        b.emit(f"setp.ne.b32 {p}, {active}, {b.materialize(b.read_b32(masks[0]))};")
        b.emit(f"@{p} bra {b.label_name(targets[0].name)};")
        return
    if i.mod("CONV"):
        # BRA.CONV mask, target: taken when the threads in `mask` are all active, i.e. the warp
        # has converged. ptxas uses it as the fast path of __syncwarp() in relocatable code,
        # skipping a call to __cuda_sm70_warpsync; both paths end with the warp converged.
        masks = [o for o in i.operands if isinstance(o, (Reg, UReg, Imm))]
        if len(targets) != 1 or len(masks) != 1 or (i.pred is not None and not i.pred.is_true):
            raise LiftError(f"BRA.CONV form not modelled: {i}")
        active = b.tmp_b32()
        b.emit(f"activemask.b32 {active};")
        p = b.tmp_pred()
        b.emit(f"setp.eq.b32 {p}, {active}, {b.materialize(b.read_b32(masks[0]))};")
        b.emit(f"@{p} bra {b.label_name(targets[0].name)};")
        return
    if len(targets) != 1:
        raise LiftError(f"BRA with {len(targets)} label operands: {i}")
    label = b.label_name(targets[0].name)
    # A branch can carry its own predicate operand in addition to the instruction predicate,
    # as in "@!P1 BRA !P2, `(.L_x_5)"; both must hold for the branch to be taken.
    guards = [b.read_pred(o) for o in i.operands if isinstance(o, Pred) and not o.is_true]
    if i.pred is not None and not i.pred.is_true:
        if i.pred.num == 7 and i.pred.negated:
            return
        guards.insert(0, b.read_pred(i.pred))
    if any(isinstance(o, Pred) and o.num == 7 and o.negated for o in i.operands):
        return  # a !PT operand can never be true
    if not guards:
        b.emit(f"bra {label};")
        return
    combined = guards[0]
    for extra in guards[1:]:
        t = b.tmp_pred()
        b.emit(f"and.pred {t}, {combined}, {extra};")
        combined = t
    b.emit(f"@{combined} bra {label};")


_BYTE_SELECT = {"": 0, "B0": 0, "B1": 8, "B2": 16, "B3": 24}


@handler("P2R")
def _p2r(b: PtxBuilder, i: Instr) -> None:
    """Pack predicates into a general register: `P2R[.Bn] Rd, PR, Ra, mask`.

    Rd = (Ra & ~(mask << 8n)) | ((PR & mask) << 8n), where bit k of PR is Pk and bit 7 is PT
    (always 1). ptxas parks a single predicate as `P2R Rd, PR, RZ, 0x2` and tests it later with
    ISETP.NE; TensorRT's implicit-GEMM kernels park four with mask 0x78, two more in byte 1 with
    P2R.B1, save all eight with 0xff, and restore them with R2P.

    Evidence for the layout: p2r_spill validates a parked predicate end to end. Public ptxas
    (11.8 and 12.6) did not emit the byte-select forms or R2P for any kernel tried, but the
    TensorRT kernels that use them also clear parked predicates with LOP3 masks 0xffffff87 and
    0xffffe7ff, which are exactly bits 3-6 and bits 11-12: mask 0x78 in byte 0 and 0x18 in
    byte 1, the layout implemented here.
    """
    mods = [m for m in i.mods if m in _BYTE_SELECT]
    _check_mods(i, set(_BYTE_SELECT))
    shift = _BYTE_SELECT[mods[0]] if mods else 0
    ops = list(i.operands)
    if len(ops) != 4 or not isinstance(ops[1], PredFile) or not isinstance(ops[3], Imm):
        raise LiftError(f"P2R form not modelled: {i}")
    dst, _, base, mask = ops
    mask = int(mask.value) & 0xFFFFFFFF
    if mask & ~0xFF:
        raise LiftError(f"P2R mask {mask:#x} has bits beyond the eight predicate registers")
    acc = b.tmp_b32()
    b.emit(f"and.b32 {acc}, {b.read_b32(base)}, {~(mask << shift) & 0xFFFFFFFF:#x};")
    if mask & 0x80:  # PT reads as 1
        nxt = b.tmp_b32()
        b.emit(f"or.b32 {nxt}, {acc}, {0x80 << shift:#x};")
        acc = nxt
    for k in range(7):
        if mask >> k & 1:
            bit = b.tmp_b32()
            b.emit(f"selp.b32 {bit}, {1 << (k + shift):#x}, 0, {b.read_pred(Pred(k, False))};")
            nxt = b.tmp_b32()
            b.emit(f"or.b32 {nxt}, {acc}, {bit};")
            acc = nxt
    b.write_b32(dst, acc)


@handler("R2P")
def _r2p(b: PtxBuilder, i: Instr) -> None:
    """Unpack a general register into predicates: `R2P PR, Ra[.Bn], mask`. For every bit k of
    mask below 7, Pk = bit (8n + k) of Ra; bit 7 would be PT, which cannot be written. Without
    a mask, all of P0-P6 are written. The inverse of P2R, with the same layout (see there)."""
    _check_mods(i, set())
    ops = list(i.operands)
    if len(ops) not in (2, 3) or not isinstance(ops[0], PredFile) or not isinstance(ops[1], Reg):
        raise LiftError(f"R2P form not modelled: {i}")
    src = ops[1]
    if src.sel not in _BYTE_SELECT:
        raise LiftError(f"R2P source selector .{src.sel} is not modelled")
    shift = _BYTE_SELECT[src.sel]
    if len(ops) == 3:
        if not isinstance(ops[2], Imm):
            raise LiftError(f"R2P with a non-immediate mask: {i}")
        mask = int(ops[2].value) & 0xFF
    else:
        mask = 0x7F
    plain = Reg(src.num, src.size, False, False, False, "")
    value = b.materialize(b.read_b32(plain))
    for k in range(7):
        if mask >> k & 1:
            bit = b.tmp_b32()
            b.emit(f"and.b32 {bit}, {value}, {1 << (k + shift):#x};")
            p = b.tmp_pred()
            b.emit(f"setp.ne.u32 {p}, {bit}, 0;")
            b.write_pred(Pred(k, False), p)


@handler("R2UR")
def _r2ur(b: PtxBuilder, i: Instr) -> None:
    """Copy a vector register into a uniform register. ptxas emits it only for values that are
    the same in every thread of the warp (TensorRT's pointwise kernels move the stack pointer
    this way). Uniform registers are lifted as per-thread registers, so for such a value a plain
    copy gives every thread the same result."""
    _check_mods(i, set())
    ops = _drop_trailing_preds(i)
    if len(ops) != 2 or not isinstance(ops[0], UReg) or not isinstance(ops[1], Reg):
        raise LiftError(f"R2UR form not modelled: {i}")
    b.write_b32(ops[0], b.read_b32(ops[1]))


@handler("P2UR")
def _predicate_file_move(b: PtxBuilder, i: Instr) -> None:
    raise LiftError(
        f"{i.key}: moving predicates into a uniform register has not been seen in this project's "
        "kernels, so it is not validated or translated")


@handler("JMP", "JMX", "BRX", "RTT", "CALL.ABS")
def _indirect(b: PtxBuilder, i: Instr) -> None:
    raise LiftError(f"{i.key}: indirect and absolute control transfers are not implemented")


@handler("RET")
def _ret(b: PtxBuilder, i: Instr) -> None:
    """Return from an inlined subroutine.

    SASS returns with "RET.REL.NODEC Rn `(base)", jumping to base + Rn, where the caller had
    put the return offset in Rn. Inlining makes that indirection unnecessary: each call site
    gets its own copy of the body and its own continuation label.
    """
    if b.return_label is None:
        raise LiftError(f"{i.key} outside an inlined subroutine")
    if i.mod("ABS"):
        # RET.ABS.NODEC Rn off returns to Rn + off; only the LEPC protocol is modelled, where Rn
        # holds the LEPC's address and off reaches the instruction after the CALL.
        ops = [o for o in i.operands if not isinstance(o, Pred)]
        want = b.return_check
        if (want is None or len(ops) != 2 or not isinstance(ops[0], Reg) or not isinstance(ops[1], Imm)
                or ops[0].num != want[0] or want[1] is None or int(ops[1].value) != want[1]):
            # (for a call to another function, lift.py has also checked that Rn still holds the
            # return address that call passed in)
            raise LiftError(f"{i}: absolute return that is not to the instruction after the "
                            f"call whose LEPC set it (expected {want})")
    if i.pred is not None and not i.pred.is_true:
        if i.pred.num == 7 and i.pred.negated:
            return
        b.emit(f"@{b.read_pred(i.pred)} bra {b.return_label};")
    else:
        b.emit(f"bra {b.return_label};")


@handler("LEPC")
def _lepc(b: PtxBuilder, i: Instr) -> None:
    """LEPC Rn: the address of this instruction. lift.py's call inliner consumes it as the
    return address of the CALL that follows (returned to by RET.ABS.NODEC Rn off); any other use
    reaches this handler and is refused, since code addresses do not exist in PTX."""
    where = f"{i.addr:#x}"
    raise LiftError(f"LEPC at {where} other than as a call's return address is not implemented")


# -- asynchronous copies and tensor cores (TensorRT's xmma kernels) ----------------------------

_COPY_BYTES = {"128": 16, "64": 8, "32": 4}


@handler("LDGSTS")
def _ldgsts(b: PtxBuilder, i: Instr) -> None:
    """Asynchronous global-to-shared copy (PTX cp.async), done here as an ordinary copy: a
    synchronous copy is one valid schedule of an asynchronous one, so the LDGDEPBAR/DEPBAR that
    wait for it have nothing left to wait for.

    `LDGSTS [dst], [src], Pv`: Pv says whether the source is valid; if not, zeros are written
    (ptxas encodes cp.async's ignore-src this way, inverted). `.ZFILL` is how ptxas encodes
    src-size: it advances the source address by (size - src_size) mod size, and the copy takes
    the aligned `size` bytes at the source and zero-fills from byte size - (addr mod size) on.
    Both were derived from ptxas's output for cp.async and are checked by the async_copy kernel.
    """
    sizes = [m for m in i.mods if m in _COPY_BYTES]
    _check_mods(i, {"E", "BYPASS", "ZFILL", "LTC64B", "LTC128B", "LTC256B", "CONSTANT", *_COPY_BYTES})
    size = _COPY_BYTES[sizes[0]] if sizes else 4
    ops = list(i.operands)
    if len(ops) not in (2, 3) or not isinstance(ops[0], Mem) or not isinstance(ops[1], Mem):
        raise LiftError(f"LDGSTS form not modelled: {i}")
    valid = b.read_pred(ops[2]) if len(ops) == 3 else None
    dst, src = b.shared_address(ops[0]), b.address(ops[1])
    words = size // 4
    regs = [b.tmp_b32() for _ in range(words)]
    for r in regs:
        b.emit(f"mov.b32 {r}, 0;")
    vec = "" if words == 1 else f".v{words}"
    group = regs[0] if words == 1 else "{" + ", ".join(regs) + "}"
    if i.mod("ZFILL"):
        low = b.tmp_b64()
        b.emit(f"and.b64 {low}, {src}, {size - 1};")
        base = b.tmp_b64()
        b.emit(f"and.b64 {base}, {src}, {-size & 0xFFFFFFFFFFFFFFFF:#x};")
        src = base
    guard = f"@{valid} " if valid is not None else ""
    b.emit(f"{guard}ld.global{vec}.u32 {group}, [{src}];")
    if i.mod("ZFILL"):
        # keep the first size - (addr mod size) bytes, zero the rest
        keep = b.tmp_b32()
        low32 = b.tmp_b32()
        b.emit(f"cvt.u32.u64 {low32}, {low};")
        b.emit(f"sub.u32 {keep}, {size}, {low32};")
        for w, r in enumerate(regs):
            n = b.tmp_b32()
            b.emit(f"sub.u32 {n}, {keep}, {4 * w};")
            b.emit(f"min.s32 {n}, {n}, 4;")
            b.emit(f"max.s32 {n}, {n}, 0;")
            sh = b.tmp_b32()
            b.emit(f"shl.b32 {sh}, {n}, 3;")
            mask = b.tmp_b32()
            b.emit(f"shl.b32 {mask}, 1, {sh};")      # 1 << 32 is 0 in PTX, so 4 bytes give ~0
            b.emit(f"sub.u32 {mask}, {mask}, 1;")
            b.emit(f"and.b32 {r}, {r}, {mask};")
    b.emit(f"st.shared{vec}.u32 [{dst}], {group};")


@handler("LDGDEPBAR", "DEPBAR")
def _async_wait(b: PtxBuilder, i: Instr) -> None:
    """Commit and wait for asynchronous copies. LDGSTS is lifted as a synchronous copy, and PTX
    has no other outstanding asynchronous work here, so there is nothing to wait for."""
    return


_LDSM_COUNT = {"": 1, "1": 1, "2": 2, "4": 4}


@handler("LDSM")
def _ldsm(b: PtxBuilder, i: Instr) -> None:
    """Warp-collective load of 8x8 b16 matrices from shared memory (PTX ldmatrix): .M88 and the
    transposing .MT88, one, two or four matrices into consecutive registers."""
    _check_mods(i, {"16", "M88", "MT88", "1", "2", "4"})
    if not i.mod("16") or not (i.mod("M88") or i.mod("MT88")):
        raise LiftError(f"LDSM form not modelled: {i}")
    count = next((int(m) for m in i.mods if m in ("1", "2", "4")), 1)
    dst, mem = i.operands[0], i.operands[1]
    if not isinstance(dst, Reg) or not isinstance(mem, Mem):
        raise LiftError(f"LDSM form not modelled: {i}")
    addr = b.shared_address(mem)
    regs = [b.tmp_b32() for _ in range(count)]
    trans = ".trans" if i.mod("MT88") else ""
    b.emit(f"ldmatrix.sync.aligned.m8n8.x{count}{trans}.shared.b16 {{{', '.join(regs)}}}, [{addr}];")
    for k, r in enumerate(regs):
        b.write_b32(Reg(dst.num + k), r)


@handler("MOVM")
def _movm(b: PtxBuilder, i: Instr) -> None:
    """Warp-collective transpose of an 8x8 matrix of b16 (PTX movmatrix.m8n8.trans.b16).

    Lane t holds row t/4, columns 2(t%4) and 2(t%4)+1 of the source and receives the same
    positions of the transpose: element (2q+h, g) of the source, for g = t/4, q = t%4, h = 0, 1.
    That element sits in lane (2q+h)*4 + g/2, half g%2, so the lift is two index shuffles and a
    byte permute (ZLUDA has no movmatrix).
    """
    _check_mods(i, {"16", "MT88"})
    if not (i.mod("16") and i.mod("MT88")):
        raise LiftError(f"MOVM form not modelled: {i}")
    dst, src = _drop_trailing_preds(i)[:2]
    if not isinstance(dst, Reg) or not isinstance(src, Reg):
        raise LiftError(f"MOVM operands: {i}")
    val = b.materialize(b.read_b32(src))
    lane, g, q8, s0, s1, v0, v1, sel, out = (b.tmp_b32() for _ in range(9))
    odd = b.tmp_pred()
    b.emit(f"mov.u32 {lane}, %laneid;")
    b.emit(f"shr.u32 {g}, {lane}, 2;")
    b.emit(f"and.b32 {q8}, {lane}, 3;")
    b.emit(f"shl.b32 {q8}, {q8}, 3;")
    b.emit(f"shr.u32 {s0}, {g}, 1;")
    b.emit(f"add.u32 {s0}, {s0}, {q8};")
    b.emit(f"add.u32 {s1}, {s0}, 4;")
    b.emit(f"shfl.sync.idx.b32 {v0}, {val}, {s0}, 31, 0xffffffff;")
    b.emit(f"shfl.sync.idx.b32 {v1}, {val}, {s1}, 31, 0xffffffff;")
    b.emit(f"and.b32 {sel}, {g}, 1;")
    b.emit(f"setp.ne.u32 {odd}, {sel}, 0;")
    b.emit(f"selp.b32 {sel}, 0x7632, 0x5410, {odd};")
    b.emit(f"prmt.b32 {out}, {v0}, {v1}, {sel};")
    b.write_b32(dst, out)


def _fragment(b: PtxBuilder, op, count: int, layout: str = "") -> list[str]:
    """`count` consecutive registers starting at op, as one mma fragment (RZ gives zeros)."""
    if not isinstance(op, Reg):
        raise LiftError(f"mma operand {op!r}")
    if op.sel not in ("", layout):
        raise LiftError(f"mma operand {op} with layout .{op.sel}, expected .{layout or 'none'}")
    if op.is_zero:
        return [b.materialize("0") for _ in range(count)]
    return [b.materialize(b.read_b32(Reg(op.num + k))) for k in range(count)]


@handler("HMMA")
def _hmma(b: PtxBuilder, i: Instr) -> None:
    """Tensor-core f16/bf16 multiply-accumulate, D = A x B + C (PTX mma.sync m16n8k16, A row
    major, B column major). .F16 accumulates in f16x2 pairs, .F32 in f32; .BF16 inputs need .F32.
    The fragment registers map one to one onto PTX's fragment vectors."""
    _check_mods(i, {"16816", "F16", "F32", "BF16"})
    if not i.mod("16816"):
        raise LiftError(f"HMMA shape not modelled: {i}")
    if i.mod("BF16") and not i.mod("F32"):
        raise LiftError(f"bf16 HMMA without f32 accumulators: {i}")
    acc = "f32" if i.mod("F32") else "f16"
    ab = "bf16" if i.mod("BF16") else "f16"
    n_cd = 4 if acc == "f32" else 2
    dst, a, bb, c = _drop_trailing_preds(i)[:4]
    fa, fb, fc = _fragment(b, a, 4), _fragment(b, bb, 2), _fragment(b, c, n_cd)
    out = [b.tmp_b32() for _ in range(n_cd)]
    b.emit(f"mma.sync.aligned.m16n8k16.row.col.{acc}.{ab}.{ab}.{acc} "
           f"{{{', '.join(out)}}}, {{{', '.join(fa)}}}, {{{', '.join(fb)}}}, {{{', '.join(fc)}}};")
    for k, r in enumerate(out):
        b.write_b32(Reg(dst.num + k), r)


@handler("IMMA")
def _imma(b: PtxBuilder, i: Instr) -> None:
    """Tensor-core int8 multiply-accumulate into s32 (PTX mma.sync m16n8k32 .s8.s8, A .ROW,
    B .COL); .SAT saturates (satfinite)."""
    _check_mods(i, {"16832", "S8", "SAT"})
    if not i.mod("16832") or [m for m in i.mods if m == "S8"] != ["S8", "S8"]:
        raise LiftError(f"IMMA form not modelled: {i}")
    dst, a, bb, c = _drop_trailing_preds(i)[:4]
    fa, fb, fc = _fragment(b, a, 4, "ROW"), _fragment(b, bb, 2, "COL"), _fragment(b, c, 4)
    out = [b.tmp_b32() for _ in range(4)]
    sat = ".satfinite" if i.mod("SAT") else ""
    b.emit(f"mma.sync.aligned.m16n8k32.row.col{sat}.s32.s8.s8.s32 "
           f"{{{', '.join(out)}}}, {{{', '.join(fa)}}}, {{{', '.join(fb)}}}, {{{', '.join(fc)}}};")
    for k, r in enumerate(out):
        b.write_b32(Reg(dst.num + k), r)


@handler("NOP")
def _nop(b: PtxBuilder, i: Instr) -> None:
    return


@handler("BSSY", "BSYNC", "WARPSYNC", "YIELD")
def _reconverge(b: PtxBuilder, i: Instr) -> None:
    """Convergence-barrier bookkeeping.

    BSSY/BSYNC manage the hardware reconvergence stack that ptxas inserts to re-unify divergent
    warps. PTX has no equivalent: divergence and reconvergence are implicit in its control flow,
    and the consuming compiler (ZLUDA's LLVM AMDGPU backend here) re-derives them from the CFG.
    Dropping them is therefore correct for reducible control flow, which is what ptxas produces
    from structured CUDA. It would not be correct for a kernel whose warp-level algorithm depends
    on a specific reconvergence point, so the drop is recorded.
    """
    b.notes.append(f"{i.op}: convergence barrier dropped (reconvergence is implicit in PTX)")


@handler("BAR", "BARRIER", "MEMBAR")
def _barrier(b: PtxBuilder, i: Instr) -> None:
    _check_mods(i, {"SYNC", "SYNCALL", "ARV", "RED", "POPC", "AND", "OR", "DEFER_BLOCKING",
                    "GL", "SC", "CTA", "GPU", "SYS", "VC", "ALL"})
    if i.op in ("BAR", "BARRIER"):
        if i.mod("RED", "POPC"):
            raise LiftError(f"{i.key} (barrier with a reduction) is not modelled")
        b.emit("bar.sync 0;")
        return
    # MEMBAR.SC/.ALL at a scope: a fence at that scope (ZLUDA's PTX has membar, not fence)
    b.emit("membar.sys;" if i.mod("SYS") else "membar.cta;" if i.mod("CTA") else "membar.gl;")


@handler("ERRBAR")
def _errbar(b: PtxBuilder, i: Instr) -> None:
    """Error barrier that ptxas places inside a fence sequence; no effect on values."""
    return


@handler("CCTL")
def _cctl(b: PtxBuilder, i: Instr) -> None:
    """Cache control. CCTL.IVALL invalidates the L1 cache: ptxas emits it for the acquire half of
    ld.acquire.gpu and fence.acq_rel.gpu, so it is lifted as a GPU-scope fence, which on AMD
    also invalidates the per-CU caches. CCTL.E.PF1/PF2 prefetch (prefetch.global.L1/L2) and are
    hints. Other forms (write-back, per-line invalidation) are not modelled."""
    _check_mods(i, {"IVALL", "E", "PF1", "PF2"})
    if i.mod("IVALL"):
        b.emit("membar.gl;")
    elif not (i.mod("PF1") or i.mod("PF2")):
        raise LiftError(f"CCTL form not modelled: {i}")


# The uniform datapath duplicates the vector instructions on uniform registers (UR*). The
# operations are the same; only the register file differs, and the operand readers already
# handle both. Validation covers these through kernels where ptxas uses the uniform path.
UNIFORM_ALIASES = {
    "UMOV": "MOV", "UIADD3": "IADD3", "UIMAD": "IMAD", "ULOP3": "LOP3", "USHF": "SHF",
    "UPRMT": "PRMT", "UISETP": "ISETP", "USEL": "SEL", "ULEA": "LEA", "UIMNMX": "IMNMX",
    "UF2FP": "F2FP", "UHADD2": "HADD2", "UFLO": "FLO", "UPOPC": "POPC", "UBREV": "BREV", "UCLEA": "LEA", "UPLOP3": "PLOP3",
}
for _u, _v in UNIFORM_ALIASES.items():
    if _v in HANDLERS:
        HANDLERS[_u] = HANDLERS[_v]


def lift_instruction(b: PtxBuilder, i: Instr) -> None:
    """Translate one instruction, honouring any instruction-level predicate."""
    h = HANDLERS.get(i.op)
    if h is None:
        raise LiftError(f"opcode {i.op} (in {i}) is not implemented")
    # Branch-like handlers consume their own predicate; everything else gets a guard.
    if i.op in ("EXIT", "BRA"):
        h(b, i)
        return
    if i.pred is not None and i.pred.num == 7 and i.pred.negated:
        return  # @!PT never executes
    # Materialise the guard before the handler runs, so that reading it (which for a negated
    # predicate emits a not.pred) is itself unpredicated and precedes its uses.
    guard = None
    if i.pred is not None and not i.pred.is_true:
        guard = b.read_pred(i.pred)
    first = len(b.body)
    # the x of `FMUL.RZ y, x, 1/2pi` feeding a MUFU.SIN/COS, saved before the FMUL may
    # overwrite it (see lift._trig_sources)
    for fmul_id, x in b.trig_sources.values():
        if fmul_id == id(i) and fmul_id not in b.trig_saved:
            keep = b.tmp_f32()
            b.emit(f"mov.f32 {keep}, {b.read_f32(x)};")
            b.trig_saved[fmul_id] = keep
    h(b, i)
    _guard_predicate(b, guard, first)


def implemented_opcodes() -> list[str]:
    return sorted(HANDLERS)
