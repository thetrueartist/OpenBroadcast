"""PTX emission helpers: an untyped register file with typed views.

The central design decision of this lifter. SASS registers are untyped 32-bit slots; the same
R5 may hold an integer, a float, half of a 64-bit address or a packed f16x2 at different points.
Lifting to a typed IR (LLVM, as NVLift and CuLifter do) therefore needs register type recovery,
which CuLifter solves with constraint propagation and conflict detection.

PTX does not need that, because PTX instructions carry their own type while `.b32` registers do
not. So every SASS register becomes one PTX `.b32` register held for the whole kernel, and each
instruction creates short-lived typed temporaries around it:

    FFMA R9, R2, c[0x0][0x17c], R5
        mov.b32  %f1, %r2;          // bit-reinterpret, free
        mov.b32  %f2, %rp7;
        mov.b32  %f3, %r5;
        fma.rn.f32 %f4, %f1, %f2, %f3;
        mov.b32  %r9, %f4;          // bit-reinterpret back

`mov.b32` between a `.b32` and a `.f32` register is a bit copy, so the round trip is exact and
costs nothing after the backend's copy propagation. 64-bit values use PTX's register-pair moves
(`mov.b64 %rd1, {%r2,%r3}`), which is exactly how SASS names an aligned pair as `R2.64`.

Constant-bank reads resolve through the parameter layout taken from the cubin's own `.nv.info`
(toolchain.ParamLayout), so no parameter offset is hardcoded per architecture.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

from .sassir import Const, ConstIdx, HalfPair, Imm, Mem, Pred, Reg, SReg, UReg
from .toolchain import ParamLayout

# Constant bank 0 slots that are not kernel parameters. Offsets are stable across sm_7x/8x.
BANK0_SPECIAL = {
    0x00: "%ntid.x", 0x04: "%ntid.y", 0x08: "%ntid.z",
    0x0C: "%nctaid.x", 0x10: "%nctaid.y", 0x14: "%nctaid.z",
}

#: Bank 0 offsets 0x18 and 0x1C are taken to hold the base of the generic address window for
#: shared memory: the 64-bit value ptxas adds to a shared offset to make a generic pointer,
#: which is what `cvta.shared.u64` does in PTX.
#:
#: This is not documented. For a pointer whose space is only known at run time, NVIDIA's PTX
#: for the same source uses `cvta.shared.u64`, and the SASS only uses this constant as a 64-bit
#: add onto a shared address. The test kernels that depend on it give bit-identical results.
#:
#: The lift uses `cvta.shared.u64` of the kernel's shared array, split into low and high words,
#: so no runtime value from the driver is needed.
SHARED_WINDOW_BASE = {0x18: "lo", 0x1C: "hi"}
#: The stack pointer slot. Reads as the frame size for a kernel with a local frame (see
#: _read_const32) and as zero otherwise.
STACK_POINTER = 0x28
#: Slots read as zero: the stack pointer for kernels without a local frame, and the global
#: memory descriptor ptxas loads into UR4 (descriptor-form addressing is refused).
BANK0_ZERO = {0x28, 0x118, 0x11C}

SREG_MAP = {
    "SR_TID.X": "%tid.x", "SR_TID.Y": "%tid.y", "SR_TID.Z": "%tid.z",
    "SR_CTAID.X": "%ctaid.x", "SR_CTAID.Y": "%ctaid.y", "SR_CTAID.Z": "%ctaid.z",
    "SR_LANEID": "%laneid", "SR_WARPID": "%warpid", "SR_NTID.X": "%ntid.x",
    "SR_NTID.Y": "%ntid.y", "SR_NTID.Z": "%ntid.z", "SR_EQMASK": "%lanemask_eq",
    "SR_LTMASK": "%lanemask_lt", "SR_LEMASK": "%lanemask_le", "SR_GTMASK": "%lanemask_gt",
    "SR_GEMASK": "%lanemask_ge", "SR_SMID": "%smid", "SR_VIRTID": "%nsmid",
    # clock64() reads the 64-bit counter as two halves; PTX exposes it as one 64-bit register,
    # so the halves are taken from it by shifting. CS2R.64 reads both at once.
    "SR_CLOCKLO": "%clock", "SR_CLOCKHI": "%clock_hi", "SR_CLOCK": "%clock",
    "SR_GLOBALTIMERLO": "%globaltimer_lo", "SR_GLOBALTIMERHI": "%globaltimer_hi",
}

#: Special registers that PTX only exposes as one 64-bit value, so a 32-bit SASS read of the
#: high or low half has to be taken from it. Maps the SASS name to (ptx 64-bit reg, shift).
SREG_HALVES = {
    "SR_CLOCKLO": ("%clock64", 0), "SR_CLOCKHI": ("%clock64", 32),
    "SR_GLOBALTIMERLO": ("%globaltimer", 0), "SR_GLOBALTIMERHI": ("%globaltimer", 32),
}


class LiftError(NotImplementedError):
    """An instruction or operand form the lifter does not implement.

    Raised rather than guessed: a wrong guess about undocumented SASS semantics produces a kernel
    that silently computes the wrong answer, which is worse than a refusal to translate.
    """


def f32_literal(value: float) -> str:
    """PTX hexadecimal float literal, so the bit pattern survives exactly."""
    return "0f%08X" % struct.unpack("<I", struct.pack("<f", value))[0]


def f64_literal(value: float) -> str:
    """PTX hexadecimal double literal, so the bit pattern survives exactly."""
    return "0d%016X" % struct.unpack("<Q", struct.pack("<d", value))[0]


def f16x2_split(bits: int) -> tuple[int, int]:
    return bits & 0xFFFF, (bits >> 16) & 0xFFFF


@dataclass
class PtxBuilder:
    kernel: str
    layout: ParamLayout
    body: list[str] = field(default_factory=list)
    _counts: dict[str, int] = field(default_factory=dict)
    used_regs: set[int] = field(default_factory=set)
    used_upairs: set[int] = field(default_factory=set)
    used_preds: set[int] = field(default_factory=set)
    used_upreds: set[int] = field(default_factory=set)
    param_chunks: dict[int, str] = field(default_factory=dict)  # byte offset -> %pr name
    notes: list[str] = field(default_factory=list)
    shared_symbol: str | None = None  # name of the .shared array this kernel declares
    #: Parameters read with a register index (LDC c[0x0][Rn+off]): offset within the parameter
    #: block -> (.local copy symbol, parameter's offset, size). Filled in by lift.lift_kernel.
    #: (symbol, bytes) of the .local copy of the parameter block, for register-indexed LDC
    indexed_block: tuple | None = None
    #: Set when the kernel's division slow path is replaced by div.rn: FCHK then always selects it.
    fchk_takes_slow_path: bool = False
    local_symbol: str | None = None   # name of the .local frame this kernel declares
    local_bytes: int = 0              # size of that frame, needed to model the stack pointer
    #: Cached (low, high) words of the shared generic-window base, see _shared_window_half.
    _shared_window: tuple[str, str] | None = None
    label_prefix: str = ""            # distinguishes the labels of each inlined instance
    return_label: str | None = None   # where a RET inside an inlined subroutine branches to
    #: (register, offset) an inlined subroutine must return through: RET.ABS.NODEC Rn off,
    #: where the caller's LEPC put its own address in Rn
    return_check: tuple | None = None
    #: MUFU.SIN/COS whose argument is `FMUL.RZ x, 1/2pi` in the same block:
    #: id(MUFU) -> (id(FMUL), x), so the pair is lifted as PTX's sin/cos.approx of x
    trig_sources: dict = field(default_factory=dict)
    #: id(FMUL) -> the temporary holding x as it was at that FMUL
    trig_saved: dict = field(default_factory=dict)

    # -- naming ---------------------------------------------------------------------------
    def _fresh(self, kind: str) -> str:
        n = self._counts.get(kind, 0)
        self._counts[kind] = n + 1
        return f"%{kind}{n}"

    def tmp_f32(self) -> str:
        return self._fresh("f")

    def tmp_f64(self) -> str:
        return self._fresh("fd")

    def tmp_b32(self) -> str:
        return self._fresh("t")

    def tmp_b64(self) -> str:
        return self._fresh("rd")

    def tmp_pred(self) -> str:
        return self._fresh("q")

    def fresh_label(self, stem: str = "skip") -> str:
        n = self._counts.get("$lbl", 0)
        self._counts["$lbl"] = n + 1
        return f"$L_{stem}_{n}"

    def emit(self, line: str) -> None:
        self.body.append("\t" + line)

    def comment(self, text: str) -> None:
        self.body.append("\t// " + text)

    def label(self, name: str) -> None:
        self.body.append(self.label_name(name) + ":")

    def label_name(self, name: str) -> str:
        clean = name.replace(".", "L_").replace("$", "S_")
        return f"{self.label_prefix}{clean}"

    # -- register file --------------------------------------------------------------------
    def reg(self, num: int) -> str:
        self.used_regs.add(num)
        return f"%r{num}"

    def ureg(self, num: int) -> str:
        self.used_upairs.add(num)
        return f"%ur{num}"

    def predicate(self, num: int, uniform: bool = False) -> str:
        """Uniform predicates (UP0..UP6) are a separate register file from P0..P6."""
        if uniform:
            self.used_upreds.add(num)
            return f"%upp{num}"
        self.used_preds.add(num)
        return f"%p{num}"

    # -- reads ----------------------------------------------------------------------------
    def read_b32(self, op) -> str:
        """A 32-bit value as a PTX operand usable where a .b32/.u32/.s32 source is expected."""
        if isinstance(op, Reg):
            if op.sel:
                raise LiftError(f"sub-word selector .{op.sel} on a 32-bit read of {op}")
            if op.is_zero:
                base = "0"
            else:
                base = self.reg(op.num)
            if op.invert:
                t = self.tmp_b32()
                self.emit(f"not.b32 {t}, {base};")
                base = t
            if op.neg:
                t = self.tmp_b32()
                self.emit(f"neg.s32 {t}, {base};")
                base = t
            if op.absolute:
                t = self.tmp_b32()
                self.emit(f"abs.s32 {t}, {base};")
                base = t
            return base
        if isinstance(op, UReg):
            if op.is_zero:
                base = "0"
            else:
                base = self.ureg(op.num)
            if op.invert:
                t = self.tmp_b32()
                self.emit(f"not.b32 {t}, {base};")
                base = t
            if op.neg:
                t = self.tmp_b32()
                self.emit(f"neg.s32 {t}, {base};")
                base = t
            return base
        if isinstance(op, Imm):
            if op.is_float:
                return f32_literal(op.value)
            return str(op.value & 0xFFFFFFFF if op.value >= 0 else op.value)
        if isinstance(op, Const):
            if op.sel:
                raise LiftError(f"half-word selector on a 32-bit read of {op}")
            base = self._read_const32(op)
            if op.neg:
                t = self.tmp_b32()
                self.emit(f"neg.s32 {t}, {base};")
                base = t
            return base
        if isinstance(op, SReg):
            name = SREG_MAP.get(op.name)
            if name is None:
                raise LiftError(f"special register {op.name}")
            t = self.tmp_b32()
            self.emit(f"mov.u32 {t}, {name};")
            return t
        raise LiftError(f"32-bit read of {op!r}")

    def _shared_window_half(self, half: str) -> str:
        """The low or high word of the generic-window base for shared memory.

        See SHARED_WINDOW_BASE. The base is the generic address the shared array starts at, so
        it is produced with `cvta.shared.u64` rather than read from anywhere.
        """
        if not self.shared_symbol:
            raise LiftError(
                "the kernel reads the shared-memory generic window base at c[0x0][0x18] but "
                "declares no shared memory, so there is no symbol to take the base of")
        if self._shared_window is None:
            addr, generic = self.tmp_b64(), self.tmp_b64()
            self.emit(f"mov.u64 {addr}, {self.shared_symbol};")
            self.emit(f"cvta.shared.u64 {generic}, {addr};")
            lo, hi = self.tmp_b32(), self.tmp_b32()
            self.emit(f"cvt.u32.u64 {lo}, {generic};")
            shifted = self.tmp_b64()
            self.emit(f"shr.u64 {shifted}, {generic}, 32;")
            self.emit(f"cvt.u32.u64 {hi}, {shifted};")
            self._shared_window = (lo, hi)
        return self._shared_window[0 if half == "lo" else 1]

    def _read_const32(self, op: Const) -> str:
        if op.bank == 2:
            return self._read_bank2(op.offset)
        if op.bank == 3:
            return self._read_bank3(op.offset)
        if op.bank == 4:
            return self._read_bank4(op.offset)
        if op.bank != 0:
            raise LiftError(f"constant bank {op.bank:#x} (only banks 0, 2, 3 and 4 are modelled)")
        off = op.offset
        if off in BANK0_SPECIAL:
            t = self.tmp_b32()
            self.emit(f"mov.u32 {t}, {BANK0_SPECIAL[off]};")
            return t
        if off in SHARED_WINDOW_BASE:
            return self._shared_window_half(SHARED_WINDOW_BASE[off])
        if off == STACK_POINTER and self.local_symbol:
            # c[0x0][0x28] is the stack pointer, and the stack grows downward. ptxas emits
            #     IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28]
            #     IADD3 R1, R1, -<frame size>, RZ
            # and then addresses locals as R1 plus a positive offset. Reading the slot as the
            # frame size makes R1 zero after the subtraction, so R1-based addresses become
            # offsets into the frame, which local_address() adds to the `.local` array.
            # Reading it as zero would make R1 negative.
            return str(self.local_bytes)
        if off in BANK0_ZERO:
            return "0"
        base = self.layout.cbank_base
        if base and base <= off < base + max(self.layout.total_size, 0) + 4:
            chunk = self.param_chunks.get(off)
            if chunk is None:
                raise LiftError(f"parameter read at c[0x0][{off:#x}] is not 4-byte aligned "
                                "within the parameter block")
            return chunk
        raise LiftError(f"constant bank read c[0x0][{off:#x}] outside the parameter block")

    def _module(self):
        module = getattr(self.layout, "module", None)
        if module is None:
            raise LiftError("the kernel reads module data, but the image's symbols were not given")
        return module

    def _read_bank3(self, off: int) -> str:
        """c[0x3][off]: a __constant__ variable. It is read from the module's own .const variable
        of the same name, not folded into an immediate, because the host may rewrite it
        (cuModuleGetGlobal + a copy) after the module is loaded."""
        d = self._module().bank3_symbol(off)
        if d is None or off % 4 or off + 4 > d.offset + d.size:
            raise LiftError(f"c[0x3][{off:#x}] is not inside a __constant__ variable of the module")
        t = self.tmp_b32()
        self.emit(f"ld.const.b32 {t}, [{d.name}+{off - d.offset}];")
        return t

    def _read_bank4(self, off: int) -> str:
        """c[0x4][off]: half of a relocated 64-bit address of a __device__ variable."""
        bank4 = self._module().bank4
        if off in bank4:
            half, (name, addend) = "lo", bank4[off]
        elif off - 4 in bank4:
            half, (name, addend) = "hi", bank4[off - 4]
        else:
            raise LiftError(f"c[0x4][{off:#x}] holds no address relocation this lifter models")
        raw, addr = self.tmp_b64(), self.tmp_b64()
        self.emit(f"mov.u64 {raw}, {name};")
        self.emit(f"cvta.global.u64 {addr}, {raw};")
        if addend:
            t = self.tmp_b64()
            self.emit(f"add.s64 {t}, {addr}, {addend};")
            addr = t
        out = self.tmp_b32()
        if half == "lo":
            self.emit(f"cvt.u32.u64 {out}, {addr};")
        else:
            t = self.tmp_b64()
            self.emit(f"shr.u64 {t}, {addr}, 32;")
            self.emit(f"cvt.u32.u64 {out}, {t};")
        return out

    def _read_bank2(self, off: int) -> str:
        """c[0x2][off]: a constant ptxas placed in the kernel's own `.nv.constant2` section. It
        is fixed data in the cubin, so the value is emitted as an immediate."""
        data = self.layout.bank2
        if self.layout.bank2_relocated:
            raise LiftError("constant bank 0x2 is relocated: its values are only known after linking")
        if off % 4 or off + 4 > len(data):
            raise LiftError(f"c[0x2][{off:#x}] is outside the kernel's {len(data)}-byte constant bank 2")
        t = self.tmp_b32()
        self.emit(f"mov.b32 {t}, 0x{int.from_bytes(data[off:off + 4], 'little'):08X};")
        return t

    def read_f32(self, op) -> str:
        """A 32-bit value viewed as .f32, applying float negate/abs modifiers.

        An immediate in a float instruction is the VALUE, not a bit pattern. nvdisasm prints a
        float immediate as a decimal when it has a fraction and as a hex integer when the float
        happens to be integral, so `FADD R0, R2, -0x1` adds -1.0 and `FADD R0, R2, 0x64` adds
        100.0. Reinterpreting those as bit patterns silently turns every integral float constant
        into a subnormal or a NaN, which differential fuzzing found as
        `truncf(ceilf(-1.0f + b))` returning NaN. Integer instructions that happen to operate on
        float bits, such as `IADD3 R6, R9, 0xffffffe, RZ`, go through read_b32 and are unaffected.
        """
        if isinstance(op, Imm) and op.is_float:
            return f32_literal(op.value)
        if isinstance(op, Imm):
            return f32_literal(float(op.value))
        plain = _strip_float_mods(op)
        bits = self.read_b32(plain)
        f = self.tmp_f32()
        self.emit(f"mov.b32 {f}, {bits};")
        neg = getattr(op, "neg", False)
        absolute = getattr(op, "absolute", False)
        if absolute:
            t = self.tmp_f32()
            self.emit(f"abs.f32 {t}, {f};")
            f = t
        if neg:
            t = self.tmp_f32()
            self.emit(f"neg.f32 {t}, {f};")
            f = t
        return f

    # Half-word swizzles select which 16-bit lane(s) a packed operand supplies. Implemented as a
    # byte permute: each selector nibble picks a source byte, low nibble first.
    SWIZZLE_PRMT = {"H0_H1": None, "": None, "H0_H0": 0x1010, "H1_H1": 0x3232, "H1_H0": 0x1032}

    def read_f16x2(self, op) -> str:
        """A packed f16x2 operand with its swizzle and per-lane negation applied."""
        if isinstance(op, HalfPair):
            # PTX's f16x2 instructions take registers only, so the pair goes through a move.
            return self.materialize(f"{_f16_bits(op.lo) | (_f16_bits(op.hi) << 16):#010x}")
        if isinstance(op, Imm):
            raise LiftError(
                f"single immediate {op} in a packed-half instruction: only the two-value form "
                "has been established, so this is not translated")
        plain = _strip_float_mods(op)
        if isinstance(plain, Reg):
            plain = Reg(plain.num, plain.size, False, False, plain.invert, "")
        elif isinstance(plain, Const):
            plain = Const(plain.bank, plain.offset, plain.size, False, False)
        value = self.read_b32(plain)   # the swizzle (op.sel) is applied below
        sel = getattr(op, "sel", "")
        if sel not in self.SWIZZLE_PRMT:
            raise LiftError(f"half-word selector .{sel} is not modelled")
        prmt = self.SWIZZLE_PRMT[sel]
        if prmt is not None:
            t = self.tmp_b32()
            self.emit(f"prmt.b32 {t}, {value}, 0, {prmt:#x};")
            value = t
        if getattr(op, "absolute", False):
            t = self.tmp_b32()
            self.emit(f"abs.f16x2 {t}, {value};")
            value = t
        if getattr(op, "neg", False):
            t = self.tmp_b32()
            self.emit(f"neg.f16x2 {t}, {value};")
            value = t
        return value

    def materialize(self, value: str) -> str:
        """Force an operand into a register.

        Some PTX consumers accept only registers where the ISA also permits an immediate, so
        instructions whose portability depends on it (lop3) route their sources through here.
        """
        if value.startswith("%"):
            return value
        t = self.tmp_b32()
        self.emit(f"mov.b32 {t}, {value};")
        return t

    def read_f16_lane_as_f32(self, op, lane: int) -> str:
        """One 16-bit lane of a packed operand, widened to f32.

        Widening f16 to f32 is exact, so a comparison done on the widened values is identical to
        the half-precision comparison, which is what lets the half compare instructions lower to
        ordinary f32 predicates.
        """
        packed = self.read_f16x2(_without_float_mods(op))
        if lane:
            sh = self.tmp_b32()
            self.emit(f"shr.u32 {sh}, {packed}, 16;")
            packed = sh
        h = self._fresh("h")
        self.emit(f"cvt.u16.u32 {h}, {packed};")
        f = self.tmp_f32()
        self.emit(f"cvt.f32.f16 {f}, {h};")
        if getattr(op, "absolute", False):
            t = self.tmp_f32()
            self.emit(f"abs.f32 {t}, {f};")
            f = t
        if getattr(op, "neg", False):
            t = self.tmp_f32()
            self.emit(f"neg.f32 {t}, {f};")
            f = t
        return f

    def read_f16_lane0_as_f32(self, op) -> str:
        """Lane 0 of a packed operand, widened to f32. Used by the `.F32` half instructions."""
        packed = self.read_f16x2(_without_float_mods(op))
        h = self._fresh("h")
        self.emit(f"cvt.u16.u32 {h}, {packed};")
        f = self.tmp_f32()
        self.emit(f"cvt.f32.f16 {f}, {h};")
        if getattr(op, "absolute", False):
            t = self.tmp_f32()
            self.emit(f"abs.f32 {t}, {f};")
            f = t
        if getattr(op, "neg", False):
            t = self.tmp_f32()
            self.emit(f"neg.f32 {t}, {f};")
            f = t
        return f

    def read_f64(self, op) -> str:
        """A 64-bit value viewed as .f64. Register operands name an aligned pair, as for b64.

        An immediate follows the same rule as f32: it is the value, so `DADD R2, R2, -0x1`
        subtracts 1.0.
        """
        if isinstance(op, Imm):
            return f64_literal(float(op.value))
        plain = _strip_float_mods(op)
        bits = self.read_b64(plain)
        fd = self.tmp_f64()
        self.emit(f"mov.b64 {fd}, {bits};")
        if getattr(op, "absolute", False):
            t = self.tmp_f64()
            self.emit(f"abs.f64 {t}, {fd};")
            fd = t
        if getattr(op, "neg", False):
            t = self.tmp_f64()
            self.emit(f"neg.f64 {t}, {fd};")
            fd = t
        return fd

    def write_f64(self, dst, src_fd: str) -> None:
        rd = self.tmp_b64()
        self.emit(f"mov.b64 {rd}, {src_fd};")
        self.write_b64(dst, rd)

    def read_b64(self, op) -> str:
        """A 64-bit value: an aligned SASS register pair, a uniform pair or 8 bytes of params."""
        rd = self.tmp_b64()
        if isinstance(op, Reg):
            if op.is_zero:
                self.emit(f"mov.u64 {rd}, 0;")
                return rd
            lo, hi = self.reg(op.num), self.reg(op.num + 1)
            self.emit(f"mov.b64 {rd}, {{{lo}, {hi}}};")
            return rd
        if isinstance(op, UReg):
            if op.is_zero:
                self.emit(f"mov.u64 {rd}, 0;")
                return rd
            lo, hi = self.ureg(op.num), self.ureg(op.num + 1)
            self.emit(f"mov.b64 {rd}, {{{lo}, {hi}}};")
            return rd
        if isinstance(op, Const):
            if op.offset in BANK0_ZERO:
                self.emit(f"mov.u64 {rd}, 0;")
                return rd
            lo = self._read_const32(Const(op.bank, op.offset))
            hi = self._read_const32(Const(op.bank, op.offset + 4))
            self.emit(f"mov.b64 {rd}, {{{lo}, {hi}}};")
            return rd
        if isinstance(op, Imm):
            self.emit(f"mov.u64 {rd}, {op.value};")
            return rd
        raise LiftError(f"64-bit read of {op!r}")

    def read_pred(self, op: Pred) -> str:
        if op.num == 7:  # PT / !PT (and the uniform equivalents)
            p = self.tmp_pred()
            self.emit(f"setp.eq.u32 {p}, {0 if op.negated else 1}, 1;")
            return p
        base = self.predicate(op.num, op.uniform)
        if op.negated:
            p = self.tmp_pred()
            self.emit(f"not.pred {p}, {base};")
            return p
        return base

    # -- writes ---------------------------------------------------------------------------
    def write_b32(self, dst, src: str) -> None:
        if not isinstance(dst, (Reg, UReg)):
            raise LiftError(f"32-bit write to {dst!r}")
        if isinstance(dst, Reg):
            if dst.is_zero:
                return  # writes to RZ are discarded
            self.emit(f"mov.b32 {self.reg(dst.num)}, {src};")
        else:
            if dst.is_zero:
                return
            self.emit(f"mov.b32 {self.ureg(dst.num)}, {src};")

    def write_b64(self, dst, src_rd: str) -> None:
        """Split a 64-bit value back into the aligned register pair SASS names."""
        if isinstance(dst, Reg):
            if dst.is_zero:
                return
            lo, hi = self.reg(dst.num), self.reg(dst.num + 1)
        elif isinstance(dst, UReg):
            if dst.is_zero:
                return
            lo, hi = self.ureg(dst.num), self.ureg(dst.num + 1)
        else:
            raise LiftError(f"64-bit write to {dst!r}")
        self.emit(f"mov.b64 {{{lo}, {hi}}}, {src_rd};")

    def write_pred(self, dst: Pred, src: str) -> None:
        if dst.num == 7:
            return  # PT sink
        self.emit(f"mov.pred {self.predicate(dst.num, dst.uniform)}, {src};")

    # -- addresses ------------------------------------------------------------------------
    ADDRESS_SCALE = {"X4": 4, "X8": 8, "X16": 16, "X32": 32, "X64": 64}

    def _scaled_offset(self, reg: Reg) -> str:
        """A 32-bit address register, honouring an `.X4`-style scaling modifier."""
        scale = self.ADDRESS_SCALE.get(reg.sel)
        if reg.sel and scale is None:
            raise LiftError(f"address selector .{reg.sel} is not modelled")
        plain = Reg(reg.num, reg.size, reg.neg, reg.absolute, reg.invert, "")
        value = self.read_b32(plain)
        if scale and scale > 1:
            t = self.tmp_b32()
            self.emit(f"mul.lo.u32 {t}, {value}, {scale};")
            value = t
        return value

    def shared_address(self, mem: Mem) -> str:
        """A shared-memory operand. SASS addresses shared space by byte offset from its base, so
        the offset is added to the address of the kernel's `.shared` array."""
        if self.shared_symbol is None:
            raise LiftError("shared-memory access in a kernel that declares no shared memory")
        addr = self.tmp_b64()
        self.emit(f"mov.u64 {addr}, {self.shared_symbol};")
        if mem.ureg is not None and not mem.ureg.is_zero:
            # [URn] or [Rm+URn]: an offset held in a uniform register (TensorRT's LDGSTS)
            uoff = self.tmp_b64()
            self.emit(f"cvt.u64.u32 {uoff}, {self.read_b32(UReg(mem.ureg.num))};")
            t = self.tmp_b64()
            self.emit(f"add.s64 {t}, {addr}, {uoff};")
            addr = t
        if mem.base is not None and not mem.base.is_zero:
            off = self.tmp_b64()
            self.emit(f"cvt.u64.u32 {off}, {self._scaled_offset(mem.base)};")
            t = self.tmp_b64()
            self.emit(f"add.s64 {t}, {addr}, {off};")
            addr = t
        if mem.offset:
            t = self.tmp_b64()
            self.emit(f"add.s64 {t}, {addr}, {mem.offset};")
            addr = t
        return addr

    def read_const_indexed(self, op: ConstIdx, width: int = 32, kind: str = "") -> str:
        """LDC c[0x0][Rn+off]: a register-indexed read of constant bank 0, served from the copy
        of the parameter block the kernel made in local memory at entry (PTX's .param space
        cannot be indexed by a register in every compiler; local memory can). Bank 0 below the
        parameters holds launch values the driver writes; an address outside the parameter block
        traps instead of reading unrelated local memory."""
        if op.bank == 3:
            return self._read_bank3_indexed(op, width, kind)
        if op.bank != 0:
            raise LiftError(f"indexed read of constant bank {op.bank:#x}")
        if self.indexed_block is None:
            raise LiftError(f"indexed constant read {op} without a parameter block copy")
        sym, size = self.indexed_block
        rel = self.tmp_b32()
        index = self.read_b32(UReg(op.reg) if op.uniform else Reg(op.reg))
        self.emit(f"add.s32 {rel}, {index}, {op.offset - self.layout.cbank_base};")
        bad = self.tmp_pred()
        self.emit(f"setp.gt.u32 {bad}, {rel}, {size - width // 8};")
        self.emit(f"@{bad} trap;")
        idx = self.tmp_b64()
        self.emit(f"cvt.u64.u32 {idx}, {rel};")
        base = self.tmp_b64()
        self.emit(f"mov.u64 {base}, {sym};")
        addr = self.tmp_b64()
        self.emit(f"add.s64 {addr}, {base}, {idx};")
        out = self.tmp_b64() if width == 64 else self.tmp_b32()
        # a sub-word kind (u8, s8, u16, s16) is widened to the 32-bit register by the load
        self.emit(f"ld.local.{kind or 'b%d' % width} {out}, [{addr}];")
        return out

    def _read_bank3_indexed(self, op: ConstIdx, width: int, kind: str) -> str:
        """LDC c[0x3][Rn+off]: an index into the __constant__ array that contains `off`. An
        address outside that variable traps, as variables need not be laid out contiguously."""
        d = self._module().bank3_symbol(op.offset)
        if d is None:
            raise LiftError(f"indexed constant read {op} does not start inside a __constant__ variable")
        rel = self.tmp_b32()
        index = self.read_b32(UReg(op.reg) if op.uniform else Reg(op.reg))
        self.emit(f"add.s32 {rel}, {index}, {op.offset - d.offset};")
        bad = self.tmp_pred()
        self.emit(f"setp.gt.u32 {bad}, {rel}, {d.size - width // 8};")
        self.emit(f"@{bad} trap;")
        idx, base, addr = self.tmp_b64(), self.tmp_b64(), self.tmp_b64()
        self.emit(f"cvt.u64.u32 {idx}, {rel};")
        self.emit(f"mov.u64 {base}, {d.name};")
        self.emit(f"add.s64 {addr}, {base}, {idx};")
        out = self.tmp_b64() if width == 64 else self.tmp_b32()
        self.emit(f"ld.const.{kind or 'b%d' % width} {out}, [{addr}];")
        return out

    def read_const_subword(self, op: Const, kind: str) -> str:
        """A byte or half-word of a constant bank at a fixed offset (LDC/ULDC .U8/.S8/.U16/.S16),
        zero- or sign-extended. The other bytes of the 32-bit word may be padding or a different
        argument, so the field is extracted rather than the word read whole."""
        bits = 8 if kind in ("u8", "s8") else 16
        shift = (op.offset & 3) * 8
        if shift + bits > 32:
            raise LiftError(f"{kind} constant read at {op} straddles two 32-bit words")
        word = self.read_b32(Const(op.bank, op.offset & ~3))
        t = self.tmp_b32()
        self.emit(f"bfe.{'s32' if kind[0] == 's' else 'u32'} {t}, {word}, {shift}, {bits};")
        return t

    def local_address(self, mem: Mem) -> str:
        """A local-memory operand.

        SASS reaches a thread's local frame with LDL and STL relative to R1, the stack pointer,
        which ptxas sets from c[0x0][0x28] minus the frame size. That constant reads as the frame
        size here (see _read_const32), so R1 starts at zero and an address computed from it is a
        byte offset into the frame. Adding it to the kernel's `.local` array gives the same
        location. PTX's `.local` space is per thread, like SASS's local window.
        """
        if self.local_symbol is None:
            raise LiftError("local-memory access in a kernel that declares no local frame; the "
                            "cubin reported no EIATTR_FRAME_SIZE for it")
        addr = self.tmp_b64()
        self.emit(f"mov.u64 {addr}, {self.local_symbol};")
        if mem.ureg is not None and not mem.ureg.is_zero:
            # ptxas copies the stack pointer into a uniform register (R2UR UR8, R1) and forms
            # frame addresses there when they are warp-uniform; like R1-relative addresses they
            # are byte offsets into the frame
            if mem.base is not None and not mem.base.is_zero:
                raise LiftError("local addressing with both a register and a uniform register")
            off = self.tmp_b64()
            self.emit(f"cvt.u64.u32 {off}, {self.read_b32(mem.ureg)};")
            t = self.tmp_b64()
            self.emit(f"add.s64 {t}, {addr}, {off};")
            addr = t
        if mem.base is not None and not mem.base.is_zero:
            off = self.tmp_b64()
            self.emit(f"cvt.u64.u32 {off}, {self._scaled_offset(mem.base)};")
            t = self.tmp_b64()
            self.emit(f"add.s64 {t}, {addr}, {off};")
            addr = t
        if mem.offset:
            t = self.tmp_b64()
            self.emit(f"add.s64 {t}, {addr}, {mem.offset};")
            addr = t
        return addr

    def address(self, mem: Mem) -> str:
        """Flatten a SASS memory operand to one 64-bit PTX address register."""
        if mem.base is None and (mem.ureg is None or mem.ureg.is_zero):
            rd = self.tmp_b64()
            self.emit(f"mov.u64 {rd}, {mem.offset};")
            return rd
        if mem.base is not None and mem.base.size == 64:
            addr = self.read_b64(mem.base)
        elif mem.base is not None:
            # a 32-bit base is a shared/local-window offset; widen it unsigned
            lo = self._scaled_offset(mem.base)
            addr = self.tmp_b64()
            self.emit(f"cvt.u64.u32 {addr}, {lo};")
        else:
            addr = self.read_b64(mem.ureg)
        if mem.base is not None and mem.ureg is not None and not mem.ureg.is_zero:
            raise LiftError("descriptor-form addressing [Rx+URy]")
        if mem.offset:
            t = self.tmp_b64()
            self.emit(f"add.s64 {t}, {addr}, {mem.offset};")
            addr = t
        return addr


def _f16_bits(value: float) -> int:
    """The binary16 encoding of a printed half immediate. The printed value must be exact."""
    import numpy as np
    if value != value:
        raise LiftError("NaN half immediate: nvdisasm prints QNAN without its payload, so the "
                        "exact bits are unknown and it is not translated")
    h = np.float16(value)
    if float(h) != value:
        raise LiftError(f"half immediate {value!r} is not exactly representable in f16")
    return int(h.view(np.uint16))


def _without_float_mods(op):
    """Drop neg/abs but keep the sub-word selector, so they can be applied after widening."""
    if isinstance(op, Reg):
        return Reg(op.num, op.size, False, False, op.invert, op.sel)
    if isinstance(op, Const):
        return Const(op.bank, op.offset, op.size, False, False, op.sel)
    if isinstance(op, UReg):
        return UReg(op.num, op.size, False)
    return op


def _strip_float_mods(op):
    if isinstance(op, Reg):
        return Reg(op.num, op.size, False, False, op.invert, op.sel)
    if isinstance(op, Const):
        return Const(op.bank, op.offset, op.size, False, False)
    if isinstance(op, UReg):
        return UReg(op.num, op.size, False)
    return op
