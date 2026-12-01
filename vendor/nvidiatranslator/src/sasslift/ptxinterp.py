"""A small PTX interpreter, used as the differential-validation engine.

Why an interpreter rather than a GPU: the question this answers is whether the *lifted* PTX is
equivalent to NVIDIA's *own* PTX for the same CUDA source. Both programs run here on identical
inputs and their output buffers must match bit for bit.

Note what that does and does not need from this interpreter. Because both sides run on the same
engine, an inaccuracy in the interpreter affects both equally and cancels: the comparison still
establishes equivalence of the two programs. Absolute correctness is checked separately, against
a NumPy model of what the kernel is supposed to compute (see validate.py). So this file needs to
be *consistent*, and only needs to be *accurate* for the oracle comparison.

Scope: scalar, single-thread execution of the instruction subset the lifter emits and nvrtc
produces for the test kernels, looped over a grid. Unknown instructions raise rather than being
skipped. Warp-level instructions (shfl, vote, bar) need cooperating threads and are rejected;
`warp_shuffle_supported()` reports that so validate.py can skip those kernels explicitly.
"""
from __future__ import annotations

import math
import os
import re
import struct
from dataclasses import dataclass, field

from .exactmath import fma, is_f32_midpoint, round_to
from fractions import Fraction

MASK = {1: 0x1, 8: 0xFF, 16: 0xFFFF, 32: 0xFFFFFFFF, 64: 0xFFFFFFFFFFFFFFFF}


class InterpError(NotImplementedError):
    pass


#: A register read before it is written returns a pattern derived from its name instead of zero
#: (set SASSLIFT_POISON=0 for zero). NVIDIA's PTX never reads one, so a lifted program that reads
#: a register its SASS left unwritten disagrees with it instead of silently agreeing: CS2R
#: zeroing only half a register pair went unnoticed while unwritten registers read as zero.
POISON = os.environ.get("SASSLIFT_POISON", "1") != "0"


def _unwritten(tok: str) -> int:
    if not POISON:
        return 0
    import zlib
    return (zlib.crc32(tok.encode()) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)


def _f32_bits(x: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        # a double beyond the float range rounds to an infinity of the same sign
        return 0x7F800000 if x > 0 else 0xFF800000


def _bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def _f64_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def _bits_f64(b: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", b & MASK[64]))[0]


def _f16_bits(x: float) -> int:
    try:
        return struct.unpack("<H", struct.pack("<e", _clamp_f16(x)))[0]
    except OverflowError:
        return 0x7C00 if x > 0 else 0xFC00


def _clamp_f16(x: float) -> float:
    """Values past the half range become infinities, which is what round-to-nearest gives."""
    if math.isnan(x) or math.isinf(x):
        return x
    # 65520 is the midpoint between the largest half (65504) and 2^16; it and everything above
    # round to infinity (ties to even), everything below to 65504 or less
    if x >= 65520.0:
        return math.inf
    if x <= -65520.0:
        return -math.inf
    return x


def _bits_f16(b: int) -> float:
    return struct.unpack("<e", struct.pack("<H", b & 0xFFFF))[0]


def _fmin(x: float, y: float) -> float:
    """PTX min: if one operand is NaN the result is the other; if both are, the result is NaN.
    Python's own min/max are order-dependent for NaN, which is not what PTX specifies."""
    if math.isnan(x):
        return y
    if math.isnan(y):
        return x
    if x == 0.0 and y == 0.0:  # -0.0 is less than +0.0
        return -0.0 if (math.copysign(1, x) < 0 or math.copysign(1, y) < 0) else 0.0
    return x if x < y else y


def _fdiv(a: float, b: float) -> float:
    """IEEE 754 division. Python raises on a zero divisor; IEEE gives NaN for 0/0 and NaN/0, and
    otherwise an infinity whose sign is the XOR of both signs, including the sign of -0."""
    if b == 0.0:
        if a == 0.0 or a != a:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def _approx_f32(op: str, x: float) -> float | None:
    """lg2, ex2 and rsqrt .approx.f32 without .ftz, the way ptxas builds them from MUFU, for the
    inputs where it adds a range fix-up: a subnormal operand of lg2 or rsqrt is scaled by 2^24
    first and the result corrected (-24, *4096); ex2 of an argument below -126 is computed as the
    square of ex2(x/2). Each step rounds to f32, so the result can differ from a correctly
    rounded one by an ulp, and NVIDIA's PTX and the lifted SASS must agree on it. None means no
    fix-up applies."""
    r32 = lambda v: _bits_f32(_f32_bits(v))  # noqa: E731
    if op in ("lg2", "rsqrt") and x == x and 0 < abs(x) < 2.0 ** -126:
        y = x * 16777216.0
        if op == "lg2":
            return math.nan if y < 0 else r32(r32(math.log2(y)) - 24.0)
        return math.nan if y < 0 else r32(r32(1.0 / math.sqrt(y)) * 4096.0)
    if op == "ex2" and x == x and x < -126.0:
        h = r32(2.0 ** r32(x * 0.5))
        return r32(h * h)
    return None


def _div_approx_f32(a: float, b: float, ftz: bool) -> float:
    """div.approx.f32 the way ptxas implements it, so that NVIDIA's PTX and the lifted SASS of
    the same program agree: a times the reciprocal approximation of b, after scaling both by
    2^24 when |b| is below the smallest normal (without .ftz), so that the reciprocal of a
    subnormal divisor does not overflow. The reciprocal is the same model as rcp.approx's."""
    if not ftz and abs(b) < 2.0 ** -126:
        a, b = _bits_f32(_f32_bits(a * 16777216.0)), b * 16777216.0
    r = _bits_f32(_f32_bits(_fdiv(1.0, b)))
    if ftz:
        r = _flush_subnormal(r)
    return a * r


def _fmax(x: float, y: float) -> float:
    if math.isnan(x):
        return y
    if math.isnan(y):
        return x
    if x == 0.0 and y == 0.0:
        return 0.0 if (math.copysign(1, x) > 0 or math.copysign(1, y) > 0) else -0.0
    return x if x > y else y


def _f16_bits_of(x: float) -> int:
    """A double rounded to binary16 (to nearest even), overflowing to infinity."""
    try:
        return int.from_bytes(struct.pack("<e", x), "little")
    except OverflowError:
        return 0x7C00 if x > 0 else 0xFC00


def _f16_directed_bits(x: float, mode: str) -> int:
    """A double rounded once to binary16 toward zero (rz), down (rm) or up (rp)."""
    if math.isnan(x):
        return 0x7E00
    if math.isinf(x):
        return 0x7C00 if x > 0 else 0xFC00
    bits = _f16_bits_of(x)
    v = struct.unpack("<e", bits.to_bytes(2, "little"))[0]
    if v == x:
        return bits
    if mode == "rz":
        mode = "rm" if x > 0 else "rp"
    order = bits if bits < 0x8000 else -(bits & 0x7FFF)
    if mode == "rp" and v < x:
        order += 1
    elif mode == "rm" and v > x:
        order -= 1
    else:
        return bits         # nearest was already on the right side, -0.0 included
    if order == 0:          # rounded to zero: the zero keeps the sign of x
        return 0x8000 if x < 0 else 0
    return order if order > 0 else 0x8000 | -order


def _int_to_float_bits(x: int, ty: str, mode: str) -> int:
    """An integer of any width rounded once to binary32 or binary64. Converting through a
    Python float first would round 64-bit integers twice."""
    if x == 0:
        return 0
    from fractions import Fraction
    from .exactmath import round_to
    v = round_to(Fraction(x), ty, mode)
    return _f32_bits(v) if ty == "f32" else _f64_bits(v)


def _flush_subnormal(x: float) -> float:
    """.ftz: a binary32 subnormal becomes a zero of the same sign."""
    return math.copysign(0.0, x) if x != 0 and abs(x) < 1.1754943508222875e-38 else x


def _signed(v: int, width: int) -> int:
    v &= MASK[width]
    return v - (1 << width) if v >> (width - 1) else v


# -- memory ---------------------------------------------------------------------------------

class Memory:
    """A flat byte address space. Allocations start at a non-zero base so null stays invalid."""

    def __init__(self, size: int = 1 << 24, base: int = 0x10000):
        self.buf = bytearray(size)
        self.base = base
        self._next = base

    def alloc(self, nbytes: int, align: int = 256) -> int:
        addr = (self._next + align - 1) & ~(align - 1)
        self._next = addr + nbytes
        if self._next - self.base > len(self.buf):
            raise InterpError("interpreter memory exhausted")
        return addr

    def write(self, addr: int, data: bytes) -> None:
        off = addr - self.base
        if off < 0 or off + len(data) > len(self.buf):
            raise InterpError(f"store out of range at {addr:#x}")
        self.buf[off:off + len(data)] = data

    def read(self, addr: int, n: int) -> bytes:
        off = addr - self.base
        if off < 0 or off + n > len(self.buf):
            raise InterpError(f"load out of range at {addr:#x}")
        return bytes(self.buf[off:off + n])


# -- parsing --------------------------------------------------------------------------------

@dataclass
class Param:
    name: str
    size: int


@dataclass
class Insn:
    pred: tuple[str, bool] | None
    op: str
    mods: list[str]
    args: list[str]
    raw: str


def place_params(mem: "Memory", params: dict[str, bytes]) -> dict[str, int]:
    """Copy each kernel parameter into memory and return its address."""
    out = {}
    for name, data in params.items():
        out[name] = mem.alloc(max(len(data), 1), 16)
        mem.write(out[name], data)
    return out


@dataclass
class Program:
    name: str
    params: list[Param] = field(default_factory=list)
    insns: list[Insn] = field(default_factory=list)
    labels: dict[str, int] = field(default_factory=dict)
    widths: dict[str, int] = field(default_factory=dict)  # register prefix -> bit width
    shared: dict[str, int] = field(default_factory=dict)  # .shared variable -> size in bytes
    #: `.extern .shared` arrays: dynamic shared memory, sized by the launch, not the module
    extern_shared: set[str] = field(default_factory=set)
    #: .local variable -> size in bytes. PTX's local space is PER THREAD, so unlike a shared
    #: array each thread needs its own allocation; see Interpreter.run_thread.
    local: dict[str, int] = field(default_factory=dict)
    #: module-scope .global/.const variables: name -> (initial bytes, alignment)
    data: dict[str, tuple[bytes, int]] = field(default_factory=dict)

    def width_of(self, reg: str) -> int:
        if reg in self.widths:
            return self.widths[reg]
        m = re.match(r"%([A-Za-z_$]+)\d*$", reg)
        if m and m.group(1) in self.widths:
            return self.widths[m.group(1)]
        return 32


_ENTRY = re.compile(r"\.(?:visible\s+)?\.?entry\s+([\w$]+)\s*\((.*?)\)\s*\{", re.S)
_PARAM = re.compile(r"\.param\s+(?:\.align\s+(\d+)\s+)?\.(\w+)\s+([\w$]+)(?:\[(\d+)\])?")
_REGDECL = re.compile(r"\.reg\s+\.(\w+)\s+%([A-Za-z_$]+)<(\d+)>\s*$")
_REGDECL_NAMED = re.compile(r"\.reg\s+\.(\w+)\s+([A-Za-z_$%][\w$%, ]*)$")
_SHAREDDECL = re.compile(
    r"(?:\.extern\s+)?\.shared\s+(?:\.align\s+\d+\s+)?\.(\w+)\s+([\w$]+)(?:\[(\d*)\])?")
_DATADECL = re.compile(r"^(?:\.visible\s+|\.weak\s+)?\.(global|const)\s+(?:\.align\s+(\d+)\s+)?"
                       r"\.(\w+)\s+([\w$]+)(?:\[(\d*)\])?(?:\s*=\s*(.+))?$", re.S)


def _data_bytes(ty: str, count: int, init: str | None) -> bytes:
    """The initial contents of a module-scope variable: `= {1, 2, ...}`, `= value`, or zeros."""
    width = TYPE_WIDTH.get(ty, 8) // 8
    out = bytearray(width * count)
    if init:
        values = [v.strip() for v in init.strip().strip("{}").replace("\n", " ").split(",") if v.strip()]
        for k, v in enumerate(values[:count]):
            if ty.startswith("f"):
                if v.startswith(("0f", "0F", "0d", "0D")):
                    raw = int(v[2:], 16)
                else:
                    raw = int.from_bytes(struct.pack("<f" if width == 4 else "<d", float(v)), "little")
            else:
                raw = int(v, 0)
            out[k * width:(k + 1) * width] = (raw & ((1 << (8 * width)) - 1)).to_bytes(width, "little")
    return bytes(out)


def _alloc_data(prog: "Program", mem: "Memory") -> dict[str, int]:
    base = {}
    for name, (data, align) in prog.data.items():
        base[name] = mem.alloc(max(len(data), 1), max(align, 1))
        mem.write(base[name], data)
    return base


_LOCALDECL = re.compile(r"\.local\s+(?:\.align\s+\d+\s+)?\.(\w+)\s+([\w$]+)(?:\[(\d+)\])?")
TYPE_WIDTH = {"b8": 8, "s8": 8, "u8": 8, "b16": 16, "u16": 16, "s16": 16, "f16": 16,
              "b32": 32, "u32": 32, "s32": 32, "f32": 32, "b64": 64, "u64": 64, "s64": 64,
              "f64": 64, "pred": 1, "f16x2": 32}


def parse_ptx(text: str, entry: str | None = None) -> Program:
    """Parse one kernel of a module: `entry` by name, or the first one."""
    m = None
    for cand in _ENTRY.finditer(text):
        if entry is None or cand.group(1) == entry:
            m = cand
            break
    if not m:
        raise InterpError(f"no .entry {entry or ''} found".replace("  ", " "))
    prog = Program(m.group(1))
    for pm in _PARAM.finditer(m.group(2)):
        _align, ty, name, arr = pm.groups()
        size = int(arr) if arr else TYPE_WIDTH.get(ty, 32) // 8
        prog.params.append(Param(name, size))
    # Shared arrays may also be declared at module scope; `.extern .shared` can only be.
    for stmt in re.split(r"[;\n]", re.sub(r"//.*", "", text[:m.start()])):
        stmt = stmt.strip()
        sm = _SHAREDDECL.match(stmt)
        if sm:
            ty, name, count = sm.groups()
            prog.shared[name] = (int(count) if count else 1) * (TYPE_WIDTH.get(ty, 32) // 8)
            if stmt.startswith(".extern"):
                prog.extern_shared.add(name)
    # Module-scope variables (__device__ / __constant__ data); their initialisers hold commas and
    # may span lines, so statements are split on ";" only.
    for stmt in re.sub(r"//.*", "", text).split(";"):
        # a chunk can start with directives (.version, .target) on earlier lines
        start = re.search(r"(?:^|\n)\s*((?:\.visible\s+|\.weak\s+)?\.(?:global|const)\s[^;]*)$", stmt)
        if not start:
            continue
        dm = _DATADECL.match(" ".join(start.group(1).split()))
        if dm:
            space, align, ty, name, count, init = dm.groups()
            n = int(count) if count else 1
            prog.data[name] = (_data_bytes(ty, n, init), int(align) if align else TYPE_WIDTH.get(ty, 8) // 8)
    body = text[m.end():]
    depth = 1
    out = []
    for line in body.splitlines():
        depth += line.count("{") - line.count("}")
        if depth <= 0:
            break
        out.append(line)
    for raw_line in out:
        raw_line = re.sub(r"//.*", "", raw_line).strip()
        if not raw_line:
            continue
        for stmt in _statements(raw_line):
            stmt = stmt.strip()
            # Strip inline-PTX scope braces. No instruction begins with a vector operand, so a
            # leading "{" always opens a scope; a trailing "}" only closes one when the braces
            # are unbalanced, which leaves "mov.b64 %rd1, {%r2, %r3}" alone.
            if stmt.startswith("{"):
                stmt = stmt[1:].lstrip()
            if stmt.endswith("}") and stmt.count("}") > stmt.count("{"):
                stmt = stmt[:-1].rstrip()
            if not stmt or stmt in ("{", "}"):
                continue
            if stmt.endswith(":"):
                prog.labels[stmt[:-1].strip()] = len(prog.insns)
                continue
            lm = re.match(r"([\w$.]+):(?!:)\s*(.+)$", stmt)   # not the `::` of L2::128B
            if lm and not lm.group(1).replace(".", "").isdigit():
                prog.labels[lm.group(1)] = len(prog.insns)
                stmt = lm.group(2).strip()
            rm = _REGDECL.match(stmt)
            if rm:
                ty, prefix, _n = rm.groups()
                prog.widths[prefix] = TYPE_WIDTH.get(ty, 32)
                continue
            rm = _REGDECL_NAMED.match(stmt)
            if rm:
                ty, names = rm.groups()
                for nm in names.split(","):
                    nm = nm.strip()
                    if nm and "<" not in nm:
                        prog.widths[nm] = TYPE_WIDTH.get(ty, 32)
                continue
            sm = _SHAREDDECL.match(stmt)
            if sm:
                ty, name, count = sm.groups()
                unit = TYPE_WIDTH.get(ty, 32) // 8
                prog.shared[name] = (int(count) if count else 1) * unit
                if stmt.lstrip().startswith(".extern"):
                    prog.extern_shared.add(name)
                continue
            lm = _LOCALDECL.match(stmt)
            if lm:
                ty, name, count = lm.groups()
                unit = TYPE_WIDTH.get(ty, 32) // 8
                prog.local[name] = (int(count) if count else 1) * unit
                continue
            if stmt.startswith("."):
                continue
            insn = _parse_insn(stmt)
            if insn:
                prog.insns.append(insn)
    return prog


def _statements(line: str) -> list[str]:
    """Split a line into `;`-terminated statements, ignoring `;` inside brackets.

    Braces do not count: a vector operand `{%r1, %r2}` never contains `;`, while an inline-asm
    scope written on one line, `{ .reg .pred p; setp...; cp.async...; }`, is several statements.
    Counting braces once merged such a scope into one statement and dropped all but its first."""
    out, depth, cur = [], 0, ""
    for ch in line:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == ";" and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return out


def _split_args(text: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _parse_insn(line: str) -> Insn | None:
    line = line.rstrip(";").strip()
    if not line:
        return None
    pred = None
    m = re.match(r"@(!?)(%\w+)\s+(.*)$", line)
    if m:
        pred = (m.group(2), m.group(1) == "!")
        line = m.group(3).strip()
    head, _, rest = line.partition(" ")
    parts = head.split(".")
    return Insn(pred, parts[0], parts[1:], _split_args(rest) if rest.strip() else [], line)


# -- execution ------------------------------------------------------------------------------

@dataclass
class Thread:
    tid: tuple[int, int, int]
    ctaid: tuple[int, int, int]
    ntid: tuple[int, int, int]
    nctaid: tuple[int, int, int]


class Interpreter:
    def __init__(self, prog: Program, mem: Memory, param_bytes: dict[str, bytes],
                 shared_base: dict[str, int] | None = None,
                 param_base: dict[str, int] | None = None,
                 global_base: dict[str, int] | None = None):
        self.p = prog
        self.mem = mem
        self.params = param_bytes
        self.shared_base = shared_base or {}
        #: Address of each kernel parameter. PTX may take a parameter's address
        #: (`mov.b64 %rd1, k_param_0`) and read it through a register (`ld.param [%rd1+8]`), as
        #: nvcc does to index an array inside a by-value struct, so the parameters also live in
        #: memory.
        self.param_base = param_base if param_base is not None else place_params(mem, param_bytes)
        self.global_base = global_base if global_base is not None else _alloc_data(prog, mem)
        #: Base address of each `.local` array for the thread currently running. PTX's local
        #: space is per thread, so unlike shared_base this is reallocated in run_thread.
        self.local_base: dict[str, int] = {}
        self.regs: dict[str, int] = {}
        self.preds: dict[str, bool] = {}
        #: Stands in for the hardware clock: a monotonic counter advanced on every read. See
        #: `_special`. Starts above zero so a kernel comparing against 0 is not fooled.
        self.clock = 1000

    # -- operand access ---------------------------------------------------------------
    def _imm(self, tok: str) -> int | None:
        t = tok.strip()
        if re.match(r"^0[fF][0-9a-fA-F]{8}$", t):
            return int(t[2:], 16)
        if re.match(r"^0[dD][0-9a-fA-F]{16}$", t):
            return int(t[2:], 16)
        if re.match(r"^-?0[xX][0-9a-fA-F]+$", t):
            return int(t, 16) & MASK[64]
        if re.match(r"^-?\d+$", t):
            return int(t) & MASK[64]
        return None

    def read(self, tok: str, width: int, as_type: str = "b") -> int:
        tok = tok.strip()
        imm = self._imm(tok)
        if imm is not None:
            return imm & MASK[width]
        if tok.startswith("%"):
            if tok in ("%tid.x", "%tid.y", "%tid.z", "%ctaid.x", "%ctaid.y", "%ctaid.z",
                       "%ntid.x", "%ntid.y", "%ntid.z", "%nctaid.x", "%nctaid.y", "%nctaid.z",
                       "%laneid", "%warpid", "%smid", "%nsmid",
                       "%clock", "%clock64", "%globaltimer", "%globaltimer_lo",
                       "%globaltimer_hi", "%clock_hi"):
                return self._special(tok) & MASK[width]
            if tok in self.preds:
                return 1 if self.preds[tok] else 0
            v = self.regs.get(tok)
            return (v if v is not None else _unwritten(tok)) & MASK[width]
        if tok in self.shared_base:
            return self.shared_base[tok] & MASK[width]
        if tok in self.param_base:
            return self.param_base[tok] & MASK[width]
        if tok in self.global_base:
            return self.global_base[tok] & MASK[width]
        if tok in self.local_base:
            return self.local_base[tok] & MASK[width]
        if re.match(r"^[A-Za-z_$][\w$]*$", tok):
            if tok in self.preds:
                return 1 if self.preds[tok] else 0
            return self.regs.get(tok, 0) & MASK[width]  # inline-PTX local register
        raise InterpError(f"operand {tok!r}")

    def _special(self, tok: str) -> int:
        name, _, comp = tok[1:].partition(".")
        idx = {"x": 0, "y": 1, "z": 2}.get(comp, 0)
        t = self.thread
        if name == "tid":
            return t.tid[idx]
        if name == "ctaid":
            return t.ctaid[idx]
        if name == "ntid":
            return t.ntid[idx]
        if name == "nctaid":
            return t.nctaid[idx]
        if name == "laneid":
            lin = t.tid[0] + t.ntid[0] * (t.tid[1] + t.ntid[1] * t.tid[2])
            return lin % 32
        if name == "warpid":
            lin = t.tid[0] + t.ntid[0] * (t.tid[1] + t.ntid[1] * t.tid[2])
            return lin // 32
        if name in ("clock", "clock64", "globaltimer", "globaltimer_lo"):
            # A real clock is not reproducible, so this is a counter that increases on every
            # read. Kernels can only rely on the clock not going backwards, and NVIDIA's PTX and
            # the lifted PTX make the same reads, so both see the same values.
            self.clock += 1
            return self.clock
        if name in ("clock_hi", "globaltimer_hi"):
            return self.clock >> 32
        return 0

    def write(self, tok: str, value: int, width: int) -> None:
        tok = tok.strip()
        if tok.startswith("{"):
            names = _split_args(tok.strip("{}"))
            part = width // len(names)
            for k, n in enumerate(names):
                self.regs[n.strip()] = (value >> (k * part)) & MASK[part]
            return
        if not tok.startswith("%") and not re.match(r"^[A-Za-z_$][\w$]*$", tok):
            raise InterpError(f"write to {tok!r}")
        self.regs[tok] = value & MASK[width]

    def read_vector(self, tok: str, width: int) -> int:
        """`{%r1, %r2}` as one packed value, little-endian in register order."""
        names = _split_args(tok.strip("{}"))
        part = width // len(names)
        v = 0
        for k, n in enumerate(names):
            v |= (self.read(n, part) & MASK[part]) << (k * part)
        return v

    def _addr(self, tok: str) -> tuple[int, str | None]:
        """Parse `[%rd1+8]` or `[name+4]`; returns (address, param name if a parameter)."""
        inner = tok.strip()[1:-1].strip()
        m = re.match(r"^([\w$%.]+)\s*([-+]\s*-?\s*(?:0[xX][0-9a-fA-F]+|\d+))?$", inner)
        if not m:
            raise InterpError(f"address {tok!r}")
        base, off = m.group(1), m.group(2)
        offset = 0
        if off:
            s = off.replace(" ", "").replace("+-", "-").replace("--", "+")   # nvcc writes [%rd+-12]
            offset = int(s, 16) if "x" in s.lower() else int(s)
        if base in self.params:
            return offset, base
        if base in self.shared_base:
            return (self.shared_base[base] + offset) & MASK[64], None
        if base in self.local_base:
            return (self.local_base[base] + offset) & MASK[64], None
        return (self.read(base, 64) + offset) & MASK[64], None

    def load(self, tok: str, nbytes: int) -> bytes:
        addr, pname = self._addr(tok)
        if pname is not None:
            buf = self.params[pname]
            if addr + nbytes > len(buf):
                raise InterpError(f"param read past end of {pname}")
            return buf[addr:addr + nbytes]
        return self.mem.read(addr, nbytes)

    def store(self, tok: str, data: bytes) -> None:
        addr, pname = self._addr(tok)
        if pname is not None:
            raise InterpError("store to a parameter")
        self.mem.write(addr, data)

    # -- main loop --------------------------------------------------------------------
    def run_thread(self, thread: Thread, max_steps: int = 1_000_000) -> None:
        self.thread = thread
        self.regs = {}
        self.preds = {}
        # `.local` is per thread, so each thread gets a fresh frame. Reusing one would let a
        # thread read values left by the previous one.
        self.local_base = {name: self.mem.alloc(max(nbytes, 1))
                           for name, nbytes in self.p.local.items()}
        pc, steps = 0, 0
        while pc < len(self.p.insns):
            steps += 1
            if steps > max_steps:
                raise InterpError("step limit exceeded (infinite loop?)")
            insn = self.p.insns[pc]
            if insn.pred is not None:
                name, negate = insn.pred
                val = self.preds.get(name, False)
                if val == negate:
                    pc += 1
                    continue
            nxt = self.execute(insn, pc)
            if nxt is None:
                return
            pc = nxt

    def execute(self, i: Insn, pc: int) -> int | None:
        op, mods, a = i.op, i.mods, i.args
        ty = next((m for m in reversed(mods) if m in TYPE_WIDTH), mods[-1] if mods else "b32")
        w = TYPE_WIDTH.get(ty, 32)

        if op == "ret":
            return None
        if op == "bra":
            target = a[-1].strip()
            if target not in self.p.labels:
                raise InterpError(f"unknown branch target {target}")
            return self.p.labels[target]
        if op == "exit":
            return None
        if op == "trap":
            raise InterpError("trap: the kernel aborted")
        if op in ("prefetch", "prefetchu"):
            return pc + 1  # a cache hint
        if op == "cp" and "async" in mods:
            if any(m in mods for m in ("commit_group", "wait_group", "wait_all")):
                return pc + 1  # copies complete immediately here, so there is nothing to wait for
            size = int(a[2], 0)
            data = b""
            extra = a[3].strip() if len(a) > 3 else None
            if extra is not None and extra.lstrip("!") in self.preds:
                ignore = self.preds[extra.lstrip("!")] != extra.startswith("!")   # ignore-src
                valid = 0 if ignore else size
            elif extra is not None:
                valid = min(self.read(extra, 32), size)                         # src-size
            else:
                valid = size
            if valid:
                data = self.load(a[1], valid)
            self.store(a[0], data + bytes(size - valid))
            return pc + 1

        if op == "ld":
            nvec = next((int(m[1:]) for m in mods if re.match(r"^v[24]$", m)), 1)
            data = self.load(a[1], (w // 8) * nvec)
            if nvec > 1:
                # each element into its own register, widened (and sign-extended for s8/s16) to
                # that register's width, as for a scalar load; ld.param.v2.u8 is one example
                names = _split_args(a[0].strip().strip("{}"))
                if len(names) != nvec:
                    raise InterpError(f"vector load into {a[0]!r}")
                for k, name in enumerate(names):
                    name = name.strip()
                    v = int.from_bytes(data[k * (w // 8):(k + 1) * (w // 8)], "little")
                    rw = self.p.width_of(name)
                    if ty in ("s8", "s16"):
                        v = _signed(v, w) & MASK[max(rw, w)]
                    self.write(name, v, max(w, rw) if w < 32 else w)
                return pc + 1
            v = int.from_bytes(data, "little")
            if ty in ("s8", "s16"):
                v = _signed(v, w) & MASK[self.p.width_of(a[0])]
            elif ty == "f16" and self.p.width_of(a[0]) == 32:
                pass
            self.write(a[0], v, max(w, self.p.width_of(a[0])) if w < 32 else w)
            return pc + 1

        if op == "st":
            nvec = next((int(m[1:]) for m in mods if re.match(r"^v[24]$", m)), 1)
            if nvec > 1:
                v = self.read_vector(a[1], w * nvec)
                self.store(a[0], v.to_bytes((w // 8) * nvec, "little"))
                return pc + 1
            v = self.read(a[1], w)
            self.store(a[0], (v & MASK[w]).to_bytes(w // 8, "little"))
            return pc + 1

        if op == "mov":
            if a[0].startswith("{"):
                self.write(a[0], self.read(a[1], w), w)
                return pc + 1
            if a[1].startswith("{"):
                self.write(a[0], self.read_vector(a[1], w), w)
                return pc + 1
            if ty == "pred":
                self.preds[a[0]] = bool(self.read(a[1], 1))
                return pc + 1
            self.write(a[0], self.read(a[1], w), w)
            return pc + 1

        if op == "cvta":
            self.write(a[0], self.read(a[1], 64), 64)  # identity in a flat address space
            return pc + 1

        if ty == "f16x2" and op in ("add", "sub", "mul", "fma", "min", "max", "abs", "neg"):
            return self._half2_arith(i, pc, op)
        if op in ("add", "sub", "mul", "mad", "fma", "div", "min", "max", "abs", "neg", "rem"):
            return self._arith(i, pc, op, mods, ty, w)
        if op == "set" and "f16x2" in mods:
            return self._half2_set(i, pc, mods)

        if op in ("and", "or", "xor", "not", "shl", "shr", "cnot"):
            return self._logic(i, pc, op, ty, w)

        if op == "lop3":
            x, y, z = (self.read(t, 32) for t in a[1:4])
            lut = self.read(a[4], 32)
            r = 0
            for bit in range(32):
                idx = (((x >> bit) & 1) << 2) | (((y >> bit) & 1) << 1) | ((z >> bit) & 1)
                r |= ((lut >> idx) & 1) << bit
            self.write(a[0], r, 32)
            return pc + 1

        if op == "prmt":
            lo, hi, sel = self.read(a[1], 32), self.read(a[2], 32), self.read(a[3], 32)
            src = lo | (hi << 32)
            r = 0
            for k in range(4):
                s = (sel >> (4 * k)) & 0xF
                byte = (src >> (8 * (s & 7))) & 0xFF
                if s & 8:
                    byte = 0xFF if byte & 0x80 else 0x00
                r |= byte << (8 * k)
            self.write(a[0], r, 32)
            return pc + 1

        if op == "setp" and ty == "f16x2":
            return self._half2_setp(i, pc, mods)
        if op == "setp":
            return self._setp(i, pc, mods, ty, w)

        if op == "selp":
            p = self.preds.get(a[3], False)
            self.write(a[0], self.read(a[1] if p else a[2], w), w)
            return pc + 1

        if op == "cvt" and "pack" in mods:
            # cvt.pack.sat.{s8,u8,s4,u4,s2,u2}.s32.b32 d, a, b, c and cvt.pack.sat.{s16,u16}.s32
            # d, a, b: the PTX ISA's pseudo-code, step by step
            kind = next(m for m in mods if m in ("s16", "u16", "s8", "u8", "s4", "u4", "s2", "u2"))
            size = int(kind[1:])
            lo, hi = ((-(1 << (size - 1)), (1 << (size - 1)) - 1) if kind[0] == "s"
                      else (0, (1 << size) - 1))
            ta = max(lo, min(hi, _signed(self.read(a[1], 32), 32))) & ((1 << size) - 1)
            tb = max(lo, min(hi, _signed(self.read(a[2], 32), 32))) & ((1 << size) - 1)
            td = tb | ta << size
            if size == 16:
                d = td
            else:
                d = (td | (self.read(a[3], 32) << (2 * size))) & MASK[32]
            self.write(a[0], d, 32)
            return pc + 1
        if op == "cvt":
            return self._cvt(i, pc, mods)

        if op in ("rcp", "sqrt", "rsqrt", "ex2", "lg2", "sin", "cos", "tanh"):
            # The width comes from the instruction's type. rcp.rn.f64 and sqrt.rn.f64 both
            # exist, and reading 32 bits of a double took the low word of the operand and then
            # wrote a 32-bit result into a 64-bit register, leaving its high word stale.
            width = 64 if ty == "f64" else 32
            unpack, pack = (_bits_f64, _f64_bits) if width == 64 else (_bits_f32, _f32_bits)
            x = unpack(self.read(a[1], width))
            ftz = "ftz" in mods and width == 32
            if ftz:   # .ftz flushes a subnormal operand and a subnormal result to zero
                x = _flush_subnormal(x)
            fixed = (_approx_f32(op, x) if width == 32 and not ftz and "approx" in mods
                     and op in ("lg2", "ex2", "rsqrt") else None)
            if fixed is not None:
                v = fixed
            else:
                try:
                    v = {"rcp": lambda z: 1.0 / z, "sqrt": math.sqrt,
                         "rsqrt": lambda z: 1.0 / math.sqrt(z), "ex2": lambda z: 2.0 ** z,
                         "lg2": math.log2, "sin": math.sin, "cos": math.cos,
                         "tanh": math.tanh}[op](x)
                except (ValueError, ZeroDivisionError, OverflowError):
                    # 1/+0 is +inf and 1/-0 is -inf, per IEEE 754; a negative operand to sqrt
                    # or rsqrt is a NaN. math.copysign carries the sign of a zero correctly.
                    if op in ("rcp", "rsqrt") and x == 0.0:
                        v = math.copysign(math.inf, x)
                    elif op in ("rcp", "rsqrt", "ex2") and x > 0:
                        v = math.inf
                    else:
                        v = math.nan
            if ftz:
                v = _flush_subnormal(_bits_f32(_f32_bits(float(v))))
            self.write(a[0], pack(float(v)), width)
            return pc + 1

        if op == "shf":
            # Funnel shift. {b, a} is a 64-bit value with b as the HIGH word, shifted by n,
            # and the result is the high word for .l or the low word for .r:
            #   n = clamp ? min(c, 32) : c & 31
            #   shf.l -> hi32({b,a} << n)        shf.r -> lo32({b,a} >> n)
            lo = self.read(a[1], 32) & MASK[32]
            hi = self.read(a[2], 32) & MASK[32]
            c = self.read(a[3], 32) & MASK[32]
            n = min(c, 32) if "clamp" in mods else (c & 31)
            v = (hi << 32) | lo
            if "l" in mods:
                r = ((v << n) >> 32) & MASK[32]
            else:
                r = (v >> n) & MASK[32]
            self.write(a[0], r, 32)
            return pc + 1

        if op == "bmsk":
            # The PTX ISA's definition, step by step (overflow flags and the zero-width case).
            av, bv = self.read(a[1], 32), self.read(a[2], 32)
            a1, b1 = av & 0x1F, bv & 0x1F
            mask0 = (0xFFFFFFFF << a1) & 0xFFFFFFFF
            total = a1 + b1
            mask1 = (0xFFFFFFFF << total) & 0xFFFFFFFF if total < 32 else 0
            pos_over = width_over = False
            if "clamp" in mods:
                if av >= 32:
                    pos_over, mask0 = True, 0
                if bv >= 32:
                    width_over = True
            if total >= 32 or pos_over or width_over:
                mask1 = 0
            elif b1 == 0:
                mask1 = 0xFFFFFFFF
            self.write(a[0], mask0 & ~mask1 & 0xFFFFFFFF, 32)
            return pc + 1
        if op in ("dp4a", "dp2a"):
            # dp4a.atype.btype d, a, b, c: c + sum of the four byte products a.bk * b.bk.
            # dp2a.mode.atype.btype: c + a.h0 * b.bj + a.h1 * b.bj+1, with j = 0 for .lo and
            # 2 for .hi. Each byte or half is sign- or zero-extended by its type. 32-bit wrap.
            types = [m for m in mods if m in ("s32", "u32")]
            if len(types) != 2:
                raise InterpError(f"{op} needs two operand types: {i.raw!r}")
            sa, sb = (t == "s32" for t in types)
            av = self.read(a[1], 32) & MASK[32]
            bv = self.read(a[2], 32) & MASK[32]
            cv = self.read(a[3], 32) & MASK[32]

            def ext(v: int, bits: int, signed: bool) -> int:
                v &= (1 << bits) - 1
                return v - (1 << bits) if signed and v >> (bits - 1) else v
            if op == "dp4a":
                acc = sum(ext(av >> 8 * k, 8, sa) * ext(bv >> 8 * k, 8, sb) for k in range(4))
            else:
                j = 2 if "hi" in mods else 0
                acc = (ext(av, 16, sa) * ext(bv >> 8 * j, 8, sb)
                       + ext(av >> 16, 16, sa) * ext(bv >> 8 * (j + 1), 8, sb))
            self.write(a[0], (cv + acc) & MASK[32], 32)
            return pc + 1

        if op in ("bfe", "bfi"):
            # bfe.TYPE d, a, pos, len     extract `len` bits of a starting at `pos`
            # bfi.TYPE f, a, b, pos, len  insert the low `len` bits of a into b at `pos`
            bw = TYPE_WIDTH.get(ty, 32)
            # MASK is keyed by type width, so a field of arbitrary length needs its own mask.
            def field(n: int) -> int:
                return (1 << n) - 1 if n > 0 else 0
            if op == "bfe":
                src = self.read(a[1], bw)
                pos = self.read(a[2], 32) & 0xFF
                ln = min(self.read(a[3], 32) & 0xFF, bw)
                v = ((src >> pos) & field(ln)) if pos < bw and ln else 0
                if ty.startswith("s") and ln and pos < bw:
                    # The sign bit of the extracted field is replicated, per the PTX spec.
                    top = min(pos + ln - 1, bw - 1)
                    if (src >> top) & 1:
                        v |= ~field(ln) & MASK[bw]
                self.write(a[0], v & MASK[bw], bw)
                return pc + 1
            ins = self.read(a[1], bw)
            base = self.read(a[2], bw)
            pos = self.read(a[3], 32) & 0xFF
            ln = self.read(a[4], 32) & 0xFF
            if pos >= bw or ln == 0:
                self.write(a[0], base & MASK[bw], bw)
                return pc + 1
            ln = min(ln, bw - pos)
            hole = (field(ln) << pos) & MASK[bw]
            self.write(a[0], ((base & ~hole) | ((ins & field(ln)) << pos)) & MASK[bw], bw)
            return pc + 1

        if op in ("bfind", "popc", "brev", "clz"):
            # The operand width comes from the instruction's own type: popc.b64, brev.b64 and
            # clz.b64 all exist, and taking 32 here silently ignored the high word.
            width = TYPE_WIDTH.get(ty, 32)
            x = self.read(a[1], width) & MASK[width]
            # popc, clz and bfind always produce .u32; brev produces the operand's own width.
            out_width = width if op == "brev" else 32
            if op == "popc":
                r = bin(x).count("1")
            elif op == "brev":
                r = int(format(x, "0%db" % width)[::-1], 2)
            elif op == "clz":
                r = width - x.bit_length()
            else:
                v = x
                if ty.startswith("s"):
                    v = (~v & MASK[width]) if _signed(v, width) < 0 else v
                if v == 0:
                    r = MASK[32]
                else:
                    pos = v.bit_length() - 1
                    r = (width - 1 - pos) if "shiftamt" in mods else pos
            self.write(a[0], r & MASK[out_width], out_width)
            return pc + 1
        if op in ("atom", "red"):
            return self._atomic(i, pc, op, mods)
        if op in ("bar", "membar", "fence"):
            return pc + 1  # single-thread execution: nothing to synchronise
        if op in ("shfl", "vote", "match", "activemask", "redux"):
            raise InterpError(f"{op}: warp-level instruction needs cooperating threads")
        raise InterpError(f"instruction {i.raw!r}")

    # -- instruction groups -----------------------------------------------------------
    def _is_float(self, ty: str) -> bool:
        return ty in ("f32", "f64", "f16")

    def _rdf(self, tok: str, ty: str) -> float:
        bits = self.read(tok, TYPE_WIDTH[ty])
        return {"f32": _bits_f32, "f64": _bits_f64, "f16": _bits_f16}[ty](bits)

    def _wrf(self, tok: str, v: float, ty: str) -> None:
        bits = {"f32": _f32_bits, "f64": _f64_bits, "f16": _f16_bits}[ty](v)
        self.write(tok, bits, TYPE_WIDTH[ty])

    @staticmethod
    def _unpack_h2(bits: int) -> tuple[float, float]:
        return _bits_f16(bits & 0xFFFF), _bits_f16((bits >> 16) & 0xFFFF)

    @staticmethod
    def _pack_h2(lo: float, hi: float) -> int:
        return (_f16_bits(lo) & 0xFFFF) | ((_f16_bits(hi) & 0xFFFF) << 16)

    def _half2_arith(self, i: Insn, pc: int, op: str) -> int:
        a = i.args
        lanes = [self._unpack_h2(self.read(t, 32)) for t in a[1:]]
        out = []
        for k in range(2):
            xs = [v[k] for v in lanes]
            if op == "add":
                v = xs[0] + xs[1]
            elif op == "sub":
                v = xs[0] - xs[1]
            elif op == "mul":
                v = xs[0] * xs[1]
            elif op == "fma":
                v = xs[0] * xs[1] + xs[2]
            elif op in ("min", "max") and "NaN" in i.mods and any(map(math.isnan, xs)):
                v = math.nan        # min/max.NaN return a canonical NaN if either input is NaN
            elif op == "min":
                v = _fmin(xs[0], xs[1])
            elif op == "max":
                v = _fmax(xs[0], xs[1])
            elif op == "abs":
                v = abs(xs[0])
            else:
                v = -xs[0]
            out.append(v)
        self.write(a[0], self._pack_h2(out[0], out[1]), 32)
        return pc + 1

    def _half2_cmp(self, cmp: str, x: float, y: float) -> bool:
        nan = math.isnan(x) or math.isnan(y)
        if cmp in ("equ", "neu", "ltu", "leu", "gtu", "geu") and nan:
            return True
        if nan:
            return cmp in ("ne", "neu", "nan")
        base = cmp.rstrip("u") if cmp not in ("num", "nan") else cmp
        return {"eq": x == y, "ne": x != y, "lt": x < y, "le": x <= y, "gt": x > y,
                "ge": x >= y, "num": True, "nan": False}[base]

    def _half2_set(self, i: Insn, pc: int, mods: list[str]) -> int:
        a = i.args
        cmp = mods[0]
        comb = next((m for m in mods if m in ("and", "or", "xor")), None)
        boolean_float = mods.count("f16x2") == 2  # set.CmpOp.f16x2.f16x2 -> 1.0h / 0.0h lanes
        la = self._unpack_h2(self.read(a[1], 32))
        lb = self._unpack_h2(self.read(a[2], 32))
        c = bool(self.read(a[3], 1)) if comb else True
        lanes = []
        for k in range(2):
            r = self._half2_cmp(cmp, la[k], lb[k])
            if comb:
                r = {"and": r and c, "or": r or c, "xor": r != c}[comb]
            lanes.append(r)
        if boolean_float:
            self.write(a[0], self._pack_h2(1.0 if lanes[0] else 0.0,
                                           1.0 if lanes[1] else 0.0), 32)
        else:
            self.write(a[0], (0xFFFF if lanes[0] else 0) | ((0xFFFF if lanes[1] else 0) << 16), 32)
        return pc + 1

    def _half2_setp(self, i: Insn, pc: int, mods: list[str]) -> int:
        a = i.args
        cmp = mods[0]
        comb = next((m for m in mods if m in ("and", "or", "xor")), None)
        dsts = [s.strip() for s in a[0].split("|")]
        la = self._unpack_h2(self.read(a[1], 32))
        lb = self._unpack_h2(self.read(a[2], 32))
        c = bool(self.read(a[3], 1)) if comb else True
        for k, d in enumerate(dsts[:2]):
            r = self._half2_cmp(cmp, la[k], lb[k])
            if comb:
                r = {"and": r and c, "or": r or c, "xor": r != c}[comb]
            self.preds[d] = r
        return pc + 1

    def _arith(self, i: Insn, pc: int, op: str, mods: list[str], ty: str, w: int) -> int:
        a = i.args
        if self._is_float(ty):
            xs = [self._rdf(t, ty) for t in a[1:]]
            ftz = "ftz" in mods and ty == "f32"
            if ftz:
                xs = [_flush_subnormal(x) for x in xs]
            mode = next((m for m in mods if m in ("rn", "rz", "rm", "rp")), "rn")
            exact = self._exact_float(op, xs, ty, mode, mods)
            if exact is not None:
                v = exact
            elif op == "add":
                v = xs[0] + xs[1]
            elif op == "sub":
                v = xs[0] - xs[1]
            elif op == "mul":
                v = xs[0] * xs[1]
            elif op in ("mad", "fma"):
                v = fma(xs[0], xs[1], xs[2])
            elif op == "div" and "approx" in mods and ty == "f32":
                v = _div_approx_f32(xs[0], xs[1], ftz)
            elif op == "div":
                v = _fdiv(xs[0], xs[1])
            elif op in ("min", "max") and "NaN" in mods and any(map(math.isnan, xs)):
                v = math.nan        # min/max.NaN return a canonical NaN if either input is NaN
            elif op == "min":
                v = _fmin(xs[0], xs[1])
            elif op == "max":
                v = _fmax(xs[0], xs[1])
            elif op == "abs":
                v = abs(xs[0])
            elif op == "neg":
                v = -xs[0]
            else:
                raise InterpError(f"float {op}")
            if ty == "f32" and exact is None:
                v = _bits_f32(_f32_bits(v))  # round through single precision
            if ftz:
                v = _flush_subnormal(v)
            if "sat" in mods:
                # NaN and -0.0 become +0.0: ptxas fuses mul and cvt.sat (FADD.SAT x + 0, which
                # turns -0.0 into +0.0) into FMUL.SAT, so the two must agree
                v = 0.0 if math.isnan(v) else min(max(v + 0.0, 0.0), 1.0)
            self._wrf(a[0], v, ty)
            return pc + 1
        signed = ty.startswith("s")
        wide = "wide" in mods
        hi = "hi" in mods
        src_w = w
        vals = []
        for t in a[1:]:
            raw = self.read(t, src_w)
            vals.append(_signed(raw, src_w) if signed else raw)
        if op == "add":
            r = vals[0] + vals[1]
        elif op == "sub":
            r = vals[0] - vals[1]
        elif op == "mul":
            r = vals[0] * vals[1]
            if hi:
                r >>= src_w
        elif op == "mad":
            r = vals[0] * vals[1]
            if hi:
                r >>= src_w
            r += vals[2]
        elif op == "min":
            r = min(vals)
        elif op == "max":
            r = max(vals)
        elif op == "abs":
            r = abs(vals[0])
        elif op == "neg":
            r = -vals[0]
        elif op == "rem":
            r = int(math.fmod(vals[0], vals[1])) if vals[1] else 0
        elif op == "div":
            r = int(vals[0] / vals[1]) if vals[1] else 0
        else:
            raise InterpError(f"integer {op}")
        out_w = src_w * 2 if wide else src_w
        self.write(a[0], r & MASK[out_w], out_w)
        return pc + 1

    @staticmethod
    def _exact_float(op: str, xs: list[float], ty: str, mode: str, mods: list[str]) -> float | None:
        """The once-rounded result where computing in double and rounding again could differ:
        every directed rounding mode, and f32 fma whose double result is an f32 midpoint.
        None means the ordinary double computation is already correctly rounded."""
        if op not in ("add", "sub", "mul", "mad", "fma", "div") or not all(map(math.isfinite, xs)):
            return None
        if op == "div" and ("approx" in mods or "full" in mods or xs[1] == 0):
            return None
        if mode == "rn":
            if ty != "f32" or op not in ("mad", "fma") or not is_f32_midpoint(fma(*xs)):
                return None
        f = [Fraction(x) for x in xs]
        q = {"add": lambda: f[0] + f[1], "sub": lambda: f[0] - f[1], "mul": lambda: f[0] * f[1],
             "mad": lambda: f[0] * f[1] + f[2], "fma": lambda: f[0] * f[1] + f[2],
             "div": lambda: f[0] / f[1]}[op]()
        if q != 0:
            return round_to(q, ty, mode)
        # An exact zero: products and quotients keep the sign of the operation; a sum of
        # opposite-signed terms is +0, or -0 when rounding towards -inf.
        if op in ("mul", "div"):
            return math.copysign(0.0, xs[0]) * math.copysign(1.0, xs[1])
        terms = ([xs[0], xs[1]] if op == "add" else [xs[0], -xs[1]] if op == "sub"
                 else [math.copysign(0.0, xs[0]) * math.copysign(1.0, xs[1]) if xs[0] * xs[1] == 0
                       else xs[0] * xs[1], xs[2]])
        signs = {math.copysign(1.0, t) for t in terms}
        if len(signs) == 1 and all(t == 0 for t in terms):
            return math.copysign(0.0, signs.pop())
        return -0.0 if mode == "rm" else 0.0

    def _logic(self, i: Insn, pc: int, op: str, ty: str, w: int) -> int:
        a = i.args
        if ty == "pred":
            xs = [bool(self.read(t, 1)) for t in a[1:]]
            r = {"and": lambda: xs[0] and xs[1], "or": lambda: xs[0] or xs[1],
                 "xor": lambda: xs[0] != xs[1], "not": lambda: not xs[0]}[op]()
            self.preds[a[0]] = r
            return pc + 1
        if op == "not":
            self.write(a[0], ~self.read(a[1], w) & MASK[w], w)
            return pc + 1
        if op == "cnot":
            self.write(a[0], 1 if self.read(a[1], w) == 0 else 0, w)
            return pc + 1
        x = self.read(a[1], w)
        y = self.read(a[2], 32 if op in ("shl", "shr") else w)
        if op == "and":
            r = x & y
        elif op == "or":
            r = x | y
        elif op == "xor":
            r = x ^ y
        elif op == "shl":
            r = x << y if y < w else 0
        else:
            if ty.startswith("s"):
                r = _signed(x, w) >> min(y, w - 1)
            else:
                r = x >> y if y < w else 0
        self.write(a[0], r & MASK[w], w)
        return pc + 1

    def _setp(self, i: Insn, pc: int, mods: list[str], ty: str, w: int) -> int:
        a = i.args
        cmp = mods[0]
        if cmp in ("ftz", "sat") and len(mods) > 1:
            cmp = mods[1]
        dsts = [a[0]]
        rest = a[1:]
        if "|" in a[0]:
            dsts = [s.strip() for s in a[0].split("|")]
        combine = next((m for m in mods if m in ("and", "or", "xor")), None)
        if self._is_float(ty):
            x, y = self._rdf(rest[0], ty), self._rdf(rest[1], ty)
            nan = math.isnan(x) or math.isnan(y)
            base = {"eq": lambda: x == y, "ne": lambda: x != y, "lt": lambda: x < y,
                    "le": lambda: x <= y, "gt": lambda: x > y, "ge": lambda: x >= y,
                    "equ": lambda: nan or x == y, "neu": lambda: nan or x != y,
                    "ltu": lambda: nan or x < y, "leu": lambda: nan or x <= y,
                    "gtu": lambda: nan or x > y, "geu": lambda: nan or x >= y,
                    "num": lambda: not nan, "nan": lambda: nan}[cmp]()
            if nan and cmp in ("eq", "ne", "lt", "le", "gt", "ge"):
                base = cmp == "ne"
        else:
            signed = ty.startswith("s")
            x = self.read(rest[0], w)
            y = self.read(rest[1], w)
            if signed:
                x, y = _signed(x, w), _signed(y, w)
            base = {"eq": lambda: x == y, "ne": lambda: x != y, "lt": lambda: x < y,
                    "le": lambda: x <= y, "gt": lambda: x > y, "ge": lambda: x >= y,
                    "lo": lambda: x < y, "ls": lambda: x <= y, "hi": lambda: x > y,
                    "hs": lambda: x >= y}[cmp]()
        if combine:
            c = bool(self.read(rest[2], 1))
            base = {"and": base and c, "or": base or c, "xor": base != c}[combine]
        self.preds[dsts[0]] = base
        if len(dsts) > 1:
            self.preds[dsts[1]] = not base
        return pc + 1

    ATOMIC_KINDS = ("add", "min", "max", "and", "or", "xor", "exch", "cas", "inc", "dec")

    def _atomic(self, i: Insn, pc: int, op: str, mods: list[str]) -> int:
        """Read-modify-write. Threads run one at a time here, so the sequence is already
        serialised and the old value returned to each thread is the one it would observe."""
        kind = next((m for m in mods if m in self.ATOMIC_KINDS), None)
        if kind is None:
            raise InterpError(f"atomic without an operation: {i.raw}")
        ty = mods[-1]
        w = TYPE_WIDTH.get(ty, 32)
        nbytes = w // 8
        returning = op == "atom"
        a = i.args
        dst = a[0] if returning else None
        addr_tok = a[1] if returning else a[0]
        vals = a[2:] if returning else a[1:]
        old = int.from_bytes(self.load(addr_tok, nbytes), "little")
        if ty == "f16x2":
            # each half separately, rounded to nearest (.noftz: subnormals kept)
            if kind != "add" or "noftz" not in mods:
                raise InterpError(f"f16x2 atomic form not modelled: {i.raw}")
            y = self.read(vals[0], 32)
            halves = [_f16_bits(_bits_f16((old >> s_) & 0xFFFF) + _bits_f16((y >> s_) & 0xFFFF)) & 0xFFFF
                      for s_ in (0, 16)]
            self.store(addr_tok, (halves[0] | halves[1] << 16).to_bytes(4, "little"))
            if returning and dst is not None:
                self.write(dst, old, 32)
            return pc + 1
        is_float = ty in ("f32", "f64", "f16")
        if is_float:
            to_f = {"f32": _bits_f32, "f64": _bits_f64, "f16": _bits_f16}[ty]
            of_f = {"f32": _f32_bits, "f64": _f64_bits, "f16": _f16_bits}[ty]
            x = to_f(old)
            y = to_f(self.read(vals[0], w))
            if kind == "add":
                new = of_f(x + y)
            elif kind == "min":
                new = of_f(_fmin(x, y))
            elif kind == "max":
                new = of_f(_fmax(x, y))
            elif kind == "exch":
                new = self.read(vals[0], w)
            else:
                raise InterpError(f"float atomic {kind} is not modelled")
        elif kind == "cas":
            cmp_v = self.read(vals[0], w)
            val_v = self.read(vals[1], w)
            new = val_v if old == cmp_v else old
        elif kind == "exch":
            new = self.read(vals[0], w)
        elif kind in ("inc", "dec"):
            limit = self.read(vals[0], w)
            if kind == "inc":
                new = 0 if old >= limit else old + 1
            else:
                new = limit if old == 0 else old - 1
        else:
            y = self.read(vals[0], w)
            signed = ty.startswith("s")
            xs, ys = (_signed(old, w), _signed(y, w)) if signed else (old, y)
            new = {"add": xs + ys, "and": xs & ys, "or": xs | ys, "xor": xs ^ ys,
                   "min": min(xs, ys), "max": max(xs, ys)}[kind]
        self.store(addr_tok, (new & MASK[w]).to_bytes(nbytes, "little"))
        if returning and dst is not None:
            self.write(dst, old, w)
        return pc + 1

    def _cvt(self, i: Insn, pc: int, mods: list[str]) -> int:
        a = i.args
        types = [m for m in mods if m in TYPE_WIDTH]
        if len(types) < 2:
            raise InterpError(f"cvt without two types: {i.raw}")
        dst_t, src_t = types[0], types[1]
        if dst_t == "f16x2" and src_t == "f32" and len(a) == 3:
            # cvt.rn.f16x2.f32 d, a, b : the first source becomes the HIGH half
            hi = _bits_f32(self.read(a[1], 32))
            lo = _bits_f32(self.read(a[2], 32))
            self.write(a[0], self._pack_h2(lo, hi), 32)
            return pc + 1
        if src_t == "f16x2" or dst_t == "f16x2":
            raise InterpError(f"cvt form not modelled: {i.raw}")
        dw, sw = TYPE_WIDTH[dst_t], TYPE_WIDTH[src_t]
        rounding = next((m for m in mods if m in ("rn", "rz", "rm", "rp", "rni", "rzi",
                                                  "rmi", "rpi")), None)
        if self._is_float(src_t) and self._is_float(dst_t):
            x = self._rdf(a[1], src_t)
            if "ftz" in mods and src_t == "f32":
                x = _flush_subnormal(x)
            # The integral rounding modes round to a whole number while keeping the float type,
            # which is how truncf, floorf, ceilf and rintf are expressed. Ignoring the mode here
            # made both sides of the comparison agree on a value neither should produce.
            if rounding in ("rni", "rzi", "rmi", "rpi") and math.isfinite(x):
                rounded = float({"rni": lambda v: float(round(v)), "rzi": math.trunc,
                                 "rmi": math.floor, "rpi": math.ceil}[rounding](x))
                # Rounding to an integral value preserves the sign of zero: trunc(-0.125) is
                # -0.0, not +0.0. Python's trunc/floor/ceil return ints and drop that sign,
                # which made this interpreter disagree with a correct translation of -RZ.
                x = math.copysign(0.0, x) if rounded == 0.0 else rounded
            if "sat" in mods:
                # .sat clamps to [0.0, 1.0] and turns NaN into +0.0. cvt.sat.f32.f32 is
                # __saturatef, which ptxas compiles to FADD.SAT x + 0, so -0.0 comes out +0.0
                x = 0.0 if math.isnan(x) else min(max(x + 0.0, 0.0), 1.0)
            if dst_t == "f16" and rounding in ("rz", "rm", "rp"):
                self.write(a[0], _f16_directed_bits(x, rounding), 16)
                return pc + 1
            if dst_t == "f32" and src_t == "f64" and rounding in ("rz", "rm", "rp") \
                    and math.isfinite(x) and x != 0:
                from fractions import Fraction
                from .exactmath import round_to
                self.write(a[0], _f32_bits(round_to(Fraction(x), "f32", rounding)), 32)
                return pc + 1
            self._wrf(a[0], x, dst_t)
            return pc + 1
        if self._is_float(src_t):  # float -> integer
            x = self._rdf(a[1], src_t)
            if "ftz" in mods and src_t == "f32":
                x = _flush_subnormal(x)
            if math.isnan(x):
                v = 0
            elif math.isinf(x):
                v = 1 << 70 if x > 0 else -(1 << 70)   # saturates below
            else:
                f = {"rzi": math.trunc, "rmi": math.floor, "rpi": math.ceil}.get(rounding)
                if f is None:
                    v = int(round(x))
                else:
                    v = int(f(x))
            lo, hi = ((-(1 << (dw - 1)), (1 << (dw - 1)) - 1) if dst_t.startswith("s")
                      else (0, MASK[dw]))
            v = max(lo, min(hi, v))
            self.write(a[0], v & MASK[dw], dw)
            return pc + 1
        if self._is_float(dst_t):  # integer -> float
            raw = self.read(a[1], sw)
            x = _signed(raw, sw) if src_t.startswith("s") else raw
            if dst_t in ("f32", "f64"):
                self.write(a[0], _int_to_float_bits(int(x), dst_t, rounding or "rn"), dw)
                return pc + 1
            self._wrf(a[0], float(x), dst_t)
            return pc + 1
        raw = self.read(a[1], sw)
        v = _signed(raw, sw) if src_t.startswith("s") and dw > sw else raw
        self.write(a[0], v & MASK[dw], dw)
        return pc + 1


class Group:
    """Lockstep execution of several threads, so cooperative instructions can be validated.

    A group is a whole CUDA block, which is what shared memory and barriers need, and warp-level
    instructions address lanes within each 32-thread slice of it.

    Divergence is not modelled: every active thread must take the same branch. That covers the
    warp-uniform control flow ptxas produces for shuffle reductions and tiled shared-memory
    kernels, and anything else raises rather than silently computing with the wrong neighbours.
    Under true lockstep a barrier is a no-op, because every thread arrives at it together.
    """

    WARP = 32

    def __init__(self, prog: Program, mem: Memory, params: dict[str, bytes], width: int,
                 shared_base: dict[str, int] | None = None, global_base: dict[str, int] | None = None):
        self.p = prog
        self.width = width
        param_base = place_params(mem, params)
        if global_base is None:
            global_base = _alloc_data(prog, mem)
        self.lanes = [Interpreter(prog, mem, params, shared_base, param_base, global_base)
                      for _ in range(width)]

    def _warp_values(self, index: int) -> range:
        """The indices of the warp containing `index`."""
        base = index - (index % self.WARP)
        return range(base, min(base + self.WARP, self.width))

    def _shuffle(self, insn: Insn, active: list[bool]) -> None:
        mode = next((m for m in insn.mods if m in ("idx", "up", "down", "bfly")), None)
        if mode is None:
            raise InterpError(f"shfl without a mode: {insn.raw}")
        dst_regs = [s.strip() for s in insn.args[0].split("|")]
        values = [lane.read(insn.args[1], 32) for lane in self.lanes]
        for i, lane in enumerate(self.lanes):
            if not active[i]:
                continue
            b = lane.read(insn.args[2], 32)
            c = lane.read(insn.args[3], 32)
            if (c & 0x1F) != 0x1F:
                raise InterpError(f"shfl with a sub-warp segment mask {c:#x} is not modelled")
            warp = self._warp_values(i)
            my_lane = i % self.WARP
            if mode == "bfly":
                target, ok = my_lane ^ (b & 0x1F), True
            elif mode == "idx":
                target, ok = b & 0x1F, True
            elif mode == "up":
                target = my_lane - b
                ok = target >= 0
            else:
                target = my_lane + b
                ok = target < self.WARP
            src = warp.start + target if ok and warp.start + target < self.width else i
            lane.regs[dst_regs[0]] = values[src]
            if len(dst_regs) > 1:
                lane.preds[dst_regs[1]] = ok

    def _vote(self, insn: Insn, active: list[bool]) -> None:
        """vote.sync.{ballot.b32,any.pred,all.pred,uni.pred} d, p, membermask."""
        kind = next((m for m in insn.mods if m in ("ballot", "any", "all", "uni")), None)
        if kind is None:
            raise InterpError(f"vote without a kind: {insn.raw}")
        src = insn.args[1]
        for i, lane in enumerate(self.lanes):
            if not active[i]:
                continue
            warp = self._warp_values(i)
            bits, votes = 0, []
            for j in warp:
                if not active[j]:
                    continue
                v = bool(self.lanes[j].preds.get(src, False))
                votes.append(v)
                if v:
                    bits |= 1 << (j % self.WARP)
            if kind == "ballot":
                lane.regs[insn.args[0]] = bits & MASK[32]
            elif kind == "any":
                lane.preds[insn.args[0]] = any(votes)
            elif kind == "all":
                lane.preds[insn.args[0]] = all(votes)
            else:
                lane.preds[insn.args[0]] = all(votes) or not any(votes)

    def _redux(self, insn: Insn, active: list[bool]) -> None:
        """redux.sync.{add,min,max,and,or,xor}.{u32,s32,b32} d, a, membermask."""
        kinds = ("add", "min", "max", "and", "or", "xor")
        kind = next((m for m in insn.mods if m in kinds), None)
        if kind is None:
            raise InterpError(f"redux without a kind: {insn.raw}")
        ty = next((m for m in insn.mods if m in ("u32", "s32", "b32")), "u32")
        for i, lane in enumerate(self.lanes):
            if not active[i]:
                continue
            vals = []
            for j in self._warp_values(i):
                if not active[j]:
                    continue
                v = self.lanes[j].read(insn.args[1], 32)
                vals.append(_signed(v, 32) if ty == "s32" else v)
            if not vals:
                continue
            if kind == "add":
                r = sum(vals)
            elif kind == "min":
                r = min(vals)
            elif kind == "max":
                r = max(vals)
            else:
                r = vals[0]
                for v in vals[1:]:
                    r = {"and": r & v, "or": r | v, "xor": r ^ v}[kind]
            lane.regs[insn.args[0]] = r & MASK[32]

    # -- tensor-core collectives. Layouts are the PTX ISA's fragment formulas (sections
    # "Matrix Fragments for mma.m16n8k16 with floating point type", "... for mma.m16n8k32" and
    # "ldmatrix"), with groupID = laneid >> 2 and threadID_in_group = laneid % 4.

    def _whole_warps(self, insn: Insn, active: list[bool]):
        if self.width % self.WARP:
            raise InterpError(f"{insn.op} needs whole warps; the block has {self.width} threads")
        for w in range(0, self.width, self.WARP):
            lanes = range(w, w + self.WARP)
            if not any(active[i] for i in lanes):
                continue
            if not all(active[i] for i in lanes):
                raise InterpError(f"{insn.op} with part of a warp inactive is undefined")
            yield w

    def _ldmatrix(self, insn: Insn, active: list[bool]) -> None:
        mods = insn.mods
        if "m8n8" not in mods or "b16" not in mods:
            raise InterpError(f"ldmatrix form not modelled: {insn.raw}")
        num = next(int(m[1:]) for m in mods if m in ("x1", "x2", "x4"))
        trans = "trans" in mods
        dsts = [d.strip() for d in _split_args(insn.args[0].strip().strip("{}"))]
        for w in self._whole_warps(insn, active):
            # threads 8m..8m+7 give the row addresses of matrix m
            rows = [self.lanes[w + j]._addr(insn.args[1])[0] for j in range(8 * num)]
            mem = self.lanes[w].mem

            def h(addr: int) -> int:
                return int.from_bytes(mem.read(addr, 2), "little")
            for t in range(self.WARP):
                g, q = t >> 2, t % 4
                for m in range(num):
                    if trans:   # element (row, col) of the transposed matrix is M[col][row]
                        lo = h(rows[8 * m + 2 * q] + 2 * g)
                        hi = h(rows[8 * m + 2 * q + 1] + 2 * g)
                    else:       # four threads per row, two consecutive elements each
                        lo = h(rows[8 * m + g] + 4 * q)
                        hi = h(rows[8 * m + g] + 4 * q + 2)
                    self.lanes[w + t].write(dsts[m], lo | hi << 16, 32)

    def _movmatrix(self, insn: Insn, active: list[bool]) -> None:
        """movmatrix.sync.aligned.m8n8.trans.b16: transpose an 8x8 b16 matrix held one row per
        four lanes, two elements each (the ldmatrix layout)."""
        if not {"m8n8", "trans", "b16"} <= set(insn.mods):
            raise InterpError(f"movmatrix form not modelled: {insn.raw}")
        dst, src = insn.args[0].strip(), insn.args[1].strip()
        for w in self._whole_warps(insn, active):
            vals = [self.lanes[w + t].read(src, 32) for t in range(self.WARP)]

            def elem(r: int, c: int) -> int:
                return (vals[r * 4 + c // 2] >> (16 * (c % 2))) & 0xFFFF
            for t in range(self.WARP):
                g, q = t >> 2, t % 4
                self.lanes[w + t].write(dst, elem(2 * q, g) | elem(2 * q + 1, g) << 16, 32)

    def _mma(self, insn: Insn, active: list[bool]) -> None:
        mods = insn.mods
        types = [m for m in mods if m in ("f16", "f32", "bf16", "s8", "u8", "s32")]
        shape = next((m for m in mods if m.startswith("m") and "n" in m and "k" in m), "")
        if "row" not in mods or "col" not in mods or len(types) != 4:
            raise InterpError(f"mma form not modelled: {insn.raw}")
        dt, at, bt, ct = types
        sat = "satfinite" in mods
        vec = [[x.strip() for x in _split_args(arg.strip().strip("{}"))] for arg in insn.args[:4]]
        if shape == "m16n8k16" and at in ("f16", "bf16"):
            K = 16

            def a_pos(i, g, q):
                return (g if i < 2 or 4 <= i < 6 else g + 8), q * 2 + (i & 1) + (8 if i >= 4 else 0)

            def b_pos(i, g, q):
                return q * 2 + (i & 1) + (8 if i >= 2 else 0), g
            per_reg = 2
        elif shape == "m16n8k32" and at in ("s8", "u8"):
            K = 32

            def a_pos(i, g, q):
                return (g if i < 4 or 8 <= i < 12 else g + 8), q * 4 + (i & 3) + (16 if i >= 8 else 0)

            def b_pos(i, g, q):
                return q * 4 + (i & 3) + (16 if i >= 4 else 0), g
            per_reg = 4
        else:
            raise InterpError(f"mma shape/type not modelled: {insn.raw}")

        def unpack(word: int, ty: str) -> list:
            if ty == "f16":
                return [struct.unpack("<e", (word >> s & 0xFFFF).to_bytes(2, "little"))[0] for s in (0, 16)]
            if ty == "bf16":
                return [_bits_f32((word >> s & 0xFFFF) << 16) for s in (0, 16)]
            if ty in ("s8", "u8"):
                bs = [(word >> (8 * j)) & 0xFF for j in range(4)]
                return [v - 256 if ty == "s8" and v > 127 else v for v in bs]
            raise InterpError(f"mma element type {ty}")

        def c_elems(lane, names: list[str], ty: str) -> list:
            if ty == "f16":
                return [e for n in names for e in unpack(lane.read(n, 32), "f16")]
            if ty == "f32":
                return [_bits_f32(lane.read(n, 32)) for n in names]
            return [_signed(lane.read(n, 32), 32) for n in names]

        for w in self._whole_warps(insn, active):
            A = [[0] * K for _ in range(16)]
            B = [[0] * 8 for _ in range(K)]
            C = [[0] * 8 for _ in range(16)]
            for t in range(self.WARP):
                lane, g, q = self.lanes[w + t], t >> 2, t % 4
                a_el = [e for n in vec[1] for e in unpack(lane.read(n, 32), at)]
                b_el = [e for n in vec[2] for e in unpack(lane.read(n, 32), bt)]
                c_el = c_elems(lane, vec[3], ct)
                if len(a_el) != 4 * per_reg or len(b_el) != 2 * per_reg or len(c_el) != 4:
                    raise InterpError(f"mma fragment sizes do not match {shape}: {insn.raw}")
                for i, v in enumerate(a_el):
                    r, c = a_pos(i, g, q)
                    A[r][c] = v
                for i, v in enumerate(b_el):
                    r, c = b_pos(i, g, q)
                    B[r][c] = v
                for i, v in enumerate(c_el):
                    C[g if i < 2 else g + 8][q * 2 + (i & 1)] = v
            for t in range(self.WARP):
                lane, g, q = self.lanes[w + t], t >> 2, t % 4
                outs = []
                for i in range(4):
                    r, c = (g if i < 2 else g + 8), q * 2 + (i & 1)
                    if dt == "s32":
                        v = sum(A[r][k] * B[k][c] for k in range(K)) + C[r][c]
                        v = max(-2**31, min(2**31 - 1, v)) if sat else v
                        outs.append(v & MASK[32])
                    else:
                        # the exact sum of the products and C, rounded once; the hardware's
                        # internal order and precision are implementation-defined
                        v = math.fsum([A[r][k] * B[k][c] for k in range(K)] + [C[r][c]])
                        outs.append(v)
                if dt == "f32":
                    for n, v in zip(vec[0], outs):
                        lane.write(n, _f32_bits(v), 32)
                elif dt == "f16":
                    halves = [_f16_bits_of(v) for v in outs]
                    lane.write(vec[0][0], halves[0] | halves[1] << 16, 32)
                    lane.write(vec[0][1], halves[2] | halves[3] << 16, 32)
                else:
                    for n, v in zip(vec[0], outs):
                        lane.write(n, v, 32)

    def run(self, threads: list[Thread], max_steps: int = 2_000_000) -> None:
        if len(threads) != self.width:
            raise InterpError(f"group of {self.width} needs that many threads")
        for lane, th in zip(self.lanes, threads):
            lane.thread = th
            lane.regs = {}
            lane.preds = {}
        pc, steps = 0, 0
        active = [True] * self.width
        while any(active) and pc < len(self.p.insns):
            steps += 1
            if steps > max_steps:
                raise InterpError("step limit exceeded in lockstep mode")
            insn = self.p.insns[pc]
            running = list(active)
            if insn.pred is not None:
                name, negate = insn.pred
                for i, lane in enumerate(self.lanes):
                    if running[i] and lane.preds.get(name, False) == negate:
                        running[i] = False
            if insn.op == "shfl":
                self._shuffle(insn, running)
                pc += 1
                continue
            if insn.op == "vote":
                self._vote(insn, running)
                pc += 1
                continue
            if insn.op == "redux":
                self._redux(insn, running)
                pc += 1
                continue
            if insn.op == "ldmatrix":
                self._ldmatrix(insn, running)
                pc += 1
                continue
            if insn.op == "movmatrix":
                self._movmatrix(insn, running)
                pc += 1
                continue
            if insn.op == "mma":
                self._mma(insn, running)
                pc += 1
                continue
            if insn.op == "activemask":
                for w in range(0, self.width, self.WARP):
                    lanes = range(w, min(w + self.WARP, self.width))
                    mask = sum(1 << (i - w) for i in lanes if running[i])
                    for i in lanes:
                        if running[i]:
                            self.lanes[i].write(insn.args[0], mask, 32)
                pc += 1
                continue
            if insn.op in ("bar", "barrier", "membar", "fence"):
                # a no-op under lockstep: every thread is already at this instruction
                pc += 1
                continue
            targets = set()
            if insn.op in ("bra", "ret", "exit") and any(active[i] and not running[i]
                                                         for i in range(self.width)):
                # threads masked off by the predicate fall through, which is divergence
                targets.add(pc + 1)
            for i, lane in enumerate(self.lanes):
                if not running[i]:
                    continue
                nxt = lane.execute(insn, pc)
                if nxt is None:
                    active[i] = False
                    targets.add("exit")
                else:
                    targets.add(nxt)
            if not any(running):
                pc += 1
                continue
            if len(targets) > 1:
                raise InterpError(f"divergent control flow at {insn.raw!r}: lockstep mode "
                                  "requires every active thread to take the same path")
            only = targets.pop()
            pc = pc + 1 if only == "exit" else only


Warp = Group  # the warp-width case, kept under its original name


def _shared_sizes(prog: "Program", dynamic_shared: int) -> dict[str, int]:
    """Bytes to allocate per shared array. An extern array is the launch's dynamic shared
    memory. Like CUDA, every extern array names the same region, so they share one base."""
    return {name: (dynamic_shared if name in prog.extern_shared else nbytes)
            for name, nbytes in prog.shared.items()}


def _alloc_shared(prog: "Program", mem: "Memory", dynamic_shared: int) -> dict[str, int]:
    sizes = _shared_sizes(prog, dynamic_shared)
    base: dict[str, int] = {}
    dyn = None
    for name, nbytes in sizes.items():
        if name in prog.extern_shared:
            if dyn is None:
                dyn = mem.alloc(max(nbytes, 1))
            base[name] = dyn
        else:
            base[name] = mem.alloc(max(nbytes, 1))
    return base


def run_kernel_warp(ptx: str, params: dict[str, bytes], mem: Memory,
                    grid: tuple[int, int, int], block: tuple[int, int, int],
                    dynamic_shared: int = 0, entry: str | None = None) -> None:
    """Execute the grid in lockstep groups. Each block runs as one group, so shared memory and
    barriers behave, and the block size must be a multiple of the warp width."""
    prog = parse_ptx(ptx, entry)
    size = block[0] * block[1] * block[2]
    if size % Group.WARP:
        raise InterpError("lockstep mode needs a block size that is a multiple of 32")
    global_base = _alloc_data(prog, mem)   # module variables: one copy for the whole grid
    for bz in range(grid[2]):
        for by in range(grid[1]):
            for bx in range(grid[0]):
                shared_base = _alloc_shared(prog, mem, dynamic_shared)
                group = Group(prog, mem, params, size, shared_base, global_base)
                flat = [(tx, ty, tz) for tz in range(block[2]) for ty in range(block[1])
                        for tx in range(block[0])]
                group.run([Thread(t, (bx, by, bz), block, grid) for t in flat])


run_kernel_block = run_kernel_warp



def run_kernel(ptx: str, params: dict[str, bytes], mem: Memory, grid: tuple[int, int, int],
               block: tuple[int, int, int], dynamic_shared: int = 0,
               entry: str | None = None) -> None:
    """Execute every thread of the grid, one at a time, over a shared memory image.

    Shared arrays are allocated per block, as in lockstep mode, so kernels that use shared
    memory without threads cooperating (each thread using only its own slot) can run here.
    Lockstep mode would reject the divergence of their guard branch.
    """
    prog = parse_ptx(ptx, entry)
    missing = [p.name for p in prog.params if p.name not in params]
    if missing:
        raise InterpError(f"no value supplied for parameter(s) {missing}")
    global_base = _alloc_data(prog, mem)   # module variables: one copy for the whole grid
    for bz in range(grid[2]):
        for by in range(grid[1]):
            for bx in range(grid[0]):
                shared_base = _alloc_shared(prog, mem, dynamic_shared)
                interp = Interpreter(prog, mem, params, shared_base, global_base=global_base)
                for tz in range(block[2]):
                    for tyi in range(block[1]):
                        for tx in range(block[0]):
                            interp.run_thread(Thread((tx, tyi, tz), (bx, by, bz), block, grid))
