"""Parse nvdisasm text into a structured instruction IR.

`nvdisasm -c <cubin>` prints, per kernel section, lines like:

        /*0000*/                   MOV R1, c[0x0][0x28] ;
        /*0050*/               @P0 EXIT ;
        /*0090*/                   IMAD.WIDE R4, R6.reuse, R7.reuse, c[0x0][0x168] ;
        /*00e0*/                   STG.E [R6.64], R9 ;
    .L_x_0:
        /*0100*/                   BRA `(.L_x_0);

This module turns that into `Kernel` objects holding `Instr(addr, pred, op, mods, operands)`.
It is deliberately syntax-only: no semantics live here, so the parser can be tested against
real disassembly independently of the instruction semantics in isa.py.

Operand notes that matter for correctness:
  * `.reuse` is a register-cache scheduling hint with no semantic effect; it is dropped.
  * `R2.64` / `R4.128` name aligned register *groups* starting at that register.
  * `RZ` reads as zero and discards writes; `URZ` and `PT` are the uniform/predicate equivalents.
  * `-R5`, `|R5|` and `!P0` are operand modifiers, kept on the operand.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

RZ_NUM, URZ_NUM, PT_NUM = 255, 63, 7


@dataclass(frozen=True)
class Reg:
    num: int
    size: int = 32          # 32, 64 or 128: the width of the register group
    neg: bool = False       # -R5
    absolute: bool = False  # |R5|
    invert: bool = False    # ~R5 (bitwise, used by LOP3)
    sel: str = ""           # sub-word selector, e.g. H0_H0 (broadcast the low half), H1, B2

    @property
    def is_zero(self) -> bool:
        return self.num == RZ_NUM

    def __str__(self) -> str:
        base = "RZ" if self.is_zero else f"R{self.num}"
        if self.size != 32:
            base += f".{self.size}"
        if self.sel:
            base += f".{self.sel}"
        if self.absolute:
            base = f"|{base}|"
        if self.invert:
            base = f"~{base}"
        return ("-" if self.neg else "") + base


@dataclass(frozen=True)
class UReg:
    num: int
    size: int = 32
    neg: bool = False
    invert: bool = False    # ~UR4 (bitwise, used by LOP3)

    @property
    def is_zero(self) -> bool:
        return self.num == URZ_NUM

    def __str__(self) -> str:
        return ("-" if self.neg else "") + ("~" if self.invert else "") + (
            "URZ" if self.is_zero else f"UR{self.num}")


@dataclass(frozen=True)
class Pred:
    num: int
    negated: bool = False
    uniform: bool = False   # UP0..UP6 / UPT live in the uniform datapath's own predicate file

    @property
    def is_true(self) -> bool:
        return self.num == PT_NUM and not self.negated

    def __str__(self) -> str:
        stem = "UP" if self.uniform else "P"
        name = f"{stem}T" if self.num == PT_NUM else f"{stem}{self.num}"
        return ("!" if self.negated else "") + name


@dataclass(frozen=True)
class Const:
    """A constant-bank reference, c[bank][offset]."""
    bank: int
    offset: int
    size: int = 32
    neg: bool = False
    absolute: bool = False
    sel: str = ""           # half-word swizzle of a packed-half operand, e.g. H0_H0

    def __str__(self) -> str:
        s = f"c[{self.bank:#x}][{self.offset:#x}]" + (f".{self.sel}" if self.sel else "")
        if self.absolute:
            s = f"|{s}|"
        return ("-" if self.neg else "") + s


@dataclass(frozen=True)
class ConstIdx:
    """A register-indexed constant-bank reference, c[bank][Rn+offset], read by LDC. Kernels use
    it to index into an array inside a by-value struct parameter."""
    bank: int
    reg: int
    offset: int
    uniform: bool = False   # c[0x0][URn+off]

    def __str__(self) -> str:
        return f"c[{self.bank:#x}][{'U' if self.uniform else ''}R{self.reg}+{self.offset:#x}]"


@dataclass(frozen=True)
class Imm:
    value: int | float
    is_float: bool = False

    def __str__(self) -> str:
        return repr(self.value) if self.is_float else f"{self.value:#x}"


@dataclass(frozen=True)
class HalfPair:
    """A packed f16x2 immediate. nvdisasm prints it as two values, the high half first:
    `HFMA2 R3, R3, R4, 0.125, -1.5` adds -1.5 to the low lane and 0.125 to the high one.
    Established by differential test (half2_imm), not assumed."""
    hi: float
    lo: float

    def __str__(self) -> str:
        return f"{self.hi!r}, {self.lo!r}"


@dataclass(frozen=True)
class SReg:
    """A special register read by S2R, e.g. SR_TID.X."""
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Mem:
    base: Reg | None = None
    offset: int = 0
    ureg: UReg | None = None

    def __str__(self) -> str:
        parts = [str(self.base)] if self.base is not None else []
        if self.ureg is not None:
            parts.append(str(self.ureg))
        if self.offset:
            parts.append(f"{self.offset:#x}")
        return "[" + "+".join(parts) + "]"


@dataclass(frozen=True)
class Label:
    name: str

    def __str__(self) -> str:
        return f"`({self.name})"


@dataclass(frozen=True)
class Reloc:
    """`32@lo((sym + .L_x_N@srel))`: the low or high half of a code address that the loader
    fills in. Kernels put the return address of a call to another function there."""
    half: str          # "lo" or "hi"
    symbol: str
    label: str = ""    # a label inside `symbol`'s section, or "" for the symbol itself

    def __str__(self) -> str:
        target = f"{self.symbol} + {self.label}@srel" if self.label else self.symbol
        return f"32@{self.half}(({target}))"


@dataclass(frozen=True)
class Scoreboard:
    """SBn: a dependency scoreboard, waited on by DEPBAR (n is 0-5)."""
    num: int

    def __str__(self) -> str:
        return f"SB{self.num}"


@dataclass(frozen=True)
class PredFile:
    """The whole predicate register file, named `PR` by P2R and R2P."""

    def __str__(self) -> str:
        return "PR"


@dataclass(frozen=True)
class Barrier:
    num: int

    def __str__(self) -> str:
        return f"B{self.num}"


Operand = (Reg | UReg | Pred | Const | ConstIdx | Imm | HalfPair | SReg | Mem | Label | Barrier
           | PredFile | Reloc | Scoreboard)


@dataclass
class Instr:
    addr: int
    op: str
    mods: tuple[str, ...] = ()
    operands: tuple[Operand, ...] = ()
    pred: Pred | None = None
    raw: str = ""

    def mod(self, *names: str) -> bool:
        return any(n in self.mods for n in names)

    @property
    def key(self) -> str:
        """Opcode with its modifiers, as the histogram in the research notes spells it."""
        return ".".join((self.op,) + self.mods)

    def __str__(self) -> str:
        p = f"@{self.pred} " if self.pred is not None else ""
        return f"{p}{self.key} " + ", ".join(str(o) for o in self.operands)


@dataclass
class Kernel:
    name: str
    instrs: list[Instr] = field(default_factory=list)
    labels: dict[str, int] = field(default_factory=dict)  # label -> index into instrs
    registers: int = 0

    def opcode_histogram(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.instrs:
            out[i.key] = out.get(i.key, 0) + 1
        return out


# -- lexing ---------------------------------------------------------------------------------

_CTRL = re.compile(r"/\*\s*0x[0-9a-f]+\s*\*/")
_INSN = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s*(?:@(!?(?:UP\d|UPT|P\d|PT))\s+)?(.+?)\s*;?\s*$")
_LABEL = re.compile(r"^\s*([.$A-Za-z_][\w$.]*):\s*$")
_SECTION = re.compile(r'^\s*\.section\s+\.text\.([^,\s]+)')
_REGCOUNT = re.compile(r'SHI_REGISTERS=(\d+)')
# Sub-word selectors (half-word and byte) plus the address-scaling modifiers ptxas uses for
# indexed shared-memory access, where R9.X4 means the register is scaled by 4 to form the address.
_SEL = (r"H0_H0|H1_H1|H0_H1|H1_H0|H0|H1|B0_B0|B1_B1|B2_B2|B3_B3|B0|B1|B2|B3"
        r"|X4|X8|X16|X32|X64|ROW|COL")
_REG = re.compile(r"^(-)?(\|)?(~)?(R\d+|RZ)(?:\.(64|128))?(?:\.(" + _SEL + r"))?(\|)?$")
_UREG = re.compile(r"^(-)?(~)?(UR\d+|URZ)(?:\.(64|128))?$")
_CONSTIDX = re.compile(r"^c\[(0x[0-9a-f]+)\]\[(U?)R(\d+)(?:\+(-?0x[0-9a-f]+))?\]$")
_RELOC = re.compile(r"^32@(lo|hi)\(\(\s*([^\s()+]+)(?:\s*\+\s*([.$\w]+)@srel)?\s*\)\)$")
_SCOREBOARD = re.compile(r"^SB([0-5])$")
_PRED = re.compile(r"^(!)?(UP\d|UPT|P\d|PT)$")
# nvdisasm writes a packed-half constant operand with a space and a swizzle: c[0x0] [0x170].H0_H0
_CONST = re.compile(r"^(-)?(\|)?c\[(0x[0-9a-f]+)\] ?\[(-?0x[0-9a-f]+)\](?:\.(H0_H0|H1_H1|H0_H1|H1_H0))?(\|)?$")
_HEXIMM = re.compile(r"^(-?)(0x[0-9a-f]+)$")
_DECIMM = re.compile(r"^-?\d+$")
_LABELREF = re.compile(r"^`\(([\w$.]+)\)$")
_BARRIER = re.compile(r"^B(\d+)$")
#: A special register. Most are spelled SR_<name>; the zero register read by CS2R is spelled
#: SRZ. ptxas uses `CS2R.64 Rd, SRZ` in double-precision kernels to zero a register pair.
_SREG = re.compile(r"^(?:SR_[\w.]+|SRZ)$")
_MEM_TERM = re.compile(
    r"(?P<reg>R(?:\d+|Z)(?:\.(?:64|128))?(?:\.X\d+)?)"
    r"|(?P<ureg>UR(?:\d+|Z))"
    r"|(?P<off>[-+]?(?:0[xX][0-9a-fA-F]+|\d+))")
_FLOATIMM = re.compile(r"^[-+]?(?:\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|INF|QNAN)$", re.I)


def _split_operands(text: str) -> list[str]:
    """Split on commas that are not inside brackets, then on the space that separates a
    register from an adjacent branch target.

    nvdisasm writes the return address operand of a relocatable return without a comma, in two
    forms: a relative target, "RET.REL.NODEC R6 `(label)", and an absolute one,
    "RET.ABS.NODEC R20 0x0".
    """
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    split: list[str] = []
    for tok in out:
        m = re.match(r"^(\S+)\s+(`\(.+\)|[-+]?0[xX][0-9a-fA-F]+|[-+]?\d+)$", tok.strip())
        if m:
            split.extend([m.group(1), m.group(2)])
        else:
            split.append(tok)
    return split


def parse_operand(tok: str) -> Operand:
    tok = tok.replace(".reuse", "").strip()
    if tok.startswith("["):
        return _parse_mem(tok)
    m = _REG.match(tok)
    if m:
        neg, abs1, inv, name, size, sel, abs2 = m.groups()
        return Reg(RZ_NUM if name == "RZ" else int(name[1:]), int(size or 32),
                   neg == "-", bool(abs1 and abs2), inv == "~", sel or "")
    m = _UREG.match(tok)
    if m:
        neg, inv, name, size = m.groups()
        return UReg(URZ_NUM if name == "URZ" else int(name[2:]), int(size or 32), neg == "-",
                    inv == "~")
    m = _PRED.match(tok)
    if m:
        neg, name = m.groups()
        uniform = name.startswith("UP")
        digits = name[2:] if uniform else name[1:]
        num = PT_NUM if digits == "T" else int(digits)
        return Pred(num, neg == "!", uniform)
    m = _CONSTIDX.match(tok)
    if m:
        return ConstIdx(int(m.group(1), 16), int(m.group(3)), int(m.group(4) or "0", 16),
                        m.group(2) == "U")
    m = _RELOC.match(tok)
    if m:
        return Reloc(m.group(1), m.group(2), m.group(3) or "")
    m = _SCOREBOARD.match(tok)
    if m:
        return Scoreboard(int(m.group(1)))
    m = _CONST.match(tok)
    if m:
        neg, abs1, bank, off, sel, abs2 = m.groups()
        return Const(int(bank, 16), int(off, 16), 32, neg == "-", bool(abs1 and abs2), sel or "")
    m = _HEXIMM.match(tok)
    if m:
        sign, hexv = m.groups()
        v = int(hexv, 16)
        return Imm(-v if sign == "-" else v)
    if _DECIMM.match(tok):
        return Imm(int(tok))
    m = _LABELREF.match(tok)
    if m:
        return Label(m.group(1))
    m = _BARRIER.match(tok)
    if m:
        return Barrier(int(m.group(1)))
    if tok in ("PR", "UPR"):
        return PredFile()
    if _SREG.match(tok):
        return SReg(tok)
    if _FLOATIMM.match(tok):
        up = tok.upper().lstrip("+-")
        neg = tok.startswith("-")
        if up == "INF":
            return Imm(float("-inf") if neg else float("inf"), True)
        if up == "QNAN":
            return Imm(float("nan"), True)
        return Imm(float(tok), True)
    raise ValueError(f"unrecognised SASS operand: {tok!r}")


def _parse_mem(tok: str) -> Mem:
    inner = tok.strip()[1:-1].strip()
    base: Reg | None = None
    ureg: UReg | None = None
    offset = 0
    if not inner:
        return Mem()
    # Terms are joined by '+'; a negative displacement prints as "+-0x8". Normalise the
    # separator so "[R2.64+0x4]" and "[R6.64+-0x8]" both split cleanly.
    for part in inner.replace("+-", "\x00-").replace("+", "\x00").split("\x00"):
        part = part.strip()
        if not part:
            continue
        if _REG.match(part):
            base = parse_operand(part)  # type: ignore[assignment]
        elif _UREG.match(part):
            ureg = parse_operand(part)  # type: ignore[assignment]
        elif _HEXIMM.match(part) or _DECIMM.match(part):
            offset += parse_operand(part).value  # type: ignore[union-attr]
        else:
            raise ValueError(f"unrecognised memory term {part!r} in {tok!r}")
    return Mem(base, offset, ureg)


#: Instructions whose immediate is a packed f16x2 pair, printed as two operands.
PACKED_HALF_OPS = {"HADD2", "HMUL2", "HFMA2", "HSET2", "HSETP2", "HMNMX2"}
_HALFVAL = re.compile(r"^[-+]?(?:\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|INF|QNAN)$", re.I)


def _half_value(tok: str) -> float:
    """One printed lane of a packed immediate, as a value. Keeps the sign of -0."""
    up = tok.upper().lstrip("+-")
    neg = tok.startswith("-")
    if up == "INF":
        return float("-inf") if neg else float("inf")
    if up == "QNAN":
        return float("nan")
    return float(tok)


def _merge_half_pairs(tokens: list[str]) -> list:
    """Parse operands, joining two adjacent decimal immediates into one HalfPair. A hex
    immediate is left alone, so the handler refuses it rather than guess whether it is bits."""
    out: list = []
    i = 0
    while i < len(tokens):
        a = tokens[i].strip()
        b = tokens[i + 1].strip() if i + 1 < len(tokens) else ""
        if _HALFVAL.match(a) and _HALFVAL.match(b):
            out.append(HalfPair(_half_value(a), _half_value(b)))
            i += 2
            continue
        out.append(parse_operand(tokens[i]))
        i += 1
    return out


def parse_instruction(line: str) -> Instr | None:
    m = _INSN.match(line)
    if not m:
        return None
    addr_hex, pred_txt, body = m.groups()
    body = body.strip().rstrip(";").strip()
    if not body:
        return None
    pred = None
    if pred_txt:
        pred = parse_operand(pred_txt)  # type: ignore[assignment]
    head, _, rest = body.partition(" ")
    parts = head.split(".")
    op, mods = parts[0], tuple(parts[1:])
    if not rest.strip():
        operands = ()
    elif op in PACKED_HALF_OPS:
        operands = tuple(_merge_half_pairs(_split_operands(rest)))
    else:
        operands = tuple(parse_operand(t) for t in _split_operands(rest))
    return Instr(int(addr_hex, 16), op, mods, operands, pred, body)


def parse_sass(text: str) -> list[Kernel]:
    """Parse the whole `nvdisasm -c` output into one Kernel per .text section."""
    kernels: list[Kernel] = []
    cur: Kernel | None = None
    pending_labels: list[str] = []
    for raw in text.splitlines():
        line = _CTRL.sub("", raw).rstrip()
        if not line.strip():
            continue
        m = _SECTION.search(line)
        if m:
            cur = Kernel(m.group(1))
            kernels.append(cur)
            pending_labels = []
            continue
        if cur is None:
            continue
        m = _REGCOUNT.search(line)
        if m:
            cur.registers = int(m.group(1))
            continue
        m = _LABEL.match(line)
        if m:
            name = m.group(1)
            if name != f".text.{cur.name}":   # the section's own self-label
                pending_labels.append(name)
            continue
        insn = parse_instruction(line)
        if insn is None:
            continue
        for lbl in pending_labels:
            cur.labels[lbl] = len(cur.instrs)
        pending_labels = []
        cur.instrs.append(insn)
    # labels that fall after the last instruction (e.g. the trailing .L_x_1 size marker)
    for k in kernels:
        for lbl in pending_labels:
            k.labels.setdefault(lbl, len(k.instrs))
    return kernels
