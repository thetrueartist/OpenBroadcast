"""Rewrite PTX instructions that ZLUDA cannot compile into equivalent PTX that it can.

NVIDIA's Video Effects and AR runtimes ship a few PTX modules that use instructions ZLUDA's parser
rejects. Two forms account for every such failure in the mock runs:

`wmma` (warp-level matrix multiply, f16 shapes m16n16k16, m32n8k16, m8n32k16)
    PTX leaves the distribution of a `wmma` fragment across a warp's lanes unspecified, but
    NVIDIA's Upscale kernels build fragments with ordinary loads and read results directly, so
    they depend on the layout an Ampere GPU really uses. That layout is taken from ptxas: for
    sm_86 it lowers each f16 `wmma.mma` to two `HMMA.16816` (`mma.sync.m16n8k16`), and each load
    or store to per-lane accesses in the documented `mma.m16n8k16` fragment layouts:

    - m16n16k16: A is one m16n8k16 A fragment (registers 4-7 copy 0-3 after a load); B is two
      n8 tiles (2+2 registers, 4-7 copies); C/D are the two n8 tiles side by side.
    - m32n8k16: A is two m16 tiles (4+4 registers); B is one n8 fragment (registers 2-7
      repeat 0-1); C/D are the two m16 tiles stacked.
    - m8n32k16: computed transposed, D^T = B^T A^T + C^T: B supplies the mma A operand, A the
      mma B operand (registers 2-7 repeat 0-1), and C/D hold the transposed result tiles.

    The `.row`/`.col` qualifiers of `wmma.mma` do not change the instructions ptxas emits; the
    layouts only matter to the loads and stores. A C operand of the other accumulator type is
    converted exactly (HADD2.F32), and an f16 result of an f32 accumulation is rounded to
    nearest (F2FP.PACK_AB), as ptxas does.

`red` (reduction without a result)
    ZLUDA parses `atom` but not `red`. `red.<rest> [a], b` becomes `atom.<rest> tmp, [a], b` with a
    scratch destination, which has the same effect on memory.

Every rewrite is checked by `validate_rewrite.py`: own kernels compiled by ptxas for sm_86, lifted
from the resulting SASS by this project's translator, and compared bit for bit in the PTX
interpreter with the rewritten PTX, plus NumPy models of the matrix products.

    python -m sasslift.ptx_rewrite module.ptx [--out rewritten.ptx]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


class Unsupported(Exception):
    """A form this module does not rewrite; the PTX is left as it was."""


SHAPES = {"m16n16k16": (16, 16, 16), "m32n8k16": (32, 8, 16), "m8n32k16": (8, 32, 16)}
_SPACES = {"global": "global", "shared": "shared", "shared::cta": "shared"}
_PREFIX = "%__rw"

# -- fragment layouts (sm_86) -----------------------------------------------------------------
# A register is ("load", base, [(dr, dc), ...]) or ("dup", j). base "P" puts lane element 0 at
# (g, 2q) of the matrix, "Q" at (2q, g); g = lane / 4, q = lane % 4. (dr, dc) are offsets from
# it, one per 16-bit half (or one f32 element).


def fragment(shape: str, which: str, ftype: str) -> list[tuple]:
    if shape not in SHAPES:
        raise Unsupported(f"wmma shape {shape}")
    if which in "cd":
        f32 = ftype == "f32"
        regs = []
        for t in range(2):
            if shape == "m8n32k16":
                if f32:
                    regs += [("load", "Q", [(j & 1, 8 * (j >> 1) + 16 * t)]) for j in range(4)]
                else:
                    regs += [("load", "Q", [(h, 8 * j + 16 * t) for h in (0, 1)]) for j in range(2)]
                continue
            r0, c0 = (0, 8 * t) if shape == "m16n16k16" else (16 * t, 0)
            if f32:
                regs += [("load", "P", [(r0 + 8 * (j >> 1), c0 + (j & 1))]) for j in range(4)]
            else:
                regs += [("load", "P", [(r0 + 8 * j, c0 + h) for h in (0, 1)]) for j in range(2)]
        return regs
    if which == "a":
        if shape == "m16n16k16":
            regs = [("load", "P", [(8 * (i & 1), 8 * (i >> 1) + h) for h in (0, 1)]) for i in range(4)]
            return regs + [("dup", i) for i in range(4)]
        if shape == "m32n8k16":
            return [("load", "P", [(8 * (j & 1) + 16 * t, 8 * (j >> 1) + h) for h in (0, 1)])
                    for t in range(2) for j in range(4)]
        regs = [("load", "P", [(0, 8 * i + h) for h in (0, 1)]) for i in range(2)]
        return regs + [("dup", i % 2) for i in range(2, 8)]
    if which == "b":
        if shape == "m16n16k16":
            regs = [("load", "Q", [(8 * (i & 1) + h, 8 * (i >> 1)) for h in (0, 1)]) for i in range(4)]
            return regs + [("dup", i) for i in range(4)]
        if shape == "m32n8k16":
            regs = [("load", "Q", [(8 * i + h, 0) for h in (0, 1)]) for i in range(2)]
            return regs + [("dup", i % 2) for i in range(2, 8)]
        return [("load", "Q", [(8 * (j >> 1) + h, 8 * (j & 1) + 16 * t) for h in (0, 1)])
                for t in range(2) for j in range(4)]
    raise Unsupported(f"wmma fragment {which}")


def matrix_dims(shape: str, which: str) -> tuple[int, int]:
    m, n, k = SHAPES[shape]
    return {"a": (m, k), "b": (k, n)}.get(which, (m, n))


def mma_plan(shape: str) -> list[tuple[tuple[str, tuple], tuple[str, tuple], int]]:
    """The m16n8k16 products: ((operand, registers) for mma A, the same for mma B, C/D tile)."""
    if shape == "m16n16k16":
        return [(("a", (0, 1, 2, 3)), ("b", (0, 1)), 0), (("a", (0, 1, 2, 3)), ("b", (2, 3)), 1)]
    if shape == "m32n8k16":
        return [(("a", (0, 1, 2, 3)), ("b", (0, 1)), 0), (("a", (4, 5, 6, 7)), ("b", (0, 1)), 1)]
    if shape == "m8n32k16":
        return [(("b", (0, 1, 2, 3)), ("a", (0, 1)), 0), (("b", (4, 5, 6, 7)), ("a", (0, 1)), 1)]
    raise Unsupported(f"wmma shape {shape}")


# -- parsing ------------------------------------------------------------------------------------
_WIDTH = {"pred": 1, "b8": 8, "u8": 8, "s8": 8, "b16": 16, "u16": 16, "s16": 16, "f16": 16,
          "bf16": 16, "b32": 32, "u32": 32, "s32": 32, "f32": 32, "f16x2": 32, "bf16x2": 32,
          "b64": 64, "u64": 64, "s64": 64, "f64": 64}
_REGDECL = re.compile(r"\.reg\s+(?:\.v\d\s+)?\.(\w+)\s+([^;]+);")


class Registers:
    """Bit width of each declared register, for address arithmetic of the right width."""

    def __init__(self, ptx: str):
        self.exact: dict[str, int] = {}
        self.prefix: dict[str, int] = {}
        for ty, names in _REGDECL.findall(ptx):
            w = _WIDTH.get(ty)
            if w is None:
                continue
            for nm in names.split(","):
                nm = nm.strip()
                m = re.fullmatch(r"([%\w$]+?)<\d+>", nm)
                if m:
                    self.prefix[m.group(1)] = w
                elif nm:
                    self.exact[nm] = w

    def width(self, name: str) -> int | None:
        if name in self.exact:
            return self.exact[name]
        m = re.fullmatch(r"(.*?)(\d+)", name)
        return self.prefix.get(m.group(1)) if m else None


def split_operands(text: str) -> list[str]:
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


def _regs(op: str) -> list[str]:
    op = op.strip()
    if not (op.startswith("{") and op.endswith("}")):
        raise Unsupported(f"expected a register list, got {op!r}")
    return [r.strip() for r in op[1:-1].split(",")]


def _address(op: str) -> tuple[str, int]:
    """`[base+imm]` -> (base, imm)."""
    op = op.strip()
    if not (op.startswith("[") and op.endswith("]")):
        raise Unsupported(f"expected an address, got {op!r}")
    inner = op[1:-1].replace(" ", "")
    m = re.fullmatch(r"([%\w$.]+?)(?:\+(-?(?:0[xX][0-9a-fA-F]+|\d+)))?", inner)
    if not m:
        raise Unsupported(f"address form {op!r}")
    return m.group(1), int(m.group(2), 0) if m.group(2) else 0


# -- emission -----------------------------------------------------------------------------------
class _Emitter:
    """Collects a rewritten statement: declarations first, then instructions."""

    def __init__(self, regs: Registers):
        self.regs = regs
        self.decls: list[str] = []
        self.body: list[str] = []

    def decl(self, line: str):
        self.decls.append(line)

    def __call__(self, line: str):
        self.body.append(line)

    @property
    def lines(self) -> list[str]:
        return self.decls + self.body


def _lane(e: _Emitter):
    p = _PREFIX
    e.decl(f".reg .b32 {p}_lane, {p}_g, {p}_q2;")
    e(f"mov.u32 {p}_lane, %laneid;")
    e(f"shr.u32 {p}_g, {p}_lane, 2;")
    e(f"and.b32 {p}_q2, {p}_lane, 3;")
    e(f"shl.b32 {p}_q2, {p}_q2, 1;")


def _memory_op(e: _Emitter, kind: str, which: str, layout: str, shape: str, space: str,
               ftype: str, frag_regs: list[str], addr_op: str, stride_op: str | None):
    """Emit a wmma.load (kind 'load') or wmma.store (kind 'store') as per-lane accesses."""
    p = _PREFIX
    frag = fragment(shape, which, ftype)
    if len(frag_regs) != len(frag):
        raise Unsupported(f"wmma.{kind}.{which} {shape}.{ftype} takes {len(frag)} registers, "
                          f"got {len(frag_regs)}")
    if layout not in ("row", "col"):
        raise Unsupported(f"layout {layout}")
    esize = 4 if ftype == "f32" else 2
    base, imm = _address(addr_op)
    if base.startswith("%"):
        aw = e.regs.width(base)
        if aw not in (32, 64):
            raise Unsupported(f"cannot tell the width of address register {base}")
    else:
        aw = 32 if space == "shared" else 64
    rows, cols = matrix_dims(shape, which)
    ld = stride_op if stride_op is not None else str(cols if layout == "row" else rows)
    ss = f".{space}" if space else ""

    _lane(e)
    e.decl(f".reg .b32 {p}_ld, {p}_oP, {p}_oQ, {p}_e;")
    e.decl(f".reg .b{aw} {p}_a, {p}_base;")
    if aw == 64:
        e.decl(f".reg .b64 {p}_w;")
    e(f"mov.u{aw} {p}_base, {base};")
    e.decl(f".reg .b32 {p}_v<{len(frag)}>;")
    e.decl(f".reg .b16 {p}_h<2>;")
    e(f"mov.u32 {p}_ld, {ld};")
    # lane part of the element offset: row-major R*ld + C, column-major C*ld + R
    # base P: R = g, C = 2q; base Q: R = 2q, C = g
    if layout == "row":
        e(f"mad.lo.u32 {p}_oP, {p}_g, {p}_ld, {p}_q2;")
        e(f"mad.lo.u32 {p}_oQ, {p}_q2, {p}_ld, {p}_g;")
    else:
        e(f"mad.lo.u32 {p}_oP, {p}_q2, {p}_ld, {p}_g;")
        e(f"mad.lo.u32 {p}_oQ, {p}_g, {p}_ld, {p}_q2;")

    def element_address(basekind: str, dr: int, dc: int) -> str:
        major, minor = (dr, dc) if layout == "row" else (dc, dr)
        lane_off = f"{p}_o{basekind}"
        if major:
            e(f"mul.lo.u32 {p}_e, {p}_ld, {major};")
            e(f"add.u32 {p}_e, {p}_e, {lane_off};")
        else:
            e(f"mov.u32 {p}_e, {lane_off};")
        e(f"shl.b32 {p}_e, {p}_e, {esize.bit_length() - 1};")
        if aw == 64:
            e(f"cvt.u64.u32 {p}_w, {p}_e;")
            e(f"add.u64 {p}_a, {p}_base, {p}_w;")
        else:
            e(f"add.u32 {p}_a, {p}_base, {p}_e;")
        off = imm + minor * esize
        return f"[{p}_a+{off}]" if off > 0 else (f"[{p}_a+{off}]" if off < 0 else f"[{p}_a]")

    def contiguous(elems) -> bool:
        if len(elems) != 2:
            return False
        (r0, c0), (r1, c1) = elems
        return (r1, c1) == ((r0, c0 + 1) if layout == "row" else (r0 + 1, c0))

    if kind == "load":
        for i, spec in enumerate(frag):
            if spec[0] != "load":
                continue
            _, basekind, elems = spec
            if esize == 4 or contiguous(elems):
                e(f"ld{ss}.b32 {p}_v{i}, {element_address(basekind, *elems[0])};")
            else:
                for h, (dr, dc) in enumerate(elems):
                    e(f"ld{ss}.b16 {p}_h{h}, {element_address(basekind, dr, dc)};")
                e(f"mov.b32 {p}_v{i}, {{{p}_h0, {p}_h1}};")
        for i, spec in enumerate(frag):
            src = spec[1] if spec[0] == "dup" else i
            e(f"mov.b32 {frag_regs[i]}, {p}_v{src};")
    else:
        for i, spec in enumerate(frag):
            e(f"mov.b32 {p}_v{i}, {frag_regs[i]};")
        for i, spec in enumerate(frag):
            _, basekind, elems = spec
            if esize == 4 or contiguous(elems):
                e(f"st{ss}.b32 {element_address(basekind, *elems[0])}, {p}_v{i};")
            else:
                e(f"mov.b32 {{{p}_h0, {p}_h1}}, {p}_v{i};")
                for h, (dr, dc) in enumerate(elems):
                    e(f"st{ss}.b16 {element_address(basekind, dr, dc)}, {p}_h{h};")


def _mma(e: _Emitter, shape: str, dtype: str, ctype: str, d: list[str], a: list[str],
         b: list[str], c: list[str]):
    p = _PREFIX
    nd = 8 if dtype == "f32" else 4
    nc = 8 if ctype == "f32" else 4
    if (len(a), len(b), len(d), len(c)) != (8, 8, nd, nc):
        raise Unsupported(f"wmma.mma {shape}.{dtype}.{ctype}: operand counts "
                          f"{len(d)},{len(a)},{len(b)},{len(c)}")
    acc32 = dtype == "f32" or ctype == "f32"
    ops = {"a": a, "b": b}
    if acc32:
        # one ranged name per declaration: ZLUDA's parser rejects `%a<8>, %b<8>`
        e.decl(f".reg .f32 {p}_d<8>;")
        e.decl(f".reg .f32 {p}_c<8>;")
        e.decl(f".reg .b16 {p}_h<2>;")
        e.decl(f".reg .b32 {p}_r<4>;")
        if ctype == "f32":
            for i in range(8):
                e(f"mov.f32 {p}_c{i}, {c[i]};")
        else:  # f16 C widened exactly, as HADD2.F32 does
            for i in range(4):
                e(f"mov.b32 {{{p}_h0, {p}_h1}}, {c[i]};")
                e(f"cvt.f32.f16 {p}_c{2 * i}, {p}_h0;")
                e(f"cvt.f32.f16 {p}_c{2 * i + 1}, {p}_h1;")
        for (an, ar), (bn, br), t in mma_plan(shape):
            dd = ", ".join(f"{p}_d{4 * t + j}" for j in range(4))
            cc = ", ".join(f"{p}_c{4 * t + j}" for j in range(4))
            aa = ", ".join(ops[an][r] for r in ar)
            bb = ", ".join(ops[bn][r] for r in br)
            e(f"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{dd}}}, {{{aa}}}, {{{bb}}}, {{{cc}}};")
        if dtype == "f32":
            for i in range(8):
                e(f"mov.f32 {d[i]}, {p}_d{i};")
        else:  # rounded to nearest, as F2FP.PACK_AB does
            for i in range(4):
                e(f"cvt.rn.f16.f32 {p}_h0, {p}_d{2 * i};")
                e(f"cvt.rn.f16.f32 {p}_h1, {p}_d{2 * i + 1};")
                e(f"mov.b32 {p}_r{i}, {{{p}_h0, {p}_h1}};")
            for i in range(4):
                e(f"mov.b32 {d[i]}, {p}_r{i};")
        return
    e.decl(f".reg .b32 {p}_d<4>;")
    for (an, ar), (bn, br), t in mma_plan(shape):
        aa = ", ".join(ops[an][r] for r in ar)
        bb = ", ".join(ops[bn][r] for r in br)
        e(f"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{{p}_d{2 * t}, {p}_d{2 * t + 1}}}, "
          f"{{{aa}}}, {{{bb}}}, {{{c[2 * t]}, {c[2 * t + 1]}}};")
    for i in range(4):
        e(f"mov.b32 {d[i]}, {p}_d{i};")


def lower_wmma(opcode: str, operands: str, regs: Registers) -> list[str]:
    toks = opcode.split(".")
    assert toks[0] == "wmma"
    op = toks[1]
    rest = toks[2:]
    e = _Emitter(regs)
    ops = split_operands(operands)
    if op in ("load", "store"):
        which = rest[0]
        mods = rest[1:]
        if "sync" not in mods or "aligned" not in mods:
            raise Unsupported(f"{opcode}: needs .sync.aligned")
        mods = [m for m in mods if m not in ("sync", "aligned")]
        layout = next((m for m in mods if m in ("row", "col")), None)
        shape = next((m for m in mods if m in SHAPES), None)
        space = next((_SPACES[m] for m in mods if m in _SPACES), "")
        ftype = mods[-1]
        extra = [m for m in mods if m not in ("row", "col", ftype) and m not in SHAPES and m not in _SPACES]
        if layout is None or shape is None or extra:
            raise Unsupported(f"{opcode}")
        if op == "load" and which in "abc":
            if (which in "ab" and ftype != "f16") or (which == "c" and ftype not in ("f16", "f32")):
                raise Unsupported(f"{opcode}: type {ftype}")
            frag, addr, stride = _regs(ops[0]), ops[1], (ops[2] if len(ops) > 2 else None)
        elif op == "store" and which == "d":
            if ftype not in ("f16", "f32"):
                raise Unsupported(f"{opcode}: type {ftype}")
            addr, frag, stride = ops[0], _regs(ops[1]), (ops[2] if len(ops) > 2 else None)
        else:
            raise Unsupported(opcode)
        _memory_op(e, op, which, layout, shape, space, ftype, frag, addr, stride)
        return e.lines
    if op == "mma":
        mods = [m for m in rest if m not in ("sync", "aligned")]
        if "sync" not in rest or "aligned" not in rest:
            raise Unsupported(f"{opcode}: needs .sync.aligned")
        layouts = [m for m in mods if m in ("row", "col")]
        shape = next((m for m in mods if m in SHAPES), None)
        types = [m for m in mods if m not in ("row", "col") and m not in SHAPES]
        if len(layouts) != 2 or shape is None or len(types) != 2 or \
                any(t not in ("f16", "f32") for t in types):
            raise Unsupported(f"{opcode}")
        d, a, b, c = (_regs(o) for o in ops)
        _mma(e, shape, types[0], types[1], d, a, b, c)
        return e.lines
    raise Unsupported(opcode)


def lower_red(opcode: str, operands: str, regs: Registers) -> list[str]:
    """`red.<rest> [a], b` -> `atom.<rest> scratch, [a], b`."""
    rest = opcode[len("red"):]
    ty = rest.rsplit(".", 1)[-1]
    vec = re.search(r"\.v(\d)\b", rest)
    width = _WIDTH.get(ty)
    if width is None:
        raise Unsupported(f"{opcode}: type {ty}")
    ops = split_operands(operands)
    if len(ops) != 2:
        raise Unsupported(f"{opcode}: {len(ops)} operands")
    p = _PREFIX
    rty = ty
    if vec:
        n = int(vec.group(1))
        lines = [f".reg .{rty} {p}_red<{n}>;"]
        dst = "{" + ", ".join(f"{p}_red{i}" for i in range(n)) + "}"
    else:
        lines = [f".reg .{rty} {p}_red;"]
        dst = f"{p}_red"
    lines.append(f"atom{rest} {dst}, {ops[0]}, {ops[1]};")
    return lines


# -- driver -------------------------------------------------------------------------------------
_STMT = re.compile(r"^(?P<indent>[ \t]*)(?P<pred>@!?[%\w$]+[ \t]+)?(?P<op>(?:wmma|red)\.[\w.:]+)"
                   r"[ \t]+(?P<args>[^;]*);", re.M)


def rewrite(ptx: str) -> tuple[str, Counter]:
    """Rewrite every wmma/red statement. Raises Unsupported if any cannot be rewritten."""
    regs = Registers(ptx)
    counts: Counter = Counter()
    out: list[str] = []
    pos = 0
    for n, m in enumerate(_STMT.finditer(ptx)):
        opcode = m.group("op")
        body = (lower_wmma if opcode.startswith("wmma.") else lower_red)(opcode, m.group("args"), regs)
        counts[opcode] += 1
        ind = m.group("indent")
        block = [f"{ind}// {opcode} (rewritten for ZLUDA by ptx_rewrite.py)", f"{ind}{{"]
        block += [f"{ind}{line}" for line in body]
        block.append(f"{ind}}}")
        pred = (m.group("pred") or "").strip()
        if pred:
            neg = pred[1:].startswith("!")
            reg = pred[2:] if neg else pred[1:]
            label = f"$__rw_skip_{n}"
            block = [f"{ind}@{'' if neg else '!'}{reg} bra {label};"] + block + [f"{label}:"]
        out.append(ptx[pos:m.start()])
        out.append("\n".join(block))
        pos = m.end()
    out.append(ptx[pos:])
    return "".join(out), counts


def needs_rewrite(ptx: str) -> bool:
    return _STMT.search(ptx) is not None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ptx", nargs="?", help="PTX module (default: standard input)")
    ap.add_argument("--out", default="", help="write here (default: standard output)")
    a = ap.parse_args()
    text = Path(a.ptx).read_text() if a.ptx else sys.stdin.read()
    try:
        new, counts = rewrite(text)
    except Unsupported as ex:
        print(json.dumps({"status": "unsupported", "reason": str(ex)}), file=sys.stderr)
        return 20
    print(json.dumps({"status": "rewritten" if counts else "unchanged", "rewritten": dict(counts)}),
          file=sys.stderr)
    if a.out:
        Path(a.out).write_bytes(new.encode("utf-8"))
    else:
        sys.stdout.buffer.write(new.encode("utf-8"))      # LF on every OS, like translate
        sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
