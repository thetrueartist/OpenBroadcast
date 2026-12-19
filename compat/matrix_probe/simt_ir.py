"""Runs one LLVM IR kernel (amdgcn, the subset ZLUDA's matrix passes produce) for one wave of 32
lanes in lockstep, on the host. For checking those passes without a GPU:

* `llvm.amdgcn.ds.bpermute`, `llvm.amdgcn.mbcnt.lo` as AMD's ISA defines them;
* `llvm.amdgcn.wmma.i32.16x16x16.iu8` (RDNA4, two registers of A and B a lane) by the layout
  OpenBroadcast's matrix probe read off an RX 9070 XT and confirmed with a multiply of random
  matrices (openbroadcast/validation/matrix_probe.py): A's row is lane % 16 and its k
  8 * (lane // 16) + byte; B the same with the column; C and D have the column in lane % 16 and
  the row 8 * (lane // 16) + register;
* ordinary integer and vector instructions, loads and stores of global memory, phis and branches.

A kernel as ZLUDA's compiler makes it takes its parameters by reference (`ptr addrspace(4) byref`):
give `args`, one per parameter, a buffer as ("buffer", key) and a scalar as an int. A buffer's address
is then an integer, (key + 1) << 40 plus the offset, for `inttoptr` and `ptrtoint`.

Control flow must be uniform across the wave (every lane takes the same branch): that is checked,
and a branch that diverges is an error rather than a guess. Not a general IR interpreter: an
instruction outside the subset is an error naming it.

    run(ir_text, "kernel", {0: bytearray(...), ...})   # parameter index -> buffer, changed in place
    run(ir_text, "kernel", {"a": bytearray(...)}, args=[("buffer", "a"), 4])
"""
from __future__ import annotations

import re
from typing import Optional

LANES = 32
MASK = {1: 1, 8: 0xFF, 16: 0xFFFF, 32: 0xFFFFFFFF, 64: 0xFFFFFFFFFFFFFFFF}


class IRError(Exception):
    pass


# -- types --------------------------------------------------------------------------------------
def parse_type(s: str):
    s = s.strip()
    if s.startswith("<"):
        m = re.fullmatch(r"<\s*(\d+)\s*x\s*(.+?)\s*>", s)
        return ("vec", int(m.group(1)), parse_type(m.group(2)))
    if s.startswith("{"):
        return ("struct", [parse_type(x) for x in split_top(s.strip()[1:-1])])
    if s.startswith("i") and s[1:].isdigit():
        return ("int", int(s[1:]))
    if s.startswith("ptr"):
        return ("ptr",)
    raise IRError(f"type {s!r}")


def size_of(t) -> int:
    if t[0] == "int":
        return max(1, t[1] // 8)
    if t[0] == "vec":
        return t[1] * size_of(t[2])
    if t[0] == "ptr":
        return 8
    raise IRError(f"size of {t}")


def split_top(s: str) -> list[str]:
    """Split at commas outside brackets."""
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<{([":
            depth += 1
        elif ch in ">})]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def zero(t):
    if t[0] == "int":
        return 0
    if t[0] == "vec":
        return [zero(t[2]) for _ in range(t[1])]
    if t[0] == "struct":
        return [zero(x) for x in t[1]]
    if t[0] == "ptr":
        return (None, 0)
    raise IRError(f"zero of {t}")


# -- the interpreter ----------------------------------------------------------------------------
class Wave:
    def __init__(self, ir: str, kernel: str, buffers: dict, args: Optional[list] = None):
        m = re.search(r"define [^@\n]*@" + re.escape(kernel) + r"\(", ir)
        if not m:
            raise IRError(f"no kernel {kernel}")
        i, depth = m.end(), 1                    # the parameter list, to its matching parenthesis
        while depth:
            depth += {"(": 1, ")": -1}.get(ir[i], 0)
            i += 1
        params = ir[m.end():i - 1]
        body = ir[ir.index("{\n", i) + 2:ir.index("\n}", i)]
        self.params = [p.split()[-1] for p in split_top(params)]
        self.blocks: dict[str, list[str]] = {}
        # an entry block without a label is numbered after the numbered parameters
        label = str(sum(1 for p in self.params if re.fullmatch(r"%\d+", p)))
        self.blocks[label] = []
        for ln in body.splitlines():
            ln = ln.split(";")[0].rstrip()
            if not ln.strip():
                continue
            lm = re.match(r"^([\w.$-]+):", ln)
            if lm:
                label = lm.group(1)
                self.blocks[label] = []
                continue
            self.blocks[label].append(ln.strip())
        self.order = list(self.blocks)
        self.buffers = buffers
        self.args = args
        self.keys: list = []                     # buffer key of each address's high bits
        self.env: dict[str, list] = {}           # name -> value of each lane
        if args is not None and len(args) != len(self.params):
            raise IRError(f"{len(self.params)} parameters, {len(args)} arguments")
        for i, p in enumerate(self.params):
            self.env[p] = [(("arg", i) if args is not None else i, 0)] * LANES
        self.steps = 0

    # operands: "<type> <value>" or a value of a known type
    def value(self, ty, text: str) -> list:
        text = text.strip()
        if text.startswith("%"):
            if text not in self.env:
                raise IRError(f"undefined {text}")
            return self.env[text]
        return [self.const(ty, text)] * LANES

    def const(self, ty, text: str):
        text = text.strip()
        if text in ("poison", "undef"):
            return zero(ty)
        if text == "zeroinitializer" or text == "null":
            return zero(ty)
        if text in ("true", "false"):
            return 1 if text == "true" else 0
        if ty[0] == "vec" and text.startswith("<"):
            items = split_top(text[1:-1])
            return [self.const(ty[2], it.split(None, 1)[1]) for it in items]
        if ty[0] == "int":
            return int(text) & MASK[ty[1]]
        raise IRError(f"constant {text!r} of {ty}")

    def typed(self, s: str):
        """'<type> <value>' -> (type, lane values)."""
        s = s.strip()
        for flag in ("noundef ", "nonnull ", "align "):
            s = s.replace(flag, "")
        depth = 0
        for i, ch in enumerate(s):
            if ch in "<{":
                depth += 1
            elif ch in ">}":
                depth -= 1
            elif ch == " " and depth == 0:
                if s[:i] in ("ptr", "addrspace(1)") or s[:i].startswith("ptr"):
                    rest = s[i + 1:]
                    if rest.startswith("addrspace"):
                        rest = rest.split(")", 1)[1].strip()
                    return ("ptr",), self.value(("ptr",), rest)
                ty = parse_type(s[:i])
                return ty, self.value(ty, s[i + 1:])
        raise IRError(f"operand {s!r}")

    def run(self):
        prev, block = None, self.order[0]
        while True:
            nxt = self.run_block(block, prev)
            if nxt is None:
                return
            prev, block = block, nxt

    def run_block(self, name: str, prev: Optional[str]):
        lines = self.blocks[name]
        # phis read their incoming values all together
        phis = []
        for ln in lines:
            m = re.match(r"(%[\w.$-]+) = phi (.+?) (\[.*)$", ln)
            if not m:
                break
            ty = parse_type(m.group(2))
            for inc in re.findall(r"\[\s*([^,\]]+),\s*%([\w.$-]+)\s*\]", m.group(3)):
                if inc[1] == prev:
                    phis.append((m.group(1), self.value(ty, inc[0])))
                    break
            else:
                raise IRError(f"phi {m.group(1)} has no value from {prev}")
        for nm, v in phis:
            self.env[nm] = v
        for ln in lines[len(phis):]:
            self.steps += 1
            if ln.startswith("ret"):
                return None
            if ln == "unreachable":
                raise IRError("reached unreachable")
            if ln.startswith("call void @llvm.trap"):
                raise IRError("the kernel trapped")
            if ln.startswith("br "):
                m = re.fullmatch(r"br i1 (\S+), label %([\w.$-]+), label %([\w.$-]+)", ln)
                if m:
                    c = self.value(("int", 1), m.group(1))
                    if len(set(c)) != 1:
                        raise IRError("a branch that diverges across the wave")
                    return m.group(2) if c[0] else m.group(3)
                return re.fullmatch(r"br label %([\w.$-]+)", ln).group(1)
            if ln.startswith("store "):
                body = ln[len("store "):].split(", align")[0]
                parts = split_top(body)
                ty, v = self.typed(parts[0])
                _, p = self.typed(parts[1])
                for lane in range(LANES):
                    self.store(p[lane], ty, v[lane])
                continue
            ln = re.sub(r"= (?:tail|musttail|notail) call ", "= call ", ln)
            m = re.match(r"(%[\w.$-]+) = (\w+) (.*)$", ln)
            if not m:
                raise IRError(f"line {ln!r}")
            self.env[m.group(1)] = self.instruction(m.group(2), m.group(3), ln)

    # memory: a pointer is (parameter index, byte offset)
    ADDRESS_BITS = 40

    def address(self, key) -> int:
        if key not in self.keys:
            self.keys.append(key)
        return (self.keys.index(key) + 1) << self.ADDRESS_BITS

    def load(self, p, ty):
        buf, off = p
        if isinstance(buf, tuple) and buf[0] == "arg":      # a parameter taken by reference
            if off != 0:
                raise IRError("a load inside a parameter")
            a = self.args[buf[1]]
            if isinstance(a, tuple):
                return self.address(a[1])
            return a & MASK[ty[1]]
        mem = self.buffers[buf]
        if ty[0] == "int":
            return int.from_bytes(mem[off:off + size_of(ty)], "little")
        if ty[0] == "vec":
            es = size_of(ty[2])
            return [self.load((buf, off + i * es), ty[2]) for i in range(ty[1])]
        raise IRError(f"load of {ty}")

    def store(self, p, ty, v):
        buf, off = p
        mem = self.buffers[buf]
        if ty[0] == "int":
            n = size_of(ty)
            mem[off:off + n] = (v & MASK[ty[1]]).to_bytes(n, "little")
            return
        if ty[0] == "vec":
            es = size_of(ty[2])
            for i in range(ty[1]):
                self.store((buf, off + i * es), ty[2], v[i])
            return
        raise IRError(f"store of {ty}")

    def instruction(self, op: str, rest: str, line: str) -> list:
        for flag in ("nuw ", "nsw ", "exact ", "disjoint ", "inbounds ", "nuw nsw ", "tail ", "samesign ", "nneg "):
            rest = rest.replace(flag, "")
        rest = re.sub(r"\s*,\s*!\w+ !\d+", "", rest)
        if op in ("add", "sub", "mul", "shl", "lshr", "ashr", "and", "or", "xor"):
            tm = re.match(r"(<[^>]*>|i\d+) (.*)$", rest)
            ty = parse_type(tm.group(1))
            a, b = split_top(tm.group(2))
            va, vb = self.value(ty, a), self.value(ty, b)
            return [self.binop(op, ty, x, y) for x, y in zip(va, vb)]
        if op == "icmp":
            pred, tyv = rest.split(None, 1)
            tm = re.match(r"(<[^>]*>|i\d+) (.*)$", tyv)
            ty = parse_type(tm.group(1))
            a, b = split_top(tm.group(2))
            return [self.cmp(pred, ty, x, y) for x, y in zip(self.value(ty, a), self.value(ty, b))]
        if op == "select":
            c, a, b = split_top(rest)
            _, vc = self.typed(c)
            _, va = self.typed(a)
            _, vb = self.typed(b)
            return [x if k else y for k, x, y in zip(vc, va, vb)]
        if op == "inttoptr":
            src, _ = rest.split(" to ")
            _, v = self.typed(src)
            low = (1 << self.ADDRESS_BITS) - 1
            for x in v:
                if not 0 < x >> self.ADDRESS_BITS <= len(self.keys):
                    raise IRError(f"inttoptr of {x:#x}, not an address of a buffer")
            return [(self.keys[(x >> self.ADDRESS_BITS) - 1], x & low) for x in v]
        if op == "ptrtoint":
            src, _ = rest.split(" to ")
            _, v = self.typed(src)
            return [self.address(b) + o for b, o in v]
        if op in ("zext", "sext", "trunc", "bitcast"):
            src, dst = rest.split(" to ")
            ty, v = self.typed(src)
            dt = parse_type(dst)
            if op == "trunc":
                return [x & MASK[dt[1]] for x in v]
            if op == "zext":
                return v
            if op == "sext":
                sb = ty[1]
                return [((x ^ (1 << (sb - 1))) - (1 << (sb - 1))) & MASK[dt[1]] for x in v]
            if ty == dt:
                return v
            raise IRError(f"bitcast {ty} -> {dt}")
        if op == "extractelement":
            vec, idx = split_top(rest)
            _, vv = self.typed(vec)
            _, vi = self.typed(idx)
            return [x[i] for x, i in zip(vv, vi)]
        if op == "insertelement":
            vec, el, idx = split_top(rest)
            _, vv = self.typed(vec)
            _, ve = self.typed(el)
            _, vi = self.typed(idx)
            return [x[:i] + [e] + x[i + 1:] for x, e, i in zip(vv, ve, vi)]
        if op == "shufflevector":
            a, b, mask = split_top(rest)
            ta, va = self.typed(a)
            _, vb = self.typed(b)
            mm = re.fullmatch(r"(<\s*(\d+)\s*x\s*i32\s*>)\s*(.*)", mask.strip())
            if mm.group(3) == "zeroinitializer":
                idx = [0] * int(mm.group(2))
            else:
                # a poison element of the mask gives a poison element: 0 here, and never read
                idx = [0 if "poison" in it else int(it.split()[1]) for it in split_top(mm.group(3)[1:-1])]
            return [[(x + y)[i] for i in idx] for x, y in zip(va, vb)]
        if op == "extractvalue":
            parts = split_top(rest)
            _, v = self.typed(parts[0])
            return [x[int(parts[1])] for x in v]
        if op == "insertvalue":
            parts = split_top(rest)
            _, v = self.typed(parts[0])
            _, e = self.typed(parts[1])
            i = int(parts[2])
            return [x[:i] + [y] + x[i + 1:] for x, y in zip(v, e)]
        if op == "getelementptr":
            parts = split_top(rest)
            ety = parse_type(parts[0])
            _, base = self.typed(parts[1])
            off = [0] * LANES
            for k, ix in enumerate(parts[2:]):
                ty, v = self.typed(ix)
                scale = size_of(ety)
                off = [o + self.signed(ty, x) * scale for o, x in zip(off, v)]
            return [(b[0], b[1] + o) for b, o in zip(base, off)]
        if op == "load":
            parts = split_top(rest.split(", align")[0])
            ty = parse_type(parts[0])
            _, p = self.typed(parts[1])
            return [self.load(x, ty) for x in p]
        if op == "call":
            return self.call(rest, line)
        raise IRError(f"instruction {op}: {line}")

    @staticmethod
    def signed(ty, x):
        b = ty[1]
        return x - (1 << b) if x >> (b - 1) & 1 else x

    def binop(self, op, ty, x, y):
        if ty[0] == "vec":
            return [self.binop(op, ty[2], a, b) for a, b in zip(x, y)]
        b = ty[1]
        m = MASK[b]
        if op == "add":
            return (x + y) & m
        if op == "sub":
            return (x - y) & m
        if op == "mul":
            return (x * y) & m
        if op == "shl":
            return (x << y) & m
        if op == "lshr":
            return x >> y
        if op == "ashr":
            return (self.signed(ty, x) >> y) & m
        if op == "and":
            return x & y
        if op == "or":
            return x | y
        if op == "xor":
            return x ^ y
        raise IRError(op)

    def cmp(self, pred, ty, x, y):
        s = lambda v: self.signed(ty, v)
        return int({"eq": x == y, "ne": x != y, "ult": x < y, "ule": x <= y, "ugt": x > y, "uge": x >= y,
                    "slt": s(x) < s(y), "sle": s(x) <= s(y), "sgt": s(x) > s(y), "sge": s(x) >= s(y)}[pred])

    def call(self, rest: str, line: str):
        m = re.match(r"(?:\S+ )*?(\S+) @([\w.$-]+)\((.*)\)", rest)
        name, args = m.group(2), split_top(m.group(3))
        if name == "llvm.amdgcn.mbcnt.lo":
            return list(range(LANES))
        if name == "llvm.trap":
            raise IRError("the kernel trapped")
        mm = re.fullmatch(r"llvm\.([us])(max|min)\.i(\d+)", name)
        if mm:
            ty, x = self.typed(args[0])
            _, y = self.typed(args[1])
            key = (lambda v: self.signed(ty, v)) if mm.group(1) == "s" else (lambda v: v)
            pick = max if mm.group(2) == "max" else min
            return [pick(a, b, key=key) for a, b in zip(x, y)]
        if name == "llvm.amdgcn.ds.bpermute":
            _, addr = self.typed(args[0])
            _, v = self.typed(args[1])
            return [v[(a >> 2) & 31] for a in addr]
        if name.startswith("llvm.amdgcn.wmma.i32.16x16x16.iu8"):
            _, sa = self.typed(args[0])
            _, a = self.typed(args[1])
            _, sb = self.typed(args[2])
            _, b = self.typed(args[3])
            _, c = self.typed(args[4])
            _, clamp = self.typed(args[5])
            if len(a[0]) != 2 or len(b[0]) != 2:
                raise IRError("not RDNA4's form of the instruction (two registers of A and B a lane)")
            if clamp[0]:
                raise IRError("clamp is not modelled")
            return wmma_iu8_gfx12(a, b, c, bool(sa[0]), bool(sb[0]))
        raise IRError(f"call to {name}")


def _byte(word: int, i: int, signed: bool) -> int:
    v = (word >> 8 * i) & 0xFF
    return v - 256 if signed and v >= 128 else v


def wmma_iu8_gfx12(a, b, c, a_signed: bool, b_signed: bool):
    """V_WMMA_I32_16X16X16_IU8 by the probe's layout."""
    A = [[0] * 16 for _ in range(16)]
    B = [[0] * 16 for _ in range(16)]
    C = [[0] * 16 for _ in range(16)]
    for lane in range(LANES):
        r, h = lane % 16, lane // 16
        for p in range(8):
            A[r][8 * h + p] = _byte(a[lane][p // 4], p % 4, a_signed)
            B[8 * h + p][r] = _byte(b[lane][p // 4], p % 4, b_signed)
        for j in range(8):
            C[8 * h + j][r] = MASK_SIGN(c[lane][j])
    out = []
    for lane in range(LANES):
        r, h = lane % 16, lane // 16
        regs = []
        for j in range(8):
            row = 8 * h + j
            acc = C[row][r] + sum(A[row][k] * B[k][r] for k in range(16))
            regs.append(acc & 0xFFFFFFFF)
        out.append(regs)
    return out


def MASK_SIGN(v: int) -> int:
    return v - (1 << 32) if v >> 31 & 1 else v


def run(ir: str, kernel: str, buffers: dict, args: Optional[list] = None) -> Wave:
    w = Wave(ir, kernel, buffers, args)
    w.run()
    return w


# -- NVIDIA's mma.sync m16n8k32 .s8, per lane, as PTX's ISA lays it out (for the expected values) --
def mma_m16n8k32_s8(a, b, c):
    """a: 32 lanes x 4 words, b: 32 x 2, c: 32 x 4 (as unsigned words); returns d 32 x 4."""
    A = [[0] * 32 for _ in range(16)]
    B = [[0] * 8 for _ in range(32)]
    C = [[0] * 8 for _ in range(16)]
    for lane in range(LANES):
        g, t = lane >> 2, lane & 3
        for i in range(16):                          # the bytes of the four registers
            row = g if (i < 4 or 8 <= i < 12) else g + 8
            col = t * 4 + (i & 3) + (16 if i >= 8 else 0)
            A[row][col] = _byte(a[lane][i // 4], i % 4, True)
        for i in range(8):
            k = t * 4 + (i & 3) + (16 if i >= 4 else 0)
            B[k][g] = _byte(b[lane][i // 4], i % 4, True)
        for i in range(4):
            C[g + 8 * (i >> 1)][2 * t + (i & 1)] = MASK_SIGN(c[lane][i])
    d = []
    for lane in range(LANES):
        g, t = lane >> 2, lane & 3
        out = []
        for i in range(4):
            row, col = g + 8 * (i >> 1), 2 * t + (i & 1)
            out.append((C[row][col] + sum(A[row][k] * B[k][col] for k in range(32))) & 0xFFFFFFFF)
        d.append(out)
    return d
