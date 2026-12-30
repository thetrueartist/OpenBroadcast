"""Random kernels with NVIDIA's int8 multiply, through ZLUDA's RDNA4 matrix path, against a model that
runs them lane by lane.

    ZOC=<the patched zoc> python wmma_fuzz.py [--seed N] [--seconds S] [--keep DIR]

wmma_check.py has a kernel for each fault that was thought of; this looks for the others. A kernel is a
random program of multiplies, clears, copies and changes of two pairs of accumulators in nested loops,
branches, switches, early exits and jumps, or one of a dozen shapes known to be hard with something
random between its parts. What its branches do is a table in memory, so one compiled kernel runs several
ways. Only the ways in which every multiply has all 32 lanes are kept: CUDA leaves the others undefined.
Registers nothing wrote are given random values and what comes of them is not compared. The compiled code
is run by simt_ir.py.

It says how many runs had a multiply after lanes had parted: those are the ones that count. Not GPU
validation.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simt_ir as s  # noqa: E402

MMA = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
K, L, M32 = 3, 32, 0xFFFFFFFF
#: how many of the kernels are one of the shapes known to be hard
TEMPLATES = 0.5
FULL = frozenset(range(L))

# -- simulator: more instructions, garbage for undefined values ----------------------------------------
GARBAGE = random.Random(5)
_const, _instr, _call, _set = s.Wave.const, s.Wave.instruction, s.Wave.call, s.Wave.set


def garbage(t):
    if t[0] == "int":
        return GARBAGE.getrandbits(t[1])
    if t[0] == "vec":
        return [garbage(t[2]) for _ in range(t[1])]
    if t[0] == "struct":
        return [garbage(x) for x in t[1]]
    return s.zero(t)


def const(self, ty, text):
    if text.strip() in ("poison", "undef"):
        return garbage(ty)
    return _const(self, ty, text)


def value(self, ty, text):
    text = text.strip()
    if text.startswith("%"):
        if text not in self.env:
            raise s.IRError(f"undefined {text}")
        return self.env[text]
    return [self.const(ty, text) for _ in range(L)]


def instruction(self, op, rest, line):
    if op == "freeze":
        return self.typed(rest)[1]
    if op == "trunc":
        src, dst = rest.replace("nuw ", "").replace("nsw ", "").split(" to ")
        _, v = self.typed(src)
        dt = s.parse_type(dst)
        return [[y & s.MASK[dt[2][1]] for y in x] if isinstance(x, list) else x & s.MASK[dt[1]] for x in v]
    if op == "select":
        c, a, b = s.split_top(rest)
        _, vc = self.typed(c)
        _, va = self.typed(a)
        _, vb = self.typed(b)
        return [
            [p if q else r for q, p, r in zip(k, x, y)] if isinstance(k, list) else (x if k else y)
            for k, x, y in zip(vc, va, vb)
        ]
    if op == "icmp" and "<" in rest.split(",")[0]:
        pred, tyv = rest.replace("samesign ", "").split(None, 1)
        m = re.match(r"(<[^>]*>) (.*)$", tyv)
        ty = s.parse_type(m[1])
        a, b = s.split_top(m[2])
        return [
            [self.cmp(pred, ty[2], p, q) for p, q in zip(x, y)] for x, y in zip(self.value(ty, a), self.value(ty, b))
        ]
    return _instr(self, op, rest, line)


_rb, _init = s.Wave.run_block, s.Wave.__init__


def init(self, *a, **k):
    _init(self, *a, **k)
    if not self.blocks[self.order[0]]:
        del self.blocks[self.order.pop(0)]  # an entry block with a label


s.Wave.__init__ = init


def run_block(self, name, prev):
    if not getattr(self, "clean", None):
        self.clean = True
        for b, ls in self.blocks.items():
            self.blocks[b] = [re.sub(r"(, ![\w.]+ ![\w]+)+$", "", x) for x in ls]
    return _rb(self, name, prev)


s.Wave.const, s.Wave.value, s.Wave.instruction, s.Wave.run_block = const, value, instruction, run_block


class Flow(s.Flow):
    """simt_ir's, with the loops' blocks put together one loop at a time (it refuses some orders)"""

    def __init__(self, blocks, order):
        self.nested = None
        try:
            super().__init__(blocks, order)
        except s.IRError as e:
            if "together" not in str(e):
                raise
        reach = [b for b in order if b in self.place]
        num = {b: self.place[b][0] for b in reach}
        depth = {h: sum(h in x for x in self.loops.values()) for h in self.loops}
        out, self.end = [], {}

        def region(h, body):
            kids = [
                k
                for k, x in self.loops.items()
                if k != h
                and k in body
                and not any(k != j != h and j in body and k in self.loops[j] for j in self.loops)
            ]
            node = {b: b for b in body}
            for k in kids:
                for b in self.loops[k]:
                    node[b] = k
            nodes = set(node.values())
            need = {x: set() for x in nodes}
            for b in body:
                for n in self.next[b]:
                    if n in body and n != h and node[n] != node[b]:
                        need[node[n]].add(node[b])
            done = set()
            while len(done) < len(nodes):
                x = min((x for x in nodes - done if need[x] <= done), key=num.__getitem__)
                done.add(x)
                if x in kids:
                    region(x, self.loops[x])
                else:
                    out.append(x)
            if h is not None:
                self.end[h] = (len(out) - 1, 1, -depth[h])

        region(None, set(reach))
        self.place = {b: (i, 0, 0) for i, b in enumerate(out)}


s.Flow = Flow


# -- programs --------------------------------------------------------------------------------------------
class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.sites = []
        self.nid = 0
        self.marks = 0
        self.init = [self.r.choice(["load", "load", "zero", "undef"]) for _ in range(2)]
        R = self.r
        self.budget = R.choice([R.randint(3, 7), R.randint(5, 10), R.randint(8, 20)])
        self.mm = 0
        base = [30, 12, 2, 6, 3, 2, 2, 2, 4, 7, 16, 14, 5, 9, 3, 1, 2, 12, 8, 6]
        self.weights = [w * R.choice([0, 0.4, 1, 1, 2.5]) for w in base]
        self.weights[0] = max(self.weights[0], 8)
        self.weights[11] = max(self.weights[11], 5)
        self.tiles = R.choice([[0], [0], [0, 0, 0, 1]])
        self.as_ = R.choice([[0], [0, 0, 1]])
        self.pundef = self.r.random() < 0.1  # predicates that only some lanes write
        self.body = (self.pair() if R.random() < 0.4 else []) + self.stmts(R.randint(2, 5), 3, [], [])
        if R.random() < TEMPLATES:
            self.body = self.template()
        if not self.mm:
            self.body += self.pair()
        if self.r.random() < 0.5:
            self.body += self.pair()

    def site(self, loops, kinds="UDDDN"):
        k = self.r.choice(kinds)
        if k == "N" and not loops:
            k = "D"
        if k == "D" and kinds not in ("UD", "UDD") and self.r.random() < 0.1:
            k = "L"
        self.sites.append((k, tuple(loops)))
        return len(self.sites) - 1

    def pair(self, loops=(), t=None):
        r = self.r
        t = r.choice(self.tiles) if t is None else t
        a = r.choice(self.as_)
        self.mm += 1
        x = [("M", t, 0, a, r.randrange(4)), ("M", t, 1, a, r.randrange(4))]
        if r.random() < 0.1:
            return x[:1]
        if r.random() < 0.2:
            x.reverse()
        if r.random() < 0.15:
            x.insert(1, ("TRAP", self.site(loops, "UD")))
        return x

    def template(self):
        """known hard shapes, with something at random (or nothing) between their parts"""
        r = self.r
        self.budget = r.randint(0, 6)
        self.nid += 1
        a = self.nid
        self.nid += 1
        b = self.nid
        A, B = [a], [a, b]

        def h(loops=(), labels=(), p=0.35):
            return self.stmts(1, 1, list(loops), list(labels)) if r.random() < p else []

        la, lb = [("L", a)], [("L", a), ("L", b)]
        S = lambda loops, kinds="UDDN": self.site(list(loops), kinds)

        def P(loops, t=0):
            return self.pair(loops, t)

        self.marks += 4
        m = self.marks - 4

        def arm(loops):
            return r.choice(
                [
                    lambda: [("Z", 0)],
                    lambda: [("Z", 0)],
                    lambda: P(loops),
                    lambda: [("CH", 0, 1, m)],
                    lambda: [("ZH", 0)],
                ]
            )()

        def some(loops):
            return r.choice(
                [lambda: [("CH", 0, 1, m + 1)], lambda: [("ST", 0, m + 1)], lambda: [("CH", 0, 5, m + 1)], lambda: []]
            )()

        k = r.randrange(13)
        two = [("IF", S(A), P(A), arm(A))]
        pre = h() + (P([]) if r.random() < 0.3 else [])
        if k == 0:  # a loop each lane leaves on its own, a tile or zeros in each iteration; then all lanes
            return (
                pre
                + [("LOOP", a, h(A, la, 0.2) + two + some(A) + h(A, la) + [("BR", a, S(A, "DDDN"))])]
                + h()
                + r.choice([P([]), P([], 1), P([], 1) + [("IF", S([]), [("Z", 0)], [])]])
                + some([])
                + r.choice([[], P([])])
            )
        if k == 1:  # a condition from a loop each lane leaves on its own
            return (
                pre
                + [
                    (
                        "LOOP",
                        a,
                        [
                            (
                                "LOOP",
                                b,
                                [("SP", 0, S(B, "UUD"))] + h(B, lb) + [("ST", 0, m + 2), ("BR", b, S(B, "DDN"))],
                            )
                        ]
                        + h(A, la, 0.2)
                        + [("SZ", 0, 0, r.random() < 0.5, "all")]
                        + P(A)
                        + h(A, la, 0.2)
                        + [("BR", a, S(A, "UND"))],
                    )
                ]
                + h()
                + r.choice([[], P([])])
            )
        if k == 2:  # lanes that leave or stay after a multiply and come together at the next
            return (
                pre
                + [
                    (
                        "LOOP",
                        a,
                        h(A, la, 0.2)
                        + [
                            (
                                "IF",
                                S(A),
                                P(A) + [("BR", a, S(A))] + some(A),
                                arm(A) + r.choice([[], [("BR", a, S(A))]]),
                            )
                        ]
                        + some(A)
                        + h(A, la, 0.2)
                        + [("BR", a, S(A))],
                    )
                ]
                + some([])
                + r.choice([P([]), P([]), []])
            )
        if k == 3:  # one of two multiplies, then some lanes
            c = S(A)
            return (
                pre
                + [
                    (
                        "LOOP",
                        a,
                        r.choice([[], P(A, 1)])
                        + [
                            (
                                "BLOCK",
                                b,
                                [("IF", S(A), P(A) + [("BR", b, S(A))], P(A) + [("BR", b, S(A))])]
                                + some(A)
                                + r.choice([[], [("BR", a, S(A))]]),
                            )
                        ]
                        + h(A, la, 0.2)
                        + [("BR", a, S(A, "UND"))],
                    )
                ]
                + r.choice([P([]), []])
            )
        if k == 4:  # a multiply whose other half some way does not come to
            x = self.pair([], 0)
            x = x + x[:1]
            return (
                pre
                + x[:1]
                + [r.choice([("RET", S([])), ("IF", S([]), [("Z", 0), ("ST", 0, m)] + P([]) + [("RET", S([]))], [])])]
                + x[1:2]
                + h()
            )
        if k == 5:  # a loop of its own between two multiplies
            return (
                pre
                + P([])
                + [("LOOP", a, some(A) + h(A, la) + [("BR", a, S(A, "DDN"))] + some(A))]
                + h()
                + P([])
                + h()
            )
        if k == 6:  # tiles made in a loop, wanted after it, where lanes may already have gone
            return (
                pre
                + [
                    (
                        "BLOCK",
                        b,
                        [("LOOP", a, two + h(A, la, 0.2) + [("BR", r.choice([a, b]), S(A)), ("BR", a, S(A))])]
                        + some([])
                        + r.choice([[], P([], 1)]),
                    )
                ]
                + some([])
                + r.choice([P([]), P([], 1), []])
            )
        if k == 9:  # a single multiply, one of two pairs, a block some lanes come to, the loop left from it
            self.nid += 1
            c = self.nid
            j = r.choice([c, c, b])
            x = [
                (
                    "IF",
                    S(A),
                    P(A) + [("BR", j, S(A)), ("JMP", b)],
                    r.choice([P(A) + [("BR", c, S(A)), ("JMP", b)], arm(A)]),
                )
            ]
            return (
                pre
                + [
                    (
                        "LOOP",
                        a,
                        r.choice([self.pair(A, 1)[:1], [], P(A, 1)])
                        + [("BLOCK", b, [("BLOCK", c, x)] + some(A) + h(A, la, 0.2) + [("BR", a, S(A))])]
                        + h(A, la, 0.2),
                    )
                ]
                + r.choice([P([]), []])
            )
        if k == 10:  # a tile of a loop lanes leave on their own, brought to a join by a block all lanes run
            return (
                pre
                + [("LOOP", a, two + some(A) + h(A, la, 0.2) + [("ST", 0, m + 2), ("BR", a, S(A, "DDN"))])]
                + h()
                + [("IF", S([]), P([], 1) + r.choice([[], [("RET", S([]))]]), arm([]) + [("ST", 0, m + 3)])]
                + some([])
                + r.choice([P([]), P([]), []])
            )
        if k == 11:
            return pre + [("IF", S([]), P([]) + [("RET", S([]))], arm([]))] + some([]) + h()
        if k == 12:  # a condition from a loop each lane leaves on its own, the outer loop's tile still wanted
            return (
                pre
                + [
                    (
                        "LOOP",
                        a,
                        [
                            ("LOOP", b, [("SP", 0, S(B, "UUD")), ("ST", 0, m + 2), ("BR", b, S(B, "DDN"))]),
                            ("SZ", 0, 0, r.random() < 0.5, "all"),
                        ]
                        + P(A)
                        + [("ST", 0, m + 3), ("BR", a, S(A, "UND"))],
                    )
                ]
                + [("CH", 0, 5, m)]
                + r.choice([[], P([])])
            )
        if k == 7:  # the inner loop's tile, some lanes, the outer loop
            return (
                pre
                + [
                    (
                        "LOOP",
                        a,
                        h(A, la, 0.2)
                        + [("LOOP", b, P(B) + some(B) + [("BR", r.choice([a, b]), S(B)), ("BR", b, S(B))])]
                        + [("IF", S(A), some(A) + [("CT", a, S(A))], arm(A))]
                        + some(A)
                        + [("BR", a, S(A))],
                    )
                ]
                + r.choice([P([]), []])
            )
        return (
            pre
            + [
                (
                    "BLOCK",
                    a,
                    [
                        (
                            "BLOCK",
                            b,
                            [
                                (
                                    "IF",
                                    S([]),
                                    arm([]) + [("BR", r.choice([a, b]), S([]))],
                                    P([]) + [("BR", r.choice([a, b]), S([]))],
                                )
                            ]
                            + h()
                            + r.choice([[], [("JMP", a)]]),
                        )
                    ]
                    + some([])
                    + h(),
                )
            ]
            + r.choice([P([]), P([]), P([]) + [("JMP", None)]][:2])
        )

    def go(self, t, loops, labels):
        """something done to a tile, then lanes going elsewhere"""
        r = self.r
        self.marks += 1
        x = r.choice(
            [
                self.pair(loops),
                self.pair(loops),
                [("Z", t)],
                [("CH", t, 1, self.marks - 1)],
                [("ST", t, self.marks - 1)],
            ]
        )
        L_ = labels[-3:]
        way = r.randrange(5)
        if way == 0:
            return [("IF", self.site(loops), x + [("JMP", r.choice(L_)[1])], [])]
        if way == 1:
            return x + [("BR", r.choice(L_)[1], self.site(loops)), ("BR", r.choice(L_)[1], self.site(loops))]
        if way == 2:
            return x + [("BR", r.choice(L_)[1], self.site(loops)), ("JMP", r.choice(L_)[1])]
        return x + [("BR", r.choice(L_)[1], self.site(loops))]

    def stmts(self, n, depth, loops, labels):
        r, out = self.r, []
        for _ in range(n):
            if self.budget <= 0:
                break
            self.budget -= 1
            k = r.choices(
                [
                    "pair",
                    "CH",
                    "C1",
                    "Z",
                    "CP",
                    "SW",
                    "RA",
                    "RB",
                    "SP",
                    "SZ",
                    "IF",
                    "LOOP",
                    "BLOCK",
                    "BR",
                    "CT",
                    "RET",
                    "ST",
                    "GO",
                    "SOUP",
                    "SWI",
                ],
                self.weights,
            )[0]
            t = r.choice(self.tiles)
            if k in ("IF", "LOOP", "BLOCK", "SOUP") and depth == 0:
                k = "CH"
            if k == "SWI":  # one way in four by a word of the table; some do nothing, or leave
                if not depth:
                    continue
                st = self.site(loops, "UD")
                self.sites[st] = (self.sites[st][0] + "4", self.sites[st][1])
                arm = lambda: r.choice(
                    [
                        lambda: [],
                        lambda: [],
                        lambda: self.pair(loops),
                        lambda: [("Z", t)],
                        lambda: self.stmts(1, depth - 1, loops, labels),
                        lambda: self.go(t, loops, labels) if labels else [],
                    ]
                )()
                out.append(("SWI", st, [arm() for _ in range(4)]))
                continue
            if k == "GO" and not labels:
                k = "SOUP" if depth else "CH"
            if k == "GO":
                out += self.go(t, loops, labels)
                continue
            if k == "SOUP":  # forward jumps out of blocks in blocks
                b = []
                for _ in range(r.randint(2, 3)):
                    self.nid += 1
                    b = [("BLOCK", self.nid, b)]

                def fill(b, labels):
                    me = labels + [("B", b[0][1])]
                    inside = b[0][2]
                    if inside:
                        fill(inside, me)
                    for _ in range(r.randint(1, 2)):
                        b[0][2].extend(
                            self.go(r.choice(self.tiles), loops, me)
                            if r.random() < 0.8
                            else self.stmts(1, depth - 1, loops, me)
                        )

                fill(b, labels)
                out += b
                continue
            if k == "pair":
                out += self.pair(loops)
            elif k == "CH":
                self.marks += 1
                out.append(("CH", t, r.choice([1, 1, 5]), self.marks - 1))
            elif k == "C1":
                self.marks += 1
                out.append(("C1", t, r.randrange(8), self.marks - 1))
            elif k == "Z":
                out.append(("Z", t))
            elif k == "CP":
                out.append(("CP", t, 1 - t))
            elif k == "SW":
                out.append(("SW", t))
            elif k == "RA":
                out.append(("RA", r.randrange(2), self.site(loops, "UDD")))
            elif k == "RB":
                out.append(("RB", r.randrange(4), self.site(loops, "UDD")))
            elif k == "SP":
                out.append(("SP", r.randrange(2), self.site(loops)))
            elif k == "SZ":
                p = r.randrange(2)
                if r.random() < 0.6:
                    out.append(("SP", p, self.site(loops, "UUUDN")))
                out.append(("SZ", t, p, r.random() < 0.5, r.choice(["all", "all", "all", "lo", "opp"])))
            elif k == "IF":
                st = self.site(loops)
                a = self.stmts(r.randint(1, 3), depth - 1, loops, labels)
                b = self.stmts(r.randint(1, 3), depth - 1, loops, labels) if r.random() < 0.4 else []
                out.append(("IF", st, a, b))
            elif k in ("LOOP", "BLOCK"):
                self.nid += 1
                me = self.nid
                if k == "LOOP":
                    if len(loops) == 3:
                        continue
                    inner = loops + [me]
                    b = self.stmts(r.randint(2, 5), depth - 1, inner, labels + [("L", me)])
                    way = r.choice(["end", "end", "start", "both"])
                    if way != "start":
                        b.append(("BR", me, self.site(inner, "UDDN")))
                    if way != "end":
                        b.insert(0, ("BR", me, self.site(inner, "UDDN")))
                    out.append(("LOOP", me, b))
                else:
                    out.append(
                        (
                            "BLOCK",
                            me,
                            self.stmts(r.randint(2, 5), depth - 1, loops, labels + [("B", me)]) or [("Z", t)],
                        )
                    )
            elif k == "BR" and labels:
                out.append(("BR", r.choice(labels[-2:])[1], self.site(loops)))
            elif k == "CT" and any(x[0] == "L" for x in labels):
                out.append(("CT", r.choice([x for x in labels if x[0] == "L"][-2:])[1], self.site(loops)))
            elif k == "RET" and depth < 3:
                out.append(("RET", self.site(loops)))
            elif k == "ST":
                self.marks += 1
                out.append(("ST", t, self.marks - 1))
        return out


class PTX:
    def __init__(self, g):
        self.g, self.o, self.n = g, [], 0
        o = self.o
        o.append(
            ".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry k(.param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u64 p_d, .param .u64 p_t, .param .u64 p_m)\n.maxntid 32, 1, 1\n{"
        )
        for r, n in (("c", 16), ("a", 8), ("b", 8), ("i", g.nid + 1), ("w", 16)):
            o.append(f"  .reg .b32 %{r}<{n}>;")
        o.append(
            "  .reg .b32 %lane; .reg .b32 %v; .reg .b32 %x; .reg .b32 %y;\n  .reg .pred %p<2>; .reg .pred %q;\n  .reg .b64 %pa; .reg .b64 %pb; .reg .b64 %pc; .reg .b64 %pd; .reg .b64 %pt; .reg .b64 %pm; .reg .b64 %t;"
        )
        for x in "abcdtm":
            o.append(f"  ld.param.u64 %p{x}, [p_{x}];")
        o.append("  mov.u32 %lane, %laneid;")
        for p, w in (("a", 16), ("b", 8), ("c", 64), ("d", 64), ("m", 4)):
            o.append(f"  mul.wide.u32 %t, %lane, {w};\n  add.u64 %p{p}, %p{p}, %t;")
        for j in range(2):
            o.append(f"  ld.global.v4.b32 {{{self.t('a', 4*j)}}}, [%pa+{512*j}];")
        for j in range(4):
            o.append(f"  ld.global.v2.b32 {{{self.t('b', 2*j, 2)}}}, [%pb+{256*j}];")
        for t, how in enumerate(g.init):
            for h in range(2):
                if how == "load":
                    o.append(f"  ld.global.v4.b32 {{{self.t('c', 8*t+4*h)}}}, [%pc+{32*t+16*h}];")
                if how == "zero":
                    o += [f"  mov.b32 %c{8*t+4*h+e}, 0;" for e in range(4)]
        if not getattr(g, "pundef", 0):
            o += ["  setp.ne.u32 %p0, 0, 0;", "  setp.ne.u32 %p1, 0, 0;"]
        self.emit(g.body)
        for t in range(2):
            for h in range(2):
                o.append(f"  st.global.v4.b32 [%pd+{32*t+16*h}], {{{self.t('c', 8*t+4*h)}}};")
        o.append("  ret;\n}")
        self.text = "\n".join(o) + "\n"

    @staticmethod
    def t(p, f, n=4):
        return ", ".join(f"%{p}{f+i}" for i in range(n))

    def look(self, st):
        """%v = the table's word for this site and iteration"""
        kind, loops = self.g.sites[st]
        o = self.o
        o.append("  mov.u32 %x, 0;")
        for l in loops:
            o.append(f"  mad.lo.u32 %x, %x, {K}, %i{l};")
        o.append(f"  shl.b32 %x, %x, 7;\n  add.u32 %x, %x, {st * K**3 * 128};")
        if kind[0] == "D":
            o.append("  shl.b32 %y, %lane, 2;\n  add.u32 %x, %x, %y;")
        o.append("  cvt.u64.u32 %t, %x;\n  add.u64 %t, %pt, %t;\n  ld.global.u32 %v, [%t];")

    def cond(self, st, p="q"):
        kind, loops = self.g.sites[st]
        o = self.o
        if kind == "L":
            o.append(f"  setp.lt.u32 %{p}, %lane, 16;")
            return
        if kind == "N":
            o.append(f"  ld.global.u32 %v, [%pt+{st * K**3 * 128}];\n  setp.ge.u32 %{p}, %i{loops[-1]}, %v;")
            return
        self.look(st)
        o.append(f"  setp.ne.u32 %{p}, %v, 0;")

    def lab(self):
        self.n += 1
        return f"X{self.n}"

    def emit(self, body):
        o = self.o
        for x in body:
            k = x[0]
            if k == "M":
                _, t, h, a, b = x
                c = self.t("c", 8 * t + 4 * h)
                o.append(f"  {MMA} {{{c}}}, {{{self.t('a', 4*a)}}}, {{{self.t('b', 2*b, 2)}}}, {{{c}}};")
            elif k == "CH":
                _, t, m, site = x
                o.append(f"  st.global.b32 [%pm+{128*site}], %c{8*t};")
                o += [f"  mad.lo.s32 %c{8*t+r}, %c{8*t+r}, {m}, {r+1};" for r in range(8)]
            elif k == "C1":
                _, t, r, site = x
                o.append(f"  st.global.b32 [%pm+{128*site}], %c{8*t+r};\n  add.u32 %c{8*t+r}, %c{8*t+r}, 7;")
            elif k == "ST":
                o.append(f"  st.global.b32 [%pm+{128*x[2]}], %c{8*x[1]+3};")
            elif k == "ZH":
                o += [f"  mov.b32 %c{8*x[1]+r}, 0;" for r in range(4)]
            elif k == "Z":
                o += [f"  mov.b32 %c{8*x[1]+r}, 0;" for r in range(8)]
            elif k == "CP":
                o += [f"  mov.b32 %c{8*x[1]+r}, %c{8*x[2]+r};" for r in range(8)]
            elif k == "SW":
                o += [f"  mov.b32 %w{r}, %c{8*x[1]+r};" for r in range(8)] + [
                    f"  mov.b32 %c{8*x[1]+r}, %w{r^4};" for r in range(8)
                ]
            elif k in ("RA", "RB"):
                self.look(x[2])
                w = 512 if k == "RA" else 256
                o.append(f"  mul.wide.u32 %t, %v, {w};\n  add.u64 %t, %p{k[1].lower()}, %t;")
                o.append(
                    f"  ld.global.v4.b32 {{{self.t('a', 4*x[1])}}}, [%t];"
                    if k == "RA"
                    else f"  ld.global.v2.b32 {{{self.t('b', 2*x[1], 2)}}}, [%t];"
                )
            elif k == "SP":
                self.cond(x[2], f"p{x[1]}")
            elif k == "SZ":
                _, t, p, inv, which = x
                for r in range(8 if which != "lo" else 4):
                    c, i = f"%c{8*t+r}", inv != (which == "opp" and r >= 4)
                    o.append(f"  selp.b32 {c}, {'0, ' + c if i else c + ', 0'}, %p{p};")
            elif k == "IF":
                e, z = self.lab(), self.lab()
                self.cond(x[1])
                o.append(f"  @!%q bra {e};")
                self.emit(x[2])
                if x[3]:
                    o.append(f"  bra {z};")
                o.append(f"{e}:")
                self.emit(x[3])
                o.append(f"{z}:")
            elif k == "SWI":
                z = self.lab()
                ls = [self.lab() if a else z for a in x[2]]
                self.look(x[1])
                for j in range(3):
                    o.append(f"  setp.eq.u32 %q, %v, {j};\n  @%q bra {ls[j]};")
                o.append(f"  bra {ls[3]};")
                for l, a in zip(ls, x[2]):
                    if a:
                        o.append(f"{l}:")
                        self.emit(a)
                        o.append(f"  bra {z};")
                o.append(f"{z}:")
            elif k == "LOOP":
                o.append(f"  mov.u32 %i{x[1]}, 0;\nH{x[1]}:")
                self.emit(x[2])
                o.append(f"C{x[1]}:\n  add.u32 %i{x[1]}, %i{x[1]}, 1;\n  bra H{x[1]};\nE{x[1]}:")
            elif k == "BLOCK":
                self.emit(x[2])
                o.append(f"E{x[1]}:")
            elif k == "BR":
                self.cond(x[2])
                o.append(f"  @%q bra E{x[1]};")
            elif k == "CT":
                self.cond(x[2])
                o.append(f"  @%q bra C{x[1]};")
            elif k == "JMP":
                o.append(f"  bra E{x[1]};")
            elif k == "RET":
                self.cond(x[1])
                o.append("  @%q bra RET;")
            elif k == "TRAP":
                self.cond(x[1])
                o.append("  @%q bra TRAP;")


def ptx(g):
    text = PTX(g).text
    if "bra TRAP" in text:
        text = text.replace("  ret;\n}", "  ret;\nTRAP:\n  trap;\nRET:\n  ret;\n}")
    else:
        text = text.replace("  ret;\n}", "RET:\n  ret;\n}")
    return text


# -- the model -------------------------------------------------------------------------------------------
class Illegal(Exception):
    pass


class Model:
    """Runs a program with a mask. data None: only the way the lanes take (fills the table)."""

    def __init__(self, g, r, same, table=None, data=None):
        self.g, self.r, self.same, self.data = g, r, same, data
        self.fill = table is None
        n = len(g.sites) * K**3 * 32
        self.table = [r.getrandbits(1) for _ in range(n)] if self.fill else table
        if self.fill:
            for st, (k, _) in enumerate(g.sites):
                if k[1:]:
                    self.table[st * K**3 * 32 : (st + 1) * K**3 * 32] = [r.randrange(4) for _ in range(K**3 * 32)]
                if k == "N":
                    self.table[st * K**3 * 32] = r.randrange(K)
        self.i = {}
        self.brk = {}
        self.cnt = {}
        self.seen = set()
        self.mms = self.div = self.score = 0
        self.steps = 0
        self.split = False
        self.p = [[None if getattr(g, "pundef", 0) else False] * L for _ in range(2)]
        if data:
            self.c = [
                [
                    None if how == "undef" else 0 if how == "zero" else data["c"][l][8 * t + e]
                    for t, how in enumerate(g.init)
                    for e in range(8)
                ]
                for l in range(L)
            ]
            self.a = [list(data["a"][j]) for j in range(2)]
            self.b = [list(data["b"][j]) for j in range(4)]
            self.mark = {}
            self.out = {}
        left = self.run(g.body, FULL)
        if data:
            for l in left:
                self.out[l] = list(self.c[l])

    def words(self, st, m, value=False):
        kind, loops = self.g.sites[st]
        base = 0
        for l in loops:
            base = base * K + self.i[l]
        base = (st * K**3 + base) * 32
        if kind == "L":
            return {l: l < 16 for l in m}
        if kind == "N":
            return {l: self.i[loops[-1]] >= self.table[st * K**3 * 32] for l in m}
        if self.fill and (st, base) not in self.seen:
            self.seen.add((st, base))
            r = self.r
            pick = (lambda: r.randrange(4)) if value else (lambda: r.getrandbits(1))
            one = pick()
            how = r.randrange(5)
            if kind[0] == "U" or r.random() < self.same:
                v = [one] * L
            elif how == 0:
                v = [one if l < 16 else pick() for l in range(L)]
            elif how == 1:
                v = [(l & 1) if not value else l & 3 for l in range(L)]
            elif how == 2:
                v = [one if l != 7 else (one ^ 1) for l in range(L)]
            elif how == 3:
                v = [int(l < 16) for l in range(L)]
            else:
                v = [pick() for _ in range(L)]
            self.table[base : base + L] = v
        if kind[0] == "U":
            return {l: self.table[base] for l in m}
        return {l: self.table[base + l] for l in m}

    def cond(self, st, m):
        w = self.words(st, m)
        y = frozenset(l for l in m if w[l])
        if y and y != m:
            self.div += 1
            self.split = True
        return y

    def run(self, body, m):
        g, D = self.g, self.data
        for x in body:
            if not m:
                return m
            self.steps += 1
            if self.steps > 400:
                raise Illegal
            k = x[0]
            if k == "M":
                if m != FULL:
                    raise Illegal
                self.mms += 1
                if self.split:
                    self.score += 1
                    self.split = False
                if D:
                    _, t, h, a, b = x
                    f = 8 * t + 4 * h
                    d = s.mma_m16n8k32_s8(
                        self.a[a], self.b[b], [[v or 0 for v in self.c[l][f : f + 4]] for l in range(L)]
                    )
                    for l in range(L):
                        self.c[l][f : f + 4] = [None if o is None else n for o, n in zip(self.c[l][f : f + 4], d[l])]
            elif k in ("CH", "C1", "ST"):
                if D:
                    t = x[1]
                    for l in m:
                        c = self.c[l]
                        if k == "CH":
                            self.mark[x[3], l] = c[8 * t]
                            for r in range(8):
                                c[8 * t + r] = None if c[8 * t + r] is None else (c[8 * t + r] * x[2] + r + 1) & M32
                        elif k == "C1":
                            self.mark[x[3], l] = c[8 * t + x[2]]
                            c[8 * t + x[2]] = None if c[8 * t + x[2]] is None else (c[8 * t + x[2]] + 7) & M32
                        else:
                            self.mark[x[2], l] = c[8 * t + 3]
            elif k == "ZH":
                if D:
                    for l in m:
                        self.c[l][8 * x[1] : 8 * x[1] + 4] = [0] * 4
            elif k in ("Z", "CP", "SW"):
                if D:
                    for l in m:
                        c, t = self.c[l], x[1]
                        c[8 * t : 8 * t + 8] = (
                            [0] * 8
                            if k == "Z"
                            else (
                                c[8 * x[2] : 8 * x[2] + 8]
                                if k == "CP"
                                else c[8 * t + 4 : 8 * t + 8] + c[8 * t : 8 * t + 4]
                            )
                        )
            elif k in ("RA", "RB"):
                w = self.words(x[2], m, True)
                if D:
                    dst, src = (self.a, D["a"]) if k == "RA" else (self.b, D["b"])
                    for l in m:
                        dst[x[1]][l] = src[w[l]][l]
            elif k == "SP":
                w = self.words(x[2], m)
                for l in m:
                    self.p[x[1]][l] = bool(w[l])
            elif k == "SZ":
                if D:
                    _, t, p, inv, which = x
                    for l in m:
                        for r in range(8 if which != "lo" else 4):
                            i = inv != (which == "opp" and r >= 4)
                            if self.p[p][l] is None:
                                self.c[l][8 * t + r] = None
                            elif self.p[p][l] == i:
                                self.c[l][8 * t + r] = 0
            elif k == "IF":
                y = self.cond(x[1], m)
                m = self.run(x[2], y) | self.run(x[3], m - y)
            elif k == "SWI":
                w = self.words(x[1], m, True)
                left = frozenset()
                if len({w[l] for l in m}) > 1:
                    self.div += 1
                    self.split = True
                for j in range(4):
                    left |= self.run(x[2][j], frozenset(l for l in m if w[l] == j))
                m = left
            elif k == "LOOP":
                me = x[1]
                self.brk[me] = frozenset()
                self.i[me] = 0
                act = m
                while act:
                    if self.i[me] >= K:
                        raise Illegal
                    self.cnt[me] = frozenset()
                    act = self.run(x[2], act) | self.cnt[me]
                    self.i[me] += 1
                m = self.brk[me]
            elif k == "BLOCK":
                self.brk[x[1]] = frozenset()
                m = self.run(x[2], m) | self.brk[x[1]]
            elif k in ("BR", "CT"):
                y = self.cond(x[2], m)
                d = self.brk if k == "BR" else self.cnt
                d[x[1]] |= y
                m -= y
            elif k == "JMP":
                self.brk[x[1]] |= m
                m = frozenset()
            elif k == "RET":
                m -= self.cond(x[1], m)
            elif k == "TRAP":
                kind, loops = g.sites[x[1]]
                base = 0
                for l in loops:
                    base = base * K + self.i[l]
                base = (x[1] * K**3 + base) * 32
                self.seen.add((x[1], base))
                if self.fill:
                    self.table[base : base + L] = [0] * L
        return m


def words(r, k):
    return [[r.getrandbits(32) for _ in range(k)] for _ in range(L)]


def pack(f):
    return bytearray(b"".join(struct.pack(f"<{len(w)}I", *w) for x in f for w in x))


def ways(g, r, want, tries=250):
    found = []
    for _ in range(tries):
        try:
            m = Model(g, random.Random(r.getrandbits(32)), r.choice([0.3, 0.6, 0.8, 0.9, 0.97]))
        except Illegal:
            continue
        if m.mms:
            found.append((m.score * 3 + min(m.div, 6) + min(m.mms, 6) / 2 + r.random(), m))
    found.sort(key=lambda x: -x[0])
    out, sig = [], set()
    for _, m in found:
        k = (m.mms, m.div, m.score)
        if k in sig and len(sig) > 1:
            continue
        sig.add(k)
        out.append(m)
        if len(out) == want:
            break
    return out


def compare(g, ir, m, r):
    data = {
        "a": [words(r, 4) for _ in range(4)],
        "b": [words(r, 2) for _ in range(4)],
        "c": [[r.randrange(-9999, 9999) & M32 for _ in range(16)] for _ in range(L)],
    }
    e = Model(g, None, 0, m.table, data)
    bufs = {
        "a": pack(data["a"]),
        "b": pack(data["b"]),
        "c": pack([data["c"]]),
        "d": bytearray(b"\xa5" * 2048),
        "t": bytearray(struct.pack(f"<{len(m.table)}I", *m.table)) or bytearray(4),
        "m": bytearray(b"\xa5" * (128 * max(g.marks, 1))),
    }
    s.run(ir, "k", bufs, args=[("buffer", x) for x in "abcdtm"])
    bad = []
    for l in range(L):
        got = struct.unpack_from("<16I", bufs["d"], 64 * l)
        exp = e.out.get(l, [0xA5A5A5A5] * 16)
        bad += [("d", l, i) for i in range(16) if exp[i] is not None and exp[i] != got[i]]
        for st in range(g.marks):
            x = e.mark.get((st, l), 0xA5A5A5A5)
            if x is not None and struct.unpack_from("<I", bufs["m"], 128 * st + 4 * l)[0] != x:
                bad.append(("mark", st, l))
    return bad


def build(text, d, zoc, wmma="1"):
    d.mkdir(parents=True, exist_ok=True)
    (d / "k.ptx").write_text(text)
    for f in d.glob("k.opt.ll"):
        f.unlink()
    p = subprocess.run(
        [zoc, "--arch=gfx1201", f"--output-dir={d}", str(d / "k.ptx")],
        capture_output=True,
        text=True,
        env={**os.environ, "ZLUDA_WMMA": wmma},
    )
    if p.returncode or not (d / "k.opt.ll").is_file():
        raise RuntimeError("zoc: " + (p.stderr or p.stdout)[-400:])
    return (d / "k.opt.ll").read_text()


def run(zoc: str, seed: int = 1, seconds: float = 0, kernels: int = 0, keep: Path | None = None, log=print) -> dict:
    """Kernels from `seed` on, for `seconds` or as many as `kernels`: what ran and what was wrong."""
    end, res = time.monotonic() + seconds, {"kernels": 0, "runs": 0, "after_lanes_parted": 0, "wrong": []}
    with tempfile.TemporaryDirectory() as tmp:
        while res["kernels"] < kernels if kernels else time.monotonic() < end:
            g, r, this = Gen(seed), random.Random(seed ^ 0x5EED), seed
            seed += 1
            w = ways(g, r, 4)
            if not w or (max(m.score for m in w) == 0 and r.random() < 0.7):
                continue
            res["kernels"] += 1
            d = (keep or Path(tmp)) / (str(this) if keep else "k")
            try:
                ir = build(ptx(g), d, zoc)
            except RuntimeError as e:
                res["wrong"].append((this, str(e)))
                log(f"seed {this}: {e}")
                continue
            for j, m in enumerate(w):
                res["runs"] += 1
                res["after_lanes_parted"] += m.score > 0
                try:
                    bad = compare(g, ir, m, r)
                except s.IRError as e:
                    bad = [str(e)]
                if bad:
                    res["wrong"].append((this, j, bad[:3]))
                    log(f"seed {this} way {j}: {len(bad)} wrong, {bad[:3]}")
    res["next_seed"] = seed
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--keep", type=Path, help="keep each kernel's PTX and code here, a folder a seed")
    a = ap.parse_args()
    zoc = os.environ.get("ZOC")
    if not zoc:
        print("set ZOC to the patched ZLUDA's zoc")
        return 2
    res = run(zoc, a.seed, a.seconds, keep=a.keep)
    print(
        f"{res['kernels']} kernels, {res['runs']} runs, {res['after_lanes_parted']} of them with a multiply after "
        f"lanes had parted; {len(res['wrong'])} wrong; next seed {res['next_seed']}"
    )
    return 1 if res["wrong"] else 0


if __name__ == "__main__":
    sys.exit(main())
