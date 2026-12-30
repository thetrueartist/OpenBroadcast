"""ZLUDA's RDNA4 path for NVIDIA's int8 multiply (patch 0014, ZLUDA_WMMA=1) on test kernels shaped as
NVIDIA's are, without a GPU: each kernel is compiled by ZLUDA's offline compiler for gfx1201, its
optimized IR executed lane by lane (simt_ir.py, RDNA4's v_wmma by the layout the matrix probe read
off an RX 9070 XT) and compared with NVIDIA's mma.sync as the PTX ISA lays its fragments out; then
what the compiled main loop keeps is checked (the accumulators stay in RDNA4's layout through it).

    ZOC=<patched zoc> python wmma_check.py [--keep DIR]

The kernels:

  loop   two multiplies sharing A in a loop, accumulators carried by the loop
  loop2  2 x 4 tiles x 2 k-steps an iteration, the second k-step in another order, bounds checks
         that trap between multiplies, and a store between two that must then not pair
  loop3  the loop's accumulators are halves of two different pairs made before it; a computation
         from one multiply's result between it and its partner, stored after both
  loop4  every accumulator cleared (against zero) at the start of some iterations, one condition
  loop5  the two halves of a pair cleared on opposite conditions
  loop6  the two halves of a pair cleared on two different conditions
  loop7  every accumulator cleared on a condition that differs from lane to lane
  loop8  after the loop, only half the lanes store the accumulators (a branch by lane)
  loop9  after the loop, half the lanes store and change an accumulator before all store them
  loop10 after the loop, half the lanes store and change every accumulator (phis of a whole tile
         where the lanes come from two ways)
  loop11 the loop passed by when there is nothing to do, the accumulators then never written (the
         shape of most of NVIDIA's int8 kernels); loop12 the same with zeros for them
  part13 a multiply, a computation only half the lanes make, and a multiply that all make again
  part14 the same in a loop, the lanes coming together in its next iteration
  loop15 after the loop, a loop that each lane leaves after its own number of iterations
  next16 a block half the lanes come to in every iteration but the last, after a multiply of all
  next17 lanes that part in a loop's last iteration and come together at a multiply after the loop
  next18 a loop that multiplies once, which each lane leaves after its own number of iterations
  next19 the accumulators cleared on a condition that is the wave's in the loop that makes it, and
         each lane's own where it is used, as each left that loop in another iteration
  part20 the accumulators cleared on a condition that half the lanes never write: theirs are then
         undefined, and the others' must not be

loop11 on, and the limits on lane permutes, are for ZLUDA patch 0015: with 0014 alone this check fails
(next16 to next19, part20 and loop15 on their results).

This is a check of the compiler pass and of nothing else: it is not GPU validation.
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simt_ir as s  # noqa: E402

MMA = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
HEAD = ".version 7.8\n.target sm_80\n.address_size 64\n"


def _regs(kind: str, names) -> list[str]:
    return [f"  .reg .{kind} %{n};" for n in names]


def _mma(d: str, a: str, b: str, c: str) -> str:
    return f"  {MMA} {{{d}}}, {{{a}}}, {{{b}}}, {{{c}}};"


def _tile(prefix: str, first: int, count: int = 4) -> str:
    return ", ".join(f"%{prefix}{first + i}" for i in range(count))


def loop_ptx(name: str = "loop", clear: str = "", after: str = "") -> str:
    """Two multiplies sharing A over n iterations; C 8 words a lane at c[lane * 32], D to d.
    clear: "", "uniform" (every accumulator cleared when i & mask == 0), "opposite" (the second
    pair's when it is not), "other" (the second pair's when i & 2 * mask == 0), "lane" (every
    accumulator when (i + lane) & mask == 0). after: "", "store_half" (only lanes below 16 store),
    "change_half" (lanes below 16 store their first accumulator and add 1 to it first)."""
    L = [HEAD, f".visible .entry {name}(.param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u64 p_d, "
               f".param .u32 p_n, .param .u32 p_mask)", ".maxntid 32, 1, 1", "{"]
    L += _regs("b32", [f"a{i}" for i in range(4)] + [f"b{i}" for i in range(4)] + [f"c{i}" for i in range(8)]
               + ["n", "i", "lane", "mask", "bits", "bits2"])
    L += _regs("b64", ["pa", "pb", "pc", "pd", "t", "qa", "qb"]) + _regs("pred", ["p", "clr", "clr2", "low"])
    L += [f"  ld.param.u64 %p{x}, [p_{x}];" for x in "abcd"]
    L += ["  ld.param.u32 %n, [p_n];", "  ld.param.u32 %mask, [p_mask];", "  mov.u32 %lane, %laneid;",
          "  mul.wide.u32 %t, %lane, 32;", "  add.u64 %pc, %pc, %t;", "  add.u64 %pd, %pd, %t;",
          f"  ld.global.v4.b32 {{{_tile('c', 0)}}}, [%pc];", f"  ld.global.v4.b32 {{{_tile('c', 4)}}}, [%pc+16];",
          "  mul.wide.u32 %t, %lane, 16;", "  add.u64 %qa, %pa, %t;", "  mul.wide.u32 %t, %lane, 8;",
          "  add.u64 %qb, %pb, %t;", "  mov.u32 %i, 0;", "LOOP:"]
    if clear == "lane":
        L += ["  add.u32 %bits, %i, %lane;", "  and.b32 %bits, %bits, %mask;", "  setp.eq.u32 %clr, %bits, 0;"]
        L += [f"  selp.b32 %c{r}, 0, %c{r}, %clr;" for r in range(8)]
    elif clear:
        L += ["  and.b32 %bits, %i, %mask;", "  setp.eq.u32 %clr, %bits, 0;", "  shl.b32 %bits2, %mask, 1;",
              "  and.b32 %bits2, %i, %bits2;", "  setp.eq.u32 %clr2, %bits2, 0;"]
        L += [f"  selp.b32 %c{r}, 0, %c{r}, %clr;" for r in range(4)]
        second = {"uniform": "selp.b32 %c{r}, 0, %c{r}, %clr;", "opposite": "selp.b32 %c{r}, %c{r}, 0, %clr;",
                  "other": "selp.b32 %c{r}, 0, %c{r}, %clr2;"}[clear]
        L += ["  " + second.format(r=r) for r in range(4, 8)]
    L += [f"  ld.global.v4.b32 {{{_tile('a', 0)}}}, [%qa];", "  ld.global.v2.b32 {%b0, %b1}, [%qb];",
          "  ld.global.v2.b32 {%b2, %b3}, [%qb+256];",
          _mma(_tile("c", 0), _tile("a", 0), "%b0, %b1", _tile("c", 0)),
          _mma(_tile("c", 4), _tile("a", 0), "%b2, %b3", _tile("c", 4)),
          "  add.u64 %qa, %qa, 512;", "  add.u64 %qb, %qb, 512;", "  add.u32 %i, %i, 1;",
          "  setp.lt.u32 %p, %i, %n;", "  @%p bra LOOP;", "  setp.lt.u32 %low, %lane, 16;"]
    if after == "store_half":
        L += ["  @!%low bra DONE;"]
    if after == "change_half":
        # the store keeps it a branch (LLVM would make a select of a lone add)
        L += ["  @!%low bra STORE;", "  st.global.b32 [%pd+64], %c0;", "  add.u32 %c0, %c0, 1;", "STORE:"]
    if after == "change_all_half":
        L += ["  @!%low bra STORE;", "  st.global.b32 [%pd+64], %c0;"]
        L += [f"  add.u32 %c{r}, %c{r}, {r + 1};" for r in range(8)] + ["STORE:"]
    if after == "own_loop":         # 1 to 4 times, by lane
        L += ["  and.b32 %n, %lane, 3;", "OWN:", "  st.global.b32 [%pd+1024], %c0;"]
        L += [f"  mad.lo.s32 %c{r}, %c{r}, 5, {r + 1};" for r in range(8)]
        L += ["  setp.ne.u32 %p, %n, 0;", "  sub.u32 %n, %n, 1;", "  @%p bra OWN;"]
    L += [f"  st.global.v4.b32 [%pd], {{{_tile('c', 0)}}};", f"  st.global.v4.b32 [%pd+16], {{{_tile('c', 4)}}};",
          "DONE:", "  ret;", "}"]
    return "\n".join(L) + "\n"


def skip_ptx(name: str, zero: bool) -> str:
    """loop_ptx's two multiplies, with the loop passed by when n is 0: what is stored after it is then
    registers never written, or zeros."""
    text = loop_ptx(name)
    regs = _regs("b32", [f"d{i}" for i in range(8)]) + _regs("pred", ["none"])
    text = text.replace("  ld.param.u64 %pa", "\n".join(regs) + "\n  ld.param.u64 %pa", 1)
    start = [f"  mov.b32 %d{r}, 0;" for r in range(8)] if zero else []
    start += ["  setp.eq.u32 %none, %n, 0;", "  @%none bra EXIT;"]
    text = text.replace("LOOP:", "\n".join(start) + "\nLOOP:", 1)
    end = [f"  mov.b32 %d{r}, %c{r};" for r in range(8)] + ["EXIT:"]
    text = text.replace("  setp.lt.u32 %low, %lane, 16;", "\n".join(end), 1)
    return (text.replace(f"[%pd], {{{_tile('c', 0)}}}", f"[%pd], {{{_tile('d', 0)}}}")
            .replace(f"[%pd+16], {{{_tile('c', 4)}}}", f"[%pd+16], {{{_tile('d', 4)}}}"))


def part_ptx(name: str, loop: bool) -> str:
    """Half the lanes change the accumulators between two multiplies all of them make. BOTH has two
    ways in that each bring a whole tile: with `loop`, from one of two multiplies chosen by the
    iteration; without, from a multiply and from a way that brings zeros."""
    L = [HEAD, f".visible .entry {name}(.param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u64 p_d, "
               f".param .u32 p_n)", ".maxntid 32, 1, 1", "{"]
    L += _regs("b32", [f"a{i}" for i in range(4)] + [f"b{i}" for i in range(8)] + [f"c{i}" for i in range(8)]
               + ["n", "i", "lane", "odd"])
    L += _regs("b64", ["pa", "pb", "pc", "pd", "t"]) + _regs("pred", ["p", "low"])
    L += [f"  ld.param.u64 %p{x}, [p_{x}];" for x in "abcd"]
    L += ["  ld.param.u32 %n, [p_n];", "  mov.u32 %lane, %laneid;", "  setp.lt.u32 %low, %lane, 16;",
          "  mul.wide.u32 %t, %lane, 32;", "  add.u64 %pc, %pc, %t;", "  add.u64 %pd, %pd, %t;",
          f"  ld.global.v4.b32 {{{_tile('c', 0)}}}, [%pc];", f"  ld.global.v4.b32 {{{_tile('c', 4)}}}, [%pc+16];",
          "  mul.wide.u32 %t, %lane, 16;", "  add.u64 %pa, %pa, %t;", "  mul.wide.u32 %t, %lane, 8;",
          "  add.u64 %pb, %pb, %t;", f"  ld.global.v4.b32 {{{_tile('a', 0)}}}, [%pa];"]
    L += [f"  ld.global.v2.b32 {{%b{2 * j}, %b{2 * j + 1}}}, [%pb+{256 * j}];" for j in range(4)]
    first = [_mma(_tile("c", 0), _tile("a", 0), "%b0, %b1", _tile("c", 0)),
             _mma(_tile("c", 4), _tile("a", 0), "%b2, %b3", _tile("c", 4))]
    second = [_mma(_tile("c", 0), _tile("a", 0), "%b4, %b5", _tile("c", 0)),
              _mma(_tile("c", 4), _tile("a", 0), "%b6, %b7", _tile("c", 4))]
    change = ["BOTH:", "  st.global.b32 [%pd+1024], %c0;"] + [f"  add.u32 %c{r}, %c{r}, {r + 1};" for r in range(8)]
    if loop:
        L += ["  mov.u32 %i, 0;", "LOOP:", "  and.b32 %odd, %i, 1;", "  setp.eq.u32 %p, %odd, 0;", "  @%p bra EVEN;"]
        L += second + ["  @%low bra BOTH;", "  bra NEXT;", "EVEN:"] + first + ["  @!%low bra NEXT;"] + change
        L += ["NEXT:", "  add.u32 %i, %i, 1;", "  setp.lt.u32 %p, %i, %n;", "  @%p bra LOOP;"]
    else:
        L += ["  setp.ne.u32 %p, %n, 0;", "  @%p bra SOME;"] + [f"  mov.b32 %c{r}, 0;" for r in range(8)]
        L += ["  bra BOTH;", "SOME:"] + first + ["  @!%low bra LAST;"] + change + ["LAST:"] + second
    L += [f"  st.global.v4.b32 [%pd], {{{_tile('c', 0)}}};", f"  st.global.v4.b32 [%pd+16], {{{_tile('c', 4)}}};"]
    return "\n".join(L + ["  ret;", "}"]) + "\n"


def unwritten_ptx(name: str) -> str:
    """A tile that is zeros or comes from two multiplies, cleared when a word in memory is 0, which only
    the lanes below 16 read, and multiplied again."""
    text = part_ptx(name, loop=False)
    first = text.index("BOTH:")
    last = text.index("LAST:")
    text = text[:first] + "\n".join(
        ["BOTH:", "  @!%low bra LAST;", "  ld.global.b32 %i, [%pf+1024];", "  st.global.b32 [%pd+1024], %i;",
         "  setp.eq.u32 %clr, %i, 0;", "LAST:"] + [f"  selp.b32 %c{r}, 0, %c{r}, %clr;" for r in range(8)]
    ) + text[last + len("LAST:"):]
    text = text.replace("  @!%low bra LAST;\nBOTH:", "BOTH:", 1)
    text = text.replace("  ld.param.u64 %pa, [p_a];", "  .reg .b64 %pf;\n  .reg .pred %clr;\n  ld.param.u64 %pf, [p_b];\n"
                        "  ld.param.u64 %pa, [p_a];", 1)
    return text


def next_ptx(name: str, shape: str) -> str:
    """Two multiplies sharing A in a loop of n iterations (n odd), and two more after it. shape:
    "again": a multiply of its own first, then one of two pairs by the iteration, and a block lanes
    below 16 run every time and all of them the last time, the only one the loop is left from;
    "after": lanes below 16 leave the last iteration early, the others go on to change the
    accumulators; "own": the pair in iteration x only, zeros in the others, and lane L leaves after
    iteration L % 4 (x is 0, which the compiler does not know); "clear": before the pair a loop that
    lane L leaves in an iteration of its own, and the accumulators cleared on what that iteration
    computed. What else the loops compute keeps LLVM from turning them into another shape."""
    L = [HEAD, f".visible .entry {name}(.param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u64 p_d, "
               f".param .u32 p_n, .param .u32 p_x)", ".maxntid 32, 1, 1", "{"]
    L += _regs("b32", [f"a{i}" for i in range(4)] + [f"b{i}" for i in range(8)] + [f"c{i}" for i in range(8)]
               + [f"e{i}" for i in range(4)] + ["n", "i", "lane", "odd", "x", "y", "last"])
    L += _regs("b64", ["pa", "pb", "pc", "pd", "t"]) + _regs("pred", ["p", "q", "low", "clr"])
    L += [f"  ld.param.u64 %p{x}, [p_{x}];" for x in "abcd"]
    L += ["  ld.param.u32 %n, [p_n];", "  ld.param.u32 %x, [p_x];", "  mov.u32 %lane, %laneid;",
          "  setp.lt.u32 %low, %lane, 16;", "  sub.u32 %last, %n, 1;",
          "  mul.wide.u32 %t, %lane, 32;", "  add.u64 %pc, %pc, %t;", "  add.u64 %pd, %pd, %t;",
          f"  ld.global.v4.b32 {{{_tile('c', 0)}}}, [%pc];", f"  ld.global.v4.b32 {{{_tile('c', 4)}}}, [%pc+16];",
          f"  ld.global.v4.b32 {{{_tile('e', 0)}}}, [%pc+1024];",
          "  mul.wide.u32 %t, %lane, 16;", "  add.u64 %pa, %pa, %t;", "  mul.wide.u32 %t, %lane, 8;",
          "  add.u64 %pb, %pb, %t;", f"  ld.global.v4.b32 {{{_tile('a', 0)}}}, [%pa];"]
    L += [f"  ld.global.v2.b32 {{%b{2 * j}, %b{2 * j + 1}}}, [%pb+{256 * j}];" for j in range(4)]
    pair = [[_mma(_tile("c", 4 * t), _tile("a", 0), f"%b{4 * k + 2 * t}, %b{4 * k + 2 * t + 1}", _tile("c", 4 * t))
             for t in range(2)] for k in range(2)]
    zeros = [f"  mov.b32 %c{r}, 0;" for r in range(8)]
    change = ["  st.global.b32 [%pd+1024], %c0;"] + [f"  add.u32 %c{r}, %c{r}, {r + 1};" for r in range(8)]
    turn = ["  add.u32 %i, %i, 1;", "  setp.lt.u32 %p, %i, %n;", "  @%p bra LOOP;"]
    L += ["  mov.u32 %i, 0;", "LOOP:"]
    if shape == "again":
        L += [_mma(_tile("e", 0), _tile("a", 0), "%b0, %b1", _tile("e", 0)), "  setp.eq.u32 %q, %i, %last;",
              "  or.pred %clr, %low, %q;", "  and.b32 %odd, %i, 1;", "  setp.eq.u32 %p, %odd, 0;", "  @%p bra EVEN;"]
        L += pair[1] + ["  @%clr bra SOME;", "  bra NEXT;", "EVEN:"] + pair[0] + ["  @!%clr bra NEXT;", "SOME:"]
        L += change + ["  @%q bra AFTER;", "NEXT:", "  add.u32 %i, %i, 1;", "  bra LOOP;"]
    elif shape == "after":
        for k in range(12):                      # too much to copy in front of the loop with its test
            L += [f"  mad.lo.s32 %x, %x, {2 * k + 5}, %i;", f"  shr.u32 %y, %x, {k + 3};", "  xor.b32 %x, %x, %y;"]
        L += ["  st.global.b32 [%pd+1028], %x;"]
        L += ["  setp.eq.u32 %p, %i, %n;", "  @%p bra AFTER;", "  and.b32 %odd, %i, 1;", "  setp.eq.u32 %p, %odd, 1;",
              "  @%p bra ZERO;"] + pair[0]
        L += ["  setp.eq.u32 %q, %i, %last;", "  and.pred %q, %q, %low;", "  @%q bra AFTER;", "  bra BOTH;", "ZERO:"]
        L += zeros + ["BOTH:"] + change + ["  add.u32 %i, %i, 1;", "  bra LOOP;"]
    elif shape == "own":
        L += ["  setp.ne.u32 %p, %i, %x;", "  @%p bra ZERO;"] + pair[0] + ["  bra BOTH;", "ZERO:"] + zeros
        L += ["BOTH:", "  st.global.b32 [%pd+1024], %c0;", "  and.b32 %odd, %lane, 3;", "  setp.eq.u32 %p, %i, %odd;",
              "  @%p bra AFTER;", "  add.u32 %i, %i, 1;", "  bra LOOP;"]
    elif shape == "clear":
        L += ["OWN:", "  mad.lo.s32 %x, %x, 5, 3;", "  and.b32 %y, %x, 8;", "  setp.eq.u32 %clr, %y, 0;",
              "  selp.b32 %y, 16, 0, %clr;", "  add.u32 %x, %x, %y;", "  xor.b32 %y, %x, %lane;", "  and.b32 %y, %y, 3;", "  setp.ne.u32 %p, %y, 0;",
              "  st.global.b32 [%pd+1024], %x;", "  @%p bra OWN;"]
        L += [f"  selp.b32 %c{r}, 0, %c{r}, %clr;" for r in range(8)] + ["  add.u32 %x, %i, 1;"] + pair[0] + turn
    L += ["AFTER:"] + (pair[1] if shape != "clear" else [])
    L += [f"  st.global.v4.b32 [%pd], {{{_tile('c', 0)}}};", f"  st.global.v4.b32 [%pd+16], {{{_tile('c', 4)}}};",
          f"  st.global.v4.b32 [%pd+2048], {{{_tile('e', 0)}}};"]
    return "\n".join(L + ["  ret;", "}"]) + "\n"


def loop2_ptx() -> str:
    L = [HEAD, ".visible .entry loop2(.param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u64 p_d, "
               ".param .u64 p_e, .param .u32 p_n, .param .u32 p_lim)", ".maxntid 32, 1, 1", "{"]
    L += [f"  .reg .b32 %{r}<{n}>;" for r, n in (("a", 16), ("b", 16), ("c", 32))]
    L += _regs("b32", ["n", "lim", "i", "lane"]) + _regs("b64", ["pa", "pb", "pc", "pd", "pe", "t", "qa", "qb", "qe"])
    L += _regs("pred", ["p", "q"]) + [f"  ld.param.u64 %p{x}, [p_{x}];" for x in "abcde"]
    L += ["  ld.param.u32 %n, [p_n];", "  ld.param.u32 %lim, [p_lim];", "  mov.u32 %lane, %laneid;",
          "  mul.wide.u32 %t, %lane, 128;", "  add.u64 %pc, %pc, %t;", "  add.u64 %pd, %pd, %t;"]
    L += [f"  ld.global.v4.b32 {{{_tile('c', 4 * t)}}}, [%pc+{16 * t}];" for t in range(8)]
    L += ["  mul.wide.u32 %t, %lane, 16;", "  add.u64 %qa, %pa, %t;", "  mul.wide.u32 %t, %lane, 8;",
          "  add.u64 %qb, %pb, %t;", "  mul.wide.u32 %t, %lane, 4;", "  add.u64 %qe, %pe, %t;", "  mov.u32 %i, 0;",
          "LOOP:"]
    L += [f"  ld.global.v4.b32 {{{_tile('a', 4 * j)}}}, [%qa+{512 * j}];" for j in range(4)]
    L += [f"  ld.global.v2.b32 {{%b{2 * j}, %b{2 * j + 1}}}, [%qb+{256 * j}];" for j in range(8)]

    def mma(m, n, k):
        a, b, c = 4 * (2 * m + k), 2 * (2 * n + k), 4 * (4 * m + n)
        L.append(_mma(_tile("c", c), _tile("a", a), f"%b{b}, %b{b + 1}", _tile("c", c)))
    for x in [(0, 0), (0, 1), (0, 2), "check", (0, 3), (1, 0), "check", (1, 1), (1, 2), "store", (1, 3)]:
        if x == "check":
            L += ["  setp.gt.u32 %q, %i, %lim;", "  @%q trap;"]
        elif x == "store":          # the first k-step's m1 n2 accumulator, element 0, every iteration
            L += ["  mul.wide.u32 %t, %i, 128;", "  add.u64 %t, %qe, %t;", "  st.global.b32 [%t], %c24;"]
        else:
            mma(*x, 0)
    for x in [(0, 3), (0, 0), (0, 1), (0, 2), "check", (1, 1), (1, 0), (1, 3), (1, 2)]:
        if x == "check":
            L += ["  setp.gt.u32 %q, %i, %lim;", "  @%q trap;"]
        else:
            mma(*x, 1)
    L += ["  add.u64 %qa, %qa, 2048;", "  add.u64 %qb, %qb, 2048;", "  add.u32 %i, %i, 1;",
          "  setp.lt.u32 %p, %i, %n;", "  @%p bra LOOP;"]
    L += [f"  st.global.v4.b32 [%pd+{16 * t}], {{{_tile('c', 4 * t)}}};" for t in range(8)]
    return "\n".join(L + ["  ret;", "}"]) + "\n"


def loop3_ptx() -> str:
    L = [HEAD, ".visible .entry loop3(.param .u64 p_a, .param .u64 p_b, .param .u64 p_c, .param .u64 p_d, "
               ".param .u64 p_e, .param .u32 p_n)", ".maxntid 32, 1, 1", "{"]
    L += [f"  .reg .b32 %{r}<{n}>;" for r, n in (("a", 8), ("b", 8), ("c", 16))]
    L += _regs("b32", ["n", "i", "lane", "s"]) + _regs("b64", ["pa", "pb", "pc", "pd", "pe", "t", "qa", "qb", "qe"])
    L += _regs("pred", ["p"]) + [f"  ld.param.u64 %p{x}, [p_{x}];" for x in "abcde"]
    L += ["  ld.param.u32 %n, [p_n];", "  mov.u32 %lane, %laneid;", "  mul.wide.u32 %t, %lane, 64;",
          "  add.u64 %pc, %pc, %t;", "  add.u64 %pd, %pd, %t;"]
    L += [f"  ld.global.v4.b32 {{{_tile('c', 4 * t)}}}, [%pc+{16 * t}];" for t in range(4)]
    L += ["  mul.wide.u32 %t, %lane, 16;", "  add.u64 %qa, %pa, %t;", "  mul.wide.u32 %t, %lane, 8;",
          "  add.u64 %qb, %pb, %t;", "  mul.wide.u32 %t, %lane, 4;", "  add.u64 %qe, %pe, %t;",
          f"  ld.global.v4.b32 {{{_tile('a', 0)}}}, [%qa];", f"  ld.global.v4.b32 {{{_tile('a', 4)}}}, [%qa+512];"]
    L += [f"  ld.global.v2.b32 {{%b{2 * j}, %b{2 * j + 1}}}, [%qb+{256 * j}];" for j in range(4)]

    def mma(dt, a, b, ct):
        L.append(_mma(_tile("c", 4 * dt), _tile("a", a), f"%b{b}, %b{b + 1}", _tile("c", 4 * ct)))
    mma(0, 0, 0, 0)        # x0: the loop's first accumulator
    mma(2, 0, 2, 2)        # x1: stored
    mma(3, 4, 4, 3)        # y0: stored
    mma(1, 4, 6, 1)        # y1: the loop's second accumulator
    L += [f"  st.global.v4.b32 [%pd+32], {{{_tile('c', 8)}}};", f"  st.global.v4.b32 [%pd+48], {{{_tile('c', 12)}}};",
          "  add.u64 %qa, %qa, 1024;", "  add.u64 %qb, %qb, 1024;", "  mov.u32 %i, 0;", "LOOP:",
          f"  ld.global.v4.b32 {{{_tile('a', 0)}}}, [%qa];", "  ld.global.v2.b32 {%b0, %b1}, [%qb];",
          "  ld.global.v2.b32 {%b2, %b3}, [%qb+256];"]
    mma(0, 0, 0, 0)
    L += ["  add.u32 %s, %c0, %c3;", "  xor.b32 %s, %s, %i;"]      # pure, between the two multiplies
    mma(1, 0, 2, 1)
    L += ["  mul.wide.u32 %t, %i, 128;", "  add.u64 %t, %qe, %t;", "  st.global.b32 [%t], %s;",
          "  add.u64 %qa, %qa, 512;", "  add.u64 %qb, %qb, 512;", "  add.u32 %i, %i, 1;",
          "  setp.lt.u32 %p, %i, %n;", "  @%p bra LOOP;",
          f"  st.global.v4.b32 [%pd], {{{_tile('c', 0)}}};", f"  st.global.v4.b32 [%pd+16], {{{_tile('c', 4)}}};"]
    return "\n".join(L + ["  ret;", "}"]) + "\n"


# -- the expected results, from NVIDIA's mma.sync -------------------------------------------------------

def _words(rng, k):
    return [[rng.getrandbits(32) for _ in range(k)] for _ in range(32)]


def _acc(rng):
    return [[rng.randrange(-5000, 5000) & 0xFFFFFFFF for _ in range(4)] for _ in range(32)]


def _pack(frags, fmt):
    out = bytearray()
    for fr in frags:
        for lane in fr:
            out += struct.pack(fmt, *lane)
    return out


def check_loop(ir: str, kernel: str, seed: int, n: int, mask: int = 1, clear: str = "") -> list:
    rng = random.Random(seed)
    iters = max(n, 1)
    A = [_words(rng, 4) for _ in range(iters)]
    B = [[_words(rng, 2) for _ in range(2)] for _ in range(iters)]
    C = [_acc(rng) for _ in range(2)]
    pc = bytearray()
    for lane in range(32):
        pc += struct.pack("<4I", *C[0][lane]) + struct.pack("<4I", *C[1][lane])
    bufs = {"a": _pack(A, "<4I"), "b": _pack([b for pair in B for b in pair], "<2I"), "c": pc, "d": bytearray(32 * 32)}
    s.run(ir, kernel, bufs, args=[("buffer", "a"), ("buffer", "b"), ("buffer", "c"), ("buffer", "d"), n, mask])
    zero = [[0] * 4 for _ in range(32)]
    bad = []
    for j in range(2):
        d = C[j]
        for i in range(iters):
            cleared = (i & mask) == 0
            if clear == "lane":
                d = [[0] * 4 if ((i + l) & mask) == 0 else d[l] for l in range(32)]
            elif clear and (cleared if (clear == "uniform" or j == 0) else
                            (not cleared) if clear == "opposite" else (i & 2 * mask) == 0):
                d = zero
            d = s.mma_m16n8k32_s8(A[i], B[i][j], d)
        bad += [(j, l) for l in range(32) if list(struct.unpack_from("<4I", bufs["d"], l * 32 + 16 * j)) != d[l]]
    return bad


class Lanes:
    """The accumulators of the kernels whose lanes part, and what NVIDIA's instructions do to them,
    lane by lane: the expected results. `mark` is what a lane stored last where only some go."""

    def __init__(self, seed: int):
        rng = random.Random(seed)
        self.a, self.b = _words(rng, 4), [_words(rng, 2) for _ in range(4)]
        self.c, self.e = [x + y for x, y in zip(_acc(rng), _acc(rng))], _acc(rng)
        self.start = _pack([self.c], "<8I") + _pack([[x + [0] * 4 for x in self.e]], "<8I")
        self.mark = [0] * 32

    def pair(self, k: int) -> None:
        halves = [s.mma_m16n8k32_s8(self.a, self.b[2 * k + t], [c[4 * t:4 * t + 4] for c in self.c]) for t in range(2)]
        self.c = [x + y for x, y in zip(*halves)]

    def change(self, lanes, times=lambda lane: 1, scale: int = 1, mark: bool = True) -> None:
        for lane in lanes:
            for _ in range(times(lane)):
                if mark:
                    self.mark[lane] = self.c[lane][0]
                self.c[lane] = [(x * scale + r + 1) & 0xFFFFFFFF for r, x in enumerate(self.c[lane])]

    def check(self, ir: str, kernel: str, args: list, marks: bool = True, e: bool = False, only=range(32),
              word: int = 0, undefined=()) -> list:
        """Runs the kernel on the same start and compares what it stored: zeros but for the lanes in
        `only`, and nothing of those in `undefined`."""
        bufs = {"a": _pack([self.a], "<4I"), "b": _pack(self.b, "<2I") + struct.pack("<I", word), "c": bytearray(self.start), "d": bytearray(3072)}
        s.run(ir, kernel, bufs, args=[("buffer", k) for k in "abcd"] + args)
        d = bufs["d"]
        bad = [("c", lane) for lane in range(32) if lane not in undefined
               and list(struct.unpack_from("<8I", d, 32 * lane)) != (self.c[lane] if lane in only else [0] * 8)]
        if marks:
            bad += [("mark", lane) for lane in range(32) if struct.unpack_from("<I", d, 1024 + 32 * lane)[0] != self.mark[lane]]
        if e:
            bad += [("e", lane) for lane in range(32) if list(struct.unpack_from("<4I", d, 2048 + 32 * lane)) != self.e[lane]]
        return bad


LOW = range(16)


def check_after(ir: str, kernel: str, seed: int, after: str) -> list:
    """loop_ptx's kernel with one iteration, then what only some lanes do."""
    w = Lanes(seed)
    w.pair(0)
    if after == "change_half":
        for lane in LOW:
            w.c[lane][0] = (w.c[lane][0] + 1) & 0xFFFFFFFF
    elif after == "change_all_half":
        w.change(LOW)
    elif after == "own_loop":
        w.change(range(32), lambda lane: (lane & 3) + 1, 5)
    return w.check(ir, kernel, [1, 1], marks=after == "own_loop", only=LOW if after == "store_half" else range(32))


def check_part(ir: str, kernel: str, seed: int, n: int, loop: bool) -> list:
    w = Lanes(seed)
    if loop:
        for i in range(max(n, 1)):
            w.pair(i & 1)
            w.change(LOW)
        return w.check(ir, kernel, [n])
    if n:
        w.pair(0)
    else:
        w.c = [[0] * 8 for _ in range(32)]
    w.change(LOW if n else range(32))
    w.pair(1)
    return w.check(ir, kernel, [n])


def check_unwritten(ir: str, kernel: str, seed: int, n: int, word: int) -> list:
    w = Lanes(seed)
    if n and word:
        w.pair(0)
    else:
        w.c = [[0] * 8 for _ in range(32)]
    w.mark = [word if lane < 16 else 0 for lane in range(32)]
    w.pair(1)
    return w.check(ir, kernel, [n], word=word, undefined=range(16, 32))


def check_next(ir: str, kernel: str, seed: int, n: int, shape: str) -> list:
    w, x0 = Lanes(seed), 6
    if shape == "again":
        for i in range(n):
            w.e = s.mma_m16n8k32_s8(w.a, w.b[0], w.e)
            w.pair(i & 1)
            w.change(range(32) if i == n - 1 else LOW)
        w.pair(1)
        return w.check(ir, kernel, [n, x0], e=True)
    if shape == "after":
        for i in range(n):
            if i & 1:
                w.c = [[0] * 8 for _ in range(32)]
            else:
                w.pair(0)
            w.change(range(16, 32) if i == n - 1 else range(32))
        w.pair(1)
        return w.check(ir, kernel, [n, x0])
    if shape == "own":
        w.pair(0)
        w.mark = [w.c[lane][0] if lane & 3 == 0 else 0 for lane in range(32)]
        w.c = [w.c[lane] if lane & 3 == 0 else [0] * 8 for lane in range(32)]
        w.pair(1)
        return w.check(ir, kernel, [n, 0])
    x = [x0] * 32
    for i in range(n):
        for lane in range(32):
            while True:
                x[lane] = (x[lane] * 5 + 3) & 0xFFFFFFFF
                clear = x[lane] & 8 == 0
                x[lane] = (x[lane] + 16 * clear) & 0xFFFFFFFF
                w.mark[lane] = x[lane]
                if (x[lane] ^ lane) & 3 == 0:
                    break
            if clear:
                w.c[lane] = [0] * 8
            x[lane] = i + 1
        w.pair(0)
    return w.check(ir, kernel, [n, x0])


def check_nothing(ir: str, kernel: str) -> list:
    """skip_ptx's kernel with nothing to multiply and zeros to store: stores them."""
    bufs = {"a": bytearray(512), "b": bytearray(512), "c": bytearray(b"\x55" * 1024), "d": bytearray(b"\xaa" * 1024)}
    s.run(ir, kernel, bufs, args=[("buffer", k) for k in "abcd"] + [0, 1])
    return [(i // 32) for i in range(0, 1024, 4) if struct.unpack_from("<I", bufs["d"], i)[0]]


def check_loop2(ir: str, seed: int, n: int) -> list:
    rng = random.Random(seed)
    iters = max(n, 1)
    A = [[[_words(rng, 4) for k in range(2)] for m in range(2)] for i in range(iters)]
    B = [[[_words(rng, 2) for k in range(2)] for x in range(4)] for i in range(iters)]
    C = [[_acc(rng) for x in range(4)] for m in range(2)]
    pa = _pack([A[i][m][k] for i in range(iters) for m in range(2) for k in range(2)], "<4I")
    pb = _pack([B[i][x][k] for i in range(iters) for x in range(4) for k in range(2)], "<2I")
    pc = bytearray()
    for lane in range(32):
        for m in range(2):
            for x in range(4):
                pc += struct.pack("<4I", *C[m][x][lane])
    bufs = {"a": pa, "b": pb, "c": pc, "d": bytearray(32 * 128), "e": bytearray(iters * 128)}
    s.run(ir, "loop2", bufs, args=[("buffer", k) for k in "abcde"] + [n, 1 << 20])
    D = {(m, x): C[m][x] for m in range(2) for x in range(4)}
    E = []
    for i in range(iters):
        for m in range(2):
            for x in range(4):
                D[m, x] = s.mma_m16n8k32_s8(A[i][m][0], B[i][x][0], D[m, x])
        E.append([D[1, 2][lane][0] for lane in range(32)])
        for m in range(2):
            for x in range(4):
                D[m, x] = s.mma_m16n8k32_s8(A[i][m][1], B[i][x][1], D[m, x])
    bad = [("d", m, x, l) for l in range(32) for m in range(2) for x in range(4)
           if list(struct.unpack_from("<4I", bufs["d"], l * 128 + (4 * m + x) * 16)) != D[m, x][l]]
    bad += [("e", i, l) for i in range(iters) for l in range(32)
            if struct.unpack_from("<I", bufs["e"], i * 128 + 4 * l)[0] != E[i][l]]
    return bad


def check_loop3(ir: str, seed: int, n: int) -> list:
    rng = random.Random(seed)
    iters = max(n, 1)
    Apre, Bpre = [_words(rng, 4) for _ in range(2)], [_words(rng, 2) for _ in range(4)]
    A, B = [_words(rng, 4) for _ in range(iters)], [[_words(rng, 2) for _ in range(2)] for _ in range(iters)]
    C = [_acc(rng) for _ in range(4)]
    pc = bytearray()
    for lane in range(32):
        for t in range(4):
            pc += struct.pack("<4I", *C[t][lane])
    bufs = {"a": _pack(Apre + A, "<4I"), "b": _pack(Bpre + [b for pair in B for b in pair], "<2I"), "c": pc,
            "d": bytearray(32 * 64), "e": bytearray(iters * 128)}
    s.run(ir, "loop3", bufs, args=[("buffer", k) for k in "abcde"] + [n])
    mma = s.mma_m16n8k32_s8
    T = [mma(Apre[0], Bpre[0], C[0]), mma(Apre[1], Bpre[3], C[1]), mma(Apre[0], Bpre[1], C[2]),
         mma(Apre[1], Bpre[2], C[3])]
    E = []
    for i in range(iters):
        T[0] = mma(A[i], B[i][0], T[0])
        E.append([((T[0][l][0] + T[0][l][3]) ^ i) & 0xFFFFFFFF for l in range(32)])
        T[1] = mma(A[i], B[i][1], T[1])
    bad = [("d", t, l) for l in range(32) for t in range(4)
           if list(struct.unpack_from("<4I", bufs["d"], l * 64 + 16 * t)) != T[t][l]]
    bad += [("e", i, l) for i in range(iters) for l in range(32)
            if struct.unpack_from("<I", bufs["e"], i * 128 + 4 * l)[0] != E[i][l]]
    return bad


# -- what the compiled loop keeps -----------------------------------------------------------------------

def main_loop(asm: str, kernel: str) -> dict:
    """The innermost loop with the kernel's v_wmma (the smallest loop that holds at least half of the
    most any loop holds): its instructions and lane permutes."""
    i = asm.find(kernel + ":")
    lines = asm[i:asm.find(".Lfunc_end", i)].splitlines()
    pos = {m.group(1): n for n, l in enumerate(lines) for m in [re.match(r"^(\.LBB\d+_\d+):", l)] if m}
    loops = []
    for n, l in enumerate(lines):
        m = re.search(r"s_cbranch_\w+\s+(\.LBB\d+_\d+)|s_branch\s+(\.LBB\d+_\d+)", l)
        target = m and (m.group(1) or m.group(2))
        if target in pos and pos[target] < n:
            body = [x for x in lines[pos[target]:n + 1] if x.startswith("\t") and not x.strip().startswith((".", ";"))]
            wmma = sum("v_wmma" in x for x in body)
            if wmma:
                loops.append({"instructions": len(body), "wmma": wmma,
                              "bpermute": sum("ds_bpermute" in x for x in body),
                              "scratch": sum("scratch_" in x for x in body)})
    if not loops:
        return {}
    most = max(x["wmma"] for x in loops)
    return min((x for x in loops if 2 * x["wmma"] >= most), key=lambda x: x["instructions"])


def permutes_in_block_of(ir: str, kernel: str, marker: str) -> int:
    """Lane permutes in the block of the kernel's optimized IR whose code contains `marker`."""
    body = ir[ir.index(f"@{kernel}("):]
    body = body[:body.index("\n}\n")]
    blocks = re.split(r"\n(?=[\w.$-]+:)", body)
    return sum(b.count("llvm.amdgcn.ds.bpermute") for b in blocks if marker in b)


#: kernel: (PTX, the runs as (check, arguments), what its main loop keeps at most: v_wmma and lane
#: permutes: 4 for A, 4 for two of B, and 8 each way where two accumulators are not carried)
def cases():
    return {
        "loop": (loop_ptx(), [(check_loop, ("loop", s0, n)) for s0, n in ((1, 1), (2, 2), (3, 3))], (2, 8)),
        "loop2": (loop2_ptx(), [(check_loop2, (s0, n)) for s0, n in ((1, 1), (2, 2))], (18, 92)),
        "loop3": (loop3_ptx(), [(check_loop3, (s0, n)) for s0, n in ((1, 1), (2, 2), (3, 3))], (2, 16)),
        "loop4": (loop_ptx("loop4", "uniform"), [(check_loop, ("loop4", s0, n, m, "uniform"))
                                                 for s0, n, m in ((2, 3, 1), (3, 4, 2))], (2, 8)),
        "loop5": (loop_ptx("loop5", "opposite"), [(check_loop, ("loop5", s0, n, m, "opposite"))
                                                  for s0, n, m in ((2, 3, 1), (3, 4, 2))], (2, 24)),
        "loop6": (loop_ptx("loop6", "other"), [(check_loop, ("loop6", s0, n, m, "other"))
                                               for s0, n, m in ((2, 3, 1), (3, 4, 1))], (2, 24)),
        "loop7": (loop_ptx("loop7", "lane"), [(check_loop, ("loop7", s0, n, m, "lane"))
                                              for s0, n, m in ((2, 3, 1), (3, 4, 3))], (2, 24)),
        "loop8": (loop_ptx("loop8", after="store_half"), [(check_after, ("loop8", s0, "store_half")) for s0 in (1, 2)], (2, 8)),
        "loop9": (loop_ptx("loop9", after="change_half"), [(check_after, ("loop9", s0, "change_half")) for s0 in (1, 2)], (2, 8)),
        "loop10": (loop_ptx("loop10", after="change_all_half"), [(check_after, ("loop10", s0, "change_all_half")) for s0 in (1, 2)], (2, 8)),
        "loop11": (skip_ptx("loop11", zero=False), [(check_loop, ("loop11", s0, n)) for s0, n in ((1, 1), (3, 3))],
                   (2, 8)),
        "loop12": (skip_ptx("loop12", zero=True), [(check_loop, ("loop12", s0, n)) for s0, n in ((1, 1), (3, 3))]
                   + [(check_nothing, ("loop12",))], (2, 8)),
        "part13": (part_ptx("part13", loop=False), [(check_part, ("part13", s0, n, False)) for s0, n in ((1, 1), (2, 0))],
                   None),
        "part14": (part_ptx("part14", loop=True), [(check_part, ("part14", s0, n, True)) for s0, n in ((1, 1), (2, 4))],
                   (2, 24)),
        "part20": (unwritten_ptx("part20"), [(check_unwritten, ("part20", s0, n, word))
                                             for s0, n, word in ((1, 1, 1), (2, 1, 0), (3, 0, 1))], None),
        **{name: (next_ptx(name, shape), [(check_next, (name, s0, n, shape)) for s0, n in ((1, 1), (2, 3), (3, 5))], None)
           for name, shape in (("next16", "again"), ("next17", "after"), ("next18", "own"), ("next19", "clear"))},
        "loop15": (loop_ptx("loop15", after="own_loop"), [(check_after, ("loop15", s0, "own_loop")) for s0 in (1, 2)], (2, 8)),
    }


def run(zoc: str, keep: Path | None = None, log=print) -> bool:
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        work = keep or Path(tmp)
        for kernel, (ptx, runs, most) in cases().items():
            d = work / kernel
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{kernel}.ptx").write_text(ptx)
            p = subprocess.run([zoc, "--arch=gfx1201", f"--output-dir={d}", str(d / f"{kernel}.ptx")],
                               capture_output=True, text=True, env={**os.environ, "ZLUDA_WMMA": "1"})
            if p.returncode or not (d / f"{kernel}.opt.ll").is_file():
                log(f"{kernel}: zoc failed: {(p.stderr or p.stdout).strip()[-300:]}")
                ok = False
                continue
            ir, asm = (d / f"{kernel}.opt.ll").read_text(), (d / f"{kernel}.asm").read_text()
            loop = main_loop(asm, kernel)
            if kernel in ("loop8", "loop9", "loop10", "part13", "part14", "loop15"):
                # what only some lanes run must not hold a lane permute: it reads 0 from the others
                marker = "store <4 x i32>" if kernel == "loop8" else "store i32"
                n = permutes_in_block_of(ir, kernel, marker)
                log(f"{kernel}: {n} lane permutes in the block only some lanes run")
                ok &= n == 0
            for check, a in runs:
                try:
                    bad = check(ir, *a)
                except s.IRError as e:
                    bad = [str(e)]
                log(f"{kernel} {a}: {'right' if not bad else f'WRONG {len(bad)}: {bad[:4]}'}")
                ok &= not bad
            shape = f"main loop {loop.get('instructions')} instructions, {loop.get('wmma')} v_wmma, " \
                    f"{loop.get('bpermute')} lane permutes"
            if most and (not loop or loop["wmma"] > most[0] or loop["bpermute"] > most[1]):
                log(f"{kernel}: {shape}; expected at most {most[0]} v_wmma and {most[1]} permutes")
                ok = False
            else:
                log(f"{kernel}: {shape}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep", type=Path, help="keep each kernel's PTX, IR and code here")
    a = ap.parse_args()
    zoc = os.environ.get("ZOC")
    if not zoc:
        print("set ZOC to the patched ZLUDA's zoc")
        return 2
    return 0 if run(zoc, a.keep) else 1


if __name__ == "__main__":
    sys.exit(main())
