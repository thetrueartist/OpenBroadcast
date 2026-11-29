"""Shrink the generated PTX without changing what it computes.

The lifter models SASS's untyped register file by giving every SASS register one `.b32` PTX
register and reading it through a typed temporary. That is what makes the translation
straightforward and checkable, and it costs about four PTX lines per SASS instruction, mostly
`mov` bitcasts between a temporary and the register it belongs to:

    add.f16x2 %t6, %r2, %r5;
    mov.b32 %r0, %t6;            // %t6 is used nowhere else

This pass removes that redundancy. It is deliberately small, and every rule is a local rewrite
whose safety argument fits in a sentence, because the whole value of this project rests on the
translation being right and a clever optimiser here would put that at risk for no gain: the PTX
is handed to ptxas or ZLUDA, which will coalesce virtual-register copies on their own. What
shrinking buys is translation time, module size and legible output, not faster kernels.

Two rules:

  forward    An instruction writing a temporary, immediately followed by a move of that
             temporary into a register, with no other mention of the temporary anywhere: the
             instruction writes the register directly. Safe because PTX reads every source
             before writing the destination, so even `mul %r0, %r0, %r2` is well defined.

  drop-dead  A pure instruction whose destination temporary is never read: removed. Restricted
             to a whitelist of side-effect-free opcodes, so a load, store, atomic, barrier or
             anything else that does more than compute a value is never touched.

Both run to a fixpoint, since forwarding can expose new dead code.

    python compat/sasslift/peephole.py --measure    # size and timing over the whole corpus
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

#: Opcodes with no effect beyond writing their destination. A `mov` of a special register
#: belongs here too: reading %clock64 twice gives different values, but dropping a read nobody
#: uses cannot change what the kernel computes.
PURE = {
    "mov", "add", "sub", "mul", "mad", "fma", "div", "rem", "abs", "neg", "min", "max",
    "and", "or", "xor", "not", "cnot", "shl", "shr", "shf", "cvt", "cvta", "selp", "set",
    "setp", "slct", "rcp", "sqrt", "rsqrt", "sin", "cos", "lg2", "ex2", "tanh", "copysign",
    "popc", "clz", "bfind", "brev", "bfe", "bfi", "prmt", "lop3", "testp", "fns", "dp4a",
    "dp2a", "vabsdiff", "sad", "mul24", "mad24",
}

#: A generated temporary. The lifter names them %t<n> (32-bit), %rd<n> (64-bit) and %q<n>
#: (predicate); a SASS register maps to %r<n>, %ur<n> or %p<n>, and a parameter chunk to %pr<n>.
#: Only temporaries may be rewritten or removed: the others are the kernel's own state and a
#: later instruction may read one even when nothing in between does.
TEMP = re.compile(r"^%(?:t|rd|q)\d+$")

_TOKEN = re.compile(r"%[A-Za-z_]\w*")
_INSTR = re.compile(r"^\s*(@!?%?\S+\s+)?([a-z][\w.]*)\s*(.*?);\s*$")


def _tokens(line: str) -> list[str]:
    return _TOKEN.findall(line)


def _parse(line: str) -> tuple[str, str, list[str]] | None:
    """(guard, opcode-stem, operands) for a real instruction, else None."""
    m = _INSTR.match(line)
    if not m:
        return None
    return (m.group(1) or "").strip(), m.group(2).split(".")[0], _split(m.group(3))


def _split(operands: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in operands:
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


def optimise(ptx: str) -> tuple[str, dict[str, int]]:
    """Apply the peephole rules to a whole module. Returns (ptx, counts of each rewrite)."""
    lines = ptx.split("\n")
    stats = {"forwarded": 0, "dead_removed": 0, "passes": 0}
    while True:
        stats["passes"] += 1
        before = (stats["forwarded"], stats["dead_removed"])
        lines = _forward(lines, stats)
        lines = _drop_dead(lines, stats)
        if (stats["forwarded"], stats["dead_removed"]) == before:
            break
    return "\n".join(lines), stats


def _uses(lines: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for line in lines:
        for tok in _tokens(line):
            counts[tok] = counts.get(tok, 0) + 1
    return counts


def _forward(lines: list[str], stats: dict[str, int]) -> list[str]:
    """Rule `forward`: write the register directly instead of a temporary plus a move."""
    counts = _uses(lines)
    out: list[str] = []
    i = 0
    while i < len(lines):
        cur, nxt = lines[i], lines[i + 1] if i + 1 < len(lines) else ""
        a, b = _parse(cur), _parse(nxt)
        if not (a and b and b[1] == "mov" and len(b[2]) == 2):
            out.append(cur)
            i += 1
            continue
        guard_a, _, ops_a = a
        guard_b, _, ops_b = b
        dst_reg, src_tmp = ops_b
        # The move must copy the temporary this instruction wrote, and that temporary must
        # appear exactly twice in the module: written here, read there.
        if (not ops_a or ops_a[0] != src_tmp or not TEMP.match(src_tmp)
                or counts.get(src_tmp) != 2 or TEMP.match(dst_reg)
                or not dst_reg.startswith("%") or _tokens(dst_reg) != [dst_reg]):
            out.append(cur)
            i += 1
            continue
        # A guard on either line must be a guard on both, or the rewrite would change when the
        # register is written.
        if guard_a != guard_b:
            out.append(cur)
            i += 1
            continue
        # The widths must match: `mov.b32` of a 32-bit temporary into a 32-bit register. A move
        # that re-widths, or that packs a pair, has a brace or a different suffix and is
        # excluded by the single-token check on the destination plus this one on the source.
        if src_tmp.startswith("%rd") != dst_reg.startswith("%rd"):
            out.append(cur)
            i += 1
            continue
        out.append(cur.replace(src_tmp, dst_reg, 1))
        stats["forwarded"] += 1
        i += 2                      # the move is gone
    return out


def _drop_dead(lines: list[str], stats: dict[str, int]) -> list[str]:
    """Rule `drop-dead`: remove a pure instruction whose destination temporary is never read."""
    counts = _uses(lines)
    out: list[str] = []
    for line in lines:
        parsed = _parse(line)
        if parsed is None:
            out.append(line)
            continue
        _, stem, ops = parsed
        if stem not in PURE or not ops:
            out.append(line)
            continue
        dst = ops[0]
        # Written once and read never. A braced destination writes several registers, so it is
        # left alone; so is anything that is not a generated temporary.
        if TEMP.match(dst) and counts.get(dst) == 1:
            stats["dead_removed"] += 1
            continue
        out.append(line)
    return out


# -- measurement ----------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measure", action="store_true",
                    help="lift the whole corpus and report size and timing, before and after")
    ap.add_argument("--zoc", default="", help="also measure ZLUDA compile time with this zoc")
    ap.add_argument("--arch", default="gfx1201")
    a = ap.parse_args()
    if not a.measure:
        ap.print_help()
        return 0

    import subprocess
    import time

    import lift
    import sassir
    import testkernels
    import validate
    from toolchain import Toolchain, kernel_params, shared_size
    tc = Toolchain(fetch_missing=False)

    rows = []
    for spec in testkernels.SPECS:
        ptx, sass, cubin = validate._build(tc, spec, "sm_86", contract=False)
        kern = next((k for k in sassir.parse_sass(sass) if k.name == spec.name), None)
        if kern is None:
            continue
        t0 = time.perf_counter()
        res = lift.lift_kernel(kern, kernel_params(cubin).get(spec.name), "sm_86",
                               shared_size(cubin, spec.name))
        lift_ms = 1000 * (time.perf_counter() - t0)
        if not res.ok:
            continue
        t0 = time.perf_counter()
        small, stats = optimise(res.ptx)
        opt_ms = 1000 * (time.perf_counter() - t0)
        row = {
            "kernel": spec.name, "sass": len(kern.instrs),
            "before_lines": len(res.ptx.splitlines()), "after_lines": len(small.splitlines()),
            "before_bytes": len(res.ptx), "after_bytes": len(small),
            "lift_ms": lift_ms, "opt_ms": opt_ms, **stats,
        }
        if a.zoc:
            for key, text in (("zoc_before_ms", res.ptx), ("zoc_after_ms", small)):
                path = Path(f"/tmp/ph_{spec.name}.ptx")
                path.write_text(text)
                t0 = time.perf_counter()
                r = subprocess.run([a.zoc, "--arch", a.arch, str(path)],
                                   capture_output=True, text=True)
                row[key] = 1000 * (time.perf_counter() - t0)
                row[key.replace("_ms", "_ok")] = r.returncode == 0
                path.unlink(missing_ok=True)
        rows.append(row)

    hdr = f"{'kernel':<20}{'SASS':>5}{'lines':>12}{'bytes':>14}{'fwd':>5}{'dead':>6}"
    print(hdr)
    print("-" * len(hdr))
    tb = ta = bb = ba = 0
    for r in rows:
        tb += r["before_lines"]
        ta += r["after_lines"]
        bb += r["before_bytes"]
        ba += r["after_bytes"]
        print(f"{r['kernel']:<20}{r['sass']:>5}"
              f"{r['before_lines']:>6}->{r['after_lines']:<5}"
              f"{r['before_bytes']:>7}->{r['after_bytes']:<6}"
              f"{r['forwarded']:>5}{r['dead_removed']:>6}")
    print("-" * len(hdr))
    print(f"{'TOTAL':<20}{'':>5}{tb:>6}->{ta:<5}{bb:>7}->{ba:<6}")
    print(f"\nlines: {100 * (1 - ta / tb):.1f}% smaller   bytes: {100 * (1 - ba / bb):.1f}% smaller")
    print(f"lift: {sum(r['lift_ms'] for r in rows):.0f} ms total, "
          f"peephole: {sum(r['opt_ms'] for r in rows):.0f} ms total")
    if a.zoc:
        okb = all(r.get("zoc_before_ok") for r in rows)
        oka = all(r.get("zoc_after_ok") for r in rows)
        print(f"zoc compile: {sum(r['zoc_before_ms'] for r in rows):.0f} ms -> "
              f"{sum(r['zoc_after_ms'] for r in rows):.0f} ms "
              f"(all compiled before: {okb}, after: {oka})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
