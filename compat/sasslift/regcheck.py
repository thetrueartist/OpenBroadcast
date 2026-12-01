"""Static check of lifted PTX: SASS registers read before they are written.

The lifter names each SASS register %rN. A kernel ptxas compiled never reads a register it has
not written, so a lifted kernel that does has lost a write: an instruction that writes a register
pair lifted as writing one register (`CS2R Rn, SRZ` zeroes Rn and Rn+1; it was lifted as
zeroing Rn only, and 84 of the 305 kernels NVIDIA's runtimes use read the stale Rn+1). Such a read
is `undef` to the AMD compiler, and the interpreter, which starts every register at zero, does not
show it (SASSLIFT_POISON=1 makes it).

The check is a forward "definitely written" dataflow over the PTX: at each instruction, the
registers written on every path from the entry. A predicated write is not definite. It reports
each %rN read where it is not definitely written.

    python compat/sasslift/regcheck.py lifted.ptx
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

_SASS_REG = re.compile(r"%r(\d+)\b")
_LABEL = re.compile(r"^\s*([$\w]+):\s*$")
_ENTRY = re.compile(r"^\s*(?:\.(?:visible|weak|extern)\s+)*\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([$\w]+)")


def _split_kernels(ptx: str) -> list[tuple[str, list[str]]]:
    """(name, body lines) for each .entry/.func in a PTX module."""
    out, name, body, depth, opened = [], None, [], 0, False
    for line in ptx.splitlines():
        if name is None:
            m = _ENTRY.match(line)
            if not m:
                continue
            name, body, depth, opened = m.group(1), [], 0, False
        code = line.split("//", 1)[0]
        depth += code.count("{") - code.count("}")
        opened = opened or "{" in code
        body.append(line)
        if opened and depth <= 0:
            out.append((name, body[1:]))
            name = None
    return out


_SASS_COMMENT = re.compile(r"^\s*//\s*(@!?\w+\s+)?([A-Z][\w.]*)\s+(.*)$")


def _merges_into_destination(sass: str) -> bool:
    """A SASS instruction that reads its own destination register, keeping part of it
    (`PRMT R12, R2, 0x7610, R12` replaces the low half): ptxas may leave the kept part
    uninitialised when nothing reads it, so the read is the SASS's, not the lifter's."""
    m = _SASS_COMMENT.match(sass)
    if not m:
        return False
    regs = re.findall(r"\bR(\d+)\b", m.group(3))
    return len(regs) >= 2 and regs[0] in regs[1:]


def _instructions(lines: list[str]) -> list[tuple[str, str]]:
    """(kind, text) per line: ("label", name) or ("insn", statement). Statements lifted from a
    SASS instruction that merges into its own destination are marked ("merge", statement)."""
    items = []
    merge = False
    for line in lines:
        if _SASS_COMMENT.match(line):
            merge = _merges_into_destination(line)
            continue
        code = line.split("//", 1)[0].strip()
        if not code or code.startswith("."):
            continue
        m = _LABEL.match(code)
        if m:
            items.append(("label", m.group(1)))
            continue
        for stmt in code.split(";"):
            stmt = stmt.strip()
            if stmt and stmt not in ("{", "}"):
                items.append(("merge" if merge else "insn", stmt))
    return items


#: instructions with no register destination: stores, branches, barriers, and setp (which
#: writes predicates only)
_NO_DEST = ("st.", "bra", "ret", "exit", "bar", "membar", "fence", "red.", "trap", "call",
            "prefetch", "setp", "cp.async", "wmma.store", "stmatrix", "nanosleep", "discard")


def _defs_uses(stmt: str) -> tuple[set[int], set[int], bool]:
    """SASS registers an instruction writes and reads, and whether the write is predicated.
    Every other instruction writes its first operand (a register or a {vector} of them)."""
    guarded = stmt.startswith("@")
    body = stmt.split(None, 1)[1] if guarded and " " in stmt else stmt
    parts = body.split(None, 1)
    op, args = parts[0], (parts[1] if len(parts) > 1 else "")
    if op.startswith(_NO_DEST) or not args:
        return set(), {int(n) for n in _SASS_REG.findall(args)}, guarded
    if args.startswith("{"):
        dest, rest = args[1:].split("}", 1)
    else:
        dest, _, rest = args.partition(",")
    return ({int(n) for n in _SASS_REG.findall(dest)}, {int(n) for n in _SASS_REG.findall(rest)},
            guarded)


_PRED = re.compile(r"%[pq]\d+")


def _guard(stmt: str, alias: dict) -> tuple | None:
    """The guard of a statement as (base predicate, negated), following predicate copies."""
    if not stmt.startswith("@"):
        return None
    g = stmt[1:].split(None, 1)[0]
    neg = g.startswith("!")
    name = g.lstrip("!")
    base, flip = alias.get(name, (name, False))
    return base, neg != flip


def _pred_effects(stmt: str, alias: dict) -> tuple[set[str], dict]:
    """Predicates a statement writes, and the alias it makes (mov.pred/not.pred of another)."""
    body = stmt.split(None, 1)[1] if stmt.startswith("@") and " " in stmt else stmt
    parts = body.split(None, 1)
    op, args = parts[0], (parts[1] if len(parts) > 1 else "")
    written: set[str] = set()
    new_alias: dict = {}
    if op.startswith(("setp", "set.", "and.pred", "or.pred", "xor.pred", "not.pred", "mov.pred",
                      "shfl", "vote", "match", "elect")):
        dest = args.split(",", 1)[0]
        written = set(_PRED.findall(dest))
        if op.startswith(("mov.pred", "not.pred")) and not stmt.startswith("@"):
            srcs = _PRED.findall(args.split(",", 1)[1] if "," in args else "")
            if len(written) == 1 and len(srcs) == 1:
                base, flip = alias.get(srcs[0], (srcs[0], False))
                new_alias[next(iter(written))] = (base, flip != op.startswith("not.pred"))
    return written, new_alias


def unassigned_reads(ptx: str) -> list[tuple[str, int, str]]:
    """(kernel, register number, statement) for each read of a SASS register that is not
    written on every path to it. A write under a predicate counts for reads under the same
    predicate (and writes under both P and !P count for all), until the predicate is
    rewritten; copies of a predicate (mov.pred / not.pred) are followed."""
    findings = []
    for name, lines in _split_kernels(ptx):
        items = _instructions(lines)
        labels = {v: i for i, (k, v) in enumerate(items) if k == "label"}
        n = len(items)
        succ: list[list[int]] = []
        for i, (kind, text) in enumerate(items):
            out = []
            if kind in ("insn", "merge"):
                guarded = text.startswith("@")
                body = text.split(None, 1)[1] if guarded and " " in text else text
                op = body.split(None, 1)[0]
                if op.startswith("bra"):
                    tgt = body.split(None, 1)[1].strip() if " " in body else ""
                    if tgt in labels:
                        out.append(labels[tgt])
                    if guarded and i + 1 < n:
                        out.append(i + 1)
                elif op.startswith(("ret", "exit")):
                    if guarded and i + 1 < n:
                        out.append(i + 1)
                elif i + 1 < n:
                    out.append(i + 1)
            elif i + 1 < n:
                out.append(i + 1)
            succ.append(out)
        # state: (registers written on every path, {register: guards it was written under},
        # predicate aliases)
        state: list = [None] * n
        if n:
            state[0] = (frozenset(), {}, {})
        work = [0] if n else []
        visits = 0
        while work and visits < 200000:
            visits += 1
            i = work.pop()
            full, part, alias = set(state[i][0]), dict(state[i][1]), dict(state[i][2])
            kind, text = items[i]
            if kind in ("insn", "merge"):
                defs, _uses, guarded = _defs_uses(text)
                g = _guard(text, alias)
                if g is None:
                    full |= defs
                else:
                    for r in defs:
                        gs = set(part.get(r, frozenset())) | {g}
                        if (g[0], not g[1]) in gs:
                            full.add(r)
                        part[r] = frozenset(gs)
                written, made = _pred_effects(text, alias)
                if written:
                    for pn in written:
                        alias.pop(pn, None)
                    bases = {alias.get(pn, (pn, False))[0] for pn in written} | written
                    alias = {k: v for k, v in alias.items() if v[0] not in written}
                    part = {r: frozenset(x for x in gs if x[0] not in bases) for r, gs in part.items()}
                    alias.update(made)
            nxt = (frozenset(full), {r: gs for r, gs in part.items() if gs}, alias)
            # a guarded branch tells each successor which way its predicate went: past
            # `@!%p0 bra L`, !%p0 holds at L, so writes under @!%p0 were made
            branch_g = None
            if kind in ("insn", "merge") and text.startswith("@"):
                body = text.split(None, 1)[1] if " " in text else ""
                if body.startswith("bra"):
                    branch_g = _guard(text, alias)
            for j in succ[i]:
                if branch_g is not None and len(set(succ[i])) == 2:
                    # the taken edge leads to the label, the other falls through
                    holds = branch_g if j != i + 1 else (branch_g[0], not branch_g[1])
                    extra = {r for r, gs in nxt[1].items() if holds in gs}
                    nxt_j = (nxt[0] | extra, nxt[1], nxt[2])
                else:
                    nxt_j = nxt
                old = state[j]
                if old is None:
                    state[j] = nxt_j
                    work.append(j)
                    continue
                mfull = old[0] & nxt_j[0]
                mpart = {r: old[1].get(r, frozenset()) & nxt_j[1].get(r, frozenset())
                         for r in set(old[1]) | set(nxt_j[1])}
                # a register fully written on one side keeps the other side's guards
                for r in set(old[0]) - mfull:
                    mpart[r] = nxt_j[1].get(r, frozenset()) if r not in nxt_j[0] else mpart.get(r, frozenset())
                for r in set(nxt_j[0]) - mfull:
                    mpart[r] = old[1].get(r, frozenset()) if r not in old[0] else mpart.get(r, frozenset())
                mpart = {r: gs for r, gs in mpart.items() if gs}
                malias = {k: v for k, v in old[2].items() if nxt_j[2].get(k) == v}
                merged = (mfull, mpart, malias)
                if merged != old:
                    state[j] = merged
                    work.append(j)
        seen = set()
        for i in range(n):
            if state[i] is None or items[i][0] != "insn":
                continue
            full, part, alias = state[i]
            text = items[i][1]
            _defs, uses, _g = _defs_uses(text)
            g = _guard(text, alias)
            for r in sorted(uses - full):
                if g is not None and g in part.get(r, frozenset()):
                    continue
                if (r, text) not in seen:
                    seen.add((r, text))
                    findings.append((name, r, text))
    return findings


def main() -> int:
    bad = 0
    for path in sys.argv[1:]:
        for kernel, reg, stmt in unassigned_reads(Path(path).read_text()):
            print(f"{path}: {kernel}: %r{reg} read before it is written: {stmt}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
