"""Reduce a PTX module that makes ZLUDA's compiler fail to a minimal reproducer.

    python ptx_reduce.py --zoc <zoc> --error MismatchedType module.ptx --out reduced.ptx

1. splits the module into one file per kernel (module-level declarations kept) and keeps the first
   kernel that still fails with the same error;
2. removes instruction lines from that kernel in shrinking chunks (ddmin-style) while the error
   persists. Declarations, labels and braces are kept so the text stays parseable.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path


def fails(zoc: str, text: str, error: str, arch: str) -> bool:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "m.ptx"
        f.write_text(text)
        try:
            r = subprocess.run([zoc, f"--arch={arch}", f"--output-dir={d}", str(f)], capture_output=True,
                               text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return False
        return error in (r.stdout + r.stderr)


def split_kernels(text: str) -> tuple[str, list[str]]:
    """Header (version/target/module declarations) and each .entry with its body."""
    lines = text.splitlines(keepends=True)
    header, kernels, cur, depth, in_entry = [], [], [], 0, False
    for line in lines:
        if not in_entry and re.match(r"\s*(\.visible\s+|\.weak\s+)?\.entry\b", line):
            in_entry, cur, depth = True, [line], 0
            continue
        if in_entry:
            cur.append(line)
            depth += line.count("{") - line.count("}")
            if depth == 0 and "}" in line:
                kernels.append("".join(cur))
                in_entry = False
            continue
        header.append(line)
    return "".join(header), kernels


def removable(line: str) -> bool:
    s = line.strip()
    if not s or s.startswith(("//", ".reg", ".shared", ".local", ".param", "{", "}", ".maxntid", ".reqntid",
                              ".minnctapersm", ".maxnreg", ".pragma")) or s.endswith(":") or s in ("ret;", "exit;"):
        return False
    return s.endswith(";")


def reduce_kernel(zoc, header, kernel, error, arch, log):
    lines = kernel.splitlines(keepends=True)
    cand = [i for i, l in enumerate(lines) if removable(l)]
    n = 2
    while len(cand) >= 1:
        chunk = max(1, len(cand) // n)
        progressed = False
        for start in range(0, len(cand), chunk):
            drop = set(cand[start:start + chunk])
            trial = "".join(l for i, l in enumerate(lines) if i not in drop)
            if fails(zoc, header + trial, error, arch):
                lines = [l for i, l in enumerate(lines) if i not in drop]
                cand = [i for i, l in enumerate(lines) if removable(l)]
                log(f"  {len(cand)} instructions left")
                progressed = True
                break
        if not progressed:
            if chunk == 1:
                break
            n = min(len(cand), n * 2)
    return "".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ptx")
    ap.add_argument("--zoc", required=True)
    ap.add_argument("--error", required=True)
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    text = Path(a.ptx).read_text(encoding="utf-8", errors="replace")
    if not fails(a.zoc, text, a.error, a.arch):
        print("module does not reproduce the error")
        return 1
    header, kernels = split_kernels(text)
    print(f"{len(kernels)} kernels")
    target = next((k for k in kernels if fails(a.zoc, header + k, a.error, a.arch)), None)
    if target is None:
        print("no single kernel reproduces it; keeping the whole module")
        Path(a.out).write_text(text)
        return 0
    reduced = reduce_kernel(a.zoc, header, target, a.error, a.arch, print)
    Path(a.out).write_text(header + reduced)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
