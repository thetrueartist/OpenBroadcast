"""A shareable summary of ZLUDA's trace (the hardware test's "record CUDA calls").

ZLUDA's tracer writes a log of every CUDA call and its result, and the GPU modules the program
loads. The modules are NVIDIA's code: they are classified from their first bytes and counted, never
read further or shared. The text logs are read line by line (they can be large) into call counts,
the lines that report an error, and the last lines before the process stopped. The log format
differs between ZLUDA versions, so none is assumed.
"""
from __future__ import annotations

import re
from collections import Counter, deque
from pathlib import Path

CALL = re.compile(r"\b(cu[A-Z][A-Za-z0-9_]+|cublas\w+|cudnn\w+|nvrtc\w+|nvml\w+)\b")
ERROR = re.compile(r"(?i)\b(error|unimplemented|unsupported|not supported|panic|failed|CUDA_ERROR_\w+)\b")


def _kind(f: Path, head: bytes) -> str:
    """"elf", "ptx", "binary" or "text"."""
    if head[:4] == b"\x7fELF" or f.suffix.lower() in (".elf", ".cubin", ".fatbin"):
        return "elf"
    if f.suffix.lower() == ".ptx" or (b".version" in head and b".target" in head):
        return "ptx"
    if f.suffix.lower() in (".bin", ".dll", ".so") or b"\x00" in head[:64]:
        return "binary"
    return "text"


def summarize(folder: Path, tail: int = 80, max_errors: int = 300) -> str:
    folder = Path(folder)
    if not folder.is_dir():
        return f"no ZLUDA trace in {folder}\n"
    calls: Counter = Counter()
    kinds: Counter = Counter()
    errors: list[str] = []
    tails: dict[str, list[str]] = {}
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        try:
            with open(f, "rb") as fh:
                head = fh.read(512)
        except OSError:
            continue
        kind = _kind(f, head)
        if kind != "text":
            kinds[{"elf": "GPU module (machine code)", "ptx": "GPU module (PTX)", "binary": "other binary"}[kind]] += 1
            continue
        kinds["log"] += 1
        last: deque = deque(maxlen=tail)
        with open(f, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                ln = ln.rstrip()[:400]
                calls.update(m.group(1) for m in CALL.finditer(ln))
                if ERROR.search(ln) and len(errors) < max_errors:
                    errors.append(f"{f.name}: {ln}")
                last.append(ln)
        tails[str(f.relative_to(folder))] = list(last)
    out = ["# ZLUDA trace summary", "",
           "Files: " + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())) + " (modules are counted, not included)",
           "", "## Calls (most frequent)", ""]
    out += [f"{n:>9} {c}" for c, n in calls.most_common(80)]
    out += ["", f"## Lines that report an error ({len(errors)}{'+' if len(errors) >= max_errors else ''})", ""]
    out += errors
    for name, lines in tails.items():
        out += ["", f"## Last lines of {name}", ""] + lines
    return "\n".join(out) + "\n"
