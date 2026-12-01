"""Which CUDA driver functions NVIDIA's runtimes call that a ZLUDA checkout does not implement.

    python compat/mockcuda/api_census.py --zluda <ZLUDA checkout> <run dir> [<run dir> ...]

The mock driver logs the first call of each function it implements ("called" lines in
mockcuda.log). cuGetProcAddress lookups are not enough: TensorRT and NVIDIA's runtimes look up far
more functions than they use. Each called function is checked against the `implemented` lists in
ZLUDA's zluda/src/lib.rs. A few of the mock's asynchronous functions call their synchronous
versions internally (cuMemcpyAsync calls cuMemcpy), so a synchronous function can appear here
without the runtime calling it directly.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path


def implemented(zluda: Path) -> set[str]:
    src = (zluda / "zluda" / "src" / "lib.rs").read_text()
    names: set[str] = set()
    for block in re.findall(r"(?:implemented|implemented_in_function|implemented_windows)\s*<=\s*\[(.*?)\]",
                            src, re.S):
        names |= set(re.findall(r"\b(cu\w+)\b", block))
    return names


def called(run: Path) -> set[str]:
    log = run / "mockcuda.log" if (run / "mockcuda.log").exists() else run / "run" / "mockcuda.log"
    out = set()
    for line in log.read_text(errors="replace").splitlines():
        f = line.split("\t")
        if len(f) >= 4 and f[2] == "called":
            out.add(f[3])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zluda", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    impl = implemented(Path(a.zluda))
    by_fn: dict[str, list[str]] = collections.defaultdict(list)
    for r in a.runs:
        for fn in called(Path(r)):
            by_fn[fn].append(Path(r).name if Path(r).name != "run" else Path(r).parent.name)
    missing = {fn: sorted(runs) for fn, runs in sorted(by_fn.items()) if fn not in impl}
    print(f"{len(by_fn)} driver functions called; {len(missing)} not implemented by this ZLUDA")
    for fn, runs in missing.items():
        print(f"  {fn:40s} {', '.join(runs)}")
    if a.json:
        Path(a.json).write_text(json.dumps({"called": sorted(by_fn), "missing": missing}, indent=1))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
