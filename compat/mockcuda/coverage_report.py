"""What one mock-driver run needs from the translator and from ZLUDA, kernel by kernel.

    python compat/mockcuda/coverage_report.py --run <run_mock*.py --out dir> [--zoc <zoc>] [--json out.json]

Reads the driver log and the module images NVIDIA's runtime handed the mock driver (both stay in
the run directory, outside the repository). For every module it records how ZLUDA would get code
for it:

  ptx         the image carries PTX; ZLUDA compiles that (checked with --zoc), after
              ptx_rewrite.py has rewritten the forms ZLUDA cannot parse (wmma, red), as the
              patched ZLUDA does at load time
  sass        SASS only; the kernels the run actually resolved are lifted with the translator
              (only those: TensorRT loads libraries of hundreds of kernels and uses a few)
  unused      SASS only, and no kernel of it was resolved in this run

The report contains module kinds, kernel names, statuses and refusal reasons. It never contains
code, translated or otherwise.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fatbin_census as fb  # noqa: E402
try:
    import sasslift  # noqa: E402,F401
except ImportError:      # research tool: needs the translator's package (private repository)
    sys.exit("needs NvidiaTranslator's Python package at the pinned commit (translator/PIN.json): "
             "pip install it from the private repository")
from sasslift import ptx_rewrite  # noqa: E402
from sasslift import translate_module as tm  # noqa: E402


def resolved_kernels(log: Path) -> tuple[dict[int, set[str]], collections.Counter]:
    """{module id: kernel names resolved from it}, and launch counts per (module, kernel)."""
    resolved: dict[int, set[str]] = collections.defaultdict(set)
    launches: collections.Counter = collections.Counter()
    for line in log.read_text(errors="replace").splitlines():
        f = line.split("\t")
        if len(f) < 5:
            continue
        if f[2] in ("cuModuleGetFunction", "cuLibraryGetKernel") and f[3].startswith("mod="):
            resolved[int(f[3][4:])].add(f[4])
        elif f[2] == "launch" and len(f) > 5 and f[4].startswith("mod="):
            launches[(int(f[4][4:]), f[5])] += 1
    return resolved, launches


def zoc_compile(zoc: str, ptx: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "m.ptx"
        src.write_text(ptx)
        r = subprocess.run([zoc, "--arch=gfx1201", f"--output-dir={d}/out", str(src)],
                           capture_output=True, text=True)
        ok = r.returncode == 0 and any(Path(d).rglob("*.elf"))
        err = "" if ok else ((r.stderr or r.stdout).strip().splitlines() or ["?"])[-1][:200]
        return ok, err


def best_ptx(image: bytes) -> str | None:
    """The PTX ZLUDA would compile: the image itself, or the fatbinary's newest PTX entry."""
    if len(image) >= 4 and int.from_bytes(image[:4], "little") == tm.FATBIN_MAGIC:
        ptxs = [(arch, fb.decode_entry(image, p, hs, ps).rstrip(b"\0").decode(errors="replace"))
                for _o, ents in fb.iter_containers(image)
                for kind, arch, p, hs, ps in ents if kind == "PTX"]
        return max(ptxs)[1] if ptxs else None
    if tm._looks_like_ptx(image):
        return image.split(b"\0", 1)[0].decode(errors="replace")
    return None


def analyse(run: Path, zoc: str | None) -> dict:
    log, dump = run / "mockcuda.log", run / "mockcuda_dump"
    resolved, launches = resolved_kernels(log)
    modules = []
    for f in sorted(dump.glob("*.bin")):
        mid = int(f.name.split("_", 1)[0])
        image = f.read_bytes()
        kind, elf, status, reason = tm.select_sass(image)
        used = sorted(resolved.get(mid, ()))
        rec = {"module": mid, "loaded_by": f.stem.split("_", 1)[1], "bytes": len(image),
               "kernels_resolved": len(used),
               "launches": sum(n for (m, _k), n in launches.items() if m == mid)}
        if elf is None:
            ptx = best_ptx(image) if status == "use_ptx" else None
            rec["kind"] = "ptx" if ptx else status
            if ptx and ptx_rewrite.needs_rewrite(ptx):
                try:
                    ptx, counts = ptx_rewrite.rewrite(ptx)
                    rec["rewritten"] = dict(counts)
                except ptx_rewrite.Unsupported as e:
                    rec["rewrite_refused"] = str(e)
            if ptx and zoc:
                rec["compiles"], rec["compile_error"] = zoc_compile(zoc, ptx)
        elif not used:
            rec["kind"] = "unused"
        else:
            tr = tm.translate(image, only=set(used))
            rec["kind"] = "sass"
            rec["kernels"] = [{"name": k.name, "ok": k.ok, "error": k.error,
                               "sass_instructions": k.sass_instructions,
                               "launches": launches.get((mid, k.name), 0)} for k in tr.kernels]
            if tr.ptx and zoc:
                rec["compiles"], rec["compile_error"] = zoc_compile(zoc, tr.ptx)
        modules.append(rec)
    return {"run": str(run), "modules": modules}


def summarise(rep: dict) -> dict:
    kinds = collections.Counter(m["kind"] for m in rep["modules"])
    kernels = [k for m in rep["modules"] for k in m.get("kernels", [])]
    reasons = collections.Counter(re.sub(r"0x[0-9a-f]{3,}|R\d+\+", "", k["error"])[:140]
                                  for k in kernels if not k["ok"])
    compiled = [m["compiles"] for m in rep["modules"] if "compiles" in m]
    return {"modules": dict(kinds), "sass_kernels_used": len(kernels),
            "sass_kernels_translated": sum(k["ok"] for k in kernels),
            "modules_compiled": f"{sum(compiled)}/{len(compiled)}" if compiled else "not checked",
            "launches": sum(m["launches"] for m in rep["modules"]),
            "refusal_reasons": reasons.most_common()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the run/ directory of a mock run (log + dump)")
    ap.add_argument("--zoc", default="", help="ZLUDA's offline compiler, to check gfx1201 compilation")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rep = analyse(Path(a.run), a.zoc or None)
    rep["summary"] = summarise(rep)
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
