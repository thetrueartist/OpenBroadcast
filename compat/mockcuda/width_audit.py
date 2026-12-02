"""Check, instruction form by instruction form, that the lifter writes the registers it should.

For every distinct SASS instruction form in the kernels a mock run used, lift the instruction on
its own and compare the SASS registers the lifted PTX writes with `lift._reg_defs`, the width the
lifter's analyses assume (a pair for IMAD.WIDE, a quad for a 128-bit load, a pair for CS2R).
A disagreement means one of the two is wrong. `CS2R Rn, SRZ` was lifted as writing Rn alone,
and this check flags that. It cannot see a mistake both make the same way; regcheck.py's
search for reads of unwritten registers covers that side.

    python compat/mockcuda/width_audit.py <run dir> [<run dir> ...]

Forms that need their kernel's context (division slow-path checks, other constant banks) are
skipped and counted.
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

_SKIP = ("BRA", "EXIT", "RET", "CALL", "BSSY", "BSYNC", "NOP", "BAR", "WARPSYNC")
_NO_DEST = ("st.", "bra", "setp", "red.", "bar", "membar", "fence")


def _translator():
    """The translator's modules: the audit runs where NvidiaTranslator's Python package (a private
    repository) is installed. written_registers() needs none of it."""
    try:
        import sasslift  # noqa: F401
    except ImportError:
        sys.exit("needs NvidiaTranslator's Python package at the pinned commit (translator/PIN.json): "
                 "pip install it from the private repository")
    import coverage_report
    from sasslift import isa, lift, ptxbuild, sassir, toolchain
    from sasslift import translate_module
    return isa, lift, ptxbuild, sassir, toolchain, translate_module, coverage_report


def _builder():
    _isa, _lift, ptxbuild, _sassir, toolchain, _tm, _cr = _translator()
    b = ptxbuild.PtxBuilder("k", toolchain.ParamLayout(cbank_base=0x160, total_size=0x400))
    b.param_chunks = {off: f"%pr{(off - 0x160) // 4}" for off in range(0x160, 0x560, 4)}
    b.shared_symbol = "smem"
    b.local_symbol, b.local_bytes = "lframe", 256
    return b


def written_registers(body: list[str]) -> set[int]:
    """SASS registers (%rN) the statements of a lifted instruction write."""
    out: set[int] = set()
    for line in body:
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        stmt = line.split(None, 1)[1] if line.startswith("@") and " " in line else line
        parts = stmt.split(None, 1)
        if len(parts) < 2 or parts[0].startswith(_NO_DEST):
            continue
        args = parts[1]
        dest = args[1:].split("}", 1)[0] if args.startswith("{") else args.split(",", 1)[0]
        out |= {int(n) for n in re.findall(r"%r(\d+)\b", dest)}
    return out


def forms_used(runs: list[Path]) -> dict:
    _isa, _lift, _ptxbuild, sassir, toolchain, tm, cr = _translator()
    tool = toolchain.fetch_nvdisasm()
    forms: dict = {}
    for run in runs:
        if not (run / "mockcuda.log").exists():
            continue
        resolved, _ = cr.resolved_kernels(run / "mockcuda.log")
        for f in sorted((run / "mockcuda_dump").glob("*.bin")):
            used = resolved.get(int(f.name.split("_", 1)[0]))
            if not used:
                continue
            _kind, elf, _st, _why = tm.select_sass(f.read_bytes())
            if elf is None:
                continue
            for k in sassir.parse_sass(toolchain.disassemble_with(tool, elf)):
                if k.name in used:
                    for ins in k.instrs:
                        shape = tuple(type(o).__name__ for o in ins.operands)
                        forms.setdefault((ins.key, shape), ins)
    return forms


def main() -> int:
    isa, lift, _ptxbuild, sassir, _toolchain, _tm, _cr = _translator()
    forms = forms_used([Path(a) for a in sys.argv[1:]])
    skipped: collections.Counter = collections.Counter()
    lifted, disagree = 0, []
    for (key, shape), ins in sorted(forms.items(), key=lambda kv: kv[0][0]):
        if ins.op in _SKIP:
            continue
        b = _builder()
        try:
            isa.lift_instruction(b, ins)
        except Exception as e:  # noqa: BLE001
            skipped[f"{type(e).__name__}: {str(e)[:70]}"] += 1
            continue
        lifted += 1
        want = set(lift._reg_defs(ins)) - {sassir.RZ_NUM}
        got = written_registers(b.body)
        if got != want:
            disagree.append((key, " ".join(shape), sorted(want), sorted(got)))
    print(f"{len(forms)} distinct forms, {lifted} lifted on their own, {len(disagree)} disagree")
    for d in disagree:
        print("  ", d)
    if skipped:
        print("skipped (need their kernel's context):", sum(skipped.values()))
    return 1 if disagree else 0


if __name__ == "__main__":
    sys.exit(main())
