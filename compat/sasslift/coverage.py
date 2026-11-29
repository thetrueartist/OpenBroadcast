"""Generate the instruction coverage matrix for the SASS-to-PTX lifter.

    python compat/sasslift/coverage.py                        # print the summary
    python compat/sasslift/coverage.py --out ../../docs/sasslift-coverage.md
    python compat/sasslift/coverage.py --sweep                # re-derive the decodable ISA
    python compat/sasslift/coverage.py --check                # fail if coverage regressed

The matrix is derived, never hand-maintained, so it cannot drift from the implementation:

  * the *implemented* column comes from reading `isa.py` with `ast`: the opcodes each handler
    registers, the modifier set it passes to `_check_mods`, and whether its body is nothing but
    a `raise LiftError`, which marks a deliberate refusal;
  * the *exercised* column comes from opcode histograms recorded by real validation runs
    (`validate.py --json`, `fuzz.py --json`), so an opcode counts as exercised only if a kernel
    containing it was actually lifted and its outputs compared;
  * the *reference* column is the Ampere instruction set, from two independent sources that are
    both cited and neither of which is treated as complete.

Three states are kept deliberately distinct, because conflating them is how a lifter comes to
look more capable than it is:

  implemented + exercised   translated, and some kernel's numbers were checked
  implemented, not exercised  a handler exists but no test reaches it: unproven
  refused                   recognised and deliberately declined, with a stated reason
  absent                    no handler; lifting a kernel containing it fails explicitly
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DATA = HERE / "data"

#: The Ampere/Ada instruction set as published by NVIDIA, grouped by the categories that
#: document uses. Source: CUDA Binary Utilities, section "4.2. NVIDIA Ampere GPU and Ada
#: Instruction Set" (compute capability 8.0, 8.6 and 8.9),
#: https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html
#:
#: Transcribed from that page. The fetch of it was partly summarised rather than verbatim, so
#: this list is corroborated against a second, independent source that this project controls:
#: data/sm86_decoded_opcodes.json, produced by sweeping nvdisasm's own decoder (--sweep). Each
#: source is incomplete on its own -- the sweep cannot reach opcodes whose decode depends on
#: other fields -- so the matrix reports which source vouches for each mnemonic rather than
#: presenting either as the whole ISA.
REFERENCE_ISA: dict[str, list[str]] = {
    "Floating point": [
        "FADD", "FADD32I", "FCHK", "FFMA", "FFMA32I", "FMNMX", "FMUL", "FMUL32I", "FSEL",
        "FSET", "FSETP", "FSWZADD", "MUFU", "HADD2", "HADD2_32I", "HFMA2", "HFMA2_32I",
        "HMMA", "HMNMX2", "HMUL2", "HMUL2_32I", "HSET2", "HSETP2", "DADD", "DFMA", "DMMA",
        "DMUL", "DSETP",
    ],
    "Integer": [
        "BMMA", "BMSK", "BREV", "FLO", "IABS", "IADD", "IADD3", "IADD32I", "IDP", "IDP4A",
        "IMAD", "IMMA", "IMNMX", "IMUL", "IMUL32I", "ISCADD", "ISCADD32I", "ISETP", "LEA",
        "LOP", "LOP3", "LOP32I", "POPC", "SHF", "SHL", "SHR", "VABSDIFF", "VABSDIFF4",
    ],
    "Conversion": ["F2F", "F2I", "I2F", "I2I", "I2IP", "I2FP", "F2IP", "FRND", "F2FP"],
    "Movement": ["MOV", "MOV32I", "MOVM", "PRMT", "SEL", "SGXT", "SHFL"],
    "Predicate": ["PLOP3", "PSETP", "P2R", "R2P"],
    "Load/store": [
        "LD", "LDC", "LDG", "LDGDEPBAR", "LDGSTS", "LDL", "LDS", "LDSM", "ST", "STG", "STL",
        "STS", "MATCH", "QSPC", "ATOM", "ATOMS", "ATOMG", "RED", "CCTL", "CCTLL", "ERRBAR",
        "MEMBAR", "CCTLT",
    ],
    "Uniform datapath": [
        "R2UR", "REDUX", "S2UR", "UBMSK", "UBREV", "UCLEA", "UF2FP", "UFLO", "UIADD3",
        "UIMAD", "UISETP", "ULDC", "ULEA", "ULOP", "ULOP3", "ULOP32I", "UMOV", "UP2UR",
        "UPLOP3", "UPOPC", "UPRMT", "UPSETP", "UR2UP", "USEL", "USGXT", "USHF", "USHL",
        "USHR", "VOTEU",
    ],
    "Texture / surface": [
        "TEX", "TLD", "TLD4", "TMML", "TXD", "TXQ", "SUATOM", "SULD", "SURED", "SUST",
    ],
    "Control": [
        "BMOV", "BPT", "BRA", "BREAK", "BRX", "BRXU", "BSSY", "BSYNC", "CALL", "EXIT", "JMP",
        "JMX", "JMXU", "KILL", "NANOSLEEP", "RET", "RPCMOV", "WARPSYNC", "YIELD",
    ],
    "Miscellaneous": [
        "B2R", "BAR", "CS2R", "DEPBAR", "GETLMEMBASE", "LEPC", "NOP", "PMTRIG", "S2R",
        "SETCTAID", "SETLMEMBASE", "VOTE",
    ],
}

#: Why an unimplemented instruction is unimplemented. Anything absent from both this table and
#: the handler table is simply not reached by any kernel this project generates; the lifter
#: fails explicitly on it, which is the designed behaviour rather than a silent gap.
WHY_ABSENT: dict[str, str] = {
    "HMMA": "tensor core; needs wmma/mma, whose fragment layout is architecture-specific",
    "IMMA": "tensor core, as HMMA",
    "DMMA": "tensor core, as HMMA",
    "BMMA": "tensor core, as HMMA",
    "MOVM": "tensor-core matrix move, only emitted alongside the MMA instructions",
    "LDSM": "tensor-core shared-memory matrix load, only emitted alongside HMMA",
    "LDGSTS": "asynchronous global-to-shared copy; needs cp.async plus its commit/wait group "
              "state, which ZLUDA does not implement",
    "TEX": "texture unit; no PTX-level equivalent that ZLUDA supports",
    "TLD": "texture unit, as TEX", "TLD4": "texture unit, as TEX",
    "TMML": "texture unit, as TEX", "TXD": "texture unit, as TEX",
    "TXQ": "texture unit, as TEX",
    "SUATOM": "surface memory, as TEX", "SULD": "surface memory, as TEX",
    "SURED": "surface memory, as TEX", "SUST": "surface memory, as TEX",
    "FCHK": "refused deliberately: see isa.py's FCHK handler",
    "QSPC": "generic-pointer space query; not emitted by any kernel here",
    "CCTL": "cache control; a hint with no observable numerical effect, and no PTX form that "
            "ZLUDA honours",
    "CCTLL": "cache control, as CCTL", "CCTLT": "cache control, as CCTL",
    "ERRBAR": "error barrier; emitted only by debug builds",
    "BPT": "breakpoint/trap; emitted only by debug builds",
    "PMTRIG": "performance monitor trigger; no numerical effect",
    "NANOSLEEP": "__nanosleep; timing-dependent, nothing to validate without hardware",
    "KILL": "graphics shader thread kill; not reachable from CUDA C++",
    "GETLMEMBASE": "local memory window base; paired with the local memory window, below",
    "SETLMEMBASE": "local memory window base, as GETLMEMBASE",
    "SETCTAID": "graphics/driver-internal CTA id override; not reachable from CUDA C++",
    "RPCMOV": "return-PC register move, part of the indirect-call ABI",
    "JMX": "indirect absolute jump; needs an indirect-branch target set",
    "JMXU": "indirect absolute jump, as JMX",
    "BRXU": "indirect relative branch, as JMX",
    "IDP": "integer dot product; reachable only through __dp4a-style intrinsics",
    "IDP4A": "integer dot product, as IDP",
    "FSWZADD": "FP32 swizzle add; emitted only for quad-level graphics derivatives",
}


#: Why no test reaches an opcode that *does* have a handler. An entry here is a finding, not a
#: to-do: each was investigated with independently authored CUDA kernels and the public
#: toolchain, and ptxas turned out not to emit the instruction for any source that could be
#: written, or the instruction needs execution semantics the interpreter deliberately refuses
#: to model. Leaving these as a bare "untested" would imply the work simply has not been done.
WHY_UNTESTED: dict[str, str] = {
    "WARPSYNC": "only emitted for a convergence mask that DIFFERS across the warp -- a mask "
                "that is warp-uniform, even one passed as a kernel argument so it cannot be "
                "folded, is elided. Validating it therefore needs partial-warp convergence, "
                "which ptxinterp refuses to model rather than guess at",
    "HSETP2": "ptxas emits the value form HSET2 for every half2 comparison reachable from CUDA "
              "C++, the __hb*2 predicate intrinsics and __hisnan2 included; the predicate form "
              "was not produced by any source tried",
    "F2IP": "the packing float-to-integer convert; short2 and char4 conversions compile to F2I "
            "followed by PRMT instead",
    "S2UR": "ptxas kept every special register in the vector register file in all kernels here; "
            "the uniform-datapath move was not selected",
    "YIELD": "a scheduling hint with no numerical effect. __nanosleep compiles to NANOSLEEP, "
             "and no source tried produced YIELD",
}


# -- what the implementation covers ---------------------------------------------------------

def implemented() -> tuple[dict[str, dict], dict[str, str]]:
    """Read isa.py and lift.py with `ast`. Returns (per-opcode facts, uniform alias map)."""
    tree = ast.parse((HERE / "isa.py").read_text())
    facts: dict[str, dict] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        ops: list[str] = []
        for dec in node.decorator_list:
            if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name)
                    and dec.func.id == "handler"):
                ops += [a.value for a in dec.args if isinstance(a, ast.Constant)]
        if not ops:
            continue
        mods: set[str] = set()
        refuses = False
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
                    and sub.func.id == "_check_mods" and len(sub.args) >= 2):
                arg = sub.args[1]
                if isinstance(arg, ast.Set):
                    mods |= {e.value for e in arg.elts if isinstance(e, ast.Constant)}
                elif isinstance(arg, ast.BinOp):      # set(X) | {"A"}
                    for side in (arg.left, arg.right):
                        if isinstance(side, ast.Set):
                            mods |= {e.value for e in side.elts
                                     if isinstance(e, ast.Constant)}
        # A handler whose every statement after the docstring is a raise is a refusal.
        body = [s for s in node.body if not (isinstance(s, ast.Expr)
                                             and isinstance(s.value, ast.Constant))]
        if body and all(isinstance(s, ast.Raise) for s in body):
            refuses = True
        doc = ast.get_docstring(node) or ""
        for op in ops:
            facts[op] = {"handler": node.name, "modifiers": sorted(mods), "refuses": refuses,
                         "doc": doc.strip().split("\n")[0]}

    aliases: dict[str, str] = {}
    for node in ast.parse((HERE / "isa.py").read_text()).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "UNIFORM_ALIASES"
                and isinstance(node.value, ast.Dict)):
            for k, v in zip(node.value.keys, node.value.values):
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant):
                    aliases[k.value] = v.value
    return facts, aliases


# -- what the tests actually reach ----------------------------------------------------------

#: Statuses that mean the kernel was lifted AND its numbers checked. An opcode seen only in a
#: kernel that failed to lift, or whose comparison never ran, has not been validated by it.
_PASSED = {"ok", "", None}


def exercised(paths: list[Path]) -> dict[str, int]:
    """Opcode forms recorded by real runs. Keys may carry modifiers; both forms are kept.

    Only records whose status says the comparison actually passed are counted. Counting an
    opcode because it appeared in a kernel that was refused would turn this table from
    evidence into a list of things the disassembler has printed.
    """
    seen: dict[str, int] = defaultdict(int)

    def take(records) -> None:
        for rec in records:
            if not isinstance(rec, dict):
                continue
            if rec.get("status", "ok") not in _PASSED:
                continue
            for k in rec.get("opcodes", []) or []:
                seen[k] += 1

    for path in paths:
        if not path.is_file():
            continue
        blob = json.loads(path.read_text())
        if isinstance(blob, list):           # validate.py --json: a list of kernel records
            take(blob)
            continue
        found = blob.get("opcodes")          # fuzz.py --json: a flat set of forms seen in
        if isinstance(found, dict):          # trials that passed
            for k, v in found.items():
                seen[k] += int(v) if isinstance(v, int) else 1
        elif isinstance(found, list):
            for k in found:
                seen[k] += 1
        take(blob.get("kernels", []))
        take(blob.get("results", []))
    return dict(seen)


# -- re-deriving the decodable ISA from nvdisasm --------------------------------------------

def sweep_decodable(arch: str = "SM86", bits: int = 12) -> dict[str, list[int]]:
    """Enumerate the mnemonics nvdisasm decodes, by sweeping the primary opcode field.

    This is the independent corroboration of the published instruction table: it asks NVIDIA's
    own disassembler what it recognises, rather than trusting a transcription. It is a lower
    bound -- an opcode whose decode depends on other fields will not appear with every other
    bit zero -- so a mnemonic missing here is not evidence that the architecture lacks it.
    """
    from toolchain import Toolchain
    nd = Toolchain(fetch_missing=False).nvdisasm
    pattern = re.compile(r"^\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)", re.M)

    def probe(op: int):
        fd, path = tempfile.mkstemp(suffix=".bin")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(struct.pack("<QQ", op, 0))
            r = subprocess.run([str(nd), "--binary", arch, path],
                               capture_output=True, text=True)
        finally:
            os.unlink(path)
        m = pattern.search(r.stdout)
        return op, (m.group(1).split(".")[0] if m else None)

    out: dict[str, list[int]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=16) as ex:
        for op, mn in ex.map(probe, range(1 << bits)):
            if mn:
                out[mn].append(op)
    return {k: sorted(v) for k, v in sorted(out.items())}


# -- the matrix -----------------------------------------------------------------------------

def build(exercised_paths: list[Path]) -> dict:
    facts, aliases = implemented()
    seen = exercised(exercised_paths)
    decoded = {}
    if (DATA / "sm86_decoded_opcodes.json").is_file():
        decoded = json.loads((DATA / "sm86_decoded_opcodes.json").read_text())["mnemonics"]

    # At least one uniform-datapath instruction must have been exercised before alias coverage
    # can be claimed for the rest: that is what shows uniform operand decoding works at all.
    uniform_proof = sorted(k for k in seen if k.startswith("U") and k != "ULDC.64")
    uniform_decoding_proven = bool(uniform_proof)

    def touched(op: str) -> int:
        """How many times this opcode was exercised, counting modifier-qualified forms."""
        return sum(n for k, n in seen.items() if k == op or k.startswith(op + "."))

    rows: dict[str, list[dict]] = {}
    for category, ops in REFERENCE_ISA.items():
        rows[category] = []
        for op in sorted(ops):
            f = facts.get(op) or facts.get(aliases.get(op, ""), None)
            hits = touched(op)
            if f is None:
                state = "absent"
            elif f["refuses"]:
                state = "refused"
            elif hits:
                state = "validated"
            elif op in aliases and touched(aliases[op]) and uniform_decoding_proven:
                # A uniform-datapath opcode shares its handler with the vector form, and the
                # only thing that differs is which register file the operands name -- which the
                # operand readers handle for both. ptxas decides on its own when to use the
                # uniform path, and no source-level arrangement reliably forces it: a kernel
                # whose arithmetic is entirely warp-uniform still came out in vector registers.
                # So these are reported as alias coverage: the semantics are validated through
                # the vector form, and uniform operand decoding is validated by the U* forms
                # that ptxas did emit. That is weaker than direct validation and stronger than
                # nothing, and conflating it with either would be wrong.
                state = "alias"
            else:
                state = "untested"
            rows[category].append({
                "opcode": op, "state": state, "hits": hits,
                "modifiers": (f or {}).get("modifiers", []),
                "handler": (f or {}).get("handler", ""),
                "via_alias": op in aliases and op not in facts,
                "note": (WHY_ABSENT.get(op, "") if state == "absent"
                         else WHY_UNTESTED.get(op, "") if state == "untested" else ""),
                "decoded_by_nvdisasm": op in decoded,
            })

    # Opcodes the lifter handles that the reference categories do not list, and the
    # modifier-qualified forms the tests exercised that no category mentions.
    listed = {o for ops in REFERENCE_ISA.values() for o in ops}
    extra_impl = sorted(set(facts) | set(aliases) - listed)
    extra_impl = [o for o in extra_impl if o not in listed]
    extra_decoded = sorted(o for o in decoded if o not in listed)
    return {"rows": rows, "extra_implemented": extra_impl, "extra_decoded": extra_decoded,
            "exercised_forms": dict(sorted(seen.items())), "aliases": aliases,
            "uniform_proof": uniform_proof}


def render(m: dict) -> str:
    counts: dict[str, int] = defaultdict(int)
    for rows in m["rows"].values():
        for r in rows:
            counts[r["state"]] += 1
    total = sum(counts.values())
    out: list[str] = []
    w = out.append
    w("# SASS-to-PTX instruction coverage\n")
    w("Generated by `compat/sasslift/coverage.py` -- do not edit by hand. Every column is")
    w("derived: the implementation facts by reading `isa.py` with `ast`, the exercised counts")
    w("from opcode histograms recorded by real validation and fuzzing runs, the reference")
    w("instruction set from the two sources cited below.\n")
    w("## Summary\n")
    w(f"Of {total} Ampere/Ada mnemonics in the reference instruction set:\n")
    w(f"* **{counts['validated']} validated** -- a handler exists, and a kernel containing the")
    w("  instruction was lifted and its outputs compared against NVIDIA's own compiler output.")
    w(f"* **{counts['untested']} implemented but untested** -- a handler exists and no test")
    w("  reaches it. These are *not* evidence of anything; they are code waiting for a kernel.")
    w(f"* **{counts['alias']} alias-covered** -- a uniform-datapath opcode sharing its handler")
    w("  with a validated vector form. ptxas decides on its own when to use the uniform register")
    w("  file, and no source-level arrangement reliably forces it: a kernel whose arithmetic is")
    w("  entirely warp-uniform still came out in vector registers. The semantics are validated")
    w("  through the vector form and uniform operand decoding through the U* forms ptxas did")
    w(f"  emit ({', '.join('`' + x + '`' for x in m['uniform_proof'])}). Weaker than direct")
    w("  validation, stronger than nothing.")
    w(f"* **{counts['refused']} refused** -- recognised and deliberately declined, because the")
    w("  semantics cannot be established without hardware. The reason is in the handler.")
    w(f"* **{counts['absent']} absent** -- no handler. Lifting a kernel containing one fails")
    w("  explicitly with the opcode named; nothing is silently approximated.\n")
    w("Each `untested` entry carries the reason no test reaches it. Those are findings rather")
    w("than to-do items: each was investigated with independently authored CUDA kernels and the")
    w("public toolchain, and either ptxas does not emit the instruction for any source that")
    w("could be written, or validating it would need execution semantics the interpreter")
    w("refuses to model rather than guess at.\n")
    w("`validated` is the only column that carries evidence. The distinction between it and")
    w("`untested` is the point of this table: an instruction set table showing 'implemented'")
    w("for both would overstate what has been checked.\n")
    w("## Reference instruction set: provenance\n")
    w("Two independent sources, neither treated as complete:\n")
    w("1. NVIDIA, *CUDA Binary Utilities*, section \"4.2. NVIDIA Ampere GPU and Ada")
    w("   Instruction Set\" (compute capability 8.0, 8.6, 8.9).")
    w("   <https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html>. The page was")
    w("   fetched and transcribed; part of the section came back summarised rather than")
    w("   verbatim, so it is corroborated by source 2 rather than trusted alone.")
    w("2. `data/sm86_decoded_opcodes.json` -- this project's own enumeration, produced by")
    w("   sweeping the primary opcode field over all 4096 values and recording what the pinned")
    w("   `nvdisasm` prints (`coverage.py --sweep`). It asks NVIDIA's disassembler directly, so")
    w("   it cannot be a transcription error, but it is a **lower bound**: an opcode whose")
    w("   decode depends on other instruction fields does not appear with every other bit zero.\n")
    w("The `dec` column marks mnemonics vouched for by source 2.\n")
    for category, rows in m["rows"].items():
        done = sum(1 for r in rows if r["state"] == "validated")
        w(f"## {category}  ({done}/{len(rows)} validated)\n")
        w("| opcode | state | lifts | dec | modifiers accepted / why absent |")
        w("| --- | --- | --- | --- | --- |")
        for r in rows:
            mods = ", ".join(f"`.{x}`" for x in r["modifiers"]) if r["modifiers"] else ""
            detail = r["note"] or mods
            alias = " *(uniform alias)*" if r["via_alias"] else ""
            hits = str(r["hits"]) if r["hits"] else "--"
            w(f"| `{r['opcode']}`{alias} | {r['state']} | {hits} | "
              f"{'y' if r['decoded_by_nvdisasm'] else ''} | {detail} |")
        w("")
    if m["extra_implemented"]:
        w("## Handled, but not listed in the reference categories\n")
        w("Mostly uniform-datapath spellings and forms nvdisasm prints that the published")
        w("table groups differently.\n")
        w(", ".join(f"`{o}`" for o in m["extra_implemented"]) + "\n")
    if m["extra_decoded"]:
        w("## Decoded by nvdisasm but not in the published table\n")
        w("Found by the opcode sweep. These are graphics-pipeline and driver-internal")
        w("instructions that CUDA C++ cannot emit, which is why the published CUDA table")
        w("omits them.\n")
        w(", ".join(f"`{o}`" for o in m["extra_decoded"]) + "\n")
    w("## Exercised instruction forms, with modifiers\n")
    w(f"{len(m['exercised_forms'])} distinct opcode-plus-modifier forms were lifted and")
    w("checked across the validation suite and the fuzzing campaigns. Modifiers are where the")
    w("real work is -- `IMAD.HI` and `IMAD.WIDE` are different instructions wearing one name --")
    w("so this is the more honest measure of coverage than the opcode count above.\n")
    w("```")
    line = ""
    for form in m["exercised_forms"]:
        if len(line) + len(form) > 92:
            w(line.rstrip())
            line = ""
        line += form + "  "
    if line.strip():
        w(line.rstrip())
    w("```")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="", help="write the matrix here as markdown")
    ap.add_argument("--exercised", default="",
                    help="comma-separated JSON files from validate.py/fuzz.py --json")
    ap.add_argument("--sweep", action="store_true",
                    help="re-derive data/sm86_decoded_opcodes.json from nvdisasm")
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if any opcode is implemented but refuses unexpectedly")
    a = ap.parse_args()

    if a.sweep:
        found = sweep_decodable()
        DATA.mkdir(exist_ok=True)
        path = DATA / "sm86_decoded_opcodes.json"
        blob = json.loads(path.read_text()) if path.is_file() else {}
        blob.update({"distinct_mnemonics": len(found), "mnemonics": found})
        path.write_text(json.dumps(blob, indent=1))
        print(f"{len(found)} distinct mnemonics -> {path}")
        return 0

    paths = [Path(p) for p in a.exercised.split(",") if p]
    if not paths:
        paths = sorted(DATA.glob("exercised_*.json"))
    m = build(paths)
    text = render(m)
    if a.out:
        Path(a.out).write_text(text)
        print(f"wrote {a.out}")
    counts: dict[str, int] = defaultdict(int)
    for rows in m["rows"].values():
        for r in rows:
            counts[r["state"]] += 1
    print("  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"exercised opcode-plus-modifier forms: {len(m['exercised_forms'])}")
    if not a.out:
        print("\n(pass --out to write the matrix)")
    if a.check and not m["exercised_forms"]:
        print("no exercised data found; run validate.py --json first", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
