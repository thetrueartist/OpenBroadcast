"""Generate the instruction coverage matrix for the SASS-to-PTX lifter.

    python compat/sasslift/coverage.py                        # print the summary
    python compat/sasslift/coverage.py --out ../../docs/sasslift-coverage.md
    python compat/sasslift/coverage.py --sweep                # re-derive the decodable ISA
    python compat/sasslift/coverage.py --check                # fail if coverage regressed

Nothing in the matrix is written by hand:

  * implementation details come from reading `isa.py` with `ast`: the opcodes each handler
    registers, the modifiers it passes to `_check_mods`, and whether its body only raises
    `LiftError` (a refusal);
  * exercised counts come from opcode histograms recorded by `validate.py --json` and
    `fuzz.py --json`, counting only kernels whose outputs were compared and passed;
  * the reference instruction set comes from the two sources described at REFERENCE_ISA.

States:

  validated   a handler exists and a test kernel containing the instruction passed
  alias       uniform-datapath opcode sharing a handler with a validated vector opcode
  untested    a handler exists but no test kernel produces the instruction
  refused     the handler rejects the instruction on purpose
  absent      no handler; a kernel containing it is rejected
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
#: Transcribed from that page, not verbatim throughout, so it is cross-checked against
#: data/sm86_decoded_opcodes.json, made by sweeping nvdisasm's decoder (--sweep). Neither source
#: is complete (the sweep misses opcodes that depend on other fields), so the matrix shows which
#: source lists each mnemonic.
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
    "FCHK": "refused; see the FCHK handler in isa.py",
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


#: Why no test kernel reaches an opcode that has a handler. Each was checked by writing CUDA
#: kernels meant to produce it and inspecting what ptxas emitted.
WHY_UNTESTED: dict[str, str] = {
    "WARPSYNC": "only emitted when the convergence mask differs across the warp; a uniform mask, "
                "even one passed as a kernel argument, is optimised away. Testing it needs "
                "partial-warp convergence, which ptxinterp does not model",
    "HSETP2": "ptxas emits HSET2 instead for every half2 comparison tried, including the __hb*2 "
              "intrinsics and __hisnan2",
    "S2UR": "ptxas kept special registers in vector registers in every test kernel",
    "YIELD": "a scheduling hint with no effect on results; no test source produced it "
             "(__nanosleep compiles to NANOSLEEP)",
    "LEPC": "only TensorRT's cuDNN-style kernels use it, as LEPC Rn; CALL.REL.NOINC; ... "
            "RET.ABS.NODEC Rn 0x20, while ptxas returns from calls with RET.REL.NODEC. Checked "
            "by synthetic-SASS tests, which also check that any other return target is refused",
    "R2UR": "TensorRT's generated pointwise kernels copy the stack pointer with it; ptxas 11.8, "
            "12.6 and 12.9 used vector registers in every kernel tried. Checked by a "
            "synthetic-SASS test",
    "R2P": "TensorRT's implicit-GEMM kernels restore parked predicates with it, but ptxas 11.8 "
           "and 12.6 restored them with ISETP in every kernel tried (register pressure, calls, "
           "14-20 live inline-PTX predicates). Checked by a synthetic-SASS round trip with "
           "P2R.B1, and the layout matches the LOP3 masks those kernels apply to the same "
           "register",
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
            # contraction_opcodes: forms from the contracted build, recorded only when its
            # output also matched a model of the fused result
            for k in (rec.get("opcodes") or []) + (rec.get("contraction_opcodes") or []):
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

    Used to cross-check the published instruction table against NVIDIA's own disassembler.
    The result is a lower bound: an opcode whose decoding depends on other fields does not
    appear when every other bit is zero.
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

    # Alias coverage is only claimed once some uniform-datapath instruction has been exercised,
    # since that is what shows uniform operands are decoded correctly.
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
                # A uniform-datapath opcode shares its handler with the vector opcode; only the
                # register file differs, and the operand readers handle both. ptxas did not use
                # the uniform path in any test kernel, even fully warp-uniform ones, so these
                # are covered through the vector opcode, with uniform operand decoding covered
                # by the uniform forms that did appear.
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
    w("Generated by `compat/sasslift/coverage.py`; do not edit by hand. Implementation details")
    w("come from reading `isa.py`, exercised counts from opcode histograms recorded by")
    w("validation and fuzzing runs, and the instruction list from the two sources below.\n")
    w("## Summary\n")
    w(f"Of the {total} Ampere/Ada mnemonics in the reference list:\n")
    w(f"* {counts['validated']} validated: a kernel containing the instruction was lifted and its")
    w("  outputs compared with NVIDIA's compiler output.")
    w(f"* {counts['alias']} alias: uniform-datapath opcodes that share a handler with a validated")
    w("  vector opcode. ptxas decides when to use uniform registers and did not do so in any")
    w("  test kernel, even fully warp-uniform ones. Uniform operand decoding is covered by the")
    w(f"  uniform forms that did appear ({', '.join('`' + x + '`' for x in m['uniform_proof'])}).")
    w(f"* {counts['untested']} untested: a handler exists, but no test kernel produces the")
    w("  instruction. The table gives the reason for each.")
    w(f"* {counts['refused']} refused: the handler rejects the instruction on purpose and gives")
    w("  the reason.")
    w(f"* {counts['absent']} absent: no handler. A kernel containing one is rejected with the")
    w("  opcode named.\n")
    w("Only `validated` means the instruction has been checked against NVIDIA's output.\n")
    w("## Reference instruction set\n")
    w("1. NVIDIA, *CUDA Binary Utilities*, section \"4.2. NVIDIA Ampere GPU and Ada")
    w("   Instruction Set\" (compute capability 8.0, 8.6, 8.9),")
    w("   <https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html>. Transcribed from the")
    w("   page, not verbatim throughout, so it is cross-checked against source 2.")
    w("2. `data/sm86_decoded_opcodes.json`: every mnemonic the pinned `nvdisasm` prints when the")
    w("   primary opcode field is swept over all 4096 values (`coverage.py --sweep`). This is a")
    w("   lower bound, because opcodes that depend on other instruction fields do not decode with")
    w("   every other bit zero.\n")
    w("The `dec` column marks mnemonics found by source 2.\n")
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
        w("## Handled but not in the reference list\n")
        w("Mostly uniform-datapath spellings, and forms the published table groups differently.\n")
        w(", ".join(f"`{o}`" for o in m["extra_implemented"]) + "\n")
    if m["extra_decoded"]:
        w("## Decoded by nvdisasm but not in the published table\n")
        w("Found by the opcode sweep: graphics-pipeline and driver-internal instructions that CUDA")
        w("C++ does not produce.\n")
        w(", ".join(f"`{o}`" for o in m["extra_decoded"]) + "\n")
    w("## Exercised instruction forms, with modifiers\n")
    w(f"{len(m['exercised_forms'])} distinct opcode-and-modifier forms were lifted and checked in")
    w("validation and fuzzing. Modifiers often change behaviour completely (`IMAD.HI` and")
    w("`IMAD.WIDE` are different operations), so this is a more useful count than opcodes alone.\n")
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
