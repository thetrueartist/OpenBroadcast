"""Assemble a complete, standalone PTX module from one kernel's SASS.

    python compat/sasslift/lift.py --cu kernels/smoke.cu            # compile, lift, print PTX
    python compat/sasslift/lift.py --cubin k.cubin --kernel smoke

Output is a self-contained `.visible .entry` whose parameter signature is rebuilt from the
cubin's own metadata as byte arrays with the original sizes and alignments, which is ABI
compatible with the kernel the SASS came from. The body is the lifted instruction stream.

A kernel that uses any construct isa.py does not implement is reported as a refusal with the
reason, never emitted partially translated.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import isa  # noqa: E402
import sassir  # noqa: E402
from ptxbuild import LiftError, PtxBuilder  # noqa: E402
from sassir import Kernel, Reg  # noqa: E402
from toolchain import ParamLayout, Toolchain, kernel_params, shared_size  # noqa: E402

PTX_VERSION = "8.5"


@dataclass
class LiftResult:
    kernel: str
    ptx: str = ""
    notes: list[str] = field(default_factory=list)
    error: str = ""
    instruction_count: int = 0
    translated: int = 0

    @property
    def ok(self) -> bool:
        return not self.error and bool(self.ptx)


def _param_alignment(size: int) -> int:
    for a in (16, 8, 4, 2):
        if size % a == 0:
            return a
    return 1


def _emit_params(b: PtxBuilder, kernel: str, layout: ParamLayout) -> list[str]:
    """Declare parameters as byte arrays and load each 4-byte chunk into a register."""
    decls, loads = [], []
    for p in layout.sorted_params():
        name = f"{kernel}_param_{p.ordinal}"
        decls.append(f"\t.param .align {_param_alignment(p.size)} .b8 {name}[{p.size}]")
        off = 0
        while off < p.size:
            remaining = p.size - off
            byte_offset = layout.cbank_base + p.offset + off
            reg = f"%pr{len(b.param_chunks)}"
            suffix = f"+{off}" if off else ""
            if remaining >= 4:
                loads.append(f"\tld.param.u32 {reg}, [{name}{suffix}];")
                b.param_chunks[byte_offset] = reg
                off += 4
            elif remaining >= 2:
                h = f"%ph{len(b.param_chunks)}"
                loads.append(f"\tld.param.u16 {h}, [{name}{suffix}];")
                loads.append(f"\tcvt.u32.u16 {reg}, {h};")
                b.param_chunks[byte_offset] = reg
                off += 2
            else:
                c = f"%pb{len(b.param_chunks)}"
                loads.append(f"\tld.param.u8 {c}, [{name}{suffix}];")
                loads.append(f"\tcvt.u32.u16 {reg}, {c};")
                b.param_chunks[byte_offset] = reg
                off += 1
    return decls + ["PARAMS_END"] + loads


# -- hardware-dependent refinement detection ------------------------------------------------

#: Single-precision opcodes that ptxas emits with a *directed* rounding mode only inside a
#: correctly-rounded divide / sqrt / reciprocal expansion. Round-to-nearest is the default
#: everywhere else, so an explicit .RM/.RP/.RZ here is the signature of such a sequence.
_DIRECTED_FP = {"FFMA", "FADD", "FMUL", "F2F", "I2F", "F2I"}
_DIRECTED_MODS = ("RM", "RP", "RZ")


def hardware_dependent_refinement(kernel: Kernel) -> str:
    """Detect a bit-exact refinement of a MUFU approximation, which cannot be lifted soundly.

    MUFU is the hardware's approximation unit. Its PTX counterparts (`rcp.approx.f32` and
    friends) are *defined* to be approximate, so lifting MUFU to them is the right mapping and
    the last bits legitimately differ between devices.

    ptxas also builds the correctly-rounded operations (`div.rn.f32`, `sqrt.rn.f32`,
    `__frcp_rn`) on top of MUFU, by refining the estimate and then bracketing the result with
    directed-rounding FFMAs to decide the final mantissa bit. That algorithm is only correct
    for an estimate whose error is within NVIDIA's documented bound: hand it a different
    device's approximation and it does not simply round differently, it returns a wrong answer.

    So a MUFU result reaching a directed-rounding float instruction makes the whole sequence
    hardware-dependent. This is a register taint analysis: seed the destinations of every MUFU,
    propagate through any instruction that reads a tainted register, and iterate to a fixpoint.
    Branches are ignored, which over-approximates the taint set -- the safe direction, since a
    false positive refuses a kernel and a false negative would ship unverified numerics.

    Returns a human-readable reason, or "" if the kernel is clear.
    """
    def regs(instr) -> list[int]:
        return [o.num for o in instr.operands if isinstance(o, Reg)]

    tainted: set[int] = set()
    for _ in range(len(kernel.instrs) + 1):
        before = len(tainted)
        for instr in kernel.instrs:
            srcs = regs(instr)
            if not srcs:
                continue
            dst = srcs[0] if isinstance(instr.operands[0], Reg) else None
            if instr.op == "MUFU":
                if dst is not None:
                    tainted.add(dst)
                continue
            # Reading a tainted register taints what this instruction defines. Operand 0 is
            # counted as a source too, which only ever widens the set.
            if dst is not None and any(r in tainted for r in srcs):
                tainted.add(dst)
        if len(tainted) == before:
            break
    if not tainted:
        return ""
    for instr in kernel.instrs:
        if instr.op not in _DIRECTED_FP or not instr.mod(*_DIRECTED_MODS):
            continue
        if any(r in tainted for r in regs(instr)):
            return (f"{instr.key} at 0x{instr.addr:x} rounds a value derived from MUFU with a "
                    "directed rounding mode. That is ptxas's correctly-rounded divide / sqrt / "
                    "reciprocal expansion, whose result depends on the exact bit pattern of "
                    "MUFU's approximation tables -- a property of the hardware that cannot be "
                    "modelled here. Refusing rather than emitting unverified numerics.")
    return ""


def lift_kernel(kernel: Kernel, layout: ParamLayout, arch: str = "sm_86",
                shared_bytes: int = 0) -> LiftResult:
    res = LiftResult(kernel.name, instruction_count=len(kernel.instrs))
    reason = hardware_dependent_refinement(kernel)
    if reason:
        res.error = reason
        return res
    b = PtxBuilder(kernel.name, layout)
    uses_shared = any(ins.op in ("LDS", "STS", "ATOMS", "LDSM") for ins in kernel.instrs)
    if uses_shared:
        if shared_bytes <= 0:
            res.error = ("kernel accesses shared memory but the cubin declares no "
                         ".nv.shared section size")
            return res
        b.shared_symbol = f"{kernel.name}_smem"
    chunks = _emit_params(b, kernel.name, layout)
    split = chunks.index("PARAMS_END")
    param_decls, param_loads = chunks[:split], chunks[split + 1:]

    index_to_labels: dict[int, list[str]] = {}
    for name, idx in kernel.labels.items():
        index_to_labels.setdefault(idx, []).append(name)

    # ptxas emits the correctly-rounded float divide, sqrt and reciprocal slow paths as local
    # subroutines in the same text section, called with CALL.REL.NOINC and returned from with
    # RET.REL.NODEC Rn `(base)`, where the caller had placed the return offset in Rn. They are
    # inlined here rather than translated as PTX functions: SASS's convention is a flat register
    # file, so the body needs no parameter marshalling, and giving each call site its own copy
    # removes the computed return address entirely.
    call_targets: dict[str, int] = {}
    for instr in kernel.instrs:
        if instr.op == "CALL":
            for op in instr.operands:
                if isinstance(op, sassir.Label):
                    if op.name not in kernel.labels:
                        res.error = (f"CALL to {op.name!r}, which this section does not define: "
                                     "cross-section calls are not implemented")
                        return res
                    call_targets[op.name] = kernel.labels[op.name]
    subroutine_starts = sorted(set(call_targets.values()))

    def subroutine_range(start: int) -> tuple[int, int]:
        """A subroutine runs from its label to the next subroutine label or the stream's end."""
        later = [s for s in subroutine_starts if s > start]
        return start, (later[0] if later else len(kernel.instrs))

    skip: set[int] = set()
    for start in subroutine_starts:
        lo, hi = subroutine_range(start)
        skip.update(range(lo, hi))

    instance = [0]

    def emit_range(lo: int, hi: int, depth: int) -> None:
        if depth > 4:
            raise LiftError("inlined subroutines nested more than 4 deep")
        for idx in range(lo, hi):
            instr = kernel.instrs[idx]
            for lbl in index_to_labels.get(idx, []):
                b.label(lbl)
            if instr.op == "NOP":
                continue
            if instr.op == "CALL":
                target = next((o.name for o in instr.operands if isinstance(o, sassir.Label)),
                              None)
                if target is None:
                    raise LiftError(f"CALL without a target label: {instr}")
                if instr.pred is not None and not instr.pred.is_true:
                    raise LiftError(f"predicated CALL is not implemented: {instr}")
                instance[0] += 1
                sub_lo, sub_hi = subroutine_range(kernel.labels[target])
                saved_prefix, saved_return = b.label_prefix, b.return_label
                b.label_prefix = f"{saved_prefix}in{instance[0]}_"
                cont = f"{b.label_prefix}ret"
                b.return_label = cont
                b.comment(f"inlined {target} (call site {instance[0]})")
                emit_range(sub_lo, sub_hi, depth + 1)
                b.body.append(cont + ":")
                b.label_prefix, b.return_label = saved_prefix, saved_return
                res.translated += 1
                continue
            before = len(b.body)
            isa.lift_instruction(b, instr)
            if len(b.body) > before:
                b.body.insert(before, f"\t// {instr}")
            res.translated += 1

    try:
        # the main body is everything that is not part of a subroutine
        idx = 0
        while idx < len(kernel.instrs):
            if idx in skip:
                idx += 1
                continue
            end = idx
            while end < len(kernel.instrs) and end not in skip:
                end += 1
            emit_range(idx, end, 0)
            idx = end
        for lbl in index_to_labels.get(len(kernel.instrs), []):
            b.label(lbl)
    except LiftError as e:
        res.error = str(e)
        res.notes = sorted(set(b.notes))
        return res
    if subroutine_starts:
        b.notes.append(f"{len(subroutine_starts)} local subroutine(s) inlined at "
                       f"{instance[0]} call site(s)")

    # Declarations are emitted last because the temporary counts are only known now.
    decls = []
    max_reg = max(b.used_regs, default=0) + 2
    decls.append(f"\t.reg .b32 %r<{max_reg}>;")
    if b.used_upairs:
        decls.append(f"\t.reg .b32 %ur<{max(b.used_upairs) + 2}>;")
    decls.append("\t.reg .pred %p<8>;")
    if b.used_upreds:
        decls.append(f"\t.reg .pred %upp<{max(b.used_upreds) + 2}>;")
    if b.shared_symbol:
        decls.append(f"\t.shared .align 16 .b8 {b.shared_symbol}[{shared_bytes}];")
    for kind, count in sorted(b._counts.items()):
        if count:
            decls.append(f"\t.reg .{_reg_type(kind)} %{kind}<{count}>;")
    n_chunks = len(b.param_chunks)
    if n_chunks:
        decls.append(f"\t.reg .b32 %pr<{n_chunks}>;")
        decls.append(f"\t.reg .b16 %ph<{n_chunks}>;")
        decls.append(f"\t.reg .b16 %pb<{n_chunks}>;")

    lines = [f"// Lifted from {arch} SASS by compat/sasslift (no NVIDIA source was used).",
             f".version {PTX_VERSION}", f".target {arch}", ".address_size 64", "",
             f".visible .entry {kernel.name}("]
    lines.append(",\n".join(param_decls))
    lines += [")", "{"]
    lines += decls + [""] + param_loads + [""] + b.body
    lines += [isa.EXIT_LABEL + ":", "\tret;", "}", ""]
    res.ptx = "\n".join(lines)
    res.notes = sorted(set(b.notes))
    return res


def _reg_type(kind: str) -> str:
    return {"f": "f32", "fd": "f64", "t": "b32", "rd": "b64", "q": "pred", "h": "b16",
            "c": "b16"}.get(kind, "b32")


def lift_sass(sass_text: str, params: dict[str, ParamLayout], arch: str = "sm_86",
              only: str | None = None, shared: dict[str, int] | None = None) -> list[LiftResult]:
    out = []
    for k in sassir.parse_sass(sass_text):
        if only and k.name != only:
            continue
        layout = params.get(k.name, ParamLayout())
        out.append(lift_kernel(k, layout, arch, (shared or {}).get(k.name, 0)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cu", help="CUDA source to compile, then lift")
    src.add_argument("--cubin", help="an existing cubin to lift")
    ap.add_argument("--kernel", default="", help="limit to one kernel")
    ap.add_argument("--arch", default="sm_86")
    ap.add_argument("--out", default="", help="write PTX here instead of stdout")
    ap.add_argument("--show-sass", action="store_true")
    a = ap.parse_args()
    tc = Toolchain()
    if a.cu:
        source = Path(a.cu).read_text()
        _, sass, cubin = tc.cu_to_sass(source, a.arch)
    else:
        cubin = Path(a.cubin).read_bytes()
        sass = tc.disassemble(cubin)
    if a.show_sass:
        print(sass)
    names = [k.name for k in sassir.parse_sass(sass)]
    shared = {n: shared_size(cubin, n) for n in names}
    results = lift_sass(sass, kernel_params(cubin), a.arch, a.kernel or None, shared)
    rc = 0
    for r in results:
        if r.ok:
            print(f"// {r.kernel}: {r.translated}/{r.instruction_count} instructions lifted",
                  file=sys.stderr)
            for n in r.notes:
                print(f"//   note: {n}", file=sys.stderr)
            if a.out:
                Path(a.out).write_text(r.ptx)
            else:
                print(r.ptx)
        else:
            print(f"{r.kernel}: REFUSED after {r.translated}/{r.instruction_count} "
                  f"instructions: {r.error}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
