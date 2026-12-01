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
from sassir import Kernel, Pred, Reg  # noqa: E402
from toolchain import ParamLayout, Toolchain, kernel_params, frame_size, shared_size  # noqa: E402

PTX_VERSION = "8.5"


@dataclass
class LiftResult:
    kernel: str
    ptx: str = ""
    notes: list[str] = field(default_factory=list)
    error: str = ""
    instruction_count: int = 0
    translated: int = 0
    #: Opcodes whose *last bits* are a property of the device, so a bit-exact comparison
    #: against NVIDIA reference values is not a fair test of this translation on other
    #: hardware. Set by `hardware_sensitive_ops`; carried into the corpus manifest so the
    #: hardware harness compares those kernels with a tolerance instead of exactly.
    device_specific: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.error and bool(self.ptx)


def _param_alignment(size: int, offset: int = 0) -> int:
    """The alignment to declare a parameter with, so that PTX's packing puts it where the cubin
    says it is. Both its size and its recorded offset must be multiples: a struct of two ints is
    8 bytes but only 4-aligned, and may sit at offset 4."""
    for a in (16, 8, 4, 2):
        if size % a == 0 and offset % a == 0:
            return a
    return 1


def _emit_params(b: PtxBuilder, kernel: str, layout: ParamLayout) -> list[str]:
    """Declare parameters as byte arrays and load each 4-byte chunk into a register."""
    if layout is None:
        # The cubin carried no parameter information for this kernel, so the layout of the
        # constant bank is unknown and any parameter read would be a guess. Refuse by name
        # rather than failing with an AttributeError part-way through a corpus run.
        raise LiftError(
            f"{kernel}: the cubin declares no parameter layout (.nv.info is missing its "
            "EIATTR_KPARAM_INFO entries), so the constant-bank offsets of the kernel's "
            "arguments are unknown and cannot be reconstructed")
    decls, loads = [], []
    for p in layout.sorted_params():
        name = f"{kernel}_param_{p.ordinal}"
        decls.append(f"\t.param .align {_param_alignment(p.size, p.offset)} .b8 {name}[{p.size}]")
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

#: Float arithmetic that ptxas only emits with a directed rounding mode (.RM/.RP/.RZ) inside
#: the correctly-rounded divide, sqrt and reciprocal sequences.
#:
#: I2F and F2I are not included. Integer division also starts from a MUFU.RCP estimate, but
#: it corrects the quotient exactly with integer arithmetic, so the result does not depend on
#: the estimate's bits. The fuzzer checks integer division against NVIDIA's PTX and NumPy.
_DIRECTED_FP = {"FFMA", "FADD", "FMUL", "F2F", "DADD", "DFMA", "DMUL"}
_DIRECTED_MODS = ("RM", "RP", "RZ")


def _def_use(instr) -> tuple[int | None, list[int]]:
    """(destination register, source registers) for one instruction.

    The destination is not counted as a source. Otherwise an instruction that only writes a
    register would look like it reads it, and taint would spread backwards through register
    reuse (this wrongly flagged integer division, where I2F.RP writes a register that a later
    MUFU.RCP reuses).
    """
    ops = list(instr.operands)
    # LOP3, SHFL and VOTE put their predicate output first, with the register destination
    # second, so skip a leading predicate rather than losing the definition.
    at = 0
    while at < len(ops) and not isinstance(ops[at], Reg):
        if not isinstance(ops[at], Pred):
            break
        at += 1
    rs = [o.num for o in ops if isinstance(o, Reg)]
    if at < len(ops) and isinstance(ops[at], Reg):
        dst = ops[at].num
        return dst, [o.num for o in ops[at + 1:] if isinstance(o, Reg)]
    return None, rs


def hardware_dependent_refinement(kernel: Kernel) -> str:
    """Find a correctly-rounded sequence built on a MUFU estimate, which cannot be lifted.

    MUFU maps to PTX `.approx` instructions, which are approximate by definition, so lifting
    MUFU on its own is fine. But ptxas builds `div.rn.f32`, `sqrt.rn.f32` and `__frcp_rn` by
    refining a MUFU estimate and then using directed-rounding FFMAs to choose the last bit.
    That only works for an estimate within NVIDIA's error bound; with another GPU's estimate
    the result can be wrong, not just rounded differently.

    The check is a register taint analysis: every MUFU destination is tainted, taint spreads to
    anything computed from a tainted register, and the loop runs to a fixpoint. Branches are
    ignored, so the analysis can over-report (refusing a kernel) but not under-report.

    Returns the reason as text, or "" if the kernel has no such sequence.
    """

    tainted: set[int] = set()
    for _ in range(len(kernel.instrs) + 1):
        before = len(tainted)
        for instr in kernel.instrs:
            dst, srcs = _def_use(instr)
            if dst is None:
                continue
            if instr.op == "MUFU":
                tainted.add(dst)
            elif any(r in tainted for r in srcs):
                # Reading a tainted register taints what this instruction defines.
                tainted.add(dst)
        if len(tainted) == before:
            break
    if not tainted:
        return ""
    for instr in kernel.instrs:
        if instr.op not in _DIRECTED_FP or not instr.mod(*_DIRECTED_MODS):
            continue
        if any(r in tainted for r in _def_use(instr)[1]):
            return (f"{instr.key} at 0x{instr.addr:x} rounds a value derived from MUFU with a "
                    "directed rounding mode: this is ptxas's correctly-rounded divide, sqrt or "
                    "reciprocal sequence, whose result depends on the GPU's exact MUFU "
                    "approximation. Not translated.")
    return ""


def hardware_sensitive_ops(kernel: Kernel) -> list[str]:
    """The MUFU forms in a kernel. Their results depend on the GPU.

    For example `sqrtf` compiles to MUFU.RSQ plus an ordinary FFMA refinement, so there is
    nothing for `hardware_dependent_refinement` to refuse, but on a GPU with a different
    approximation the result can be a few ulp off. The differential test cannot see this,
    because the interpreter computes both `sqrt.rn.f32` and `rsqrt.approx.f32` exactly.

    Kernels containing MUFU are marked in the corpus, and the hardware harness compares their
    float outputs with a tolerance. Integer outputs are still compared exactly: integer division
    also uses MUFU.RCP but corrects the quotient exactly.
    """
    return sorted({i.key for i in kernel.instrs if i.op == "MUFU"})

def lift_kernel(kernel: Kernel, layout: ParamLayout, arch: str = "sm_86",
                shared_bytes: int = 0, local_bytes: int = 0) -> LiftResult:
    res = LiftResult(kernel.name, instruction_count=len(kernel.instrs))
    reason = hardware_dependent_refinement(kernel)
    if reason:
        res.error = reason
        return res
    res.device_specific = hardware_sensitive_ops(kernel)
    b = PtxBuilder(kernel.name, layout)
    uses_shared = any(ins.op in ("LDS", "STS", "ATOMS", "LDSM") for ins in kernel.instrs)
    if uses_shared:
        # With no static size in the cubin, the only shared memory the kernel can reach is the
        # dynamic allocation its launch supplies (extern __shared__), which starts at offset 0
        # of the shared window, exactly where a PTX `.extern .shared` array starts.
        b.shared_symbol = f"{kernel.name}_smem"
    if any(ins.op in ("LDL", "STL") for ins in kernel.instrs):
        if local_bytes <= 0:
            res.error = ("kernel accesses local memory but the cubin reports no frame size "
                         "(EIATTR_FRAME_SIZE) for it, so the frame's extent is unknown")
            return res
        b.local_symbol = f"{kernel.name}_frame"
        b.local_bytes = local_bytes
    try:
        chunks = _emit_params(b, kernel.name, layout)
    except LiftError as e:
        # Report every LiftError on the result rather than raising, so callers that lift many
        # kernels (export_corpus.py, fuzz.py) can record the refusal and continue.
        res.error = str(e)
        return res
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
    if b.shared_symbol and shared_bytes > 0:
        decls.append(f"\t.shared .align 16 .b8 {b.shared_symbol}[{shared_bytes}];")
    module_decls: list[str] = []
    if b.shared_symbol and shared_bytes <= 0:
        # PTX allows `.extern` only at module scope.
        module_decls.append(f".extern .shared .align 16 .b8 {b.shared_symbol}[];")
    if b.local_symbol:
        # Aligned to 16 to match what NVIDIA's own PTX declares for __local_depot, so a
        # `.128` store lifted from STL.128 keeps the alignment ptxas assumed.
        decls.append(f"\t.local .align 16 .b8 {b.local_symbol}[{local_bytes}];")
    for kind, count in sorted(b._counts.items()):
        if count:
            decls.append(f"\t.reg .{_reg_type(kind)} %{kind}<{count}>;")
    n_chunks = len(b.param_chunks)
    if n_chunks:
        decls.append(f"\t.reg .b32 %pr<{n_chunks}>;")
        decls.append(f"\t.reg .b16 %ph<{n_chunks}>;")
        decls.append(f"\t.reg .b16 %pb<{n_chunks}>;")

    lines = [f"// Lifted from {arch} SASS by compat/sasslift (no NVIDIA source was used).",
             f".version {PTX_VERSION}", f".target {arch}", ".address_size 64", ""]
    if module_decls:
        lines += module_decls + [""]
    lines.append(f".visible .entry {kernel.name}(")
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
              only: str | None = None, shared: dict[str, int] | None = None,
              local: dict[str, int] | None = None) -> list[LiftResult]:
    out = []
    for k in sassir.parse_sass(sass_text):
        if only and k.name != only:
            continue
        layout = params.get(k.name, ParamLayout())
        out.append(lift_kernel(k, layout, arch, (shared or {}).get(k.name, 0),
                               (local or {}).get(k.name, 0)))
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
    ap.add_argument("--peephole", action="store_true",
                    help="shrink the PTX with compat/sasslift/peephole.py (about 7%% fewer "
                         "lines; measured to make no difference to ZLUDA's compile time, so "
                         "it is off by default; see peephole.py --measure)")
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
    local = {n: frame_size(cubin, n) for n in names}
    results = lift_sass(sass, kernel_params(cubin), a.arch, a.kernel or None, shared, local)
    rc = 0
    for r in results:
        if r.ok:
            print(f"// {r.kernel}: {r.translated}/{r.instruction_count} instructions lifted",
                  file=sys.stderr)
            if a.peephole:
                import peephole
                r.ptx, stats = peephole.optimise(r.ptx)
                print(f"//   peephole: {stats['forwarded']} moves forwarded, "
                      f"{stats['dead_removed']} dead instructions removed", file=sys.stderr)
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
