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
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import isa  # noqa: E402
import sassir  # noqa: E402
from ptxbuild import LiftError, PtxBuilder  # noqa: E402
from sassir import RZ_NUM, Kernel, Pred, Reg  # noqa: E402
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


#: ptxas's slow-path routines for IEEE-exact float operations, recognised by name. Each returns
#: one correctly rounded result, which is unique, so a call can be replaced by the PTX
#: instruction with that meaning and the result is bit-exact on any GPU. The routines themselves
#: refine a MUFU estimate with directed-rounding steps tuned to NVIDIA's hardware, which is why
#: they are never translated instruction by instruction.
EXACT_SLOWPATHS = [
    (re.compile(r"__cuda_sm3x_div_rn_noftz_f32_slowpath$"), "div.rn.f32", 2),
    (re.compile(r"__cuda_sm20_rcp_rn_f32_slowpath$"), "rcp.rn.f32", 1),
    (re.compile(r"__cuda_sm20_sqrt_rn_f32_slowpath$"), "sqrt.rn.f32", 1),
]


@dataclass
class ExactCall:
    """A call to a recognised slow path, replaced by one exact PTX instruction."""
    op: str
    inputs: list[int]      # registers (reciprocal and sqrt); empty for division
    output: int
    #: For division: the FCHK that guards it. FCHK tests exactly the division's operands
    #: (registers, possibly negated, or a constant), so their values are saved there and the
    #: division is computed from them at the call.
    fchk: int | None = None
    #: For reciprocal and sqrt: the fast path's MUFU, the label where both paths join, and the
    #: register that holds the result there. The fast path refines NVIDIA's own MUFU estimate
    #: and rounds wrongly from any other estimate (even an exact one), so the exact value is
    #: written over its result at the join.
    mufu: int | None = None
    mufu_src: int | None = None   # the register the MUFU reads, which holds x at that point
    #: the MUFU's source operand itself, with any negation or absolute value: ptxas folds
    #: `__frcp_rn(-b)` into MUFU.RCP R0, -R5, so x is -R5, not R5
    mufu_operand: object = None
    join_label: str = ""
    join_reg: int | None = None


#: MUFU variant feeding each fast path
_FAST_MUFU = {"rcp.rn.f32": "RCP", "sqrt.rn.f32": "RSQ"}


def _fast_path_join(kernel: Kernel, call: int, ec: ExactCall, label: str) -> None:
    """Find the join label and register after a reciprocal or sqrt slow-path call, and the fast
    path's MUFU on the same input. Refuses any shape other than the one ptxas emits:
    CALL; [copy Rj <- result;] BRA join, with the fast path's MUFU reading the same register."""
    j = call + 1
    ec.join_reg = ec.output
    src = _copy_source(kernel.instrs[j]) if j < len(kernel.instrs) else None
    if src == ec.output:
        ec.join_reg = _reg_def_use(kernel.instrs[j])[0]
        j += 1
    bra = kernel.instrs[j] if j < len(kernel.instrs) else None
    if bra is None or bra.op != "BRA" or (bra.pred is not None and not bra.pred.is_true):
        raise LiftError(f"{label}: no branch to a join point after the call; this shape of "
                        "fast/slow path is not recognised")
    ec.join_label = next((o.name for o in bra.operands if isinstance(o, sassir.Label)), "")
    if ec.join_label not in kernel.labels:
        raise LiftError(f"{label}: join label {ec.join_label!r} not found")
    want = _FAST_MUFU[ec.op]
    # The fast block runs from just after that branch to the join label. Its estimate is a MUFU
    # inside it, or one before it whose result it reads before overwriting (ptxas hoists the
    # sqrt estimate above the range check).
    block = range(j + 1, kernel.labels[ec.join_label])
    # The fast block is entered by the guard branch that targets it, skipping the slow-path
    # call, so only writes on the way to that branch can clobber the estimate.
    entry_labels = {name for name, at in kernel.labels.items() if at == block.start}
    guard = next((g for g in range(call - 1, max(call - 48, -1), -1)
                  if kernel.instrs[g].op == "BRA"
                  and any(isinstance(o, sassir.Label) and o.name in entry_labels
                          for o in kernel.instrs[g].operands)), None)
    path_end = guard + 1 if guard is not None else block.start

    def feeds_block(n: int) -> bool:
        if n in block:
            return True
        # An estimate computed before the call must be on the path to it: an unconditional
        # branch, exit or return in between means it belongs to another path (the other side
        # of an `a ? __frcp_rn(x) : __frcp_rn(y)`).
        for m in range(n + 1, path_end):
            ins = kernel.instrs[m]
            if ins.op in ("BRA", "EXIT", "RET") and (ins.pred is None or ins.pred.is_true):
                return False
        dst = _reg_def_use(kernel.instrs[n])[0]
        if any(_reg_def_use(kernel.instrs[m])[0] == dst for m in range(n + 1, path_end)):
            return False
        for m in block:
            d, uses = _reg_def_use(kernel.instrs[m])
            if dst in uses:
                return True
            if d == dst:
                return False
        return False

    # The caller may copy the operand into the routine's input register just before the call
    # (`IMAD.MOV R2, RZ, RZ, R8; ... CALL`) while the fast path reads the original, so the
    # input's name is followed back through those copies.
    # Each name records whether it holds the input or its negation (`__frcp_rn(-b)` reaches
    # the slow path as FADD R2, -R5, -RZ while the fast path reads MUFU.RCP R0, -R5).
    names = {ec.inputs[0]: False}
    for n in range(call - 1, max(call - 8, -1), -1):
        dst = _reg_def_use(kernel.instrs[n])[0]
        if dst not in names:
            continue
        src, flip = _copy_source(kernel.instrs[n]), False
        if src is None:
            src, flip = _negated_copy_source(kernel.instrs[n]), True
        if src is not None and src not in names:
            names[src] = names[dst] != flip

    def reads_input(n: int) -> bool:
        """The MUFU's operand, with its own negation, is exactly the routine's input."""
        op = next((o for o in kernel.instrs[n].operands[1:] if isinstance(o, Reg)), None)
        return (op is not None and op.num in names and not op.absolute
                and op.neg == names[op.num])

    cands = [n for n in range(max(0, call - 48), block.stop) if kernel.instrs[n].op == "MUFU"
             and kernel.instrs[n].mod(want) and reads_input(n) and feeds_block(n)]
    if len(cands) != 1:
        raise LiftError(f"{label}: expected one MUFU.{want} on R{ec.inputs[0]} feeding the fast "
                        f"path, found {len(cands)}")
    ec.mufu = cands[0]
    ec.mufu_src = [o.num for o in kernel.instrs[ec.mufu].operands[1:] if isinstance(o, Reg)][0]
    ec.mufu_operand = next(o for o in kernel.instrs[ec.mufu].operands[1:] if isinstance(o, Reg))


#: Instructions whose outputs are predicates only: every register operand is a source.
_PRED_ONLY_DST = {"ISETP", "FSETP", "DSETP", "HSETP2", "PSETP", "PLOP3", "FCHK", "DCHK", "R2P",
                  "BRA", "EXIT", "RET", "BSSY", "BSYNC", "STG", "STS", "ST", "STL", "RED", "BAR"}


def _reg_def_use(instr) -> tuple[int | None, list[int]]:
    """Exact register definition and uses, for the slow-path interface analysis.

    `_def_use` is deliberately loose (it serves the conservative taint check); here a compare
    that reads a register must not be mistaken for one that writes it.
    """
    if instr.op in _PRED_ONLY_DST:
        return None, [o.num for o in instr.operands if isinstance(o, Reg) and o.num != RZ_NUM]
    dst, srcs = _def_use(instr)
    return dst, [r for r in srcs if r != RZ_NUM]


def _routine_inputs(kernel: Kernel, lo: int, hi: int) -> list[int]:
    """Registers a routine reads before writing, minus its return address.

    The return address arrives in a register and reaches RET directly or through moves; those
    registers are the calling convention, not data.
    """
    written: set[int] = set()
    live_in: list[int] = []
    ret_regs: set[int] = set()
    for instr in kernel.instrs[lo:hi]:
        if instr.op == "RET":
            ret_regs.update(o.num for o in instr.operands if isinstance(o, Reg))
            continue
        dst, srcs = _reg_def_use(instr)
        for r in srcs:
            if r not in written and r not in live_in:
                live_in.append(r)
        if dst is not None:
            written.add(dst)
    changed = True
    while changed:
        changed = False
        for instr in kernel.instrs[lo:hi]:
            dst = _reg_def_use(instr)[0]
            src = _copy_source(instr)
            if dst in ret_regs and src is not None and src not in ret_regs:
                ret_regs.add(src)
                changed = True
    return [r for r in live_in if r not in ret_regs]


def _reads_after(kernel: Kernel, start: int, candidates: set[int], limit: int = 96) -> list[int]:
    """Registers in `candidates` that the code after `start` reads before overwriting them,
    following unconditional branches. Used to find which register a slow path returns in."""
    idx, steps, written, reads = start, 0, set(), []
    while idx < len(kernel.instrs) and steps < limit:
        instr = kernel.instrs[idx]
        steps += 1
        if instr.op == "CALL":
            break               # the next call defines its own result registers
        dst, srcs = _reg_def_use(instr)
        for r in srcs:
            if r in candidates and r not in written and r not in reads:
                reads.append(r)
        if dst is not None:
            written.add(dst)
        if instr.op in ("EXIT", "RET"):
            break
        if instr.op == "BRA" and (instr.pred is None or instr.pred.is_true):
            target = next((o.name for o in instr.operands if isinstance(o, sassir.Label)), None)
            if target is None or target not in kernel.labels:
                break
            idx = kernel.labels[target]
            continue
        idx += 1
    return reads


def _copy_source(instr) -> int | None:
    """The register a plain register copy reads (MOV Rd, Rs or IMAD.MOV Rd, RZ, RZ, Rs)."""
    if instr.pred is not None and not instr.pred.is_true:
        return None
    if instr.op == "MOV" or (instr.op == "IMAD" and instr.mod("MOV")):
        srcs = _reg_def_use(instr)[1]
        consts = [o for o in instr.operands[1:] if not isinstance(o, Reg)]
        if len(srcs) == 1 and not consts:
            return srcs[0]
    return None


def _negated_copy_source(instr) -> int | None:
    """The register an exact negated copy reads: FADD Rd, -Rs, -RZ, which is how ptxas forms
    `-x` (adding -0 keeps the sign of a zero: -(+0) + -0 = -0, -(-0) + -0 = +0)."""
    if instr.op != "FADD" or instr.mods or (instr.pred is not None and not instr.pred.is_true):
        return None
    ops = instr.operands
    if (len(ops) == 3 and isinstance(ops[1], Reg) and ops[1].neg and not ops[1].absolute
            and not ops[1].sel and isinstance(ops[2], Reg) and ops[2].is_zero and ops[2].neg):
        return ops[1].num
    return None


def _guarding_fchk(kernel: Kernel, call: int, label: str) -> int:
    """The FCHK that guards a division slow-path call: the nearest one before it, with no other
    call in between, whose predicate a branch between them tests (`@!P0 BRA` around the call)."""
    fchk_at = None
    for j in range(call - 1, max(call - 64, -1), -1):
        if kernel.instrs[j].op == "CALL":
            break
        if kernel.instrs[j].op == "FCHK":
            fchk_at = j
            break
    if fchk_at is None:
        raise LiftError(f"{label}: no FCHK guards this call, so the division's operands are unknown")
    dst = next((o for o in kernel.instrs[fchk_at].operands if isinstance(o, Pred)), None)
    guarded = dst is not None and any(
        kernel.instrs[j].op == "BRA" and kernel.instrs[j].pred is not None
        and kernel.instrs[j].pred.num == dst.num for j in range(fchk_at + 1, call))
    if not guarded:
        raise LiftError(f"{label}: the nearest FCHK's predicate does not guard the call")
    if len([o for o in kernel.instrs[fchk_at].operands if not isinstance(o, Pred)]) != 2:
        raise LiftError(f"FCHK form not modelled: {kernel.instrs[fchk_at]}")
    return fchk_at


def recognise_exact_slowpaths(kernel: Kernel) -> tuple[dict[int, ExactCall], set[int]]:
    """Calls to recognised slow paths: {call index: ExactCall}, and the routines' instruction
    indices. Raises LiftError when a recognised routine's interface cannot be pinned down."""
    calls: dict[int, ExactCall] = {}
    starts = sorted({kernel.labels[o.name] for i in kernel.instrs if i.op == "CALL"
                     for o in i.operands if isinstance(o, sassir.Label) and o.name in kernel.labels})
    body: set[int] = set()
    for idx, instr in enumerate(kernel.instrs):
        if instr.op != "CALL":
            continue
        label = next((o.name for o in instr.operands if isinstance(o, sassir.Label)), None)
        spec = next(((op, n) for rx, op, n in EXACT_SLOWPATHS if label and rx.search(label)), None)
        if spec is None:
            continue
        op, n_inputs = spec
        lo = kernel.labels[label]
        later = [x for x in starts if x > lo]
        hi = later[0] if later else len(kernel.instrs)
        inputs = _routine_inputs(kernel, lo, hi)
        if not op.startswith("div") and len(inputs) != n_inputs:
            raise LiftError(f"{label}: expected {n_inputs} input register(s), found {inputs}")
        written = {d for d in (_reg_def_use(i)[0] for i in kernel.instrs[lo:hi])
                   if d is not None and d != RZ_NUM}
        outs = _reads_after(kernel, idx + 1, written)
        if len(outs) != 1:
            raise LiftError(f"{label}: cannot tell which register returns the result "
                            f"(the caller reads {outs} after the call)")
        ec = ExactCall(op, [] if op.startswith("div") else inputs, outs[0])
        if op.startswith("div"):
            ec.fchk = _guarding_fchk(kernel, idx, label)
        if op in _FAST_MUFU:
            _fast_path_join(kernel, idx, ec, label)
            body.add(ec.mufu)      # its estimate no longer reaches any result
        calls[idx] = ec
        body.update(range(lo, hi))
    return calls, body


def _taint_regs(op) -> list[int]:
    """Register numbers an operand covers, including the upper halves of 64- and 128-bit pairs."""
    if not isinstance(op, Reg) or op.num == RZ_NUM:
        return []
    return list(range(op.num, op.num + max(1, op.size // 32)))


def _flow_taint_hit(kernel: Kernel, exclude: set[int]):
    """Flow-sensitive version of the MUFU taint check, over the control-flow graph.

    A register is tainted at a point if a MUFU result can reach it there; writing it from
    untainted values clears the taint, and paths merge by union. This follows program order,
    so a register that is reused after an unrelated directed-rounding instruction (expf's
    round-to-integer step, `FFMA.RM`) no longer looks MUFU-derived. Returns the first
    directed-rounding instruction that reads a tainted register, or None.
    """
    n = len(kernel.instrs)
    succ: list[list[int]] = []
    for i, ins in enumerate(kernel.instrs):
        out = []
        cond = ins.pred is not None and not ins.pred.is_true
        if ins.op == "BRA":
            tgt = next((o.name for o in ins.operands if isinstance(o, sassir.Label)), None)
            if tgt in kernel.labels:
                out.append(kernel.labels[tgt])
            if cond and i + 1 < n:
                out.append(i + 1)
        elif ins.op in ("EXIT", "RET"):
            if cond and i + 1 < n:
                out.append(i + 1)
        elif i + 1 < n:
            out.append(i + 1)
        succ.append(out)
    state: list[set[int] | None] = [None] * n
    state[0] = set()
    work = [0]
    while work:
        i = work.pop()
        tainted = set(state[i])
        ins = kernel.instrs[i]
        if i not in exclude:
            dst_op = next((o for o in ins.operands if isinstance(o, Reg)), None) \
                if _reg_def_use(ins)[0] is not None else None
            dsts = _taint_regs(dst_op) if dst_op is not None else []
            srcs = [r for o in ins.operands[1 if dsts else 0:] for r in _taint_regs(o)]
            if ins.op in _DIRECTED_FP and ins.mod(*_DIRECTED_MODS) and tainted & set(srcs):
                return ins
            if ins.op == "MUFU" or tainted & set(srcs):
                tainted |= set(dsts)
            elif dsts and (ins.pred is None or ins.pred.is_true):
                tainted -= set(dsts)
        for j in succ[i]:
            if state[j] is None or not tainted <= state[j]:
                state[j] = tainted | (state[j] or set())
                work.append(j)
    return None


def hardware_dependent_refinement(kernel: Kernel, exclude: set[int] = frozenset()) -> str:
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

    calls_elsewhere = any(
        ins.op == "CALL" and i not in exclude for i, ins in enumerate(kernel.instrs)
        if not any(rx.search(next((o.name for o in ins.operands if isinstance(o, sassir.Label)),
                                  "")) for rx, _, _ in EXACT_SLOWPATHS))
    if not calls_elsewhere:
        hit = _flow_taint_hit(kernel, exclude)
        if hit is None:
            return ""
        return (f"{hit.key} at 0x{hit.addr:x} rounds a value derived from MUFU with a "
                "directed rounding mode: this is ptxas's correctly-rounded divide, sqrt or "
                "reciprocal sequence, whose result depends on the GPU's exact MUFU "
                "approximation. Not translated.")
    # Calls into routines that are inlined: keep the simpler flow-insensitive check, which
    # can over-report but not under-report.
    instrs = [ins for i, ins in enumerate(kernel.instrs) if i not in exclude]
    tainted: set[int] = set()
    for _ in range(len(instrs) + 1):
        before = len(tainted)
        for instr in instrs:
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
    for instr in instrs:
        if instr.op not in _DIRECTED_FP or not instr.mod(*_DIRECTED_MODS):
            continue
        if any(r in tainted for r in _def_use(instr)[1]):
            return (f"{instr.key} at 0x{instr.addr:x} rounds a value derived from MUFU with a "
                    "directed rounding mode: this is ptxas's correctly-rounded divide, sqrt or "
                    "reciprocal sequence, whose result depends on the GPU's exact MUFU "
                    "approximation. Not translated.")
    return ""


def hardware_sensitive_ops(kernel: Kernel, exclude: set[int] = frozenset()) -> list[str]:
    """The MUFU forms in a kernel. Their results depend on the GPU.

    For example `sqrtf` compiles to MUFU.RSQ plus an ordinary FFMA refinement, so there is
    nothing for `hardware_dependent_refinement` to refuse, but on a GPU with a different
    approximation the result can be a few ulp off. The differential test cannot see this,
    because the interpreter computes both `sqrt.rn.f32` and `rsqrt.approx.f32` exactly.

    Kernels containing MUFU are marked in the corpus, and the hardware harness compares their
    float outputs with a tolerance. Integer outputs are still compared exactly: integer division
    also uses MUFU.RCP but corrects the quotient exactly.
    """
    return sorted({i.key for n, i in enumerate(kernel.instrs) if i.op == "MUFU" and n not in exclude})

def _callees(kernel: Kernel, functions: dict[str, Kernel]) -> dict[str, Kernel]:
    """Every function outside the kernel's own section that it calls, directly or not."""
    out: dict[str, Kernel] = {}
    todo = [kernel]
    while todo:
        k = todo.pop()
        for instr in k.instrs:
            if instr.op != "CALL":
                continue
            for op in instr.operands:
                if isinstance(op, sassir.Label) and op.name not in k.labels:
                    if op.name not in functions:
                        raise LiftError(f"CALL to {op.name!r}, which this image does not define")
                    if op.name not in out:
                        out[op.name] = functions[op.name]
                        todo.append(functions[op.name])
    return out


def module_data_decls(module) -> list[str]:
    """Module-scope PTX for every __constant__ and __device__ variable of the image, under its
    own name and with its initial bytes, so that the host can still find it with
    cuModuleGetGlobal after translation (TensorRT reads a kernel's `_metadata` that way)."""
    if module is None:
        return []
    out = []
    for d in sorted(module.symbols.values(), key=lambda x: (x.section, x.offset)):
        space = ".const" if d.section == ".nv.constant3" else ".global"
        size = max(d.size, 1)
        init = "" if d.data is None else " = {" + ", ".join(str(x) for x in d.data) + "}"
        out.append(f".visible {space} .align {min(max(d.align, 1), 16)} .b8 {d.name}[{size}]{init};")
    return out


def _stack_below(kernel: Kernel, functions: dict[str, Kernel], frames: dict[str, int],
                 seen: tuple = ()) -> int:
    """Bytes of stack the deepest chain of calls out of `kernel` uses below its own frame."""
    deepest = 0
    for ins in kernel.instrs:
        if ins.op != "CALL":
            continue
        for op in ins.operands:
            if isinstance(op, sassir.Label) and op.name not in kernel.labels:
                if op.name in seen:
                    raise LiftError(f"recursive call to {op.name} is not implemented")
                callee = functions[op.name]
                deepest = max(deepest, frames.get(op.name, 0)
                              + _stack_below(callee, functions, frames, seen + (op.name,)))
    return deepest


def lift_kernel(kernel: Kernel, layout: ParamLayout, arch: str = "sm_86",
                shared_bytes: int = 0, local_bytes: int = 0,
                functions: dict[str, Kernel] | None = None,
                function_frames: dict[str, int] | None = None) -> LiftResult:
    """Lift one kernel. `functions` holds the other functions of the same image (their own
    .text sections), which the kernel may call with CALL.ABS; they are inlined at each call.
    `function_frames` gives their stack frame sizes (EIATTR_FRAME_SIZE)."""
    res = LiftResult(kernel.name, instruction_count=len(kernel.instrs))
    frames = function_frames or {}
    try:
        callees = _callees(kernel, functions or {})
        callee_stack = _stack_below(kernel, functions or {}, frames)
    except LiftError as e:
        res.error = str(e)
        return res
    for name, fn in callees.items():
        if any(ins.op in ("LDL", "STL") for ins in fn.instrs) and frames.get(name, 0) <= 0:
            res.error = (f"called function {name} uses local memory but the image gives no "
                         "frame size for it")
            return res
        why = hardware_dependent_refinement(fn, set())
        if why:
            res.error = f"in called function {name}: {why}"
            return res
    every_instr = list(kernel.instrs) + [ins for fn in callees.values() for ins in fn.instrs]
    try:
        exact_calls, exact_body = recognise_exact_slowpaths(kernel)
    except LiftError as e:
        res.error = str(e)
        return res
    reason = hardware_dependent_refinement(kernel, exact_body)
    if reason:
        res.error = reason
        return res
    res.device_specific = hardware_sensitive_ops(kernel, exact_body)
    for fn in callees.values():
        res.device_specific = sorted(set(res.device_specific) | set(hardware_sensitive_ops(fn, set())))
    b = PtxBuilder(kernel.name, layout)
    # FCHK picks a division's slow path. With the slow path now an exact div.rn, always taking
    # it is correct, which removes the need to know FCHK's undocumented condition.
    b.fchk_takes_slow_path = any(c.op.startswith("div") for c in exact_calls.values())
    uses_shared = any(ins.op in ("LDS", "STS", "ATOMS", "LDSM", "LDGSTS") for ins in every_instr)
    if uses_shared:
        # With no static size in the cubin, the only shared memory the kernel can reach is the
        # dynamic allocation its launch supplies (extern __shared__), which starts at offset 0
        # of the shared window, exactly where a PTX `.extern .shared` array starts.
        b.shared_symbol = f"{kernel.name}_smem"
    if any(ins.op in ("LDL", "STL") for ins in kernel.instrs) and local_bytes <= 0:
        res.error = ("kernel accesses local memory but the cubin reports no frame size "
                     "(EIATTR_FRAME_SIZE) for it, so the frame's extent is unknown")
        return res
    if local_bytes > 0 or callee_stack > 0:
        # Called functions' frames sit below the kernel's on the stack: the stack pointer
        # starts at the top of one array holding both (see PtxBuilder.local_address).
        b.local_symbol = f"{kernel.name}_frame"
        b.local_bytes = local_bytes + callee_stack
    try:
        chunks = _emit_params(b, kernel.name, layout)
    except LiftError as e:
        # Report every LiftError on the result rather than raising, so callers that lift many
        # kernels (export_corpus.py, fuzz.py) can record the refusal and continue.
        res.error = str(e)
        return res
    split = chunks.index("PARAMS_END")
    param_decls, param_loads = chunks[:split], chunks[split + 1:]
    # A kernel that indexes constant bank 0 with a register (LDC c[0x0][Rn+off]) gets a .local
    # copy of its whole parameter block at entry, filled from the parameter chunks already
    # loaded. The address is not always inside one known parameter: TensorRT's implicit-GEMM
    # kernels read bank offsets from a table in global memory and use them as c[0x0][Rn].
    indexed_decls: list[str] = []
    if any(isinstance(op, sassir.ConstIdx) for instr in every_instr for op in instr.operands):
        if layout is None or not layout.sorted_params():
            res.error = "the kernel indexes constant bank 0 but has no parameters to copy"
            return res
        total = max(q.offset + q.size for q in layout.sorted_params())
        sym = f"{kernel.name}_pblock"
        b.indexed_block = (sym, (total + 3) // 4 * 4)
        indexed_decls.append(f"\t.local .align 16 .b8 {sym}[{b.indexed_block[1]}];")
        for off in range(0, b.indexed_block[1], 4):
            reg = b.param_chunks.get(layout.cbank_base + off)
            inside = any(q.offset <= off < q.offset + q.size for q in layout.sorted_params())
            if reg is None and inside:
                res.error = f"the parameter block is indexed but its bytes at {off} are not loaded"
                return res
            param_loads.append(f"\tst.local.b32 [{sym}+{off}], {reg if reg else 0};")

    class Fn:
        """One function's instructions with its labels and its own local subroutines.

        ptxas emits the correctly-rounded float divide, sqrt and reciprocal slow paths as local
        subroutines in the same text section, called with CALL.REL.NOINC and returned from with
        RET.REL.NODEC Rn `(base)`, where the caller had placed the return offset in Rn. They are
        inlined rather than translated as PTX functions: SASS's convention is a flat register
        file, so the body needs no parameter marshalling, and giving each call site its own copy
        removes the computed return address entirely. Calls to other sections' functions
        (CALL.ABS) are inlined the same way."""

        def __init__(self, k: Kernel):
            self.k = k
            self.index_to_labels: dict[int, list[str]] = {}
            for name, idx in k.labels.items():
                self.index_to_labels.setdefault(idx, []).append(name)
            targets = {op.name for ins in k.instrs if ins.op == "CALL"
                       for op in ins.operands if isinstance(op, sassir.Label) and op.name in k.labels}
            self.starts = sorted({k.labels[t] for t in targets})
            self.skip: set[int] = set()
            for start in self.starts:
                lo, hi = self.subroutine_range(start)
                self.skip.update(range(lo, hi))

        def subroutine_range(self, start: int) -> tuple[int, int]:
            """A subroutine runs from its label to the next subroutine label or the end."""
            later = [x for x in self.starts if x > start]
            return start, (later[0] if later else len(self.k.instrs))

        def runs(self):
            """The function's own body: maximal index ranges outside its subroutines."""
            idx = 0
            while idx < len(self.k.instrs):
                if idx in self.skip:
                    idx += 1
                    continue
                end = idx
                while end < len(self.k.instrs) and end not in self.skip:
                    end += 1
                yield idx, end
                idx = end

    main = Fn(kernel)
    fns = {name: Fn(k) for name, k in callees.items()}
    subroutine_starts = main.starts

    instance = [0]
    # reciprocal and sqrt constructs: input saved at the fast MUFU and at the call, exact value
    # written at the join label
    joins: dict[str, list[ExactCall]] = {}
    save_at: dict[int, ExactCall] = {}
    saved: dict[int, str] = {}
    fchk_save: dict[int, ExactCall] = {}
    div_operands: dict[int, tuple[str, str]] = {}
    for ec in exact_calls.values():
        if ec.mufu is not None:
            joins.setdefault(ec.join_label, []).append(ec)
            save_at[ec.mufu] = ec
            saved[id(ec)] = b.tmp_b32()
        if ec.fchk is not None:
            fchk_save[ec.fchk] = ec
            div_operands[id(ec)] = (b.tmp_f32(), b.tmp_f32())

    def inline(target_fn: "Fn", lo: int, hi: int | None, depth: int, ret: tuple | None,
               what: str, entry: dict | None = None) -> None:
        """Emit [lo, hi) of target_fn (its whole body when hi is None) as this call's own copy,
        with RET branching to the instruction after the call."""
        instance[0] += 1
        if ret is not None and len(ret) == 3:
            # the return address this call passes, as a token the callee must return through
            ret = (ret[0], ret[1], ("return address of call", instance[0]))
            entry = {ret[0]: ret[2] + ("lo",), ret[0] + 1: ret[2] + ("hi",)}
        saved_prefix, saved_return, saved_check = b.label_prefix, b.return_label, b.return_check
        b.label_prefix = f"{saved_prefix}in{instance[0]}_"
        cont = f"{b.label_prefix}ret"
        b.return_label, b.return_check = cont, ret
        b.comment(f"inlined {what} (call site {instance[0]})")
        if hi is None:
            for run_lo, run_hi in target_fn.runs():
                emit_range(target_fn, run_lo, run_hi, depth + 1, entry)
        else:
            emit_range(target_fn, lo, hi, depth + 1, entry)
        b.body.append(cont + ":")
        b.label_prefix, b.return_label, b.return_check = saved_prefix, saved_return, saved_check

    def clobbers(instrs, regs: tuple[int, ...]):
        """The first instruction that writes one of `regs` (operand 0, other than stores)."""
        return next((x for x in instrs
                     if x.operands and isinstance(x.operands[0], Reg) and x.operands[0].num in regs
                     and x.op not in ("RET", "STG", "STS", "STL", "ST", "RED", "ATOM")), None)

    def emit_range(fn: "Fn", lo: int, hi: int, depth: int, entry: dict | None = None) -> None:
        if depth > 4:
            raise LiftError("inlined subroutines nested more than 4 deep")
        lepc = None  # (register, return offset) captured by an LEPC for the next CALL
        # Registers holding half of a code address, tracked instead of computed: a return
        # address set up for a call (MOV Rn, 32@lo((sym + label@srel))), or the one this
        # function was called with. Only calls, returns, copies and stack spills may use them.
        code_addr: dict[int, object] = dict(entry or {})
        spilled: dict[tuple[int, int], object] = {}   # (stack-pointer epoch, offset) -> value
        sp_epoch = 0
        is_main = fn is main
        k = fn.k
        for idx in range(lo, hi):
            instr = k.instrs[idx]
            for lbl in fn.index_to_labels.get(idx, []):
                b.label(lbl)
                for ec in (joins.get(lbl, []) if is_main else []):
                    t = b.tmp_f32()
                    b.comment(f"exact {ec.op} at the join of its fast and slow paths")
                    b.emit(f"mov.b32 {t}, {saved[id(ec)]};")
                    r = b.tmp_f32()
                    b.emit(f"{ec.op} {r}, {t};")
                    b.write_b32(Reg(ec.join_reg), r)
            if is_main and idx in fchk_save:
                # the division's operands, exactly as FCHK tests them
                ec = fchk_save[idx]
                vals = [o for o in instr.operands if not isinstance(o, Pred)]
                for tmp, val in zip(div_operands[id(ec)], vals):
                    b.emit(f"mov.f32 {tmp}, {b.read_f32(val)};")
            if is_main and idx in save_at:
                # x as the fast path's MUFU sees it, which may be in a different register from
                # the one the slow-path call is given
                ec = save_at[idx]
                b.emit(f"mov.b32 {saved[id(ec)]}, {b.read_f32(ec.mufu_operand)};")
            if instr.op == "NOP":
                continue
            if (instr.op in ("MOV", "IMAD.MOV") and len(instr.operands) == 2
                    and isinstance(instr.operands[1], sassir.Reloc)
                    and isinstance(instr.operands[0], Reg)
                    and (instr.pred is None or instr.pred.is_true)):
                code_addr[instr.operands[0].num] = instr.operands[1]
                continue
            ops = instr.operands
            plain = instr.pred is None or instr.pred.is_true
            if (instr.op == "STL" and plain and not instr.mods and len(ops) == 2
                    and isinstance(ops[1], Reg) and ops[1].num in code_addr
                    and isinstance(ops[0], sassir.Mem) and ops[0].base is not None
                    and ops[0].base.num == 1 and ops[0].ureg is None):
                spilled[(sp_epoch, ops[0].offset)] = code_addr[ops[1].num]
                continue
            if (instr.op == "LDL" and plain and not instr.mods and len(ops) == 2
                    and isinstance(ops[0], Reg) and isinstance(ops[1], sassir.Mem)
                    and ops[1].base is not None and ops[1].base.num == 1 and ops[1].ureg is None
                    and (sp_epoch, ops[1].offset) in spilled):
                code_addr[ops[0].num] = spilled[(sp_epoch, ops[1].offset)]
                continue
            if (instr.op in ("MOV", "IMAD.MOV") and plain and len(ops) == 2
                    and isinstance(ops[0], Reg) and isinstance(ops[1], Reg)
                    and ops[1].num in code_addr and not ops[1].sel):
                code_addr[ops[0].num] = code_addr[ops[1].num]
                continue
            if instr.op == "RET" and instr.mod("ABS") and b.return_check and len(b.return_check) == 3:
                reg, _off, token = b.return_check
                if (code_addr.get(reg) != token + ("lo",)
                        or code_addr.get(reg + 1) != token + ("hi",)):
                    raise LiftError(f"{instr}: R{reg} no longer holds the return address this "
                                    "function was called with")
            if code_addr:
                read = [o.num for o in instr.operands[1:] if isinstance(o, Reg)]
                if instr.op == "RET":
                    read = []
                hit = [r for r in read if r in code_addr]
                if hit:
                    raise LiftError(f"{instr} reads R{hit[0]}, which holds a code address "
                                    f"({code_addr[hit[0]]}); only a call's return is modelled")
                if instr.operands and isinstance(instr.operands[0], Reg):
                    code_addr.pop(instr.operands[0].num, None)
            if instr.operands and isinstance(instr.operands[0], Reg) and instr.operands[0].num == 1:
                sp_epoch += 1   # the stack pointer moved: earlier spill slots are not addressable
            if any(isinstance(o, sassir.Reloc) for o in instr.operands):
                raise LiftError(f"{instr}: relocated operands are only modelled as a call's "
                                "return address")
            if instr.op == "LEPC":
                # LEPC Rn; CALL.REL.NOINC sub ... RET.ABS.NODEC Rn off: the subroutine returns
                # to the LEPC's own address plus off. Inlining gives the call its own
                # continuation, so the address itself is never needed, and is not modelled.
                nxt = k.instrs[idx + 1] if idx + 1 < hi else None
                dst = instr.operands[0] if instr.operands else None
                if (nxt is None or nxt.op != "CALL" or not isinstance(dst, Reg)
                        or (instr.pred is not None and not instr.pred.is_true)
                        or (nxt.pred is not None and not nxt.pred.is_true)):
                    raise LiftError(f"{instr}: LEPC other than as the return address of the "
                                    "call that follows it is not implemented")
                ret_addr = k.instrs[idx + 2].addr if idx + 2 < len(k.instrs) else None
                lepc = (dst.num, None if ret_addr is None else ret_addr - instr.addr)
                continue
            if instr.op == "CALL":
                target = next((o.name for o in instr.operands if isinstance(o, sassir.Label)),
                              None)
                if target is None:
                    raise LiftError(f"CALL without a target label: {instr}")
                skip = None
                if instr.pred is not None and not instr.pred.is_true:
                    if instr.pred.num == 7 and instr.pred.negated:
                        continue  # @!PT never calls
                    # @P CALL: branch around this call's inlined copy when P is false
                    instance[0] += 1
                    skip = f"{b.label_prefix}nocall{instance[0]}"
                    inverse = b.read_pred(Pred(instr.pred.num, not instr.pred.negated, instr.pred.uniform))
                    b.emit(f"@{inverse} bra {skip};")
                if target not in k.labels:
                    # a function in another section: CALL.ABS.NOINC, with the return address
                    # (the label of the next instruction) in a register pair as two relocations
                    if not instr.mod("ABS"):
                        raise LiftError(f"{instr}: only absolute calls reach other sections")
                    after = fn.index_to_labels.get(idx + 1, [])
                    ret_reg = next((r for r, rel in code_addr.items()
                                    if isinstance(rel, sassir.Reloc) and rel.half == "lo"
                                    and rel.symbol == k.name and rel.label in after
                                    and code_addr.get(r + 1) == sassir.Reloc("hi", k.name, rel.label)),
                                   None)
                    if ret_reg is None:
                        raise LiftError(f"{instr}: no register pair holds the address of the "
                                        "instruction after the call")
                    code_addr.pop(ret_reg)
                    code_addr.pop(ret_reg + 1)
                    inline(fns[target], 0, None, depth, (ret_reg, 0, None), target)
                    res.translated += 1
                    if skip:
                        b.body.append(skip + ":")
                    continue
                if is_main and idx in exact_calls:
                    ec = exact_calls[idx]
                    if ec.mufu is not None:
                        b.emit(f"mov.b32 {saved[id(ec)]}, {b.read_b32(Reg(ec.inputs[0]))};")
                    vals = (list(div_operands[id(ec)]) if ec.fchk is not None
                            else [b.read_f32(Reg(r)) for r in ec.inputs])
                    t = b.tmp_f32()
                    b.comment(f"{target} replaced by its exact meaning")
                    b.emit(f"{ec.op} {t}, {', '.join(vals)};")
                    b.write_b32(Reg(ec.output), t)
                    b.notes.append(f"{ec.op}: ptxas slow path replaced by the exact PTX instruction")
                    res.translated += 1
                    if skip:
                        b.body.append(skip + ":")
                    continue
                sub_lo, sub_hi = fn.subroutine_range(k.labels[target])
                if lepc is not None:
                    clobber = clobbers(k.instrs[sub_lo:sub_hi], (lepc[0], lepc[0] + 1))
                    if clobber is not None:
                        raise LiftError(f"{target} overwrites R{lepc[0]}, the return address "
                                        f"its caller's LEPC put there ({clobber})")
                ret, lepc = lepc, None
                inline(fn, sub_lo, sub_hi, depth, ret, target)
                res.translated += 1
                if skip:
                    b.body.append(skip + ":")
                continue
            before = len(b.body)
            isa.lift_instruction(b, instr)
            if len(b.body) > before:
                b.body.insert(before, f"\t// {instr}")
            res.translated += 1

    try:
        # the main body is everything that is not part of a subroutine
        for lo, hi in main.runs():
            emit_range(main, lo, hi, 0)
        for lbl in main.index_to_labels.get(len(kernel.instrs), []):
            b.label(lbl)
    except LiftError as e:
        res.error = str(e)
        res.notes = sorted(set(b.notes))
        return res
    if subroutine_starts or callees:
        b.notes.append(f"{len(subroutine_starts)} local subroutine(s) and {len(callees)} "
                       f"function(s) from other sections inlined at {instance[0]} call site(s)")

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
    module_decls: list[str] = module_data_decls(getattr(layout, "module", None))
    if b.shared_symbol and shared_bytes <= 0:
        # PTX allows `.extern` only at module scope.
        module_decls.append(f".extern .shared .align 16 .b8 {b.shared_symbol}[];")
    decls += indexed_decls
    if b.local_symbol:
        # Aligned to 16 to match what NVIDIA's own PTX declares for __local_depot, so a
        # `.128` store lifted from STL.128 keeps the alignment ptxas assumed.
        decls.append(f"\t.local .align 16 .b8 {b.local_symbol}[{b.local_bytes}];")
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
