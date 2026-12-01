"""Differential validation of the lifter, without a GPU.

For every self-authored kernel in testkernels.py:

    kernel.cu --nvrtc--> NVIDIA's PTX --ptxas--> cubin --nvdisasm--> SASS --lift--> lifted PTX

then both PTX programs are executed by ptxinterp on identical inputs in identical memory images
and their output buffers compared byte for byte. The same outputs are compared against a NumPy
model of the kernel, so a failure can be attributed:

  * lifted == nvidia, both == model          -> the lift is correct
  * lifted == nvidia, both != model          -> the model (or a test assumption) is wrong
  * lifted != nvidia                         -> the lift is wrong, and the differing bytes say where
  * lifted PTX does not assemble             -> the lift produced invalid PTX
  * refused                                  -> an instruction form the lifter does not implement

    python compat/sasslift/validate.py                 # the whole corpus
    python compat/sasslift/validate.py --only int_ops --verbose
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lift  # noqa: E402
import ptxinterp  # noqa: E402
import ptx_rewrite  # noqa: E402
import sassir  # noqa: E402
import testkernels  # noqa: E402
from toolchain import Toolchain, kernel_params, frame_size, shared_size  # noqa: E402

DTYPE = {"float32": np.float32, "int32": np.int32, "uint32": np.uint32, "int64": np.int64,
         "float16": np.float16}


def make_inputs(spec: testkernels.KernelSpec) -> dict[str, np.ndarray]:
    supplied = spec.extra.get("inputs")
    if supplied is not None:
        out = dict(supplied)
        for b in spec.buffers():
            if b.out and b.name not in out:
                per = spec.extra.get("elements_per_thread", 1)
                out[b.name] = np.zeros(spec.n * per, dtype=DTYPE[b.dtype])
        return out
    rng = np.random.default_rng(spec.seed)
    per_thread = spec.extra.get("elements_per_thread", 1)
    out = {}
    for b in spec.buffers():
        count = spec.extra.get("base_elements") if b.name == "base" else spec.n * per_thread
        dt = DTYPE[b.dtype]
        if b.out:
            out[b.name] = np.zeros(count, dtype=dt)
        elif dt == np.float32:
            out[b.name] = rng.uniform(-8, 8, count).astype(np.float32)
        elif dt == np.float16:
            out[b.name] = rng.uniform(-4, 4, count).astype(np.float16)
        elif dt == np.int32:
            out[b.name] = rng.integers(-5000, 5000, count, dtype=np.int32)
        else:
            out[b.name] = rng.integers(0, 2 ** 32, count, dtype=np.uint32)
    return out


def build_memory(spec: testkernels.KernelSpec, inputs: dict[str, np.ndarray]):
    """Fresh memory image with buffers at deterministic addresses, and the parameter bytes."""
    mem = ptxinterp.Memory()
    addrs = {}
    for b in spec.buffers():
        arr = inputs[b.name]
        addrs[b.name] = mem.alloc(arr.nbytes)
        mem.write(addrs[b.name], arr.tobytes())
    params: dict[str, bytes] = {}
    for ordinal, p in enumerate(spec.params):
        key = f"{spec.name}_param_{ordinal}"
        if isinstance(p, testkernels.Buf):
            params[key] = int(addrs[p.name]).to_bytes(8, "little")
        else:
            dt = DTYPE[p.dtype]
            params[key] = np.array([p.value], dtype=dt).tobytes()
    return mem, addrs, params


def read_outputs(spec, mem, addrs, inputs) -> dict[str, np.ndarray]:
    out = {}
    for b in spec.buffers():
        if not b.out:
            continue
        arr = inputs[b.name]
        raw = mem.read(addrs[b.name], arr.nbytes)
        out[b.name] = np.frombuffer(raw, dtype=DTYPE[b.dtype]).copy()
    return out


def run_ptx(spec, ptx: str, inputs):
    mem, addrs, params = build_memory(spec, inputs)
    grid = ((spec.n + spec.block - 1) // spec.block, 1, 1)
    runner = ptxinterp.run_kernel_warp if spec.extra.get("warp") else ptxinterp.run_kernel
    runner(ptx, params, mem, grid, (spec.block, 1, 1), dynamic_shared=spec.dynamic_shared)
    return read_outputs(spec, mem, addrs, inputs)


def compare(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[bool, str]:
    """Bit-exact comparison, except that any two NaNs of the same width count as equal.

    IEEE 754 does not specify the sign or payload of a NaN result, and PTX follows it, so two
    correct implementations may differ there. One real case: SASS spells `a - b` as an add with a
    negated operand, and negating a NaN flips its sign bit, where the subtract in NVIDIA's own
    PTX for the same source yields a positive quiet NaN. Comparing NaN bit patterns would reject
    a correct translation, so NaN-ness is compared and the payload is not. Every non-NaN value is
    still required to match bit for bit, signed zero included.
    """
    for k in a:
        x, y = a[k], b[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            return False, f"{k}: shape/dtype {x.shape}{x.dtype} vs {y.shape}{y.dtype}"
        if x.tobytes() == y.tobytes():
            continue
        if x.dtype.kind == "f":
            nx, ny = np.isnan(x), np.isnan(y)
            if not np.array_equal(nx, ny):
                where = int(np.nonzero(nx != ny)[0][0])
                return False, (f"{k}: NaN-ness differs at [{where}]: "
                               f"{x[where]!r} vs {y[where]!r}")
            same = (x.view(_uint_of(x.dtype)) == y.view(_uint_of(y.dtype))) | nx
            if same.all():
                continue
            where = int(np.nonzero(~same)[0][0])
            return False, (f"{k}: {int((~same).sum())}/{x.size} elements differ, "
                           f"first at [{where}]: {x[where]!r} vs {y[where]!r}")
        diff = x != y
        where = int(np.nonzero(diff)[0][0])
        return False, (f"{k}: {int(diff.sum())}/{x.size} elements differ, "
                       f"first at [{where}]: {x[where]!r} vs {y[where]!r}")
    return True, ""


def _uint_of(dtype) -> type:
    return {2: np.uint16, 4: np.uint32, 8: np.uint64}[dtype.itemsize]


def _build(tc: Toolchain, spec, arch: str, contract: bool):
    """Compile to PTX and SASS. `contract=False` passes --fmad=false to ptxas.

    ptxas contracts a multiply and an add into FFMA by default, which removes one rounding and
    makes the SASS numerically different from the PTX it came from. For the equivalence test that
    must be off, otherwise a correct lift still disagrees with NVIDIA's PTX in the last bits.
    """
    ptx = tc.compile_cu(spec.source, arch, spec.extra.get("nvrtc_flags"))   # e.g. -ftz=true
    opts = list(spec.extra.get("ptxas_flags", [])) + ([] if contract else ["--fmad=false"])
    cubin = tc.assemble(ptx, arch, opt=opts or None)
    # A spec can build its reference PTX from the same source with other flags: calls between
    # functions are lifted from relocatable code (-rdc, ptxas -c), while the interpreter, which
    # has no calls, runs the reference with those functions inlined (-DNOINLINE=).
    ref_flags = spec.extra.get("reference_nvrtc_flags")
    if ref_flags is not None:
        ptx = tc.compile_cu(spec.source, arch, ref_flags)
    return ptx, tc.disassemble(cubin), cubin


def functions_of(sass: str, kernel: str) -> dict:
    """The image's other functions (their own .text sections), which the kernel may call."""
    return {k.name: k for k in sassir.parse_sass(sass) if k.name != kernel}


def frames_of(cubin: bytes, functions: dict) -> dict:
    """Each function's stack frame size from the image's own metadata."""
    return {name: frame_size(cubin, name) for name in functions}


def _normalise_opcodes(kernel) -> dict[str, int]:
    """Opcode histogram with differences that carry no semantics folded away."""
    out: dict[str, int] = {}
    for ins in kernel.instrs:
        if ins.op == "NOP":
            continue
        key = ins.key.replace("LDG", "LD").replace("STG", "ST")
        out[key] = out.get(key, 0) + 1
    return out


def _roundtrip_structure(tc: Toolchain, original, lifted_ptx: str, arch: str, name: str,
                         contract: bool = True):
    """Reassemble the lifted PTX and compare its SASS structure with the original's.

    This is a fidelity signal, not a correctness criterion. An identical histogram means the lift
    reproduced ptxas's original instruction selection exactly. A different histogram with
    identical numerics means the lift is correct but expressed the computation differently: for
    example `LEA.HI` is lowered here to explicit 64-bit shift-and-add PTX, from which ptxas then
    re-selects IADD3 and SHF.R.U64 instead of regenerating LEA.HI. Correctness is established by
    the bit-exact numerical comparison against NVIDIA's own PTX, not here.
    """
    cubin = tc.assemble(lifted_ptx, arch, opt=None if contract else "--fmad=false")
    relifted = next((k for k in sassir.parse_sass(tc.disassemble(cubin)) if k.name == name), None)
    if relifted is None:
        return False, "reassembled cubin has no matching kernel"
    a, b = _normalise_opcodes(original), _normalise_opcodes(relifted)
    if a == b:
        return True, ""
    diff = []
    for k in sorted(set(a) | set(b)):
        if a.get(k, 0) != b.get(k, 0):
            diff.append(f"{k}: {a.get(k, 0)}->{b.get(k, 0)}")
    return False, ", ".join(diff[:8])


def _max_rel_error(a: dict, b: dict) -> float:
    worst = 0.0
    for k in a:
        x, y = a[k].astype(np.float64), b[k].astype(np.float64)
        denom = np.maximum(np.abs(x), 1e-30)
        with np.errstate(invalid="ignore"):
            worst = max(worst, float(np.nanmax(np.abs(x - y) / denom)) if x.size else 0.0)
    return worst


def validate_one(tc: Toolchain, spec: testkernels.KernelSpec, arch: str, verbose: bool,
                 quick: bool = False) -> dict:
    """Validate one kernel. `quick` skips the second, contraction-enabled pass, which halves the
    work and is what the fuzzer uses: the equivalence oracle lives in the first pass."""
    rec: dict = {"kernel": spec.name, "exercises": list(spec.exercises), "status": "", "detail": ""}
    try:
        nvidia_ptx, sass, cubin = _build(tc, spec, arch, contract=False)
    except Exception as e:  # noqa: BLE001
        rec["status"] = "compile_failed"
        rec["detail"] = str(e)[:400]
        return rec
    kernels = sassir.parse_sass(sass)
    target = next((k for k in kernels if k.name == spec.name), None)
    if target is None:
        rec["status"] = "no_kernel_in_sass"
        return rec
    rec["sass_instructions"] = len(target.instrs)
    rec["opcodes"] = sorted(target.opcode_histogram())
    result = lift.lift_kernel(target, kernel_params(cubin).get(spec.name), arch,
                              shared_size(cubin, spec.name), frame_size(cubin, spec.name),
                              others := {k.name: k for k in kernels if k.name != spec.name},
                              frames_of(cubin, others))
    rec["notes"] = result.notes
    if not result.ok:
        rec["status"] = "refused"
        rec["detail"] = result.error
        return rec
    rec["lifted_lines"] = len(result.ptx.splitlines())
    if verbose:
        print(result.ptx)
    try:
        tc.assemble(result.ptx, arch)
        rec["reassembles"] = True
        ok_struct, why = _roundtrip_structure(tc, target, result.ptx, arch, spec.name,
                                              contract=False)
        rec["instruction_selection_reproduced"] = ok_struct
        rec["instruction_selection_detail"] = why
    except Exception as e:  # noqa: BLE001
        rec["status"] = "lifted_ptx_invalid"
        rec["detail"] = str(e)[:400]
        return rec
    if spec.extra.get("interpreter_unsupported"):
        rec["status"] = "lifted_not_executed"
        rec["detail"] = spec.notes or "needs cooperating threads"
        return rec

    inputs = make_inputs(spec)
    # PTX that ZLUDA cannot parse (wmma, red) runs here as ptx_rewrite.py rewrites it, so the
    # comparison with ptxas's SASS checks the rewrite as well as the lift.
    if ptx_rewrite.needs_rewrite(nvidia_ptx):
        try:
            nvidia_ptx, counts = ptx_rewrite.rewrite(nvidia_ptx)
        except ptx_rewrite.Unsupported as e:
            rec["status"] = "rewrite_refused"
            rec["detail"] = str(e)[:400]
            return rec
        rec["reference_rewritten"] = dict(counts)
    try:
        nv_out = run_ptx(spec, nvidia_ptx, inputs)
    except Exception as e:  # noqa: BLE001
        rec["status"] = "interpreter_failed_on_nvidia_ptx"
        rec["detail"] = f"{type(e).__name__}: {e}"[:400]
        return rec
    try:
        lift_out = run_ptx(spec, result.ptx, inputs)
    except Exception as e:  # noqa: BLE001
        rec["status"] = "interpreter_failed_on_lifted_ptx"
        rec["detail"] = f"{type(e).__name__}: {e}"[:400]
        return rec

    # A spec can mark elements that have no single correct answer. The integer fuzzer does
    # this for values that depend on C++ undefined behaviour, where NVIDIA's PTX and SASS may
    # legitimately differ (see fuzz.run_trial), so those elements are not compared.
    eq_where = spec.extra.get("equivalence_defined") or {}
    if eq_where:
        rec["equivalence_elements_undefined"] = sum(int((~m).sum()) for m in eq_where.values())
        nv_cmp = {k: (v[eq_where[k]] if k in eq_where else v) for k, v in nv_out.items()}
        lift_cmp = {k: (v[eq_where[k]] if k in eq_where else v) for k, v in lift_out.items()}
    else:
        nv_cmp, lift_cmp = nv_out, lift_out
    same, why = compare(nv_cmp, lift_cmp)
    rec["equivalent_to_nvidia_ptx"] = same
    if not same:
        rec["status"] = "MISMATCH"
        rec["detail"] = why
        return rec
    scalars = {s.name: s.value for s in spec.scalars()}
    if spec.oracle is not None:
        model = spec.oracle({b.name: inputs[b.name] for b in spec.buffers()}, scalars, spec.n)
        got = {k: lift_out[k][:len(v)] for k, v in model.items()}
        # The model may leave elements undefined, for values that depend on signed overflow.
        # nvcc assumes overflow does not happen (for example it drops `abs` around a product),
        # so those elements have no single correct answer and are not compared.
        where = spec.extra.get("model_defined") or {}
        if where:
            skipped = sum(int((~m).sum()) for m in where.values())
            rec["model_elements_undefined"] = skipped
            model = {k: (v[where[k]] if k in where else v) for k, v in model.items()}
            got = {k: (v[where[k]] if k in where else v) for k, v in got.items()}
        model_ok, model_why = compare(model, got)
        rec["matches_model"] = model_ok
        if not model_ok:
            rec["status"] = "model_mismatch"
            rec["detail"] = model_why
            return rec

    if quick:
        rec["status"] = "ok"
        return rec
    # Second pass: ptxas's default contraction, which is what real kernels are built with.
    try:
        _, sass_c, cubin_c = _build(tc, spec, arch, contract=True)
        kc = next((k for k in sassir.parse_sass(sass_c) if k.name == spec.name), None)
        rc = lift.lift_kernel(kc, kernel_params(cubin_c).get(spec.name), arch,
                              shared_size(cubin_c, spec.name),
                              frame_size(cubin_c, spec.name),
                              others_c := functions_of(sass_c, spec.name), frames_of(cubin_c, others_c))
        if not rc.ok:
            rec["status"] = "refused_with_contraction"
            rec["detail"] = rc.error
            return rec
        tc.assemble(rc.ptx, arch)
        out_c = run_ptx(spec, rc.ptx, inputs)
        same_c, _ = compare(nv_out, out_c)
        rec["contraction_bit_identical_to_uncontracted"] = same_c
        # Forms that ptxas only emits when contracting (FFMA, FMUL.D2) change the rounding, so
        # NVIDIA's PTX is no reference for them; a spec can give a model of the fused result.
        c_oracle = spec.extra.get("contracted_oracle")
        if c_oracle is not None:
            model_c = c_oracle({b.name: inputs[b.name] for b in spec.buffers()}, scalars, spec.n)
            ok_c, why_c = compare(model_c, {k: out_c[k][:len(v)] for k, v in model_c.items()})
            rec["contraction_matches_model"] = ok_c
            if not ok_c:
                rec["status"] = "contraction_model_mismatch"
                rec["detail"] = why_c
                return rec
            rec["contraction_opcodes"] = sorted(kc.opcode_histogram())
        rec["contraction_max_rel_error_vs_uncontracted"] = _max_rel_error(nv_out, out_c)
        ok_struct, why = _roundtrip_structure(tc, kc, rc.ptx, arch, spec.name, contract=True)
        rec["contraction_instruction_selection_reproduced"] = ok_struct
        rec["contraction_instruction_selection_detail"] = why
    except Exception as e:  # noqa: BLE001
        rec["status"] = "contraction_pass_failed"
        rec["detail"] = f"{type(e).__name__}: {e}"[:300]
        return rec
    rec["status"] = "ok"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="validate one kernel by name")
    ap.add_argument("--arch", default="sm_86")
    ap.add_argument("--verbose", action="store_true", help="print the lifted PTX")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    tc = Toolchain()
    if not tc.available():
        print("the pinned NVIDIA tools are not available; run toolchain.py first", file=sys.stderr)
        return 2
    specs = [s for s in testkernels.SPECS if not a.only or s.name == a.only]
    if not specs:
        print(f"no kernel named {a.only!r}", file=sys.stderr)
        return 2
    records = [validate_one(tc, s, a.arch, a.verbose) for s in specs]
    width = max(len(r["kernel"]) for r in records)
    print(f"{'kernel'.ljust(width)}  status                 detail")
    for r in records:
        print(f"{r['kernel'].ljust(width)}  {r['status']:<22} {r.get('detail', '')[:110]}")
    ok = sum(1 for r in records if r["status"] == "ok")
    exact = sum(1 for r in records if r.get("instruction_selection_reproduced"))
    other = [r for r in records if r["status"] not in ("ok", "refused", "lifted_not_executed")]
    print(f"\n{ok}/{len(records)} validated: lifted PTX bit-identical to NVIDIA's PTX and to the model")
    print(f"{exact}/{len(records)} also reproduced ptxas's exact instruction selection on reassembly")
    refused = [r for r in records if r["status"] == "refused"]
    if refused:
        print(f"{len(refused)} refused (unimplemented instruction forms):")
        for r in refused:
            print(f"  {r['kernel']}: {r['detail']}")
    if a.json:
        Path(a.json).write_text(json.dumps(records, indent=1, default=str))
    return 1 if other else 0


if __name__ == "__main__":
    sys.exit(main())
