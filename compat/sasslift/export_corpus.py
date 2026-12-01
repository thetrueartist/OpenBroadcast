"""Export a self-contained test bundle for hardware validation.

    python compat/sasslift/export_corpus.py --out corpus [--fuzz 40]

Produces a directory (and a .zip of it) holding, for every kernel in the corpus:

  * the lifted PTX, which is what the GPU will be asked to run,
  * NVIDIA's own PTX for the same source, so an NVIDIA machine can produce reference numbers,
  * the exact input buffers,
  * the expected output buffers, and
  * the launch geometry and parameter order.

The expected outputs are produced here by the interpreter that `validate.py` has already shown
to agree bit-for-bit with NVIDIA's own compiler output, and, where a kernel has one, they are
cross-checked against this project's independent NumPy model. Only kernels that pass both are
exported, so a mismatch on the GPU is evidence about the GPU or the compiler, not about the
reference.

Because the bundle carries its inputs and expected outputs, the machine running the hardware
test needs only Python and NumPy: no CUDA toolkit, no NVIDIA tools, no compiler.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fuzz  # noqa: E402
import lift  # noqa: E402
import ptx_rewrite  # noqa: E402
import sassir  # noqa: E402
import testkernels  # noqa: E402
import validate  # noqa: E402
from toolchain import Toolchain, kernel_params, frame_size, shared_size  # noqa: E402

FORMAT_VERSION = 3

#: The directory every path inside the .zip sits under, fixed so that a consumer can find
#: manifest.json at a known location whatever the exporting directory was called.
ARCHIVE_ROOT = "corpus"

#: Scalar arguments are stored with their declared dtype and a value of the matching JSON type
#: (int for integer dtypes, float for float dtypes). Format version 2 stored every value as a
#: float, and the harness rebuilt non-int32 values as float32, which changed large uint32 values
#: such as 0x9E3779B9.
SCALAR_NUMPY = {"int32": np.int32, "uint32": np.uint32, "int64": np.int64,
                "uint64": np.uint64, "float32": np.float32, "float64": np.float64}


def export_one(tc: Toolchain, spec: testkernels.KernelSpec, arch: str, out: Path) -> dict:
    """Lift, verify and write one kernel. Returns a manifest entry, or a record of why not."""
    entry: dict = {"name": spec.name, "status": "", "exercises": list(spec.exercises)}
    try:
        nvidia_ptx, sass, cubin = validate._build(tc, spec, arch, contract=False)
    except Exception as e:  # noqa: BLE001
        entry.update(status="compile_failed", detail=str(e)[:300])
        return entry
    kern = next((k for k in sassir.parse_sass(sass) if k.name == spec.name), None)
    if kern is None:
        entry.update(status="no_kernel_in_sass")
        return entry
    res = lift.lift_kernel(kern, kernel_params(cubin).get(spec.name), arch,
                           shared_size(cubin, spec.name), frame_size(cubin, spec.name),
                           fns := validate.functions_of(sass, spec.name), validate.frames_of(cubin, fns))
    if not res.ok:
        entry.update(status="refused", detail=res.error)
        return entry

    inputs = validate.make_inputs(spec)
    # NVIDIA's PTX with wmma or red runs here as ptx_rewrite.py rewrites it, and that version is
    # exported too, so the hardware test checks the rewrite on the GPU as well as the lift.
    rewritten = None
    if ptx_rewrite.needs_rewrite(nvidia_ptx):
        try:
            rewritten, _ = ptx_rewrite.rewrite(nvidia_ptx)
        except ptx_rewrite.Unsupported as e:
            entry.update(status="rewrite_refused", detail=str(e)[:300])
            return entry
    try:
        reference = validate.run_ptx(spec, rewritten or nvidia_ptx, inputs)
        lifted = validate.run_ptx(spec, res.ptx, inputs)
    except Exception as e:  # noqa: BLE001
        entry.update(status="interpreter_failed", detail=f"{type(e).__name__}: {e}"[:300])
        return entry
    same, why = validate.compare(reference, lifted)
    if not same:
        entry.update(status="lifted_differs_from_nvidia_ptx", detail=why)
        return entry
    model_checked = False
    if spec.oracle is not None:
        scalars = {s.name: s.value for s in spec.scalars()}
        model = spec.oracle({b.name: inputs[b.name] for b in spec.buffers()}, scalars, spec.n)
        ok, model_why = validate.compare(
            model, {k: lifted[k][:len(v)] for k, v in model.items()})
        if not ok:
            entry.update(status="model_disagrees", detail=model_why)
            return entry
        model_checked = True

    kdir = out / spec.name
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "lifted.ptx").write_text(res.ptx)
    (kdir / "nvidia.ptx").write_text(nvidia_ptx)
    if rewritten:
        (kdir / "rewritten.ptx").write_text(rewritten)
    arrays = {f"in_{k}": v for k, v in inputs.items()}
    arrays.update({f"expected_{k}": v for k, v in reference.items()})
    np.savez_compressed(kdir / "data.npz", **arrays)
    grid = ((spec.n + spec.block - 1) // spec.block, 1, 1)
    entry.update(
        status="ok",
        model_checked=model_checked,
        rewritten_variant=bool(rewritten),
        warp_lockstep=bool(spec.extra.get("warp")),
        parameter_order=[p.name for p in spec.params],
        buffers={b.name: {"dtype": b.dtype, "out": b.out, "count": int(inputs[b.name].size)}
                 for b in spec.buffers()},
        scalars=[{"name": s.name, "dtype": s.dtype,
                  # a list is a by-value struct parameter, given as its 32-bit words
                  "value": ([int(v) for v in s.value] if isinstance(s.value, (list, tuple))
                            else float(s.value) if s.dtype.startswith("float") else int(s.value))}
                 for s in spec.scalars()],
        grid=list(grid), block=[spec.block, 1, 1],
        shared_bytes=shared_size(cubin, spec.name),
        dynamic_shared_bytes=spec.dynamic_shared,
        sass_instructions=len(kern.instrs),
        opcodes=sorted(kern.opcode_histogram()),
        notes=res.notes,
        # MUFU forms in the kernel (see lift.hardware_sensitive_ops). The harness compares
        # float outputs of these kernels with a tolerance; integer outputs stay exact.
        device_specific=res.device_specific,
    )
    return entry


def fuzz_specs(count: int, arch: str) -> list[testkernels.KernelSpec]:
    """A deterministic slice of the fuzz generator, so the bundle covers generated code too."""
    out = []
    types = ["int", "uint", "float", "half"]
    for idx in range(count):
        seed = 900000 + idx
        dtype = types[idx % len(types)]
        rng = np.random.default_rng(seed)
        tree = fuzz.Generator(rng, dtype).gen(3)
        n = 64
        inputs = fuzz.make_pool_inputs(rng, dtype, n * (2 if dtype == "half" else 1), 0.5)
        spec = fuzz.spec_for(f"fz{seed}", dtype, tree, inputs, n, None)
        out.append(spec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="corpus")
    ap.add_argument("--arch", default="sm_86")
    ap.add_argument("--fuzz", type=int, default=30, help="generated kernels to include as well")
    ap.add_argument("--zip", default="", help="also write this .zip (default: <out>.zip)")
    a = ap.parse_args()
    tc = Toolchain()
    if not tc.available():
        print("the pinned NVIDIA tools are not available; run toolchain.py first", file=sys.stderr)
        return 2
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        # replace only an earlier export (it holds the manifest this tool writes), never another folder
        if not (out / "manifest.json").is_file():
            print(f"{out} is not empty and is not an earlier corpus export; choose another --out",
                  file=sys.stderr)
            return 2
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    specs = list(testkernels.SPECS) + fuzz_specs(a.fuzz, a.arch)
    entries = []
    for spec in specs:
        entry = export_one(tc, spec, a.arch, out)
        entries.append(entry)
        flag = "ok " if entry["status"] == "ok" else "-- "
        print(f"  {flag}{spec.name:<28} {entry['status']}"
              f"{'  ' + entry.get('detail', '')[:60] if entry.get('detail') else ''}")
    exported = [e for e in entries if e["status"] == "ok"]
    manifest = {
        "format_version": FORMAT_VERSION,
        "arch": a.arch,
        "exported": len(exported),
        "considered": len(entries),
        "kernels": entries,
        "how_expected_values_were_produced":
            "compat/sasslift's PTX interpreter, running NVIDIA's own PTX for the same source; "
            "every exported kernel was additionally checked to give bit-identical results when "
            "its lifted PTX is interpreted, and against an independent NumPy model where one "
            "exists. No GPU was involved in producing these values.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    archive = Path(a.zip) if a.zip else out.with_suffix(".zip")
    # The archive always uses a fixed internal root, independent of --out. Naming it after the
    # output directory meant a consumer could not locate manifest.json without scanning, and
    # two exports made with different --out produced archives of different shape.
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                z.write(path, Path(ARCHIVE_ROOT) / path.relative_to(out))
    print(f"\n{len(exported)}/{len(entries)} kernels exported to {out} and {archive}")
    return 0 if exported else 1


if __name__ == "__main__":
    sys.exit(main())
