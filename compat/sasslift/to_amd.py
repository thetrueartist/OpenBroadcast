"""End-to-end check: self-authored SASS -> lifted PTX -> AMD GPU code objects.

    python compat/sasslift/to_amd.py --zoc <ZLUDA>/target/release/zoc [--arch gfx1201]

This closes the loop the lifter exists for. `validate.py` establishes that the lifted PTX is
semantically equivalent to NVIDIA's own PTX; this establishes that the same PTX is accepted by
ZLUDA's compiler and produces code objects for an AMD target, with no change to ZLUDA.

`zoc` is ZLUDA's offline compiler, built from a ZLUDA checkout (see compat/zluda-patches). It
compiles PTX to an AMDGPU code object without needing a GPU, so this runs anywhere. Compiling is
not executing: a successful result here means the translated kernel is valid, compilable AMD
code, not that it computes the right answer on hardware. The numerical evidence comes from
validate.py.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lift  # noqa: E402
import sassir  # noqa: E402
import testkernels  # noqa: E402
from toolchain import Toolchain, frame_size, kernel_params, shared_size  # noqa: E402

ELF_AMDGPU = 0xE0


def code_object_info(path: Path) -> dict:
    """Confirm the output really is an AMDGPU ELF, and read back its target and kernels."""
    data = path.read_bytes()
    if data[:4] != b"\x7fELF":
        return {"error": "not an ELF"}
    machine = struct.unpack_from("<H", data, 0x12)[0]
    flags = struct.unpack_from("<I", data, 0x30)[0]
    osabi = data[7]
    names = sorted(set(re.findall(rb"([A-Za-z_][\w$]*)\.kd", data)))
    return {"machine": hex(machine), "is_amdgpu": machine == ELF_AMDGPU, "flags": hex(flags),
            "osabi": hex(osabi), "kernel_descriptors": [n.decode() for n in names],
            "bytes": len(data)}


def compile_ptx(zoc: Path, ptx: str, arch: str) -> tuple[bool, str, dict]:
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "k.ptx"
        src.write_text(ptx)
        out = Path(d) / "out"
        out.mkdir()
        r = subprocess.run([str(zoc), f"--arch={arch}", f"--output-dir={out}", str(src)],
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            return False, (r.stderr or r.stdout).strip()[:300], {}
        # zoc writes several artefacts (.ll, .opt.ll, .asm, .o, .elf); the code object is .elf
        elf = next((p for p in out.rglob("*.elf") if p.is_file()), None)
        if elf is None:
            names = sorted(p.name for p in out.rglob("*") if p.is_file())
            return False, f"no .elf among {names}", {}
        info = code_object_info(elf)
        asm = next((p for p in out.rglob("*.asm") if p.is_file()), None)
        if asm is not None:
            m = re.search(r'amdgcn_target\s+"([^"]+)"', asm.read_text(errors="replace"))
            if m:
                info["target"] = m.group(1)
        return True, "", info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zoc", required=True, help="path to ZLUDA's zoc binary")
    ap.add_argument("--arch", default="gfx1201", help="AMD target (default: RDNA4 / RX 9000)")
    ap.add_argument("--sm", default="sm_86")
    ap.add_argument("--only", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    zoc = Path(a.zoc)
    if not zoc.exists():
        print(f"zoc not found at {zoc}", file=sys.stderr)
        return 2
    tc = Toolchain()
    if not tc.available():
        print("the pinned NVIDIA tools are not available; run toolchain.py first", file=sys.stderr)
        return 2
    specs = [s for s in testkernels.SPECS if not a.only or s.name == a.only]
    rows = []
    for spec in specs:
        row = {"kernel": spec.name}
        try:
            _, sass, cubin = tc.cu_to_sass(spec.source, a.sm)
            kern = next(k for k in sassir.parse_sass(sass) if k.name == spec.name)
            res = lift.lift_kernel(kern, kernel_params(cubin).get(spec.name), a.sm,
                                   shared_size(cubin, spec.name),
                                   frame_size(cubin, spec.name))
            if not res.ok:
                row.update(status="lift_refused", detail=res.error)
                rows.append(row)
                continue
            ok, err, info = compile_ptx(zoc, res.ptx, a.arch)
            row.update(status="ok" if ok else "zoc_failed", detail=err, **info)
        except Exception as e:  # noqa: BLE001
            row.update(status="error", detail=f"{type(e).__name__}: {e}"[:300])
        rows.append(row)
    width = max(len(r["kernel"]) for r in rows)
    print(f"{'kernel'.ljust(width)}  status      amdgpu  kernels  detail")
    for r in rows:
        print(f"{r['kernel'].ljust(width)}  {r['status']:<11} "
              f"{str(r.get('is_amdgpu', '-')):<7} {len(r.get('kernel_descriptors', [])):<8} "
              f"{(r.get('detail') or '')[:70]}")
    ok = sum(1 for r in rows if r["status"] == "ok" and r.get("is_amdgpu"))
    print(f"\n{ok}/{len(rows)} lifted kernels compiled to {a.arch} code objects")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
