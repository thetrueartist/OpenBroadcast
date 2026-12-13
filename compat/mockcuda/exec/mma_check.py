"""One-warp tests of the tensor-core multiplies NVIDIA's kernels use, through the executing driver.

    mma_check.py <work dir>

The int8 forms are compared with A*B+C computed here from the fragment layouts in the PTX ISA
("Matrix fragments for mma.m8n8k16 / m16n8k16 / m16n8k32 with .u8 or .s8"), with ZLUDA's code and
with the driver's one-exchange version (EXEC_FAST_MMA). The f16 forms have no independent expected
value here: the one-exchange version must give ZLUDA's result bit for bit.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
FORMS = {  # name: (M, N, K, a regs, b regs, c regs)
    "m8n8k16": (8, 8, 16, 1, 1, 2),
    "m16n8k16": (16, 8, 16, 2, 1, 4),
    "m16n8k32": (16, 8, 32, 4, 2, 4),
}

def ptx(form, sat, warps=1):
    M, N, K, na, nb, nc = FORMS[form]
    op = f"mma.sync.aligned.{form}.row.col.{'satfinite.' if sat else ''}s32.s8.s8.s32"
    A = ", ".join(f"%r{10+i}" for i in range(na)); B = ", ".join(f"%r{20+i}" for i in range(nb))
    C = ", ".join(f"%r{30+i}" for i in range(nc)); D = ", ".join(f"%r{40+i}" for i in range(nc))
    L = [".version 7.0", ".target sm_80", ".address_size 64", "",
         ".visible .entry mma_test(", "\t.param .u64 pa,", "\t.param .u64 pb,", "\t.param .u64 pc,", "\t.param .u64 pd", ")", "{",
         "\t.reg .b32 %r<64>;", "\t.reg .b64 %rd<16>;",
         "\tld.param.u64 %rd1, [pa];", "\tld.param.u64 %rd2, [pb];", "\tld.param.u64 %rd3, [pc];", "\tld.param.u64 %rd4, [pd];",
         "\tmov.u32 %r1, %tid.x;", "\tcvt.u64.u32 %rd5, %r1;"]
    for nm, base, n, ptr in (("a", 10, na, "%rd1"), ("b", 20, nb, "%rd2"), ("c", 30, nc, "%rd3")):
        L += [f"\tmul.lo.u64 %rd6, %rd5, {4*n};", f"\tadd.u64 %rd7, {ptr}, %rd6;"]
        L += [f"\tld.global.u32 %r{base+i}, [%rd7+{4*i}];" for i in range(n)]
    L += [f"\t{op} {{{D}}}, {{{A}}}, {{{B}}}, {{{C}}};"]
    L += [f"\tmul.lo.u64 %rd6, %rd5, {4*nc};", "\tadd.u64 %rd7, %rd4, %rd6;"]
    L += [f"\tst.global.u32 [%rd7+{4*i}], %r{40+i};" for i in range(nc)]
    L += ["\tret;", "}"]
    return "\n".join(L) + "\n"

def fragments(form, Amat, Bmat, Cmat):
    """Per-lane register contents for matrices A (MxK s8), B (KxN s8), C (MxN s32)."""
    M, N, K, na, nb, nc = FORMS[form]
    a = np.zeros((32, na * 4), np.int8); b = np.zeros((32, nb * 4), np.int8); c = np.zeros((32, nc), np.int32)
    for lane in range(32):
        g, t = lane >> 2, lane & 3
        for i in range(na * 4):
            a[lane, i] = Amat[a_pos(form, g, t, i)]
        for i in range(nb * 4):
            b[lane, i] = Bmat[b_pos(form, g, t, i)]
        for i in range(nc):
            c[lane, i] = Cmat[c_pos(form, g, t, i)]
    return a, b, c

def a_pos(form, g, t, i):
    if form == "m8n8k16":  return g, t * 4 + i
    if form == "m16n8k16": return (g if i < 4 else g + 8), t * 4 + (i & 3)
    row = g if (i < 4 or 8 <= i < 12) else g + 8
    return row, t * 4 + (i & 3) + (0 if i < 8 else 16)
def b_pos(form, g, t, i):
    if form in ("m8n8k16", "m16n8k16"): return t * 4 + i, g
    return t * 4 + (i & 3) + (0 if i < 4 else 16), g
def c_pos(form, g, t, i):
    if form == "m8n8k16": return g, t * 2 + (i & 1)
    return (g if i < 2 else g + 8), t * 2 + (i & 1)

def case(form, sat, seed):
    M, N, K, na, nb, nc = FORMS[form]
    rng = np.random.default_rng(seed)
    A = rng.integers(-128, 128, (M, K)).astype(np.int8); B = rng.integers(-128, 128, (K, N)).astype(np.int8)
    C = rng.integers(-2**31, 2**31, (M, N)).astype(np.int64) if seed % 2 else rng.integers(-1000, 1000, (M, N)).astype(np.int64)
    D = A.astype(np.int64) @ B.astype(np.int64) + C
    D = np.clip(D, -2**31, 2**31 - 1) if sat else ((D + 2**31) % 2**32 - 2**31)
    a, b, c = fragments(form, A, B, C.astype(np.int32))
    d = np.zeros((32, nc), np.int32)
    for lane in range(32):
        for i in range(nc):
            d[lane, i] = D[c_pos(form, lane >> 2, lane & 3, i)]
    return a, b, c, d

def ptx_f16(acc):
    nc = 4 if acc == "f32" else 2
    op = f"mma.sync.aligned.m16n8k16.row.col.{acc}.f16.f16.{acc}"
    A = ", ".join(f"%r{10+i}" for i in range(4)); B = ", ".join(f"%r{20+i}" for i in range(2))
    C = ", ".join(f"%r{30+i}" for i in range(nc)); D = ", ".join(f"%r{40+i}" for i in range(nc))
    L = [".version 7.0", ".target sm_80", ".address_size 64", "",
         ".visible .entry mma_test(", "\t.param .u64 pa,", "\t.param .u64 pb,", "\t.param .u64 pc,", "\t.param .u64 pd", ")", "{",
         "\t.reg .b32 %r<64>;", "\t.reg .b64 %rd<16>;",
         "\tld.param.u64 %rd1, [pa];", "\tld.param.u64 %rd2, [pb];", "\tld.param.u64 %rd3, [pc];", "\tld.param.u64 %rd4, [pd];",
         "\tmov.u32 %r1, %tid.x;", "\tcvt.u64.u32 %rd5, %r1;"]
    for base, n, ptr in ((10, 4, "%rd1"), (20, 2, "%rd2"), (30, nc, "%rd3")):
        L += [f"\tmul.lo.u64 %rd6, %rd5, {4*n};", f"\tadd.u64 %rd7, {ptr}, %rd6;"]
        L += [f"\tld.global.u32 %r{base+i}, [%rd7+{4*i}];" for i in range(n)]
    L += [f"\t{op} {{{D}}}, {{{A}}}, {{{B}}}, {{{C}}};", f"\tmul.lo.u64 %rd6, %rd5, {4*nc};", "\tadd.u64 %rd7, %rd4, %rd6;"]
    L += [f"\tst.global.u32 [%rd7+{4*i}], %r{40+i};" for i in range(nc)] + ["\tret;", "}"]
    return "\n".join(L) + "\n"


def write_cases(out: Path) -> list[str]:
    names = []
    for form in FORMS:
        for sat in (False, True):
            name = f"{form}{'_sat' if sat else ''}"
            d = out / name
            (d / "dump").mkdir(parents=True, exist_ok=True)
            (d / "module.ptx").write_text(ptx(form, sat))
            a, b, c, expected = case(form, sat, 7)
            a.tofile(d / "a.bin"); b.tofile(d / "b.bin"); c.tofile(d / "c.bin"); expected.tofile(d / "expected.bin")
            (d / "spec.txt").write_text(
                f"module module.ptx\nkernel mma_test\ngrid 1 1 1\nblock 32 1 1\nsmem 0\n"
                f"buf a.bin {a.nbytes} -\nbuf b.bin {b.nbytes} -\nbuf c.bin {c.nbytes} -\nbuf zero.bin {expected.nbytes} out.bin\n")
            names.append(name)
    rng = np.random.default_rng(11)
    for acc in ("f32", "f16"):
        name = f"f16_{acc}"
        nc = 4 if acc == "f32" else 2
        d = out / name
        (d / "dump").mkdir(parents=True, exist_ok=True)
        (d / "module.ptx").write_text(ptx_f16(acc))
        a = (rng.standard_normal((32, 8)) * 3).astype(np.float16)
        b = (rng.standard_normal((32, 4)) * 3).astype(np.float16)
        c = (rng.standard_normal((32, 4)) * 100).astype(np.float32 if acc == "f32" else np.float16)
        a.tofile(d / "a.bin"); b.tofile(d / "b.bin"); c.tofile(d / "c.bin")
        (d / "spec.txt").write_text(
            f"module module.ptx\nkernel mma_test\ngrid 1 1 1\nblock 32 1 1\nsmem 0\n"
            f"buf a.bin {a.nbytes} -\nbuf b.bin {b.nbytes} -\nbuf c.bin {c.nbytes} -\nbuf zero.bin {32 * nc * 4} out.bin\n")
        names.append(name)
    return names


def run_all(out: Path, names: list[str], fast: bool) -> dict[str, np.ndarray | str]:
    """Every case through the driver, with ZLUDA's tensor-core code or the one-exchange version."""
    import common
    env = common.wine_env({"MOCKCUDA_LOG": "mockcuda.log", "MOCKCUDA_DUMP": "dump"})
    common.wine_prefix(env)
    os.environ["EXEC_FAST_MMA"] = "1" if fast else ""
    builder = common.start_builder(out, out / "nvcuda.dll")
    got: dict[str, np.ndarray | str] = {}
    try:
        for name in names:
            d = out / name
            for f in ("nvcuda.dll", "krun.exe"):
                (d / f).write_bytes((out / f).read_bytes())
            for f in d.glob("dump/*"):
                f.unlink()
            (d / "out.bin").unlink(missing_ok=True)
            p = subprocess.run([common.WINE, "krun.exe", "spec.txt"], cwd=d, env=env, capture_output=True, text=True, timeout=900)
            got[name] = np.fromfile(d / "out.bin", np.int32) if (d / "out.bin").exists() else p.stdout.strip()[-200:]
    finally:
        common.stop_builder(out, builder)
    return got


def main() -> int:
    import common
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = write_cases(out)
    common.build_driver(out)
    common.build_krun(out)
    zluda, fast = run_all(out, names, False), run_all(out, names, True)
    bad = 0
    for name in names:
        z, f = zluda[name], fast[name]
        if isinstance(z, str) or isinstance(f, str):
            print(f"{name:14s} ERROR {z if isinstance(z, str) else f}")
            bad += 1
            continue
        checks = [("one exchange = ZLUDA", np.array_equal(z, f))]
        if (out / name / "expected.bin").exists():
            expected = np.fromfile(out / name / "expected.bin", np.int32)
            checks.insert(0, ("ZLUDA = A*B+C", np.array_equal(z, expected)))
        ok = all(c for _, c in checks)
        bad += not ok
        print(f"{name:14s} {'PASS' if ok else 'FAIL'}  " + ", ".join(f"{n}: {'yes' if c else 'NO'}" for n, c in checks))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
