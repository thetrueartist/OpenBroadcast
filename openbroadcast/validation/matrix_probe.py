"""What RDNA4's matrix instructions do with the registers they are given, read off the GPU.

NVIDIA's models spend most of their time in tensor-core instructions (`mma`). ZLUDA runs those
with AMD's hardware matrix instruction on RDNA3 and with a software stand-in on RDNA4: on an
RX 9070 XT, 34 of the 42 ms of a Denoising frame are one kernel of that stand-in. RDNA4 has matrix
instructions of its own (`v_wmma_*`), and what is not published is their layout: which element of
a 16x16 matrix sits in which lane's register. This module finds that out. A kernel executes one
instruction on what the host put in each lane's registers (compat/matrix_probe), and it is fed one
element at a time:

    A with a single 1, B with a different value in every position, C zero

leaves in D the sixteen elements of one row, and each of them names the element of B that met
the 1. From 256 such launches: which register positions make up a row, which a column, and which
positions of A and B are multiplied with each other. A multiply of random matrices then has to
come out as the tables say.

Informational. Nothing in the application depends on the result, and it runs in a process of its
own with AMD's runtime alone: no ZLUDA, none of NVIDIA's code.

    python -m openbroadcast.validation.matrix_probe --hip <HIP runtime folder> --out result.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

LANES = 32
#: kernel, what an element of A and B is, what an element of C and D is
KINDS = {
    "iu8": {"probe": "iu8_uu", "check": "iu8_ss", "ab": np.uint8, "cd": np.int32},
    "f16": {"probe": "f32_f16", "check": "f32_f16", "ab": np.float16, "cd": np.float32},
    "bf16": {"probe": "f32_bf16", "check": "f32_bf16", "ab": "bf16", "cd": np.float32},
}
#: elements of A (and of B) in one lane's register, and of C and D
PER_LANE = 8
POSITIONS = LANES * PER_LANE          # 256: a 16x16 matrix


class ProbeError(RuntimeError):
    pass


def code_object() -> Optional[Path]:
    """The probe's kernels, compiled for gfx1201: in the installed application's bundle, else the
    checkout's compat/matrix_probe."""
    root = Path(getattr(sys, "_MEIPASS", "")) if getattr(sys, "frozen", False) else None
    for cand in ((root / "testdata" / "matrix_probe_gfx1201.co") if root else None,
                 Path(__file__).resolve().parents[2] / "compat" / "matrix_probe" / "matrix_probe_gfx1201.co"):
        if cand is not None and cand.is_file():
            return cand
    return None


# -- AMD's runtime ------------------------------------------------------------------------------
class Hip:
    """The few calls of AMD's HIP runtime a launch needs."""

    def __init__(self, folder: Optional[str] = None):
        names = ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"] if os.name == "nt" \
            else ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"]
        cands = []
        if folder:
            for sub in ("bin", "lib", ""):
                d = Path(folder) / sub
                cands += [d / n for n in names if (d / n).is_file()]
                cands += sorted(p for p in d.glob("amdhip64*.dll") if p not in cands) if d.is_dir() else []
        if not cands and not folder:
            cands = [Path(n) for n in names]
        if not cands:
            raise ProbeError(f"AMD's HIP runtime is not in {folder}")
        lib, why = None, ""
        for c in cands:
            try:
                if os.name == "nt" and c.parent != Path("."):
                    os.add_dll_directory(str(c.parent))
                lib = ctypes.CDLL(str(c))
                break
            except OSError as e:
                why = f"{c.name}: {e}"
        if lib is None:
            raise ProbeError(f"AMD's HIP runtime did not load ({why})")
        self.lib = lib
        P, V, U, Z = ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t
        for name, args in (("hipInit", [U]), ("hipModuleLoadData", [P, V]), ("hipModuleGetFunction", [P, V, ctypes.c_char_p]),
                           ("hipMalloc", [P, Z]), ("hipFree", [V]), ("hipMemcpyHtoD", [V, V, Z]),
                           ("hipMemcpyDtoH", [V, V, Z]), ("hipDeviceSynchronize", []), ("hipModuleUnload", [V]),
                           ("hipModuleLaunchKernel", [V, U, U, U, U, U, U, U, V, P, P])):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, ctypes.c_int
        self._keep: list = []
        self.check(lib.hipInit(0), "hipInit")

    @staticmethod
    def check(rc: int, what: str) -> None:
        if rc:
            raise ProbeError(f"{what} failed: hipError {rc}")

    def load(self, image: bytes) -> ctypes.c_void_p:
        buf = ctypes.create_string_buffer(image, len(image))
        self._keep.append(buf)
        mod = ctypes.c_void_p()
        self.check(self.lib.hipModuleLoadData(ctypes.byref(mod), buf), "hipModuleLoadData")
        return mod

    def function(self, mod, name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        self.check(self.lib.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode()), f"hipModuleGetFunction({name})")
        return fn

    def alloc(self, n: int) -> ctypes.c_void_p:
        p = ctypes.c_void_p()
        self.check(self.lib.hipMalloc(ctypes.byref(p), n), "hipMalloc")
        return p

    def write(self, dev, data: np.ndarray) -> None:
        a = np.ascontiguousarray(data)
        self.check(self.lib.hipMemcpyHtoD(dev, a.ctypes.data_as(ctypes.c_void_p), a.nbytes), "hipMemcpyHtoD")

    def read(self, dev, n: int) -> np.ndarray:
        out = np.empty(n, np.uint8)
        self.check(self.lib.hipMemcpyDtoH(out.ctypes.data_as(ctypes.c_void_p), dev, n), "hipMemcpyDtoH")
        return out

    def launch(self, fn, pointers: list) -> None:
        """One wave: a block of 32 threads, each kernel argument a device pointer."""
        vals = [ctypes.c_void_p(p.value) for p in pointers]
        params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
        self.check(self.lib.hipModuleLaunchKernel(fn, 1, 1, 1, LANES, 1, 1, 0, None, params, None), "hipModuleLaunchKernel")
        self.check(self.lib.hipDeviceSynchronize(), "hipDeviceSynchronize")


class Device:
    """The probe's five buffers on a device, and one launch of a kernel on them. `hip` is a Hip, or
    anything with its methods (the tests' stand-in computes the instruction in numpy)."""

    def __init__(self, hip, image: bytes):
        self.hip = hip
        self.mod = hip.load(image)
        self.fn: dict = {}
        self.a, self.b = hip.alloc(LANES * 16), hip.alloc(LANES * 16)
        self.c, self.d = hip.alloc(LANES * 32), hip.alloc(LANES * 32)
        self.lane = hip.alloc(LANES * 4)

    def run(self, kernel: str, a: np.ndarray, b: np.ndarray, c: np.ndarray, cd) -> tuple:
        """a, b: (32, 16) bytes; c: (32, 8) of cd. Returns (D as (32, 8) of cd, each thread's lane)."""
        if kernel not in self.fn:
            self.fn[kernel] = self.hip.function(self.mod, kernel)
        self.hip.write(self.a, a)
        self.hip.write(self.b, b)
        self.hip.write(self.c, np.ascontiguousarray(c, cd))
        self.hip.write(self.d, np.full(LANES * 32, 0xA5, np.uint8))
        self.hip.launch(self.fn[kernel], [self.a, self.b, self.c, self.d, self.lane])
        d = self.hip.read(self.d, LANES * 32).view(cd).reshape(LANES, PER_LANE).copy()
        return d, self.hip.read(self.lane, LANES * 4).view(np.int32).copy()


# -- what goes into the registers ---------------------------------------------------------------
def encode(values: np.ndarray, ab) -> np.ndarray:
    """256 element values, in register order (lane, then position in the lane), as each lane's 16
    bytes of register."""
    v = np.asarray(values).reshape(LANES, PER_LANE)
    out = np.zeros((LANES, 16), np.uint8)
    if ab is np.uint8:
        out[:, :PER_LANE] = v.astype(np.int64).astype(np.uint8)
    elif ab is np.float16:
        out[:] = v.astype(np.float16).view(np.uint8).reshape(LANES, 16)
    else:                                   # bf16: the upper half of the float32 (exact for small whole numbers)
        out[:] = (v.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(LANES, 16)
    return out


def measure(dev: Device, kind: str) -> dict:
    """For each position of A: the positions of D its row lands in, and the position of B met at
    each ({a position: {d position: b position}}), and the lane each thread ran in."""
    k = KINDS[kind]
    zero_c = np.zeros((LANES, PER_LANE), k["cd"])
    hits: dict = {}
    lanes = None
    reads_as = set()
    for pa in range(POSITIONS):
        one = np.zeros(POSITIONS)
        one[pa] = 1
        a = encode(one, k["ab"])
        if kind == "iu8":
            # a byte has 256 values and 0 has to mean "nothing here": B, then its complement
            d1, lanes = dev.run(k["probe"], a, encode(np.arange(POSITIONS), k["ab"]), zero_c, k["cd"])
            d2, _ = dev.run(k["probe"], a, encode(255 - np.arange(POSITIONS), k["ab"]), zero_c, k["cd"])
            both = (d1 + d2).reshape(-1)
            # read as unsigned bytes the two add up to 255; as signed ones (the sign operands
            # meaning the opposite of what LLVM's documentation says) to -1
            total = 255 if (both == 255).any() else -1
            reads_as.add("unsigned" if total == 255 else "signed")
            where = np.flatnonzero(both == total)
            hits[pa] = {int(pd): int(d1.reshape(-1)[pd]) & 0xFF for pd in where}
            stray = np.flatnonzero((both != total) & (both != 0))
        else:
            d1, lanes = dev.run(k["probe"], a, encode(np.arange(POSITIONS) + 1, k["ab"]), zero_c, k["cd"])
            flat = d1.reshape(-1)
            where = np.flatnonzero(flat != 0)
            whole = [pd for pd in where if float(flat[pd]).is_integer() and 1 <= flat[pd] <= POSITIONS]
            hits[pa] = {int(pd): int(flat[pd]) - 1 for pd in whole}
            stray = np.array([pd for pd in where if pd not in whole])
        if len(stray):
            raise ProbeError(f"{kind}: a single element of A (position {pa}) left values in D that no single "
                             f"element of B explains (at {stray[:4].tolist()})")
    out = {"hits": hits, "lanes": [int(x) for x in lanes]}
    if kind == "iu8":
        out["unsigned_kernel_reads_bytes_as"] = "/".join(sorted(reads_as))
    return out


def layout(hits: dict) -> dict:
    """The tables a multiply needs, from measure()'s hits: for each register position of A its
    (row, k), of B its (k, column), of C and D its (row, column). Rows, columns and k are numbered
    in the order of the lowest register position that belongs to them. ProbeError if what was
    measured is not a 16x16 multiply."""
    if any(len(h) != 16 for h in hits.values()):
        bad = next(pa for pa, h in hits.items() if len(h) != 16)
        raise ProbeError(f"position {bad} of A reached {len(hits[bad])} elements of D, not the 16 of a row")
    rows: dict = {}                                     # the set of D positions -> row
    for pa in range(POSITIONS):
        rows.setdefault(frozenset(hits[pa]), len(rows))
    ks: dict = {}                                       # the set of B positions -> k
    for pa in range(POSITIONS):
        ks.setdefault(frozenset(hits[pa].values()), len(ks))
    if len(rows) != 16 or len(ks) != 16:
        raise ProbeError(f"{len(rows)} rows and {len(ks)} values of k, not 16 and 16")
    a = [[rows[frozenset(hits[pa])], ks[frozenset(hits[pa].values())]] for pa in range(POSITIONS)]
    b_k, b_d = {}, {}                                   # B position -> k; -> the D positions it reached
    for pa in range(POSITIONS):
        for pd, pb in hits[pa].items():
            if b_k.setdefault(pb, a[pa][1]) != a[pa][1]:
                raise ProbeError(f"position {pb} of B was met by elements of A with different k")
            b_d.setdefault(pb, set()).add(pd)
    if len(b_k) != POSITIONS:
        raise ProbeError(f"{len(b_k)} positions of B took part, not {POSITIONS}")
    cols: dict = {}
    for pd in range(POSITIONS):                         # columns in the order of their lowest D position
        owner = next((frozenset(s) for s in b_d.values() if pd in s), None)
        if owner is None:
            raise ProbeError(f"position {pd} of D was never written")
        cols.setdefault(owner, len(cols))
    if len(cols) != 16 or any(len(c) != 16 for c in cols):
        raise ProbeError(f"{len(cols)} columns, not 16 of 16 elements")
    b = [[b_k[pb], cols[frozenset(b_d[pb])]] for pb in range(POSITIONS)]
    d = [None] * POSITIONS
    for owner, j in cols.items():
        for pd in owner:
            i = next(r for s, r in rows.items() if pd in s)
            d[pd] = [i, j]
    for name, table in (("A", a), ("B", b), ("D", d)):
        if len({tuple(x) for x in table}) != POSITIONS:
            raise ProbeError(f"two register positions of {name} are the same matrix element")
    return {"a": a, "b": b, "d": d}


def matrices(tables: dict, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple:
    """Register-order values (256 each) as the 16x16 matrices the tables say they are."""
    out = []
    for values, table in ((a, tables["a"]), (b, tables["b"]), (c, tables["d"])):
        m = np.zeros((16, 16), np.float64)
        for pos, (r, q) in enumerate(table):
            m[r, q] = values.reshape(-1)[pos]
        out.append(m)
    return tuple(out)


def expected(tables: dict, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """D in register order for A x B + C, by the tables."""
    ma, mb, mc = matrices(tables, a, b, c)
    md = ma @ mb + mc
    return np.array([md[i, j] for i, j in tables["d"]])


def verify(dev: Device, kind: str, tables: dict, seed: int = 7) -> dict:
    """Random matrices through the instruction (signed bytes; whole numbers in the float kinds, so
    that the sum is exact whatever its order), against the tables."""
    k = KINDS[kind]
    rng = np.random.default_rng(seed)
    worst, worst_unsigned = 0.0, 0.0
    for _ in range(4):
        if kind == "iu8":
            a, b = rng.integers(-128, 128, POSITIONS), rng.integers(-128, 128, POSITIONS)
            c = rng.integers(-1000, 1000, POSITIONS)
            ra, rb = encode(a & 0xFF, k["ab"]), encode(b & 0xFF, k["ab"])
        else:
            a, b = rng.integers(-8, 9, POSITIONS), rng.integers(-8, 9, POSITIONS)
            c = rng.integers(-100, 101, POSITIONS)
            ra, rb = encode(a, k["ab"]), encode(b, k["ab"])
        got, _ = dev.run(k["check"], ra, rb, c.reshape(LANES, PER_LANE), k["cd"])
        got = got.reshape(-1).astype(np.float64)
        worst = max(worst, float(np.abs(got - expected(tables, a, b, c)).max()))
        if kind == "iu8":
            worst_unsigned = max(worst_unsigned, float(np.abs(got - expected(tables, a & 0xFF, b & 0xFF, c)).max()))
    out = {"verified": worst == 0.0, "max_error": worst}
    if kind == "iu8":                       # what the kernel built as signed did with the bytes
        out["signed_kernel_reads_bytes_as"] = ("signed" if worst == 0.0 else
                                               "unsigned" if worst_unsigned == 0.0 else "neither")
    return out


def describe(tables: dict) -> str:
    """The layout in a sentence when it is the plain one, else that it is not."""
    a, b, d = (np.array(tables[x]).reshape(LANES, PER_LANE, 2) for x in "abd")
    lane, e = np.meshgrid(np.arange(LANES), np.arange(PER_LANE), indexing="ij")
    forms = {
        "A: lane % 16 is the row, k = 8 * (lane // 16) + position":
            np.array_equal(a[..., 0], lane % 16) and np.array_equal(a[..., 1], 8 * (lane // 16) + e),
        "B: lane % 16 is the column, k = 8 * (lane // 16) + position":
            np.array_equal(b[..., 1], lane % 16) and np.array_equal(b[..., 0], 8 * (lane // 16) + e),
        "C and D: lane % 16 is the column, row = 8 * (lane // 16) + position":
            np.array_equal(d[..., 1], lane % 16) and np.array_equal(d[..., 0], 8 * (lane // 16) + e),
    }
    return "; ".join(f"{text}{'' if ok else ' does NOT hold'}" for text, ok in forms.items())


def probe(hip, image: bytes, kinds=tuple(KINDS)) -> dict:
    """Everything, for a report: {"status", "summary", "kinds": {kind: tables, verified, ...}}."""
    dev = Device(hip, image)
    out: dict = {"kinds": {}}
    for kind in kinds:
        r: dict = {}
        try:
            m = measure(dev, kind)
            r["lanes_in_thread_order"] = m["lanes"] == list(range(LANES))
            if not r["lanes_in_thread_order"]:
                r["lanes"] = m["lanes"]
            if "unsigned_kernel_reads_bytes_as" in m:
                r["unsigned_kernel_reads_bytes_as"] = m["unsigned_kernel_reads_bytes_as"]
            tables = layout(m["hits"])
            r.update(tables)
            r.update(verify(dev, kind, tables))
            r["plain"] = describe(tables)
        except ProbeError as e:
            r["error"] = str(e)
        out["kinds"][kind] = r
    for r in out["kinds"].values():         # the layout stands when only the signs are the other way round
        if r.get("signed_kernel_reads_bytes_as") == "unsigned" and r.get("unsigned_kernel_reads_bytes_as") == "signed":
            r["verified"], r["signs"] = True, "the sign operands mean the opposite of what the kernels were built with"
    good = [k for k, r in out["kinds"].items() if r.get("verified")]
    out["status"] = "pass" if len(good) == len(out["kinds"]) else "fail"
    out["summary"] = (f"layout read and confirmed for {', '.join(good) or 'none'}"
                      + ("" if len(good) == len(out["kinds"]) else
                         "; not for " + ", ".join(k for k in out["kinds"] if k not in good)))
    return out


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="openbroadcast-matrix-probe", description=__doc__.split("\n\n")[0])
    ap.add_argument("--hip", default="", help="AMD's HIP runtime folder (the one with bin\\amdhip64_7.dll)")
    ap.add_argument("--object", default="", help="the probe's code object (default: the bundled one)")
    ap.add_argument("--out", default="", help="write the result here as JSON (default: print it)")
    a = ap.parse_args(argv)
    try:
        path = Path(a.object) if a.object else code_object()
        if path is None or not path.is_file():
            raise ProbeError("the probe's code object is not in this build")
        res = probe(Hip(a.hip or None), path.read_bytes())
    except ProbeError as e:
        res = {"status": "skipped", "summary": str(e)}
    except Exception as e:  # noqa: BLE001  (informational: whatever went wrong is the result)
        res = {"status": "fail", "summary": f"{type(e).__name__}: {e}"}
    text = json.dumps(res, separators=(",", ":"))
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
