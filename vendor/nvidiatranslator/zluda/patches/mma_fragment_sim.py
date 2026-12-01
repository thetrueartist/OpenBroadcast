"""Simulate ZLUDA's mma fallback algorithm on 32 lanes and check it against A@B+C for each shape.

Fragment layouts follow the PTX ISA ("Matrix Fragments for mma.m16n8k16 / m16n8k8 / m8n8k16").
A "chunk" is the content of one 32-bit register: 2 x f16, 4 x s8 or 1 x tf32.
The algorithm mirrors fallback_mma_sync_aligned in zluda_ptx_impl.cpp:
  for j in 0..3: row chunk j  <- DPP quad rotation by j of A registers (same quad)
                 col chunk j  <- ds_bpermute from lane (t*8 + (lane+j)%4) [+4 for the right column]
"""
import numpy as np

rng = np.random.default_rng(0)


def dpp_quad_rotate(vals, j):
    # lane i (in quad) receives from lane (i + j) % 4 of the same quad
    return [vals[(l & ~3) | (((l & 3) + j) & 3)] for l in range(32)]


def bpermute(vals, src_lane_of):
    return [vals[src_lane_of(l)] for l in range(32)]


def run(shape, epc):
    """epc = elements per 32-bit chunk (2 for f16, 4 for s8, 1 for tf32)."""
    M, N, K = shape
    nchunk = K // epc                    # chunks per row of A / column of B
    A = rng.integers(-8, 8, (M, K))
    B = rng.integers(-8, 8, (K, N))
    C = rng.integers(-8, 8, (M, N))
    want = A @ B + C
    g = [l >> 2 for l in range(32)]
    t = [l & 3 for l in range(32)]
    # registers per lane, as chunks (tuples of epc elements) following the PTX ISA layouts
    def a_chunk(row, c):
        return tuple(A[row, c * epc:(c + 1) * epc])
    def b_chunk(col, c):
        return tuple(B[c * epc:(c + 1) * epc, col])
    halves = nchunk // 4                 # 1 (k8 f16, k16 s8, m8n8k16) or 2 (k16 f16, k32 s8, k8 tf32)
    a_regs = []                          # a_regs[r][lane]
    for h in range(halves):
        a_regs.append([a_chunk(g[l], t[l] + 4 * h) for l in range(32)])              # upper rows
        if M == 16:
            a_regs.append([a_chunk(g[l] + 8, t[l] + 4 * h) for l in range(32)])      # lower rows
    # register order in PTX: a0a1 (upper,h0), a2a3 (lower,h0), a4a5 (upper,h1), a6a7 (lower,h1)
    b_regs = [[b_chunk(g[l], t[l] + 4 * h) for l in range(32)] for h in range(halves)]
    out = np.zeros((M, N), dtype=np.int64)
    for l in range(32):
        acc = {}
        upper, lower, left, right = [], [], [], []
        for h in range(halves):
            up_reg = a_regs[h * (2 if M == 16 else 1)]
            lo_reg = a_regs[h * 2 + 1] if M == 16 else None
            for j in range(4):
                upper.append(dpp_quad_rotate(up_reg, j)[l])
                if lo_reg is not None:
                    lower.append(dpp_quad_rotate(lo_reg, j)[l])
                start = t[l] * 8
                left.append(bpermute(b_regs[h], lambda x, j=j, s=start: s + ((x + j) & 3))[l])
                right.append(bpermute(b_regs[h], lambda x, j=j, s=start: s + 4 + ((x + j) & 3))[l])
        dot = lambda r, c: sum(int(x) * int(y) for rc, cc in zip(r, c) for x, y in zip(rc, cc))
        r0, c0 = g[l], t[l] * 2
        out[r0, c0] = C[r0, c0] + dot(upper, left)
        out[r0, c0 + 1] = C[r0, c0 + 1] + dot(upper, right)
        if M == 16:
            out[r0 + 8, c0] = C[r0 + 8, c0] + dot(lower, left)
            out[r0 + 8, c0 + 1] = C[r0 + 8, c0 + 1] + dot(lower, right)
    return bool(np.array_equal(out, want))


cases = {
    "m16n8k16 f16 (existing)": ((16, 8, 16), 2),
    "m16n8k32 s8 (existing)": ((16, 8, 32), 4),
    "m16n8k8 tf32 (new)": ((16, 8, 8), 1),
    "m16n8k8 f16 (new)": ((16, 8, 8), 2),
    "m16n8k16 s8 (new)": ((16, 8, 16), 4),
    "m8n8k16 s8 (new)": ((8, 8, 16), 4),
}
failed = 0
for name, (shape, epc) in cases.items():
    ok = all(run(shape, epc) for _ in range(20))
    failed += not ok
    print(f"{name:26s} {'matches A@B+C' if ok else 'MISMATCH'}")
raise SystemExit(1 if failed else 0)
