"""Replays one kernel launch from a driver snapshot in the translator's PTX interpreter and compares
what the interpreter writes with what the simulator wrote.

    replay.py <snapshot .before> [--blocks 0,1,5] [--original]

The interpreter is an independent implementation of PTX (Python, from the PTX ISA), so agreement
says ZLUDA's code for the kernel (and this simulator) computed what the PTX says. --original runs
the PTX as NVIDIA shipped it instead of what the translator's PTX pass made of it.
"""
from __future__ import annotations

import argparse
import bisect
import re
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import builder  # noqa: E402
import common  # noqa: E402

common.sasslift_dir()
from sasslift import ptxinterp as pi  # noqa: E402


def read_memory(f) -> list[tuple[int, bytearray]]:
    (n,) = struct.unpack("<I", f.read(4))
    out = []
    for _ in range(n):
        base, size = struct.unpack("<QQ", f.read(16))
        out.append((base, bytearray(f.read(size))))
    return sorted(out)


def read_before(path: Path) -> dict:
    with open(path, "rb") as f:
        assert f.read(4) == b"ZSNP"
        s = {}
        (n,) = struct.unpack("<I", f.read(4)); s["kernel"] = f.read(n).decode()
        (n,) = struct.unpack("<I", f.read(4)); s["dump"] = f.read(n).decode()
        s["grid"] = struct.unpack("<3I", f.read(12)); s["block"] = struct.unpack("<3I", f.read(12))
        (s["smem"], s["variant"], np_) = struct.unpack("<3I", f.read(12))
        s["params"] = []
        for _ in range(np_):
            (size,) = struct.unpack("<I", f.read(4))
            s["params"].append(f.read(size))
        s["memory"] = read_memory(f)
    return s


class SnapMemory(pi.Memory):
    """The interpreter's memory with the snapshot's device allocations at their own addresses."""

    def __init__(self, regions):
        super().__init__(size=1 << 26, window_size=1 << 26)
        self.regions = regions
        self.bases = [b for b, _ in regions]
        self.written: dict[int, int] = {}          # address -> length, device memory only
        self.shared_lo = self.shared_hi = 0        # the block's shared memory, to find reads before writes
        self.shared_init = bytearray()
        self.uninit = None
        self.touched_shared = False

    def _locate(self, addr, n, what, space):
        i = bisect.bisect_right(self.bases, addr) - 1
        if i >= 0:
            base, buf = self.regions[i]
            if addr + n <= base + len(buf):
                if space in ("shared", "local"):
                    raise pi.InterpError(f"a .{space} {what} reaches global memory at {addr:#x}")
                if what == "store":
                    self.written[addr] = max(self.written.get(addr, 0), n)
                return buf, addr - base
            if addr < base + len(buf) + 65536:
                raise pi.InterpError(f"{what} of {n} bytes at {addr:#x} runs past the allocation at {base:#x} (+{len(buf)})")
        if self.shared_lo <= addr < self.shared_hi:
            self.touched_shared = True
            o = addr - self.shared_lo
            if what == "store":
                self.shared_init[o:o + n] = b"\1" * n
            elif self.shared_init[o:o + n] != b"\1" * n:
                self.uninit = (o, n)
        return super()._locate(addr, n, what, space)


def one_line_statements(ptx: str) -> str:
    """NVIDIA's PTX writes some instructions over several lines (mma: one operand a line); the
    interpreter reads one statement a line."""
    out, pending = [], ""
    for line in ptx.split("\n"):
        code = line.split("//")[0].rstrip()
        if pending:
            pending += " " + code.strip()
            if ";" in code:
                out.append(pending)
                pending = ""
            continue
        first = code.strip().split(" ")[0] if code.strip() else ""
        if first.startswith(("mma.", "wmma.", "ldmatrix.", "@")) and ";" not in code or code.rstrip().endswith(","):
            if first and not first.startswith((".", "//")) and ";" not in code and not code.strip().endswith((":", "{", "}", "(")):
                pending = code.strip()
                continue
        out.append(line)
    return "\n".join(out)


WARP_OPS = {"shfl", "vote", "redux", "ldmatrix", "movmatrix", "mma", "activemask"}


class Block(pi.Group):
    """A block whose threads each follow their own path: a thread runs until it reaches an
    operation on its warp or a barrier, and those happen once the threads that take part are there
    (what exec.c's scheduler does; pi.Group itself requires every thread to take the same branches)."""

    def _mma(self, insn, active) -> None:
        """The 8-bit integer shapes the interpreter does not have (PTX ISA, "Matrix fragments for
        mma.m8n8k16 / mma.m16n8k16 with .u8 or .s8 integer type")."""
        mods = insn.mods
        shape = next((m for m in mods if m.startswith("m") and "n" in m and "k" in m), "")
        types = [m for m in mods if m in ("f16", "f32", "bf16", "s8", "u8", "s32")]
        if shape not in ("m8n8k16", "m16n8k16") or len(types) != 4 or types[1] not in ("s8", "u8"):
            return super()._mma(insn, active)
        rows = 8 if shape == "m8n8k16" else 16
        sat = "satfinite" in mods
        vec = [[x.strip() for x in pi._split_args(arg.strip().strip("{}"))] for arg in insn.args[:4]]

        def a_pos(i, g, q):
            return (g if i < 4 else g + 8), q * 4 + (i & 3)

        def c_pos(i, g, q):
            return (g if i < 2 else g + 8), q * 2 + (i & 1)

        def elems(word, ty):
            bs = [(word >> (8 * j)) & 0xFF for j in range(4)]
            return [v - 256 if ty == "s8" and v > 127 else v for v in bs]

        for w in self._whole_warps(insn, active):
            A = [[0] * 16 for _ in range(rows)]
            B = [[0] * 8 for _ in range(16)]
            C = [[0] * 8 for _ in range(rows)]
            for t in range(self.WARP):
                lane, g, q = self.lanes[w + t], t >> 2, t % 4
                for i, v in enumerate(e for n in vec[1] for e in elems(lane.read(n, 32), types[1])):
                    r, c = a_pos(i, g, q)
                    A[r][c] = v
                for i, v in enumerate(e for n in vec[2] for e in elems(lane.read(n, 32), types[2])):
                    B[q * 4 + i][g] = v
                for i, n in enumerate(vec[3]):
                    r, c = c_pos(i, g, q)
                    C[r][c] = pi._signed(lane.read(n, 32), 32)
            for t in range(self.WARP):
                lane, g, q = self.lanes[w + t], t >> 2, t % 4
                for i, n in enumerate(vec[0]):
                    r, c = c_pos(i, g, q)
                    v = sum(A[r][k] * B[k][c] for k in range(16)) + C[r][c]
                    if sat:
                        v = max(-2**31, min(2**31 - 1, v))
                    lane.write(n, v & 0xFFFFFFFF, 32)

    def run_free(self, threads, max_steps: int = 500_000_000) -> None:
        n, insns = self.width, self.p.insns
        for lane, th in zip(self.lanes, threads):
            lane.thread, lane.regs, lane.preds = th, {}, {}
            # `.local` is per thread (Interpreter.run_thread does this for a thread run alone)
            lane.local_base = {name: lane.mem.alloc(max(nbytes, 1), window=True) for name, nbytes in self.p.local.items()}
        pcs, state = [0] * n, ["run"] * n
        steps = 0
        self.uninit_reads = []
        while True:
            for w0 in range(0, n, self.WARP):
                lanes = range(w0, min(w0 + self.WARP, n))
                yielded = False
                while True:
                    for i in lanes:
                        if state[i] != "run":
                            continue
                        lane, pc = self.lanes[i], pcs[i]
                        while True:
                            if pc >= len(insns):
                                state[i] = "done"
                                break
                            insn = insns[pc]
                            op = insn.op
                            if op in WARP_OPS:
                                state[i] = "wait"
                                break
                            skip = insn.pred is not None and lane.preds.get(insn.pred[0], False) == insn.pred[1]
                            if op in ("bar", "barrier"):
                                if skip:
                                    pc += 1
                                    continue
                                state[i] = "bar"
                                break
                            if skip or op in ("membar", "fence"):
                                pc += 1
                                continue
                            steps += 1
                            try:
                                nxt = lane.execute(insn, pc)
                            except pi.InterpError as e:
                                raise pi.InterpError(f"thread {i} at {pc}: {insn.raw!r}: {e}") from None
                            if lane.mem.uninit is not None:
                                self.uninit_reads.append((i, pc, insn.raw, lane.mem.uninit))
                                lane.mem.uninit = None
                            if nxt is None:
                                state[i] = "done"
                                break
                            pc = nxt
                            if lane.mem.touched_shared:      # lockstep: the rest of the warp catches up
                                lane.mem.touched_shared = False
                                yielded = True
                                break
                        pcs[i] = pc
                    if yielded:
                        yielded = False
                        continue
                    waiting = [i for i in lanes if state[i] == "wait"]
                    if not waiting:
                        break
                    pc0 = min(pcs[i] for i in waiting)
                    insn = insns[pc0]
                    running = [False] * n
                    for i in waiting:
                        if pcs[i] == pc0:
                            running[i] = not (insn.pred is not None
                                              and self.lanes[i].preds.get(insn.pred[0], False) == insn.pred[1])
                    if any(running):
                        if insn.op == "activemask":
                            mask = sum(1 << (i - w0) for i in lanes if running[i])
                            for i in lanes:
                                if running[i]:
                                    self.lanes[i].write(insn.args[0], mask, 32)
                        else:
                            getattr(self, {"shfl": "_shuffle", "vote": "_vote", "redux": "_redux", "ldmatrix": "_ldmatrix",
                                           "movmatrix": "_movmatrix", "mma": "_mma"}[insn.op])(insn, running)
                    for i in waiting:
                        if pcs[i] == pc0:
                            pcs[i] += 1
                            state[i] = "run"
                if steps > max_steps:
                    raise pi.InterpError("step limit exceeded")
            if all(s_ == "done" for s_ in state):
                return
            bars = [i for i in range(n) if state[i] == "bar"]
            if not bars:
                raise pi.InterpError("threads are waiting and none is at a barrier")
            for i in bars:
                pcs[i] += 1
                state[i] = "run"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("--blocks", default="0")
    ap.add_argument("--original", action="store_true")
    ap.add_argument("--scalar", action="store_true", help="threads one at a time (no warp operations)")
    ap.add_argument("--dump-root", default="")
    ap.add_argument("--after-dir", default="")
    ap.add_argument("--save-writes", default="", help="write the interpreter's stores (address, bytes) to this file")
    a = ap.parse_args()
    before = Path(a.before)
    s = read_before(before)
    if a.after_dir:        # the memory a stand-alone run of the kernel left (ksnap.py)
        after = sorted((b, bytearray((Path(a.after_dir) / f"after_{b:x}.bin").read_bytes())) for b, _ in s["memory"])
    else:
        with open(before.with_suffix(".after"), "rb") as f:
            after = read_memory(f)
    dump = s["dump"].replace("\\", "/")
    dump = Path(dump[2:] if dump[1:2] == ":" else dump)
    if a.dump_root:
        dump = Path(a.dump_root) / dump.name
    image = dump.read_bytes()
    log: list[str] = []
    if a.original:
        ptxs, sass = builder.split_image(image)
        if not ptxs:
            sys.exit("the image has no PTX: only the translated code exists")
        ptx = ptxs[-1]
    else:
        ptx = builder.choose_ptx(image, s["kernel"] if builder.is_lazy(image) else None, log)
    # the interpreter's entry pattern wants "{" right after the parameter list
    ptx = re.sub(r"\)\s*((?:\.(?:maxntid|reqntid|minnctapersm|maxnctapersm|noreturn|pragma)[^\n{]*\n\s*)+)\{", ")\n{", ptx)
    ptx = one_line_statements(ptx)
    prog = pi.parse_ptx(ptx, s["kernel"])
    if len(prog.params) != len(s["params"]):
        sys.exit(f"{len(prog.params)} parameters in the PTX, {len(s['params'])} in the launch")
    params = {p.name: data for p, data in zip(prog.params, s["params"])}
    mem = SnapMemory(s["memory"])
    grid, block = s["grid"], s["block"]
    size = block[0] * block[1] * block[2]
    print(f"{s['kernel'][:100]}  grid={grid} block={block} smem={s['smem']} variant={s['variant']}")
    global_base = pi._alloc_data(prog, mem)
    nblocks = grid[0] * grid[1] * grid[2]
    wanted = range(nblocks) if a.blocks == "all" else [int(b) % nblocks for b in a.blocks.split(",")]
    after_bases = [b for b, _ in after]
    total = wrong = 0
    for b in wanted:
        bx, by, bz = b % grid[0], b // grid[0] % grid[1], b // (grid[0] * grid[1])
        mem.written.clear()
        mem._wnext = pi.WINDOW_BASE
        t0 = time.time()
        shared_base = pi._alloc_shared(prog, mem, s["smem"])
        threads = [pi.Thread((tx, ty, tz), (bx, by, bz), block, grid)
                   for tz in range(block[2]) for ty in range(block[1]) for tx in range(block[0])]
        try:
            if a.scalar:
                interp = pi.Interpreter(prog, mem, params, shared_base, global_base=global_base)
                for t in threads:
                    interp.run_thread(t, max_steps=50_000_000)
            else:
                blk = Block(prog, mem, params, size, shared_base, global_base)
                if shared_base:
                    sizes = pi._shared_sizes(prog, s["smem"])
                    mem.shared_lo = min(shared_base.values())
                    mem.shared_hi = max(shared_base[k] + sizes[k] for k in shared_base)
                    mem.shared_init = bytearray(mem.shared_hi - mem.shared_lo)
                blk.run_free(threads)
                if blk.uninit_reads:
                    print(f"  {len(blk.uninit_reads)} loads of shared memory the block had not written; first:")
                    seen = set()
                    for i, pc, raw, (o, nn) in blk.uninit_reads:
                        if pc in seen:
                            continue
                        seen.add(pc)
                        print(f"      thread {i} at {pc}: {raw}   (offset {o}, {nn} bytes)")
                        if len(seen) >= 12:
                            break
        except pi.InterpError as e:
            print(f"  block {bx},{by},{bz}: the interpreter stopped: {str(e)[:300]}")
            return 2
        bad = []
        nbytes = 0
        for addr, n in sorted(mem.written.items()):
            i = bisect.bisect_right(mem.bases, addr) - 1
            base, buf = mem.regions[i]
            mine = bytes(buf[addr - base:addr - base + n])
            j = bisect.bisect_right(after_bases, addr) - 1
            abase, abuf = after[j]
            theirs = bytes(abuf[addr - abase:addr - abase + n])
            nbytes += n
            if mine != theirs:
                bad.append((addr, mine, theirs))
        if a.save_writes:
            with open(a.save_writes, "ab") as wf:
                for addr, n in sorted(mem.written.items()):
                    i = bisect.bisect_right(mem.bases, addr) - 1
                    base, buf = mem.regions[i]
                    wf.write(struct.pack("<QI", addr, n) + bytes(buf[addr - base:addr - base + n]))
        total += nbytes
        wrong += len(bad)
        print(f"  block {bx},{by},{bz}: {len(mem.written)} stores, {nbytes} bytes, {len(bad)} differ  ({time.time() - t0:.0f} s)")
        rel = []
        for addr, mine, theirs in bad:
            if len(mine) == 4:
                x, y = struct.unpack("<f", mine)[0], struct.unpack("<f", theirs)[0]
                if x == x and y == y and abs(x) < 1e30 and abs(y) < 1e30:
                    rel.append(abs(x - y) / max(abs(x), abs(y), 1e-30))
        if rel:
            rel.sort()
            print(f"      as float32: relative difference median {rel[len(rel) // 2]:.3g}, max {rel[-1]:.3g}; "
                  f"{sum(r > 1e-3 for r in rel)} of {len(rel)} above 1e-3")
        for addr, mine, theirs in bad[:6]:
            i = bisect.bisect_right(mem.bases, addr) - 1
            f = f"  ({struct.unpack('<f', mine)[0]:.6g} vs {struct.unpack('<f', theirs)[0]:.6g})" if len(mine) == 4 else ""
            print(f"      {addr:#x} (+{addr - mem.bases[i]}): interpreter {mine.hex()}  simulator {theirs.hex()}{f}")
    print("AGREE" if not wrong else f"DISAGREE: {wrong} stores differ")
    return 0 if not wrong else 1


if __name__ == "__main__":
    sys.exit(main())
