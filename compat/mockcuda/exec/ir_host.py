"""ZLUDA's linked LLVM IR for a module (amdgcn, LLVM 24 syntax) rewritten for the host's clang 20.

What is kept: every instruction ZLUDA emitted for the PTX, and ZLUDA's own GPU library (ptx_impl)
for everything that is ordinary arithmetic. What is replaced, because it only exists on a GPU:

* the functions of ZLUDA's library that act on a block or a warp (barriers, shuffles, votes, the
  thread and block ids): they become calls into the executor's runtime (zlrt_*);
* AMD's device library (__ockl_*), likewise;
* amdgcn intrinsics that are plain arithmetic: they become zlrt_amdgcn_* calls;
* address spaces: one flat address space on the host.

Writes the host IR and a description of each kernel (parameters, whether it synchronises, shared
arrays, exported globals) for the driver.
"""
import os
import re
import struct
import sys

# ZLUDA's GPU library is kept. What is replaced by the executor's runtime: the parts of it that need
# the HIP runtime, and the functions of AMD's device library that identify the thread or talk to the host.
RUNTIME = re.compile(
    r"__zluda_ptx_impl_(__assertfail|vprintf|tex\w*|suld\w*|sust\w*)$"
    r"|__ockl_(get_\w+|lane_u32|activelane_u32|hostcall\w*|devmem\w*|dm_\w+|sanitizer\w*|hsa_\w+|w[fg]red_\w+|wfany\w*|wfall\w*)$")
# With EXEC_FAST_MMA the integer mma forms are the runtime's (one lane exchange) instead of ZLUDA's
FAST_MMA = re.compile(r"__zluda_ptx_impl_mma_sync_aligned_((m8n8k16|m16n8k16|m16n8k32)_row_col_(satfinite_)?s32_s8_s8_s32"
                      r"|m16n8k16_row_col_(f32_f16_f16_f32|f16_f16_f16_f16))$")
# runtime calls at which a thread waits for the other threads of its block or warp
SYNC = re.compile(r"zlrt_(shared_access|mma_|wmma_|amdgcn_(s_barrier|ds_bpermute|mov_dpp|update_dpp|ballot|readfirstlane|readlane|read_exec)"
                  r"|ockl_(activelane|w[fg]red|wfany|wfall))")

SHARED_BASE = 0x30000000          # exec.c maps this
SHARED_DYNAMIC = 32 << 20         # launch-sized arrays start here: static ones of a module are below

SIZES = {"i8": 1, "i16": 2, "half": 2, "i32": 4, "float": 4, "i64": 8, "double": 8, "ptr": 8}

SHIMS: dict[str, str] = {}
# V_DOT2_F32_F16: two half products and the accumulator, in single precision
SHIMS["zlrt_amdgcn_fdot2"] = """
define internal float @zlrt_amdgcn_fdot2(<2 x half> %a, <2 x half> %b, float %c, i1 %clamp) {
  %a0 = extractelement <2 x half> %a, i32 0
  %a1 = extractelement <2 x half> %a, i32 1
  %b0 = extractelement <2 x half> %b, i32 0
  %b1 = extractelement <2 x half> %b, i32 1
  %x0 = fpext half %a0 to float
  %x1 = fpext half %a1 to float
  %y0 = fpext half %b0 to float
  %y1 = fpext half %b1 to float
  %p0 = fmul float %x0, %y0
  %p1 = fmul float %x1, %y1
  %s = fadd float %p0, %p1
  %r = fadd float %s, %c
  ret float %r
}"""
# V_WMMA_I32_16X16X16_IU8 as RDNA4 has it (two registers of A and B a lane): only in ZLUDA's optimized
# IR (builder.py's EXEC_IR=opt) for gfx12 with ZLUDA_WMMA=1. The fragments go through memory to the
# driver, which exchanges them across the wave (exec.c zlrt_wmma_iu8).
SHIMS["zlrt_amdgcn_wmma_i32_16x16x16_iu8_v8i32_v2i32"] = """
declare void @zlrt_wmma_iu8(i32, i32, i32, ptr, ptr, ptr, ptr)
define internal <8 x i32> @zlrt_amdgcn_wmma_i32_16x16x16_iu8_v8i32_v2i32(i1 %sa, <2 x i32> %a, i1 %sb, <2 x i32> %b, <8 x i32> %c, i1 %clamp) {
  %pa = alloca <2 x i32>, align 16
  %pb = alloca <2 x i32>, align 16
  %pc = alloca <8 x i32>, align 32
  %pd = alloca <8 x i32>, align 32
  store <2 x i32> %a, ptr %pa, align 16
  store <2 x i32> %b, ptr %pb, align 16
  store <8 x i32> %c, ptr %pc, align 32
  %isa = zext i1 %sa to i32
  %isb = zext i1 %sb to i32
  %icl = zext i1 %clamp to i32
  call void @zlrt_wmma_iu8(i32 %isa, i32 %isb, i32 %icl, ptr %pa, ptr %pb, ptr %pc, ptr %pd)
  %d = load <8 x i32>, ptr %pd, align 32
  ret <8 x i32> %d
}"""
# V_DIV_SCALE, V_DIV_FMAS and V_DIV_FIXUP together compute the correctly rounded quotient; the host's
# division is that already, so the fixup divides and the two steps before it pass values through.
for _t, _n in (("float", "f32"), ("double", "f64")):
    for _c in ("", "constrained_"):
        SHIMS[f"zlrt_amdgcn_{_c}div_scale_{_n}"] = f"""
define internal {{ {_t}, i1 }} @zlrt_amdgcn_{_c}div_scale_{_n}({_t} %a, {_t} %b, i1 %s) {{
  %r = select i1 %s, {_t} %a, {_t} %b
  %v = insertvalue {{ {_t}, i1 }} poison, {_t} %r, 0
  %w = insertvalue {{ {_t}, i1 }} %v, i1 false, 1
  ret {{ {_t}, i1 }} %w
}}"""
        SHIMS[f"zlrt_amdgcn_{_c}div_fmas_{_n}"] = f"""
define internal {_t} @zlrt_amdgcn_{_c}div_fmas_{_n}({_t} %a, {_t} %b, {_t} %c, i1 %s) {{
  ret {_t} %a
}}"""
        SHIMS[f"zlrt_amdgcn_{_c}div_fixup_{_n}"] = f"""
define internal {_t} @zlrt_amdgcn_{_c}div_fixup_{_n}({_t} %q, {_t} %den, {_t} %num) {{
  %r = fdiv {_t} %num, %den
  ret {_t} %r
}}"""


FP_LITERAL = re.compile(r"(?<![\w.%@$])(f0x[0-9A-Fa-f]+|[+-]?\d+\.\d+e[+-]\d+|[+-]?(?:inf|qnan|snan|nan)"
                        r"(?:\(0x[0-9A-Fa-f]+\))?)(?![\w.(])")
FP_TYPE = re.compile(r"\b(half|float|double)\b")


def old_fp_literals(ln: str) -> str:
    """LLVM 24 prints f0x<bits>, +inf, +qnan and the shortest decimal that round-trips; clang 20
    reads 0x<double bits> (0xH<bits> for half) and decimals that are exact. The type is the last
    one named before the literal."""
    def sub(m: re.Match) -> str:
        types = FP_TYPE.findall(ln[:m.start()])
        if not types:
            return m.group(0)
        ty, lit = types[-1], m.group(1)
        if lit.startswith("f0x"):
            bits = int(lit[3:], 16)
            if ty == "half":
                return f"0xH{bits:04X}"
            if ty == "float":
                bits = struct.unpack("<Q", struct.pack("<d", struct.unpack("<f", struct.pack("<I", bits))[0]))[0]
            return f"0x{bits:016X}"
        if lit[0].isdigit() or lit[1:2].isdigit():
            if ty == "double":
                return lit
            v = float(lit)
            if ty == "half":
                return "0xH%04X" % struct.unpack("<H", struct.pack("<e", v))[0]
            v = struct.unpack("<f", struct.pack("<f", v))[0]
            return "0x%016X" % struct.unpack("<Q", struct.pack("<d", v))[0]
        neg = lit.startswith("-")
        kind = lit.lstrip("+-").split("(")[0]
        if ty == "half":
            return "0xH%04X" % ({"inf": 0x7C00, "qnan": 0x7E00, "nan": 0x7E00, "snan": 0x7D00}[kind] | (0x8000 if neg else 0))
        return "0x%016X" % ({"inf": 0x7FF0 << 48, "qnan": 0x7FF8 << 48, "nan": 0x7FF8 << 48, "snan": 0x7FF4 << 48}[kind]
                            | ((1 << 63) if neg else 0))
    return FP_LITERAL.sub(sub, ln)


def strip_attrs(ln: str) -> str:
    ln = re.sub(r",? ![a-zA-Z_.0-9]+ ![0-9]+", "", ln)
    ln = re.sub(r" #\d+", "", ln)
    ln = re.sub(r",? addrspace\(\d+\)", "", ln)
    ln = ln.replace("addrspacecast", "bitcast").replace("amdgpu_kernel ", "")
    ln = re.sub(r"\b(nofree|readonly|writeonly|readnone|noundef|nonnull|local_unnamed_addr|unnamed_addr|mustprogress"
                r"|nocallback|nosync|nounwind|speculatable|willreturn|norecurse|samesign|tail|musttail|notail"
                r"|externally_initialized|protected|hidden|nocreateundeforpoison|noalias|nocapture|zeroext|signext"
                r"|returned|immarg|convergent|alwaysinline|noinline|optnone|cold|hot|minsize|optsize|inreg|nest"
                r"|dso_local|fastcc|spir_func|spir_kernel|noreturn|nomerge|strictfp|allocptr|naked|nobuiltin) ", "", ln)
    ln = re.sub(r"byref\((?:[^()]|\([^()]*\))*\) ", "", ln)
    ln = re.sub(r"(byval|sret|preallocated|inalloca|elementtype)\((?:[^()]|\([^()]*\))*\) ", "", ln)
    ln = re.sub(r"(?<![\w.@$])captures\([a-z_, ]*\) ?", "", ln)
    ln = re.sub(r"(?<![\w.@$])range\(i\d+ -?\d+, -?\d+\) ", "", ln)
    ln = re.sub(r"(dereferenceable|dereferenceable_or_null)\(\d+\) ", "", ln)
    ln = re.sub(r"nofpclass\([^)]*\) ", "", ln)
    ln = re.sub(r"initializes\((?:[^()]|\([^()]*\))*\) ", "", ln)
    ln = re.sub(r"(?<![\w.@$])memory\([^)]*\) ?", "", ln)
    ln = re.sub(r"denormal_fpenv\([^)]*\) ?", "", ln)
    ln = re.sub(r"allocsize\([^)]*\) ?", "", ln)
    return ln


FP_NAME = {"half": "f16", "float": "f32", "double": "f64"}
TO_INT_CALL = re.compile(r"call (i\d+) @llvm\.experimental\.constrained\.(fptoui|fptosi)\.(i\d+)\.(f\d+)"
                         r"\(((?:half|float|double) [^,()]+), metadata ![^)]*\)")
TO_INT_INSN = re.compile(r"= (fptoui|fptosi) (half|float|double) ([^ ]+) to (i\d+)$", re.M)


def saturate_conversions(text: str) -> str:
    """AMD's conversion instructions saturate (V_CVT_I32_F32, V_CVT_U32_F32: out of range goes to
    the nearest limit, NaN to 0), and that is what the code ZLUDA emits for a GPU relies on: LLVM's
    fptoui and fptosi leave such inputs undefined, and x86 does something else with them."""
    used = set()

    def call(m: re.Match) -> str:
        used.add((m.group(2), m.group(3), m.group(4)))
        return f"call {m.group(1)} @llvm.{m.group(2)}.sat.{m.group(3)}.{m.group(4)}({m.group(5)})"

    def insn(m: re.Match) -> str:
        used.add((m.group(1), m.group(4), FP_NAME[m.group(2)]))
        return f"= call {m.group(4)} @llvm.{m.group(1)}.sat.{m.group(4)}.{FP_NAME[m.group(2)]}({m.group(2)} {m.group(3)})"

    text = TO_INT_INSN.sub(insn, TO_INT_CALL.sub(call, text))
    names = {v: k for k, v in FP_NAME.items()}
    for op, ity, fty in sorted(used):
        decl = f"declare {ity} @llvm.{op}.sat.{ity}.{fty}({names[fty]})"
        if decl not in text:
            text += decl + "\n"
    return text


ATOMIC_ACCESS = re.compile(r"\b(load|store) atomic (.*?)(?: syncscope\(\"[^\"]*\"\))? (?:unordered|monotonic|acquire|release|acq_rel|seq_cst)(?=,|$)")
SHARED_ACCESS = re.compile(r"^\s+(?:%[\w.]+ = )?(?:load|store|atomicrmw|cmpxchg)\b.*\bptr addrspace\(3\) (?!@llvm)[%@][\w.$]+(?:,| to|$)")
DIVISION = re.compile(r"^(\s*%[\w.]+ = )(udiv|sdiv|urem|srem)( exact)? (i\d+) (.+), ([^,\n]+)$", re.M)


def guard_divisions(text: str) -> str:
    """A GPU does not trap on an integer division by zero (or INT_MIN / -1); x86 does. The result is
    what NVIDIA's GPUs give: all ones for a quotient, the dividend for a remainder."""
    used = set()

    def sub(m: re.Match) -> str:
        head, op, ty, a, b = m.group(1), m.group(2), m.group(4), m.group(5), m.group(6).strip()
        if re.fullmatch(r"-?\d+", b) and int(b) not in (0, -1):
            return m.group(0)
        used.add((op, ty))
        return f"{head}call {ty} @zlh_{op}_{ty}({ty} {a}, {ty} {b})"

    text = DIVISION.sub(sub, text)
    for op, ty in sorted(used):
        signed = op[0] == "s"
        low = "-" + str(1 << (int(ty[1:]) - 1))
        ovf = (f"  %m = icmp eq {ty} %b, -1\n  %n = icmp eq {ty} %a, {low}\n  %o = and i1 %m, %n\n  %g = or i1 %z, %o\n"
               if signed else "  %g = or i1 %z, false\n  %o = or i1 false, false\n")
        on_zero = "-1" if op.endswith("div") else "%a"
        on_ovf = "%a" if op.endswith("div") else "0"
        text += f"""
define internal {ty} @zlh_{op}_{ty}({ty} %a, {ty} %b) alwaysinline {{
  %z = icmp eq {ty} %b, 0
{ovf}  %d = select i1 %g, {ty} 1, {ty} %b
  %q = {op} {ty} %a, %d
  %r0 = select i1 %o, {ty} {on_ovf}, {ty} %q
  %r = select i1 %z, {ty} {on_zero}, {ty} %r0
  ret {ty} %r
}}
"""
    return text


def split_args(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def type_size(ty: str) -> tuple[int, int]:
    """(bytes, natural alignment) of a parameter's type."""
    ty = ty.strip()
    if ty in SIZES:
        return SIZES[ty], SIZES[ty]
    m = re.fullmatch(r"\[(\d+) x (.+)\]", ty)
    if m:
        n, a = type_size(m.group(2))
        return int(m.group(1)) * n, a
    m = re.fullmatch(r"<(\d+) x (.+)>", ty)
    if m:
        n, a = type_size(m.group(2))
        return int(m.group(1)) * n, int(m.group(1)) * n
    raise ValueError(f"parameter type {ty!r} is not modelled")


def kernel_params(line: str) -> list[tuple[int, int]]:
    inside = line[line.index("(", line.index("@")) + 1:]
    depth, end = 1, 0
    for end, ch in enumerate(inside):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0:
            break
    params = []
    for arg in split_args(inside[:end]):
        m = re.search(r"byref\(((?:[^()]|\([^()]*\))*)\)", arg)
        if not m:
            raise ValueError(f"kernel parameter without byref: {arg!r}")
        size, align = type_size(m.group(1))
        a = re.search(r"\balign (\d+)", arg)
        params.append((size, int(a.group(1)) if a else align))
    return params


PRIVATE_TO_INT = re.compile(r"^(\s*)(%[\w.$-]+) = ptrtoint ptr addrspace\(5\) (%[\w.$-]+) to i32$")
INT_TO_PRIVATE = re.compile(r"^(\s*)(%[\w.$-]+) = inttoptr i32 (%[\w.$-]+|-?\d+) to ptr addrspace\(5\)$")
PRIVATE_ALLOCA = re.compile(r"^\s*(%[\w.$-]+) = alloca .*addrspace\(5\)")


def private_addresses(lines: list[str]) -> list[str]:
    """ZLUDA's optimized IR (EXEC_IR=opt) keeps a private address in 32 bits, as the GPU's are: an
    offset into the work-item's scratch. On the host a private object is on the fiber's stack, and
    32 bits of its address are no address. Within a function the offsets go from its first private
    object instead: ptrtoint gives the distance from it, inttoptr adds the offset to it."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith("define "):
            out.append(lines[i])
            i += 1
            continue
        j = i
        while not lines[j].startswith("}"):
            j += 1
        body = lines[i:j + 1]
        i = j + 1
        if not any(PRIVATE_TO_INT.match(l) or INT_TO_PRIVATE.match(l) for l in body):
            out += body
            continue
        base = next((m.group(1) for l in body for m in [PRIVATE_ALLOCA.match(l)] if m), None)
        if base is None:
            raise ValueError("a private address in 32 bits in a function without private objects")
        for l in body:
            m = PRIVATE_TO_INT.match(l)
            if m:
                ind, r, p = m.groups()
                t = "%zlp." + r[1:]                     # named: a numbered value cannot take a suffix
                out += [f"{ind}{t}.p = ptrtoint ptr addrspace(5) {p} to i64",
                        f"{ind}{t}.b = ptrtoint ptr addrspace(5) {base} to i64",
                        f"{ind}{t}.d = sub i64 {t}.p, {t}.b",
                        f"{ind}{r} = trunc i64 {t}.d to i32"]
                continue
            m = INT_TO_PRIVATE.match(l)
            if m:
                ind, r, x = m.groups()
                t = "%zlp." + r[1:]
                out += [f"{ind}{t}.x = sext i32 {x} to i64",
                        f"{ind}{r} = getelementptr i8, ptr addrspace(5) {base}, i64 {t}.x"]
                continue
            out.append(l)
    return out


def convert(src: str) -> tuple[str, list[str]]:
    kernels: dict[str, list[tuple[int, int]]] = {}
    ftz: dict[str, int] = {}
    shared: dict[str, int] = {}
    exported: list[tuple[str, int]] = []
    shared_at: dict[str, int | None] = {}
    shared_top = 0
    out = []
    lines = private_addresses(src.splitlines())
    i = 0
    defined = set(re.findall(r"^define [^@]*@([\w.$]+)\(", src, re.M))
    fast = bool(os.environ.get("EXEC_FAST_MMA"))
    replaced = {n for n in defined if RUNTIME.match(n) or (fast and FAST_MMA.match(n))}
    for nm in re.findall(r"^declare [^@]*@([\w.$]+)\(", src, re.M):
        if RUNTIME.match(nm) or nm.startswith(("__ockl_", "__zluda_ptx_impl_")):
            replaced.add(nm)
    rename = {nm: "zlrt_" + nm.replace("__zluda_ptx_impl_", "").lstrip("_") for nm in replaced}
    rename_re = re.compile(r"@(" + "|".join(sorted(map(re.escape, rename), key=len, reverse=True)) + r")\b") \
        if rename else None
    while i < len(lines):
        ln = lines[i]
        i += 1
        if ln.startswith(("target ", "source_filename", "; ModuleID", "attributes #", "!", "; Function Attrs")):
            continue
        if ln.startswith("define "):
            name = re.match(r"define [^@]*@([\w.$]+)\(", ln).group(1)
            if name in replaced:                       # the runtime's instead
                while not lines[i - 1].startswith("}"):
                    i += 1
                continue
            if "amdgpu_kernel" in ln:
                kernels[name] = kernel_params(ln)
                # the kernel's f32 denormal mode when it starts: denormal_fpenv(all[, float: f32])
                env = re.search(r"denormal_fpenv\(([^)]*)\)", lines[i - 2] if i >= 2 else "")
                modes = [m.strip() for m in env.group(1).split(",")] if env else []
                f32 = next((m.split(":")[1].strip() for m in modes if m.startswith("float:")),
                           next((m for m in modes if ":" not in m), "ieee"))
                ftz[name] = int(f32 != "ieee")
        if ln.startswith("declare ") and re.search(r"@([\w.$]+)\(", ln).group(1) in replaced:
            continue
        g = re.match(r"@([\w.$]+) = (.*?)addrspace\(3\) global (\S.*?)( undef| zeroinitializer| poison)?(, align \d+)?$", ln)
        if g:
            # Shared memory is at a fixed address below 4 GiB that the driver maps: NVIDIA's PTX keeps
            # shared addresses in 32-bit registers, as it may (on a GPU they are small offsets). Blocks
            # run one at a time, so every kernel's arrays can live in the same place. An array sized
            # by the launch starts where CUDA puts it: after the static ones.
            name, ty, align = g.group(1), g.group(3), g.group(5) or ""
            n = type_size(ty)[0]
            shared[name] = n
            a = max(int(align.split()[-1]) if align else 1, 16)
            if n:
                shared_top = (shared_top + a - 1) // a * a
                shared_at[name] = shared_top
                shared_top += n
            else:
                shared_at[name] = None
            continue
        if re.match(r"@[\w.$]+ = ", ln):
            name = re.match(r"@([\w.$]+)", ln).group(1)
            is_dev = re.search(r"addrspace\(1\) (externally_initialized )?(global|constant)", ln) is not None
            ln = re.sub(r"= (external |internal |private |weak |linkonce_odr |weak_odr |common )?"
                        r"(hidden |protected )?", lambda m: "= " + (m.group(1) or ""), ln, count=1)
            if is_dev and not re.match(r"@[\w.$]+ = (internal|private|external) ", ln):
                ln = re.sub(r"= (weak |linkonce_odr |weak_odr |common )?", "= dllexport ", ln, count=1)
                ty = re.search(r"addrspace\(1\) (?:externally_initialized )?(?:global|constant) (.*?)(?: zeroinitializer| undef| poison| \[| c\"| <| \{|, align| -?\d| 0x)", lines[i - 1] + ", align")
                try:
                    exported.append((name, type_size(ty.group(1))[0]))
                except (ValueError, AttributeError):
                    exported.append((name, 0))
        # A GPU runs the lanes of a warp in lockstep, and hand-written kernels rely on it: every lane
        # stores to shared memory, then every lane loads what the others stored, with no barrier
        # (TensorRT's cuDNN kernels). Each shared access is therefore a point where the lane lets the
        # rest of its warp catch up.
        shared_access = SHARED_ACCESS.search(ln) is not None
        ln = strip_attrs(ln)
        if "atomic" in ln:      # threads run one at a time here: an atomic load or store is a plain one
            ln = ATOMIC_ACCESS.sub(r"\1 \2", ln)
        if shared_access:
            out.append("  call void @zlrt_shared_access()")
        if FP_TYPE.search(ln):
            ln = old_fp_literals(ln)
        ln = re.sub(r"(getelementptr(?: inbounds)?) (nuw|nusw)", r"\1", ln)
        ln = re.sub(r"\btrunc (nuw |nsw )+", "trunc ", ln)
        ln = ln.replace("llvm.maximumnum", "llvm.maxnum").replace("llvm.minimumnum", "llvm.minnum")
        ln = re.sub(r"(@llvm\.[\w.]*?)((?:\.p\d+)+)", lambda m: m.group(1) + re.sub(r"\.p\d+", ".p0", m.group(2)), ln)
        ln = re.sub(r"@llvm\.amdgcn\.([\w.]+)", lambda m: "@zlrt_amdgcn_" + m.group(1).replace(".", "_"), ln)
        if rename_re and "@" in ln:
            ln = rename_re.sub(lambda m: "@" + rename[m.group(1)], ln)
        ln = re.sub(r"^(define [^@]*@[\w.$]+\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))[^{]*\{", r"\1 {", ln)
        ln = re.sub(r"^(declare [^@]*@[\w.$]+\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)).*$", r"\1", ln)
        if ln.startswith("define "):
            ln = re.sub(r"^define (weak |linkonce_odr |weak_odr |internal |private )?", "define internal ", ln)
        out.append(ln)
    text = "\n".join(out) + "\n"
    text = guard_divisions(text)
    text = saturate_conversions(text)
    if shared_top > SHARED_DYNAMIC:
        raise ValueError(f"{shared_top} bytes of static shared memory in one module")
    for name, at in shared_at.items():
        address = SHARED_BASE + (SHARED_DYNAMIC if at is None else at)
        text = re.sub(r"@" + re.escape(name) + r"(?![\w.$])", f"inttoptr (i64 {address} to ptr)", text)
    for name in kernels:
        text = re.sub(r"^define internal (void @" + re.escape(name) + r"\()", r"define dllexport \1", text, flags=re.M)
    # the runtime functions that replaced bodies: shims for those that return a vector, declarations
    # (with the types of a call site) for the rest
    def shimmed(nm: str) -> bool:
        return nm in SHIMS or re.fullmatch(r"zlrt_(texobj_2d_v4_(s32|f32)_f32|su[sl][td]obj_b_2d_v\d_b\d+|mma_sync_\w+)", nm) is not None

    text = "\n".join(l for l in text.split("\n")
                     if not (l.startswith("declare ") and shimmed(re.search(r"@([\w.$]+)\(", l).group(1))))
    have = set(re.findall(r"^declare [^@]*@(zlrt_\w+)\(", text, re.M))
    extra = []
    for nm in sorted(set(re.findall(r"@(zlrt_\w+)", text)) - have):
        if nm in SHIMS:
            extra.append(SHIMS[nm])
            continue
        m = re.search(r"call (?:[a-z]+ )*?((?:<[^>]+>|\{[^}]*\}|[\w.]+)) @" + nm + r"\(([^\n]*)\)\s*$", text, re.M)
        if not m:
            continue
        types = [a.rsplit(" ", 1)[0] if " " in a else a for a in split_args(m.group(2))]
        t = re.fullmatch(r"zlrt_texobj_2d_v4_(s32|f32)_f32", nm)
        u = re.fullmatch(r"zlrt_sustobj_b_2d_v(\d)_b(\d+)", nm)
        f = re.fullmatch(r"zlrt_mma_sync_aligned_(m8n8k16|m16n8k16|m16n8k32)_row_col_(satfinite_)?s32_s8_s8_s32", nm)
        h = re.fullmatch(r"zlrt_mma_sync_aligned_m16n8k16_row_col_(f32_f16_f16_f32|f16_f16_f16_f16)", nm)
        if h:       # an f16 mma, likewise
            ret = m.group(1)
            extra.append(f"""declare void @zlrt_mma_f16(i32, ptr, ptr, ptr, ptr)
define internal {ret} @{nm}({types[0]} %a, {types[1]} %b, {types[2]} %c) {{
  %pa = alloca {types[0]}, align 16
  %pb = alloca {types[1]}, align 16
  %pc = alloca {types[2]}, align 16
  %pd = alloca {ret}, align 16
  store {types[0]} %a, ptr %pa, align 16
  store {types[1]} %b, ptr %pb, align 16
  store {types[2]} %c, ptr %pc, align 16
  call void @zlrt_mma_f16(i32 {int(h.group(1).startswith("f32"))}, ptr %pa, ptr %pb, ptr %pc, ptr %pd)
  %r = load {ret}, ptr %pd, align 16
  ret {ret} %r
}}""")
            continue
        if f:       # an integer mma: the fragments go through memory
            shape = ("m8n8k16", "m16n8k16", "m16n8k32").index(f.group(1))
            ret = m.group(1)
            extra.append(f"""declare void @zlrt_mma_s8(i32, i32, ptr, ptr, ptr, ptr)
define internal {ret} @{nm}({types[0]} %a, {types[1]} %b, {types[2]} %c) {{
  %pa = alloca {types[0]}, align 16
  %pb = alloca {types[1]}, align 16
  %pc = alloca {types[2]}, align 16
  %pd = alloca {ret}, align 16
  store {types[0]} %a, ptr %pa, align 16
  store {types[1]} %b, ptr %pb, align 16
  store {types[2]} %c, ptr %pc, align 16
  call void @zlrt_mma_s8(i32 {shape}, i32 {int(bool(f.group(2)))}, ptr %pa, ptr %pb, ptr %pc, ptr %pd)
  %r = load {ret}, ptr %pd, align 16
  ret {ret} %r
}}""")
            continue
        if t:       # a texture fetch: the vectors go through memory, the driver's C does the rest
            ret = "<4 x float>" if t.group(1) == "f32" else "<4 x i32>"
            extra.append(f"""declare void @zlrt_tex2d(i64, float, float, ptr, i32)
define internal {ret} @{nm}(i64 %t, <2 x float> %c) {{
  %x = extractelement <2 x float> %c, i32 0
  %y = extractelement <2 x float> %c, i32 1
  %o = alloca {ret}, align 16
  call void @zlrt_tex2d(i64 %t, float %x, float %y, ptr %o, i32 {int(t.group(1) == "s32")})
  %r = load {ret}, ptr %o, align 16
  ret {ret} %r
}}""")
        elif re.fullmatch(r"zlrt_suldobj_b_2d_v(\d)_b(\d+)", nm):     # a surface read
            w = re.fullmatch(r"zlrt_suldobj_b_2d_v(\d)_b(\d+)", nm)
            ret = m.group(1)
            extra.append(f"""declare void @zlrt_suld2d(i64, i32, i32, ptr, i32)
define internal {ret} @{nm}(i64 %t, <2 x i32> %c) {{
  %x = extractelement <2 x i32> %c, i32 0
  %y = extractelement <2 x i32> %c, i32 1
  %o = alloca {ret}, align 16
  store {ret} zeroinitializer, ptr %o, align 16
  call void @zlrt_suld2d(i64 %t, i32 %x, i32 %y, ptr %o, i32 {int(w.group(1)) * int(w.group(2)) // 8})
  %r = load {ret}, ptr %o, align 16
  ret {ret} %r
}}""")
        elif u:     # a surface write
            vt = types[2]
            extra.append(f"""declare void @zlrt_sust2d(i64, i32, i32, ptr, i32)
define internal void @{nm}(i64 %t, <2 x i32> %c, {vt} %v) {{
  %x = extractelement <2 x i32> %c, i32 0
  %y = extractelement <2 x i32> %c, i32 1
  %o = alloca {vt}, align 16
  store {vt} %v, ptr %o, align 16
  call void @zlrt_sust2d(i64 %t, i32 %x, i32 %y, ptr %o, i32 {int(u.group(1)) * int(u.group(2)) // 8})
  ret void
}}""")
        else:
            extra.append(f"declare {m.group(1)} @{nm}({', '.join(types)})")
    seen, uniq = set(), []
    for chunk in extra:                                # the shims share one declaration
        for part in chunk.strip().split("\n"):
            if part.startswith("declare") and part in seen:
                continue
            seen.add(part)
            uniq.append(part)
    text += "\n" + "\n".join(uniq) + "\n"

    # which kernels can wait for other threads: the call graph down from each
    calls: dict[str, set[str]] = {}
    cur = None
    for ln in text.splitlines():
        m = re.match(r"define [^@]*@([\w.$]+)\(", ln)
        if m:
            cur = m.group(1)
            calls[cur] = set()
        elif cur and "@" in ln:
            calls[cur].update(re.findall(r"@([\w.$]+)\(", ln))
        if ln.startswith("}"):
            cur = None

    def syncs(fn: str, seen: set[str]) -> bool:
        if fn in seen:
            return False
        seen.add(fn)
        return any(SYNC.match(c) or (c in calls and syncs(c, seen)) for c in calls.get(fn, ()))

    meta = []
    for name, params in kernels.items():
        meta.append("K\t%s\t%d\t%d\t%s\t%d" % (name, syncs(name, set()), len(params),
                                               ",".join(f"{s}:{a}" for s, a in params) or "-", ftz.get(name, 0)))
    meta += [f"S\t{n}\t{b}" for n, b in shared.items()]
    meta += [f"G\t{n}\t{b}" for n, b in exported]
    return text, meta


if __name__ == "__main__":
    text, meta = convert(open(sys.argv[1]).read())
    open(sys.argv[2], "w").write(text)
    open(sys.argv[3], "w").write("\n".join(meta) + "\n")
