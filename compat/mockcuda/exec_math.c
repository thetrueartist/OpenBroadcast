/* AMD instructions that are plain arithmetic, as the kernels' DLLs import them (see exec.c).
 * Semantics from AMD's instruction-set reference for the operations ZLUDA's library uses. */
#include <math.h>
#include <xmmintrin.h>

/* S_SETREG on the MODE register, as ZLUDA emits it (emit_set_mode): rounding (offset 0) and
 * denormals (offset 4), four bits each: f32 in the low two, f16 and f64 in the high two. The host
 * has one mode for all types; it follows f32, and a different f16/f64 mode is counted. */
static unsigned long long g_mode_split;
ZL void zlrt_amdgcn_s_setreg(int reg, int value) {
    unsigned csr = _mm_getcsr();
    unsigned f32 = (unsigned)value & 3, other = (unsigned)value >> 2 & 3;
    if (f32 != other) g_mode_split++;
    if (reg == 6145) {                      /* 0 nearest, 1 +inf, 2 -inf, 3 zero */
        static const unsigned rc[4] = {0x0000, 0x4000, 0x2000, 0x6000};
        csr = (csr & ~0x6000u) | rc[f32];
    } else if (reg == 6401) {               /* 0 flush (inputs and results), 3 keep */
        csr = f32 == 0 ? (csr | 0x8040u) : (csr & ~0x8040u);
    } else {
        LOG("exec\tsetreg\t%d\tnot modelled", reg);
    }
    _mm_setcsr(csr);
}

static int sat32(long long v, int clamp) {
    if (clamp) { if (v > 2147483647LL) return 2147483647; if (v < -2147483647LL - 1) return -2147483647 - 1; }
    return (int)v;
}
/* V_DOT4: four byte products added to the accumulator */
ZL int zlrt_amdgcn_sdot4(int a, int b, int c, int clamp) {
    long long r = c;
    for (int i = 0; i < 4; i++) r += (long long)(signed char)(a >> 8 * i) * (signed char)(b >> 8 * i);
    return sat32(r, clamp & 1);
}
ZL int zlrt_amdgcn_udot4(unsigned a, unsigned b, unsigned c, int clamp) {
    unsigned long long r = c;
    for (int i = 0; i < 4; i++) r += (unsigned long long)(a >> 8 * i & 255) * (b >> 8 * i & 255);
    return (int)((clamp & 1) && r > 0xFFFFFFFFull ? 0xFFFFFFFFu : (unsigned)r);
}
ZL int zlrt_amdgcn_sudot4(int a_signed, int a, int b_signed, int b, int c, int clamp) {
    long long r = c;
    for (int i = 0; i < 4; i++) {
        int x = (a_signed & 1) ? (signed char)(a >> 8 * i) : (a >> 8 * i & 255);
        int y = (b_signed & 1) ? (signed char)(b >> 8 * i) : (b >> 8 * i & 255);
        r += (long long)x * y;
    }
    return sat32(r, clamp & 1);
}
/* V_PERM_B32: each selector byte picks a byte of {s0, s1} (s1 is bytes 0-3), or a constant */
ZL unsigned zlrt_amdgcn_perm(unsigned s0, unsigned s1, unsigned sel) {
    unsigned char in[8];
    for (int i = 0; i < 4; i++) { in[i] = (unsigned char)(s1 >> 8 * i); in[4 + i] = (unsigned char)(s0 >> 8 * i); }
    unsigned r = 0;
    for (int i = 0; i < 4; i++) {
        unsigned s = sel >> 8 * i & 255, b;
        if (s >= 13) b = 0xFF;
        else if (s == 12) b = 0;
        else if (s >= 8) b = (in[2 * (s - 8) + 1] & 0x80) ? 0xFF : 0;
        else b = in[s];
        r |= b << 8 * i;
    }
    return r;
}
ZL unsigned zlrt_amdgcn_ubfe_i32(unsigned src, unsigned off, unsigned width) {
    off &= 31; width &= 31;
    return width ? (src >> off) & ((1u << width) - 1) : 0;
}
ZL int zlrt_amdgcn_sbfe_i32(int src, unsigned off, unsigned width) {
    off &= 31; width &= 31;
    if (!width) return 0;
    unsigned v = ((unsigned)src >> off) & ((1u << width) - 1);
    return (int)(v << (32 - width)) >> (32 - width);
}
ZL unsigned zlrt_amdgcn_mbcnt_lo(unsigned mask, unsigned base) {
    unsigned lane = X.cur->lin & 31, m = mask & ((1u << lane) - 1), n = 0;
    while (m) { n += m & 1; m >>= 1; }
    return n + base;
}
ZL unsigned zlrt_amdgcn_mbcnt_hi(unsigned mask, unsigned base) { (void)mask; return base; }
ZL float zlrt_amdgcn_rcp_f32(float x) { return 1.0f / x; }
ZL float zlrt_amdgcn_constrained_rcp_f32(float x) { return 1.0f / x; }
ZL double zlrt_amdgcn_rcp_f64(double x) { return 1.0 / x; }
ZL double zlrt_amdgcn_constrained_rcp_f64(double x) { return 1.0 / x; }
ZL float zlrt_amdgcn_rsq_f32(float x) { return 1.0f / sqrtf(x); }
ZL float zlrt_amdgcn_constrained_rsq_f32(float x) { return 1.0f / sqrtf(x); }
ZL float zlrt_amdgcn_sqrt_f32(float x) { return sqrtf(x); }
ZL float zlrt_amdgcn_constrained_sqrt_f32(float x) { return sqrtf(x); }
ZL float zlrt_amdgcn_exp2_f32(float x) { return exp2f(x); }
ZL float zlrt_amdgcn_constrained_exp2_f32(float x) { return exp2f(x); }
ZL float zlrt_amdgcn_log_f32(float x) { return log2f(x); }          /* V_LOG_F32 is base 2 */
ZL float zlrt_amdgcn_constrained_log_f32(float x) { return log2f(x); }
ZL float zlrt_amdgcn_fmed3_f32(float a, float b, float c) {
    float lo = fminf(a, b), hi = fmaxf(a, b);
    return fmaxf(lo, fminf(hi, c));
}
ZL float zlrt_amdgcn_frexp_mant_f32(float x) { int e; return isfinite(x) ? frexpf(x, &e) : x; }
ZL int zlrt_amdgcn_frexp_exp_i32_f32(float x) { int e = 0; if (isfinite(x) && x != 0) frexpf(x, &e); return e; }
ZL float zlrt_amdgcn_fract_f32(float x) { float f = x - floorf(x); return f < 0x1.fffffep-1f ? f : 0x1.fffffep-1f; }
ZL float zlrt_amdgcn_trig_preop_f32(float x, int n) { (void)n; return x; }
