/* Texture and surface objects for the executing driver: CUDA's fetch rules (CUDA C++ Programming
 * Guide, "Texture Fetching"). Included by nvcuda_mock.c after its arrays. */
struct xobj {
    int used, surf;
    char *data;
    size_t w, h, pitch;
    unsigned format, channels, addr[2], filter, flags;
    float border[4];
};
#define XOBJS 8192
static struct xobj g_objs[XOBJS];
static unsigned long long g_next_object = 1;

static int obj_resource(struct xobj *o, const int *res) {
    const char *u = (const char *)res + 8;
    if (res[0] == 0) {                                   /* array */
        struct mock_array *a = A(*(void *const *)u);
        if (!a) return -1;
        o->data = a->data; o->w = a->width; o->h = a->height; o->pitch = a->pitch;
        o->format = a->format; o->channels = a->channels;
    } else if (res[0] == 3) {                            /* pitch2D */
        o->data = (char *)(uintptr_t)*(const unsigned long long *)u;
        o->format = *(const unsigned *)(u + 8); o->channels = *(const unsigned *)(u + 12);
        o->w = *(const size_t *)(u + 16); o->h = *(const size_t *)(u + 24); o->pitch = *(const size_t *)(u + 32);
    } else if (res[0] == 2) {                            /* linear */
        o->data = (char *)(uintptr_t)*(const unsigned long long *)u;
        o->format = *(const unsigned *)(u + 8); o->channels = *(const unsigned *)(u + 12);
        size_t elem = format_bytes(o->format) * o->channels;
        o->w = elem ? *(const size_t *)(u + 16) / elem : 0; o->h = 1; o->pitch = o->w * elem;
    } else {
        return -1;
    }
    return 0;
}
MOCKAPI CUresult cuTexObjectCreate(unsigned long long *obj, const int *res, const void *tex, const void *view) { mock_called("cuTexObjectCreate");
    (void)view;
    if (!obj || !res) return CUDA_ERROR_INVALID_VALUE;
    *obj = g_next_object++;
    struct xobj *o = &g_objs[*obj % XOBJS];
    memset(o, 0, sizeof *o);
    int bad = obj_resource(o, res);
    if (tex) {
        const unsigned *t = (const unsigned *)tex;      /* addressMode[3], filterMode, flags, ..., borderColor at 40 */
        o->addr[0] = t[0]; o->addr[1] = t[1]; o->filter = t[3]; o->flags = t[4];
        memcpy(o->border, (const char *)tex + 40, sizeof o->border);
    }
    o->used = !bad;
    LOG("cuTexObjectCreate\t%llu\tresource_type=%d\t%zux%zu\tformat=0x%x\tchannels=%u\taddress=%u,%u\tfilter=%u\tflags=0x%x%s", *obj,
        res[0], o->w, o->h, o->format, o->channels, o->addr[0], o->addr[1], o->filter, o->flags, bad ? "\tUNSUPPORTED" : "");
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuTexObjectDestroy(unsigned long long obj) { mock_called("cuTexObjectDestroy"); g_objs[obj % XOBJS].used = 0; return CUDA_SUCCESS; }
MOCKAPI CUresult cuSurfObjectCreate(unsigned long long *obj, const int *res) { mock_called("cuSurfObjectCreate");
    if (!obj || !res) return CUDA_ERROR_INVALID_VALUE;
    *obj = g_next_object++;
    struct xobj *o = &g_objs[*obj % XOBJS];
    memset(o, 0, sizeof *o);
    o->surf = 1;
    o->used = !obj_resource(o, res);
    LOG("cuSurfObjectCreate\t%llu\tresource_type=%d\t%zux%zu\tformat=0x%x\tchannels=%u", *obj, res[0], o->w, o->h, o->format, o->channels);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuSurfObjectDestroy(unsigned long long obj) { mock_called("cuSurfObjectDestroy"); g_objs[obj % XOBJS].used = 0; return CUDA_SUCCESS; }

static float half_to_float(unsigned short h) {
    unsigned s = h >> 15, e = h >> 10 & 31, m = h & 1023;
    float v = e == 0 ? ldexpf((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf((float)(m | 1024), (int)e - 25);
    return s ? -v : v;
}
/* one texel as the texture would return it: normalised unless the texture reads integers */
static void texel(const struct xobj *o, long long x, long long y, float f[4], int raw[4]) {
    long long n[2] = {(long long)o->w, (long long)o->h}, c[2] = {x, y};
    for (int i = 0; i < 4; i++) { f[i] = 0; raw[i] = 0; }
    for (int a = 0; a < 2; a++) {
        if (c[a] >= 0 && c[a] < n[a]) continue;
        switch (o->addr[a]) {
        case 0: c[a] = (c[a] % n[a] + n[a]) % n[a]; break;                     /* wrap */
        case 2: { long long p = 2 * n[a], m = (c[a] % p + p) % p; c[a] = m < n[a] ? m : p - 1 - m; break; }  /* mirror */
        case 3: for (int i = 0; i < 4; i++) f[i] = o->border[i]; return;       /* border */
        default: c[a] = c[a] < 0 ? 0 : n[a] - 1; break;                        /* clamp */
        }
    }
    const unsigned char *p = (const unsigned char *)o->data + (size_t)c[1] * o->pitch + (size_t)c[0] * format_bytes(o->format) * o->channels;
    int integer = o->flags & 1;
    for (unsigned i = 0; i < o->channels && i < 4; i++) {
        switch (o->format) {
        case 0x01: raw[i] = p[i]; f[i] = integer ? (float)raw[i] : (float)raw[i] / 255.0f; break;
        case 0x08: raw[i] = (signed char)p[i]; f[i] = integer ? (float)raw[i] : fmaxf((float)raw[i] / 127.0f, -1.0f); break;
        case 0x02: raw[i] = ((const unsigned short *)p)[i]; f[i] = integer ? (float)raw[i] : (float)raw[i] / 65535.0f; break;
        case 0x09: raw[i] = ((const short *)p)[i]; f[i] = integer ? (float)raw[i] : fmaxf((float)raw[i] / 32767.0f, -1.0f); break;
        case 0x03: case 0x0a: raw[i] = ((const int *)p)[i]; f[i] = (float)raw[i]; break;
        case 0x10: f[i] = half_to_float(((const unsigned short *)p)[i]); raw[i] = (int)f[i]; break;
        default: f[i] = ((const float *)p)[i]; raw[i] = ((const int *)p)[i]; break;
        }
    }
}
static unsigned long long g_tex_bad;
ZL void zlrt_tex2d(unsigned long long h, float x, float y, void *out, int as_int) {
    const struct xobj *o = &g_objs[h % XOBJS];
    float f[4] = {0};
    int raw[4] = {0};
    if (!o->used || !o->data) {
        if (!g_tex_bad++) LOG("exec\ttexture\t%llu\tnot a texture this driver models", h);
    } else {
        if (o->flags & 2) { x *= (float)o->w; y *= (float)o->h; }             /* normalised coordinates */
        if (o->filter == 0) {
            texel(o, (long long)floorf(x), (long long)floorf(y), f, raw);
        } else {                                                              /* linear, weights in 8 fractional bits */
            float xb = x - 0.5f, yb = y - 0.5f, fx = floorf(xb), fy = floorf(yb);
            float a = floorf((xb - fx) * 256.0f + 0.5f) / 256.0f, b = floorf((yb - fy) * 256.0f + 0.5f) / 256.0f;
            float t[4][4];
            int r[4];
            texel(o, (long long)fx, (long long)fy, t[0], raw);
            texel(o, (long long)fx + 1, (long long)fy, t[1], r);
            texel(o, (long long)fx, (long long)fy + 1, t[2], r);
            texel(o, (long long)fx + 1, (long long)fy + 1, t[3], r);
            for (int i = 0; i < 4; i++)
                f[i] = (1 - a) * (1 - b) * t[0][i] + a * (1 - b) * t[1][i] + (1 - a) * b * t[2][i] + a * b * t[3][i];
        }
    }
    if (as_int) memcpy(out, raw, sizeof raw); else memcpy(out, f, sizeof f);
}
/* sust.b.2d: x counts bytes; a write outside the surface is dropped */
ZL void zlrt_sust2d(unsigned long long h, int x, int y, const void *value, int bytes) {
    const struct xobj *o = &g_objs[h % XOBJS];
    if (!o->used || !o->data) { if (!g_tex_bad++) LOG("exec\tsurface\t%llu\tnot a surface this driver models", h); return; }
    size_t row = o->w * format_bytes(o->format) * o->channels;
    if (x < 0 || y < 0 || (size_t)y >= o->h || (size_t)x + (size_t)bytes > row) return;
    memcpy(o->data + (size_t)y * o->pitch + (size_t)x, value, (size_t)bytes);
}
/* suld.b.2d: x counts bytes; outside the surface reads as zero */
ZL void zlrt_suld2d(unsigned long long h, int x, int y, void *value, int bytes) {
    const struct xobj *o = &g_objs[h % XOBJS];
    if (!o->used || !o->data) { if (!g_tex_bad++) LOG("exec\tsurface\t%llu\tnot a surface this driver models", h); return; }
    size_t row = o->w * format_bytes(o->format) * o->channels;
    if (x < 0 || y < 0 || (size_t)y >= o->h || (size_t)x + (size_t)bytes > row) return;
    memcpy(value, o->data + (size_t)y * o->pitch + (size_t)x, (size_t)bytes);
}
