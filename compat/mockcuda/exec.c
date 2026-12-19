/* Execution for the mock driver (MOCKCUDA_EXEC=1): kernels really run, on the CPU.
 *
 * A module image is handed to the builder (compat/mockcuda/exec/builder.py), which does what the
 * patched ZLUDA's loader does (PTX as shipped, or the translator's PTX), compiles it with ZLUDA's
 * compiler and turns ZLUDA's LLVM IR into a DLL for this process. A launch then runs every block
 * and every thread of the grid:
 *
 *   - a kernel that never waits for other threads is called once per thread;
 *   - one that does (bar.sync, or an operation on the warp: shfl, mma, ldmatrix, vote) runs each
 *     thread of a block on a fiber. A warp operation is a rendezvous: every thread of the warp that
 *     reaches one deposits its operand and waits until all the others have, as lanes of a wave do.
 *
 * Device memory is host memory with unmapped pages after each allocation, so a kernel that leaves
 * its buffers faults; the fault is logged with the kernel, block, thread and address.
 *
 * This says whether the code ZLUDA would give the GPU computes the right thing. It says nothing
 * about AMD's runtime (HIP) or compiler back end, and timing means nothing.
 *
 * Included by nvcuda_mock.c after its types.
 */

#include <xmmintrin.h>
#include <immintrin.h>
static int g_exec;                       /* MOCKCUDA_EXEC */
static size_t g_shared_limit = 65536;    /* what a block may have: AMD's local data share */
static CRITICAL_SECTION g_xlock;         /* one launch at a time */
static volatile LONG g_reqs;
static long g_faults;

#define XMAXP 64
typedef void (*kfn)(void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, void *,
                    void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, void *,
                    void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, void *,
                    void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, void *,
                    void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, void *, void *,
                    void *, void *, void *, void *);

struct xkernel {
    char name[4096];
    kfn entry;
    int sync, nparams, ftz;
    unsigned psize[XMAXP], palign[XMAXP];
    struct xmodule *xm;
    struct xkernel *next;
};
struct xmodule {
    HMODULE dll;
    char prefix[MAX_PATH];
    struct xkernel *kernels;
    size_t static_shared;      /* the largest static shared array (one kernel per module when lazy) */
    struct xglobal { char name[4096]; size_t size; struct xglobal *next; } *globals;
    struct xmodule *next;
};

/* ---- asking the builder ------------------------------------------------------------------- */
static int builder_ask(struct module *m, const char *only, int probe, char *prefix, char *status, size_t nstatus) {
    LONG id = InterlockedIncrement(&g_reqs);
    char req[MAX_PATH], tmp[MAX_PATH], done[MAX_PATH];
    snprintf(prefix, MAX_PATH, "%s\\x%05ld", g_dump_dir, (long)id);
    snprintf(req, sizeof req, "%s.req", prefix);
    snprintf(tmp, sizeof tmp, "%s.req.tmp", prefix);
    snprintf(done, sizeof done, "%s.done", prefix);
    const char *base = strrchr(m->dump, '\\');
    FILE *f = fopen(tmp, "wb");
    if (!f) { snprintf(status, nstatus, "error cannot write the request"); return -1; }
    fprintf(f, "image=%s\n", base ? base + 1 : m->dump);
    if (only) fprintf(f, "only=%s\n", only);
    char limit[64];
    if (GetEnvironmentVariableA("ZLUDA_SHARED_MEMORY_LIMIT", limit, sizeof limit)) fprintf(f, "limit=%s\n", limit);
    /* the calling process's matrix switch (ZLUDA patch 0014), so two workers can differ in it */
    char wmma[16];
    fprintf(f, "wmma=%s\n", GetEnvironmentVariableA("ZLUDA_WMMA", wmma, sizeof wmma) && wmma[0] == '1' && !wmma[1] ? "1" : "");
    if (probe) fprintf(f, "probe=1\n");
    fclose(f);
    MoveFileA(tmp, req);
    for (int waited = 0; waited < 3600 * 50; waited++) {
        f = fopen(done, "rb");
        if (f) {
            size_t n = fread(status, 1, nstatus - 1, f);
            fclose(f);
            status[n] = 0;
            char *nl = strchr(status, '\n');
            if (nl) *nl = 0;
            return strncmp(status, "error", 5) ? 0 : -1;
        }
        Sleep(20);
    }
    snprintf(status, nstatus, "error the builder did not answer");
    return -1;
}

static struct xmodule *xmodule_load(const char *prefix) {
    char path[MAX_PATH];
    snprintf(path, sizeof path, "%s.dll", prefix);
    HMODULE dll = LoadLibraryA(path);
    if (!dll) { LOG("exec\tload_failed\t%s\twin32=%lu", path, GetLastError()); return NULL; }
    struct xmodule *xm = (struct xmodule *)calloc(1, sizeof *xm);
    xm->dll = dll;
    snprintf(xm->prefix, sizeof xm->prefix, "%s", prefix);
    snprintf(path, sizeof path, "%s.meta", prefix);
    FILE *f = fopen(path, "rb");
    static char line[65536];
    while (f && fgets(line, sizeof line, f)) {
        char *tab[8] = {0};
        int n = 0;
        for (char *p = line; n < 8 && p; n++) {
            tab[n] = p;
            p = strchr(p, '\t');
            if (p) *p++ = 0;
        }
        for (int i = 0; i < n; i++) tab[i][strcspn(tab[i], "\r\n")] = 0;
        if (line[0] == 'K' && n >= 4) {
            struct xkernel *k = (struct xkernel *)calloc(1, sizeof *k);
            snprintf(k->name, sizeof k->name, "%s", tab[1]);
            k->sync = atoi(tab[2]);
            k->nparams = atoi(tab[3]);
            k->entry = (kfn)(void *)GetProcAddress(dll, k->name);
            k->ftz = n >= 6 ? atoi(tab[5]) : 0;
            const char *p = n >= 5 ? tab[4] : "";
            for (int i = 0; i < k->nparams && i < XMAXP && *p && *p != 0x2d; i++) {
                k->psize[i] = (unsigned)strtoul(p, (char **)&p, 10);
                if (*p == ':') k->palign[i] = (unsigned)strtoul(p + 1, (char **)&p, 10);
                if (*p == ',') p++;
            }
            k->xm = xm;
            k->next = xm->kernels;
            xm->kernels = k;
            if (!k->entry) LOG("exec\tno_entry\t%s", k->name);
        } else if (line[0] == 'S' && n >= 3) {
            size_t b = (size_t)strtoull(tab[2], NULL, 10);
            if (b > xm->static_shared) xm->static_shared = b;
        } else if (line[0] == 'G' && n >= 3) {
            struct xglobal *g = (struct xglobal *)calloc(1, sizeof *g);
            snprintf(g->name, sizeof g->name, "%s", tab[1]);
            g->size = (size_t)strtoull(tab[2], NULL, 10);
            g->next = xm->globals;
            xm->globals = g;
        }
    }
    if (f) fclose(f);
    return xm;
}

static struct xkernel *xmodule_kernel(struct xmodule *xm, const char *name) {
    for (struct xkernel *k = xm ? xm->kernels : NULL; k; k = k->next)
        if (!strcmp(k->name, name)) return k;
    return NULL;
}

/* A module as it is loaded: built whole, unless it is machine code too large for that. */
static CUresult exec_module_load(struct module *m) {
    char prefix[MAX_PATH], status[1024];
    if (!m->size) return CUDA_SUCCESS;
    if (builder_ask(m, NULL, 1, prefix, status, sizeof status)) {
        LOG("exec\tmodule\tid=%d\t%s", m->id, status);
        return 300;
    }
    if (!strcmp(status, "lazy")) {
        m->lazy = 1;
        LOG("exec\tmodule\tid=%d\tlazy", m->id);
        return CUDA_SUCCESS;
    }
    if (builder_ask(m, NULL, 0, prefix, status, sizeof status) || !(m->x = xmodule_load(prefix))) {
        LOG("exec\tmodule\tid=%d\t%s", m->id, status);
        return 300;
    }
    int n = 0;
    for (struct xkernel *k = m->x->kernels; k; k = k->next) n++;
    LOG("exec\tmodule\tid=%d\tbuilt\tkernels=%d", m->id, n);
    return CUDA_SUCCESS;
}

static struct xkernel *exec_find(struct module *m, const char *name, struct xmodule **where) {
    if (!m->lazy) { *where = m->x; return xmodule_kernel(m->x, name); }
    for (struct xmodule *xm = m->x; xm; xm = xm->next) {
        struct xkernel *k = xmodule_kernel(xm, name);
        if (k) { *where = xm; return k; }
    }
    char prefix[MAX_PATH], status[1024];
    if (builder_ask(m, name, 0, prefix, status, sizeof status)) {
        LOG("exec\tkernel\tmod=%d\t%s\t%s", m->id, name, status);
        return NULL;
    }
    struct xmodule *xm = xmodule_load(prefix);
    if (!xm) return NULL;
    xm->next = m->x;
    m->x = xm;
    *where = xm;
    return xmodule_kernel(xm, name);
}

/* cuModuleGetFunction / cuLibraryGetKernel */
static CUresult exec_resolve(struct func *f) {
    if (f->resolved) return f->xk ? CUDA_SUCCESS : CUDA_ERROR_NOT_FOUND;
    f->resolved = 1;
    struct xmodule *xm = NULL;
    f->xk = exec_find(f->mod, f->name, &xm);
    if (!f->xk) { LOG("exec\tnot_found\tmod=%d\t%s", f->mod->id, f->name); return CUDA_ERROR_NOT_FOUND; }
    /* the variant with its shared memory in global memory, if the module carries one (ZLUDA patch 0004) */
    char name[4200];
    snprintf(name, sizeof name, "%s__gshared", f->name);
    f->gs_variant = xmodule_kernel(xm, name);
    snprintf(name, sizeof name, "%s__gshared_cfg", f->name);
    f->gs_cfg = f->gs_variant ? (unsigned long long *)(void *)GetProcAddress(xm->dll, name) : NULL;
    if (f->gs_variant && !f->gs_cfg) { LOG("exec\tgshared_unusable\t%s", f->name); f->gs_variant = NULL; }
    f->static_shared = f->gs_cfg ? (size_t)f->gs_cfg[2] : (f->mod->lazy ? xm->static_shared : 0);
    LOG("exec\tkernel\tmod=%d\t%s\tsync=%d\tparams=%d\tvariant=%d\tstatic_shared=%zu", f->mod->id, f->name,
        f->xk->sync, f->xk->nparams, f->gs_variant != NULL, f->static_shared);
    return CUDA_SUCCESS;
}

static void *exec_global(struct module *m, const char *name, size_t *size) {
    for (struct xmodule *xm = m->x; xm; xm = xm->next)
        for (struct xglobal *g = xm->globals; g; g = g->next)
            if (!strcmp(g->name, name)) { *size = g->size; return (void *)GetProcAddress(xm->dll, name); }
    return NULL;
}

/* ---- running a kernel --------------------------------------------------------------------- */
enum { T_RUN, T_WAIT, T_BARRIER, T_DONE };
struct xthread { void *fiber; int state; unsigned tid[3], lin, csr; unsigned long long dep; unsigned frag[10]; int has_frag; };
static struct {
    kfn entry;
    void *argv[XMAXP];
    unsigned ntid[3], nctaid[3], ctaid[3];
    struct xthread *cur;
    void *sched;
    struct xthread *pool;
    int npool;
    unsigned long long snap[32];
    unsigned snap_mask;
    unsigned fsnap[32][10];
    const char *kernel;
    int fibers;
    unsigned csr0;
    int running;
    unsigned long long rendezvous, barriers, inactive_reads;
} X;

static void call_kernel(void) {
    void **a = X.argv;
    _mm_setcsr(X.csr0);                      /* every thread starts in the kernel's mode */
    X.entry(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15],
            a[16], a[17], a[18], a[19], a[20], a[21], a[22], a[23], a[24], a[25], a[26], a[27], a[28], a[29], a[30],
            a[31], a[32], a[33], a[34], a[35], a[36], a[37], a[38], a[39], a[40], a[41], a[42], a[43], a[44], a[45],
            a[46], a[47], a[48], a[49], a[50], a[51], a[52], a[53], a[54], a[55], a[56], a[57], a[58], a[59], a[60],
            a[61], a[62], a[63]);
}

static void CALLBACK fiber_main(void *arg) {
    struct xthread *t = (struct xthread *)arg;
    for (;;) {
        call_kernel();
        t->state = T_DONE;
        SwitchToFiber(X.sched);
    }
}

static void yield_as(int state) {
    struct xthread *t = X.cur;
    t->state = state;
    t->csr = _mm_getcsr();                   /* the thread's rounding and denormal mode goes with it */
    SwitchToFiber(X.sched);
    _mm_setcsr(t->csr);
}

/* A warp operation: leave `v`, wait for the warp, then read what the other lanes left. */
static void rendezvous(unsigned long long v) {
    X.cur->dep = v;
    X.rendezvous++;
    yield_as(T_WAIT);
}
static unsigned long long lane_value(unsigned lane) {
    lane &= 31;
    if (!(X.snap_mask >> lane & 1)) { X.inactive_reads++; return 0; }
    return X.snap[lane];
}

/* the pool never moves: fibers keep a pointer into it */
static void pool_reserve(int nthreads) {
    if (!X.pool) {
        X.pool = (struct xthread *)calloc(1024, sizeof *X.pool);
        X.npool = 0;
    }
    for (; X.npool < nthreads && X.npool < 1024; X.npool++)
        X.pool[X.npool].fiber = CreateFiberEx(0x10000, 0x100000, 0, fiber_main, &X.pool[X.npool]);
}

static void run_block(int sync) {
    unsigned nx = X.ntid[0], ny = X.ntid[1], nz = X.ntid[2];
    int n = (int)(nx * ny * nz);
    X.fibers = sync;
    if (!sync) {
        struct xthread t = {0};
        X.cur = &t;
        for (unsigned z = 0; z < nz; z++) for (unsigned y = 0; y < ny; y++) for (unsigned x = 0; x < nx; x++) {
            t.tid[0] = x; t.tid[1] = y; t.tid[2] = z; t.lin = x + nx * (y + ny * z);
            call_kernel();
        }
        return;
    }
    pool_reserve(n);
    for (int i = 0; i < n; i++) {
        struct xthread *t = &X.pool[i];
        t->lin = (unsigned)i;
        t->tid[0] = (unsigned)i % nx; t->tid[1] = (unsigned)i / nx % ny; t->tid[2] = (unsigned)i / (nx * ny);
        t->state = T_RUN;
    }
    for (;;) {
        int barrier = 0, done = 0;
        for (int w = 0; w < n; w += 32) {
            int hi = w + 32 < n ? w + 32 : n;
            for (;;) {                                  /* the warp, until it waits for the block or ends */
                int running = 0;
                for (int i = w; i < hi; i++)
                    if (X.pool[i].state == T_RUN) { X.cur = &X.pool[i]; SwitchToFiber(X.pool[i].fiber); running += X.pool[i].state == T_RUN; }
                if (running) continue;                  /* lanes that stopped at a shared access go on together */
                unsigned mask = 0;
                for (int i = w; i < hi; i++)
                    if (X.pool[i].state == T_WAIT) {
                        mask |= 1u << (i - w); X.snap[i - w] = X.pool[i].dep;
                        if (X.pool[i].has_frag) { memcpy(X.fsnap[i - w], X.pool[i].frag, sizeof X.pool[i].frag); X.pool[i].has_frag = 0; }
                    }
                if (!mask) break;
                X.snap_mask = mask;
                for (int i = w; i < hi; i++) if (X.pool[i].state == T_WAIT) X.pool[i].state = T_RUN;
            }
            for (int i = w; i < hi; i++) { barrier += X.pool[i].state == T_BARRIER; done += X.pool[i].state == T_DONE; }
        }
        if (done == n) break;
        if (!barrier) { LOG("exec\tstuck\t%s", X.kernel); break; }
        X.barriers++;
        for (int i = 0; i < n; i++) if (X.pool[i].state == T_BARRIER) X.pool[i].state = T_RUN;
    }
}

static struct alloc *alloc_near(uintptr_t p, long long *off) {
    struct alloc *best = NULL;
    unsigned long long bd = ~0ull;
    for (struct alloc *a = g_allocs; a; a = a->next) {
        unsigned long long d = p >= a->base ? p - a->base : a->base - p;
        if (d < bd) { bd = d; best = a; }
    }
    if (best) *off = (long long)(p - best->base);
    return best;
}

static LONG CALLBACK exec_fault(EXCEPTION_POINTERS *e) {
    DWORD code = e->ExceptionRecord->ExceptionCode;
    if (!X.running || (code != EXCEPTION_ACCESS_VIOLATION && code != EXCEPTION_ILLEGAL_INSTRUCTION &&
                       code != EXCEPTION_INT_DIVIDE_BY_ZERO && code != EXCEPTION_STACK_OVERFLOW))
        return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t addr = code == EXCEPTION_ACCESS_VIOLATION ? (uintptr_t)e->ExceptionRecord->ExceptionInformation[1] : 0;
    long long off = 0;
    struct alloc *a = alloc_near(addr, &off);
    struct xthread *t = X.cur;
    LOG("exec\tfault\t%s\tcode=0x%lx\t%s\taddress=0x%llx\tblock=%u,%u,%u\tthread=%u,%u,%u\tnearest=%s0x%llx+%lld (size %zu)",
        X.kernel, code, code == EXCEPTION_ACCESS_VIOLATION ? (e->ExceptionRecord->ExceptionInformation[0] ? "write" : "read") : "-",
        (unsigned long long)addr, X.ctaid[0], X.ctaid[1], X.ctaid[2], t ? t->tid[0] : 0, t ? t->tid[1] : 0, t ? t->tid[2] : 0,
        a ? (a->host ? "host " : "") : "none ", a ? (unsigned long long)a->base : 0ull, off, a ? a->size : (size_t)0);
    if (g_log) fflush(g_log);
    g_faults++;
    TerminateProcess(GetCurrentProcess(), 86);
    return EXCEPTION_CONTINUE_SEARCH;
}

struct launch {
    struct func *f;
    unsigned grid[3], block[3], smem;
    void *argv[XMAXP];
    void *arena;
};

/* The arguments, copied: each where its alignment puts it (CUDA's layout of a parameter buffer). */
static int launch_args(struct launch *l, void **params, void **extra) {
    struct xkernel *k = l->f->xk;
    size_t off = 0, total = 0;
    size_t offs[XMAXP];
    if (k->nparams > XMAXP) return -1;
    for (int i = 0; i < k->nparams; i++) {
        size_t a = k->palign[i] ? k->palign[i] : 1;
        off = (off + a - 1) / a * a;
        offs[i] = off;
        off += k->psize[i];
    }
    total = off;
    l->arena = _aligned_malloc(total + 64, 64);
    memset(l->arena, 0, total + 64);
    const unsigned char *buf = NULL;
    size_t bufsize = 0;
    for (int j = 0; extra && j < 16 && extra[j] != (void *)0; j += 2) {
        if (extra[j] == (void *)1) buf = (const unsigned char *)extra[j + 1];
        if (extra[j] == (void *)2 && extra[j + 1]) bufsize = *(size_t *)extra[j + 1];
    }
    if (buf) {
        memcpy(l->arena, buf, bufsize < total ? bufsize : total);
        if (bufsize != total) LOG("exec\targs_size\t%s\tbuffer=%zu\tkernel=%zu", k->name, bufsize, total);
    } else {
        for (int i = 0; i < k->nparams; i++)
            if (params && params[i]) memcpy((char *)l->arena + offs[i], params[i], k->psize[i]);
    }
    for (int i = 0; i < XMAXP; i++) l->argv[i] = i < k->nparams ? (char *)l->arena + offs[i] : NULL;
    return 0;
}

/* ---- snapshots: the launch and all device memory before it, and what it changed -------------
 * MOCKCUDA_SNAP=<folder>, MOCKCUDA_SNAP_RUNS=<a-b,c,...> (the numbers of the "exec run" log lines)
 * or MOCKCUDA_SNAP_KERNEL=<part of a kernel's name> (its first MOCKCUDA_SNAP_COUNT executions). */
static char g_snap_dir[MAX_PATH], g_snap_runs[1024], g_snap_kernel[512];
static long g_run_seq, g_snap_left = 1;
static int snap_wanted(const char *kernel, long seq) {
    if (!g_snap_dir[0]) return 0;
    if (g_snap_kernel[0]) {
        if (!strstr(kernel, g_snap_kernel) || g_snap_left <= 0) return 0;
        g_snap_left--;
        return 1;
    }
    for (const char *p = g_snap_runs; *p;) {
        char *e;
        long a = strtol(p, &e, 10), b = a;
        if (*e == '-') b = strtol(e + 1, &e, 10);
        if (seq >= a && seq <= b) return 1;
        p = *e ? e + 1 : e;
    }
    return 0;
}
static void snap_memory(FILE *f) {
    unsigned n = 0;
    for (struct alloc *a = g_allocs; a; a = a->next) n += !a->host;
    fwrite(&n, 4, 1, f);
    for (struct alloc *a = g_allocs; a; a = a->next) {
        if (a->host) continue;
        unsigned long long base = a->base, size = a->size;
        fwrite(&base, 8, 1, f); fwrite(&size, 8, 1, f);
        fwrite((void *)a->base, 1, a->size, f);
    }
}
static void snap_before(struct launch *l, struct xkernel *k, int variant, long seq) {
    char path[MAX_PATH];
    snprintf(path, sizeof path, "%s\\%06ld.before", g_snap_dir, seq);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    const char *dump = l->f->mod->dump;
    unsigned len;
    fwrite("ZSNP", 4, 1, f);
    len = (unsigned)strlen(l->f->name); fwrite(&len, 4, 1, f); fwrite(l->f->name, 1, len, f);
    len = (unsigned)strlen(dump); fwrite(&len, 4, 1, f); fwrite(dump, 1, len, f);
    fwrite(l->grid, 4, 3, f); fwrite(l->block, 4, 3, f); fwrite(&l->smem, 4, 1, f);
    unsigned v = (unsigned)variant; fwrite(&v, 4, 1, f);
    unsigned np = (unsigned)l->f->xk->nparams; fwrite(&np, 4, 1, f);
    for (unsigned i = 0; i < np; i++) {
        fwrite(&l->f->xk->psize[i], 4, 1, f);
        fwrite(l->argv[i], 1, l->f->xk->psize[i], f);
    }
    snap_memory(f);
    fclose(f);
    LOG("exec\tsnap\t%ld\t%s", seq, k->name);
}
static void snap_after(long seq) {
    char path[MAX_PATH];
    snprintf(path, sizeof path, "%s\\%06ld.after", g_snap_dir, seq);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    snap_memory(f);
    fclose(f);
}

static CUresult launch_run(struct launch *l) {
    struct func *f = l->f;
    struct xkernel *k = f->xk;
    unsigned long long blocks = (unsigned long long)l->grid[0] * l->grid[1] * l->grid[2];
    EnterCriticalSection(&g_xlock);
    if (f->static_shared + l->smem > g_shared_limit) {
        if (!f->gs_variant) {
            LOG("exec\tshared_over_limit\t%s\tstatic=%zu\tdynamic=%u\tno variant: HIP refuses this launch", f->name,
                f->static_shared, l->smem);
            LeaveCriticalSection(&g_xlock);
            return CUDA_ERROR_INVALID_VALUE;
        }
        /* GlobalShared::prepare: one slice per block, the stride and the block count only grow */
        size_t need = (f->static_shared + l->smem + 15) / 16 * 16;
        if (need < f->gs_stride) need = f->gs_stride;
        if (blocks < f->gs_blocks) blocks = f->gs_blocks;
        if (!f->gs_buffer || need * blocks > f->gs_bytes) {
            f->gs_bytes = need * blocks;
            f->gs_buffer = mem_alloc(f->gs_bytes, 0);
        }
        if (need != f->gs_stride || f->gs_cfg[0] != (unsigned long long)(uintptr_t)f->gs_buffer)
            LOG("exec\tshared_in_global\t%s\tstatic=%zu\tdynamic=%u\tblocks=%llu\tstride=%zu", f->name, f->static_shared,
                l->smem, blocks, need);
        f->gs_stride = need; f->gs_blocks = blocks;
        f->gs_cfg[0] = (unsigned long long)(uintptr_t)f->gs_buffer;
        f->gs_cfg[1] = need;
        k = f->gs_variant;
    }
    if (!IsThreadAFiber()) ConvertThreadToFiber(NULL);
    X.sched = GetCurrentFiber();
    X.entry = k->entry;
    X.kernel = k->name;
    memcpy(X.argv, l->argv, sizeof X.argv);
    for (int i = 0; i < 3; i++) { X.ntid[i] = l->block[i]; X.nctaid[i] = l->grid[i]; }
    unsigned long long r0 = X.rendezvous, b0 = X.barriers, i0 = X.inactive_reads;
    DWORD t0 = GetTickCount();
    long seq = ++g_run_seq;
    int snap = snap_wanted(f->name, seq);
    if (snap) snap_before(l, k, k != f->xk, seq);
    unsigned csr = _mm_getcsr();
    X.csr0 = 0x1F80 | (k->ftz ? 0x8040 : 0);     /* round to nearest; f32 denormals as the kernel says */
    X.running = 1;
    for (unsigned z = 0; z < l->grid[2]; z++) for (unsigned y = 0; y < l->grid[1]; y++) for (unsigned x = 0; x < l->grid[0]; x++) {
        X.ctaid[0] = x; X.ctaid[1] = y; X.ctaid[2] = z;
        run_block(k->sync);
    }
    X.running = 0;
    _mm_setcsr(csr);
    if (snap) snap_after(seq);
    LOG("exec\trun\t%ld\t%s\tgrid=%u,%u,%u\tblock=%u,%u,%u\tsmem=%u\tms=%lu", seq, k->name, l->grid[0], l->grid[1], l->grid[2],
        l->block[0], l->block[1], l->block[2], l->smem, (unsigned long)(GetTickCount() - t0));
    DWORD ms = GetTickCount() - t0;
    if (ms >= 500 || X.inactive_reads != i0)
        LOG("exec\tran\t%s\tms=%lu\tbarriers=%llu\twarp_ops=%llu\tinactive_lane_reads=%llu", k->name, ms, X.barriers - b0,
            X.rendezvous - r0, X.inactive_reads - i0);
    LeaveCriticalSection(&g_xlock);
    return CUDA_SUCCESS;
}

/* ---- graphs: a capture records, cuGraphLaunch replays in the order of the calls ------------- */
enum { N_KERNEL, N_MEMCPY, N_MEMSET, N_HOST };
struct gnode {
    int kind;
    struct launch l;
    void *dst; const void *src; size_t n; unsigned value, width;
    void (*host)(void *); void *data;
    struct gnode *next;
};

static void graph_add(struct graph *g, struct gnode *n) {
    n->next = NULL;
    if (g->tail) g->tail->next = n; else g->head = n;
    g->tail = n;
    g->count++;
}
static struct gnode *gnode_new(int kind) {
    struct gnode *n = (struct gnode *)calloc(1, sizeof *n);
    n->kind = kind;
    return n;
}
static void graph_replay(struct graph *g) {
    for (struct gnode *n = g->head; n; n = n->next) {
        switch (n->kind) {
        case N_KERNEL: launch_run(&n->l); break;
        case N_MEMCPY: memmove(n->dst, n->src, n->n); break;
        case N_MEMSET:
            if (n->width == 1) memset(n->dst, (int)n->value, n->n);
            else if (n->width == 2) for (size_t i = 0; i < n->n; i++) ((unsigned short *)n->dst)[i] = (unsigned short)n->value;
            else for (size_t i = 0; i < n->n; i++) ((unsigned *)n->dst)[i] = n->value;
            break;
        case N_HOST: n->host(n->data); break;
        }
    }
}
static struct graph *stream_graph(CUstream s) {
    return (s && (uintptr_t)s > 2 && ((struct stream *)s)->capturing) ? ((struct stream *)s)->cap : NULL;
}

static CUresult exec_launch(struct func *f, const unsigned grid[3], const unsigned block[3], unsigned smem, CUstream s,
                            void **params, void **extra) {
    if (!f->resolved) exec_resolve(f);
    if (!f->xk || !f->xk->entry) { LOG("exec\tlaunch_unresolved\t%s", f->name); return CUDA_ERROR_INVALID_HANDLE; }
    struct launch l = {0};
    l.f = f; l.smem = smem;
    memcpy(l.grid, grid, sizeof l.grid);
    memcpy(l.block, block, sizeof l.block);
    if (launch_args(&l, params, extra)) return CUDA_ERROR_INVALID_VALUE;
    struct graph *g = stream_graph(s);
    if (g) {
        struct gnode *n = gnode_new(N_KERNEL);
        n->l = l;
        graph_add(g, n);
        return CUDA_SUCCESS;
    }
    CUresult r = launch_run(&l);
    _aligned_free(l.arena);
    return r;
}

static void exec_init(void) {
    char buf[64];
    g_exec = GetEnvironmentVariableA("MOCKCUDA_EXEC", buf, sizeof buf) && atoi(buf);
    if (GetEnvironmentVariableA("ZLUDA_SHARED_MEMORY_LIMIT", buf, sizeof buf)) g_shared_limit = (size_t)strtoull(buf, NULL, 10);
    /* MOCKCUDA_LDS=<bytes>: what a block may have here, without telling the translator (to see what a
     * runtime would do on a GPU with more shared memory) */
    if (GetEnvironmentVariableA("MOCKCUDA_LDS", buf, sizeof buf)) g_shared_limit = (size_t)strtoull(buf, NULL, 10);
    InitializeCriticalSection(&g_xlock);
    GetEnvironmentVariableA("MOCKCUDA_SNAP", g_snap_dir, sizeof g_snap_dir);
    GetEnvironmentVariableA("MOCKCUDA_SNAP_RUNS", g_snap_runs, sizeof g_snap_runs);
    GetEnvironmentVariableA("MOCKCUDA_SNAP_KERNEL", g_snap_kernel, sizeof g_snap_kernel);
    if (GetEnvironmentVariableA("MOCKCUDA_SNAP_COUNT", buf, sizeof buf)) g_snap_left = atol(buf);
    if (g_snap_dir[0]) CreateDirectoryA(g_snap_dir, NULL);
    if (g_exec) {
        AddVectoredExceptionHandler(1, exec_fault);
        /* shared memory, where ir_host.py told the kernels it is (SHARED_BASE) */
        if (!VirtualAlloc((void *)0x30000000, 48u << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE))
            LOG("exec\tshared_region\tnot mapped\twin32=%lu", GetLastError());
    }
}

/* ---- what the kernels' DLLs import -------------------------------------------------------- */
#define ZL __declspec(dllexport)
ZL unsigned long long zlrt_ockl_get_local_id(unsigned d) { return d < 3 ? X.cur->tid[d] : 0; }
ZL unsigned long long zlrt_ockl_get_group_id(unsigned d) { return d < 3 ? X.ctaid[d] : 0; }
ZL unsigned long long zlrt_ockl_get_local_size(unsigned d) { return d < 3 ? X.ntid[d] : 1; }
ZL unsigned long long zlrt_ockl_get_num_groups(unsigned d) { return d < 3 ? X.nctaid[d] : 1; }
ZL unsigned long long zlrt_ockl_get_global_size(unsigned d) { return d < 3 ? (unsigned long long)X.nctaid[d] * X.ntid[d] : 1; }
ZL unsigned long long zlrt_ockl_get_global_id(unsigned d) { return d < 3 ? (unsigned long long)X.ctaid[d] * X.ntid[d] + X.cur->tid[d] : 0; }
ZL unsigned zlrt_ockl_lane_u32(void) { return X.cur->lin & 31; }
/* llvm.amdgcn.implicitarg.ptr, in ZLUDA's optimized IR only (builder.py EXEC_IR=opt): AMD's hidden
 * kernel arguments as code object v5 lays them out. The block counts and sizes of the launch, no
 * remainders (a CUDA grid is whole blocks), and zero for the rest (printf, hostcall and heap buffers,
 * which a kernel reaches only through calls this driver does not have). */
ZL void *zlrt_amdgcn_implicitarg_ptr(void) {
    static unsigned char hidden[256];
    for (int d = 0; d < 3; d++) {
        unsigned count = X.nctaid[d], size = X.ntid[d];
        memcpy(hidden + 4 * d, &count, 4);
        unsigned short s16 = (unsigned short)size;
        memcpy(hidden + 12 + 2 * d, &s16, 2);
    }
    return hidden;
}
ZL unsigned zlrt_amdgcn_workitem_id_x(void) { return X.cur->tid[0]; }
ZL unsigned zlrt_amdgcn_workitem_id_y(void) { return X.cur->tid[1]; }
ZL unsigned zlrt_amdgcn_workitem_id_z(void) { return X.cur->tid[2]; }
ZL unsigned zlrt_amdgcn_workgroup_id_x(void) { return X.ctaid[0]; }
ZL unsigned zlrt_amdgcn_workgroup_id_y(void) { return X.ctaid[1]; }
ZL unsigned zlrt_amdgcn_workgroup_id_z(void) { return X.ctaid[2]; }
ZL void zlrt_amdgcn_s_barrier(void) { yield_as(T_BARRIER); }
/* before each access to shared memory: the other lanes of the warp run up to theirs (lockstep) */
ZL void zlrt_shared_access(void) { if (X.fibers) yield_as(T_RUN); }
ZL void zlrt_amdgcn_wave_barrier(void) {}
ZL void zlrt_amdgcn_s_sleep(int n) { (void)n; }
/* DS_BPERMUTE: each lane gets the value the lane it names (byte index / 4) passed */
ZL int zlrt_amdgcn_ds_bpermute(int index, int value) {
    rendezvous((unsigned)value);
    return (int)lane_value((unsigned)index >> 2);
}
/* MOV with a DPP quad permutation (dpp_ctrl < 0x100): lane l of a quad reads lane perm[l] of it */
ZL int zlrt_amdgcn_mov_dpp_i32(int src, int ctrl, int row_mask, int bank_mask, int bound) {
    (void)row_mask; (void)bank_mask; (void)bound;
    unsigned lane = X.cur->lin & 31;
    rendezvous((unsigned)src);
    if ((unsigned)ctrl >= 0x100) { LOG("exec\tdpp_control\t0x%x\tnot modelled", ctrl); return src; }
    return (int)lane_value((lane & ~3u) | ((unsigned)ctrl >> (2 * (lane & 3)) & 3));
}
ZL int zlrt_amdgcn_update_dpp_i32(int old, int src, int ctrl, int row_mask, int bank_mask, int bound) {
    (void)old;
    return zlrt_amdgcn_mov_dpp_i32(src, ctrl, row_mask, bank_mask, bound);
}
static unsigned ballot(int value) {
    rendezvous((unsigned)(value & 1));
    unsigned r = 0;
    for (unsigned i = 0; i < 32; i++) if ((X.snap_mask >> i & 1) && X.snap[i]) r |= 1u << i;
    return r;
}
ZL unsigned zlrt_amdgcn_ballot_i32(int value) { return ballot(value); }
ZL unsigned long long zlrt_amdgcn_ballot_i64(int value) { return ballot(value); }
/* the lanes executing: those of the warp that are at this instruction */
ZL unsigned zlrt_amdgcn_read_exec_lo(void) { rendezvous(0); return X.snap_mask; }
ZL unsigned zlrt_ockl_activelane_u32(void) {
    unsigned lane = X.cur->lin & 31;
    rendezvous(0);
    unsigned below = X.snap_mask & ((1u << lane) - 1), n = 0;
    while (below) { n += below & 1; below >>= 1; }
    return n;
}
static unsigned long long first_lane(unsigned long long v) {
    rendezvous(v);
    for (unsigned i = 0; i < 32; i++) if (X.snap_mask >> i & 1) return X.snap[i];
    return v;
}
ZL unsigned zlrt_amdgcn_readfirstlane_i32(unsigned v) { return (unsigned)first_lane(v); }
/* V_READLANE: lane `lane`'s value, for every lane (in optimized IR) */
ZL unsigned zlrt_amdgcn_readlane_i32(unsigned v, unsigned lane) {
    rendezvous(v);
    return (unsigned)lane_value(lane);
}
ZL unsigned long long zlrt_amdgcn_readfirstlane_i64(unsigned long long v) { return first_lane(v); }
/* mma.sync with 8-bit integers, in one exchange (MOCKCUDA fast path: the builder substitutes it for
 * ZLUDA's implementation, which does the same through fourteen lane exchanges; both were checked
 * against A*B+C in exe/mma). Fragment layouts: PTX ISA, "Matrix fragments for mma.m8n8k16 /
 * m16n8k16 / m16n8k32 with .u8 or .s8 integer type". shape: 0 m8n8k16, 1 m16n8k16, 2 m16n8k32. */
ZL void zlrt_mma_s8(int shape, int sat, const unsigned *a, const unsigned *b, const unsigned *c, unsigned *d) {
    static const int NA[3] = {1, 2, 4}, NB[3] = {1, 1, 2}, NC[3] = {2, 4, 4}, KK[3] = {16, 16, 32};
    struct xthread *t = X.cur;
    unsigned lane = t->lin & 31, g = lane >> 2, q = lane & 3;
    memcpy(t->frag, a, 4u * (unsigned)NA[shape]);
    memcpy(t->frag + 4, b, 4u * (unsigned)NB[shape]);
    t->has_frag = 1;
    rendezvous(0);
    if (X.snap_mask != 0xFFFFFFFFu) X.inactive_reads++;
    for (int i = 0; i < NC[shape]; i++) {
        unsigned r = (i < 2 ? g : g + 8), col = q * 2 + (unsigned)(i & 1);
        long long acc = (int)c[i];
        for (int k = 0; k < KK[shape]; k++) {
            unsigned al = (r & 7) * 4 + (unsigned)(k & 15) / 4, ai = (unsigned)(k & 3) + (k >= 16 ? 8u : 0u) + (r >= 8 ? 4u : 0u);
            unsigned bl = col * 4 + (unsigned)(k & 15) / 4, bi = (unsigned)(k & 3) + (k >= 16 ? 4u : 0u);
            int av = (signed char)(X.fsnap[al][ai / 4] >> 8 * (ai & 3));
            int bv = (signed char)(X.fsnap[bl][4 + bi / 4] >> 8 * (bi & 3));
            acc += (long long)av * bv;
        }
        if (sat) acc = acc > 2147483647LL ? 2147483647LL : (acc < -2147483647LL - 1 ? -2147483647LL - 1 : acc);
        d[i] = (unsigned)acc;
    }
}

/* V_WMMA_I32_16X16X16_IU8 as RDNA4 (gfx12) has it, wave32, as OpenBroadcast's matrix probe read it
 * off an RX 9070 XT and confirmed with a multiply of random matrices: A's lane L holds row L % 16,
 * k = 8 * (L / 16) + byte (two registers); B's lane L column L % 16, the same k; C and D lane L column
 * L % 16, register j row 8 * (L / 16) + j. sa, sb: A, B signed; clamp saturates D. */
ZL void zlrt_wmma_iu8(int sa, int sb, int clamp, const unsigned *a, const unsigned *b, const unsigned *c, unsigned *d) {
    struct xthread *t = X.cur;
    unsigned lane = t->lin & 31, col = lane & 15, half = lane >> 4;
    memcpy(t->frag, a, 8);
    memcpy(t->frag + 4, b, 8);
    t->has_frag = 1;
    rendezvous(0);
    if (X.snap_mask != 0xFFFFFFFFu) X.inactive_reads++;
    for (unsigned j = 0; j < 8; j++) {
        unsigned row = 8 * half + j;
        long long acc = (int)c[j];
        for (unsigned k = 0; k < 16; k++) {
            unsigned al = row + 16 * (k / 8), bl = col + 16 * (k / 8), byte = k % 8;
            unsigned aw = X.fsnap[al][byte / 4] >> 8 * (byte % 4) & 0xFF;
            unsigned bw = X.fsnap[bl][4 + byte / 4] >> 8 * (byte % 4) & 0xFF;
            int av = sa ? (signed char)aw : (int)aw, bv = sb ? (signed char)bw : (int)bw;
            acc += (long long)av * bv;
        }
        if (clamp) acc = acc > 2147483647LL ? 2147483647LL : (acc < -2147483647LL - 1 ? -2147483647LL - 1 : acc);
        d[j] = (unsigned)acc;
    }
}

/* mma.sync m16n8k16 with f16 inputs, in one exchange (the fast path, as zlrt_mma_s8). The sums are
 * formed as ZLUDA's implementation forms them, so the results are the same bits: for each output,
 * eight V_DOT2_F32_F16 steps (two products and the accumulator, in single precision), over the
 * columns in the order the lane's quad rotation gathers them. f32acc: 1 for f32 accumulators (four
 * registers), 0 for f16 (two registers of two halves, rounded once at the end). */
ZL void zlrt_mma_f16(int f32acc, const unsigned *a, const unsigned *b, const unsigned *c, unsigned *d) {
    struct xthread *t = X.cur;
    unsigned lane = t->lin & 31, g = lane >> 2, q = lane & 3;
    memcpy(t->frag, a, 16);
    memcpy(t->frag + 4, b, 8);
    t->has_frag = 1;
    rendezvous(0);
    if (X.snap_mask != 0xFFFFFFFFu) X.inactive_reads++;
    float out[4];
    for (int i = 0; i < 4; i++) {
        unsigned r = (i < 2 ? g : g + 8), col = q * 2 + (unsigned)(i & 1);
        float acc = f32acc ? *(const float *)&c[i] : _cvtsh_ss((unsigned short)(c[i / 2] >> 16 * (i & 1)));
        for (int half = 0; half < 2; half++) for (unsigned s = 0; s < 4; s++) {
            unsigned qq = (q + s) & 3;
            float p[2];
            for (unsigned e = 0; e < 2; e++) {
                unsigned k = (unsigned)half * 8 + 2 * qq + e;
                /* A[r][k]: lane (r % 8, k % 8 / 2), element (k & 1) + 4 if k >= 8 + 2 if r >= 8 */
                unsigned ai = (k & 1) + (k >= 8 ? 4u : 0u) + (r >= 8 ? 2u : 0u), al = (r & 7) * 4 + (k & 7) / 2;
                /* B[k][col]: lane (col, k % 8 / 2), element (k & 1) + 2 if k >= 8 */
                unsigned bi = (k & 1) + (k >= 8 ? 2u : 0u), bl = col * 4 + (k & 7) / 2;
                float av = _cvtsh_ss((unsigned short)(X.fsnap[al][ai / 2] >> 16 * (ai & 1)));
                float bv = _cvtsh_ss((unsigned short)(X.fsnap[bl][4 + bi / 2] >> 16 * (bi & 1)));
                p[e] = av * bv;
            }
            acc = (p[0] + p[1]) + acc;
        }
        out[i] = acc;
    }
    if (f32acc) memcpy(d, out, 16);
    else for (int j = 0; j < 2; j++) d[j] = (unsigned)_cvtss_sh(out[2 * j], 4) | (unsigned)_cvtss_sh(out[2 * j + 1], 4) << 16;
}

/* reductions over the lanes of the warp that are at the instruction (redux.sync) */
#define WFRED(name, type, init, step) \
    ZL type zlrt_ockl_wfred_##name(type v) { \
        rendezvous((unsigned long long)(unsigned)v); \
        type r = init; \
        for (unsigned i = 0; i < 32; i++) if (X.snap_mask >> i & 1) { type x = (type)(unsigned)X.snap[i]; step; } \
        return r; \
    }
WFRED(add_i32, int, 0, r = (int)((unsigned)r + (unsigned)x))
WFRED(add_u32, unsigned, 0, r += x)
WFRED(min_i32, int, 2147483647, if (x < r) r = x)
WFRED(max_i32, int, -2147483647 - 1, if (x > r) r = x)
WFRED(min_u32, unsigned, 0xFFFFFFFFu, if (x < r) r = x)
WFRED(max_u32, unsigned, 0, if (x > r) r = x)
WFRED(and_i32, int, -1, r &= x)
WFRED(or_i32, int, 0, r |= x)
WFRED(xor_i32, int, 0, r ^= x)
WFRED(and_u32, unsigned, 0xFFFFFFFFu, r &= x)
WFRED(or_u32, unsigned, 0, r |= x)
WFRED(xor_u32, unsigned, 0, r ^= x)
#include "exec_math.c"
