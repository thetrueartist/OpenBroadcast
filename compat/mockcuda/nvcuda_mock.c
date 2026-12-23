/* mockcuda: an instrumented stand-in for nvcuda.dll that needs no GPU.
 *
 * Purpose: let NVIDIA's own, unmodified runtime stack (NVAudioEffects.dll, TensorRT, cuBLAS,
 * cuFFT and their statically linked CUDA runtime) run its normal initialisation and model-loading
 * path under Wine on a machine with no NVIDIA hardware, and record exactly what it asks of the
 * CUDA driver: every API call, every module image it loads (PTX, SASS/cubin, fatbinary), every
 * kernel it resolves and launches, the run-time linker and the dark-API export tables.
 *
 * It is an observation tool, not an executor:
 *   - "device" memory is host memory, so copies and memsets behave, but
 *   - kernel launches are recorded and NOT executed, so outputs are meaningless.
 * Results from it are therefore evidence of what the NVIDIA stack requests ([D]-mock in
 * docs/compat-research.md), never evidence that anything runs on AMD hardware.
 *
 * Module images are dumped to MOCKCUDA_DUMP (default: mockcuda_dump next to the log). They are
 * NVIDIA's code: keep them on your machine, never commit or share them.
 *
 * Dark-API semantics follow ZLUDA's implementation (zluda/src/impl/driver.rs at eb89ae3, MIT /
 * Apache-2.0); the integrity hash is ported in integrity.c.
 *
 * Environment:
 *   MOCKCUDA_LOG     log file (default mockcuda.log in the working directory)
 *   MOCKCUDA_DUMP    module dump directory (default mockcuda_dump)
 *   MOCKCUDA_CC      compute capability to report, e.g. 86 (default 86)
 *   MOCKCUDA_NAME    device name (default "mockcuda device")
 *   MOCKCUDA_DRIVER  driver version to report (default 12080)
 *   MOCKCUDA_LAUNCH_LOG_LIMIT  individual launch lines to log (default 200000; all are counted)
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "integrity.h"

#define MOCKAPI
#define MOCKCALL

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef unsigned long long cuuint64_t;
typedef void *CUstream;
typedef void *CUevent;
typedef void *CUgraph;
typedef void *CUgraphExec;
typedef struct { unsigned char bytes[16]; } CUuuid;

enum {
    CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3, CUDA_ERROR_DEINITIALIZED = 4, CUDA_ERROR_NO_DEVICE = 100,
    CUDA_ERROR_INVALID_DEVICE = 101, CUDA_ERROR_INVALID_IMAGE = 200, CUDA_ERROR_INVALID_CONTEXT = 201,
    CUDA_ERROR_NO_BINARY_FOR_GPU = 209, CUDA_ERROR_FILE_NOT_FOUND = 301, CUDA_ERROR_INVALID_HANDLE = 400,
    CUDA_ERROR_NOT_FOUND = 500, CUDA_ERROR_NOT_READY = 600, CUDA_ERROR_NOT_SUPPORTED = 801,
    CUDA_ERROR_UNKNOWN = 999,
};

/* ---------------------------------------------------------------------------------------------
 * logging
 */
static CRITICAL_SECTION g_lock;
static FILE *g_log;
static char g_dump_dir[MAX_PATH];
static volatile LONG g_seq;
static long g_launch_log_limit = 200000;
static volatile LONG g_launches;
static int g_cc = 86;
static int g_driver_version = 12080;
static char g_name[256] = "mockcuda device";

static void mock_init_once(void);
static void exec_init(void);

static void logf_(const char *fmt, ...) {
    mock_init_once();
    va_list ap;
    va_start(ap, fmt);
    EnterCriticalSection(&g_lock);
    if (g_log) {
        fprintf(g_log, "%ld\t%lu\t", (long)InterlockedIncrement(&g_seq), (unsigned long)GetCurrentThreadId());
        vfprintf(g_log, fmt, ap);
        fputc('\n', g_log);
        fflush(g_log);
    }
    LeaveCriticalSection(&g_lock);
    va_end(ap);
}
#define LOG(...) logf_(__VA_ARGS__)

static void mock_init_once(void);

/* The first call of each driver function, so a run lists every function the runtime really calls
 * (cuGetProcAddress lookups alone include many that are never used). One "called" line each. */
static void mock_called(const char *fn) {
    static const char *seen[1024];
    static LONG nseen;
    mock_init_once();
    LONG n = nseen;
    for (LONG i = 0; i < n && i < 1024; ++i)
        if (seen[i] == fn) return;
    EnterCriticalSection(&g_lock);
    for (LONG i = 0; i < nseen; ++i)
        if (seen[i] == fn) { LeaveCriticalSection(&g_lock); return; }
    if (nseen < 1024) seen[nseen++] = fn;
    LeaveCriticalSection(&g_lock);
    LOG("called\t%s", fn);
}

static INIT_ONCE g_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK init_cb(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_lock);
    char path[MAX_PATH];
    DWORD n = GetEnvironmentVariableA("MOCKCUDA_LOG", path, sizeof path);
    if (!n || n >= sizeof path) strcpy(path, "mockcuda.log");
    g_log = fopen(path, "a");
    n = GetEnvironmentVariableA("MOCKCUDA_DUMP", g_dump_dir, sizeof g_dump_dir);
    if (!n || n >= sizeof g_dump_dir) strcpy(g_dump_dir, "mockcuda_dump");
    CreateDirectoryA(g_dump_dir, NULL);
    char buf[64];
    /* Several processes on one dump folder (the application's workers): each its own subfolder,
     * claimed by creating it, since module and request numbers start at 1 in every process and a
     * second process would otherwise be given the first one's builds of its numbers. */
    if (GetEnvironmentVariableA("MOCKCUDA_DUMP_PER_PROCESS", buf, sizeof buf) && buf[0] == '1') {
        size_t len = strlen(g_dump_dir);
        for (int k = 0; k < 100000; k++) {
            snprintf(g_dump_dir + len, sizeof g_dump_dir - len, "\\p%lu-%d", (unsigned long)GetCurrentProcessId(), k);
            if (CreateDirectoryA(g_dump_dir, NULL)) break;
        }
    }
    if (GetEnvironmentVariableA("MOCKCUDA_CC", buf, sizeof buf)) g_cc = atoi(buf);
    if (GetEnvironmentVariableA("MOCKCUDA_DRIVER", buf, sizeof buf)) g_driver_version = atoi(buf);
    if (GetEnvironmentVariableA("MOCKCUDA_LAUNCH_LOG_LIMIT", buf, sizeof buf)) g_launch_log_limit = atol(buf);
    GetEnvironmentVariableA("MOCKCUDA_NAME", g_name, sizeof g_name);
    exec_init();
    if (g_log) {
        fprintf(g_log, "0\t0\tmockcuda\tstart cc=%d driver=%d name=%s dump=%s\n", g_cc, g_driver_version,
                g_name, g_dump_dir);
        fflush(g_log);
    }
    return TRUE;
}

static void mock_init_once(void) { InitOnceExecuteOnce(&g_once, init_cb, NULL, NULL); }

CUresult MOCKCALL mock_unimplemented(const char *name) {
    LOG("UNIMPLEMENTED\t%s", name);
    return CUDA_ERROR_NOT_SUPPORTED;
}

/* ---------------------------------------------------------------------------------------------
 * objects
 */
#define MAGIC_CTX 0x5854434dU
#define MAGIC_MOD 0x444f4d4dU
#define MAGIC_FUNC 0x434e554dU
#define MAGIC_LIB 0x42494c4dU
#define MAGIC_LINK 0x4b4e4c4dU
#define MAGIC_STREAM 0x5254534dU
#define MAGIC_EVENT 0x5456454dU
#define MAGIC_GRAPH 0x5052474dU

struct cls_entry { void *key, *value; void *dtor; struct cls_entry *next; };
struct ctx { unsigned magic; CUdevice dev; unsigned flags; unsigned long long id; struct cls_entry *cls; int primary; };
struct func;
struct xmodule; struct xkernel; struct gnode; struct graph;
struct global { char name[256]; void *mem; size_t size; int from_image; struct global *next; };
struct module {
    unsigned magic; int id; char dump[MAX_PATH]; const char *kind; size_t size;
    struct func *funcs; struct global *globals;
    unsigned char *elf; size_t elf_size;   /* a copy of a plain ELF image, to resolve globals */
    int lazy; struct xmodule *x;           /* execution (exec.c) */
};
struct func {
    unsigned magic; struct module *mod; char name[4096]; int max_dyn_smem; int carveout; struct func *next;
    long launches;
    int resolved; struct xkernel *xk, *gs_variant; unsigned long long *gs_cfg;   /* execution (exec.c) */
    size_t static_shared, gs_stride, gs_bytes; unsigned long long gs_blocks; void *gs_buffer;
};
struct library { unsigned magic; struct module *mod; };
struct link_input { int type; char dump[MAX_PATH]; size_t size; char name[256]; struct link_input *next; };
struct link_state { unsigned magic; int id; struct link_input *inputs; void *output; size_t output_size; };
struct stream { unsigned magic; unsigned flags; int priority; int capturing; unsigned long long id; struct graph *cap; struct stream *all; };
struct event { unsigned magic; unsigned flags; struct graph *cap; };
struct graph { unsigned magic; int exec; struct gnode *head, *tail; int count, open; struct graph *src; };

static struct ctx g_primary = {MAGIC_CTX, 0, 0, 1, NULL, 1};
static int g_primary_refs, g_initialized;
static volatile LONG g_ids = 1;

#define CTX_STACK 64
static __thread struct ctx *t_ctx_stack[CTX_STACK];
static __thread int t_ctx_depth;

static struct ctx *cur_ctx(void) { return t_ctx_depth ? t_ctx_stack[t_ctx_depth - 1] : NULL; }

/* allocation tracking (for pointer attributes and address ranges) */
struct alloc { uintptr_t base; size_t size; int host; struct alloc *next; };
static struct alloc *g_allocs;
static size_t g_alloc_bytes, g_alloc_peak;

static void *mem_alloc(size_t size, int host) {
    size_t n = size ? size : 1;
    /* nothing mapped after the allocation: a kernel that runs off its end faults */
    size_t body = (n + 4095) / 4096 * 4096;
    void *p = VirtualAlloc(NULL, body + 65536, MEM_RESERVE, PAGE_NOACCESS);
    if (!p || !VirtualAlloc(p, body, MEM_COMMIT, PAGE_READWRITE)) return NULL;
    struct alloc *a = (struct alloc *)calloc(1, sizeof *a);
    a->base = (uintptr_t)p; a->size = n; a->host = host;
    EnterCriticalSection(&g_lock);
    a->next = g_allocs; g_allocs = a;
    g_alloc_bytes += n;
    if (g_alloc_bytes > g_alloc_peak) g_alloc_peak = g_alloc_bytes;
    LeaveCriticalSection(&g_lock);
    return p;
}

static struct alloc *alloc_find(uintptr_t p) {
    for (struct alloc *a = g_allocs; a; a = a->next)
        if (p >= a->base && p < a->base + a->size) return a;
    return NULL;
}

static int mem_free(void *p) {
    if (!p) return 0;
    EnterCriticalSection(&g_lock);
    struct alloc **pp = &g_allocs;
    while (*pp && (*pp)->base != (uintptr_t)p) pp = &(*pp)->next;
    struct alloc *a = *pp;
    if (a) { *pp = a->next; g_alloc_bytes -= a->size; }
    LeaveCriticalSection(&g_lock);
    if (!a) return -1;
    free(a);
    VirtualFree(p, 0, MEM_RELEASE);
    return 0;
}

/* ---------------------------------------------------------------------------------------------
 * module images: size detection, classification, dumping
 */
static size_t elf_size(const unsigned char *p) {
    if (p[4] != 2) return 0; /* 64-bit only */
    uint64_t shoff, phoff;
    uint16_t shentsize, shnum, phentsize, phnum;
    memcpy(&phoff, p + 0x20, 8);
    memcpy(&shoff, p + 0x28, 8);
    memcpy(&phentsize, p + 0x36, 2);
    memcpy(&phnum, p + 0x38, 2);
    memcpy(&shentsize, p + 0x3a, 2);
    memcpy(&shnum, p + 0x3c, 2);
    size_t end = (size_t)(shoff + (uint64_t)shentsize * shnum);
    size_t pend = (size_t)(phoff + (uint64_t)phentsize * phnum);
    if (pend > end) end = pend;
    /* section contents may follow the header table */
    for (unsigned i = 0; i < shnum; i++) {
        const unsigned char *sh = p + shoff + (size_t)i * shentsize;
        uint32_t type; uint64_t off, size;
        memcpy(&type, sh + 4, 4);
        memcpy(&off, sh + 0x18, 8);
        memcpy(&size, sh + 0x20, 8);
        if (type != 8 /* NOBITS */ && off + size > end) end = (size_t)(off + size);
    }
    return end;
}

/* Returns the image start (unwrapping the fatbinc wrapper), its size and a kind label. */
static const void *image_info(const void *image, size_t *size, const char **kind) {
    const unsigned char *p = (const unsigned char *)image;
    uint32_t magic;
    memcpy(&magic, p, 4);
    if (magic == 0x466243b1U) { /* __fatBinC_Wrapper_t */
        const void *data;
        memcpy(&data, p + 8, sizeof data);
        image = data;
        p = (const unsigned char *)data;
        memcpy(&magic, p, 4);
        *kind = "fatbinc";
    } else {
        *kind = NULL;
    }
    if (magic == 0xBA55ED50U) {
        uint16_t hs; uint64_t fs;
        memcpy(&hs, p + 6, 2);
        memcpy(&fs, p + 8, 8);
        *size = hs + (size_t)fs;
        if (!*kind) *kind = "fatbin";
    } else if (magic == 0x464c457fU) {
        *size = elf_size(p);
        *kind = "elf";
    } else {
        *size = strlen((const char *)p) + 1;
        if (!*kind) *kind = "text";
    }
    return image;
}

static void dump_bytes(const char *tag, int id, const void *data, size_t size, char *out_path) {
    snprintf(out_path, MAX_PATH, "%s\\%05d_%s.bin", g_dump_dir, id, tag);
    FILE *f = fopen(out_path, "wb");
    if (f) { fwrite(data, 1, size, f); fclose(f); }
}

static struct module *module_new(const char *api, const void *image) {
    struct module *m = (struct module *)calloc(1, sizeof *m);
    m->magic = MAGIC_MOD;
    m->id = (int)InterlockedIncrement(&g_ids);
    size_t size = 0;
    const char *kind = "null";
    if (image) {
        const void *img = image_info(image, &size, &kind);
        dump_bytes(api, m->id, img, size, m->dump);
        if (!strcmp(kind, "elf") && size) {
            m->elf = (unsigned char *)malloc(size);
            if (m->elf) { memcpy(m->elf, img, size); m->elf_size = size; }
        }
    }
    m->kind = kind;
    m->size = size;
    LOG("module\t%s\tid=%d\tkind=%s\tsize=%zu\tdump=%s", api, m->id, kind, size, m->dump);
    return m;
}

static struct func *module_func(struct module *m, const char *name) {
    EnterCriticalSection(&g_lock);
    struct func *f = m->funcs;
    while (f && strcmp(f->name, name)) f = f->next;
    if (!f) {
        f = (struct func *)calloc(1, sizeof *f);
        f->magic = MAGIC_FUNC; f->mod = m;
        snprintf(f->name, sizeof f->name, "%s", name);
        f->next = m->funcs; m->funcs = f;
    }
    LeaveCriticalSection(&g_lock);
    return f;
}

#define RD16(p) ((unsigned)(p)[0] | (unsigned)(p)[1] << 8)
#define RD32(p) ((unsigned)RD16(p) | (unsigned)RD16((p) + 2) << 16)
#define RD64(p) ((unsigned long long)RD32(p) | (unsigned long long)RD32((p) + 4) << 32)

/* A global variable's size and initial bytes, from the ELF symbol table as the driver does.
 * Returns 1 and fills *size and *init (NULL for zero-filled, NOBITS sections) when the image
 * defines it, 0 when it does not, -1 when the image cannot be read. */
static int elf_global(const unsigned char *e, size_t n, const char *name,
                      size_t *size, const unsigned char **init) {
    if (n < 64 || memcmp(e, "\x7f" "ELF", 4) || e[4] != 2) return -1;
    unsigned long long shoff = RD64(e + 0x28);
    unsigned shentsize = RD16(e + 0x3A), shnum = RD16(e + 0x3C);
    if (shentsize < 64 || shoff + (unsigned long long)shnum * shentsize > n) return -1;
    for (unsigned i = 0; i < shnum; ++i) {
        const unsigned char *sh = e + shoff + (size_t)i * shentsize;
        if (RD32(sh + 4) != 2) continue;                         /* SHT_SYMTAB */
        unsigned long long off = RD64(sh + 0x18), sz = RD64(sh + 0x20);
        unsigned link = RD32(sh + 0x28);
        if (off + sz > n || link >= shnum) return -1;
        const unsigned char *strh = e + shoff + (size_t)link * shentsize;
        unsigned long long stroff = RD64(strh + 0x18), strsz = RD64(strh + 0x20);
        if (stroff + strsz > n) return -1;
        for (unsigned long long k = 0; k + 24 <= sz; k += 24) {
            const unsigned char *sym = e + off + k;
            unsigned nm = RD32(sym);
            if (nm >= strsz || strncmp((const char *)e + stroff + nm, name, strsz - nm)) continue;
            unsigned shndx = RD16(sym + 6);
            unsigned long long value = RD64(sym + 8), symsize = RD64(sym + 16);
            if (shndx == 0 || shndx >= shnum) continue;          /* undefined or special */
            const unsigned char *dsh = e + shoff + (size_t)shndx * shentsize;
            unsigned dtype = RD32(dsh + 4);
            unsigned long long doff = RD64(dsh + 0x18), dsz = RD64(dsh + 0x20);
            *size = (size_t)symsize;
            *init = NULL;
            if (dtype != 8) {                                     /* not SHT_NOBITS */
                if (value + symsize > dsz || doff + dsz > n) return -1;
                *init = e + doff + value;
            }
            return 1;
        }
    }
    return 0;
}

/* NULL when the module's ELF image does not define `name` (the driver's CUDA_ERROR_NOT_FOUND).
 * Images the mock cannot read (PTX, fatbinaries) get a zeroed 64 KiB stand-in, as before. */
static struct global *module_global(struct module *m, const char *name) {
    EnterCriticalSection(&g_lock);
    struct global *g = m->globals;
    while (g && strcmp(g->name, name)) g = g->next;
    LeaveCriticalSection(&g_lock);
    if (!g) {
        size_t size = 65536;
        const unsigned char *init = NULL;
        int found = m->elf ? elf_global(m->elf, m->elf_size, name, &size, &init) : -1;
        if (found == 0) return NULL;
        g = (struct global *)calloc(1, sizeof *g);
        snprintf(g->name, sizeof g->name, "%s", name);
        g->size = size;
        g->mem = mem_alloc(size ? size : 1, 0);
        if (init && size) memcpy(g->mem, init, size);
        g->from_image = found == 1;
        EnterCriticalSection(&g_lock);
        g->next = m->globals; m->globals = g;
        LeaveCriticalSection(&g_lock);
    }
    return g;
}

#include "exec.c"

/* ---------------------------------------------------------------------------------------------
 * init, version, errors
 */
MOCKAPI CUresult cuInit(unsigned int flags) { mock_called("cuInit");
    mock_init_once();
    g_initialized = 1;
    LOG("cuInit\tflags=%u", flags);
    return CUDA_SUCCESS;
}

MOCKAPI CUresult cuDriverGetVersion(int *v) { mock_called("cuDriverGetVersion");
    mock_init_once();
    if (!v) return CUDA_ERROR_INVALID_VALUE;
    *v = g_driver_version;
    LOG("cuDriverGetVersion\t%d", *v);
    return CUDA_SUCCESS;
}

static const struct { int code; const char *name, *text; } ERRORS[] = {
    {0, "CUDA_SUCCESS", "no error"},
    {1, "CUDA_ERROR_INVALID_VALUE", "invalid argument"},
    {2, "CUDA_ERROR_OUT_OF_MEMORY", "out of memory"},
    {3, "CUDA_ERROR_NOT_INITIALIZED", "initialization error"},
    {4, "CUDA_ERROR_DEINITIALIZED", "driver shutting down"},
    {100, "CUDA_ERROR_NO_DEVICE", "no CUDA-capable device is detected"},
    {101, "CUDA_ERROR_INVALID_DEVICE", "invalid device ordinal"},
    {200, "CUDA_ERROR_INVALID_IMAGE", "device kernel image is invalid"},
    {201, "CUDA_ERROR_INVALID_CONTEXT", "invalid device context"},
    {209, "CUDA_ERROR_NO_BINARY_FOR_GPU", "no kernel image is available for execution on the device"},
    {301, "CUDA_ERROR_FILE_NOT_FOUND", "file not found"},
    {400, "CUDA_ERROR_INVALID_HANDLE", "invalid resource handle"},
    {500, "CUDA_ERROR_NOT_FOUND", "named symbol not found"},
    {600, "CUDA_ERROR_NOT_READY", "device not ready"},
    {801, "CUDA_ERROR_NOT_SUPPORTED", "operation not supported"},
    {999, "CUDA_ERROR_UNKNOWN", "unknown error"},
};

MOCKAPI CUresult cuGetErrorName(CUresult e, const char **s) { mock_called("cuGetErrorName");
    for (size_t i = 0; i < sizeof ERRORS / sizeof *ERRORS; i++)
        if (ERRORS[i].code == e) { *s = ERRORS[i].name; return CUDA_SUCCESS; }
    *s = "CUDA_ERROR_UNKNOWN";
    return CUDA_ERROR_INVALID_VALUE;
}

MOCKAPI CUresult cuGetErrorString(CUresult e, const char **s) { mock_called("cuGetErrorString");
    for (size_t i = 0; i < sizeof ERRORS / sizeof *ERRORS; i++)
        if (ERRORS[i].code == e) { *s = ERRORS[i].text; return CUDA_SUCCESS; }
    *s = "unknown error";
    return CUDA_ERROR_INVALID_VALUE;
}

MOCKAPI CUresult cuProfilerStart(void) { mock_called("cuProfilerStart"); return CUDA_SUCCESS; }
MOCKAPI CUresult cuProfilerStop(void) { mock_called("cuProfilerStop"); return CUDA_SUCCESS; }

/* ---------------------------------------------------------------------------------------------
 * device
 */
static const CUuuid DEVICE_UUID = {{0x6d, 0x6f, 0x63, 0x6b, 0x63, 0x75, 0x64, 0x61,
                                    0x2d, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x31}};

static int attribute(int a, int *known) {
    *known = 1;
    switch (a) {
    case 1: return 1024;          /* MAX_THREADS_PER_BLOCK */
    case 2: case 3: return 1024;  /* MAX_BLOCK_DIM_X/Y */
    case 4: return 64;            /* MAX_BLOCK_DIM_Z */
    case 5: return 2147483647;    /* MAX_GRID_DIM_X */
    case 6: case 7: return 65535; /* MAX_GRID_DIM_Y/Z */
    case 8: return 49152;         /* MAX_SHARED_MEMORY_PER_BLOCK */
    case 9: return 65536;         /* TOTAL_CONSTANT_MEMORY */
    case 10: return 32;           /* WARP_SIZE */
    case 11: return 2147483647;   /* MAX_PITCH */
    case 12: return 65536;        /* MAX_REGISTERS_PER_BLOCK */
    case 13: return 1710000;      /* CLOCK_RATE kHz */
    case 14: return 512;          /* TEXTURE_ALIGNMENT */
    case 15: return 1;            /* GPU_OVERLAP */
    case 16: return 68;           /* MULTIPROCESSOR_COUNT */
    case 17: return 1;            /* KERNEL_EXEC_TIMEOUT (WDDM) */
    case 18: return 0;            /* INTEGRATED */
    case 19: return 1;            /* CAN_MAP_HOST_MEMORY */
    case 20: return 0;            /* COMPUTE_MODE default */
    case 21: return 131072; case 22: return 131072; case 23: return 65536;
    case 24: case 25: case 26: return 16384;
    case 27: return 32768; case 28: return 32768; case 29: return 2048;
    case 30: return 512;          /* SURFACE_ALIGNMENT */
    case 31: return 1;            /* CONCURRENT_KERNELS */
    case 32: return 0;            /* ECC_ENABLED */
    case 33: return 1;            /* PCI_BUS_ID */
    case 34: return 0;            /* PCI_DEVICE_ID */
    case 35: return 0;            /* TCC_DRIVER */
    case 36: return 9501000;      /* MEMORY_CLOCK_RATE */
    case 37: return 320;          /* GLOBAL_MEMORY_BUS_WIDTH */
    case 38: return 5242880;      /* L2_CACHE_SIZE */
    case 39: return 1536;         /* MAX_THREADS_PER_MULTIPROCESSOR */
    case 40: return 1;            /* ASYNC_ENGINE_COUNT */
    case 41: return 1;            /* UNIFIED_ADDRESSING */
    case 50: return 0;            /* PCI_DOMAIN_ID */
    case 51: return 32;           /* TEXTURE_PITCH_ALIGNMENT */
    case 75: return g_cc / 10;    /* COMPUTE_CAPABILITY_MAJOR */
    case 76: return g_cc % 10;    /* COMPUTE_CAPABILITY_MINOR */
    case 78: return 1;            /* STREAM_PRIORITIES_SUPPORTED */
    case 79: case 80: return 1;   /* GLOBAL/LOCAL_L1_CACHE_SUPPORTED */
    case 81: return 102400;       /* MAX_SHARED_MEMORY_PER_MULTIPROCESSOR */
    case 82: return 65536;        /* MAX_REGISTERS_PER_MULTIPROCESSOR */
    case 83: return 1;            /* MANAGED_MEMORY */
    case 84: case 85: return 0;   /* MULTI_GPU_BOARD(_GROUP_ID) */
    case 86: return 0;            /* HOST_NATIVE_ATOMIC_SUPPORTED */
    case 87: return 32;           /* SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO */
    case 88: case 89: return 0;   /* PAGEABLE_MEMORY_ACCESS, CONCURRENT_MANAGED_ACCESS */
    case 90: return 1;            /* COMPUTE_PREEMPTION_SUPPORTED */
    case 91: return 0;
    case 95: return 1;            /* COOPERATIVE_LAUNCH */
    case 96: return 0;
    case 97: return 101376;       /* MAX_SHARED_MEMORY_PER_BLOCK_OPTIN */
    case 98: return 0;
    case 99: return 1;            /* HOST_REGISTER_SUPPORTED */
    case 100: case 101: return 0;
    case 102: return 0;           /* VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED: keep TRT off the VMM path */
    case 103: case 104: case 105: return 0;
    case 106: return 16;          /* MAX_BLOCKS_PER_MULTIPROCESSOR */
    case 107: return 0;
    case 108: return 0;           /* MAX_PERSISTING_L2_CACHE_SIZE */
    case 109: return 0;
    case 111: return 1024;        /* RESERVED_SHARED_MEMORY_PER_BLOCK */
    case 115: return 1;           /* MEMORY_POOLS_SUPPORTED */
    case 120: return 0;           /* CLUSTER_LAUNCH */
    default: *known = 0; return 0;
    }
}

MOCKAPI CUresult cuDeviceGetCount(int *n) { mock_called("cuDeviceGetCount"); *n = 1; LOG("cuDeviceGetCount\t1"); return CUDA_SUCCESS; }

MOCKAPI CUresult cuDeviceGet(CUdevice *d, int ordinal) { mock_called("cuDeviceGet");
    if (ordinal != 0) return CUDA_ERROR_INVALID_DEVICE;
    *d = 0;
    return CUDA_SUCCESS;
}

MOCKAPI CUresult cuDeviceGetName(char *name, int len, CUdevice d) { mock_called("cuDeviceGetName");
    mock_init_once();
    if (d != 0) return CUDA_ERROR_INVALID_DEVICE;
    snprintf(name, (size_t)len, "%s", g_name);
    LOG("cuDeviceGetName\t%s", name);
    return CUDA_SUCCESS;
}

MOCKAPI CUresult cuDeviceGetAttribute(int *v, int attrib, CUdevice d) { mock_called("cuDeviceGetAttribute");
    mock_init_once();
    if (d != 0) return CUDA_ERROR_INVALID_DEVICE;
    int known;
    *v = attribute(attrib, &known);
    LOG("cuDeviceGetAttribute\t%d\t%d%s", attrib, *v, known ? "" : "\tunknown");
    return CUDA_SUCCESS;
}

MOCKAPI CUresult cuDeviceComputeCapability(int *major, int *minor, CUdevice d) { mock_called("cuDeviceComputeCapability");
    (void)d;
    mock_init_once();
    *major = g_cc / 10; *minor = g_cc % 10;
    return CUDA_SUCCESS;
}

MOCKAPI CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice d) { mock_called("cuDeviceTotalMem_v2"); (void)d; *bytes = (size_t)12 << 30; return CUDA_SUCCESS; }
MOCKAPI CUresult cuDeviceTotalMem(unsigned int *bytes, CUdevice d) { mock_called("cuDeviceTotalMem"); (void)d; *bytes = 0xFFFFFFFFu; return CUDA_SUCCESS; }

MOCKAPI CUresult cuDeviceGetUuid(CUuuid *u, CUdevice d) { mock_called("cuDeviceGetUuid"); (void)d; *u = DEVICE_UUID; return CUDA_SUCCESS; }
MOCKAPI CUresult cuDeviceGetUuid_v2(CUuuid *u, CUdevice d) { mock_called("cuDeviceGetUuid_v2"); (void)d; *u = DEVICE_UUID; return CUDA_SUCCESS; }

MOCKAPI CUresult cuDeviceGetLuid(char *luid, unsigned int *mask, CUdevice d) { mock_called("cuDeviceGetLuid");
    (void)d;
    memset(luid, 0, 8);
    luid[0] = 0x4d;
    *mask = 1;
    return CUDA_SUCCESS;
}

struct devprop { int maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3], sharedMemPerBlock,
                 totalConstantMemory, SIMDWidth, memPitch, regsPerBlock, clockRate, textureAlign; };

MOCKAPI CUresult cuDeviceGetProperties(struct devprop *p, CUdevice d) { mock_called("cuDeviceGetProperties");
    (void)d;
    struct devprop v = {1024, {1024, 1024, 64}, {2147483647, 65535, 65535}, 49152, 65536, 32,
                        2147483647, 65536, 1710000, 512};
    *p = v;
    return CUDA_SUCCESS;
}

MOCKAPI CUresult cuDeviceGetPCIBusId(char *s, int len, CUdevice d) { mock_called("cuDeviceGetPCIBusId");
    (void)d;
    snprintf(s, (size_t)len, "0000:01:00.0");
    return CUDA_SUCCESS;
}

MOCKAPI CUresult cuDeviceGetByPCIBusId(CUdevice *d, const char *id) { mock_called("cuDeviceGetByPCIBusId"); (void)id; *d = 0; return CUDA_SUCCESS; }
MOCKAPI CUresult cuDeviceCanAccessPeer(int *r, CUdevice a, CUdevice b) { mock_called("cuDeviceCanAccessPeer"); (void)a; (void)b; *r = 0; return CUDA_SUCCESS; }
MOCKAPI CUresult cuDeviceGetP2PAttribute(int *v, int attr, CUdevice a, CUdevice b) { mock_called("cuDeviceGetP2PAttribute");
    (void)attr; (void)a; (void)b; *v = 0; return CUDA_SUCCESS;
}
MOCKAPI CUresult cuDeviceGetExecAffinitySupport(int *v, int type, CUdevice d) { mock_called("cuDeviceGetExecAffinitySupport"); (void)type; (void)d; *v = 0; return CUDA_SUCCESS; }

static int g_mempool_dummy;
MOCKAPI CUresult cuDeviceGetDefaultMemPool(void **pool, CUdevice d) { mock_called("cuDeviceGetDefaultMemPool"); (void)d; *pool = &g_mempool_dummy; return CUDA_SUCCESS; }
MOCKAPI CUresult cuDeviceGetMemPool(void **pool, CUdevice d) { mock_called("cuDeviceGetMemPool"); (void)d; *pool = &g_mempool_dummy; return CUDA_SUCCESS; }
MOCKAPI CUresult cuDeviceSetMemPool(CUdevice d, void *pool) { mock_called("cuDeviceSetMemPool"); (void)d; (void)pool; return CUDA_SUCCESS; }
MOCKAPI CUresult cuMemPoolSetAttribute(void *pool, int attr, void *v) { mock_called("cuMemPoolSetAttribute");
    LOG("cuMemPoolSetAttribute\t%d", attr); (void)pool; (void)v; return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemPoolGetAttribute(void *pool, int attr, void *v) { mock_called("cuMemPoolGetAttribute");
    (void)pool; LOG("cuMemPoolGetAttribute\t%d", attr);
    memset(v, 0, 8);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemPoolTrimTo(void *pool, size_t keep) { mock_called("cuMemPoolTrimTo"); (void)pool; (void)keep; return CUDA_SUCCESS; }

/* ---------------------------------------------------------------------------------------------
 * contexts
 */
static void ctx_push(struct ctx *c) { if (t_ctx_depth < CTX_STACK) t_ctx_stack[t_ctx_depth++] = c; }

MOCKAPI CUresult cuDevicePrimaryCtxRetain(struct ctx **pc, CUdevice d) { mock_called("cuDevicePrimaryCtxRetain");
    (void)d;
    g_primary_refs++;
    *pc = &g_primary;
    LOG("cuDevicePrimaryCtxRetain\trefs=%d", g_primary_refs);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuDevicePrimaryCtxRelease_v2(CUdevice d) { mock_called("cuDevicePrimaryCtxRelease_v2"); (void)d; if (g_primary_refs) g_primary_refs--; return CUDA_SUCCESS; }
MOCKAPI CUresult cuDevicePrimaryCtxRelease(CUdevice d) { mock_called("cuDevicePrimaryCtxRelease"); return cuDevicePrimaryCtxRelease_v2(d); }
MOCKAPI CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice d, unsigned flags) { mock_called("cuDevicePrimaryCtxSetFlags_v2"); (void)d; g_primary.flags = flags; return CUDA_SUCCESS; }
MOCKAPI CUresult cuDevicePrimaryCtxSetFlags(CUdevice d, unsigned flags) { mock_called("cuDevicePrimaryCtxSetFlags"); return cuDevicePrimaryCtxSetFlags_v2(d, flags); }
MOCKAPI CUresult cuDevicePrimaryCtxGetState(CUdevice d, unsigned *flags, int *active) { mock_called("cuDevicePrimaryCtxGetState");
    (void)d; *flags = g_primary.flags; *active = g_primary_refs > 0; return CUDA_SUCCESS;
}
MOCKAPI CUresult cuDevicePrimaryCtxReset_v2(CUdevice d) { mock_called("cuDevicePrimaryCtxReset_v2"); (void)d; LOG("cuDevicePrimaryCtxReset"); return CUDA_SUCCESS; }
MOCKAPI CUresult cuDevicePrimaryCtxReset(CUdevice d) { mock_called("cuDevicePrimaryCtxReset"); return cuDevicePrimaryCtxReset_v2(d); }

MOCKAPI CUresult cuCtxCreate_v2(struct ctx **pc, unsigned flags, CUdevice d) { mock_called("cuCtxCreate_v2");
    struct ctx *c = (struct ctx *)calloc(1, sizeof *c);
    c->magic = MAGIC_CTX; c->dev = d; c->flags = flags; c->id = (unsigned long long)InterlockedIncrement(&g_ids);
    ctx_push(c);
    *pc = c;
    LOG("cuCtxCreate\tflags=%u", flags);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuCtxCreate_v3(struct ctx **pc, void *params, int n, unsigned flags, CUdevice d) { mock_called("cuCtxCreate_v3");
    (void)params; (void)n; return cuCtxCreate_v2(pc, flags, d);
}
MOCKAPI CUresult cuCtxCreate_v4(struct ctx **pc, void *params, unsigned flags, CUdevice d) { mock_called("cuCtxCreate_v4");
    (void)params; return cuCtxCreate_v2(pc, flags, d);
}
MOCKAPI CUresult cuCtxDestroy_v2(struct ctx *c) { mock_called("cuCtxDestroy_v2");
    LOG("cuCtxDestroy");
    for (int i = 0; i < t_ctx_depth; i++) if (t_ctx_stack[i] == c) t_ctx_stack[i] = &g_primary;
    return CUDA_SUCCESS; /* leaked on purpose: handles may still be referenced */
}
MOCKAPI CUresult cuCtxPushCurrent_v2(struct ctx *c) { mock_called("cuCtxPushCurrent_v2"); ctx_push(c ? c : &g_primary); return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxPopCurrent_v2(struct ctx **pc) { mock_called("cuCtxPopCurrent_v2");
    struct ctx *c = t_ctx_depth ? t_ctx_stack[--t_ctx_depth] : NULL;
    if (pc) *pc = c;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuCtxSetCurrent(struct ctx *c) { mock_called("cuCtxSetCurrent");
    if (!c) { if (t_ctx_depth) t_ctx_depth--; return CUDA_SUCCESS; }
    if (t_ctx_depth) t_ctx_stack[t_ctx_depth - 1] = c; else ctx_push(c);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuCtxGetCurrent(struct ctx **pc) { mock_called("cuCtxGetCurrent"); *pc = cur_ctx(); return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxGetDevice(CUdevice *d) { mock_called("cuCtxGetDevice"); *d = 0; return cur_ctx() ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT; }
MOCKAPI CUresult cuCtxSynchronize(void) { mock_called("cuCtxSynchronize"); return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxGetFlags(unsigned *f) { mock_called("cuCtxGetFlags"); struct ctx *c = cur_ctx(); *f = c ? c->flags : 0; return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxSetFlags(unsigned f) { mock_called("cuCtxSetFlags"); struct ctx *c = cur_ctx(); if (c) c->flags = f; return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxGetApiVersion(struct ctx *c, unsigned *v) { mock_called("cuCtxGetApiVersion"); (void)c; *v = 3020; return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxGetId(struct ctx *c, unsigned long long *id) { mock_called("cuCtxGetId");
    if (!c) c = cur_ctx();
    *id = c ? c->id : 0;
    return CUDA_SUCCESS;
}
static size_t g_limits[16] = {1024, 1048576, 8388608, 2, 2048, 64, 0, 0};
MOCKAPI CUresult cuCtxGetLimit(size_t *v, int lim) { mock_called("cuCtxGetLimit"); *v = (lim >= 0 && lim < 16) ? g_limits[lim] : 0; return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxSetLimit(int lim, size_t v) { mock_called("cuCtxSetLimit");
    LOG("cuCtxSetLimit\t%d\t%zu", lim, v);
    if (lim >= 0 && lim < 16) g_limits[lim] = v;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuCtxGetCacheConfig(int *c) { mock_called("cuCtxGetCacheConfig"); *c = 0; return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxSetCacheConfig(int c) { mock_called("cuCtxSetCacheConfig"); (void)c; return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxGetSharedMemConfig(int *c) { mock_called("cuCtxGetSharedMemConfig"); *c = 1; return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxSetSharedMemConfig(int c) { mock_called("cuCtxSetSharedMemConfig"); (void)c; return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxGetStreamPriorityRange(int *least, int *greatest) { mock_called("cuCtxGetStreamPriorityRange");
    if (least) *least = 0;
    if (greatest) *greatest = -5;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuCtxResetPersistingL2Cache(void) { mock_called("cuCtxResetPersistingL2Cache"); return CUDA_SUCCESS; }
MOCKAPI CUresult cuCtxEnablePeerAccess(struct ctx *c, unsigned f) { mock_called("cuCtxEnablePeerAccess"); (void)c; (void)f; return CUDA_ERROR_INVALID_DEVICE; }
MOCKAPI CUresult cuCtxGetExecAffinity(void *a, int t) { mock_called("cuCtxGetExecAffinity"); (void)a; (void)t; return CUDA_ERROR_NOT_SUPPORTED; }

/* ---------------------------------------------------------------------------------------------
 * memory
 */
MOCKAPI CUresult cuMemAlloc_v2(CUdeviceptr *p, size_t n) { mock_called("cuMemAlloc_v2");
    void *m = mem_alloc(n, 0);
    LOG("cuMemAlloc\t%zu\t%p\tlive=%zu", n, m, g_alloc_bytes);
    if (!m) return CUDA_ERROR_OUT_OF_MEMORY;
    *p = (CUdeviceptr)(uintptr_t)m;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemAllocManaged(CUdeviceptr *p, size_t n, unsigned f) { mock_called("cuMemAllocManaged"); (void)f; return cuMemAlloc_v2(p, n); }
MOCKAPI CUresult cuMemAllocPitch_v2(CUdeviceptr *p, size_t *pitch, size_t w, size_t h, unsigned elem) { mock_called("cuMemAllocPitch_v2");
    (void)elem;
    size_t pw = (w + 511) & ~(size_t)511;
    *pitch = pw;
    return cuMemAlloc_v2(p, pw * h);
}
MOCKAPI CUresult cuMemFree_v2(CUdeviceptr p) { mock_called("cuMemFree_v2");
    LOG("cuMemFree\t%p", (void *)(uintptr_t)p);
    return mem_free((void *)(uintptr_t)p) ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemAllocAsync(CUdeviceptr *p, size_t n, CUstream s) { mock_called("cuMemAllocAsync"); (void)s; return cuMemAlloc_v2(p, n); }
MOCKAPI CUresult cuMemAllocFromPoolAsync(CUdeviceptr *p, size_t n, void *pool, CUstream s) { mock_called("cuMemAllocFromPoolAsync");
    (void)pool; (void)s; return cuMemAlloc_v2(p, n);
}
MOCKAPI CUresult cuMemFreeAsync(CUdeviceptr p, CUstream s) { mock_called("cuMemFreeAsync"); (void)s; return cuMemFree_v2(p); }
MOCKAPI CUresult cuMemGetInfo_v2(size_t *free_, size_t *total) { mock_called("cuMemGetInfo_v2");
    size_t t = (size_t)12 << 30;
    if (total) *total = t;
    if (free_) *free_ = t - (g_alloc_bytes < t ? g_alloc_bytes : t);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemAllocHost_v2(void **p, size_t n) { mock_called("cuMemAllocHost_v2"); *p = mem_alloc(n, 1); return *p ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY; }
MOCKAPI CUresult cuMemHostAlloc(void **p, size_t n, unsigned f) { mock_called("cuMemHostAlloc"); (void)f; return cuMemAllocHost_v2(p, n); }
MOCKAPI CUresult cuMemFreeHost(void *p) { mock_called("cuMemFreeHost"); return mem_free(p) ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS; }
MOCKAPI CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr *d, void *h, unsigned f) { mock_called("cuMemHostGetDevicePointer_v2"); (void)f; *d = (CUdeviceptr)(uintptr_t)h; return CUDA_SUCCESS; }
MOCKAPI CUresult cuMemHostGetFlags(unsigned *f, void *p) { mock_called("cuMemHostGetFlags"); (void)p; *f = 0; return CUDA_SUCCESS; }
MOCKAPI CUresult cuMemHostRegister_v2(void *p, size_t n, unsigned f) { mock_called("cuMemHostRegister_v2"); (void)p; (void)n; (void)f; return CUDA_SUCCESS; }
MOCKAPI CUresult cuMemHostUnregister(void *p) { mock_called("cuMemHostUnregister"); (void)p; return CUDA_SUCCESS; }
MOCKAPI CUresult cuMemGetAddressRange_v2(CUdeviceptr *base, size_t *size, CUdeviceptr p) { mock_called("cuMemGetAddressRange_v2");
    EnterCriticalSection(&g_lock);
    struct alloc *a = alloc_find((uintptr_t)p);
    LeaveCriticalSection(&g_lock);
    if (!a) return CUDA_ERROR_NOT_FOUND;
    if (base) *base = a->base;
    if (size) *size = a->size;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemPrefetchAsync(CUdeviceptr p, size_t n, CUdevice d, CUstream s) { mock_called("cuMemPrefetchAsync"); (void)p; (void)n; (void)d; (void)s; return CUDA_SUCCESS; }
MOCKAPI CUresult cuMemAdvise(CUdeviceptr p, size_t n, int a, CUdevice d) { mock_called("cuMemAdvise"); (void)p; (void)n; (void)a; (void)d; return CUDA_SUCCESS; }

#define P(x) ((void *)(uintptr_t)(x))
MOCKAPI CUresult cuMemcpy(CUdeviceptr d, CUdeviceptr s, size_t n) { mock_called("cuMemcpy"); memmove(P(d), P(s), n); return CUDA_SUCCESS; }
/* an asynchronous copy or fill on a stream that is being captured is a node of the graph */
static int captured_copy(CUstream st, void *d, const void *s, size_t n) {
    struct graph *g = g_exec ? stream_graph(st) : NULL;
    if (!g) return 0;
    struct gnode *node = gnode_new(N_MEMCPY);
    node->dst = d; node->src = s; node->n = n;
    graph_add(g, node);
    return 1;
}
static int captured_fill(CUstream st, void *d, unsigned v, size_t n, unsigned width) {
    struct graph *g = g_exec ? stream_graph(st) : NULL;
    if (!g) return 0;
    struct gnode *node = gnode_new(N_MEMSET);
    node->dst = d; node->value = v; node->n = n; node->width = width;
    graph_add(g, node);
    return 1;
}
MOCKAPI CUresult cuMemcpyAsync(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st) { mock_called("cuMemcpyAsync"); if (captured_copy(st, P(d), P(s), n)) return CUDA_SUCCESS; return cuMemcpy(d, s, n); }
MOCKAPI CUresult cuMemcpyHtoD_v2(CUdeviceptr d, const void *s, size_t n) { mock_called("cuMemcpyHtoD_v2"); memmove(P(d), s, n); return CUDA_SUCCESS; }
MOCKAPI CUresult cuMemcpyDtoH_v2(void *d, CUdeviceptr s, size_t n) { mock_called("cuMemcpyDtoH_v2"); memmove(d, P(s), n); return CUDA_SUCCESS; }
MOCKAPI CUresult cuMemcpyDtoD_v2(CUdeviceptr d, CUdeviceptr s, size_t n) { mock_called("cuMemcpyDtoD_v2"); memmove(P(d), P(s), n); return CUDA_SUCCESS; }
MOCKAPI CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr d, const void *s, size_t n, CUstream st) { mock_called("cuMemcpyHtoDAsync_v2"); if (captured_copy(st, P(d), s, n)) return CUDA_SUCCESS; return cuMemcpyHtoD_v2(d, s, n); }
MOCKAPI CUresult cuMemcpyDtoHAsync_v2(void *d, CUdeviceptr s, size_t n, CUstream st) { mock_called("cuMemcpyDtoHAsync_v2"); if (captured_copy(st, d, P(s), n)) return CUDA_SUCCESS; return cuMemcpyDtoH_v2(d, s, n); }
MOCKAPI CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st) { mock_called("cuMemcpyDtoDAsync_v2"); if (captured_copy(st, P(d), P(s), n)) return CUDA_SUCCESS; return cuMemcpyDtoD_v2(d, s, n); }
MOCKAPI CUresult cuMemcpyPeer(CUdeviceptr d, void *dc, CUdeviceptr s, void *sc, size_t n) { mock_called("cuMemcpyPeer"); (void)dc; (void)sc; return cuMemcpy(d, s, n); }
MOCKAPI CUresult cuMemcpyPeerAsync(CUdeviceptr d, void *dc, CUdeviceptr s, void *sc, size_t n, CUstream st) { mock_called("cuMemcpyPeerAsync");
    (void)dc; (void)sc; (void)st; return cuMemcpy(d, s, n);
}

struct memcpy2d {
    size_t srcXInBytes, srcY; int srcMemoryType; const void *srcHost; CUdeviceptr srcDevice; void *srcArray; size_t srcPitch;
    size_t dstXInBytes, dstY; int dstMemoryType; void *dstHost; CUdeviceptr dstDevice; void *dstArray; size_t dstPitch;
    size_t WidthInBytes, Height;
};

/* -- CUDA arrays, textures and surfaces ------------------------------------------------------
 * The Video Effects runtime samples images through texture objects backed by CUDA arrays. An
 * array here is host memory laid out row by row (pitch = width * element size); texture and
 * surface objects are numbered handles that remember their resource. Kernels never run, so
 * nothing reads through them; what matters is that creation and copies behave and are logged. */
#define MOCK_ARRAY_MAGIC 0x41524159u  /* "ARAY" */
struct mock_array {
    unsigned magic, format, channels, flags;
    size_t width, height, depth, elem, pitch;
    char *data;
};
struct array_desc { size_t Width, Height; unsigned Format, NumChannels; };
struct array3d_desc { size_t Width, Height, Depth; unsigned Format, NumChannels, Flags; };

static size_t format_bytes(unsigned f) {
    switch (f) {
    case 0x01: case 0x08: return 1;          /* UNSIGNED_INT8, SIGNED_INT8 */
    case 0x02: case 0x09: case 0x10: return 2; /* UNSIGNED_INT16, SIGNED_INT16, HALF */
    case 0x03: case 0x0a: case 0x20: return 4; /* UNSIGNED_INT32, SIGNED_INT32, FLOAT */
    default: return 0;
    }
}

static CUresult make_array(void **out, size_t w, size_t h, size_t d, unsigned format, unsigned ch, unsigned flags) {
    size_t eb = format_bytes(format);
    if (!out || !eb || !ch || !w) return CUDA_ERROR_INVALID_VALUE;
    struct mock_array *a = (struct mock_array *)calloc(1, sizeof *a);
    a->magic = MOCK_ARRAY_MAGIC; a->format = format; a->channels = ch; a->flags = flags;
    a->width = w; a->height = h ? h : 1; a->depth = d ? d : 1; a->elem = eb * ch; a->pitch = w * a->elem;
    a->data = (char *)calloc(a->pitch * a->height * a->depth, 1);
    *out = a;
    LOG("cuArrayCreate\t%zux%zux%zu\tformat=0x%x\tchannels=%u\tflags=0x%x\t%p", w, h, d, format, ch, flags, (void *)a);
    return CUDA_SUCCESS;
}

static struct mock_array *A(void *h) {
    struct mock_array *a = (struct mock_array *)h;
    return a && a->magic == MOCK_ARRAY_MAGIC ? a : NULL;
}

MOCKAPI CUresult cuArrayCreate_v2(void **out, const struct array_desc *d) { mock_called("cuArrayCreate_v2");
    return d ? make_array(out, d->Width, d->Height, 0, d->Format, d->NumChannels, 0) : CUDA_ERROR_INVALID_VALUE;
}
MOCKAPI CUresult cuArray3DCreate_v2(void **out, const struct array3d_desc *d) { mock_called("cuArray3DCreate_v2");
    return d ? make_array(out, d->Width, d->Height, d->Depth, d->Format, d->NumChannels, d->Flags)
             : CUDA_ERROR_INVALID_VALUE;
}
MOCKAPI CUresult cuArrayDestroy(void *h) { mock_called("cuArrayDestroy");
    struct mock_array *a = A(h);
    if (!a) return CUDA_ERROR_INVALID_VALUE;
    a->magic = 0; free(a->data); free(a);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuArrayGetDescriptor_v2(struct array_desc *d, void *h) { mock_called("cuArrayGetDescriptor_v2");
    struct mock_array *a = A(h);
    if (!a || !d) return CUDA_ERROR_INVALID_VALUE;
    d->Width = a->width; d->Height = a->height; d->Format = a->format; d->NumChannels = a->channels;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuArray3DGetDescriptor_v2(struct array3d_desc *d, void *h) { mock_called("cuArray3DGetDescriptor_v2");
    struct mock_array *a = A(h);
    if (!a || !d) return CUDA_ERROR_INVALID_VALUE;
    d->Width = a->width; d->Height = a->height; d->Depth = a->depth; d->Format = a->format;
    d->NumChannels = a->channels; d->Flags = a->flags;
    return CUDA_SUCCESS;
}

/* Resolve one side of a copy to (base pointer, pitch). Memory types: 1 host, 2 device, 3 array,
 * 4 unified (treated as a pointer). */
static char *side(int type, const void *host, CUdeviceptr dev, void *arr, size_t *pitch) {
    if (type == 3) {
        struct mock_array *a = A(arr);
        if (!a) return NULL;
        *pitch = a->pitch;
        return a->data;
    }
    return (char *)(type == 1 ? (void *)host : P(dev));
}

MOCKAPI CUresult cuMemcpy2D_v2(const struct memcpy2d *c) { mock_called("cuMemcpy2D_v2");
    size_t sp = c->srcPitch, dp = c->dstPitch;
    const char *s = side(c->srcMemoryType, c->srcHost, c->srcDevice, c->srcArray, &sp);
    char *d = side(c->dstMemoryType, c->dstHost, c->dstDevice, c->dstArray, &dp);
    if (!s || !d) return CUDA_ERROR_INVALID_VALUE;
    for (size_t y = 0; y < c->Height; y++)
        memmove(d + (c->dstY + y) * dp + c->dstXInBytes, s + (c->srcY + y) * sp + c->srcXInBytes, c->WidthInBytes);
    return CUDA_SUCCESS;
}

struct memcpy3d {
    size_t srcXInBytes, srcY, srcZ, srcLOD; int srcMemoryType; const void *srcHost; CUdeviceptr srcDevice;
    void *srcArray; void *reserved0; size_t srcPitch, srcHeight;
    size_t dstXInBytes, dstY, dstZ, dstLOD; int dstMemoryType; void *dstHost; CUdeviceptr dstDevice;
    void *dstArray; void *reserved1; size_t dstPitch, dstHeight;
    size_t WidthInBytes, Height, Depth;
};

MOCKAPI CUresult cuMemcpy3D_v2(const struct memcpy3d *c) { mock_called("cuMemcpy3D_v2");
    size_t sp = c->srcPitch, dp = c->dstPitch, sh = c->srcHeight, dh = c->dstHeight;
    const char *s = side(c->srcMemoryType, c->srcHost, c->srcDevice, c->srcArray, &sp);
    char *d = side(c->dstMemoryType, c->dstHost, c->dstDevice, c->dstArray, &dp);
    if (!s || !d) return CUDA_ERROR_INVALID_VALUE;
    if (c->srcMemoryType == 3) sh = A(c->srcArray)->height;
    if (c->dstMemoryType == 3) dh = A(c->dstArray)->height;
    for (size_t z = 0; z < (c->Depth ? c->Depth : 1); z++)
        for (size_t y = 0; y < c->Height; y++)
            memmove(d + ((c->dstZ + z) * dh + c->dstY + y) * dp + c->dstXInBytes,
                    s + ((c->srcZ + z) * sh + c->srcY + y) * sp + c->srcXInBytes, c->WidthInBytes);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemcpy3DAsync_v2(const struct memcpy3d *c, CUstream st) { mock_called("cuMemcpy3DAsync_v2"); (void)st; return cuMemcpy3D_v2(c); }

MOCKAPI CUresult cuMemcpyHtoA_v2(void *dst, size_t off, const void *src, size_t n) { mock_called("cuMemcpyHtoA_v2");
    struct mock_array *a = A(dst);
    if (!a) return CUDA_ERROR_INVALID_VALUE;
    memmove(a->data + off, src, n);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemcpyAtoH_v2(void *dst, void *src, size_t off, size_t n) { mock_called("cuMemcpyAtoH_v2");
    struct mock_array *a = A(src);
    if (!a) return CUDA_ERROR_INVALID_VALUE;
    memmove(dst, a->data + off, n);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemcpyHtoAAsync_v2(void *dst, size_t off, const void *src, size_t n, CUstream st) { mock_called("cuMemcpyHtoAAsync_v2");
    (void)st; return cuMemcpyHtoA_v2(dst, off, src, n);
}
MOCKAPI CUresult cuMemcpyAtoHAsync_v2(void *dst, void *src, size_t off, size_t n, CUstream st) { mock_called("cuMemcpyAtoHAsync_v2");
    (void)st; return cuMemcpyAtoH_v2(dst, src, off, n);
}
MOCKAPI CUresult cuMemcpyDtoA_v2(void *dst, size_t off, CUdeviceptr src, size_t n) { mock_called("cuMemcpyDtoA_v2"); return cuMemcpyHtoA_v2(dst, off, P(src), n); }
MOCKAPI CUresult cuMemcpyAtoD_v2(CUdeviceptr dst, void *src, size_t off, size_t n) { mock_called("cuMemcpyAtoD_v2"); return cuMemcpyAtoH_v2(P(dst), src, off, n); }

/* CUDA_RESOURCE_DESC starts with the resource type: 0 array, 1 mipmapped array, 2 linear,
 * 3 pitch2D. Texture and surface objects are handles counted from 1. */
#include "exec_tex.c"
MOCKAPI CUresult cuMemcpy2DUnaligned_v2(const struct memcpy2d *c) { mock_called("cuMemcpy2DUnaligned_v2"); return cuMemcpy2D_v2(c); }
MOCKAPI CUresult cuMemcpy2DAsync_v2(const struct memcpy2d *c, CUstream s) { mock_called("cuMemcpy2DAsync_v2"); (void)s; return cuMemcpy2D_v2(c); }

MOCKAPI CUresult cuMemsetD8_v2(CUdeviceptr d, unsigned char v, size_t n) { mock_called("cuMemsetD8_v2"); memset(P(d), v, n); return CUDA_SUCCESS; }
MOCKAPI CUresult cuMemsetD16_v2(CUdeviceptr d, unsigned short v, size_t n) { mock_called("cuMemsetD16_v2");
    unsigned short *p = (unsigned short *)P(d);
    for (size_t i = 0; i < n; i++) p[i] = v;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemsetD32_v2(CUdeviceptr d, unsigned v, size_t n) { mock_called("cuMemsetD32_v2");
    unsigned *p = (unsigned *)P(d);
    if (v == 0) memset(p, 0, n * 4); else for (size_t i = 0; i < n; i++) p[i] = v;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemsetD8Async(CUdeviceptr d, unsigned char v, size_t n, CUstream s) { mock_called("cuMemsetD8Async"); if (captured_fill(s, P(d), v, n, 1)) return CUDA_SUCCESS; return cuMemsetD8_v2(d, v, n); }
MOCKAPI CUresult cuMemsetD16Async(CUdeviceptr d, unsigned short v, size_t n, CUstream s) { mock_called("cuMemsetD16Async"); if (captured_fill(s, P(d), v, n, 2)) return CUDA_SUCCESS; return cuMemsetD16_v2(d, v, n); }
MOCKAPI CUresult cuMemsetD32Async(CUdeviceptr d, unsigned v, size_t n, CUstream s) { mock_called("cuMemsetD32Async"); if (captured_fill(s, P(d), v, n, 4)) return CUDA_SUCCESS; return cuMemsetD32_v2(d, v, n); }
MOCKAPI CUresult cuMemsetD2D8_v2(CUdeviceptr d, size_t pitch, unsigned char v, size_t w, size_t h) { mock_called("cuMemsetD2D8_v2");
    for (size_t y = 0; y < h; y++) memset((char *)P(d) + y * pitch, v, w);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemsetD2D32_v2(CUdeviceptr d, size_t pitch, unsigned v, size_t w, size_t h) { mock_called("cuMemsetD2D32_v2");
    for (size_t y = 0; y < h; y++) cuMemsetD32_v2(d + y * pitch, v, w);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuMemsetD2D8Async(CUdeviceptr d, size_t pitch, unsigned char v, size_t w, size_t h, CUstream s) { mock_called("cuMemsetD2D8Async");
    (void)s; return cuMemsetD2D8_v2(d, pitch, v, w, h);
}
MOCKAPI CUresult cuMemsetD2D32Async(CUdeviceptr d, size_t pitch, unsigned v, size_t w, size_t h, CUstream s) { mock_called("cuMemsetD2D32Async");
    (void)s; return cuMemsetD2D32_v2(d, pitch, v, w, h);
}

static CUresult pointer_attribute(void *data, int attr, CUdeviceptr p) {
    EnterCriticalSection(&g_lock);
    struct alloc *a = alloc_find((uintptr_t)p);
    LeaveCriticalSection(&g_lock);
    switch (attr) {
    case 1: *(void **)data = &g_primary; break;                  /* CONTEXT */
    case 2: *(unsigned *)data = (a && !a->host) ? 2 : 1; break;  /* MEMORY_TYPE */
    case 3: case 4: *(void **)data = P(p); break;                /* DEVICE/HOST_POINTER */
    case 6: *(int *)data = 1; break;                             /* SYNC_MEMOPS */
    case 7: *(unsigned long long *)data = a ? a->base : 0; break;/* BUFFER_ID */
    case 8: *(int *)data = 0; break;                             /* IS_MANAGED */
    case 9: *(int *)data = 0; break;                             /* DEVICE_ORDINAL */
    case 11: *(void **)data = a ? (void *)a->base : P(p); break; /* RANGE_START_ADDR */
    case 12: *(size_t *)data = a ? a->size : 0; break;           /* RANGE_SIZE */
    case 13: *(int *)data = 1; break;                            /* MAPPED */
    case 17: *(void **)data = NULL; break;                       /* MEMPOOL_HANDLE */
    default: LOG("cuPointerGetAttribute\tunknown=%d", attr); return CUDA_ERROR_INVALID_VALUE;
    }
    return (a || attr == 1) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}
MOCKAPI CUresult cuPointerGetAttribute(void *data, int attr, CUdeviceptr p) { mock_called("cuPointerGetAttribute"); return pointer_attribute(data, attr, p); }
MOCKAPI CUresult cuPointerGetAttributes(unsigned n, int *attrs, void **data, CUdeviceptr p) { mock_called("cuPointerGetAttributes");
    for (unsigned i = 0; i < n; i++) if (data[i]) pointer_attribute(data[i], attrs[i], p);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuPointerSetAttribute(const void *v, int attr, CUdeviceptr p) { mock_called("cuPointerSetAttribute"); (void)v; (void)attr; (void)p; return CUDA_SUCCESS; }

/* ---------------------------------------------------------------------------------------------
 * streams, events, graphs
 */
static void *obj(unsigned magic, size_t size) {
    unsigned *o = (unsigned *)calloc(1, size);
    *o = magic;
    return o;
}

static struct stream *g_streams;
MOCKAPI CUresult cuStreamCreate(CUstream *s, unsigned f) { mock_called("cuStreamCreate");
    struct stream *st = (struct stream *)obj(MAGIC_STREAM, sizeof(struct stream));
    st->flags = f; st->id = (unsigned long long)InterlockedIncrement(&g_ids);
    EnterCriticalSection(&g_lock);
    st->all = g_streams; g_streams = st;
    LeaveCriticalSection(&g_lock);
    *s = st;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuStreamCreateWithPriority(CUstream *s, unsigned f, int prio) { mock_called("cuStreamCreateWithPriority");
    cuStreamCreate(s, f);
    ((struct stream *)*s)->priority = prio;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuStreamDestroy_v2(CUstream s) { mock_called("cuStreamDestroy_v2"); (void)s; return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamSynchronize(CUstream s) { mock_called("cuStreamSynchronize"); (void)s; return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamQuery(CUstream s) { mock_called("cuStreamQuery"); (void)s; return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamWaitEvent(CUstream s, CUevent e, unsigned f) { mock_called("cuStreamWaitEvent"); (void)f;
    /* a stream that waits for an event recorded in a capture joins the capture (CUDA) */
    struct event *ev = (struct event *)e;
    if (ev && ev->cap && ev->cap->open && s && (uintptr_t)s > 2 && !((struct stream *)s)->capturing) {
        ((struct stream *)s)->capturing = 1;
        ((struct stream *)s)->cap = ev->cap;
        LOG("capture_joined\tstream=%llu", ((struct stream *)s)->id);
    }
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuStreamGetFlags(CUstream s, unsigned *f) { mock_called("cuStreamGetFlags"); *f = s ? ((struct stream *)s)->flags : 0; return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamGetPriority(CUstream s, int *p) { mock_called("cuStreamGetPriority"); *p = (s && (uintptr_t)s > 2) ? ((struct stream *)s)->priority : 0; return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamGetCtx(CUstream s, struct ctx **c) { mock_called("cuStreamGetCtx"); (void)s; *c = cur_ctx() ? cur_ctx() : &g_primary; return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamGetCtx_v2(CUstream s, struct ctx **c, void **gc) { mock_called("cuStreamGetCtx_v2"); (void)s; *c = cur_ctx() ? cur_ctx() : &g_primary; if (gc) *gc = NULL; return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamGetId(CUstream s, unsigned long long *id) { mock_called("cuStreamGetId");
    *id = (s && (uintptr_t)s > 2) ? ((struct stream *)s)->id : 0;
    return CUDA_SUCCESS;
}
typedef void (*host_cb)(void *);
typedef void (*stream_cb)(CUstream, CUresult, void *);
MOCKAPI CUresult cuLaunchHostFunc(CUstream s, host_cb fn, void *data) { mock_called("cuLaunchHostFunc");
    struct graph *g = g_exec ? stream_graph(s) : NULL;
    if (g) { struct gnode *n = gnode_new(N_HOST); n->host = fn; n->data = data; graph_add(g, n); return CUDA_SUCCESS; }
    fn(data); return CUDA_SUCCESS;
}
MOCKAPI CUresult cuStreamAddCallback(CUstream s, stream_cb fn, void *data, unsigned f) { mock_called("cuStreamAddCallback"); (void)f; fn(s, CUDA_SUCCESS, data); return CUDA_SUCCESS; }
static int stream_capturing(CUstream s) { return s && (uintptr_t)s > 2 && ((struct stream *)s)->capturing; }
MOCKAPI CUresult cuStreamIsCapturing(CUstream s, int *status) { mock_called("cuStreamIsCapturing"); *status = stream_capturing(s); return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamGetCaptureInfo(CUstream s, int *status, unsigned long long *id) { mock_called("cuStreamGetCaptureInfo");
    *status = stream_capturing(s);
    if (id) *id = 1;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuStreamGetCaptureInfo_v2(CUstream s, int *status, unsigned long long *id, CUgraph *g,
                                           const void **deps, size_t *ndeps) { mock_called("cuStreamGetCaptureInfo_v2");
    *status = stream_capturing(s);
    if (id) *id = 1;
    if (g) *g = NULL;
    if (deps) *deps = NULL;
    if (ndeps) *ndeps = 0;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuStreamGetCaptureInfo_v3(CUstream s, int *status, unsigned long long *id, CUgraph *g,
                                           const void **deps, const void **edges, size_t *ndeps) { mock_called("cuStreamGetCaptureInfo_v3");
    if (edges) *edges = NULL;
    return cuStreamGetCaptureInfo_v2(s, status, id, g, deps, ndeps);
}
MOCKAPI CUresult cuStreamBeginCapture_v2(CUstream s, int mode) { mock_called("cuStreamBeginCapture_v2");
    LOG("cuStreamBeginCapture\tmode=%d", mode);
    if (s && (uintptr_t)s > 2) {
        struct graph *g = (struct graph *)obj(MAGIC_GRAPH, sizeof(struct graph));
        g->open = 1;
        ((struct stream *)s)->capturing = 1;
        ((struct stream *)s)->cap = g;
    }
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuStreamEndCapture(CUstream s, CUgraph *g) { mock_called("cuStreamEndCapture");
    LOG("cuStreamEndCapture");
    struct graph *cap = (s && (uintptr_t)s > 2) ? ((struct stream *)s)->cap : NULL;
    if (!cap) { *g = obj(MAGIC_GRAPH, sizeof(struct graph)); return CUDA_SUCCESS; }
    int streams = 0;
    EnterCriticalSection(&g_lock);
    for (struct stream *st = g_streams; st; st = st->all)
        if (st->cap == cap) { st->capturing = 0; st->cap = NULL; streams++; }
    LeaveCriticalSection(&g_lock);
    cap->open = 0;
    LOG("capture_ended\tnodes=%d\tstreams=%d", cap->count, streams);
    *g = cap;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuThreadExchangeStreamCaptureMode(int *mode) { mock_called("cuThreadExchangeStreamCaptureMode"); (void)mode; return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamSetAttribute(CUstream s, int a, const void *v) { mock_called("cuStreamSetAttribute"); (void)s; (void)v; LOG("cuStreamSetAttribute\t%d", a); return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamGetAttribute(CUstream s, int a, void *v) { mock_called("cuStreamGetAttribute"); (void)s; (void)a; memset(v, 0, 16); return CUDA_SUCCESS; }
MOCKAPI CUresult cuStreamAttachMemAsync(CUstream s, CUdeviceptr p, size_t n, unsigned f) { mock_called("cuStreamAttachMemAsync"); (void)s; (void)p; (void)n; (void)f; return CUDA_SUCCESS; }

MOCKAPI CUresult cuEventCreate(CUevent *e, unsigned f) { mock_called("cuEventCreate");
    struct event *ev = (struct event *)obj(MAGIC_EVENT, sizeof(struct event));
    ev->flags = f;
    *e = ev;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuEventDestroy_v2(CUevent e) { mock_called("cuEventDestroy_v2"); (void)e; return CUDA_SUCCESS; }
MOCKAPI CUresult cuEventRecord(CUevent e, CUstream s) { mock_called("cuEventRecord");
    if (e) ((struct event *)e)->cap = stream_graph(s);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuEventRecordWithFlags(CUevent e, CUstream s, unsigned f) { mock_called("cuEventRecordWithFlags"); (void)f;
    if (e) ((struct event *)e)->cap = stream_graph(s);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuEventSynchronize(CUevent e) { mock_called("cuEventSynchronize"); (void)e; return CUDA_SUCCESS; }
MOCKAPI CUresult cuEventQuery(CUevent e) { mock_called("cuEventQuery"); (void)e; return CUDA_SUCCESS; }
MOCKAPI CUresult cuEventElapsedTime(float *ms, CUevent a, CUevent b) { mock_called("cuEventElapsedTime"); (void)a; (void)b; *ms = 0.001f; return CUDA_SUCCESS; }
MOCKAPI CUresult cuEventElapsedTime_v2(float *ms, CUevent a, CUevent b) { mock_called("cuEventElapsedTime_v2"); return cuEventElapsedTime(ms, a, b); }

MOCKAPI CUresult cuGraphCreate(CUgraph *g, unsigned f) { mock_called("cuGraphCreate"); (void)f; *g = obj(MAGIC_GRAPH, sizeof(struct graph)); return CUDA_SUCCESS; }
MOCKAPI CUresult cuGraphDestroy(CUgraph g) { mock_called("cuGraphDestroy"); (void)g; return CUDA_SUCCESS; }
MOCKAPI CUresult cuGraphInstantiateWithFlags(CUgraphExec *e, CUgraph g, unsigned long long f) { mock_called("cuGraphInstantiateWithFlags");
    (void)f;
    struct graph *x = (struct graph *)obj(MAGIC_GRAPH, sizeof(struct graph));
    x->exec = 1;
    x->src = (struct graph *)g;
    LOG("cuGraphInstantiate\tnodes=%d", g ? ((struct graph *)g)->count : 0);
    *e = x;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuGraphInstantiate_v2(CUgraphExec *e, CUgraph g, void **err, char *log, size_t n) { mock_called("cuGraphInstantiate_v2");
    (void)err; if (log && n) log[0] = 0;
    return cuGraphInstantiateWithFlags(e, g, 0);
}
MOCKAPI CUresult cuGraphInstantiateWithParams(CUgraphExec *e, CUgraph g, void *params) { mock_called("cuGraphInstantiateWithParams"); (void)params; return cuGraphInstantiateWithFlags(e, g, 0); }
MOCKAPI CUresult cuGraphLaunch(CUgraphExec e, CUstream s) { mock_called("cuGraphLaunch"); (void)s;
    struct graph *x = (struct graph *)e;
    LOG("cuGraphLaunch\tnodes=%d", x && x->src ? x->src->count : 0);
    if (g_exec && x && x->src) graph_replay(x->src);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuGraphUpload(CUgraphExec e, CUstream s) { mock_called("cuGraphUpload"); (void)e; (void)s; return CUDA_SUCCESS; }
MOCKAPI CUresult cuGraphExecDestroy(CUgraphExec e) { mock_called("cuGraphExecDestroy"); (void)e; return CUDA_SUCCESS; }
MOCKAPI CUresult cuGraphGetNodes(CUgraph g, void **nodes, size_t *n) { mock_called("cuGraphGetNodes"); (void)g; (void)nodes; *n = 0; return CUDA_SUCCESS; }
MOCKAPI CUresult cuGraphExecUpdate_v2(CUgraphExec e, CUgraph g, void *info) { mock_called("cuGraphExecUpdate_v2"); (void)e; (void)g; if (info) memset(info, 0, 24); return CUDA_SUCCESS; }

/* ---------------------------------------------------------------------------------------------
 * modules, libraries, functions, launches
 */
MOCKAPI CUresult cuModuleLoadData(struct module **m, const void *image) { mock_called("cuModuleLoadData");
    if (!image) return CUDA_ERROR_INVALID_VALUE;
    *m = module_new("cuModuleLoadData", image);
    return g_exec ? exec_module_load(*m) : CUDA_SUCCESS;
}
MOCKAPI CUresult cuModuleLoadDataEx(struct module **m, const void *image, unsigned n, int *opts, void **vals) { mock_called("cuModuleLoadDataEx");
    for (unsigned i = 0; i < n; i++) LOG("jit_option\t%d", opts[i]);
    (void)vals;
    if (!image) return CUDA_ERROR_INVALID_VALUE;
    *m = module_new("cuModuleLoadDataEx", image);
    return g_exec ? exec_module_load(*m) : CUDA_SUCCESS;
}
MOCKAPI CUresult cuModuleLoadFatBinary(struct module **m, const void *image) { mock_called("cuModuleLoadFatBinary");
    if (!image) return CUDA_ERROR_INVALID_VALUE;
    *m = module_new("cuModuleLoadFatBinary", image);
    return g_exec ? exec_module_load(*m) : CUDA_SUCCESS;
}
MOCKAPI CUresult cuModuleLoad(struct module **m, const char *path) { mock_called("cuModuleLoad");
    LOG("cuModuleLoad\t%s", path);
    FILE *f = fopen(path, "rb");
    if (!f) return CUDA_ERROR_FILE_NOT_FOUND;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)calloc(1, (size_t)n + 1);
    fread(buf, 1, (size_t)n, f);
    fclose(f);
    *m = module_new("cuModuleLoad", buf);
    return g_exec ? exec_module_load(*m) : CUDA_SUCCESS;
}
MOCKAPI CUresult cuModuleUnload(struct module *m) { mock_called("cuModuleUnload"); (void)m; return CUDA_SUCCESS; }
MOCKAPI CUresult cuModuleGetFunction(struct func **f, struct module *m, const char *name) { mock_called("cuModuleGetFunction");
    if (!m || m->magic != MAGIC_MOD) return CUDA_ERROR_INVALID_HANDLE;
    *f = module_func(m, name);
    LOG("cuModuleGetFunction\tmod=%d\t%s", m->id, name);
    return g_exec ? exec_resolve(*f) : CUDA_SUCCESS;
}
MOCKAPI CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, struct module *m, const char *name) { mock_called("cuModuleGetGlobal_v2");
    if (!m || m->magic != MAGIC_MOD) return CUDA_ERROR_INVALID_HANDLE;
    size_t xsize = 0;
    void *xg = g_exec ? exec_global(m, name, &xsize) : NULL;
    if (xg) {
        if (dptr) *dptr = (CUdeviceptr)(uintptr_t)xg;
        if (bytes) *bytes = xsize;
        LOG("cuModuleGetGlobal\tmod=%d\t%s\tsize=%zu\tbuilt", m->id, name, xsize);
        return CUDA_SUCCESS;
    }
    if (g_exec && m->x && !m->lazy) {
        LOG("cuModuleGetGlobal\tmod=%d\t%s\tnot_found", m->id, name);
        return CUDA_ERROR_NOT_FOUND;
    }
    struct global *g = module_global(m, name);
    if (!g) {
        LOG("cuModuleGetGlobal\tmod=%d\t%s\tnot_found", m->id, name);
        return CUDA_ERROR_NOT_FOUND;
    }
    if (dptr) *dptr = (CUdeviceptr)(uintptr_t)g->mem;
    if (bytes) *bytes = g->size;
    LOG("cuModuleGetGlobal\tmod=%d\t%s\tsize=%zu\t%s", m->id, name, g->size,
        g->from_image ? "from_image" : "stand_in");
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuModuleGetLoadingMode(int *mode) { mock_called("cuModuleGetLoadingMode"); *mode = 2; return CUDA_SUCCESS; }

MOCKAPI CUresult cuLibraryLoadData(struct library **lib, const void *code, int *jo, void **jv, unsigned nj,
                                   int *lo, void **lv, unsigned nl) { mock_called("cuLibraryLoadData");
    (void)jo; (void)jv; (void)nj; (void)lo; (void)lv; (void)nl;
    if (!code) return CUDA_ERROR_INVALID_VALUE;
    struct library *l = (struct library *)obj(MAGIC_LIB, sizeof(struct library));
    l->mod = module_new("cuLibraryLoadData", code);
    *lib = l;
    return g_exec ? exec_module_load(l->mod) : CUDA_SUCCESS;
}
MOCKAPI CUresult cuLibraryUnload(struct library *l) { mock_called("cuLibraryUnload"); (void)l; return CUDA_SUCCESS; }
MOCKAPI CUresult cuLibraryGetModule(struct module **m, struct library *l) { mock_called("cuLibraryGetModule"); *m = l->mod; return CUDA_SUCCESS; }
MOCKAPI CUresult cuLibraryGetKernel(struct func **k, struct library *l, const char *name) { mock_called("cuLibraryGetKernel");
    *k = module_func(l->mod, name);
    LOG("cuLibraryGetKernel\tmod=%d\t%s", l->mod->id, name);
    return g_exec ? exec_resolve(*k) : CUDA_SUCCESS;
}
MOCKAPI CUresult cuLibraryGetGlobal(CUdeviceptr *dptr, size_t *bytes, struct library *l, const char *name) { mock_called("cuLibraryGetGlobal");
    return cuModuleGetGlobal_v2(dptr, bytes, l->mod, name);
}
MOCKAPI CUresult cuKernelGetFunction(struct func **f, struct func *k) { mock_called("cuKernelGetFunction"); *f = k; return CUDA_SUCCESS; }
MOCKAPI CUresult cuKernelGetName(const char **name, struct func *k) { mock_called("cuKernelGetName"); *name = k->name; return CUDA_SUCCESS; }
MOCKAPI CUresult cuFuncGetName(const char **name, struct func *f) { mock_called("cuFuncGetName"); *name = f->name; return CUDA_SUCCESS; }
MOCKAPI CUresult cuFuncGetModule(struct module **m, struct func *f) { mock_called("cuFuncGetModule"); *m = f->mod; return CUDA_SUCCESS; }
MOCKAPI CUresult cuFuncIsLoaded(int *state, struct func *f) { mock_called("cuFuncIsLoaded"); (void)f; *state = 1; return CUDA_SUCCESS; }
MOCKAPI CUresult cuFuncLoad(struct func *f) { mock_called("cuFuncLoad"); (void)f; return CUDA_SUCCESS; }

static int func_attribute(struct func *f, int a) {
    switch (a) {
    case 0: return 1024;               /* MAX_THREADS_PER_BLOCK */
    case 1: return 0;                  /* SHARED_SIZE_BYTES */
    case 2: return 0;                  /* CONST_SIZE_BYTES */
    case 3: return 0;                  /* LOCAL_SIZE_BYTES */
    case 4: return 32;                 /* NUM_REGS */
    case 5: case 6: return g_cc;       /* PTX/BINARY_VERSION */
    case 8: return f ? f->max_dyn_smem : 0;
    case 9: return f ? f->carveout : -1;
    default: return 0;
    }
}
MOCKAPI CUresult cuFuncGetAttribute(int *v, int a, struct func *f) { mock_called("cuFuncGetAttribute"); *v = func_attribute(f, a); return CUDA_SUCCESS; }
MOCKAPI CUresult cuFuncSetAttribute(struct func *f, int a, int v) { mock_called("cuFuncSetAttribute");
    if (g_exec && a == 8 && f && f->static_shared + (size_t)v > g_shared_limit && !f->gs_variant) {
        /* what HIP answers on a GPU whose blocks have 64 KiB (ZLUDA patch 0004 accepts it with a variant) */
        LOG("exec\tmax_dynamic_shared_refused\t%s\t%d", f->name, v);
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (a == 8) f->max_dyn_smem = v;
    if (a == 9) f->carveout = v;
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuKernelGetAttribute(int *v, int a, struct func *k, CUdevice d) { mock_called("cuKernelGetAttribute"); (void)d; *v = func_attribute(k, a); return CUDA_SUCCESS; }
MOCKAPI CUresult cuKernelSetAttribute(int a, int v, struct func *k, CUdevice d) { mock_called("cuKernelSetAttribute"); (void)d; return cuFuncSetAttribute(k, a, v); }
MOCKAPI CUresult cuFuncSetCacheConfig(struct func *f, int c) { mock_called("cuFuncSetCacheConfig"); (void)f; (void)c; return CUDA_SUCCESS; }
MOCKAPI CUresult cuKernelSetCacheConfig(struct func *k, int c, CUdevice d) { mock_called("cuKernelSetCacheConfig"); (void)k; (void)c; (void)d; return CUDA_SUCCESS; }
MOCKAPI CUresult cuFuncSetSharedMemConfig(struct func *f, int c) { mock_called("cuFuncSetSharedMemConfig"); (void)f; (void)c; return CUDA_SUCCESS; }

/* How the arguments arrived: a kernelParams array (marshalled by parameter index) or an `extra`
 * buffer (copied raw into the parameter block, so it depends on the module's byte layout). */
static const char *args_kind(void **params, void **extra, char *buf, size_t n) {
    if (extra) {
        size_t size = 0;
        for (int k = 0; k < 16 && extra[k] != (void *)0; k += 2)
            if (extra[k] == (void *)2 && extra[k + 1]) size = *(size_t *)extra[k + 1];
        snprintf(buf, n, "args=extra:%zu", size);
    } else {
        snprintf(buf, n, "args=%s", params ? "params" : "none");
    }
    return buf;
}

static CUresult launch(const char *api, struct func *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                       unsigned by, unsigned bz, unsigned smem, const char *args, CUstream s, void **params,
                       void **extra) {
    if (!f || f->magic != MAGIC_FUNC) {
        LOG("%s\tINVALID_HANDLE", api);
        return CUDA_ERROR_INVALID_HANDLE;
    }
    LONG n = InterlockedIncrement(&g_launches);
    InterlockedIncrement((volatile LONG *)&f->launches);
    if (n <= g_launch_log_limit)
        LOG("launch\t%s\tmod=%d\t%s\tgrid=%u,%u,%u\tblock=%u,%u,%u\tsmem=%u\t%s", api, f->mod ? f->mod->id : -1,
            f->name, gx, gy, gz, bx, by, bz, smem, args);
    if (g_exec) {
        unsigned grid[3] = {gx, gy, gz}, block[3] = {bx, by, bz};
        return exec_launch(f, grid, block, smem, s, params, extra);
    }
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuLaunchKernel(struct func *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                                unsigned bz, unsigned smem, CUstream s, void **params, void **extra) { mock_called("cuLaunchKernel");
    char a[64];
    return launch("cuLaunchKernel", f, gx, gy, gz, bx, by, bz, smem, args_kind(params, extra, a, sizeof a), s, params, extra);
}
MOCKAPI CUresult cuLaunchCooperativeKernel(struct func *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                                           unsigned by, unsigned bz, unsigned smem, CUstream s, void **params) { mock_called("cuLaunchCooperativeKernel");
    char a[64];
    return launch("cuLaunchCooperativeKernel", f, gx, gy, gz, bx, by, bz, smem,
                  args_kind(params, NULL, a, sizeof a), s, params, NULL);
}
struct launch_config { unsigned gx, gy, gz, bx, by, bz, smem; CUstream s; void *attrs; unsigned nattrs; };
MOCKAPI CUresult cuLaunchKernelEx(const struct launch_config *c, struct func *f, void **params, void **extra) { mock_called("cuLaunchKernelEx");
    char a[64];
    return launch("cuLaunchKernelEx", f, c->gx, c->gy, c->gz, c->bx, c->by, c->bz, c->smem,
                  args_kind(params, extra, a, sizeof a), c->s, params, extra);
}

MOCKAPI CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *n, struct func *f, int bs, size_t smem) { mock_called("cuOccupancyMaxActiveBlocksPerMultiprocessor");
    (void)f; (void)smem;
    int v = bs > 0 ? 1536 / bs : 1;
    *n = v < 1 ? 1 : (v > 16 ? 16 : v);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *n, struct func *f, int bs, size_t smem, unsigned fl) { mock_called("cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
    (void)fl; return cuOccupancyMaxActiveBlocksPerMultiprocessor(n, f, bs, smem);
}
MOCKAPI CUresult cuOccupancyMaxPotentialBlockSize(int *grid, int *block, struct func *f, void *b2d, size_t smem, int limit) { mock_called("cuOccupancyMaxPotentialBlockSize");
    (void)f; (void)b2d; (void)smem;
    *block = (limit > 0 && limit < 1024) ? limit : 1024;
    *grid = 68 * (1536 / *block > 0 ? 1536 / *block : 1);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(int *grid, int *block, struct func *f, void *b2d, size_t smem,
                                                           int limit, unsigned fl) { mock_called("cuOccupancyMaxPotentialBlockSizeWithFlags");
    (void)fl; return cuOccupancyMaxPotentialBlockSize(grid, block, f, b2d, smem, limit);
}
MOCKAPI CUresult cuOccupancyAvailableDynamicSMemPerBlock(size_t *s, struct func *f, int nb, int bs) { mock_called("cuOccupancyAvailableDynamicSMemPerBlock");
    (void)f; (void)nb; (void)bs; *s = 101376; return CUDA_SUCCESS;
}

/* ---------------------------------------------------------------------------------------------
 * run-time linker (cuLink*): inputs are dumped; the "linked image" is a mock container the mock's
 * own module loader recognises.
 */
static const char *JIT_INPUT[] = {"cubin", "ptx", "fatbinary", "object", "library", "nvvm"};

MOCKAPI CUresult cuLinkCreate_v2(unsigned n, int *opts, void **vals, struct link_state **st) { mock_called("cuLinkCreate_v2");
    struct link_state *l = (struct link_state *)obj(MAGIC_LINK, sizeof(struct link_state));
    l->id = (int)InterlockedIncrement(&g_ids);
    for (unsigned i = 0; i < n; i++) LOG("cuLinkCreate\tlink=%d\tjit_option=%d", l->id, opts[i]);
    (void)vals;
    *st = l;
    LOG("cuLinkCreate\tlink=%d", l->id);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuLinkAddData_v2(struct link_state *l, int type, void *data, size_t size, const char *name,
                                  unsigned n, int *opts, void **vals) { mock_called("cuLinkAddData_v2");
    (void)n; (void)opts; (void)vals;
    struct link_input *in = (struct link_input *)calloc(1, sizeof *in);
    in->type = type; in->size = size;
    snprintf(in->name, sizeof in->name, "%s", name ? name : "");
    char tag[64];
    snprintf(tag, sizeof tag, "link%d_%s", l->id, (type >= 0 && type < 6) ? JIT_INPUT[type] : "unknown");
    dump_bytes(tag, (int)InterlockedIncrement(&g_ids), data, size, in->dump);
    in->next = l->inputs; l->inputs = in;
    LOG("cuLinkAddData\tlink=%d\ttype=%s\tsize=%zu\tname=%s\tdump=%s", l->id,
        (type >= 0 && type < 6) ? JIT_INPUT[type] : "unknown", size, in->name, in->dump);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuLinkAddFile_v2(struct link_state *l, int type, const char *path, unsigned n, int *opts, void **vals) { mock_called("cuLinkAddFile_v2");
    LOG("cuLinkAddFile\tlink=%d\ttype=%d\t%s", l->id, type, path);
    FILE *f = fopen(path, "rb");
    if (!f) return CUDA_ERROR_FILE_NOT_FOUND;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz);
    fread(buf, 1, (size_t)sz, f);
    fclose(f);
    CUresult r = cuLinkAddData_v2(l, type, buf, (size_t)sz, path, n, opts, vals);
    free(buf);
    return r;
}
MOCKAPI CUresult cuLinkComplete(struct link_state *l, void **out, size_t *size) { mock_called("cuLinkComplete");
    int count = 0;
    for (struct link_input *in = l->inputs; in; in = in->next) count++;
    char *img = (char *)calloc(1, 64);
    snprintf(img, 64, "MOCKCUDA-LINKED-IMAGE link=%d inputs=%d", l->id, count);
    l->output = img; l->output_size = strlen(img) + 1;
    *out = img;
    if (size) *size = l->output_size;
    LOG("cuLinkComplete\tlink=%d\tinputs=%d", l->id, count);
    return CUDA_SUCCESS;
}
MOCKAPI CUresult cuLinkDestroy(struct link_state *l) { mock_called("cuLinkDestroy"); (void)l; return CUDA_SUCCESS; }

/* ---------------------------------------------------------------------------------------------
 * dark API (cuGetExportTable). Table layouts and semantics follow ZLUDA's dark_api crate.
 */
typedef CUresult (*fnptr)(void);

static CUresult MOCKCALL da_get_module_from_cubin(struct module **m, const void *wrapper) {
    if (!m || !wrapper) return CUDA_ERROR_INVALID_VALUE;
    *m = module_new("darkapi_get_module_from_cubin", wrapper);
    return CUDA_SUCCESS;
}
static CUresult MOCKCALL da_cudart_fn2(struct ctx **pctx, CUdevice d) {
    (void)d;
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    *pctx = &g_primary;
    return CUDA_SUCCESS;
}
static CUresult MOCKCALL da_primary_ctx_retain_with_flags(CUdevice d, unsigned flags) {
    struct ctx *c;
    cuDevicePrimaryCtxRetain(&c, d);
    g_primary.flags = flags;
    return CUDA_SUCCESS;
}
static CUresult MOCKCALL da_get_module_from_cubin_ext1(struct module **m, const void *wrapper, void *a3, void *a4, unsigned a5) {
    if (a3 || a4 || a5) LOG("darkapi\tget_module_from_cubin_ext1\textra_args=%p,%p,%u", a3, a4, a5);
    if (!m || !wrapper) return CUDA_ERROR_INVALID_VALUE;
    *m = module_new("darkapi_get_module_from_cubin_ext1", wrapper);
    return CUDA_SUCCESS;
}
static void MOCKCALL da_cudart_fn7(size_t a) { (void)a; }
static CUresult MOCKCALL da_get_module_from_cubin_ext2(const void *fatbin, struct module **m, void *a3, void *a4, unsigned a5) {
    if (a3 || a4 || a5) LOG("darkapi\tget_module_from_cubin_ext2\textra_args=%p,%p,%u", a3, a4, a5);
    if (!m || !fatbin) return CUDA_ERROR_INVALID_VALUE;
    *m = module_new("darkapi_get_module_from_cubin_ext2", fatbin);
    return CUDA_SUCCESS;
}
static CUresult MOCKCALL da_load_compilers(void) { LOG("darkapi\tload_compilers"); return CUDA_SUCCESS; }

static unsigned g_unknown_buffer1[1024], g_unknown_buffer2[14];
static void MOCKCALL da_get_unknown_buffer1(void **p, size_t *n) { *p = g_unknown_buffer1; *n = 1024; }
static void MOCKCALL da_get_unknown_buffer2(void **p, size_t *n) { *p = g_unknown_buffer2; *n = 14; }

static struct ctx *ctx_or_current(struct ctx *c) { return c ? c : (cur_ctx() ? cur_ctx() : &g_primary); }

static CUresult MOCKCALL da_cls_put(struct ctx *c, void *key, void *value, void *dtor) {
    c = ctx_or_current(c);
    EnterCriticalSection(&g_lock);
    struct cls_entry *e = c->cls;
    while (e && e->key != key) e = e->next;
    if (!e) { e = (struct cls_entry *)calloc(1, sizeof *e); e->key = key; e->next = c->cls; c->cls = e; }
    e->value = value; e->dtor = dtor;
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}
static CUresult MOCKCALL da_cls_delete(struct ctx *c, void *key) {
    c = ctx_or_current(c);
    EnterCriticalSection(&g_lock);
    for (struct cls_entry **pp = &c->cls; *pp; pp = &(*pp)->next)
        if ((*pp)->key == key) { struct cls_entry *e = *pp; *pp = e->next; free(e); break; }
    LeaveCriticalSection(&g_lock);
    return CUDA_SUCCESS;
}
static CUresult MOCKCALL da_cls_get(void **value, struct ctx *c, void *key) {
    c = ctx_or_current(c);
    CUresult r = CUDA_ERROR_INVALID_HANDLE;
    EnterCriticalSection(&g_lock);
    for (struct cls_entry *e = c->cls; e; e = e->next)
        if (e->key == key) { *value = e->value; r = CUDA_SUCCESS; break; }
    LeaveCriticalSection(&g_lock);
    return r;
}
static CUresult MOCKCALL da_ctx_create_bypass(struct ctx **pc, unsigned flags, CUdevice d) {
    if (!pc) return CUDA_ERROR_INVALID_VALUE;
    return cuCtxCreate_v2(pc, flags, d);
}
struct alloc_record { size_t x, y; };
static CUresult MOCKCALL da_heap_alloc(void **rec, size_t a2, size_t a3) {
    struct alloc_record *r = (struct alloc_record *)malloc(sizeof *r);
    r->x = a2; r->y = a3;
    *rec = r;
    return CUDA_SUCCESS;
}
static CUresult MOCKCALL da_heap_free(void *rec, size_t *a2) {
    struct alloc_record *r = (struct alloc_record *)rec;
    if (a2) *a2 = r->y;
    free(r);
    return CUDA_SUCCESS;
}
static CUresult MOCKCALL da_device_get_attribute_ext(CUdevice d, unsigned a, int u, size_t *res) {
    (void)d; (void)res;
    LOG("darkapi\tdevice_get_attribute_ext\t%u\t%d", a, u);
    return CUDA_ERROR_NOT_SUPPORTED;
}
static CUresult MOCKCALL da_device_get_something(unsigned char *res, CUdevice d) {
    (void)res; (void)d;
    LOG("darkapi\tdevice_get_something");
    return CUDA_ERROR_NOT_SUPPORTED;
}
static CUresult MOCKCALL da_context_check(struct ctx *c, unsigned *r1, const void **r2) { (void)c; (void)r2; *r1 = 0; return CUDA_SUCCESS; }
static unsigned MOCKCALL da_check_fn3(void) { return 0; }
static CUresult MOCKCALL da_hybrid_get_proc(const char *name, const void **fn, size_t *token) {
    (void)fn; (void)token;
    LOG("darkapi\thybrid_runtime_load_get_proc_address\t%s", name ? name : "(null)");
    return CUDA_ERROR_FILE_NOT_FOUND;
}
static CUresult MOCKCALL da_hybrid_free(size_t token) { (void)token; return CUDA_SUCCESS; }
static CUresult MOCKCALL da_integrity_check(unsigned version, unsigned long long unix_seconds, unsigned long long *result);

/* Not in ZLUDA: requested by NVAudioEffects.dll (AFX SDK 1.6.1.2), which creates its CUDA context only
 * through slot 1 of this table; its own error message names the slot "c4gEtbl_CreateContext". The
 * caller passes (CUcontext *out, params, CUdevice) where params is 32 bytes: u64 size (0x20), u32 at +8
 * (1 in every call site in that DLL), zeros after. It then pops the context if the call made it
 * current, i.e. it expects cuCtxCreate semantics. Implemented here as plain context creation. */
static CUresult MOCKCALL da_c4g_create_context(struct ctx **pctx, const unsigned char *params, CUdevice d) {
    unsigned long long size = 0;
    unsigned w[6] = {0};
    if (params) { memcpy(&size, params, 8); memcpy(w, params + 8, size >= 32 ? 24 : 0); }
    LOG("darkapi	c4g_create_context	dev=%d	size=%llu	words=%08x,%08x,%08x,%08x,%08x,%08x", d, size, w[0], w[1],
        w[2], w[3], w[4], w[5]);
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    return cuCtxCreate_v2(pctx, 0, d);
}

static const void *T_CUDART[13], *T_TOOLS_TLS[4], *T_TOOLS_HOOKS[7], *T_CLS[4], *T_CTX_BYPASS[2],
    *T_HEAP[3], *T_DEV_EXT[26], *T_INTEGRITY[3], *T_CTX_CHECKS[4], *T_HYBRID[3], *T_C4G[2];

static CUresult MOCKCALL da_integrity_check(unsigned version, unsigned long long unix_seconds, unsigned long long *result) {
    struct device_hash_info dev;
    memcpy(dev.guid, DEVICE_UUID.bytes, 16);
    dev.pci_domain = 0; dev.pci_bus = 1; dev.pci_device = 0;
    uint64_t out[2];
    integrity_check(version, unix_seconds, (uint32_t)g_driver_version, (uint32_t)GetCurrentProcessId(),
                    (uint32_t)GetCurrentThreadId(), (const void *)T_INTEGRITY, (const void *)T_CUDART,
                    T_INTEGRITY[1], 1, &dev, out);
    result[0] = out[0]; result[1] = out[1];
    LOG("darkapi\tintegrity_check\tversion=%u", version);
    return CUDA_SUCCESS;
}

static void init_tables(void) {
    T_CUDART[0] = (void *)(sizeof(void *) * 13);
    T_CUDART[1] = (void *)da_get_module_from_cubin;
    T_CUDART[2] = (void *)da_cudart_fn2;
    T_CUDART[4] = (void *)da_primary_ctx_retain_with_flags;
    T_CUDART[6] = (void *)da_get_module_from_cubin_ext1;
    T_CUDART[7] = (void *)da_cudart_fn7;
    T_CUDART[8] = (void *)da_get_module_from_cubin_ext2;
    T_CUDART[12] = (void *)da_load_compilers;
    T_TOOLS_TLS[0] = (void *)(sizeof(void *) * 4);
    T_TOOLS_HOOKS[0] = (void *)(sizeof(void *) * 7);
    T_TOOLS_HOOKS[2] = (void *)da_get_unknown_buffer1;
    T_TOOLS_HOOKS[6] = (void *)da_get_unknown_buffer2;
    T_CLS[0] = (void *)da_cls_put;
    T_CLS[1] = (void *)da_cls_delete;
    T_CLS[2] = (void *)da_cls_get;
    T_CTX_BYPASS[0] = (void *)(sizeof(void *) * 2);
    T_CTX_BYPASS[1] = (void *)da_ctx_create_bypass;
    T_HEAP[0] = (void *)(sizeof(void *) * 3);
    T_HEAP[1] = (void *)da_heap_alloc;
    T_HEAP[2] = (void *)da_heap_free;
    T_DEV_EXT[0] = (void *)(sizeof(void *) * 26);
    T_DEV_EXT[5] = (void *)da_device_get_attribute_ext;
    T_DEV_EXT[13] = (void *)da_device_get_something;
    T_INTEGRITY[0] = (void *)(sizeof(void *) * 3);
    T_INTEGRITY[1] = (void *)da_integrity_check;
    T_CTX_CHECKS[0] = (void *)(sizeof(void *) * 4);
    T_CTX_CHECKS[2] = (void *)da_context_check;
    T_CTX_CHECKS[3] = (void *)da_check_fn3;
    T_HYBRID[0] = (void *)(sizeof(void *) * 3);
    T_HYBRID[1] = (void *)da_hybrid_get_proc;
    T_HYBRID[2] = (void *)da_hybrid_free;
    T_C4G[0] = (void *)(sizeof(void *) * 2);
    T_C4G[1] = (void *)da_c4g_create_context;
}

static const struct { const char *name; unsigned char guid[16]; const void **table; } EXPORT_TABLES[] = {
    {"CUDART_INTERFACE", {0x6b, 0xd5, 0xfb, 0x6c, 0x5b, 0xf4, 0xe7, 0x4a, 0x89, 0x87, 0xd9, 0x39, 0x12, 0xfd, 0x9d, 0xf9}, T_CUDART},
    {"TOOLS_TLS", {0x42, 0xd8, 0x5a, 0x81, 0x23, 0xf6, 0xcb, 0x47, 0x82, 0x98, 0xf6, 0xe7, 0x8a, 0x3a, 0xec, 0xdc}, T_TOOLS_TLS},
    {"TOOLS_RUNTIME_CALLBACK_HOOKS", {0xa0, 0x94, 0x79, 0x8c, 0x2e, 0x74, 0x2e, 0x74, 0x93, 0xf2, 0x08, 0x00, 0x20, 0x0c, 0x0a, 0x66}, T_TOOLS_HOOKS},
    {"CONTEXT_LOCAL_STORAGE_INTERFACE_V0301", {0xc6, 0x93, 0x33, 0x6e, 0x11, 0x21, 0xdf, 0x11, 0xa8, 0xc3, 0x68, 0xf3, 0x55, 0xd8, 0x95, 0x93}, T_CLS},
    {"CTX_CREATE_BYPASS", {0x0c, 0xa5, 0x0b, 0x8c, 0x10, 0x04, 0x92, 0x9a, 0x89, 0xa7, 0xd0, 0xdf, 0x10, 0xe7, 0x72, 0x86}, T_CTX_BYPASS},
    {"HEAP_ACCESS", {0x19, 0x5b, 0xcb, 0xf4, 0xd6, 0x7d, 0x02, 0x4a, 0xac, 0xc5, 0x1d, 0x29, 0xce, 0xa6, 0x31, 0xae}, T_HEAP},
    {"DEVICE_EXTENDED_RT", {0xb1, 0x05, 0x41, 0xe1, 0xf7, 0xc7, 0xc7, 0x4a, 0x9f, 0x64, 0xf2, 0x23, 0xbe, 0x99, 0xf1, 0xe2}, T_DEV_EXT},
    {"INTEGRITY_CHECK", {0xd4, 0x08, 0x20, 0x55, 0xbd, 0xe6, 0x70, 0x4b, 0x8d, 0x34, 0xba, 0x12, 0x3c, 0x66, 0xe1, 0xf2}, T_INTEGRITY},
    {"CONTEXT_CHECKS", {0x26, 0x3e, 0x88, 0x60, 0x7c, 0xd2, 0x61, 0x43, 0x92, 0xf6, 0xbb, 0xd5, 0x00, 0x6d, 0xfa, 0x7e}, T_CTX_CHECKS},
    {"HYBRID_CUDART", {0xdd, 0x9e, 0x98, 0xa4, 0xf4, 0x10, 0x48, 0x44, 0x99, 0xb0, 0xe2, 0xae, 0xb7, 0xb4, 0x32, 0xb5}, T_HYBRID},
    {"C4G_CONTEXT (not in ZLUDA)", {0xd2, 0x68, 0x8b, 0xf2, 0x83, 0x71, 0xe2, 0x4f, 0x94, 0x69, 0x81, 0x77, 0xc8, 0xcc, 0xec, 0x27}, T_C4G},
};

static INIT_ONCE g_tables_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK tables_cb(PINIT_ONCE o, PVOID p, PVOID *c) { (void)o; (void)p; (void)c; init_tables(); return TRUE; }

MOCKAPI CUresult cuGetExportTable(const void **table, const CUuuid *id) { mock_called("cuGetExportTable");
    InitOnceExecuteOnce(&g_tables_once, tables_cb, NULL, NULL);
    for (size_t i = 0; i < sizeof EXPORT_TABLES / sizeof *EXPORT_TABLES; i++)
        if (!memcmp(EXPORT_TABLES[i].guid, id->bytes, 16)) {
            *table = EXPORT_TABLES[i].table;
            LOG("cuGetExportTable\t%s", EXPORT_TABLES[i].name);
            return CUDA_SUCCESS;
        }
    const unsigned char *b = id->bytes;
    LOG("cuGetExportTable\tUNKNOWN\t%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0], b[1],
        b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return CUDA_ERROR_INVALID_VALUE;
}

/* ---------------------------------------------------------------------------------------------
 * cuGetProcAddress
 */
struct mock_symbol { const char *name; void *fn; int implemented; };
struct mock_proc { const char *name; int flag; int min_version; const char *symbol; };

CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int version, cuuint64_t flags, int *status);
CUresult cuGetProcAddress(const char *symbol, void **pfn, int version, cuuint64_t flags);

#include "proc_table.h"

static const struct mock_symbol *find_symbol(const char *name) {
    size_t lo = 0, hi = sizeof MOCK_SYMBOLS / sizeof *MOCK_SYMBOLS;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        int c = strcmp(MOCK_SYMBOLS[mid].name, name);
        if (!c) return &MOCK_SYMBOLS[mid];
        if (c < 0) lo = mid + 1; else hi = mid;
    }
    return NULL;
}

MOCKAPI CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int version, cuuint64_t flags, int *status) { mock_called("cuGetProcAddress_v2");
    mock_init_once();
    int flag = (flags & 2) ? 2 : (flags & 1) ? 1 : 0;
    int seen = 0;
    const char *resolved = NULL;
    for (size_t i = 0; i < sizeof MOCK_PROCS / sizeof *MOCK_PROCS; i++) {
        if (MOCK_PROCS[i].flag != flag || strcmp(MOCK_PROCS[i].name, symbol)) continue;
        seen = 1;
        if (version >= MOCK_PROCS[i].min_version) { resolved = MOCK_PROCS[i].symbol; break; }
    }
    const struct mock_symbol *s = resolved ? find_symbol(resolved) : NULL;
    if (!s) {
        LOG("cuGetProcAddress\t%s\tversion=%d\tflags=%llu\t%s", symbol, version, flags,
            seen ? "VERSION_NOT_SUFFICIENT" : "NOT_FOUND");
        *pfn = NULL;
        if (status) *status = seen ? 2 : 1;
        return CUDA_ERROR_NOT_FOUND;
    }
    *pfn = s->fn;
    if (status) *status = 0;
    LOG("cuGetProcAddress\t%s\tversion=%d\tflags=%llu\t%s%s", symbol, version, flags, resolved,
        s->implemented ? "" : "\tstub");
    return CUDA_SUCCESS;
}

MOCKAPI CUresult cuGetProcAddress(const char *symbol, void **pfn, int version, cuuint64_t flags) { mock_called("cuGetProcAddress");
    return cuGetProcAddress_v2(symbol, pfn, version, flags, NULL);
}

BOOL WINAPI DllMain(HINSTANCE h, DWORD reason, LPVOID r) {
    (void)h; (void)r;
    if (reason == DLL_PROCESS_DETACH && g_log) {
        LOG("mockcuda\texit\tlaunches=%ld\tpeak_bytes=%zu", (long)g_launches, g_alloc_peak);
        fclose(g_log);
        g_log = NULL;
    }
    return TRUE;
}
