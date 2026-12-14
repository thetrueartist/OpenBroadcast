/* amdhip64_7.dll with no GPU: the part of AMD's HIP runtime that ZLUDA calls.
 *
 * The patched ZLUDA build itself (nvcuda.dll as it ships), its module loader, the translator it
 * starts and NVIDIA's unmodified runtime above it run under Wine against this DLL. Kernels are
 * not executed. What is checked is what HIP would say to each call:
 *
 *   - code objects: an AMD GPU ELF for the device, every kernel that is looked up present in it;
 *   - launches: the limits hipModuleLaunchKernel checks, and the block's shared memory (the
 *     kernel's own plus what the launch adds) against the 64 KiB a block has;
 *   - stream capture: the rules of hipamd 7.1 (src/hip_graph.cpp, hip_stream.cpp, hip_event.cpp,
 *     hip_memory.cpp), ported: what is recorded, what invalidates a capture, what ends it, and
 *     the recursion of Stream::EndCapture over the streams that joined, which does not end when
 *     those streams waited for each other in a cycle (the stack overflow seen on an RX 9070 XT).
 *
 * A "fatal" line in the log is something that crashes or hangs AMD's runtime; a "refused" line is
 * an error HIP returns. Neither is evidence about a GPU: this is a model of the runtime's rules,
 * written from its source.
 *
 * Environment: MOCKHIP_LOG (log file, appended to), MOCKHIP_DUMP (folder for the code objects ZLUDA built),
 * MOCKHIP_LDS (bytes of shared memory in a block, default 65536).
 */
#include <windows.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIPAPI __declspec(dllexport)
typedef int hipError_t;
enum {
    hipSuccess = 0, hipErrorInvalidValue = 1, hipErrorOutOfMemory = 2, hipErrorInvalidConfiguration = 9,
    hipErrorInvalidDeviceFunction = 98, hipErrorInvalidDevice = 101, hipErrorInvalidImage = 200,
    hipErrorInvalidHandle = 400, hipErrorIllegalState = 401, hipErrorNotFound = 500, hipErrorNotReady = 600,
    hipErrorLaunchFailure = 719, hipErrorNotSupported = 801, hipErrorStreamCaptureUnsupported = 900,
    hipErrorStreamCaptureInvalidated = 901, hipErrorStreamCaptureUnmatched = 903,
    hipErrorStreamCaptureUnjoined = 904, hipErrorStreamCaptureIsolation = 905,
    hipErrorStreamCaptureImplicit = 906, hipErrorCapturedEvent = 907, hipErrorStreamCaptureWrongThread = 908,
};
enum { CAP_NONE = 0, CAP_ACTIVE = 1, CAP_INVALIDATED = 2 };
enum { MODE_GLOBAL = 0, MODE_THREAD_LOCAL = 1, MODE_RELAXED = 2 };

/* ---- log ---------------------------------------------------------------------------------- */

static CRITICAL_SECTION g_lock;
static FILE *g_log;
static char g_dump[1024];
static unsigned long long g_seq;
static size_t g_lds = 65536;
static int g_ready;

static void init_once(void) {
    if (g_ready) return;
    g_ready = 1;
    InitializeCriticalSection(&g_lock);
    char path[1024];
    /* appended to: a program that runs its GPU work in several processes, one after another (the
     * application's worker), logs all of them; each starts with a `process` line */
    if (GetEnvironmentVariableA("MOCKHIP_LOG", path, sizeof path)) g_log = fopen(path, "a");
    if (g_log) { fprintf(g_log, "0\t%lu\tprocess\t%lu\n", GetCurrentThreadId(), GetCurrentProcessId()); fflush(g_log); }
    if (!GetEnvironmentVariableA("MOCKHIP_DUMP", g_dump, sizeof g_dump)) g_dump[0] = 0;
    if (GetEnvironmentVariableA("MOCKHIP_LDS", path, sizeof path)) g_lds = (size_t)strtoull(path, NULL, 0);
}

static void LOG(const char *fmt, ...) {
    init_once();
    if (!g_log) return;
    EnterCriticalSection(&g_lock);
    fprintf(g_log, "%llu\t%lu\t", ++g_seq, GetCurrentThreadId());
    va_list ap;
    va_start(ap, fmt);
    vfprintf(g_log, fmt, ap);
    va_end(ap);
    fputc('\n', g_log);
    fflush(g_log);
    LeaveCriticalSection(&g_lock);
}

/* the first call of each function, as mockcuda does */
#define CALLED(name) do { static LONG once_; if (!InterlockedExchange(&once_, 1)) LOG("called\t%s", name); } while (0)
static hipError_t refused(const char *fn, hipError_t e, const char *why) {
    LOG("refused\t%s\t%d\t%s", fn, e, why);
    return e;
}
static void fatal(const char *what, const char *detail) {
    LOG("fatal\t%s\t%s", what, detail);
    if (g_log) fflush(g_log);
    ExitProcess(87);
}

/* ---- objects ------------------------------------------------------------------------------ */

#define MAXDEP 64
struct node { int id; char kind; char desc[200]; struct node *deps[MAXDEP]; int ndeps, has_child;
              void *dst; const void *src; size_t n; unsigned value, width; struct node *next; };
struct graph { unsigned magic; struct node *head, *tail; int count; };
struct gexec { unsigned magic; struct graph *g; };
struct stream;
struct event { unsigned magic; struct stream *cap_stream; struct node *prev[MAXDEP]; int nprev; int recorded; };
struct stream { unsigned magic, flags; int priority; unsigned long long id;
                int status, mode, origin; struct stream *parent; struct stream *parallel[MAXDEP]; int nparallel;
                struct graph *graph; struct node *last[MAXDEP]; int nlast;
                struct event *cap_events[4096]; int ncap_events; unsigned long long cap_id; struct stream *all; };
struct module;
struct func { unsigned magic; struct module *mod; char name[4096]; unsigned lds, private_bytes, kernarg, vgprs; int max_dynamic; };
struct global { char name[512]; void *p; size_t size; struct global *next; };
struct module { unsigned magic; int id; unsigned char *image; size_t size; struct global *globals; };
#define M_STREAM 0x5354524d
#define M_EVENT 0x45564e54
#define M_GRAPH 0x47525048
#define M_GEXEC 0x47455845
#define M_FUNC 0x46554e43
#define M_MODULE 0x4d4f4455

static struct stream *g_streams;
static struct stream *g_all_capturing[256]; static int g_nall;       /* g_allCapturingStreams */
static struct stream *g_capture_streams[256]; static int g_ncap;     /* g_captureStreams (global mode) */
static __thread int tls_mode = MODE_GLOBAL;
static __thread struct stream *tls_caps[64];
static __thread int tls_ncaps;
static unsigned long long g_next_stream = 1, g_next_capture = 1;
static int g_next_node = 1, g_next_module = 1;

static void *obj(unsigned magic, size_t size) {
    unsigned *p = calloc(1, size);
    if (p) *p = magic;
    return p;
}
static struct stream *S(void *s) {
    return s && (uintptr_t)s > 2 && *(unsigned *)s == M_STREAM ? (struct stream *)s : NULL;
}
static void list_remove(struct stream **list, int *n, struct stream *s) {
    for (int i = 0; i < *n; i++)
        if (list[i] == s) { list[i] = list[--*n]; return; }
}
static int list_has(struct stream **list, int n, struct stream *s) {
    for (int i = 0; i < n; i++) if (list[i] == s) return 1;
    return 0;
}

/* ---- the capture rules (hip_internal.hpp) -------------------------------------------------- */

/* CHECK_STREAM_CAPTURING: a synchronous copy or fill while any capture is open, in any mode */
static int check_stream_capturing(const char *fn) {
    EnterCriticalSection(&g_lock);
    int n = g_nall;
    for (int i = 0; i < g_nall; i++) g_all_capturing[i]->status = CAP_INVALIDATED;
    LeaveCriticalSection(&g_lock);
    if (n) { refused(fn, hipErrorStreamCaptureImplicit, "a synchronous copy or fill while a capture is open: the capture is invalidated"); return 1; }
    return 0;
}
/* CHECK_STREAM_CAPTURE_SUPPORTED: allocation and the like, unless the thread's mode is relaxed */
static int check_capture_supported(const char *fn) {
    int bad = 0;
    if (tls_mode == MODE_RELAXED) return 0;
    for (int i = 0; i < tls_ncaps; i++) { tls_caps[i]->status = CAP_INVALIDATED; bad = 1; }
    if (!bad && tls_mode == MODE_GLOBAL) {
        EnterCriticalSection(&g_lock);
        for (int i = 0; i < g_ncap; i++) { g_capture_streams[i]->status = CAP_INVALIDATED; bad = 1; }
        LeaveCriticalSection(&g_lock);
    }
    if (bad) refused(fn, hipErrorStreamCaptureUnsupported, "not allowed while this thread's capture mode sees an open capture: the capture is invalidated");
    return bad;
}
/* Stream::StreamCaptureOngoing */
static int capture_ongoing(struct stream *s) {
    if (!s) return 0;
    if (s->status == CAP_NONE) {
        if (tls_mode == MODE_RELAXED) return 0;
        int bad = 0;
        EnterCriticalSection(&g_lock);
        for (int i = 0; i < g_ncap; i++) { g_capture_streams[i]->status = CAP_INVALIDATED; bad = 1; }
        LeaveCriticalSection(&g_lock);
        if (bad) return 1;
        for (int i = 0; i < tls_ncaps; i++) { tls_caps[i]->status = CAP_INVALIDATED; bad = 1; }
        return bad;
    }
    s->status = CAP_INVALIDATED;
    return 1;
}

static struct node *add_node(struct stream *s, char kind, const char *desc) {
    struct node *n = calloc(1, sizeof *n);
    n->id = g_next_node++;
    n->kind = kind;
    snprintf(n->desc, sizeof n->desc, "%s", desc);
    for (int i = 0; i < s->nlast && n->ndeps < MAXDEP; i++) { n->deps[n->ndeps++] = s->last[i]; s->last[i]->has_child = 1; }
    struct graph *g = s->graph;
    if (g->tail) g->tail->next = n; else g->head = n;
    g->tail = n;
    g->count++;
    s->last[0] = n;
    s->nlast = 1;
    return n;
}
/* STREAM_CAPTURE: 1 when the call was recorded or refused (result in *e), 0 when it runs now */
static int stream_capture(const char *fn, void *stream, char kind, const char *desc, hipError_t *e, struct node **out) {
    struct stream *s = S(stream);
    if (out) *out = NULL;
    if (!s) return 0;
    if (s->status == CAP_ACTIVE) {
        if (!s->graph) fatal("capture without a graph", fn);
        struct node *n = add_node(s, kind, desc);
        if (out) *out = n;
        *e = hipSuccess;
        return 1;
    }
    if (s->status == CAP_INVALIDATED) { *e = refused(fn, hipErrorStreamCaptureInvalidated, "the stream's capture was invalidated"); return 1; }
    return 0;
}

/* ---- device ------------------------------------------------------------------------------- */

struct hipDeviceArch { unsigned bits; };
struct hipDeviceProp {
    char name[256]; char uuid[16]; char luid[8]; unsigned luidDeviceNodeMask;
    size_t totalGlobalMem, sharedMemPerBlock; int regsPerBlock, warpSize; size_t memPitch;
    int maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3], clockRate; size_t totalConstMem;
    int major, minor; size_t textureAlignment, texturePitchAlignment;
    int deviceOverlap, multiProcessorCount, kernelExecTimeoutEnabled, integrated, canMapHostMemory, computeMode;
    int maxTexture1D, maxTexture1DMipmap, maxTexture1DLinear, maxTexture2D[2], maxTexture2DMipmap[2],
        maxTexture2DLinear[3], maxTexture2DGather[2], maxTexture3D[3], maxTexture3DAlt[3], maxTextureCubemap,
        maxTexture1DLayered[2], maxTexture2DLayered[3], maxTextureCubemapLayered[2], maxSurface1D,
        maxSurface2D[2], maxSurface3D[3], maxSurface1DLayered[2], maxSurface2DLayered[3], maxSurfaceCubemap,
        maxSurfaceCubemapLayered[2];
    size_t surfaceAlignment;
    int concurrentKernels, ECCEnabled, pciBusID, pciDeviceID, pciDomainID, tccDriver, asyncEngineCount,
        unifiedAddressing, memoryClockRate, memoryBusWidth, l2CacheSize, persistingL2CacheMaxSize,
        maxThreadsPerMultiProcessor, streamPrioritiesSupported, globalL1CacheSupported, localL1CacheSupported;
    size_t sharedMemPerMultiprocessor;
    int regsPerMultiprocessor, managedMemory, isMultiGpuBoard, multiGpuBoardGroupID, hostNativeAtomicSupported,
        singleToDoublePrecisionPerfRatio, pageableMemoryAccess, concurrentManagedAccess,
        computePreemptionSupported, canUseHostPointerForRegisteredMem, cooperativeLaunch,
        cooperativeMultiDeviceLaunch;
    size_t sharedMemPerBlockOptin;
    int pageableMemoryAccessUsesHostPageTables, directManagedMemAccessFromHost, maxBlocksPerMultiProcessor,
        accessPolicyMaxWindowSize;
    size_t reservedSharedMemPerBlock;
    int hostRegisterSupported, sparseHipArraySupported, hostRegisterReadOnlySupported,
        timelineSemaphoreInteropSupported, memoryPoolsSupported, gpuDirectRDMASupported;
    unsigned gpuDirectRDMAFlushWritesOptions; int gpuDirectRDMAWritesOrdering;
    unsigned memoryPoolSupportedHandleTypes;
    int deferredMappingHipArraySupported, ipcEventSupported, clusterLaunch, unifiedFunctionPointers;
    int reserved[63]; int hipReserved[32];
    char gcnArchName[256]; size_t maxSharedMemoryPerMultiProcessor; int clockInstructionRate;
    struct hipDeviceArch arch; unsigned *hdpMemFlushCntl, *hdpRegFlushCntl;
    int cooperativeMultiDeviceUnmatchedFunc, cooperativeMultiDeviceUnmatchedGridDim,
        cooperativeMultiDeviceUnmatchedBlockDim, cooperativeMultiDeviceUnmatchedSharedMem, isLargeBar, asicRevision;
};
#define TOTAL_MEM (16ull << 30)

HIPAPI hipError_t hipInit(unsigned flags) { CALLED("hipInit"); init_once(); return hipSuccess; }
HIPAPI hipError_t hipGetDeviceCount(int *n) { CALLED("hipGetDeviceCount"); init_once(); *n = 1; return hipSuccess; }
HIPAPI hipError_t hipDeviceGet(int *dev, int ordinal) { CALLED("hipDeviceGet"); if (ordinal) return hipErrorInvalidDevice; *dev = 0; return hipSuccess; }
HIPAPI hipError_t hipGetDevice(int *dev) { CALLED("hipGetDevice"); *dev = 0; return hipSuccess; }
HIPAPI hipError_t hipSetDevice(int dev) { CALLED("hipSetDevice"); return dev ? hipErrorInvalidDevice : hipSuccess; }
/* The device ROCclr describes to HIP on Windows (rocclr/device/pal/paldevice.cpp), for an RX 9070 XT.
 * The values that come from the driver are assumed: 64 compute units of 2 SIMDs, 1536 vector
 * registers and 16 waves a SIMD, waves of 32, 64 KiB of shared memory a block. */
#define WAVE 32
#define SIMDS_PER_CU 2
#define VGPRS_PER_SIMD 1536
#define WAVES_PER_SIMD 16
#define COMPUTE_UNITS 64
#define INT32_MAX_ 0x7fffffff
HIPAPI hipError_t hipGetDevicePropertiesR0600(struct hipDeviceProp *p, int dev) { CALLED("hipGetDevicePropertiesR0600");
    init_once();
    if (!p) return hipErrorInvalidValue;
    if (dev) return hipErrorInvalidDevice;
    memset(p, 0, sizeof *p);                        /* hip_device.cpp, Device::getDeviceProperties */
    strcpy(p->name, "AMD Radeon RX 9070 XT");
    strcpy(p->gcnArchName, "gfx1201");
    p->totalGlobalMem = TOTAL_MEM;
    p->sharedMemPerBlock = p->sharedMemPerMultiprocessor = p->maxSharedMemoryPerMultiProcessor = p->sharedMemPerBlockOptin = g_lds;
    p->regsPerBlock = p->regsPerMultiprocessor = VGPRS_PER_SIMD * SIMDS_PER_CU * WAVE;
    p->warpSize = WAVE;
    p->maxThreadsPerBlock = 1024;
    p->maxThreadsDim[0] = p->maxThreadsDim[1] = p->maxThreadsDim[2] = 1024;
    p->maxGridSize[0] = INT32_MAX_; p->maxGridSize[1] = p->maxGridSize[2] = 65535;
    p->clockRate = 2970000; p->memoryClockRate = 2500000; p->memoryBusWidth = 256;
    p->totalConstMem = INT32_MAX_; p->major = 12; p->minor = 0;
    p->multiProcessorCount = COMPUTE_UNITS; p->l2CacheSize = 4 << 20; p->persistingL2CacheMaxSize = 4 << 20;
    p->maxThreadsPerMultiProcessor = WAVE * SIMDS_PER_CU * WAVES_PER_SIMD;
    p->maxBlocksPerMultiProcessor = p->maxThreadsPerMultiProcessor / WAVE;
    p->clockInstructionRate = 1000000; p->hostNativeAtomicSupported = 1; p->concurrentKernels = 1;
    p->pciBusID = 3; p->canMapHostMemory = 1;
    p->maxTexture1DLinear = INT32_MAX_; p->maxTexture1DMipmap = INT32_MAX_;
    p->maxTexture1D = p->maxSurface1D = 16384;
    p->maxTexture2D[0] = p->maxSurface2D[0] = p->maxTexture2D[1] = p->maxSurface2D[1] = 16384;
    p->maxTexture3D[0] = p->maxSurface3D[0] = p->maxTexture3D[1] = p->maxSurface3D[1] = p->maxTexture3D[2] = p->maxSurface3D[2] = 2048;
    p->maxTexture1DLayered[0] = p->maxSurface1DLayered[0] = 16384; p->maxTexture1DLayered[1] = p->maxSurface1DLayered[1] = 2048;
    p->maxTexture2DLayered[0] = p->maxSurface2DLayered[0] = p->maxTexture2DLayered[1] = p->maxSurface2DLayered[1] = 16384;
    p->maxTexture2DLayered[2] = p->maxSurface2DLayered[2] = 2048;
    p->maxTexture2DLinear[0] = p->maxTexture2DLinear[1] = 16384; p->maxTexture2DLinear[2] = 16 * 16384;
    p->memPitch = INT32_MAX_; p->textureAlignment = p->surfaceAlignment = 256; p->texturePitchAlignment = 256;
    p->isLargeBar = 1; p->ipcEventSupported = 1; p->streamPrioritiesSupported = 1;
    p->asyncEngineCount = 2; p->deviceOverlap = 1; p->hostRegisterSupported = 1; p->memoryPoolsSupported = 1;
    p->globalL1CacheSupported = 1; p->localL1CacheSupported = 1;
    p->arch.bits = 0x1ffff;
    return hipSuccess;
}
HIPAPI hipError_t hipDeviceGetName(char *name, int len, int dev) { CALLED("hipDeviceGetName"); snprintf(name, len, "AMD Radeon RX 9070 XT"); return hipSuccess; }
HIPAPI hipError_t hipDeviceTotalMem(size_t *bytes, int dev) { CALLED("hipDeviceTotalMem"); *bytes = TOTAL_MEM; return hipSuccess; }
HIPAPI hipError_t hipDeviceGetUuid(char *uuid, int dev) { CALLED("hipDeviceGetUuid"); memset(uuid, 0x41, 16); return hipSuccess; }
HIPAPI hipError_t hipDeviceGetPCIBusId(char *id, int len, int dev) { CALLED("hipDeviceGetPCIBusId"); snprintf(id, len, "0000:03:00.0"); return hipSuccess; }
HIPAPI hipError_t hipDeviceGetLimit(size_t *v, int limit) { CALLED("hipDeviceGetLimit"); *v = 1 << 20; return hipSuccess; }
HIPAPI hipError_t hipDeviceSetLimit(int limit, size_t v) { CALLED("hipDeviceSetLimit"); return hipSuccess; }
HIPAPI hipError_t hipDeviceCanAccessPeer(int *can, int a, int b) { CALLED("hipDeviceCanAccessPeer"); *can = 0; return hipSuccess; }
HIPAPI hipError_t hipDeviceGetStreamPriorityRange(int *least, int *greatest) { CALLED("hipDeviceGetStreamPriorityRange"); if (least) *least = 1; if (greatest) *greatest = -1; return hipSuccess; }
HIPAPI hipError_t hipDeviceGetAttribute(int *pi, int attr, int dev) { CALLED("hipDeviceGetAttribute");
    struct hipDeviceProp p;
    if (!pi) return hipErrorInvalidValue;
    if (dev) return hipErrorInvalidDevice;
    hipGetDevicePropertiesR0600(&p, 0);
    long long v;
    switch (attr) {         /* hip_device_runtime.cpp; the numbers are hipDeviceAttribute_t in the header's order */
    case 0: v = p.ECCEnabled; break;
    case 1: v = p.accessPolicyMaxWindowSize; break;
    case 2: v = p.asyncEngineCount; break;
    case 3: v = p.canMapHostMemory; break;
    case 4: v = p.canUseHostPointerForRegisteredMem; break;
    case 5: v = p.clockRate; break;
    case 6: v = p.computeMode; break;
    case 7: v = p.computePreemptionSupported; break;
    case 8: v = p.concurrentKernels; break;
    case 9: v = p.concurrentManagedAccess; break;
    case 10: v = p.cooperativeLaunch; break;
    case 11: v = p.cooperativeMultiDeviceLaunch; break;
    case 12: v = p.asyncEngineCount > 0; break;
    case 13: v = p.directManagedMemAccessFromHost; break;
    case 14: v = p.globalL1CacheSupported; break;
    case 15: v = p.hostNativeAtomicSupported; break;
    case 16: v = p.integrated; break;
    case 17: v = p.isMultiGpuBoard; break;
    case 18: v = p.kernelExecTimeoutEnabled; break;
    case 19: v = p.l2CacheSize; break;
    case 20: v = p.localL1CacheSupported; break;
    case 22: v = p.luidDeviceNodeMask; break;
    case 23: v = p.major; break;
    case 24: v = p.managedMemory; break;
    case 25: v = p.maxBlocksPerMultiProcessor; break;
    case 26: case 27: case 28: v = p.maxThreadsDim[attr - 26]; break;
    case 29: case 30: case 31: v = p.maxGridSize[attr - 29]; break;
    case 32: v = p.maxSurface1D; break;
    case 39: v = p.maxTexture1D; break;
    case 41: v = p.maxTexture1DLinear; break;
    case 42: v = p.maxTexture1DMipmap; break;
    case 43: case 44: v = p.maxTexture2D[attr - 43]; break;
    case 49: case 50: case 51: v = p.maxTexture3D[attr - 49]; break;
    case 53: v = p.maxTextureCubemap; break;
    case 56: v = p.maxThreadsPerBlock; break;
    case 57: v = p.maxThreadsPerMultiProcessor; break;
    case 58: v = (long long)p.memPitch; break;
    case 59: v = p.memoryBusWidth; break;
    case 60: v = p.memoryClockRate; break;
    case 61: v = p.minor; break;
    case 62: v = p.multiGpuBoardGroupID; break;
    case 63: v = p.multiProcessorCount; break;
    case 65: v = p.pageableMemoryAccess; break;
    case 66: v = p.pageableMemoryAccessUsesHostPageTables; break;
    case 67: v = p.pciBusID; break;
    case 68: v = p.pciDeviceID; break;
    case 69: v = p.pciDomainID; break;
    case 70: v = p.persistingL2CacheMaxSize; break;
    case 71: v = p.regsPerBlock; break;
    case 72: v = p.regsPerMultiprocessor; break;
    case 73: v = (long long)p.reservedSharedMemPerBlock; break;
    case 74: v = (long long)p.sharedMemPerBlock; break;
    case 75: v = (long long)p.sharedMemPerBlockOptin; break;
    case 76: v = (long long)p.sharedMemPerMultiprocessor; break;
    case 78: v = p.streamPrioritiesSupported; break;
    case 79: v = (long long)p.surfaceAlignment; break;
    case 81: v = (long long)p.textureAlignment; break;
    case 82: v = (long long)p.texturePitchAlignment; break;
    case 83: v = (long long)p.totalConstMem; break;
    case 84: v = p.totalGlobalMem > INT32_MAX_ ? INT32_MAX_ : (long long)p.totalGlobalMem; break;
    case 85: v = 1; break;
    case 87: v = p.warpSize; break;
    case 88: v = p.memoryPoolsSupported; break;
    case 90: v = 1; break;
    case 91: v = p.memoryPoolSupportedHandleTypes; break;
    case 10000: v = p.clockInstructionRate; break;      /* the AMD-specific ones */
    case 10002: v = (long long)p.maxSharedMemoryPerMultiProcessor; break;
    case 10007: case 10008: case 10009: case 10010: v = 0; break;
    case 10011: v = p.isLargeBar; break;
    case 10012: v = p.asicRevision; break;
    case 10013: v = 0; break;
    case 10014: v = 1; break;
    case 10015: v = COMPUTE_UNITS; break;
    case 10016: v = 0; break;
    case 10017: v = 100000000; break;
    case 10018: v = 1; break;
    case 10019: v = 256; break;
    case 10020: v = 0x7550; break;
    default:
        LOG("refused\thipDeviceGetAttribute\t%d\tattribute %d has no value in HIP", hipErrorInvalidValue, attr);
        return hipErrorInvalidValue;
    }
    *pi = (int)v;
    static unsigned char seen[128];
    int slot = attr >= 10000 ? attr - 10000 + 96 : attr;
    if (slot >= 0 && slot < 128 && !seen[slot]) { seen[slot] = 1; LOG("device_attribute\t%d\t%d", attr, *pi); }
    return hipSuccess;
}

/* ---- memory ------------------------------------------------------------------------------- */

struct alloc { void *p; size_t n; int host; struct alloc *next; };
static struct alloc *g_allocs;
static void *mem_alloc(size_t n, int host) {
    size_t body = (n + 4095) / 4096 * 4096;
    if (!body) body = 4096;
    void *p = VirtualAlloc(NULL, body, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) return NULL;
    struct alloc *a = calloc(1, sizeof *a);
    a->p = p; a->n = n; a->host = host;
    EnterCriticalSection(&g_lock);
    a->next = g_allocs; g_allocs = a;
    LeaveCriticalSection(&g_lock);
    return p;
}
static struct alloc *mem_find(const void *p) {
    struct alloc *found = NULL;
    EnterCriticalSection(&g_lock);
    for (struct alloc *a = g_allocs; a; a = a->next)
        if ((const char *)p >= (char *)a->p && (const char *)p < (char *)a->p + (a->n ? a->n : 1)) { found = a; break; }
    LeaveCriticalSection(&g_lock);
    return found;
}
static hipError_t mem_free(const char *fn, void *p) {
    if (!p) return hipSuccess;
    EnterCriticalSection(&g_lock);
    for (struct alloc **a = &g_allocs; *a; a = &(*a)->next)
        if ((*a)->p == p) { struct alloc *d = *a; *a = d->next; VirtualFree(d->p, 0, MEM_RELEASE); free(d); LeaveCriticalSection(&g_lock); return hipSuccess; }
    LeaveCriticalSection(&g_lock);
    return refused(fn, hipErrorInvalidValue, "not an allocation");
}
HIPAPI hipError_t hipMalloc(void **ptr, size_t n) { CALLED("hipMalloc");
    if (check_capture_supported("hipMalloc")) return hipErrorStreamCaptureUnsupported;
    if (!ptr) return hipErrorInvalidValue;
    *ptr = n ? mem_alloc(n, 0) : NULL;
    if (n >= (256u << 20) || (n && !*ptr)) LOG("alloc\t%zu\t%s", n, *ptr ? "ok" : "failed");
    if (n > TOTAL_MEM) return refused("hipMalloc", hipErrorOutOfMemory, "more than the device has");
    return n && !*ptr ? hipErrorOutOfMemory : hipSuccess;
}
HIPAPI hipError_t hipFree(void *p) { CALLED("hipFree");
    if (check_capture_supported("hipFree")) return hipErrorStreamCaptureUnsupported;
    return mem_free("hipFree", p);
}
HIPAPI hipError_t hipHostMalloc(void **ptr, size_t n, unsigned flags) { CALLED("hipHostMalloc");
    if (check_capture_supported("hipHostMalloc")) return hipErrorStreamCaptureUnsupported;
    if (!ptr) return hipErrorInvalidValue;
    *ptr = mem_alloc(n, 1);
    return *ptr ? hipSuccess : hipErrorOutOfMemory;
}
HIPAPI hipError_t hipFreeHost(void *p) { CALLED("hipFreeHost");
    if (check_capture_supported("hipFreeHost")) return hipErrorStreamCaptureUnsupported;
    return mem_free("hipFreeHost", p);
}
HIPAPI hipError_t hipMemAllocPitch(void **dptr, size_t *pitch, size_t width, size_t height, unsigned elem) { CALLED("hipMemAllocPitch");
    if (check_capture_supported("hipMemAllocPitch")) return hipErrorStreamCaptureUnsupported;
    size_t p = (width + 255) / 256 * 256;
    *pitch = p;
    *dptr = mem_alloc(p * height, 0);
    return *dptr ? hipSuccess : hipErrorOutOfMemory;
}
HIPAPI hipError_t hipMemGetInfo(size_t *free_, size_t *total) { CALLED("hipMemGetInfo"); if (free_) *free_ = TOTAL_MEM - (1ull << 30); if (total) *total = TOTAL_MEM; return hipSuccess; }
HIPAPI hipError_t hipMemGetAddressRange(void **base, size_t *size, void *p) { CALLED("hipMemGetAddressRange");
    struct alloc *a = mem_find(p);
    if (!a) return hipErrorNotFound;
    if (base) *base = a->p;
    if (size) *size = a->n;
    return hipSuccess;
}
static hipError_t pointer_attribute(void *data, int attr, void *p) {
    struct alloc *a = mem_find(p);
    if (!a) return hipErrorInvalidValue;
    switch (attr) {                                     /* hipPointer_attribute */
    case 2: *(int *)data = a->host ? 1 : 2; break;      /* memory type: host, device */
    case 3: *(void **)data = a->host ? NULL : p; break;
    case 4: *(void **)data = a->host ? p : NULL; break;
    case 6: *(unsigned char *)data = 0; break;          /* the widths HIP writes (hip_memory.cpp): bool */
    case 7: *(unsigned *)data = 1; break;
    case 8: *(unsigned char *)data = 0; break;
    case 9: *(int *)data = 0; break;
    case 11: *(void **)data = a->p; break;
    case 12: *(size_t *)data = a->n; break;
    case 13: *(unsigned char *)data = 1; break;
    default: return hipErrorNotSupported;
    }
    return hipSuccess;
}
HIPAPI hipError_t hipPointerGetAttribute(void *data, int attr, void *p) { CALLED("hipPointerGetAttribute");
    if (!data) return hipErrorInvalidValue;
    return pointer_attribute(data, attr, p);
}
HIPAPI hipError_t hipDrvPointerGetAttributes(unsigned n, int *attrs, void **data, void *p) { CALLED("hipDrvPointerGetAttributes");
    if (!mem_find(p)) return hipErrorInvalidValue;
    for (unsigned i = 0; i < n; i++)
        if (data[i]) pointer_attribute(data[i], attrs[i], p);
    return hipSuccess;
}
HIPAPI hipError_t hipHostGetDevicePointer(void **dev, void *host, unsigned flags) { CALLED("hipHostGetDevicePointer"); *dev = host; return hipSuccess; }

static void fill(void *d, unsigned v, size_t count, unsigned width) {
    if (width == 1) memset(d, (int)v, count);
    else if (width == 2) for (size_t i = 0; i < count; i++) ((unsigned short *)d)[i] = (unsigned short)v;
    else for (size_t i = 0; i < count; i++) ((unsigned *)d)[i] = v;
}
#define SYNC_COPY(name, sig, d, s, n) HIPAPI hipError_t name sig { CALLED(#name); \
    if (check_stream_capturing(#name)) return hipErrorStreamCaptureImplicit; \
    if (n) memmove(d, s, n); return hipSuccess; }
SYNC_COPY(hipMemcpy, (void *d, const void *s, size_t n, int kind), d, s, n)
SYNC_COPY(hipMemcpy_spt, (void *d, const void *s, size_t n, int kind), d, s, n)
SYNC_COPY(hipMemcpyHtoD, (void *d, const void *s, size_t n), d, s, n)
SYNC_COPY(hipMemcpyDtoH, (void *d, const void *s, size_t n), d, s, n)
SYNC_COPY(hipMemcpyDtoD, (void *d, const void *s, size_t n), d, s, n)
#define SYNC_FILL(name, type, width) HIPAPI hipError_t name(void *d, type v, size_t count) { CALLED(#name); \
    if (check_stream_capturing(#name)) return hipErrorStreamCaptureImplicit; \
    fill(d, (unsigned)v, count, width); return hipSuccess; }
SYNC_FILL(hipMemsetD8, unsigned char, 1)
SYNC_FILL(hipMemsetD16, unsigned short, 2)
SYNC_FILL(hipMemsetD32, int, 4)

static hipError_t async_copy(const char *fn, void *d, const void *s, size_t n, void *stream) {
    hipError_t e; struct node *node; char desc[96];
    snprintf(desc, sizeof desc, "%s %zu", fn, n);
    if (stream_capture(fn, stream, 'C', desc, &e, &node)) { if (node) { node->dst = d; node->src = s; node->n = n; } return e; }
    if (n) memmove(d, s, n);
    return hipSuccess;
}
HIPAPI hipError_t hipMemcpyAsync(void *d, const void *s, size_t n, int kind, void *st) { CALLED("hipMemcpyAsync"); return async_copy("hipMemcpyAsync", d, s, n, st); }
HIPAPI hipError_t hipMemcpyHtoDAsync(void *d, const void *s, size_t n, void *st) { CALLED("hipMemcpyHtoDAsync"); return async_copy("hipMemcpyHtoDAsync", d, s, n, st); }
HIPAPI hipError_t hipMemcpyDtoHAsync(void *d, const void *s, size_t n, void *st) { CALLED("hipMemcpyDtoHAsync"); return async_copy("hipMemcpyDtoHAsync", d, s, n, st); }
HIPAPI hipError_t hipMemcpyDtoDAsync(void *d, const void *s, size_t n, void *st) { CALLED("hipMemcpyDtoDAsync"); return async_copy("hipMemcpyDtoDAsync", d, s, n, st); }
static hipError_t async_fill(const char *fn, void *d, unsigned v, size_t count, unsigned width, void *stream) {
    hipError_t e; struct node *node; char desc[96];
    snprintf(desc, sizeof desc, "%s %zu", fn, count);
    if (stream_capture(fn, stream, 'F', desc, &e, &node)) { if (node) { node->dst = d; node->value = v; node->n = count; node->width = width; } return e; }
    fill(d, v, count, width);
    return hipSuccess;
}
HIPAPI hipError_t hipMemsetD8Async(void *d, unsigned char v, size_t n, void *st) { CALLED("hipMemsetD8Async"); return async_fill("hipMemsetD8Async", d, v, n, 1, st); }
HIPAPI hipError_t hipMemsetD16Async(void *d, unsigned short v, size_t n, void *st) { CALLED("hipMemsetD16Async"); return async_fill("hipMemsetD16Async", d, v, n, 2, st); }
HIPAPI hipError_t hipMemsetD32Async(void *d, int v, size_t n, void *st) { CALLED("hipMemsetD32Async"); return async_fill("hipMemsetD32Async", d, (unsigned)v, n, 4, st); }

struct hip_Memcpy2D { size_t srcXInBytes, srcY; int srcMemoryType; const void *srcHost; void *srcDevice; void *srcArray; size_t srcPitch;
                      size_t dstXInBytes, dstY; int dstMemoryType; void *dstHost; void *dstDevice; void *dstArray; size_t dstPitch;
                      size_t WidthInBytes, Height; };
/* an array: a handle with its descriptor and plain storage, one row after another */
struct array { unsigned magic; size_t width, height, depth; int format; unsigned channels, flags; char *data; size_t pitch; };
static size_t format_bytes(int format) {
    switch (format) { case 1: case 8: return 1; case 2: case 9: case 0x10: return 2; default: return 4; }
}
static struct array *array_new(size_t w, size_t h, size_t z, int format, unsigned channels, unsigned flags) {
    struct array *a = obj(0x41525259, sizeof *a);
    a->width = w; a->height = h; a->depth = z; a->format = format; a->channels = channels; a->flags = flags;
    a->pitch = (w ? w : 1) * format_bytes(format) * (channels ? channels : 1);
    a->data = mem_alloc(a->pitch * (h ? h : 1) * (z ? z : 1), 0);
    return a;
}
static void copy2d(const struct hip_Memcpy2D *c) {
    const char *s = c->srcMemoryType == 1 ? c->srcHost : c->srcDevice;
    char *d = c->dstMemoryType == 1 ? c->dstHost : c->dstDevice;
    size_t sp = c->srcPitch, dp = c->dstPitch;
    if (c->srcMemoryType == 10 && c->srcArray) { s = ((struct array *)c->srcArray)->data; sp = ((struct array *)c->srcArray)->pitch; }
    if (c->dstMemoryType == 10 && c->dstArray) { d = ((struct array *)c->dstArray)->data; dp = ((struct array *)c->dstArray)->pitch; }
    if (!s || !d) return;
    for (size_t y = 0; y < c->Height; y++)
        memmove(d + (c->dstY + y) * dp + c->dstXInBytes, s + (c->srcY + y) * sp + c->srcXInBytes, c->WidthInBytes);
}
HIPAPI hipError_t hipMemcpyParam2D(const struct hip_Memcpy2D *c) { CALLED("hipMemcpyParam2D");
    if (check_stream_capturing("hipMemcpyParam2D")) return hipErrorStreamCaptureImplicit;
    copy2d(c); return hipSuccess;
}
HIPAPI hipError_t hipDrvMemcpy2DUnaligned(const struct hip_Memcpy2D *c) { CALLED("hipDrvMemcpy2DUnaligned"); copy2d(c); return hipSuccess; }
HIPAPI hipError_t hipMemcpyParam2DAsync(const struct hip_Memcpy2D *c, void *st) { CALLED("hipMemcpyParam2DAsync");
    hipError_t e;
    if (stream_capture("hipMemcpyParam2DAsync", st, 'X', "hipMemcpyParam2DAsync", &e, NULL)) return e;
    copy2d(c); return hipSuccess;
}
HIPAPI hipError_t hipMemset2D(void *d, size_t pitch, int v, size_t w, size_t h) { CALLED("hipMemset2D");
    if (check_stream_capturing("hipMemset2D")) return hipErrorStreamCaptureImplicit;
    for (size_t y = 0; y < h; y++) memset((char *)d + y * pitch, v, w);
    return hipSuccess;
}
HIPAPI hipError_t hipMemset2DAsync(void *d, size_t pitch, int v, size_t w, size_t h, void *st) { CALLED("hipMemset2DAsync");
    hipError_t e;
    if (stream_capture("hipMemset2DAsync", st, 'X', "hipMemset2DAsync", &e, NULL)) return e;
    for (size_t y = 0; y < h; y++) memset((char *)d + y * pitch, v, w);
    return hipSuccess;
}
struct HIP_MEMCPY3D { size_t srcXInBytes, srcY, srcZ, srcLOD; int srcMemoryType; const void *srcHost; void *srcDevice; void *srcArray;
                     size_t srcPitch, srcHeight; size_t dstXInBytes, dstY, dstZ, dstLOD; int dstMemoryType; void *dstHost; void *dstDevice;
                     void *dstArray; size_t dstPitch, dstHeight; size_t WidthInBytes, Height, Depth; };
static void copy3d(const struct HIP_MEMCPY3D *c) {
    const char *s = c->srcMemoryType == 1 ? c->srcHost : c->srcDevice;
    char *d = c->dstMemoryType == 1 ? c->dstHost : c->dstDevice;
    size_t sp = c->srcPitch, sh = c->srcHeight, dp = c->dstPitch, dh = c->dstHeight;
    if (c->srcMemoryType == 10 && c->srcArray) { struct array *a = c->srcArray; s = a->data; sp = a->pitch; sh = a->height ? a->height : 1; }
    if (c->dstMemoryType == 10 && c->dstArray) { struct array *a = c->dstArray; d = a->data; dp = a->pitch; dh = a->height ? a->height : 1; }
    if (!s || !d) return;
    size_t height = c->Height ? c->Height : 1, depth = c->Depth ? c->Depth : 1;
    for (size_t z = 0; z < depth; z++)
        for (size_t y = 0; y < height; y++)
            memmove(d + ((c->dstZ + z) * dh + c->dstY + y) * dp + c->dstXInBytes,
                    s + ((c->srcZ + z) * sh + c->srcY + y) * sp + c->srcXInBytes, c->WidthInBytes);
}
HIPAPI hipError_t hipDrvMemcpy3D(const struct HIP_MEMCPY3D *c) { CALLED("hipDrvMemcpy3D");
    if (check_stream_capturing("hipDrvMemcpy3D")) return hipErrorStreamCaptureImplicit;
    copy3d(c); return hipSuccess;
}
HIPAPI hipError_t hipDrvMemcpy3DAsync(const struct HIP_MEMCPY3D *c, void *st) { CALLED("hipDrvMemcpy3DAsync");
    hipError_t e;
    if (stream_capture("hipDrvMemcpy3DAsync", st, 'X', "hipDrvMemcpy3DAsync", &e, NULL)) return e;
    copy3d(c); return hipSuccess;
}

/* ---- arrays and textures: handles only ---------------------------------------------------- */

struct HIP_ARRAY_DESCRIPTOR { size_t Width, Height; int Format; unsigned NumChannels; };
struct HIP_ARRAY3D_DESCRIPTOR { size_t Width, Height, Depth; int Format; unsigned NumChannels, Flags; };
HIPAPI hipError_t hipArrayCreate(void **out, const struct HIP_ARRAY_DESCRIPTOR *d) { CALLED("hipArrayCreate");
    if (check_capture_supported("hipArrayCreate")) return hipErrorStreamCaptureUnsupported;
    if (!out || !d) return hipErrorInvalidValue;
    *out = array_new(d->Width, d->Height, 0, d->Format, d->NumChannels, 0);
    return hipSuccess;
}
HIPAPI hipError_t hipArray3DCreate(void **out, const struct HIP_ARRAY3D_DESCRIPTOR *d) { CALLED("hipArray3DCreate");
    if (check_capture_supported("hipArray3DCreate")) return hipErrorStreamCaptureUnsupported;
    if (!out || !d) return hipErrorInvalidValue;
    *out = array_new(d->Width, d->Height, d->Depth, d->Format, d->NumChannels, d->Flags);
    return hipSuccess;
}
HIPAPI hipError_t hipArrayDestroy(void *array) { CALLED("hipArrayDestroy");
    if (check_capture_supported("hipArrayDestroy")) return hipErrorStreamCaptureUnsupported;
    return hipSuccess;
}
HIPAPI hipError_t hipArrayGetDescriptor(struct HIP_ARRAY_DESCRIPTOR *d, void *array) { CALLED("hipArrayGetDescriptor");
    struct array *a = array;
    if (!d || !a) return hipErrorInvalidValue;
    d->Width = a->width; d->Height = a->height; d->Format = a->format; d->NumChannels = a->channels;
    return hipSuccess;
}
HIPAPI hipError_t hipArray3DGetDescriptor(struct HIP_ARRAY3D_DESCRIPTOR *d, void *array) { CALLED("hipArray3DGetDescriptor");
    struct array *a = array;
    if (!d || !a) return hipErrorInvalidValue;
    d->Width = a->width; d->Height = a->height; d->Depth = a->depth; d->Format = a->format; d->NumChannels = a->channels; d->Flags = a->flags;
    return hipSuccess;
}
HIPAPI hipError_t hipMemcpyAtoH(void *d, void *array, size_t off, size_t n) { CALLED("hipMemcpyAtoH");
    if (check_stream_capturing("hipMemcpyAtoH")) return hipErrorStreamCaptureImplicit;
    memmove(d, (char *)((struct array *)array)->data + off, n); return hipSuccess;
}
HIPAPI hipError_t hipMemcpyHtoA(void *array, size_t off, const void *s, size_t n) { CALLED("hipMemcpyHtoA");
    if (check_stream_capturing("hipMemcpyHtoA")) return hipErrorStreamCaptureImplicit;
    memmove((char *)((struct array *)array)->data + off, s, n); return hipSuccess;
}
/* texture and surface objects are pointers in HIP (ZLUDA keeps a pixel size in a surface's low bits) */
HIPAPI hipError_t hipTexObjectCreate(void **out, const void *res, const void *tex, const void *view) { CALLED("hipTexObjectCreate");
    if (!out || !res || !tex) return hipErrorInvalidValue;
    *out = obj(0x54455854, 64);
    return hipSuccess;
}
HIPAPI hipError_t hipDestroyTextureObject(void *o) { CALLED("hipDestroyTextureObject"); return hipSuccess; }
HIPAPI hipError_t hipCreateSurfaceObject(void **out, const void *res) { CALLED("hipCreateSurfaceObject");
    if (!out || !res) return hipErrorInvalidValue;
    *out = obj(0x53555246, 64);
    return hipSuccess;
}
HIPAPI hipError_t hipDestroySurfaceObject(void *o) { CALLED("hipDestroySurfaceObject"); return hipSuccess; }
#define UNSUPPORTED(name, sig) HIPAPI hipError_t name sig { CALLED(#name); return refused(#name, hipErrorNotSupported, "not modelled"); }
UNSUPPORTED(hipGetMipmappedArrayLevel, (void **level, void *mip, unsigned n))
UNSUPPORTED(hipModuleGetTexRef, (void **ref, void *mod, const char *name))
UNSUPPORTED(hipTexRefSetAddress, (size_t *off, void *ref, void *p, size_t n))
UNSUPPORTED(hipTexRefSetAddressMode, (void *ref, int dim, int mode))
UNSUPPORTED(hipTexRefSetArray, (void *ref, void *array, unsigned flags))
UNSUPPORTED(hipTexRefSetFilterMode, (void *ref, int mode))
UNSUPPORTED(hipTexRefSetFlags, (void *ref, unsigned flags))
UNSUPPORTED(hipTexRefSetFormat, (void *ref, int fmt, int n))
UNSUPPORTED(hipUnbindTexture, (const void *ref))
UNSUPPORTED(hipGraphicsMapResources, (int n, void *res, void *st))
UNSUPPORTED(hipGraphicsSubResourceGetMappedArray, (void **array, void *res, unsigned i, unsigned mip))
UNSUPPORTED(hipGraphicsUnmapResources, (int n, void *res, void *st))

/* ---- modules: an AMD GPU code object ------------------------------------------------------ */

#pragma pack(push, 1)
struct ehdr { unsigned char ident[16]; uint16_t type, machine; uint32_t version; uint64_t entry, phoff, shoff; uint32_t flags;
              uint16_t ehsize, phentsize, phnum, shentsize, shnum, shstrndx; };
struct shdr { uint32_t name, type; uint64_t flags, addr, offset, size; uint32_t link, info; uint64_t addralign, entsize; };
struct sym { uint32_t name; unsigned char info, other; uint16_t shndx; uint64_t value, size; };
#pragma pack(pop)
#define EM_AMDGPU 224

static size_t elf_size(const unsigned char *image) {
    const struct ehdr *h = (const struct ehdr *)image;
    size_t end = h->shoff + (size_t)h->shnum * h->shentsize;
    const struct shdr *sh = (const struct shdr *)(image + h->shoff);
    for (int i = 0; i < h->shnum; i++)
        if (sh[i].type != 8 && sh[i].offset + sh[i].size > end) end = sh[i].offset + sh[i].size;
    return end;
}
/* the symbol `name` in the dynamic or the full symbol table */
static const struct sym *elf_symbol(const struct module *m, const char *name) {
    const struct ehdr *h = (const struct ehdr *)m->image;
    const struct shdr *sh = (const struct shdr *)(m->image + h->shoff);
    for (int i = 0; i < h->shnum; i++) {
        if (sh[i].type != 2 && sh[i].type != 11) continue;
        const char *strings = (const char *)m->image + sh[sh[i].link].offset;
        const struct sym *syms = (const struct sym *)(m->image + sh[i].offset);
        for (size_t k = 0; k < sh[i].size / sizeof *syms; k++)
            if (syms[k].shndx && !strcmp(strings + syms[k].name, name)) return &syms[k];
    }
    return NULL;
}
static const unsigned char *elf_bytes(const struct module *m, const struct sym *s) {
    const struct ehdr *h = (const struct ehdr *)m->image;
    const struct shdr *sh = (const struct shdr *)(m->image + h->shoff);
    if (s->shndx >= h->shnum || sh[s->shndx].type == 8) return NULL;
    return m->image + sh[s->shndx].offset + (s->value - sh[s->shndx].addr);
}

HIPAPI hipError_t hipModuleLoadData(void **out, const void *image) { CALLED("hipModuleLoadData");
    init_once();
    const struct ehdr *h = image;
    if (!image || memcmp(h->ident, "\x7f" "ELF", 4) || h->ident[4] != 2)
        return refused("hipModuleLoadData", hipErrorInvalidImage, "not a 64-bit ELF");
    if (h->machine != EM_AMDGPU)
        return refused("hipModuleLoadData", hipErrorInvalidImage, "not an AMD GPU code object");
    struct module *m = obj(M_MODULE, sizeof *m);
    m->size = elf_size(image);
    m->image = malloc(m->size);
    memcpy(m->image, image, m->size);
    EnterCriticalSection(&g_lock);
    m->id = g_next_module++;
    LeaveCriticalSection(&g_lock);
    char path[1200] = "";
    if (g_dump[0]) {
        snprintf(path, sizeof path, "%s\\%05d.elf", g_dump, m->id);
        FILE *f = fopen(path, "wb");
        if (f) { fwrite(m->image, 1, m->size, f); fclose(f); }
    }
    LOG("module\tid=%d\tsize=%zu\tmach=0x%x\tdump=%s", m->id, m->size, h->flags & 0xff, path);
    *out = m;
    return hipSuccess;
}
HIPAPI hipError_t hipModuleUnload(void *mod) { CALLED("hipModuleUnload");
    if (check_capture_supported("hipModuleUnload")) return hipErrorStreamCaptureUnsupported;
    return hipSuccess;
}
HIPAPI hipError_t hipModuleGetFunction(void **out, void *mod, const char *name) { CALLED("hipModuleGetFunction");
    struct module *m = mod;
    if (!m || m->magic != M_MODULE || !name) return hipErrorInvalidValue;
    char kd[4200];
    snprintf(kd, sizeof kd, "%s.kd", name);
    const struct sym *d = elf_symbol(m, kd);
    if (!d || !elf_symbol(m, name)) {
        LOG("refused\thipModuleGetFunction\t%d\tmod=%d\t%s\tno such kernel in the code object", hipErrorNotFound, m->id, name);
        return hipErrorNotFound;
    }
    const unsigned char *desc = elf_bytes(m, d);
    struct func *f = obj(M_FUNC, sizeof *f);
    f->mod = m;
    snprintf(f->name, sizeof f->name, "%s", name);
    if (desc) {             /* amdhsa kernel descriptor: sizes, and the vector registers in compute_pgm_rsrc1 */
        unsigned rsrc1;
        memcpy(&f->lds, desc, 4); memcpy(&f->private_bytes, desc + 4, 4); memcpy(&f->kernarg, desc + 8, 4);
        memcpy(&rsrc1, desc + 48, 4);
        f->vgprs = ((rsrc1 & 63) + 1) * 8;
    }
    LOG("function\tmod=%d\t%s\tlds=%u\tkernarg=%u", m->id, name, f->lds, f->kernarg);
    *out = f;
    return hipSuccess;
}
HIPAPI hipError_t hipModuleGetGlobal(void **dptr, size_t *bytes, void *mod, const char *name) { CALLED("hipModuleGetGlobal");
    struct module *m = mod;
    if (!m || m->magic != M_MODULE || !name) return hipErrorInvalidValue;
    for (struct global *g = m->globals; g; g = g->next)
        if (!strcmp(g->name, name)) { if (dptr) *dptr = g->p; if (bytes) *bytes = g->size; return hipSuccess; }
    const struct sym *s = elf_symbol(m, name);
    if (!s || (s->info & 15) != 1) {
        LOG("refused\thipModuleGetGlobal\t%d\tmod=%d\t%s\tno such variable in the code object", hipErrorNotFound, m->id, name);
        return hipErrorNotFound;
    }
    struct global *g = calloc(1, sizeof *g);
    snprintf(g->name, sizeof g->name, "%s", name);
    g->size = s->size;
    g->p = mem_alloc(s->size ? s->size : 1, 0);
    const unsigned char *init = elf_bytes(m, s);
    if (init) memcpy(g->p, init, s->size);
    g->next = m->globals; m->globals = g;
    LOG("global\tmod=%d\t%s\tsize=%zu", m->id, name, g->size);
    if (dptr) *dptr = g->p;
    if (bytes) *bytes = g->size;
    return hipSuccess;
}
HIPAPI hipError_t hipFuncGetAttribute(int *value, int attr, void *func) { CALLED("hipFuncGetAttribute");
    struct func *f = func;
    if (!value) return hipErrorInvalidValue;
    if (!f || f->magic != M_FUNC) return hipErrorInvalidHandle;
    switch (attr) {
    case 0: *value = 1024; break;
    case 1: *value = (int)f->lds; break;
    case 2: *value = 0; break;
    case 3: *value = (int)f->private_bytes; break;
    case 4: *value = (int)f->vgprs; break;
    case 5: case 6: *value = 120; break;
    case 7: *value = 0; break;
    case 8: *value = f->max_dynamic ? f->max_dynamic : (int)(g_lds - f->lds); break;
    case 9: *value = -1; break;
    default: return hipErrorInvalidValue;
    }
    LOG("function_attribute\t%s\t%d\t%d", f->name, attr, *value);
    return hipSuccess;
}
HIPAPI hipError_t hipFuncSetAttribute(const void *func, int attr, int value) { CALLED("hipFuncSetAttribute");
    struct func *f = (struct func *)func;
    if (!f || f->magic != M_FUNC) return hipErrorInvalidDeviceFunction;
    if (attr < 0 || attr > 10) return hipErrorInvalidValue;
    if (attr == 8) {                    /* hip_module.cpp: more than the block has left is refused */
        if (value < 0 || (size_t)value > g_lds - (f->lds < g_lds ? f->lds : g_lds)) {
            LOG("refused\thipFuncSetAttribute\t%d\t%s\tmax dynamic shared %d with %u of its own", hipErrorInvalidValue, f->name, value, f->lds);
            return hipErrorInvalidValue;
        }
        f->max_dynamic = value;
    }
    if (attr == 9 && (value < -1 || value > 100)) return hipErrorInvalidValue;
    return hipSuccess;
}
/* hip_platform.cpp, ihipOccupancyMaxActiveBlocksPerMultiprocessor */
static hipError_t occupancy(struct func *f, int block, size_t dyn, int potential, int *per_cu, int *per_grid, int *best) {
    if (!potential) {
        if (block <= 0) return hipErrorInvalidValue;
        *best = 0;
        if (block > 1024) { *per_cu = 0; *per_grid = 0; return hipSuccess; }
    } else if (block > 1024 || block <= 0) block = 1024;
    size_t waves = WAVES_PER_SIMD;
    if (f->vgprs) waves = VGPRS_PER_SIMD / ((f->vgprs + 7) / 8 * 8);
    if (!waves) return 999;
    int threads = (int)(SIMDS_PER_CU * (waves < WAVES_PER_SIMD ? waves : WAVES_PER_SIMD)) * WAVE;
    int lds_groups = 0x7fffffff, aligned = (block + WAVE - 1) / WAVE * WAVE;
    if (f->lds + dyn) lds_groups = (int)(g_lds / (f->lds + dyn));
    *per_cu = threads / aligned;
    if (*per_cu > lds_groups) *per_cu = lds_groups;
    *best = threads < aligned ? threads : aligned;
    int best_per_cu = threads / *best;
    *per_grid = COMPUTE_UNITS * (best_per_cu < lds_groups ? best_per_cu : lds_groups);
    return hipSuccess;
}
HIPAPI hipError_t hipModuleOccupancyMaxPotentialBlockSize(int *grid, int *block, void *func, size_t dyn, int limit) { CALLED("hipModuleOccupancyMaxPotentialBlockSize");
    struct func *f = func;
    if (!grid || !block || !f || f->magic != M_FUNC) return hipErrorInvalidValue;
    int per_cu = 0, per_grid = 0, best = 0;
    hipError_t e = occupancy(f, limit, dyn, 1, &per_cu, &per_grid, &best);
    if (e == hipSuccess) { *block = best; *grid = per_grid; }
    LOG("occupancy\tpotential_block_size\t%s\tdyn=%zu\tlimit=%d\tblock=%d\tgrid=%d", f->name, dyn, limit, best, per_grid);
    return e;
}
HIPAPI hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int *n, void *func, int block, size_t dyn, unsigned flags) { CALLED("hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
    struct func *f = func;
    if (!n || !f || f->magic != M_FUNC) return hipErrorInvalidValue;
    int per_cu = 0, per_grid = 0, best = 0;
    hipError_t e = occupancy(f, block, dyn, 0, &per_cu, &per_grid, &best);
    if (e == hipSuccess) *n = per_cu;
    LOG("occupancy\tactive_blocks\t%s\tblock=%d\tdyn=%zu\t%d", f->name, block, dyn, per_cu);
    return e;
}

HIPAPI hipError_t hipModuleLaunchKernel(void *func, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                                        unsigned shared, void *stream, void **params, void **extra) { CALLED("hipModuleLaunchKernel");
    struct func *f = func;
    char desc[200];
    if (!f || f->magic != M_FUNC) return refused("hipModuleLaunchKernel", hipErrorInvalidImage, "not a function");
    snprintf(desc, sizeof desc, "%.120s grid=%u,%u,%u block=%u,%u,%u smem=%u", f->name, gx, gy, gz, bx, by, bz, shared);
    struct stream *s = S(stream);
    int capturing = s && s->status == CAP_ACTIVE;
    /* ihipLaunchKernel_validate */
    if (params && extra) return refused("hipModuleLaunchKernel", hipErrorInvalidValue, desc);
    if (!gx || !gy || !gz || !bx || !by || !bz) return refused("hipModuleLaunchKernel", hipErrorInvalidConfiguration, desc);
    if (shared > g_lds) return refused("hipModuleLaunchKernel", hipErrorInvalidValue, desc);
    if ((unsigned long long)bx * by * bz > 1024) return refused("hipModuleLaunchKernel", hipErrorInvalidConfiguration, desc);
    if (f->kernarg && !params && !extra) return refused("hipModuleLaunchKernel", hipErrorInvalidValue, desc);
    /* what the validation does not catch and the GPU does: a block has 64 KiB of shared memory in all */
    if ((size_t)f->lds + shared > g_lds) {
        LOG("fatal\tshared memory over the block's limit\t%s\town=%u", desc, f->lds);
        return hipErrorLaunchFailure;
    }
    hipError_t e;
    if (stream_capture("hipModuleLaunchKernel", stream, 'K', desc, &e, NULL)) return e;
    LOG("launch\tstream=%llu\t%s%s", s ? s->id : 0, desc, capturing ? "\tcaptured" : "");
    return hipSuccess;
}

/* ---- streams and events ------------------------------------------------------------------- */

static hipError_t stream_create(void **out, unsigned flags, int priority) {
    init_once();
    if (!out) return hipErrorInvalidValue;
    struct stream *s = obj(M_STREAM, sizeof *s);
    s->flags = flags; s->priority = priority;
    EnterCriticalSection(&g_lock);
    s->id = g_next_stream++;
    s->all = g_streams; g_streams = s;
    LeaveCriticalSection(&g_lock);
    LOG("stream\tid=%llu\tflags=%u", s->id, flags);
    *out = s;
    return hipSuccess;
}
HIPAPI hipError_t hipStreamCreateWithFlags(void **out, unsigned flags) { CALLED("hipStreamCreateWithFlags"); return stream_create(out, flags, 0); }
HIPAPI hipError_t hipStreamCreateWithPriority(void **out, unsigned flags, int priority) { CALLED("hipStreamCreateWithPriority"); return stream_create(out, flags, priority); }
HIPAPI hipError_t hipStreamGetFlags(void *stream, unsigned *flags) { CALLED("hipStreamGetFlags");
    if (!flags) return hipErrorInvalidValue;
    *flags = S(stream) ? S(stream)->flags : 0;
    return hipSuccess;
}
HIPAPI hipError_t hipStreamQuery(void *stream) { CALLED("hipStreamQuery");
    if (stream && capture_ongoing(S(stream))) return refused("hipStreamQuery", hipErrorStreamCaptureUnsupported, "the stream is being captured: the capture is invalidated");
    return hipSuccess;
}
HIPAPI hipError_t hipStreamSynchronize(void *stream) { CALLED("hipStreamSynchronize");
    if (S(stream) && capture_ongoing(S(stream))) return refused("hipStreamSynchronize", hipErrorStreamCaptureUnsupported, "a capture is open: it is invalidated");
    return hipSuccess;
}
HIPAPI hipError_t hipDeviceSynchronize(void) { CALLED("hipDeviceSynchronize");
    EnterCriticalSection(&g_lock);                  /* CHECK_SUPPORTED_DURING_CAPTURE */
    int n = g_nall;
    for (int i = 0; i < g_nall; i++) g_all_capturing[i]->status = CAP_INVALIDATED;
    LeaveCriticalSection(&g_lock);
    if (n) return refused("hipDeviceSynchronize", hipErrorStreamCaptureUnsupported, "a capture is open: it is invalidated");
    return hipSuccess;
}

/* Stream::EndCapture: follows the streams that joined, each of which does the same before it
 * clears its own list. Streams that joined each other in a cycle make it call itself for ever. */
static void stream_end_capture(struct stream *s, int depth) {
    if (depth > 4096)
        fatal("hipStreamEndCapture does not return", "the streams that joined the capture waited for each other in a cycle: "
              "Stream::EndCapture recurses until the stack overflows");
    for (int i = 0; i < s->ncap_events; i++) s->cap_events[i]->cap_stream = NULL;
    for (int i = 0; i < s->nparallel; i++) stream_end_capture(s->parallel[i], depth + 1);
    s->status = CAP_NONE; s->graph = NULL; s->origin = 0; s->parent = NULL;
    s->nlast = 0; s->nparallel = 0; s->ncap_events = 0;
}
HIPAPI hipError_t hipStreamDestroy(void *stream) { CALLED("hipStreamDestroy");
    struct stream *s = S(stream);
    if (!s) return hipErrorInvalidHandle;
    if (s->status != CAP_NONE) {
        LOG("note\tstream %llu destroyed while it is being captured", s->id);
        EnterCriticalSection(&g_lock);
        list_remove(g_all_capturing, &g_nall, s);
        list_remove(g_capture_streams, &g_ncap, s);
        LeaveCriticalSection(&g_lock);
        stream_end_capture(s, 0);
    }
    EnterCriticalSection(&g_lock);
    for (struct stream **p = &g_streams; *p; p = &(*p)->all)
        if (*p == s) { *p = s->all; break; }
    LeaveCriticalSection(&g_lock);
    s->magic = 0;
    return hipSuccess;
}

HIPAPI hipError_t hipThreadExchangeStreamCaptureMode(int *mode) { CALLED("hipThreadExchangeStreamCaptureMode");
    if (!mode || *mode < MODE_GLOBAL || *mode > MODE_RELAXED) return hipErrorInvalidValue;
    int old = tls_mode;
    tls_mode = *mode;
    *mode = old;
    LOG("capture_mode\tthread\t%d", tls_mode);
    return hipSuccess;
}
HIPAPI hipError_t hipStreamBeginCapture(void *stream, int mode) { CALLED("hipStreamBeginCapture");
    struct stream *s = S(stream);
    if (!s) return refused("hipStreamBeginCapture", hipErrorStreamCaptureUnsupported, "the default stream");
    if (mode < MODE_GLOBAL || mode > MODE_RELAXED) return hipErrorInvalidValue;
    if (s->status == CAP_ACTIVE) return refused("hipStreamBeginCapture", hipErrorIllegalState, "already capturing");
    s->graph = obj(M_GRAPH, sizeof(struct graph));
    s->mode = mode; s->origin = 1; s->status = CAP_ACTIVE; s->nlast = 0; s->nparallel = 0; s->ncap_events = 0; s->parent = NULL;
    if (mode != MODE_RELAXED && tls_ncaps < 64) tls_caps[tls_ncaps++] = s;
    EnterCriticalSection(&g_lock);
    s->cap_id = g_next_capture++;
    if (mode == MODE_GLOBAL) g_capture_streams[g_ncap++] = s;
    g_all_capturing[g_nall++] = s;
    LeaveCriticalSection(&g_lock);
    LOG("capture_begin\tstream=%llu\tmode=%d", s->id, mode);
    return hipSuccess;
}
HIPAPI hipError_t hipStreamIsCapturing(void *stream, int *status) { CALLED("hipStreamIsCapturing");
    if (!status) return hipErrorInvalidValue;
    *status = S(stream) ? S(stream)->status : CAP_NONE;
    return hipSuccess;
}
HIPAPI hipError_t hipStreamGetCaptureInfo_v2(void *stream, int *status, unsigned long long *id, void **graph, void ***deps, size_t *ndeps) { CALLED("hipStreamGetCaptureInfo_v2");
    if (!status) return hipErrorInvalidValue;
    struct stream *s = S(stream);
    if (!s) { *status = CAP_NONE; return hipSuccess; }
    *status = s->status;
    if (s->status == CAP_ACTIVE) {
        if (id) *id = s->cap_id;
        if (graph) *graph = s->graph;
        if (deps) *deps = (void **)s->last;
        if (ndeps) *ndeps = (size_t)s->nlast;
    }
    return hipSuccess;
}
HIPAPI hipError_t hipStreamEndCapture(void *stream, void **graph) { CALLED("hipStreamEndCapture");
    if (!graph) return hipErrorInvalidValue;
    struct stream *s = S(stream);
    if (!s) return refused("hipStreamEndCapture", hipErrorIllegalState, "the default stream");
    if (s->status == CAP_NONE) return refused("hipStreamEndCapture", hipErrorIllegalState, "not capturing");
    if (!s->origin) return refused("hipStreamEndCapture", hipErrorStreamCaptureUnmatched, "not the stream the capture was begun on");
    if (s->mode != MODE_RELAXED) {
        int at = -1;
        for (int i = 0; i < tls_ncaps; i++) if (tls_caps[i] == s) at = i;
        if (at < 0) return refused("hipStreamEndCapture", hipErrorStreamCaptureWrongThread, "ended on another thread than it was begun on");
        tls_caps[at] = tls_caps[--tls_ncaps];
    }
    EnterCriticalSection(&g_lock);
    list_remove(g_capture_streams, &g_ncap, s);
    list_remove(g_all_capturing, &g_nall, s);
    LeaveCriticalSection(&g_lock);
    if (s->status == CAP_INVALIDATED) {
        *graph = NULL;
        LOG("capture_end\tstream=%llu\tinvalidated", s->id);
        stream_end_capture(s, 0);
        return refused("hipStreamEndCapture", hipErrorStreamCaptureInvalidated, "the capture was invalidated by an earlier call");
    }
    struct graph *g = s->graph;
    int leaves = 0, streams = 1 + s->nparallel;
    for (struct node *n = g->head; n; n = n->next) leaves += !n->has_child;
    if (leaves > 1) {
        LOG("capture_end\tstream=%llu\tnodes=%d\tleaves=%d", s->id, g->count, leaves);
        stream_end_capture(s, 0);
        return refused("hipStreamEndCapture", hipErrorStreamCaptureUnjoined, "streams of the capture were not joined");
    }
    LOG("capture_end\tstream=%llu\tnodes=%d\tjoined_streams=%d", s->id, g->count, streams - 1);
    *graph = g;
    stream_end_capture(s, 0);
    return hipSuccess;
}

HIPAPI hipError_t hipEventCreateWithFlags(void **out, unsigned flags) { CALLED("hipEventCreateWithFlags");
    if (!out) return hipErrorInvalidValue;
    *out = obj(M_EVENT, sizeof(struct event));
    return hipSuccess;
}
HIPAPI hipError_t hipEventDestroy(void *event) { CALLED("hipEventDestroy");
    struct event *e = event;
    if (!e || e->magic != M_EVENT) return hipErrorInvalidHandle;
    if (e->cap_stream && e->cap_stream->magic == M_STREAM)
        for (int i = 0; i < e->cap_stream->ncap_events; i++)
            if (e->cap_stream->cap_events[i] == e) e->cap_stream->cap_events[i] = e->cap_stream->cap_events[--e->cap_stream->ncap_events];
    e->magic = 0;
    return hipSuccess;
}
HIPAPI hipError_t hipEventRecord(void *event, void *stream) { CALLED("hipEventRecord");
    struct event *e = event;
    if (!e || e->magic != M_EVENT) return hipErrorInvalidHandle;
    struct stream *s = S(stream);
    e->cap_stream = s;
    e->recorded = 1;
    if (s && s->status == CAP_ACTIVE) {
        int have = 0;
        for (int i = 0; i < s->ncap_events; i++) have |= s->cap_events[i] == e;
        if (!have && s->ncap_events < 4096) s->cap_events[s->ncap_events++] = e;
        e->nprev = s->nlast;
        memcpy(e->prev, s->last, sizeof(struct node *) * (size_t)s->nlast);
    }
    return hipSuccess;
}
static int event_captured(struct stream *s, struct event *e) {
    for (int i = 0; s && i < s->ncap_events; i++) if (s->cap_events[i] == e) return 1;
    return 0;
}
HIPAPI hipError_t hipStreamWaitEvent(void *stream, void *event, unsigned flags) { CALLED("hipStreamWaitEvent");
    struct event *e = event;
    if (flags > 1) return hipErrorInvalidValue;
    if (!e || e->magic != M_EVENT) return hipErrorInvalidHandle;
    struct stream *wait = S(stream), *es = e->cap_stream && e->cap_stream->magic == M_STREAM ? e->cap_stream : NULL;
    if (!es) return hipSuccess;
    if (event_captured(es, e)) {
        if (!wait) return hipErrorInvalidHandle;
        if (!wait->origin && wait != es->parent) {
            wait->graph = es->graph; wait->cap_id = es->cap_id; wait->mode = es->mode; wait->parent = es;
            if (wait->status == CAP_NONE) wait->status = CAP_ACTIVE;
            if (!list_has(es->parallel, es->nparallel, wait) && es->nparallel < MAXDEP) es->parallel[es->nparallel++] = wait;
            LOG("capture_join\tstream=%llu\tjoins=%llu", wait->id, es->id);
        }
        for (int i = 0; i < e->nprev && wait->nlast < MAXDEP; i++) {       /* AddCrossCapturedNode */
            int have = 0;
            for (int k = 0; k < wait->nlast; k++) have |= wait->last[k] == e->prev[i];
            if (!have) wait->last[wait->nlast++] = e->prev[i];
        }
        return hipSuccess;
    }
    if (es->status == CAP_ACTIVE) return refused("hipStreamWaitEvent", hipErrorStreamCaptureIsolation, "the event's stream is capturing but the event was not recorded in the capture");
    return hipSuccess;
}
static hipError_t event_check(const char *fn, struct event *e) {
    if (!e || e->magic != M_EVENT) return hipErrorInvalidHandle;
    struct stream *s = e->cap_stream && e->cap_stream->magic == M_STREAM ? e->cap_stream : NULL;
    if (s && s->status == CAP_ACTIVE) {
        s->status = CAP_INVALIDATED;
        return refused(fn, hipErrorCapturedEvent, "the event was recorded in a capture that is open: the capture is invalidated");
    }
    if (capture_ongoing(s)) return refused(fn, hipErrorStreamCaptureUnsupported, "a capture is open: it is invalidated");
    return hipSuccess;
}
HIPAPI hipError_t hipEventSynchronize(void *event) { CALLED("hipEventSynchronize"); return event_check("hipEventSynchronize", event); }
HIPAPI hipError_t hipEventQuery(void *event) { CALLED("hipEventQuery"); return event_check("hipEventQuery", event); }
HIPAPI hipError_t hipEventElapsedTime(float *ms, void *a, void *b) { CALLED("hipEventElapsedTime"); if (ms) *ms = 1.0f; return hipSuccess; }

/* ---- graphs ------------------------------------------------------------------------------- */

HIPAPI hipError_t hipGraphCreate(void **out, unsigned flags) { CALLED("hipGraphCreate");
    if (!out || flags) return hipErrorInvalidValue;
    *out = obj(M_GRAPH, sizeof(struct graph));
    return hipSuccess;
}
HIPAPI hipError_t hipGraphDestroy(void *graph) { CALLED("hipGraphDestroy");
    struct graph *g = graph;
    if (!g) return hipErrorInvalidValue;
    if (g->magic != M_GRAPH) return hipErrorIllegalState;
    return hipSuccess;                  /* an executable made from it may still be launched */
}
HIPAPI hipError_t hipGraphGetNodes(void *graph, void **nodes, size_t *count) { CALLED("hipGraphGetNodes");
    struct graph *g = graph;
    if (!g || g->magic != M_GRAPH || !count) return hipErrorInvalidValue;
    if (!nodes) { *count = (size_t)g->count; return hipSuccess; }
    size_t k = 0;
    for (struct node *n = g->head; n && k < *count; n = n->next) nodes[k++] = n;
    *count = k;
    return hipSuccess;
}
HIPAPI hipError_t hipGraphInstantiateWithFlags(void **out, void *graph, unsigned long long flags) { CALLED("hipGraphInstantiateWithFlags");
    struct graph *g = graph;
    if (!out || !g || g->magic != M_GRAPH) return refused("hipGraphInstantiateWithFlags", hipErrorInvalidValue, "not a graph");
    struct gexec *x = obj(M_GEXEC, sizeof *x);
    x->g = g;
    LOG("graph_instantiate\tnodes=%d", g->count);
    *out = x;
    return hipSuccess;
}
HIPAPI hipError_t hipGraphExecDestroy(void *exec) { CALLED("hipGraphExecDestroy"); return exec ? hipSuccess : hipErrorInvalidValue; }
HIPAPI hipError_t hipGraphExecUpdate(void *exec, void *graph, void **error_node, int *result) { CALLED("hipGraphExecUpdate");
    struct gexec *x = exec;
    if (!x || x->magic != M_GEXEC || !graph) return hipErrorInvalidValue;
    x->g = graph;
    if (result) *result = 0;
    return hipSuccess;
}
HIPAPI hipError_t hipGraphLaunch(void *exec, void *stream) { CALLED("hipGraphLaunch");
    struct gexec *x = exec;
    if (!x || x->magic != M_GEXEC) return refused("hipGraphLaunch", hipErrorInvalidValue, "not an executable graph");
    int kernels = 0, copies = 0;
    for (struct node *n = x->g->head; n; n = n->next) {
        /* capture order: every node comes after the nodes it depends on */
        if (n->kind == 'K') kernels++;
        if (n->kind == 'C') { copies++; if (n->n) memmove(n->dst, n->src, n->n); }
        if (n->kind == 'F') fill(n->dst, n->value, n->n, n->width);
    }
    LOG("graph_launch\tnodes=%d\tkernels=%d\tcopies=%d", x->g->count, kernels, copies);
    return hipSuccess;
}

BOOL WINAPI DllMain(HINSTANCE h, DWORD reason, LPVOID reserved) {
    if (reason == DLL_PROCESS_ATTACH) init_once();
    return TRUE;
}
