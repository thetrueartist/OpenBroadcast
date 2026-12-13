/* Runs one kernel of a PTX (or any) module through the CUDA driver next to it, from a small spec:
 *   module <file> / kernel <name> / grid x y z / block x y z / smem n
 *   buf <in file> <bytes> <out file or ->     (a device buffer, passed as a pointer)
 *   scalar <hex bytes>                         (passed by value)
 * Arguments are passed in the order of the buf and scalar lines. */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
typedef int (*f_t)();
static HMODULE drv;
static f_t F(const char *n) { f_t f = (f_t)(void *)GetProcAddress(drv, n); if (!f) { printf("error no %s\n", n); exit(2); } return f; }
#define CK(step, call) do { int r_ = (call); if (r_) { printf("error %d at %s\n", r_, step); fflush(stdout); return 1; } } while (0)
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *sp = fopen(argv[1], "r");
    if (!sp) { printf("error spec\n"); return 2; }
    drv = LoadLibraryA("nvcuda.dll");
    if (!drv) { printf("error no driver\n"); return 2; }
    int dev = 0; void *ctx = 0, *mod = 0, *fn = 0;
    CK("cuInit", F("cuInit")(0));
    CK("cuDeviceGet", F("cuDeviceGet")(&dev, 0));
    CK("cuCtxCreate", F("cuCtxCreate_v2")(&ctx, 0, dev));
    static char line[65536], kernel[2048] = "", a[32768], b[4096];
    unsigned grid[3] = {1, 1, 1}, block[3] = {1, 1, 1}, smem = 0;
    void *params[128]; int np = 0;
    unsigned long long mapbase = 0;
    static struct { void *p; size_t n; char out[4096]; } maps[256]; int nm = 0;
    struct { unsigned long long ptr; size_t n; char out[4096]; } bufs[128]; int nb = 0;
    static unsigned char scal[128][8192];
    while (fgets(line, sizeof line, sp)) {
        size_t n = 0;
        if (sscanf(line, "module %4095s", a) == 1) {
            FILE *f = fopen(a, "rb"); if (!f) { printf("error module file\n"); return 2; }
            fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
            char *img = calloc(1, (size_t)sz + 1); fread(img, 1, (size_t)sz, f); fclose(f);
            CK("cuModuleLoadData", F("cuModuleLoadData")(&mod, img));
        } else if (sscanf(line, "kernel %2047s", kernel) == 1) {
            CK("cuModuleGetFunction", F("cuModuleGetFunction")(&fn, mod, kernel));
        } else if (sscanf(line, "grid %u %u %u", &grid[0], &grid[1], &grid[2]) == 3) {
        } else if (sscanf(line, "block %u %u %u", &block[0], &block[1], &block[2]) == 3) {
        } else if (sscanf(line, "smem %u", &smem) == 1) {
        } else if (sscanf(line, "buf %4095s %zu %4095s", a, &n, b) == 3) {
            CK("cuMemAlloc", F("cuMemAlloc_v2")(&bufs[nb].ptr, n ? n : 1));
            void *host = calloc(1, n ? n : 1);
            FILE *f = fopen(a, "rb"); if (f) { fread(host, 1, n, f); fclose(f); }
            CK("cuMemcpyHtoD", F("cuMemcpyHtoD_v2")(bufs[nb].ptr, host, n));
            free(host);
            bufs[nb].n = n; strcpy(bufs[nb].out, b);
            params[np++] = &bufs[nb].ptr; nb++;
        } else if (sscanf(line, "map %llx %zu %4095s %4095s", &mapbase, &n, a, b) == 4) {
            /* memory at the address it had when a snapshot was taken (the kernel's arguments point into it) */
            size_t body = (n + 65535) / 65536 * 65536;
            void *p = VirtualAlloc((void *)(uintptr_t)mapbase, body, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (!p) { printf("error cannot map %llx (%lu)\n", mapbase, GetLastError()); return 3; }
            FILE *f = fopen(a, "rb"); if (f) { fread(p, 1, n, f); fclose(f); }
            maps[nm].p = p; maps[nm].n = n; strcpy(maps[nm].out, b); nm++;
        } else if (sscanf(line, "scalar %32767s", a) == 1) {
            size_t len = strlen(a) / 2;
            for (size_t i = 0; i < len && i < 8192; i++) { unsigned v; sscanf(a + 2 * i, "%2x", &v); scal[np][i] = (unsigned char)v; }
            params[np] = scal[np]; np++;
        }
    }
    if (smem) { int r = F("cuFuncSetAttribute")(fn, 8, (int)smem); if (r) { printf("error %d at cuFuncSetAttribute\n", r); return 1; } }
    CK("cuLaunchKernel", F("cuLaunchKernel")(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], smem, (void *)0, params, (void *)0));
    CK("cuCtxSynchronize", F("cuCtxSynchronize")());
    for (int i = 0; i < nb; i++) {
        if (!strcmp(bufs[i].out, "-")) continue;
        void *host = malloc(bufs[i].n ? bufs[i].n : 1);
        CK("cuMemcpyDtoH", F("cuMemcpyDtoH_v2")(host, bufs[i].ptr, bufs[i].n));
        FILE *f = fopen(bufs[i].out, "wb"); fwrite(host, 1, bufs[i].n, f); fclose(f);
    }
    for (int i = 0; i < nm; i++) {
        if (!strcmp(maps[i].out, "-")) continue;
        FILE *f = fopen(maps[i].out, "wb"); fwrite(maps[i].p, 1, maps[i].n, f); fclose(f);
    }
    printf("ok\n");
    return 0;
}
