/* Drives mockhip's stream-capture and launch rules directly: rules.exe <scenario>.
 * Prints one line per check, "ok ..." or "FAIL ...", and exits 1 if any failed. */
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>

static HMODULE hip;
typedef int (*fn)();
static fn F(const char *name) {
    fn f = (fn)(void *)GetProcAddress(hip, name);
    if (!f) { printf("FAIL no %s\n", name); ExitProcess(2); }
    return f;
}
static int failed;
static void check(const char *what, int got, int want) {
    printf("%s %s: %d%s\n", got == want ? "ok" : "FAIL", what, got, got == want ? "" : " (unexpected)");
    failed |= got != want;
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *scenario = argc > 1 ? argv[1] : "";
    hip = LoadLibraryA("amdhip64_7.dll");
    if (!hip) { printf("FAIL no amdhip64_7.dll\n"); return 2; }
    void *a = 0, *b = 0, *c = 0, *d = 0, *graph = 0, *exec = 0, *ea = 0, *eb = 0, *ec = 0, *ed = 0, *mem = 0, *mem2 = 0;
    int relaxed = 2, status = -1;
    F("hipInit")(0);
    F("hipStreamCreateWithFlags")(&a, 0); F("hipStreamCreateWithFlags")(&b, 0); F("hipStreamCreateWithFlags")(&c, 0);
    F("hipStreamCreateWithFlags")(&d, 0);
    F("hipEventCreateWithFlags")(&ea, 0); F("hipEventCreateWithFlags")(&eb, 0); F("hipEventCreateWithFlags")(&ec, 0);
    F("hipEventCreateWithFlags")(&ed, 0);
    F("hipThreadExchangeStreamCaptureMode")(&relaxed);
    F("hipMalloc")(&mem, (size_t)4096); F("hipMalloc")(&mem2, (size_t)4096);

    if (!strcmp(scenario, "one_stream")) {
        /* a capture of one stream: recorded, ended, launched; nothing runs until the launch */
        memset(mem, 0x11, 64); memset(mem2, 0, 64);
        check("begin", F("hipStreamBeginCapture")(a, 2), 0);
        check("copy is recorded", F("hipMemcpyDtoDAsync")(mem2, mem, (size_t)64, a), 0);
        check("not copied yet", ((unsigned char *)mem2)[0], 0);
        check("fill is recorded", F("hipMemsetD8Async")(mem, 0x22, (size_t)64, a), 0);
        check("record", F("hipEventRecord")(ea, a), 0);
        check("is capturing", (F("hipStreamIsCapturing")(a, &status), status), 1);
        check("end", F("hipStreamEndCapture")(a, &graph), 0);
        check("no longer capturing", (F("hipStreamIsCapturing")(a, &status), status), 0);
        size_t nodes = 0;
        F("hipGraphGetNodes")(graph, NULL, &nodes);
        check("nodes", (int)nodes, 2);
        check("instantiate", F("hipGraphInstantiateWithFlags")(&exec, graph, 0ull), 0);
        check("launch", F("hipGraphLaunch")(exec, a), 0);
        check("copied at the launch", ((unsigned char *)mem2)[0], 0x11);
        check("filled at the launch", ((unsigned char *)mem)[0], 0x22);
    } else if (!strcmp(scenario, "synchronous_copy")) {
        /* hip_internal.hpp CHECK_STREAM_CAPTURING: any synchronous copy while a capture is open */
        check("begin", F("hipStreamBeginCapture")(a, 2), 0);
        check("synchronous copy", F("hipMemcpyDtoD")(mem2, mem, (size_t)64), 906);
        check("the capture is invalidated", (F("hipStreamIsCapturing")(a, &status), status), 2);
        check("a launch into it", F("hipMemcpyDtoDAsync")(mem2, mem, (size_t)64, a), 901);
        check("end", F("hipStreamEndCapture")(a, &graph), 901);
        check("no graph", graph == NULL, 1);
    } else if (!strcmp(scenario, "waits")) {
        /* waiting on the host for something a capture holds */
        check("begin", F("hipStreamBeginCapture")(a, 2), 0);
        check("record", F("hipEventRecord")(ea, a), 0);
        check("synchronize a captured event", F("hipEventSynchronize")(ea), 907);
        check("end", F("hipStreamEndCapture")(a, &graph), 901);
        check("begin again", F("hipStreamBeginCapture")(a, 2), 0);
        check("synchronize the capturing stream", F("hipStreamSynchronize")(a), 900);
        check("end again", F("hipStreamEndCapture")(a, &graph), 901);
        check("begin a third time", F("hipStreamBeginCapture")(a, 2), 0);
        check("device synchronize", F("hipDeviceSynchronize")(), 900);
        check("end a third time", F("hipStreamEndCapture")(a, &graph), 901);
        check("another stream ends it", F("hipStreamEndCapture")(b, &graph), 401);
    } else if (!strcmp(scenario, "modes")) {
        /* allocation during a capture: allowed in relaxed mode only (CHECK_STREAM_CAPTURE_SUPPORTED) */
        void *p = 0;
        int global = 0;
        check("begin (relaxed)", F("hipStreamBeginCapture")(a, 2), 0);
        check("allocate, thread relaxed", F("hipMalloc")(&p, (size_t)64), 0);
        check("end", F("hipStreamEndCapture")(a, &graph), 0);
        F("hipThreadExchangeStreamCaptureMode")(&global);
        check("begin (global)", F("hipStreamBeginCapture")(a, 0), 0);
        check("allocate, thread global", F("hipMalloc")(&p, (size_t)64), 900);
        check("end", F("hipStreamEndCapture")(a, &graph), 901);
    } else if (!strcmp(scenario, "fork_join")) {
        /* b joins a's capture by waiting for a's event, and a waits for b's: ends with one leaf */
        check("begin", F("hipStreamBeginCapture")(a, 2), 0);
        F("hipMemsetD8Async")(mem, 1, (size_t)64, a);
        F("hipEventRecord")(ea, a);
        check("b waits for a's event", F("hipStreamWaitEvent")(b, ea, 0), 0);
        check("b is capturing", (F("hipStreamIsCapturing")(b, &status), status), 1);
        F("hipMemsetD8Async")(mem2, 2, (size_t)64, b);
        F("hipEventRecord")(eb, b);
        check("a waits for b's event", F("hipStreamWaitEvent")(a, eb, 0), 0);
        F("hipMemsetD8Async")(mem, 3, (size_t)64, a);
        check("b cannot end it", F("hipStreamEndCapture")(b, &graph), 903);
        check("end", F("hipStreamEndCapture")(a, &graph), 0);
        check("b no longer capturing", (F("hipStreamIsCapturing")(b, &status), status), 0);
    } else if (!strcmp(scenario, "unjoined")) {
        check("begin", F("hipStreamBeginCapture")(a, 2), 0);
        F("hipMemsetD8Async")(mem, 1, (size_t)64, a);
        F("hipEventRecord")(ea, a);
        F("hipStreamWaitEvent")(b, ea, 0);
        F("hipMemsetD8Async")(mem2, 2, (size_t)64, b);
        F("hipMemsetD8Async")(mem, 3, (size_t)64, a);
        check("end with b's work not joined", F("hipStreamEndCapture")(a, &graph), 904);
    } else if (!strcmp(scenario, "cycle")) {
        /* b, c and d join a's capture, then c waits for b's event, d for c's and b for d's. HIP notes
         * each wait on the stream waited for (b: c, c: d, d: b), and Stream::EndCapture follows those
         * notes: b -> c -> d -> b ... The process ends here (87), as amdhip64 ends in a stack overflow.
         * Two streams that wait for each other do not do it: HIP skips the note for a stream that
         * waits for the one it joined through. */
        check("begin", F("hipStreamBeginCapture")(a, 2), 0);
        F("hipMemsetD8Async")(mem, 1, (size_t)64, a);
        F("hipEventRecord")(ea, a);
        F("hipStreamWaitEvent")(b, ea, 0); F("hipStreamWaitEvent")(c, ea, 0); F("hipStreamWaitEvent")(d, ea, 0);
        F("hipMemsetD8Async")(mem2, 2, (size_t)64, b); F("hipEventRecord")(eb, b);
        F("hipMemsetD8Async")(mem2, 3, (size_t)64, c); F("hipEventRecord")(ec, c);
        F("hipMemsetD8Async")(mem2, 4, (size_t)64, d); F("hipEventRecord")(ed, d);
        check("c waits for b's event", F("hipStreamWaitEvent")(c, eb, 0), 0);
        check("d waits for c's event", F("hipStreamWaitEvent")(d, ec, 0), 0);
        check("b waits for d's event", F("hipStreamWaitEvent")(b, ed, 0), 0);
        F("hipMemsetD8Async")(mem2, 5, (size_t)64, b); F("hipEventRecord")(eb, b);
        F("hipStreamWaitEvent")(a, eb, 0); F("hipStreamWaitEvent")(a, ec, 0); F("hipStreamWaitEvent")(a, ed, 0);
        F("hipMemsetD8Async")(mem, 6, (size_t)64, a);
        printf("ending\n"); fflush(stdout);
        F("hipStreamEndCapture")(a, &graph);
        check("returned from the end of a capture whose streams wait in a cycle", 1, 0);
    } else if (!strcmp(scenario, "image")) {
        void *module = 0;
        static const char text[64] = "not a code object";
        check("an image that is not an ELF", F("hipModuleLoadData")(&module, text), 200);
        check("device attribute: shared memory of a block", (F("hipDeviceGetAttribute")(&status, 74, 0), status), 65536);
        check("device attribute: registers of a block", (F("hipDeviceGetAttribute")(&status, 71, 0), status) > 0, 1);
        check("an attribute HIP has no value for", F("hipDeviceGetAttribute")(&status, 21, 0), 1);
    } else {
        printf("FAIL unknown scenario %s\n", scenario);
        return 2;
    }
    return failed;
}
