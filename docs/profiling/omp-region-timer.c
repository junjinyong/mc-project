#define _GNU_SOURCE
#include <dlfcn.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

/* Standalone profiler for the starter's single rank-0 OpenMP caller. */
typedef void (*worker_fn)(void *);
typedef void (*parallel_fn)(worker_fn, void *, unsigned, unsigned);
static parallel_fn libgomp_parallel;
static struct region {
    worker_fn worker;
    uintptr_t offset;
    uint64_t ns;
    unsigned long calls;
} regions[32];
static unsigned used;
static uint64_t first_start, last_report, last_end;

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

static void report(uint64_t end) {
    fprintf(stderr, "OMP_WINDOW elapsed_ms=%.3f", (end - first_start) / 1e6);
    for (unsigned i = 0; i < used; ++i)
        fprintf(stderr, " 0x%" PRIxPTR "=%lu/%.3fms", regions[i].offset,
                regions[i].calls, regions[i].ns / 1e6);
    fputc('\n', stderr);
}

void GOMP_parallel(worker_fn worker, void *arg, unsigned threads, unsigned flags) {
    if (!libgomp_parallel)
        libgomp_parallel = (parallel_fn)dlsym(RTLD_NEXT, "GOMP_parallel");
    unsigned index = 0;
    while (index < used && regions[index].worker != worker) ++index;
    if (index == used && used < 32) {
        Dl_info symbol;
        dladdr((void *)worker, &symbol);
        regions[index].worker = worker;
        regions[index].offset = (uintptr_t)worker - (uintptr_t)symbol.dli_fbase;
        ++used;
    }
    uint64_t start = now_ns();
    if (!first_start) first_start = last_report = start;
    libgomp_parallel(worker, arg, threads, flags);
    uint64_t end = now_ns();
    last_end = end;
    if (index < used) {
        regions[index].calls++;
        regions[index].ns += end - start;
    }
    if (end - last_report > 5000000000ULL) {
        report(end);
        last_report = end;
    }
}
__attribute__((destructor)) static void finish(void) {
    if (first_start) report(last_end);
}
