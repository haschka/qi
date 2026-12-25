/* util.c - time, logging, aligned memory, environment, the thread pool */
#define _GNU_SOURCE
#include "qi.h"

#include <errno.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <immintrin.h>

double qi_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

void (*qi_log_hook)(const char *line);
void (*qi_phase_hook)(const char *phase);

void qi_log(const char *fmt, ...) {
    va_list ap;
    char line[1024];
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    /* lines carry strings from requests: no control bytes reach a terminal */
    for (char *c = line; *c; c++)
        if ((unsigned char)*c < 0x20 || *c == 0x7f)
            *c = ' ';
    void (*hook)(const char *) = __atomic_load_n(&qi_log_hook, __ATOMIC_ACQUIRE);
    if (hook) {
        hook(line);
        return;
    }
    fprintf(stderr, "qi: %s\n", line);
}

void qi_die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("qi: fatal: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

/* Big buffers come from mmap so that they can be advised onto huge pages: the DiT's
 * weights are 7 GB of int8 walked in long runs, and 4 KiB pages would cost a TLB miss
 * every 4 KiB. A small header keeps the mapping length for qi_free. */
void *qi_alloc(size_t bytes) {
    size_t total = bytes + 64;
    if (total < (1u << 20)) {
        void *p = NULL;
        if (posix_memalign(&p, 64, total))
            qi_die("out of memory (%zu bytes)", bytes);
        memset(p, 0, total);
        ((size_t *)p)[0] = 0;
        return (char *)p + 64;
    }
    size_t len = (total + (2u << 20) - 1) & ~((size_t)(2u << 20) - 1);
    void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        qi_die("out of memory (%zu bytes)", bytes);
    madvise(p, len, MADV_HUGEPAGE);
    ((size_t *)p)[0] = len;
    return (char *)p + 64;
}

void qi_free(void *q) {
    if (!q)
        return;
    char *p = (char *)q - 64;
    size_t len = ((size_t *)p)[0];
    if (len)
        munmap(p, len);
    else
        free(p);
}

int qi_env_int(const char *name, int def) {
    const char *v = getenv(name);
    return v && *v ? atoi(v) : def;
}

const char *qi_env_str(const char *name, const char *def) {
    const char *v = getenv(name);
    return v && *v ? v : def;
}

float qi_f16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

/* ------------------------------------------------------------------ pool */

#define QI_MAXT 64

static struct {
    int n;
    pthread_t th[QI_MAXT];
    int cpu[QI_MAXT];
    _Atomic uint32_t gen;      /* bumped per job; futex word */
    _Atomic long cursor;
    _Atomic int done;          /* workers finished with the current job */
    long count;
    qi_task_fn fn;
    void *ctx;
    _Atomic int sleepers;
} P;

static int fast_cpu[QI_MAXT];
static cpu_set_t caller_set;   /* qi_pool_init's caller's cpus before it was pinned */
static int caller_set_ok;

static void futex_wait(_Atomic uint32_t *addr, uint32_t val) {
    syscall(SYS_futex, addr, FUTEX_WAIT_PRIVATE, val, NULL, NULL, 0);
}
static void futex_wake(_Atomic uint32_t *addr) {
    syscall(SYS_futex, addr, FUTEX_WAKE_PRIVATE, INT32_MAX, NULL, NULL, 0);
}

static void pin(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

static void run_items(int tid) {
    for (;;) {
        long i = atomic_fetch_add_explicit(&P.cursor, 1, memory_order_relaxed);
        if (i >= P.count)
            break;
        P.fn(P.ctx, i, tid);
    }
}

static void *worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    pin(P.cpu[tid]);
    uint32_t seen = 0;
    for (;;) {
        /* spin a while (a generation is a few hundred microseconds apart while sampling),
         * then sleep on the futex */
        uint32_t g;
        long spins = 0;
        while ((g = atomic_load_explicit(&P.gen, memory_order_acquire)) == seen) {
            if (++spins < 200000) {
                _mm_pause();
            } else {
                atomic_fetch_add(&P.sleepers, 1);
                futex_wait(&P.gen, seen);
                atomic_fetch_sub(&P.sleepers, 1);
                spins = 0;
            }
        }
        seen = g;
        run_items(tid);
        atomic_fetch_add_explicit(&P.done, 1, memory_order_acq_rel);
    }
    return NULL;
}

static int detect_fast(int cpu) {
    char path[128];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    FILE *f = fopen(path, "r");
    long khz = 0;
    if (f) {
        if (fscanf(f, "%ld", &khz) != 1)
            khz = 0;
        fclose(f);
    }
    return khz;
}

void qi_pool_init(int n) {
    if (P.n)
        return;
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0)
        n = qi_env_int("QI_THREADS", (int)online);
    if (n > QI_MAXT)
        n = QI_MAXT;
    if (n > online)
        n = (int)online;
    long maxk = 0, k[QI_MAXT];
    for (int i = 0; i < n; i++) {
        P.cpu[i] = i;
        k[i] = detect_fast(i);
        if (k[i] > maxk)
            maxk = k[i];
    }
    for (int i = 0; i < n; i++)
        fast_cpu[i] = k[i] >= maxk;
    caller_set_ok = !pthread_getaffinity_np(pthread_self(), sizeof caller_set, &caller_set);
    pin(P.cpu[0]);
    int made = 1;
    for (int i = 1; i < n; i++, made++)
        if (pthread_create(&P.th[i], NULL, worker, (void *)(intptr_t)i)) {
            qi_log("pool: %d threads instead of %d (cannot start more)", made, n);
            break;
        }
    /* the done-counter waits for exactly the workers that exist */
    P.n = made;
}

void qi_pool_unpin(void) {
    if (caller_set_ok)
        pthread_setaffinity_np(pthread_self(), sizeof caller_set, &caller_set);
}

void qi_pool_pin0(void) {
    if (P.n)
        pin(P.cpu[0]);
}

int qi_pool_size(void) { return P.n ? P.n : 1; }
int qi_cpu_is_fast(int tid) { return fast_cpu[tid]; }

void qi_pool_for(long n, qi_task_fn fn, void *ctx) {
    if (n <= 0)
        return;
    if (P.n <= 1 || n == 1) {
        for (long i = 0; i < n; i++)
            fn(ctx, i, 0);
        return;
    }
    P.fn = fn;
    P.ctx = ctx;
    P.count = n;
    atomic_store_explicit(&P.cursor, 0, memory_order_relaxed);
    atomic_store_explicit(&P.done, 0, memory_order_relaxed);
    /* seq_cst: the bump and the sleepers load below must not reorder (a store-buffer
     * pattern with the worker's sleepers++ / futex_wait), or a worker sleeps through a job */
    atomic_fetch_add_explicit(&P.gen, 1, memory_order_seq_cst);
    if (atomic_load(&P.sleepers))
        futex_wake(&P.gen);
    run_items(0);
    while (atomic_load_explicit(&P.done, memory_order_acquire) < P.n - 1)
        _mm_pause();
}
