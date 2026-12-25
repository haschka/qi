/* probe_gpu_gemm - qi's int8 GEMM on the integrated GPU, reading the CPU's own packed panels
 * in place (zero-copy host memory), checked against qi_gemm_ref and timed at the DiT's shapes,
 * alone and beside the CPU.
 *
 *   make bin/qi-probe-gpu-gemm && bin/qi-probe-gpu-gemm [T] [reps]
 *
 * The question it answers: does a GPU share of each product beat what the CPU loses to the
 * GPU's power draw (docs/ideas.md §2)? It prints the GPU's rate alone, the CPU's rate alone, and
 * both together on a row split, for the three DiT shapes. */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "qi.h"

#define CK(x)                                                                         \
    do {                                                                              \
        cl_int e_ = (x);                                                              \
        if (e_ != CL_SUCCESS)                                                         \
            qi_die("%s:%d: %s = %d", __FILE__, __LINE__, #x, e_);                     \
    } while (0)

static const char *ksrc =
    "#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
    "/* v2: a work-item owns one 8-row panel and 4 tokens (32 accumulators); a group is 16 panels\n"
    "   (128 rows) by 8 x 4 = 32 tokens; one 256-block of W and A staged in SLM at a time */\n"
    "__kernel __attribute__((reqd_work_group_size(16, 8, 1))) __attribute__((intel_reqd_sub_group_size(8)))\n"
    "void gemm8(__global const uint *W, __global const float *ws, __global const int *wc,\n"
    "           __global const uint *A, __global const float *as, __global float *Y,\n"
    "           int K, int nb, int T, int ldy, int panel0) {\n"
    "  const int lx = get_local_id(0), ly = get_local_id(1), lid = ly * 16 + lx;\n"
    "  const int pg0 = get_group_id(0) * 16 + panel0, tok0 = get_group_id(1) * 32;\n"
    "  __local uint Ws[16 * 512];\n"
    "  __local uint As[32 * 65];\n"
    "  float f[8][4];\n"
    "  for (int a = 0; a < 8; a++) for (int b = 0; b < 4; b++) f[a][b] = 0.f;\n"
    "  const int kw = K / 4;\n"
    "  for (int b = 0; b < nb; b++) {\n"
    "    for (int i = lid; i < 16 * 512; i += 128)\n"
    "      Ws[(i % 512) * 16 + i / 512] = W[((size_t)(pg0 + i / 512) * nb + b) * 512 + i % 512];\n"
    "    for (int i = lid; i < 32 * 64; i += 128) {\n"
    "      int t = i / 64, w = i % 64;\n"
    "      As[t * 65 + w] = A[(size_t)(tok0 + t) * kw + b * 64 + w];\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    int acc[8][4];\n"
    "      __attribute__((opencl_unroll_hint))\n"
    "    for (int a = 0; a < 8; a++) for (int c = 0; c < 4; c++) acc[a][c] = 0;\n"
    "    for (int st = 0; st < 64; st++) {\n"
    "      uint w8[8];\n"
    "      __attribute__((opencl_unroll_hint))\n"
    "      for (int rr = 0; rr < 8; rr++) w8[rr] = Ws[(st * 8 + rr) * 16 + lx];\n"
    "      uint a4[4];\n"
    "      __attribute__((opencl_unroll_hint))\n"
    "      for (int tt = 0; tt < 4; tt++) a4[tt] = As[(ly * 4 + tt) * 65 + st];\n"
    "      __attribute__((opencl_unroll_hint))\n"
    "      for (int rr = 0; rr < 8; rr++)\n"
    "        for (int tt = 0; tt < 4; tt++) acc[rr][tt] += dot_4x8packed_us_int(a4[tt], w8[rr]);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    const size_t si = ((size_t)(pg0 + lx) * nb + b) * 8;\n"
    "      __attribute__((opencl_unroll_hint))\n"
    "    for (int rr = 0; rr < 8; rr++) {\n"
    "      const float sw = ws[si + rr]; const int cw = wc[si + rr];\n"
    "      for (int tt = 0; tt < 4; tt++)\n"
    "        f[rr][tt] += sw * as[(size_t)(tok0 + ly * 4 + tt) * nb + b] * (float)(acc[rr][tt] - cw);\n"
    "    }\n"
    "  }\n"
    "  for (int tt = 0; tt < 4; tt++) {\n"
    "    int t = tok0 + ly * 4 + tt;\n"
    "    if (t < T)\n"
    "      for (int rr = 0; rr < 8; rr++) Y[(size_t)t * ldy + (pg0 + lx) * 8 + rr] = f[rr][tt];\n"
    "  }\n"
    "}\n";

static cl_context ctx;
static cl_command_queue q;
static cl_kernel kern;
static cl_device_id dev;

static cl_mem wrap(void *p, size_t bytes) {
    cl_int e;
    cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, (bytes + 4095) & ~4095ul, p, &e);
    CK(e);
    return m;
}

/* rows [panel0*8, panel1*8) of y = a . w^T on the GPU (async if ev != NULL) */
static void gpu_gemm(const qi_w8 *w, const qi_a8 *a, float *y, long ldy, long panel0, long panel1, cl_mem *bufs,
                     cl_event *ev) {
    int K = (int)w->K, nb = (int)w->nb, T = (int)a->T, ld = (int)ldy, p0 = (int)panel0;
    clSetKernelArg(kern, 0, sizeof(cl_mem), &bufs[0]);
    clSetKernelArg(kern, 1, sizeof(cl_mem), &bufs[1]);
    clSetKernelArg(kern, 2, sizeof(cl_mem), &bufs[2]);
    clSetKernelArg(kern, 3, sizeof(cl_mem), &bufs[3]);
    clSetKernelArg(kern, 4, sizeof(cl_mem), &bufs[4]);
    clSetKernelArg(kern, 5, sizeof(cl_mem), &bufs[5]);
    clSetKernelArg(kern, 6, sizeof(int), &K);
    clSetKernelArg(kern, 7, sizeof(int), &nb);
    clSetKernelArg(kern, 8, sizeof(int), &T);
    clSetKernelArg(kern, 9, sizeof(int), &ld);
    clSetKernelArg(kern, 10, sizeof(int), &p0);
    size_t gs[2] = {(size_t)(panel1 - panel0) / 16 * 16, (size_t)((T + 31) / 32) * 8};
    size_t ls[2] = {16, 8};
    CK(clEnqueueNDRangeKernel(q, kern, 2, NULL, gs, ls, 0, NULL, ev));
    if (!ev)
        clFinish(q);
}

static float frand(unsigned *s) {
    *s = *s * 1664525u + 1013904223u;
    return ((*s >> 8) / 16777216.f) * 2.f - 1.f;
}

typedef struct {
    const qi_w8 *w;
    long N, K, T;
    double t;
} shape;

int main(int argc, char **argv) {
    long T = argc > 1 ? atol(argv[1]) : 4096;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    qi_pool_init(0);
    cl_platform_id pl;
    CK(clGetPlatformIDs(1, &pl, NULL));
    CK(clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &dev, NULL));
    cl_int e;
    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &e);
    CK(e);
    q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &e);
    CK(e);
    cl_program prog = clCreateProgramWithSource(ctx, 1, &ksrc, NULL, &e);
    CK(e);
    if (clBuildProgram(prog, 1, &dev, "-cl-std=CL3.0 -cl-mad-enable", NULL, NULL) != CL_SUCCESS) {
        char log[16384];
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        qi_die("build: %s", log);
    }
    kern = clCreateKernel(prog, "gemm8", &e);
    CK(e);
    static const long shapes[3][2] = {{4096, 4096}, {24576, 4096}, {4096, 12288}};
    static const char *names[3] = {"qkv/out", "gate_up", "mlp.out"};
    for (int si = 0; si < 3; si++) {
        long N = shapes[si][0], K = shapes[si][1];
        unsigned seed = 5;
        float *Wf = malloc(sizeof(float) * N * K), *X = malloc(sizeof(float) * T * K);
        for (long i = 0; i < N * K; i++)
            Wf[i] = frand(&seed);
        for (long i = 0; i < T * K; i++)
            X[i] = frand(&seed);
        qi_w8 w;
        qi_w8_from_f32(&w, Wf, N, K);
        free(Wf);
        qi_a8 a = {0};
        long Tp = (T + 63) / 64 * 64;
        qi_a8_reserve(&a, Tp, K); /* zero rows to a multiple of 64 */
        qi_a8_quant(&a, X, K, T, K);
        a.T = T;
        free(X);
        float *y = qi_alloc(sizeof(float) * Tp * N), *yc = qi_alloc(sizeof(float) * Tp * N);
        cl_mem bufs[6] = {wrap(w.q, (size_t)N * K), wrap(w.s, sizeof(float) * N / 8 * w.nb * 8),
                          wrap(w.c, sizeof(int) * N / 8 * w.nb * 8), wrap(a.q, (size_t)Tp * K),
                          wrap(a.s, sizeof(float) * Tp * w.nb), wrap(y, sizeof(float) * Tp * N)};
        /* correctness on the whole product */
        gpu_gemm(&w, &a, y, N, 0, N / 8, bufs, NULL);
        qi_gemm(&w, &a, yc, N);
        double e2 = 0, s2 = 0;
        for (long i = 0; i < T * N; i++) {
            double d = y[i] - yc[i];
            e2 += d * d;
            s2 += (double)yc[i] * yc[i];
        }
        double mac = (double)N * K * T;
        double tg = 1e9, tc = 1e9;
        for (int r = 0; r < reps; r++) {
            double t0 = qi_now();
            gpu_gemm(&w, &a, y, N, 0, N / 8, bufs, NULL);
            double dt = qi_now() - t0;
            if (dt < tg)
                tg = dt;
        }
        for (int r = 0; r < reps; r++) {
            double t0 = qi_now();
            qi_gemm(&w, &a, yc, N);
            double dt = qi_now() - t0;
            if (dt < tc)
                tc = dt;
        }
        /* split by the measured rates, both devices at once */
        double fg = (1 / tg) / (1 / tg + 1 / tc);
        long pg = (long)(N / 8 * fg) / 16 * 16; /* GPU takes panels [0, pg): groups of 128 rows */
        double tb = 1e9;
        for (int r = 0; r < reps; r++) {
            double t0 = qi_now();
            cl_event ev;
            gpu_gemm(&w, &a, y, N, 0, pg, bufs, &ev);
            clFlush(q);
            qi_gemm_tile(&w, &a, yc, N, pg * 8, N, 0, 0); /* no-op to keep symbols */
            {
                /* the CPU's rows: a view of the matrix from panel pg on */
                qi_w8 wv = w;
                wv.q += (size_t)pg * w.nb * 2048;
                wv.s += (size_t)pg * w.nb * 8;
                wv.c += (size_t)pg * w.nb * 8;
                wv.N = N - pg * 8;
                qi_gemm(&wv, &a, yc + pg * 8, N);
            }
            clWaitForEvents(1, &ev);
            clReleaseEvent(ev);
            double dt = qi_now() - t0;
            if (dt < tb)
                tb = dt;
        }
        printf("%-8s N=%5ld K=%5ld T=%ld: GPU vs CPU rel-rms %.2e | GPU %.2f TMAC/s, CPU %.2f, "
               "both (GPU %.0f%% of rows) %.2f TMAC/s = %.2fx CPU\n",
               names[si], N, K, T, sqrt(e2 / s2), mac / tg / 1e12, mac / tc / 1e12, 100.0 * pg * 8 / N,
               mac / tb / 1e12, tc / tb);
        fflush(stdout);
        for (int i = 0; i < 6; i++)
            clReleaseMemObject(bufs[i]);
        qi_free(y);
        qi_free(yc);
        qi_w8_free(&w);
        qi_a8_free(&a);
    }
    return 0;
}
