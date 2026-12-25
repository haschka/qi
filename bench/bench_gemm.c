/* bench_gemm - the int8 GEMM against its scalar reference, then its rate at the DiT's shapes.
 *   qi-bench-gemm [reps]        QI_THREADS, QI_GEMM_RB/TB/SB override the tiling */
#include "qi.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float frand(unsigned *s) {
    *s = *s * 1664525u + 1013904223u;
    return ((*s >> 8) / 16777216.f) * 2.f - 1.f;
}

static void check_glu(long N, long K, long T) {
    unsigned seed = 9;
    float *W = malloc(sizeof(float) * N * K), *X = malloc(sizeof(float) * T * K);
    for (long i = 0; i < N * K; i++)
        W[i] = frand(&seed);
    for (long i = 0; i < T * K; i++)
        X[i] = frand(&seed);
    qi_w8 w;
    qi_w8_from_f32(&w, W, N, K);
    w.glu = 1;
    qi_a8 a = {0};
    qi_a8_quant(&a, X, K, T, K);
    float *y = calloc(T * N, sizeof(float)), *r = calloc(T * N, sizeof(float));
    qi_gemm(&w, &a, y, N / 2);
    qi_gemm_ref(&w, &a, r, N);
    double mx = 0, mr = 0;
    for (long t = 0; t < T; t++)
        for (long n = 0; n < N / 2; n++) {
            double d = fabs(y[t * (N / 2) + n] - r[t * N + n]);
            if (d > mx)
                mx = d;
            if (fabs(r[t * N + n]) > mr)
                mr = fabs(r[t * N + n]);
        }
    printf("check glu N=%ld K=%ld T=%ld: kernel vs reference max|d| %.3g (of %.3g)\n", N, K, T, mx, mr);
    qi_w8_free(&w);
    qi_a8_free(&a);
    free(W); free(X); free(y); free(r);
}

static void check(long N, long K, long T) {
    unsigned seed = 7;
    float *W = malloc(sizeof(float) * N * K), *X = malloc(sizeof(float) * T * K);
    for (long i = 0; i < N * K; i++)
        W[i] = frand(&seed) * (i % 97 == 0 ? 8.f : 1.f);
    for (long i = 0; i < T * K; i++)
        X[i] = frand(&seed) * (i % 89 == 0 ? 10.f : 1.f);
    qi_w8 w;
    qi_w8_from_f32(&w, W, N, K);
    qi_a8 a = {0};
    qi_a8_quant(&a, X, K, T, K);
    long Np = (N + 15) & ~15L;
    float *y = calloc(T * Np, sizeof(float)), *r = calloc(T * Np, sizeof(float));
    qi_gemm(&w, &a, y, Np);
    qi_gemm_ref(&w, &a, r, Np);
    double maxd = 0, maxr = 0, e2 = 0, s2 = 0;
    for (long t = 0; t < T; t++)
        for (long n = 0; n < N; n++) {
            double d = fabs(y[t * Np + n] - r[t * Np + n]);
            if (d > maxd)
                maxd = d;
            if (fabs(r[t * Np + n]) > maxr)
                maxr = fabs(r[t * Np + n]);
            /* against the float product */
            double ex = 0;
            for (long k = 0; k < K; k++)
                ex += (double)W[n * K + k] * X[t * K + k];
            e2 += (y[t * Np + n] - ex) * (y[t * Np + n] - ex);
            s2 += ex * ex;
        }
    printf("check N=%ld K=%ld T=%ld: kernel vs int reference max|d| %.3g (of %.3g); vs float product rel-rms %.4f\n",
           N, K, T, maxd, maxr, sqrt(e2 / s2));
    qi_w8_free(&w);
    qi_a8_free(&a);
    free(W); free(X); free(y); free(r);
}

static void rate(const char *name, long N, long K, long T, int reps) {
    unsigned seed = 11;
    float *W = malloc(sizeof(float) * N * K);
    for (long i = 0; i < N * K; i++)
        W[i] = frand(&seed);
    float *X = malloc(sizeof(float) * T * K);
    for (long i = 0; i < T * K; i++)
        X[i] = frand(&seed);
    qi_w8 w;
    qi_w8_from_f32(&w, W, N, K);
    free(W);
    qi_a8 a = {0};
    qi_a8_quant(&a, X, K, T, K);
    float *y = qi_alloc(sizeof(float) * T * N);
    qi_gemm(&w, &a, y, N); /* warm */
    double best = 1e9, sum = 0;
    for (int i = 0; i < reps; i++) {
        double t0 = qi_now();
        qi_gemm(&w, &a, y, N);
        double dt = qi_now() - t0;
        sum += dt;
        if (dt < best)
            best = dt;
    }
    double t0 = qi_now();
    for (int i = 0; i < reps; i++)
        qi_a8_quant(&a, X, K, T, K);
    double qt = (qi_now() - t0) / reps;
    double mac = (double)N * K * T;
    printf("%-10s N=%5ld K=%5ld T=%5ld: best %7.2f ms (%.2f TMAC/s)  mean %.2f TMAC/s  quant %.2f ms\n", name, N, K, T,
           best * 1e3, mac / best / 1e12, mac / (sum / reps) / 1e12, qt * 1e3);
    qi_w8_free(&w);
    qi_a8_free(&a);
    qi_free(y);
    free(X);
}

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 5;
    qi_pool_init(0);
    printf("pool: %d threads\n", qi_pool_size());
    check(48, 512, 13);
    check(40, 768, 7);
    check_glu(64, 512, 11);
    long T = qi_env_int("QI_BENCH_T", 4096);
    rate("qkv/out", 4096, 4096, T, reps);
    rate("gate_up", 24576, 4096, T, reps);
    rate("mlp.out", 4096, 12288, T, reps);
    return 0;
}
