/* bench_attn - the int8 attention at a 1024x1024 image's shape: rate and accuracy.
 *   qi-bench-attn [nq] [n0] [reps]
 * Random q/k/v with a few large dims and an attention-sink key in the prefix; accuracy is
 * checked against exact fp32 attention on sampled (head, query) rows. */
#include "attn8.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define D 4096
#define HD 128

static float frand(unsigned *s) {
    *s = *s * 1664525u + 1013904223u;
    return ((*s >> 8) / 16777216.f) * 2.f - 1.f;
}

int main(int argc, char **argv) {
    long nq = argc > 1 ? atol(argv[1]) : 4096, n0 = argc > 2 ? atol(argv[2]) : 20;
    int reps = argc > 3 ? atoi(argv[3]) : 3;
    qi_pool_init(0);
    unsigned seed = 3;
    float *q = qi_alloc(sizeof(float) * nq * D), *k1 = qi_alloc(sizeof(float) * nq * D), *v1 = qi_alloc(sizeof(float) * nq * D);
    float *k0 = qi_alloc(sizeof(float) * (n0 + 1) * D), *v0 = qi_alloc(sizeof(float) * (n0 + 1) * D);
    float *o = qi_alloc(sizeof(float) * nq * D);
    for (long i = 0; i < nq * D; i++) {
        q[i] = frand(&seed) * (i % 128 == 5 ? 6.f : 2.f);
        k1[i] = frand(&seed) * (i % 128 == 5 ? 6.f : 2.f) + 0.5f;
        v1[i] = frand(&seed);
    }
    for (long i = 0; i < n0 * D; i++) {
        k0[i] = frand(&seed) * 2.f;
        v0[i] = frand(&seed) * 0.05f;
    }
    /* a sink: prefix key 0 aligned with every query's large dim */
    for (int h = 0; h < 32 && n0; h++)
        k0[h * HD + 5] = 40.f;
    qi_attn8(32, D, q, nq, k0, v0, n0, NULL, 0, k1, v1, nq, o);
    qi_attn8_prep_s = qi_attn8_sweep_s = 0;
    double best = 1e9;
    for (int r = 0; r < reps; r++) {
        double t0 = qi_now();
        qi_attn8(32, D, q, nq, k0, v0, n0, NULL, 0, k1, v1, nq, o);
        double dt = qi_now() - t0;
        if (dt < best)
            best = dt;
    }
    double mac = 2.0 * nq * (nq + n0) * HD * 32;
    printf("attention nq=%ld nk=%ld x 32 heads: %.1f ms (%.2f TMAC/s); a 1024x1024 cfg step runs this 64 times: %.2f s\n",
           nq, nq + n0, best * 1e3, mac / best / 1e12, best * 64);
    printf("  per call: preparation %.1f ms, sweep %.1f ms\n", qi_attn8_prep_s / reps * 1e3, qi_attn8_sweep_s / reps * 1e3);
    /* accuracy on sampled rows */
    double e2 = 0, s2 = 0;
    float *s = malloc(sizeof(float) * (nq + n0));
    for (int smp = 0; smp < 64; smp++) {
        int h = smp % 32;
        long i = (smp * 977) % nq;
        const float *qr = q + i * D + h * HD;
        float mx = -INFINITY;
        for (long j = 0; j < n0 + nq; j++) {
            const float *kr = j < n0 ? k0 + j * D + h * HD : k1 + (j - n0) * D + h * HD;
            double d = 0;
            for (int e = 0; e < HD; e++)
                d += (double)qr[e] * kr[e];
            s[j] = (float)(d / sqrt(128.0));
            if (s[j] > mx)
                mx = s[j];
        }
        double l = 0, ref[HD] = {0};
        for (long j = 0; j < n0 + nq; j++) {
            double p = exp(s[j] - mx);
            l += p;
            const float *vr = j < n0 ? v0 + j * D + h * HD : v1 + (j - n0) * D + h * HD;
            for (int e = 0; e < HD; e++)
                ref[e] += p * vr[e];
        }
        for (int e = 0; e < HD; e++) {
            double r = ref[e] / l, d = o[i * D + h * HD + e] - r;
            e2 += d * d;
            s2 += r * r;
        }
    }
    printf("accuracy vs exact fp32 on 64 sampled rows: rel-rms %.5f\n", sqrt(e2 / s2));
    return 0;
}
