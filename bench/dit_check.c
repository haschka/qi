/* dit_check - one DiT call against the reference's dumps.
 *   qi-dit-check <dit.safetensors> <dumpdir> [call ...]    QI_EXACT=1: the bf16 path
 * Each call i reads dit.<i>.x / .t / .ctx and compares with dit.<i>.out; all calls given
 * that share a timestep run batched through one pass. */
#include "dit.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static qi_dump need(const char *dir, int i, const char *what) {
    char p[1024];
    snprintf(p, sizeof p, "%s/dit.%d.%s.bin", dir, i, what);
    qi_dump d;
    if (qi_dump_read(p, &d))
        qi_die("cannot read %s", p);
    return d;
}

static void compare(const char *label, const float *a, const float *ref, long n) {
    double e2 = 0, s2 = 0, mx = 0;
    for (long i = 0; i < n; i++) {
        double d = a[i] - ref[i];
        e2 += d * d;
        s2 += (double)ref[i] * ref[i];
        if (fabs(d) > mx)
            mx = fabs(d);
    }
    printf("%s: rel-rms %.5f  max|d| %.4f  (ref rms %.4f)\n", label, sqrt(e2 / s2), mx, sqrt(s2 / n));
}

int main(int argc, char **argv) {
    if (argc < 3)
        qi_die("usage: qi-dit-check <dit.safetensors> <dumpdir> [call ...]");
    qi_pool_init(0);
    int exact = qi_env_int("QI_EXACT", 0);
    qi_dit *m = qi_dit_open(argv[1], !exact);
    int calls[8], nc = 0;
    for (int i = 3; i < argc && nc < 8; i++)
        calls[nc++] = atoi(argv[i]);
    if (!nc) {
        calls[0] = 0;
        calls[1] = 1;
        nc = 2;
    }
    qi_prefix pre[8];
    const qi_prefix *pp[8];
    const float *lat[8];
    float *out[8];
    qi_dump ref[8];
    int H = 0, W = 0;
    float t = 0;
    for (int c = 0; c < nc; c++) {
        qi_dump x = need(argv[2], calls[c], "x"), ts = need(argv[2], calls[c], "t"), ctx = need(argv[2], calls[c], "ctx");
        ref[c] = need(argv[2], calls[c], "out");
        W = (int)x.ne[0];
        H = (int)x.ne[1];
        t = ((float *)ts.data)[0];
        double t0 = qi_now();
        qi_dit_prefix(m, &pre[c], ctx.data, ctx.ne[1]);
        printf("call %d: t=%.3f, %dx%d latent, prefix %ld tokens in %.2f s\n", calls[c], t, W, H, (long)ctx.ne[1],
               qi_now() - t0);
        pp[c] = &pre[c];
        lat[c] = x.data;
        out[c] = malloc(sizeof(float) * x.n);
    }
    double t0 = qi_now();
    qi_dit_forward(m, nc, lat, pp, H, W, t, out);
    double dt = qi_now() - t0;
    printf("forward of %d x %d tokens: %.2f s (gemm %.2f, attention %.2f)\n", nc, H * W, dt, m->last_gemm, m->last_attn);
    for (int c = 0; c < nc; c++) {
        char lab[64];
        snprintf(lab, sizeof lab, "call %d", calls[c]);
        compare(lab, out[c], ref[c].data, ref[c].n);
        /* the step's velocity is what the sampler uses: compare the difference to x too */
    }
    if (nc >= 2) {
        /* the guided difference cond - uncond, which cfg multiplies */
        long n = ref[0].n;
        float *d = malloc(sizeof(float) * n), *dr = malloc(sizeof(float) * n);
        for (long i = 0; i < n; i++) {
            d[i] = out[0][i] - out[1][i];
            dr[i] = ((float *)ref[0].data)[i] - ((float *)ref[1].data)[i];
        }
        compare("cond-uncond", d, dr, n);
    }
    return 0;
}
