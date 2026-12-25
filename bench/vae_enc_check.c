/* vae_enc_check - the VAE encoder against the reference's dumps.
 *   qi-vae-enc-check <vae.safetensors> <dumpdir> [time_size]
 * Reads vae.enc.in (the RGBA image in [-1,1]), runs qi_vae_encode, and compares with
 * vae.enc.dit (the reference latent in DiT space, (mu - mean) / std of vae.enc.out). With time_size (e.g. 1024) it also times an encode of the input resized to that
 * size (nearest). */
#include "vae.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int maybe(const char *dir, const char *name, qi_dump *d) {
    char p[1024];
    snprintf(p, sizeof p, "%s/%s.bin", dir, name);
    return qi_dump_read(p, d) == 0;
}

static void cmp(const char *what, const float *a, const float *ref, long n, int C) {
    double e2 = 0, s2 = 0, mx = 0, mref = 0;
    for (long i = 0; i < n; i++) {
        double d = (double)a[i] - ref[i];
        e2 += d * d;
        s2 += (double)ref[i] * ref[i];
        if (fabs(d) > mx)
            mx = fabs(d);
        if (fabs(ref[i]) > mref)
            mref = fabs(ref[i]);
    }
    printf("%-28s rel-rms %.3e, max|d| %.4g (max|ref| %.3g, rms ref %.3g)\n", what, sqrt(e2 / s2), mx, mref,
           sqrt(s2 / n));
    /* the worst channel */
    long P = n / C;
    double worst = 0;
    int wc = 0;
    for (int c = 0; c < C; c++) {
        double ce = 0, cs = 0;
        for (long p = 0; p < P; p++) {
            double d = (double)a[c * P + p] - ref[c * P + p];
            ce += d * d;
            cs += (double)ref[c * P + p] * ref[c * P + p];
        }
        if (sqrt(ce / cs) > worst) {
            worst = sqrt(ce / cs);
            wc = c;
        }
    }
    printf("%-28s worst channel %d: rel-rms %.3e\n", "", wc, worst);
}

int main(int argc, char **argv) {
    if (argc < 3)
        qi_die("usage: qi-vae-enc-check <vae.safetensors> <dumpdir> [time_size]");
    qi_pool_init(0);
    qi_dump in, dit;
    if (!maybe(argv[2], "vae.enc.in", &in))
        qi_die("cannot read %s/vae.enc.in.bin", argv[2]);
    int W = (int)in.ne[0], H = (int)in.ne[1];
    if (in.ne[2] != 4)
        qi_die("vae.enc.in has %lld channels, expected 4", (long long)in.ne[2]);
    const float *rgba = in.data;
    {
        long P = (long)W * H;
        double amin = 1e9, amax = -1e9, lo = 1e9, hi = -1e9;
        for (long p = 0; p < P; p++) {
            amin = fmin(amin, rgba[3 * P + p]);
            amax = fmax(amax, rgba[3 * P + p]);
        }
        for (long i = 0; i < 3 * P; i++) {
            lo = fmin(lo, rgba[i]);
            hi = fmax(hi, rgba[i]);
        }
        printf("input %dx%d: rgb in [%.3f, %.3f], alpha in [%.3f, %.3f]\n", W, H, lo, hi, amin, amax);
    }
    int have_dit = maybe(argv[2], "vae.enc.dit", &dit);
    qi_vae *v = qi_vae_open(argv[1]);
    int h = H / 16, w = W / 16;
    long n = 64l * h * w;
    float *lat = malloc(sizeof(float) * n);
    qi_vae_encode(v, rgba, H, W, lat); /* loads the weights */
    double t0 = qi_now();
    qi_vae_encode(v, rgba, H, W, lat);
    printf("encode %dx%d: %.3f s\n", W, H, qi_now() - t0);
    {
        char p[1024];
        snprintf(p, sizeof p, "%s/qi.vae.enc.dit.bin", argv[2]);
        int64_t ne[4] = {w, h, 64, 1};
        qi_dump_write(p, lat, n, 4, ne);
    }
    if (have_dit) {
        if (dit.n != n)
            qi_die("vae.enc.dit has %ld values, expected %ld", dit.n, n);
        cmp("DiT space vs enc.dit", lat, dit.data, n, 64);
    } else {
        printf("no vae.enc.dit in %s: timing only\n", argv[2]);
    }
    if (argc > 3) {
        int S = atoi(argv[3]);
        if (S % 32)
            qi_die("time_size must be a multiple of 32");
        long PS = (long)S * S, P = (long)W * H;
        float *big = malloc(sizeof(float) * 4 * PS);
        for (int c = 0; c < 4; c++)
            for (int y = 0; y < S; y++)
                for (int x = 0; x < S; x++)
                    big[c * PS + (long)y * S + x] = rgba[c * P + (long)(y * H / S) * W + x * W / S];
        float *bl = malloc(sizeof(float) * 64 * (PS / 256));
        t0 = qi_now();
        qi_vae_encode(v, big, S, S, bl);
        printf("encode %dx%d: %.3f s\n", S, S, qi_now() - t0);
        free(bl);
        free(big);
    }
    return 0;
}
