/* vae_check - the decoder against the reference's dumps.
 *   qi-vae-check <vae.safetensors> <dumpdir> [steps cfg]
 * The final latent is rebuilt from the last DiT call's dumps (x - sigma * guided v), which
 * also tells whether vae.in is before or after the latents' mean/std. */
#include "vae.h"
#include "sample.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static qi_dump need(const char *dir, const char *name) {
    char p[1024];
    snprintf(p, sizeof p, "%s/%s.bin", dir, name);
    qi_dump d;
    if (qi_dump_read(p, &d))
        qi_die("cannot read %s", p);
    return d;
}

int main(int argc, char **argv) {
    if (argc < 3)
        qi_die("usage: qi-vae-check <vae.safetensors> <dumpdir> [steps cfg]");
    qi_pool_init(0);
    int steps = argc > 3 ? atoi(argv[3]) : 4;
    float cfg = argc > 4 ? (float)atof(argv[4]) : 4.f;
    char nm[64];
    snprintf(nm, sizeof nm, "dit.%d.x", 2 * (steps - 1));
    qi_dump x = need(argv[2], nm);
    snprintf(nm, sizeof nm, "dit.%d.out", 2 * (steps - 1));
    qi_dump c = need(argv[2], nm);
    snprintf(nm, sizeof nm, "dit.%d.out", 2 * (steps - 1) + 1);
    qi_dump u = need(argv[2], nm);
    qi_dump vin = need(argv[2], "vae.in"), vout = need(argv[2], "vae.out");
    int w = (int)x.ne[0], h = (int)x.ne[1];
    float *sig = malloc(sizeof(float) * (steps + 1));
    qi_sigmas(steps, (long)w * h, sig);
    float *lat = malloc(sizeof(float) * x.n);
    double e2 = 0, s2 = 0;
    for (long i = 0; i < x.n; i++) {
        float vc = ((float *)c.data)[i], vu = ((float *)u.data)[i];
        lat[i] = ((float *)x.data)[i] + (sig[steps] - sig[steps - 1]) * (vu + cfg * (vc - vu));
        double d = lat[i] - ((float *)vin.data)[i];
        e2 += d * d;
        s2 += (double)lat[i] * lat[i];
    }
    printf("final latent vs vae.in: rel-rms %.3g (%s)\n", sqrt(e2 / s2), sqrt(e2 / s2) < 1e-3 ? "vae.in is the DiT latent" : "differs: vae.in is after mean/std");
    qi_vae *v = qi_vae_open(argv[1]);
    float *rgba = malloc(sizeof(float) * 4 * 256 * (size_t)w * h);
    double t0 = qi_now();
    qi_vae_decode(v, lat, h, w, rgba);
    printf("decode %dx%d: %.2f s\n", 16 * w, 16 * h, qi_now() - t0);
    {
        char p[1024];
        snprintf(p, sizeof p, "%s/qi.vae.out.bin", argv[2]);
        int64_t ne[4] = {16 * w, 16 * h, 4, 1};
        qi_dump_write(p, rgba, 4l * 256 * w * h, 4, ne);
    }
    long n = vout.n;
    double se = 0, mx = 0, s8 = 0;
    for (long i = 0; i < n; i++) {
        double d = rgba[i] - ((float *)vout.data)[i];
        se += d * d;
        if (fabs(d) > mx)
            mx = fabs(d);
        /* in 8-bit levels */
        int a = (int)lrintf(fminf(fmaxf((rgba[i] + 1) * 127.5f, 0), 255));
        int b = (int)lrintf(fminf(fmaxf((((float *)vout.data)[i] + 1) * 127.5f, 0), 255));
        s8 += (double)(a - b) * (a - b);
    }
    double mse = se / n;
    printf("vs reference: rms %.4g, max|d| %.4g, PSNR %.2f dB (on [-1,1]), 8-bit rms %.3f levels\n", sqrt(mse), mx,
           10 * log10(4.0 / mse), sqrt(s8 / n));
    return 0;
}
