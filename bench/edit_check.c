/* edit_check - the editing path against an sd-cli edit run's dumps (-r image, SD_DUMP_DIR):
 *   qi-edit-check <models dir> <dumpdir> <ref.png> "<prompt>" <W> <H>
 * 1. the reference image fitted as the reference does, through the vision tower: vs vis.0.*
 * 2. the text encoder with that image: vs dit.0.ctx and dit.0.slots
 * 3. the VAE encoder: vs dit.0.ref0
 * 4. one DiT call with the image in its prefix, fed the reference's own ctx/slots/ref latent:
 *    vs dit.0.out */
#include "dit.h"
#include "image.h"
#include "te.h"
#include "vae.h"
#include "vision.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int rd(const char *dir, const char *name, qi_dump *d) {
    char p[1024];
    snprintf(p, sizeof p, "%s/%s.bin", dir, name);
    return qi_dump_read(p, d);
}

static void cmp(const char *label, const float *a, const float *b, long n) {
    double e2 = 0, s2 = 0, mx = 0;
    for (long i = 0; i < n; i++) {
        double d = a[i] - b[i];
        e2 += d * d;
        s2 += (double)b[i] * b[i];
        if (fabs(d) > mx)
            mx = fabs(d);
    }
    printf("%-34s rel-rms %.5f  max|d| %.4g  over %ld\n", label, sqrt(e2 / s2), mx, n);
}

int main(int argc, char **argv) {
    if (argc < 7)
        qi_die("usage: qi-edit-check <models dir> <dumpdir> <ref.png> \"<prompt>\" <W> <H>");
    qi_pool_init(0);
    const char *dir = argv[2];
    char path[1024];
    int W = atoi(argv[5]), H = atoi(argv[6]);
    qi_image src, fit;
    if (qi_image_load(argv[3], &src))
        qi_die("cannot read %s", argv[3]);
    int rw, rh;
    qi_ref_size(src.w, src.h, W, H, &rw, &rh);
    qi_image_resize(&src, rw, rh, &fit);
    printf("reference image %dx%d fitted to %dx%d\n", src.w, src.h, rw, rh);

    /* 1. vision */
    snprintf(path, sizeof path, "%s/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf", argv[1]);
    qi_vision *vis = qi_vision_open(path);
    float *rgb = malloc(sizeof(float) * 3 * rw * rh);
    qi_image_vision_input(&fit, rgb);
    const long n4 = (long)rw * rh / 1024;
    float *emb = malloc(sizeof(float) * n4 * 4096), *deep = malloc(sizeof(float) * 3 * n4 * 4096);
    qi_vision_encode(vis, rgb, rh, rw, emb, deep);
    {
        /* qi's own vision input and outputs, for comparisons with other implementations */
        char pth[1100];
        int64_t ne_in[4] = {rw, rh, 3, 1}, ne_o[2] = {4096, n4};
        snprintf(pth, sizeof pth, "%s/qi.vis.in.bin", dir);
        qi_dump_write(pth, rgb, 3l * rw * rh, 4, ne_in);
        snprintf(pth, sizeof pth, "%s/qi.vis.0.bin", dir);
        qi_dump_write(pth, emb, n4 * 4096, 2, ne_o);
        for (int i = 0; i < 3; i++) {
            snprintf(pth, sizeof pth, "%s/qi.vis.%d.bin", dir, i + 1);
            qi_dump_write(pth, deep + (size_t)i * n4 * 4096, n4 * 4096, 2, ne_o);
        }
    }
    qi_dump v0, meta;
    if (!rd(dir, "vis.0.0", &v0)) {
        if (v0.n != n4 * 4096)
            printf("vision: reference has %ld values, qi %ld\n", v0.n, n4 * 4096);
        else
            cmp("vision embeddings", emb, v0.data, v0.n);
        for (int i = 0; i < 3; i++) {
            char nm[32];
            qi_dump dd;
            snprintf(nm, sizeof nm, "vis.0.%d", i + 1);
            if (!rd(dir, nm, &dd) && dd.n == n4 * 4096) {
                char lab[64];
                snprintf(lab, sizeof lab, "deepstack %d", i);
                cmp(lab, deep + (size_t)i * n4 * 4096, dd.data, dd.n);
            }
        }
    }
    if (!rd(dir, "vis.0.meta", &meta))
        printf("reference vision meta: index %d, grid %dx%d (patches)\n", ((int *)meta.data)[0], ((int *)meta.data)[1],
               ((int *)meta.data)[2]);

    /* 2. text encoder with the image */
    snprintf(path, sizeof path, "%s/Qwen3VL-8B-Instruct-Q8_0.gguf", argv[1]);
    qi_te *te = qi_te_open(path);
    qi_te_image ti = {emb, deep, rh / 32, rw / 32};
    long len;
    int32_t *slots;
    float *ctx = qi_te_encode_img(te, argv[4], 1, &ti, &len, &slots);
    qi_dump rctx, rslots;
    if (!rd(dir, "dit.0.ctx", &rctx)) {
        if (rctx.ne[1] != len)
            printf("conditioning: %ld tokens vs reference %ld\n", len, (long)rctx.ne[1]);
        else
            cmp("conditioning (with image)", ctx, rctx.data, rctx.n);
    }
    if (!rd(dir, "dit.0.slots", &rslots)) {
        int same = rslots.n == len;
        for (long i = 0; same && i < len; i++)
            same = slots[i] == ((int *)rslots.data)[i];
        printf("image slots: %s\n", same ? "identical" : "DIFFERENT");
    }

    /* 3. VAE encoder */
    snprintf(path, sizeof path, "%s/qwen_image_2.1_vae_bf16.safetensors", argv[1]);
    qi_vae *vae = qi_vae_open(path);
    float *rgba = malloc(sizeof(float) * 4 * rw * rh);
    qi_image_vae_input(&fit, rgba);
    float *lat = malloc(sizeof(float) * 64 * (rw / 16) * (rh / 16));
    qi_vae_encode(vae, rgba, rh, rw, lat);
    qi_dump rref;
    if (!rd(dir, "dit.0.ref0", &rref))
        cmp("reference latent", lat, rref.data, rref.n);

    /* 4. one DiT call from the reference's own inputs */
    qi_dump x, t, out;
    if (rd(dir, "dit.0.x", &x) || rd(dir, "dit.0.t", &t) || rd(dir, "dit.0.out", &out) || rd(dir, "dit.0.ref0", &rref))
        return 0;
    snprintf(path, sizeof path, "%s/qwen_image_2.1_bf16.safetensors", argv[1]);
    qi_dit *dit = qi_dit_open(path, !qi_env_int("QI_EXACT", 0));
    qi_prefix pre;
    const float *refs[1] = {rref.data};
    int lh[1] = {(int)rref.ne[1]}, lw[1] = {(int)rref.ne[0]};
    qi_dit_prefix_img(dit, &pre, rctx.data, rctx.ne[1], rslots.data, 1, refs, lh, lw);
    const qi_prefix *pp[1] = {&pre};
    const float *lats[1] = {x.data};
    float *o = malloc(sizeof(float) * x.n);
    float *outs[1] = {o};
    qi_dit_forward(dit, 1, lats, pp, (int)x.ne[1], (int)x.ne[0], ((float *)t.data)[0], outs);
    cmp("DiT call with the image prefix", o, out.data, out.n);
    return 0;
}
