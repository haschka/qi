/* vae.c - the Qwen-Image 2.1 VAE decoder (a Wan 2.2-style causal 3D VAE, run on one frame).
 *
 * On a single frame every temporal piece of the network vanishes: the residual convs have a
 * temporal kernel of one, the time convolutions of the 3D upsamplers are skipped on the first
 * chunk, and the channel-to-space shortcut keeps its last frame. What is left is a 2D decoder:
 *
 *   z * std + mean -> 1x1 conv -> 3x3 conv to 1152 -> res, attention, res ->
 *   5 up blocks (3 residual blocks each; the first four end in nearest-2x + 3x3 conv, plus a
 *   channel-to-space shortcut of the block's input) -> RMS norm, silu, 3x3 conv to RGBA.
 *
 * Activations are pixel-major [H][W][C]. Every conv is one int8 GEMM over an im2col that is
 * gathered and quantized a strip of rows at a time (the 2x upsample is folded into the
 * gather); K is padded to the 256 the quantizer works in. */
#include "vae.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int cin, cout, k;          /* k = 1 or 3 */
    long K, Kp;                /* k*k*cin, padded to 256 */
    qi_w8 w;
    qi_wf wf;
    int f32;                   /* run on the fp32 GEMM */
    float *bias;
} conv;

typedef struct {
    float *g0, *g1;            /* RMS norm gammas */
    conv c0, c1, sc;           /* sc.cout == 0 if absent */
    int cin, cout;
} resblk;

typedef struct {
    resblk r[3];
    int up;                    /* ends in nearest-2x + conv, with a DupUp shortcut */
    conv rs;                   /* the resample conv */
    int ft;                    /* the shortcut's temporal factor */
    int cin, cout;
} upblk;

struct qi_vae {
    qi_file *f;
    conv conv2, conv1;
    resblk m0, m2;
    float *an;                 /* attention norm gamma */
    conv qkv, proj;
    upblk up[5];
    float *hg;
    conv head;
    struct venc *enc;          /* the encoder, loaded on the first qi_vae_encode */
    double t_conv, t_other;
};

static const float lat_mean[64] = {
    0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f, 1.8873f, -1.7177f, -0.6510f,
    0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f, 2.0210f, 0.0472f, 0.9320f, 2.0087f, 2.4954f, -0.1391f,
    -1.4249f, 1.8464f, -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f, -0.0342f,
    -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f, -1.0914f, -1.9435f, -0.2784f, -1.3680f,
    0.4809f, -0.4433f, 0.3764f, 0.5729f, -2.0595f, 1.0960f, -1.3260f, -2.0211f, -5.0179f, 0.5275f, 4.0162f,
    1.8505f, 0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f};
static const float lat_std[64] = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f, 3.0785f, 3.6500f, 3.9308f,
    3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f, 3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f,
    3.0988f, 4.2489f, 3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f, 3.9037f,
    3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f, 3.5327f, 4.7833f, 3.1286f, 4.1819f,
    3.8527f, 3.8312f, 3.5605f, 4.3875f, 3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f,
    3.4959f, 3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f};

/* ------------------------------------------------------------ loading */

static float *load_f32(qi_file *f, const char *name, long *n) {
    const qi_tensor *t = qi_file_need(f, name);
    long cnt = (long)(t->bytes / (t->dtype == QI_F32 ? 4 : 2));
    float *o = malloc(sizeof(float) * cnt);
    for (long i = 0; i < cnt; i++)
        o[i] = t->dtype == QI_F32 ? ((const float *)t->data)[i] : qi_bf16_to_f32(((const uint16_t *)t->data)[i]);
    if (n)
        *n = cnt;
    return o;
}

/* QI_VAE_F32: which stages run their convs in fp32 - "all", "none", or digits of
 * 0 (input conv, middle), 1-5 (the up blocks; 5 includes the head) */
static int f32_stage;
static int f32_tight;          /* fp32 convs pad K to 16 only (the encoder's) */
static int stage_is_f32_env(const char *env, const char *def, int stage) {
    const char *e = qi_env_str(env, def);
    if (!strcmp(e, "all"))
        return 1;
    if (!strcmp(e, "none"))
        return 0;
    return strchr(e, '0' + stage) != NULL;
}
static int stage_is_f32(int stage) {
    return stage_is_f32_env("QI_VAE_F32", "0123", stage); /* docs/ideas.md §3 */
}

/* a conv's weight [O][I][(1)][k][k] -> rows [O][ky][kx][I], padded */
static void conv_init(conv *c, qi_file *f, const char *prefix, int cin, int cout, int k) {
    char nm[256];
    snprintf(nm, sizeof nm, "%s.weight", prefix);
    long n;
    float *w = load_f32(f, nm, &n);
    if (n != (long)cout * cin * k * k)
        qi_die("%s: %ld weights, expected %d x %d x %d x %d", nm, n, cout, cin, k, k);
    snprintf(nm, sizeof nm, "%s.bias", prefix);
    c->bias = load_f32(f, nm, NULL);
    c->cin = cin;
    c->cout = cout;
    c->k = k;
    c->K = (long)k * k * cin;
    c->Kp = (c->K + QI_QB - 1) / QI_QB * QI_QB;
    if (f32_stage && f32_tight) /* the fp32 GEMM takes any K: no need for 256-blocks */
        c->Kp = (c->K + 15) & ~15L;
    float *rows = calloc((size_t)cout * c->Kp, sizeof(float));
    for (int o = 0; o < cout; o++)
        for (int i = 0; i < cin; i++)
            for (int ky = 0; ky < k; ky++)
                for (int kx = 0; kx < k; kx++)
                    rows[(size_t)o * c->Kp + (ky * k + kx) * cin + i] = w[(((size_t)o * cin + i) * k + ky) * k + kx];
    long Np = (cout + 15) & ~15L;
    c->f32 = f32_stage;
    if (c->f32) {
        qi_wf_from_f32(&c->wf, rows, cout, c->Kp);
        c->wf.bias = qi_alloc(sizeof(float) * Np);
        memcpy(c->wf.bias, c->bias, sizeof(float) * cout);
    } else {
        qi_w8_from_f32(&c->w, rows, cout, c->Kp);
        c->w.bias = qi_alloc(sizeof(float) * Np);
        memcpy(c->w.bias, c->bias, sizeof(float) * cout);
    }
    free(rows);
    free(w);
}

static void res_init(resblk *r, qi_file *f, const char *prefix, int cin, int cout) {
    char nm[256];
    r->cin = cin;
    r->cout = cout;
    snprintf(nm, sizeof nm, "%s.residual.0.gamma", prefix);
    r->g0 = load_f32(f, nm, NULL);
    snprintf(nm, sizeof nm, "%s.residual.2", prefix);
    conv_init(&r->c0, f, nm, cin, cout, 3);
    snprintf(nm, sizeof nm, "%s.residual.3.gamma", prefix);
    r->g1 = load_f32(f, nm, NULL);
    snprintf(nm, sizeof nm, "%s.residual.6", prefix);
    conv_init(&r->c1, f, nm, cout, cout, 3);
    r->sc.cout = 0;
    if (cin != cout) {
        snprintf(nm, sizeof nm, "%s.shortcut", prefix);
        conv_init(&r->sc, f, nm, cin, cout, 1);
    }
}

qi_vae *qi_vae_open(const char *path) {
    qi_vae *v = calloc(1, sizeof *v);
    v->f = qi_st_open(path);
    double t0 = qi_now();
    f32_stage = stage_is_f32(0);
    conv_init(&v->conv2, v->f, "conv2", 64, 64, 1);
    conv_init(&v->conv1, v->f, "decoder.conv1", 64, 1152, 3);
    res_init(&v->m0, v->f, "decoder.middle.0", 1152, 1152);
    res_init(&v->m2, v->f, "decoder.middle.2", 1152, 1152);
    v->an = load_f32(v->f, "decoder.middle.1.norm.gamma", NULL);
    conv_init(&v->qkv, v->f, "decoder.middle.1.to_qkv", 1152, 3456, 1);
    conv_init(&v->proj, v->f, "decoder.middle.1.proj", 1152, 1152, 1);
    static const int dims[6] = {1152, 1152, 1152, 576, 288, 144};
    static const int tup[5] = {1, 1, 1, 0, 0};
    char nm[256];
    for (int i = 0; i < 5; i++) {
        upblk *u = &v->up[i];
        f32_stage = stage_is_f32(i + 1);
        u->cin = dims[i];
        u->cout = dims[i + 1];
        u->up = i != 4;
        u->ft = tup[i] ? 2 : 1;
        int cin = dims[i];
        for (int j = 0; j < 3; j++) {
            snprintf(nm, sizeof nm, "decoder.upsamples.%d.upsamples.%d", i, j);
            res_init(&u->r[j], v->f, nm, cin, dims[i + 1]);
            cin = dims[i + 1];
        }
        if (u->up) {
            snprintf(nm, sizeof nm, "decoder.upsamples.%d.upsamples.3.resample.1", i);
            conv_init(&u->rs, v->f, nm, dims[i + 1], dims[i + 1], 3);
        }
    }
    v->hg = load_f32(v->f, "decoder.head.0.gamma", NULL);
    conv_init(&v->head, v->f, "decoder.head.2", 144, 4, 3);
    qi_log("vae: decoder ready in %.1f s", qi_now() - t0);
    return v;
}

/* ------------------------------------------------------------ convolution */

typedef struct {
    const conv *c;
    const float *in;
    int H, W;                  /* output size */
    int up;                    /* 1: input is H/2 x W/2, read nearest; 2: input is 2H x 2W,
                                  read at stride 2 with zeros past the right/bottom edge */
    long p0;                   /* first pixel of the strip */
    long np;
    qi_a8 *a;                  /* quantize into this, or */
    float *fx;                 /* write float rows here */
} gather_ctx;

static void gather_task(void *vctx, long idx, int tid) {
    gather_ctx *g = vctx;
    const conv *c = g->c;
    const int cin = c->cin, k = c->k, r = k / 2;
    const int IH = g->up == 1 ? g->H / 2 : g->up == 2 ? 2 * g->H : g->H;
    const int IW = g->up == 1 ? g->W / 2 : g->up == 2 ? 2 * g->W : g->W;
    float *rowbuf = g->fx ? NULL : malloc(sizeof(float) * c->Kp);
    long t0 = idx * 32, t1 = t0 + 32 < g->np ? t0 + 32 : g->np;
    for (long t = t0; t < t1; t++) {
        float *row = g->fx ? g->fx + t * c->Kp : rowbuf;
        long p = g->p0 + t;
        int y = (int)(p / g->W), x = (int)(p % g->W);
        float *dst = row;
        for (int ky = 0; ky < k; ky++)
            for (int kx = 0; kx < k; kx++, dst += cin) {
                if (g->up == 2) {
                    int yy = 2 * y + ky, xx = 2 * x + kx;
                    if (yy >= IH || xx >= IW)
                        memset(dst, 0, sizeof(float) * cin);
                    else
                        memcpy(dst, g->in + ((size_t)yy * IW + xx) * cin, sizeof(float) * cin);
                    continue;
                }
                int yy = y + ky - r, xx = x + kx - r;
                if (yy < 0 || yy >= g->H || xx < 0 || xx >= g->W) {
                    memset(dst, 0, sizeof(float) * cin);
                    continue;
                }
                if (g->up) {
                    yy >>= 1;
                    xx >>= 1;
                }
                memcpy(dst, g->in + ((size_t)yy * IW + xx) * cin, sizeof(float) * cin);
            }
        memset(row + c->K, 0, sizeof(float) * (c->Kp - c->K));
        if (!g->fx)
            qi_a8_quant_rows(g->a, row - t * c->Kp, c->Kp, t, t + 1);
    }
    free(rowbuf);
}

/* out[H][W][cout] = conv(in) (+ bias); in is [H][W][cin], or [H/2][W/2][cin] when up == 1
 * (nearest 2x upsample), or [2H][2W][cin] when up == 2 (stride 2, padded right/bottom) */
static void conv_fwd(qi_vae *v, const conv *c, const float *in, int H, int W, int up, float *out) {
    double t0 = qi_now();
    const long P = (long)H * W;
    const long Np = (c->cout + 15) & ~15L;
    const int direct = c->k == 1 && !up && c->K == c->Kp;
    qi_a8 a = {0};
    if (c->f32) {
        long strip = (96l << 20) / (4 * c->Kp);
        if (strip < 512)
            strip = 512;
        float *fx = c->k == 1 && !up && c->K == c->Kp ? NULL : qi_alloc(sizeof(float) * strip * c->Kp);
        float *tmp = Np == c->cout ? NULL : qi_alloc(sizeof(float) * strip * Np);
        for (long p0 = 0; p0 < P; p0 += strip) {
            long np = P - p0 < strip ? P - p0 : strip;
            const float *src = in + p0 * c->cin;
            long ld = c->cin;
            if (fx) {
                gather_ctx g = {c, in, H, W, up, p0, np, NULL, fx};
                qi_pool_for((np + 31) / 32, gather_task, &g);
                src = fx;
                ld = c->Kp;
            } else if (c->K != c->Kp) {
                qi_die("vae: 1x1 conv with K %ld not a multiple of 256 on the fp32 path", c->K);
            }
            if (!tmp) {
                qi_gemm_f32(&c->wf, src, ld, np, out + p0 * c->cout, c->cout);
            } else {
                qi_gemm_f32(&c->wf, src, ld, np, tmp, Np);
                for (long p = 0; p < np; p++)
                    memcpy(out + (p0 + p) * c->cout, tmp + p * Np, sizeof(float) * c->cout);
            }
        }
        qi_free(fx);
        qi_free(tmp);
    } else if (direct) {
        qi_a8_quant(&a, in, c->cin, P, c->K);
        if (Np == c->cout) {
            qi_gemm(&c->w, &a, out, c->cout);
        } else {
            float *tmp = qi_alloc(sizeof(float) * P * Np);
            qi_gemm(&c->w, &a, tmp, Np);
            for (long p = 0; p < P; p++)
                memcpy(out + p * c->cout, tmp + p * Np, sizeof(float) * c->cout);
            qi_free(tmp);
        }
    } else {
        /* strips of about 48 MB of int8 im2col */
        long strip = (48l << 20) / c->Kp;
        if (strip < 1024)
            strip = 1024;
        strip = strip / 6 * 6;
        float *tmp = Np == c->cout ? NULL : qi_alloc(sizeof(float) * strip * Np);
        for (long p0 = 0; p0 < P; p0 += strip) {
            long np = P - p0 < strip ? P - p0 : strip;
            qi_a8_reserve(&a, np, c->Kp);
            gather_ctx g = {c, in, H, W, up, p0, np, &a, NULL};
            qi_pool_for((np + 31) / 32, gather_task, &g);
            if (!tmp) {
                qi_gemm(&c->w, &a, out + p0 * c->cout, c->cout);
            } else {
                qi_gemm(&c->w, &a, tmp, Np);
                for (long p = 0; p < np; p++)
                    memcpy(out + (p0 + p) * c->cout, tmp + p * Np, sizeof(float) * c->cout);
            }
        }
        qi_free(tmp);
    }
    qi_a8_free(&a);
    v->t_conv += qi_now() - t0;
}

/* ------------------------------------------------------------ pointwise */

typedef struct {
    const float *x;
    float *y;
    const float *g;
    long P;
    int C;
    int silu;
} norm_ctx;

static void norm_task(void *vctx, long i, int tid) {
    norm_ctx *c = vctx;
    long p0 = i * 64, p1 = p0 + 64 < c->P ? p0 + 64 : c->P;
    for (long p = p0; p < p1; p++) {
        const float *x = c->x + p * c->C;
        float *y = c->y + p * c->C;
        double s2 = 0;
        for (int k = 0; k < c->C; k++)
            s2 += (double)x[k] * x[k];
        float inv = 1.f / sqrtf((float)(s2 / c->C) + 1e-12f);
        for (int k = 0; k < c->C; k++) {
            float v = x[k] * inv * c->g[k];
            y[k] = c->silu ? qi_silu(v) : v;
        }
    }
}

static void rms_silu(const float *x, float *y, const float *g, long P, int C, int silu) {
    norm_ctx c = {x, y, g, P, C, silu};
    qi_pool_for((P + 63) / 64, norm_task, &c);
}

typedef struct {
    float *x;
    const float *y;
    long n;
} add_ctx;

static void add_task(void *vctx, long i, int tid) {
    add_ctx *c = vctx;
    long a = i << 16, b = a + (1 << 16) < c->n ? a + (1 << 16) : c->n;
    for (long k = a; k < b; k++)
        c->x[k] += c->y[k];
}

static void add_inplace(float *x, const float *y, long n) {
    add_ctx c = {x, y, n};
    qi_pool_for((n + 65535) >> 16, add_task, &c);
}

/* ------------------------------------------------------------ blocks */

static float *res_fwd(qi_vae *v, const resblk *r, float *x, int H, int W) {
    long P = (long)H * W;
    float *h = qi_alloc(sizeof(float) * P * r->cout);
    if (r->sc.cout)
        conv_fwd(v, &r->sc, x, H, W, 0, h);
    else
        memcpy(h, x, sizeof(float) * P * r->cout);
    float *t = qi_alloc(sizeof(float) * P * (r->cin > r->cout ? r->cin : r->cout));
    rms_silu(x, t, r->g0, P, r->cin, 1);
    float *u = qi_alloc(sizeof(float) * P * r->cout);
    conv_fwd(v, &r->c0, t, H, W, 0, u);
    rms_silu(u, t, r->g1, P, r->cout, 1);
    conv_fwd(v, &r->c1, t, H, W, 0, u);
    add_inplace(u, h, P * r->cout);
    qi_free(h);
    qi_free(t);
    qi_free(x);
    return u;
}

/* single-head attention over all pixels (dim 1152 in the decoder, 768 in the encoder) */
typedef struct {
    const float *qkv;
    float *o;
    long P;
    int C;
} vatt_ctx;

static void vatt_task(void *vctx, long i, int tid) {
    vatt_ctx *c = vctx;
    const int C = c->C;
    const long P = c->P;
    const float scale = 1.f / sqrtf((float)C);
    float *s = malloc(sizeof(float) * P);
    long q0 = i * 4, q1 = q0 + 4 < P ? q0 + 4 : P;
    for (long q = q0; q < q1; q++) {
        const float *qr = c->qkv + q * 3 * C;
        float mx = -INFINITY;
        for (long k = 0; k < P; k++) {
            const float *kr = c->qkv + k * 3 * C + C;
            float d = 0;
            for (int j = 0; j < C; j++)
                d += qr[j] * kr[j];
            s[k] = d * scale;
            if (s[k] > mx)
                mx = s[k];
        }
        double sum = 0;
        for (long k = 0; k < P; k++) {
            s[k] = expf(s[k] - mx);
            sum += s[k];
        }
        float *o = c->o + q * C;
        memset(o, 0, sizeof(float) * C);
        for (long k = 0; k < P; k++) {
            const float *vr = c->qkv + k * 3 * C + 2 * C;
            float p = s[k];
            for (int j = 0; j < C; j++)
                o[j] += p * vr[j];
        }
        float inv = (float)(1.0 / sum);
        for (int j = 0; j < C; j++)
            o[j] *= inv;
    }
    free(s);
}

static float *attn_fwd(qi_vae *v, const float *an, const conv *cqkv, const conv *cproj, float *x, int H, int W) {
    const long P = (long)H * W;
    const int C = cproj->cout;
    float *t = qi_alloc(sizeof(float) * P * C);
    rms_silu(x, t, an, P, C, 0);
    float *qkv = qi_alloc(sizeof(float) * P * 3 * C);
    conv_fwd(v, cqkv, t, H, W, 0, qkv);
    vatt_ctx c = {qkv, t, P, C};
    double t0 = qi_now();
    qi_pool_for((P + 3) / 4, vatt_task, &c);
    v->t_other += qi_now() - t0;
    float *o = qi_alloc(sizeof(float) * P * C);
    conv_fwd(v, cproj, t, H, W, 0, o);
    add_inplace(o, x, P * C);
    qi_free(qkv);
    qi_free(t);
    qi_free(x);
    return o;
}

/* DupUp3D on one frame: output channel co at (2h+fy, 2w+fx) is input channel
 * ((co*ft + ft-1)*2 + fy)*2 + fx, divided by the repeat count */
static void dupup_add(float *out /* [2H][2W][cout] */, const float *in /* [H][W][cin] */, int H, int W, int cin,
                      int cout, int ft) {
    const int rep = cout * ft * 4 / cin;
    for (int y = 0; y < 2 * H; y++)
        for (int x = 0; x < 2 * W; x++) {
            int fy = y & 1, fx = x & 1;
            const float *src = in + ((size_t)(y >> 1) * W + (x >> 1)) * cin;
            float *dst = out + ((size_t)y * 2 * W + x) * cout;
            for (int co = 0; co < cout; co++)
                dst[co] += src[(((co * ft + ft - 1) * 2 + fy) * 2 + fx) / rep];
        }
}

typedef struct {
    float *out;
    const float *in;
    int H, W, cin, cout, ft;
} dup_ctx;

static void dup_task(void *vctx, long i, int tid) {
    dup_ctx *c = vctx;
    /* one input row -> two output rows */
    const int rep = c->cout * c->ft * 4 / c->cin;
    for (int y = 2 * (int)i; y < 2 * (int)i + 2; y++)
        for (int x = 0; x < 2 * c->W; x++) {
            int fy = y & 1, fx = x & 1;
            const float *src = c->in + ((size_t)(y >> 1) * c->W + (x >> 1)) * c->cin;
            float *dst = c->out + ((size_t)y * 2 * c->W + x) * c->cout;
            for (int co = 0; co < c->cout; co++)
                dst[co] += src[(((co * c->ft + c->ft - 1) * 2 + fy) * 2 + fx) / rep];
        }
}

static float *up_fwd(qi_vae *v, const upblk *u, float *x, int *H, int *W) {
    float *in = NULL;
    long P = (long)*H * *W;
    if (u->up) {
        in = qi_alloc(sizeof(float) * P * u->cin);
        memcpy(in, x, sizeof(float) * P * u->cin);
    }
    for (int j = 0; j < 3; j++)
        x = res_fwd(v, &u->r[j], x, *H, *W);
    if (!u->up)
        return x;
    int H2 = *H * 2, W2 = *W * 2;
    float *y = qi_alloc(sizeof(float) * (size_t)H2 * W2 * u->cout);
    conv_fwd(v, &u->rs, x, H2, W2, 1, y);
    double t0 = qi_now();
    dup_ctx dc = {y, in, *H, *W, u->cin, u->cout, u->ft};
    qi_pool_for(*H, dup_task, &dc);
    (void)dupup_add;
    v->t_other += qi_now() - t0;
    qi_free(in);
    qi_free(x);
    *H = H2;
    *W = W2;
    return y;
}

/* ------------------------------------------------------------ decode */

void qi_vae_decode(qi_vae *v, const float *lat /* [64][h][w] */, int h, int w, float *rgba /* [4][16h][16w] */) {
    double t0 = qi_now();
    v->t_conv = v->t_other = 0;
    long P = (long)h * w;
    float *z = qi_alloc(sizeof(float) * P * 64);
    for (long p = 0; p < P; p++)
        for (int c = 0; c < 64; c++)
            z[p * 64 + c] = lat[c * P + p] * lat_std[c] + lat_mean[c];
    float *x = qi_alloc(sizeof(float) * P * 64);
    conv_fwd(v, &v->conv2, z, h, w, 0, x);
    float *y = qi_alloc(sizeof(float) * P * 1152);
    conv_fwd(v, &v->conv1, x, h, w, 0, y);
    qi_free(x);
    qi_free(z);
    y = res_fwd(v, &v->m0, y, h, w);
    y = attn_fwd(v, v->an, &v->qkv, &v->proj, y, h, w);
    y = res_fwd(v, &v->m2, y, h, w);
    int H = h, W = w;
    for (int i = 0; i < 5; i++)
        y = up_fwd(v, &v->up[i], y, &H, &W);
    long PP = (long)H * W;
    float *t = qi_alloc(sizeof(float) * PP * 144);
    rms_silu(y, t, v->hg, PP, 144, 1);
    float *o = qi_alloc(sizeof(float) * PP * 4);
    conv_fwd(v, &v->head, t, H, W, 0, o);
    for (long p = 0; p < PP; p++)
        for (int c = 0; c < 4; c++)
            rgba[c * PP + p] = o[p * 4 + c];
    qi_free(o);
    qi_free(t);
    qi_free(y);
    qi_log("vae: %dx%d decoded in %.2f s (convs %.2f, attention+shuffle %.2f)", W, H, qi_now() - t0, v->t_conv,
           v->t_other);
}

/* ------------------------------------------------------------ encoder
 *
 * The encoder on one frame (chunk 0 of the reference's causal loop) is a 2D network as well:
 * its residual and head convs have a temporal kernel of one, the time convs of the three
 * downsample3d resamples are skipped on the first chunk (the frame only goes to the cache),
 * and the AvgDown3D shortcut pads time at the front, so of its ft = 2 frames the first is zero:
 *
 *   RGBA -> 3x3 conv to 96 -> 5 down blocks (2 residual blocks each; the first four end in a
 *   stride-2 3x3 conv over the input padded right/bottom, plus an average-pool shortcut of the
 *   block's input) -> res, attention, res -> RMS norm, silu, 3x3 conv to 128 -> 1x1 conv ->
 *   the first 64 channels (the posterior mean) -> (mu - mean) / std. */

typedef struct {
    resblk r[2];
    int down;                  /* ends in a stride-2 conv, with an AvgDown shortcut */
    conv rs;
    int ft;                    /* the shortcut's temporal factor */
    int cin, cout;
} downblk;

struct venc {
    conv conv1;
    downblk d[5];
    resblk m0, m2;
    float *an;
    conv qkv, proj;
    float *hg;
    conv head;
    conv quant;                /* the top-level conv1, 128 -> 128 */
};

/* QI_VAE_ENC_F32: which encoder stages run their convs in fp32 - "all", "none", or digits of
 * 0-4 (the down blocks; 0 includes the input conv), 5 (middle, head, 1x1) */
static int enc_f32(int stage) {
    return stage_is_f32_env("QI_VAE_ENC_F32", "01235", stage); /* measured: see qi-vae-enc-check */
}

static void enc_load(qi_vae *v) {
    double t0 = qi_now();
    struct venc *e = calloc(1, sizeof *e);
    static const int dims[6] = {96, 96, 192, 384, 768, 768};
    static const int tdown[5] = {0, 1, 1, 1, 0};
    char nm[256];
    f32_tight = 1;
    f32_stage = enc_f32(0);
    conv_init(&e->conv1, v->f, "encoder.conv1", 4, 96, 3);
    for (int i = 0; i < 5; i++) {
        downblk *d = &e->d[i];
        f32_stage = enc_f32(i);
        d->cin = dims[i];
        d->cout = dims[i + 1];
        d->down = i != 4;
        d->ft = tdown[i] ? 2 : 1;
        int cin = dims[i];
        for (int j = 0; j < 2; j++) {
            snprintf(nm, sizeof nm, "encoder.downsamples.%d.downsamples.%d", i, j);
            res_init(&d->r[j], v->f, nm, cin, dims[i + 1]);
            cin = dims[i + 1];
        }
        if (d->down) {
            snprintf(nm, sizeof nm, "encoder.downsamples.%d.downsamples.2.resample.1", i);
            conv_init(&d->rs, v->f, nm, dims[i + 1], dims[i + 1], 3);
        }
    }
    f32_stage = enc_f32(5);
    res_init(&e->m0, v->f, "encoder.middle.0", 768, 768);
    res_init(&e->m2, v->f, "encoder.middle.2", 768, 768);
    e->an = load_f32(v->f, "encoder.middle.1.norm.gamma", NULL);
    conv_init(&e->qkv, v->f, "encoder.middle.1.to_qkv", 768, 2304, 1);
    conv_init(&e->proj, v->f, "encoder.middle.1.proj", 768, 768, 1);
    e->hg = load_f32(v->f, "encoder.head.0.gamma", NULL);
    conv_init(&e->head, v->f, "encoder.head.2", 768, 128, 3);
    conv_init(&e->quant, v->f, "conv1", 128, 128, 1);
    f32_tight = 0;
    v->enc = e;
    qi_log("vae: encoder ready in %.1f s", qi_now() - t0);
}

/* AvgDown3D on one frame, added into out [H][W][cout] from in [2H][2W][cin] (fs = 2) or
 * [H][W][cin] (fs = 1): output channel o averages the group of g = cin*ft*fs*fs/cout
 * consecutive entries of the (c, t, fy, fx) order, where the time padding (t < ft-1) is zero */
typedef struct {
    float *out;
    const float *in;
    int H, W, cin, cout, ft, fs;
} avgd_ctx;

static void avgd_task(void *vctx, long i, int tid) {
    avgd_ctx *c = vctx;
    const int fs = c->fs, ft = c->ft, g = c->cin * ft * fs * fs / c->cout;
    const int IW = c->W * fs;
    const float inv = 1.f / g;
    int y = (int)i;
    for (int x = 0; x < c->W; x++) {
        float *dst = c->out + ((size_t)y * c->W + x) * c->cout;
        for (int o = 0; o < c->cout; o++) {
            float s = 0;
            for (int j = o * g; j < o * g + g; j++) {
                int fx = j % fs, fy = j / fs % fs, t = j / (fs * fs) % ft, ch = j / (fs * fs * ft);
                if (t != ft - 1)
                    continue;
                s += c->in[((size_t)(y * fs + fy) * IW + x * fs + fx) * c->cin + ch];
            }
            dst[o] += s * inv;
        }
    }
}

static float *down_fwd(qi_vae *v, const downblk *d, float *x, int *H, int *W) {
    long P = (long)*H * *W;
    float *in = qi_alloc(sizeof(float) * P * d->cin);
    memcpy(in, x, sizeof(float) * P * d->cin);
    for (int j = 0; j < 2; j++)
        x = res_fwd(v, &d->r[j], x, *H, *W);
    int fs = d->down ? 2 : 1;
    int H2 = *H / fs, W2 = *W / fs;
    float *y = x;
    if (d->down) {
        y = qi_alloc(sizeof(float) * (size_t)H2 * W2 * d->cout);
        conv_fwd(v, &d->rs, x, H2, W2, 2, y);
        qi_free(x);
    }
    double t0 = qi_now();
    avgd_ctx ac = {y, in, H2, W2, d->cin, d->cout, d->ft, fs};
    qi_pool_for(H2, avgd_task, &ac);
    v->t_other += qi_now() - t0;
    qi_free(in);
    *H = H2;
    *W = W2;
    return y;
}

/* the same attention as two fp32 GEMMs (keys and values packed as weights), in blocks of
 * queries: the encoder's middle sees 4x the decoder's pixels per latent */
typedef struct {
    float *s;
    long P, ld;
    float scale;
} smax_ctx;

static void smax_task(void *vctx, long i, int tid) {
    smax_ctx *c = vctx;
    float *s = c->s + i * c->ld;
    float mx = -INFINITY;
    for (long k = 0; k < c->P; k++)
        mx = s[k] > mx ? s[k] : mx;
    double sum = 0;
    for (long k = 0; k < c->P; k++) {
        s[k] = expf((s[k] - mx) * c->scale);
        sum += s[k];
    }
    float inv = (float)(1.0 / sum);
    for (long k = 0; k < c->P; k++)
        s[k] *= inv;
}

static float *attn_gemm_fwd(qi_vae *v, const float *an, const conv *cqkv, const conv *cproj, float *x, int H, int W) {
    const long P = (long)H * W, Pp = (P + 15) & ~15L;
    const int C = cproj->cout;
    float *t = qi_alloc(sizeof(float) * P * C);
    rms_silu(x, t, an, P, C, 0);
    float *qkv = qi_alloc(sizeof(float) * P * 3 * C);
    conv_fwd(v, cqkv, t, H, W, 0, qkv);
    double t0 = qi_now();
    float *m = qi_alloc(sizeof(float) * P * C);
    for (long p = 0; p < P; p++)
        memcpy(m + p * C, qkv + p * 3 * C + C, sizeof(float) * C);
    qi_wf wk, wv;
    qi_wf_from_f32(&wk, m, P, C);
    for (long p = 0; p < P; p++)
        for (int j = 0; j < C; j++)
            m[(size_t)j * P + p] = qkv[p * 3 * C + 2 * C + j];
    qi_wf_from_f32(&wv, m, C, P);
    qi_free(m);
    const long QB = 1024;
    float *s = qi_alloc(sizeof(float) * QB * Pp);
    for (long q0 = 0; q0 < P; q0 += QB) {
        long nq = P - q0 < QB ? P - q0 : QB;
        qi_gemm_f32(&wk, qkv + q0 * 3 * C, 3 * C, nq, s, Pp);
        smax_ctx sc = {s, P, Pp, 1.f / sqrtf((float)C)};
        qi_pool_for(nq, smax_task, &sc);
        qi_gemm_f32(&wv, s, Pp, nq, t + q0 * C, C);
    }
    qi_free(s);
    qi_wf_free(&wk);
    qi_wf_free(&wv);
    v->t_other += qi_now() - t0;
    float *o = qi_alloc(sizeof(float) * P * C);
    conv_fwd(v, cproj, t, H, W, 0, o);
    add_inplace(o, x, P * C);
    qi_free(qkv);
    qi_free(t);
    qi_free(x);
    return o;
}

void qi_vae_encode(qi_vae *v, const float *rgba /* [4][H][W] */, int H, int W, float *lat /* [64][H/16][W/16] */) {
    if (H % 32 || W % 32)
        qi_die("vae: encode needs a size that is a multiple of 32, got %dx%d", W, H);
    if (!v->enc)
        enc_load(v);
    struct venc *e = v->enc;
    double t0 = qi_now();
    v->t_conv = v->t_other = 0;
    long P = (long)H * W;
    float *x = qi_alloc(sizeof(float) * P * 4);
    for (long p = 0; p < P; p++)
        for (int c = 0; c < 4; c++)
            x[p * 4 + c] = rgba[c * P + p];
    float *y = qi_alloc(sizeof(float) * P * 96);
    conv_fwd(v, &e->conv1, x, H, W, 0, y);
    qi_free(x);
    int h = H, w = W;
    for (int i = 0; i < 5; i++)
        y = down_fwd(v, &e->d[i], y, &h, &w);
    y = res_fwd(v, &e->m0, y, h, w);
    y = attn_gemm_fwd(v, e->an, &e->qkv, &e->proj, y, h, w);
    y = res_fwd(v, &e->m2, y, h, w);
    long p2 = (long)h * w;
    float *t = qi_alloc(sizeof(float) * p2 * 768);
    rms_silu(y, t, e->hg, p2, 768, 1);
    float *o = qi_alloc(sizeof(float) * p2 * 128);
    conv_fwd(v, &e->head, t, h, w, 0, o);
    float *q = qi_alloc(sizeof(float) * p2 * 128);
    conv_fwd(v, &e->quant, o, h, w, 0, q);
    for (long p = 0; p < p2; p++)
        for (int c = 0; c < 64; c++)
            lat[c * p2 + p] = (q[p * 128 + c] - lat_mean[c]) / lat_std[c];
    qi_free(q);
    qi_free(o);
    qi_free(t);
    qi_free(y);
    qi_log("vae: %dx%d encoded in %.2f s (convs %.2f, attention+pool %.2f)", W, H, qi_now() - t0, v->t_conv,
           v->t_other);
}
