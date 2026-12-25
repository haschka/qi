/* vision.c - Qwen3-VL's vision tower (the mmproj GGUF), for image editing.
 *
 * An image (multiples of 32 px) is cut into 16x16 patches, ordered by 2x2 merge group
 * (group row, group column, row in group, column in group) - the order the language model
 * sees them in. Per patch: the two temporal halves of the patch embedding applied to the same
 * frame (the image is its own second frame), plus a learned position embedding bilinearly
 * interpolated from a 48x48 grid. Then 27 pre-norm ViT blocks (LayerNorm, qkv with bias, full
 * attention with 2D rotary positions (h on the first 18 frequencies, w on the next 18,
 * NEOX pairs over 72 dims), gelu-tanh MLP). After blocks 8, 16, 24 a "deepstack" merger
 * (2x2 tokens -> 4608, LayerNorm, fc, gelu-erf, fc -> 4096) produces features the language
 * model adds to its hidden states after its layers 0, 1, 2; the final merger (LayerNorm on
 * 1152, then 2x2 -> 4608 -> gelu-erf -> 4096) produces the embeddings that replace the image
 * placeholder tokens. One output token per 32x32 pixels. */
#include "vision.h"

#include <immintrin.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define VD 1152
#define VH 16
#define VHD 72
#define VFF 4304
#define VL 27
#define MD 4608
#define OD 4096
#define GRID 48

typedef struct {
    qi_wf w;
    float *b;
} lin;

typedef struct {
    float ln1w[VD], ln1b[VD], ln2w[VD], ln2b[VD];
    lin qkv, out, up, down;
} vblk;

typedef struct {
    float *nw, *nb;            /* LayerNorm over its input width */
    lin fc1, fc2;
} merger;

struct qi_vision {
    qi_file *f;
    lin patch;                 /* 1152 x 768: both temporal halves summed */
    float *pos;                /* [2304][1152] */
    vblk b[VL];
    merger ds[3];
    float postw[VD], postb[VD];
    merger fin;                /* norm unused (post_ln is the final norm, applied before merging) */
};

/* ------------------------------------------------------------ loading */

static float *as_f32(const qi_tensor *t, long *n) {
    long cnt;
    float *o;
    if (t->dtype == QI_F32) {
        cnt = (long)(t->bytes / 4);
        o = malloc(sizeof(float) * cnt);
        memcpy(o, t->data, t->bytes);
    } else if (t->dtype == QI_F16) {
        cnt = (long)(t->bytes / 2);
        o = malloc(sizeof(float) * cnt);
        for (long i = 0; i < cnt; i++)
            o[i] = qi_f16_to_f32(((const uint16_t *)t->data)[i]);
    } else if (t->dtype == QI_Q8_0) {
        cnt = (long)(t->bytes / 34 * 32);
        o = malloc(sizeof(float) * cnt);
        qi_dequant_q8_0_row(t->data, cnt, o);
    } else {
        qi_die("%s: unsupported type", t->name);
    }
    if (n)
        *n = cnt;
    return o;
}

static float *need_f32(qi_file *f, const char *name, long expect) {
    long n;
    float *o = as_f32(qi_file_need(f, name), &n);
    if (expect && n != expect)
        qi_die("%s: %ld values, expected %ld", name, n, expect);
    return o;
}

static void lin_load(lin *l, qi_file *f, const char *wname, const char *bname, long N, long K) {
    float *w = need_f32(f, wname, N * K);
    qi_wf_from_f32(&l->w, w, N, K);
    free(w);
    long Np = (N + 15) & ~15L;
    l->w.bias = qi_alloc(sizeof(float) * Np);
    float *b = need_f32(f, bname, N);
    memcpy(l->w.bias, b, sizeof(float) * N);
    l->b = b;
}

qi_vision *qi_vision_open(const char *path) {
    qi_vision *v = calloc(1, sizeof *v);
    v->f = qi_gguf_open(path);
    double t0 = qi_now();
    qi_file_prefault(v->f);
    /* patch embedding: two temporal kernels on the same frame = their sum */
    float *p0 = need_f32(v->f, "v.patch_embd.weight", (long)VD * 768);
    float *p1 = need_f32(v->f, "v.patch_embd.weight.1", (long)VD * 768);
    for (long i = 0; i < (long)VD * 768; i++)
        p0[i] += p1[i];
    qi_wf_from_f32(&v->patch.w, p0, VD, 768);
    v->patch.w.bias = qi_alloc(sizeof(float) * VD);
    float *pb = need_f32(v->f, "v.patch_embd.bias", VD);
    memcpy(v->patch.w.bias, pb, sizeof(float) * VD);
    free(pb);
    free(p0);
    free(p1);
    v->pos = need_f32(v->f, "v.position_embd.weight", (long)GRID * GRID * VD);
    char a[128], b[128];
    for (int l = 0; l < VL; l++) {
        vblk *k = &v->b[l];
#define V32(dst, suf)                                         \
    {                                                         \
        snprintf(a, sizeof a, "v.blk.%d.%s", l, suf);         \
        float *t = need_f32(v->f, a, VD);                     \
        memcpy(dst, t, sizeof(float) * VD);                   \
        free(t);                                              \
    }
        V32(k->ln1w, "ln1.weight") V32(k->ln1b, "ln1.bias") V32(k->ln2w, "ln2.weight") V32(k->ln2b, "ln2.bias")
#undef V32
#define VL_(dst, suf, N, K)                                   \
    snprintf(a, sizeof a, "v.blk.%d.%s.weight", l, suf);      \
    snprintf(b, sizeof b, "v.blk.%d.%s.bias", l, suf);        \
    lin_load(&k->dst, v->f, a, b, N, K);
        VL_(qkv, "attn_qkv", 3 * VD, VD)
        VL_(out, "attn_out", VD, VD)
        VL_(up, "ffn_up", VFF, VD)
        VL_(down, "ffn_down", VD, VFF)
#undef VL_
    }
    static const int dsl[3] = {8, 16, 24};
    for (int i = 0; i < 3; i++) {
        snprintf(a, sizeof a, "v.deepstack.%d.norm.weight", dsl[i]);
        v->ds[i].nw = need_f32(v->f, a, MD);
        snprintf(a, sizeof a, "v.deepstack.%d.norm.bias", dsl[i]);
        v->ds[i].nb = need_f32(v->f, a, MD);
        snprintf(a, sizeof a, "v.deepstack.%d.fc1.weight", dsl[i]);
        snprintf(b, sizeof b, "v.deepstack.%d.fc1.bias", dsl[i]);
        lin_load(&v->ds[i].fc1, v->f, a, b, MD, MD);
        snprintf(a, sizeof a, "v.deepstack.%d.fc2.weight", dsl[i]);
        snprintf(b, sizeof b, "v.deepstack.%d.fc2.bias", dsl[i]);
        lin_load(&v->ds[i].fc2, v->f, a, b, OD, MD);
    }
    float *t = need_f32(v->f, "v.post_ln.weight", VD);
    memcpy(v->postw, t, sizeof v->postw);
    free(t);
    t = need_f32(v->f, "v.post_ln.bias", VD);
    memcpy(v->postb, t, sizeof v->postb);
    free(t);
    lin_load(&v->fin.fc1, v->f, "mm.0.weight", "mm.0.bias", MD, MD);
    lin_load(&v->fin.fc2, v->f, "mm.2.weight", "mm.2.bias", OD, MD);
    qi_log("vision: tower ready in %.1f s", qi_now() - t0);
    return v;
}

/* ------------------------------------------------------------ pieces */

static void layernorm_affine(const float *x, float *y, const float *w, const float *b, long n) {
    qi_layernorm(x, y, n, 1e-6f);
    for (long i = 0; i < n; i++)
        y[i] = y[i] * w[i] + b[i];
}

static float gelu_erf(float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); }

typedef struct {
    const float *qkv;          /* [n][3*VD] */
    float *o;                  /* [n][VD] */
    long n;
} vatt_ctx;

/* one head, a block of 16 queries; scores in fp32 */
static void vatt_task(void *vctx, long idx, int tid) {
    vatt_ctx *c = vctx;
    const long n = c->n;
    const long nqb = (n + 15) / 16;
    const int h = (int)(idx / nqb);
    const long q0 = (idx % nqb) * 16, q1 = q0 + 16 < n ? q0 + 16 : n;
    const float sc = 1.f / sqrtf((float)VHD);
    float *s = malloc(sizeof(float) * n);
    for (long i = q0; i < q1; i++) {
        const float *q = c->qkv + i * 3 * VD + h * VHD;
        float mx = -INFINITY;
        for (long j = 0; j < n; j++) {
            const float *k = c->qkv + j * 3 * VD + VD + h * VHD;
            __m256 a = _mm256_setzero_ps();
            for (int d = 0; d < 72; d += 8)
                a = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(k + d), a);
            __m128 m = _mm_add_ps(_mm256_extractf128_ps(a, 1), _mm256_castps256_ps128(a));
            m = _mm_add_ps(m, _mm_movehl_ps(m, m));
            m = _mm_add_ss(m, _mm_movehdup_ps(m));
            s[j] = _mm_cvtss_f32(m) * sc;
            if (s[j] > mx)
                mx = s[j];
        }
        double l = 0;
        __m256 o[9];
        for (int u = 0; u < 9; u++)
            o[u] = _mm256_setzero_ps();
        for (long j = 0; j < n; j++) {
            float p = expf(s[j] - mx);
            l += p;
            const float *vv = c->qkv + j * 3 * VD + 2 * VD + h * VHD;
            const __m256 pv = _mm256_set1_ps(p);
            for (int u = 0; u < 9; u++)
                o[u] = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vv + 8 * u), o[u]);
        }
        const __m256 inv = _mm256_set1_ps((float)(1.0 / l));
        for (int u = 0; u < 9; u++)
            _mm256_storeu_ps(c->o + i * VD + h * VHD + 8 * u, _mm256_mul_ps(o[u], inv));
    }
    free(s);
}

typedef struct {
    float *x;
    long n;
    int op;
    const float *w, *b;
    float *y;
    const float *cs;           /* rope [n][36][2] */
} row_ctx;

enum { R_LN, R_ROPE, R_GELU, R_GELU_ERF };

static void row_task(void *vctx, long i, int tid) {
    row_ctx *c = vctx;
    long t0 = i * 16, t1 = t0 + 16 < c->n ? t0 + 16 : c->n;
    for (long t = t0; t < t1; t++) {
        switch (c->op) {
        case R_LN:
            layernorm_affine(c->x + t * VD, c->y + t * VD, c->w, c->b, VD);
            break;
        case R_ROPE: { /* q and k of every head, NEOX pairs (i, i + 36) */
            float *row = c->x + t * 3 * VD;
            const float *cs = c->cs + t * 72;
            for (int part = 0; part < 2; part++)
                for (int h = 0; h < VH; h++) {
                    float *v = row + part * VD + h * VHD;
                    for (int p = 0; p < 36; p++) {
                        float co = cs[2 * p], si = cs[2 * p + 1];
                        float a = v[p], b = v[p + 36];
                        v[p] = a * co - b * si;
                        v[p + 36] = a * si + b * co;
                    }
                }
        } break;
        case R_GELU: {
            float *x = c->x + t * VFF;
            static int q = -1;
            if (q < 0)
                q = qi_env_int("QI_VIS_Q8ACT", 0);
            for (int d = 0; d < VFF; d++) {
                float v = q ? qi_f16_to_f32(_cvtss_sh(x[d], 0)) : x[d];
                v = qi_gelu_tanh(v);
                x[d] = q ? qi_f16_to_f32(_cvtss_sh(v, 0)) : v;
            }
        } break;
        case R_GELU_ERF: {
            float *x = c->x + t * MD;
            for (int d = 0; d < MD; d++)
                x[d] = gelu_erf(x[d]);
        } break;
        }
    }
}

static void rows(int op, float *x, long n, const float *w, const float *b, float *y, const float *cs) {
    row_ctx c = {x, n, op, w, b, y, cs};
    qi_pool_for((n + 15) / 16, row_task, &c);
}

static void act_round(float *x, long n, int f16);

/* 2x2 groups are consecutive tokens already: [n][VD] is [n/4][4*VD] */
static void merge_fwd(const merger *m, const float *x4 /* [n/4][MD] */, long n4, float *out /* [n4][OD] */,
                      int norm_after_merge) {
    float *h = qi_alloc(sizeof(float) * n4 * MD), *g = qi_alloc(sizeof(float) * n4 * MD);
    if (norm_after_merge)
        for (long t = 0; t < n4; t++)
            layernorm_affine(x4 + t * MD, h + t * MD, m->nw, m->nb, MD);
    else
        memcpy(h, x4, sizeof(float) * n4 * MD);
    act_round(h, n4 * MD, 0);
    qi_gemm_f32(&m->fc1.w, h, MD, n4, g, MD);
    rows(R_GELU_ERF, g, n4, NULL, NULL, NULL, NULL);
    act_round(g, n4 * MD, 0);
    qi_gemm_f32(&m->fc2.w, g, MD, n4, out, OD);
    qi_free(h);
    qi_free(g);
}

/* QI_VIS_Q8ACT=1 rounds each product's activations the way ggml's CPU matmul does for the
 * file's weight types (Q8_0: int8 per 32; F16: half) - only to show that a difference to the
 * reference is that */
static void act_round(float *x, long n, int f16) {
    static int on = -1;
    if (on < 0)
        on = qi_env_int("QI_VIS_Q8ACT", 0);
    if (!on)
        return;
    if (f16) {
        for (long i = 0; i < n; i++)
            x[i] = qi_f16_to_f32(_cvtss_sh(x[i], 0));
        return;
    }
    for (long i = 0; i < n; i += 32) {
        float amax = 0;
        for (int j = 0; j < 32; j++)
            amax = fmaxf(amax, fabsf(x[i + j]));
        float d = qi_f16_to_f32(_cvtss_sh(amax / 127.f, 0)), id = d ? 1.f / d : 0.f;
        for (int j = 0; j < 32; j++)
            x[i + j] = roundf(x[i + j] * id) * d;
    }
}

/* ------------------------------------------------------------ forward */

int qi_vision_encode(qi_vision *v, const float *rgb /* [3][H][W] in [-1,1] */, int H, int W, float *emb,
                     float *deep /* [3][n4][OD] */) {
    if (H % 32 || W % 32)
        qi_die("vision: %dx%d is not a multiple of 32", W, H);
    double t0 = qi_now();
    const int gh = H / 16, gw = W / 16;
    const long n = (long)gh * gw, n4 = n / 4;
    /* patches in merge order, (c, py, px) inside */
    float *pp = qi_alloc(sizeof(float) * n * 768);
    float (*pos)[3] = NULL;
    float *cs = malloc(sizeof(float) * n * 72);
    float *x = qi_alloc(sizeof(float) * n * VD);
    {
        long idx = 0;
        const double mx = GRID - 1;
        for (int bh = 0; bh < gh / 2; bh++)
            for (int bw = 0; bw < gw / 2; bw++)
                for (int iy = 0; iy < 2; iy++)
                    for (int ix = 0; ix < 2; ix++, idx++) {
                        int py = bh * 2 + iy, px = bw * 2 + ix;
                        float *dst = pp + idx * 768;
                        for (int c = 0; c < 3; c++)
                            for (int yy = 0; yy < 16; yy++)
                                for (int xx = 0; xx < 16; xx++)
                                    dst[(c * 16 + yy) * 16 + xx] = rgb[((size_t)c * H + py * 16 + yy) * W + px * 16 + xx];
                        /* rotary angles: h on frequencies 0-17, w on 18-35 */
                        for (int p = 0; p < 36; p++) {
                            int j = p % 18;
                            double om = pow(10000.0, -2.0 * j / 36.0);
                            double ang = (p < 18 ? py : px) * om;
                            cs[idx * 72 + 2 * p] = (float)cos(ang);
                            cs[idx * 72 + 2 * p + 1] = (float)sin(ang);
                        }
                        (void)pos;
                        /* learned position, bilinear over the 48x48 grid */
                        double hp = gh == 1 ? 0 : mx * py / (gh - 1), wp = gw == 1 ? 0 : mx * px / (gw - 1);
                        int hf = (int)floor(hp), wf = (int)floor(wp);
                        int hc = hf + 1 < GRID ? hf + 1 : GRID - 1, wc = wf + 1 < GRID ? wf + 1 : GRID - 1;
                        float dh = (float)(hp - hf), dw = (float)(wp - wf);
                        const float *e00 = v->pos + ((size_t)hf * GRID + wf) * VD, *e01 = v->pos + ((size_t)hf * GRID + wc) * VD;
                        const float *e10 = v->pos + ((size_t)hc * GRID + wf) * VD, *e11 = v->pos + ((size_t)hc * GRID + wc) * VD;
                        float w00 = (1 - dh) * (1 - dw), w01 = (1 - dh) * dw, w10 = dh * (1 - dw), w11 = dh * dw;
                        float *xr = x + idx * VD;
                        for (int d = 0; d < VD; d++)
                            xr[d] = e00[d] * w00 + e01[d] * w01 + e10[d] * w10 + e11[d] * w11;
                    }
    }
    float *pe = qi_alloc(sizeof(float) * n * VD);
    qi_gemm_f32(&v->patch.w, pp, 768, n, pe, VD);
    for (long i = 0; i < n * VD; i++)
        x[i] += pe[i];
    qi_free(pe);
    qi_free(pp);
    float *h = qi_alloc(sizeof(float) * n * VD), *qkv = qi_alloc(sizeof(float) * n * 3 * VD);
    float *a = qi_alloc(sizeof(float) * n * VD), *f = qi_alloc(sizeof(float) * n * VFF);
    int di = 0;
    for (int l = 0; l < VL; l++) {
        vblk *b = &v->b[l];
        rows(R_LN, x, n, b->ln1w, b->ln1b, h, NULL);
        act_round(h, n * VD, 0);
        qi_gemm_f32(&b->qkv.w, h, VD, n, qkv, 3 * VD);
        rows(R_ROPE, qkv, n, NULL, NULL, NULL, cs);
        act_round(qkv, n * 3 * VD, 1); /* flash attention reads q, k, v as half */
        vatt_ctx ac = {qkv, a, n};
        qi_pool_for((long)VH * ((n + 15) / 16), vatt_task, &ac);
        act_round(a, n * VD, 0);
        qi_gemm_f32(&b->out.w, a, VD, n, h, VD);
        for (long i = 0; i < n * VD; i++)
            x[i] += h[i];
        rows(R_LN, x, n, b->ln2w, b->ln2b, h, NULL);
        act_round(h, n * VD, 0);
        qi_gemm_f32(&b->up.w, h, VD, n, f, VFF);
        rows(R_GELU, f, n, NULL, NULL, NULL, NULL);
        act_round(f, n * VFF, 1);
        qi_gemm_f32(&b->down.w, f, VFF, n, h, VD);
        for (long i = 0; i < n * VD; i++)
            x[i] += h[i];
        if (l == 8 || l == 16 || l == 24) {
            if (deep)
                merge_fwd(&v->ds[di], x, n4, deep + (size_t)di * n4 * OD, 1);
            di++;
        }
    }
    rows(R_LN, x, n, v->postw, v->postb, h, NULL);
    merge_fwd(&v->fin, h, n4, emb, 0);
    qi_free(h); qi_free(qkv); qi_free(a); qi_free(f); qi_free(x);
    free(cs);
    qi_log("vision: %dx%d -> %ld tokens in %.2f s", W, H, n4, qi_now() - t0);
    return (int)n4;
}
