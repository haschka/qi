/* dit.c - the Qwen-Image 2.1 diffusion transformer.
 *
 * 32 single-stream blocks, 4096 wide, 32 heads of 128. The text is a causal prefix that
 * is modulated with the embedding of t = 0 whatever the step, so its keys and values in
 * every layer depend on the prompt only: they are computed once per prompt (qi_dit_prefix)
 * and a step runs the image tokens alone, attending to [prefix ; image]. One modulation
 * matrix is shared by all blocks: scale (1 + s) after a norm without affine, tanh(gate) on
 * each residual branch - no shifts, no biases anywhere in the file.
 *
 * Several image sequences (the conditional and unconditional halves of a guided step) go
 * through the same matrix products, each with its own prefix. */
#include "dit.h"
#include "attn8.h"

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define D QI_DIT_D
#define HD 128
#define NH 32
#define FF 12288

/* ------------------------------------------------------------ linears */

/* QI_EXACT_LIN=q,k,v,o,gu,down,txt,proj keeps those linears on the bf16 path (diagnosis) */
static int exact_listed(const char *name) {
    const char *list = qi_env_str("QI_EXACT_LIN", "");
    static const char *keys[][2] = {{"q", "attn.to_q."}, {"k", "attn.to_k."}, {"v", "attn.to_v."},
                                    {"o", "attn.to_out."}, {"gu", "gate_up"}, {"down", "img_mlp.out"},
                                    {"txt", "txt_in."}, {"proj", "proj_out"}};
    for (size_t i = 0; i < sizeof keys / sizeof keys[0]; i++) {
        size_t n = strlen(keys[i][0]);
        for (const char *p = list; (p = strstr(p, keys[i][0])); p += n)
            if ((p == list || p[-1] == ',') && (p[n] == 0 || p[n] == ',') && strstr(name, keys[i][1]))
                return 1;
    }
    return 0;
}

static void lin_init(qi_lin *l, qi_file *f, const char *name, int int8) {
    const qi_tensor *t = qi_file_need(f, name);
    if (exact_listed(name))
        int8 = 0;
    if (t->dtype != QI_BF16)
        qi_die("%s: expected bf16", name);
    l->bf = t->data;
    l->N = t->shape[0];
    l->K = t->shape[1];
    l->has8 = l->hasf = 0;
    if (int8 && l->K % QI_QB == 0) {
        qi_w8_from_bf16(&l->w8, l->bf, l->N, l->K);
        l->has8 = 1;
    } else if (!int8 && l->N % 16 == 0 && l->N * l->K >= (1l << 20)) {
        /* the exact path: the file's bf16 values as fp32 panels for the fp32 GEMM */
        qi_wf_from_bf16(&l->wf, l->bf, l->N, l->K);
        l->hasf = 1;
    }
}

/* y[T][ldy] = x[T][ldx] . W^T */
void qi_lin_fwd(const qi_lin *l, const float *x, long ldx, long T, float *y, long ldy, qi_a8 *scratch) {
    if (l->has8) {
        qi_a8_reserve(scratch, T, l->K);
        qi_a8_quant(scratch, x, ldx, T, l->K);
        qi_gemm(&l->w8, scratch, y, ldy);
    } else if (l->hasf) {
        qi_gemm_f32(&l->wf, x, ldx, T, y, ldy);
    } else {
        qi_gemm_bf16(l->bf, l->N, l->K, x, ldx, T, y, ldy);
    }
}

/* f[T][FF] = silu(gate) * up of h's gate_up product; g is scratch for the unfused paths */
static void mlp_in(const qi_lin *gu, const float *h, long T, float *g, float *f, qi_a8 *sc);

static float *bf_to_f32(const qi_tensor *t) {
    long n = (long)(t->bytes / 2);
    float *o = malloc(sizeof(float) * n);
    for (long i = 0; i < n; i++)
        o[i] = qi_bf16_to_f32(((const uint16_t *)t->data)[i]);
    return o;
}

qi_dit *qi_dit_open(const char *path, int int8) {
    qi_dit *m = calloc(1, sizeof *m);
    m->f = qi_st_open(path);
    m->int8 = int8;
    double t0 = qi_now();
    qi_file_prefault(m->f);
    lin_init(&m->img_in, m->f, "img_in.weight", 0);
    lin_init(&m->txt_in1, m->f, "txt_in.in_layer.weight", int8);
    lin_init(&m->txt_in2, m->f, "txt_in.out_layer.weight", int8);
    m->txt_norm = bf_to_f32(qi_file_need(m->f, "txt_in.text_norm.weight"));
    for (int i = 0; i < D; i++)
        m->txt_norm[i] += 1.f; /* zero-centred */
    lin_init(&m->t1, m->f, "time_text_embed.timestep_embedder.linear_1.weight", 0);
    lin_init(&m->t2, m->f, "time_text_embed.timestep_embedder.linear_2.weight", 0);
    lin_init(&m->mod, m->f, "modulation.1.weight", 0);
    lin_init(&m->norm_out, m->f, "norm_out.linear.weight", 0);
    lin_init(&m->proj_out, m->f, "proj_out.weight", int8);
    char nm[256];
    for (int l = 0; l < QI_DIT_L; l++) {
        qi_dit_block *b = &m->blk[l];
#define W(field, suffix)                                                      \
    snprintf(nm, sizeof nm, "transformer_blocks.%d.%s", l, suffix);           \
    lin_init(&b->field, m->f, nm, int8);
        W(q, "attn.to_q.weight")
        W(k, "attn.to_k.weight")
        W(v, "attn.to_v.weight")
        W(o, "attn.to_out.0.weight")
        W(gu, "img_mlp.gate_up.weight")
        if (b->gu.has8) {
            /* re-pack gate_up so that each register tile holds 8 gate rows and the matching
             * 8 up rows: the product then writes silu(gate) * up (ggml_swiglu: first half
             * gate) and the 2 x 12288 intermediate never exists */
            qi_w8_free(&b->gu.w8);
            static int32_t map[2 * FF];
            for (int i = 0; i < 2 * FF; i++) {
                int pr = i / 16, j = i % 16;
                map[i] = j < 8 ? 8 * pr + j : FF + 8 * pr + (j - 8);
            }
            qi_w8_from_bf16_map(&b->gu.w8, b->gu.bf, 2 * FF, D, map);
            b->gu.w8.glu = 1;
        }
        W(down, "img_mlp.out.weight")
#undef W
        snprintf(nm, sizeof nm, "transformer_blocks.%d.attn.norm_q.weight", l);
        float *nq = bf_to_f32(qi_file_need(m->f, nm));
        snprintf(nm, sizeof nm, "transformer_blocks.%d.attn.norm_k.weight", l);
        float *nk = bf_to_f32(qi_file_need(m->f, nm));
        memcpy(b->nq, nq, sizeof b->nq);
        memcpy(b->nk, nk, sizeof b->nk);
        free(nq);
        free(nk);
    }
    qi_log("dit: %s weights ready in %.1f s", int8 ? "int8" : "bf16", qi_now() - t0);
    return m;
}

/* ------------------------------------------------------------ time */

/* silu(timestep_embedder(t)): [cos | sin] of 128 frequencies, linear, silu, linear, then the
 * silu the model applies before both the modulation and norm_out */
static void time_embed(qi_dit *m, float t, float *out /* D */) {
    float e[256], h[D];
    for (int j = 0; j < 128; j++) {
        float freq = expf(-logf(10000.f) * j / 128.f);
        e[j] = cosf(t * freq);
        e[j + 128] = sinf(t * freq);
    }
    qi_gemm_bf16(m->t1.bf, D, 256, e, 256, 1, h, D);
    for (int i = 0; i < D; i++)
        h[i] = qi_silu(h[i]);
    qi_gemm_bf16(m->t2.bf, D, D, h, D, 1, out, D);
    for (int i = 0; i < D; i++)
        out[i] = qi_silu(out[i]);
}

/* the four modulation vectors (attn scale, attn gate, mlp scale, mlp gate) and the output
 * scale, for timestep t; scales returned as 1 + s, gates as tanh(g) */
typedef struct {
    float sa[D], ga[D], sm[D], gm[D], so[D];
} modv;

static void modulation(qi_dit *m, float t, modv *mv) {
    float te[D];
    time_embed(m, t, te);
    float *p = malloc(sizeof(float) * 4 * D);
    qi_gemm_bf16(m->mod.bf, 4 * D, D, te, D, 1, p, 4 * D);
    for (int i = 0; i < D; i++) {
        mv->sa[i] = 1.f + p[i];
        mv->ga[i] = tanhf(p[D + i]);
        mv->sm[i] = 1.f + p[2 * D + i];
        mv->gm[i] = tanhf(p[3 * D + i]);
    }
    free(p);
    float so[D];
    qi_gemm_bf16(m->norm_out.bf, D, D, te, D, 1, so, D);
    for (int i = 0; i < D; i++)
        mv->so[i] = 1.f + so[i];
}

/* ------------------------------------------------------------ rope */

/* axes 16 / 56 / 56 of the 128 head dims, theta 10000, adjacent pairs rotated */
static void rope_table(const float (*pos)[3], long n, float *cs /* [n][64][2] */) {
    static const int ax[3] = {16, 56, 56};
    for (long i = 0; i < n; i++) {
        int pair = 0;
        for (int a = 0; a < 3; a++)
            for (int j = 0; j < ax[a] / 2; j++, pair++) {
                float scale = (float)(2 * j) / ax[a];
                float omega = 1.0f / powf(10000.f, scale);
                float ang = pos[i][a] * omega;
                cs[(i * 64 + pair) * 2] = cosf(ang);
                cs[(i * 64 + pair) * 2 + 1] = sinf(ang);
            }
    }
}

/* RMS-norm each head of q (or k) with w, then rotate */
static void norm_rope_row(float *x, const float *w, const float *cs) {
    for (int h = 0; h < NH; h++) {
        float *v = x + h * HD;
        float s2 = 0;
        for (int d = 0; d < HD; d++)
            s2 += v[d] * v[d];
        float inv = 1.f / sqrtf(s2 / HD + 1e-6f);
        for (int d = 0; d < HD; d++)
            v[d] = v[d] * inv * w[d];
        for (int p = 0; p < 64; p++) {
            float c = cs[2 * p], s = cs[2 * p + 1];
            float a = v[2 * p], b = v[2 * p + 1];
            v[2 * p] = a * c - b * s;
            v[2 * p + 1] = a * s + b * c;
        }
    }
}

/* ------------------------------------------------------------ attention (fp32, flash) */

typedef struct {
    const float *q;            /* [T][D] */
    long ldq;
    const float *k0, *v0;      /* prefix keys/values [n0][D] (may be NULL) */
    long n0;
    const float *k1, *v1;      /* own keys/values [n1][D] */
    long n1;
    float *o;                  /* [T][D] */
    long T;
    int causal;                /* query i sees own keys 0..i (prefix pass) */
    const int32_t *lim;        /* if set: query i sees keys [0, lim[i]) (prefix with images) */
} attn_job;

#define QB 24
#define KB 64

typedef struct {
    attn_job *jobs;
    int njobs;
    long *qblocks;             /* per job: number of query blocks */
    long total;
} attn_ctx;

static void attn_block(const attn_job *J, int h, long q0, long q1) {
    const float scale = 1.f / sqrtf((float)HD);
    float m[QB], l[QB], acc[QB][HD];
    float S[QB][KB];
    float Kt[HD][KB] __attribute__((aligned(32)));
    long nq = q1 - q0;
    for (long i = 0; i < nq; i++) {
        m[i] = -INFINITY;
        l[i] = 0;
        memset(acc[i], 0, sizeof acc[i]);
    }
    long nk = J->n0 + J->n1;
    long kend = nk;
    if (J->causal)
        kend = J->n0 + q1; /* the last query sees keys up to itself */
    if (J->lim) {
        kend = 0;
        for (long i = q0; i < q1; i++)
            if (J->lim[i] > kend)
                kend = J->lim[i];
    }
    for (long k0 = 0; k0 < kend; k0 += KB) {
        long kn = kend - k0 < KB ? kend - k0 : KB;
        /* gather this block of keys, transposed */
        for (long j = 0; j < kn; j++) {
            long kk = k0 + j;
            const float *kr = kk < J->n0 ? J->k0 + kk * D : J->k1 + (kk - J->n0) * D;
            kr += h * HD;
            for (int d = 0; d < HD; d++)
                Kt[d][j] = kr[d];
        }
        for (long j = kn; j < KB; j++)
            for (int d = 0; d < HD; d++)
                Kt[d][j] = 0;
        for (long i = 0; i < nq; i++) {
            const float *qr = J->q + (q0 + i) * J->ldq + h * HD;
            __m256 s[KB / 8];
            for (int u = 0; u < KB / 8; u++)
                s[u] = _mm256_setzero_ps();
            for (int d = 0; d < HD; d++) {
                __m256 qd = _mm256_set1_ps(qr[d]);
                for (int u = 0; u < KB / 8; u++)
                    s[u] = _mm256_fmadd_ps(qd, _mm256_load_ps(&Kt[d][u * 8]), s[u]);
            }
            for (int u = 0; u < KB / 8; u++)
                _mm256_storeu_ps(&S[i][u * 8], _mm256_mul_ps(s[u], _mm256_set1_ps(scale)));
            long qpos = J->n0 + q0 + i; /* absolute position among keys, causal case */
            float mx = m[i];
            for (long j = 0; j < kn; j++) {
                if ((J->causal && k0 + j > qpos) || (J->lim && k0 + j >= J->lim[q0 + i]))
                    S[i][j] = -INFINITY;
                if (S[i][j] > mx)
                    mx = S[i][j];
            }
            float corr = expf(m[i] - mx);
            if (m[i] == -INFINITY)
                corr = 0;
            float sum = 0;
            for (long j = 0; j < kn; j++) {
                float p = S[i][j] == -INFINITY ? 0.f : expf(S[i][j] - mx);
                S[i][j] = p;
                sum += p;
            }
            l[i] = l[i] * corr + sum;
            m[i] = mx;
            __m256 o[HD / 8];
            __m256 cv = _mm256_set1_ps(corr);
            for (int u = 0; u < HD / 8; u++)
                o[u] = _mm256_mul_ps(_mm256_loadu_ps(&acc[i][u * 8]), cv);
            for (long j = 0; j < kn; j++) {
                if (S[i][j] == 0.f)
                    continue;
                long kk = k0 + j;
                const float *vr = kk < J->n0 ? J->v0 + kk * D : J->v1 + (kk - J->n0) * D;
                vr += h * HD;
                __m256 p = _mm256_set1_ps(S[i][j]);
                for (int u = 0; u < HD / 8; u++)
                    o[u] = _mm256_fmadd_ps(p, _mm256_loadu_ps(vr + u * 8), o[u]);
            }
            for (int u = 0; u < HD / 8; u++)
                _mm256_storeu_ps(&acc[i][u * 8], o[u]);
        }
    }
    for (long i = 0; i < nq; i++) {
        float *orow = J->o + (q0 + i) * D + h * HD;
        float inv = l[i] > 0 ? 1.f / l[i] : 0.f;
        for (int d = 0; d < HD; d++)
            orow[d] = acc[i][d] * inv;
    }
}

static void attn_task(void *vctx, long idx, int tid) {
    attn_ctx *c = vctx;
    /* idx -> (job, head, query block) */
    for (int j = 0; j < c->njobs; j++) {
        long per = c->qblocks[j] * NH;
        if (idx < per) {
            long h = idx % NH, qb = idx / NH;
            long q0 = qb * QB, q1 = q0 + QB < c->jobs[j].T ? q0 + QB : c->jobs[j].T;
            attn_block(&c->jobs[j], (int)h, q0, q1);
            return;
        }
        idx -= per;
    }
}

static void attention(attn_job *jobs, int njobs) {
    long qb[8];
    long total = 0;
    for (int j = 0; j < njobs; j++) {
        qb[j] = (jobs[j].T + QB - 1) / QB;
        total += qb[j] * NH;
    }
    attn_ctx c = {jobs, njobs, qb, total};
    qi_pool_for(total, attn_task, &c);
}

/* ------------------------------------------------------------ pooled row loops */

typedef struct {
    float *x;
    const float *y;
    const float *v;            /* scale or gate vector (D) */
    float *out;
    long T, ld;
    int op;
    const float *w;            /* norm weights */
    const float *cs;           /* rope table */
} rows_ctx;

enum { OP_NORM_SCALE, OP_GATE_ADD, OP_SWIGLU, OP_QNORM, OP_TXTNORM, OP_GELU };

static void rows_task(void *vctx, long i, int tid) {
    rows_ctx *c = vctx;
    long t0 = i * 16, t1 = t0 + 16 < c->T ? t0 + 16 : c->T;
    for (long t = t0; t < t1; t++) {
        switch (c->op) {
        case OP_NORM_SCALE: { /* out = LN(x) * v */
            const float *x = c->x + t * D;
            float *o = c->out + t * D;
            qi_layernorm(x, o, D, 1e-6f);
            for (int d = 0; d < D; d++)
                o[d] *= c->v[d];
        } break;
        case OP_GATE_ADD: { /* x += v * y */
            float *x = c->x + t * D;
            const float *y = c->y + t * D;
            for (int d = 0; d < D; d++)
                x[d] += c->v[d] * y[d];
        } break;
        case OP_SWIGLU: { /* out[t][0:FF] = silu(x[t][0:FF]) * x[t][FF:2FF] */
            const float *x = c->x + t * 2 * FF;
            float *o = c->out + t * FF;
            for (int d = 0; d < FF; d++)
                o[d] = qi_silu(x[d]) * x[FF + d];
        } break;
        case OP_QNORM:
            norm_rope_row(c->x + t * c->ld, c->w, c->cs + t * 128);
            break;
        case OP_TXTNORM:
            qi_rmsnorm(c->x + t * D, c->w, c->out + t * D, D, 1e-6f);
            break;
        case OP_GELU: {
            float *x = c->x + t * D;
            for (int d = 0; d < D; d++)
                x[d] = qi_gelu_tanh(x[d]);
        } break;
        }
    }
}

static void rows(int op, long T, float *x, const float *y, const float *v, float *out, long ld, const float *w,
                 const float *cs) {
    rows_ctx c = {x, y, v, out, T, ld, op, w, cs};
    qi_pool_for((T + 15) / 16, rows_task, &c);
}

static void mlp_in(const qi_lin *gu, const float *h, long T, float *g, float *f, qi_a8 *sc) {
    if (gu->has8 && gu->w8.glu) {
        qi_lin_fwd(gu, h, D, T, f, FF, sc);
    } else {
        qi_lin_fwd(gu, h, D, T, g, 2 * FF, sc);
        rows(OP_SWIGLU, T, g, NULL, NULL, f, D, NULL, NULL);
    }
}

/* LN(x) * v quantized straight into a: the normalized rows never exist as floats */
typedef struct {
    const float *x, *v;
    qi_a8 *a;
    long T;
} nq_ctx;

static void nq_task(void *vctx, long i, int tid) {
    nq_ctx *c = vctx;
    float buf[D] __attribute__((aligned(32)));
    long t0 = i * 16, t1 = t0 + 16 < c->T ? t0 + 16 : c->T;
    for (long t = t0; t < t1; t++) {
        qi_layernorm(c->x + t * D, buf, D, 1e-6f);
        for (int d = 0; d < D; d++)
            buf[d] *= c->v[d];
        qi_a8_set_row(c->a, t, buf);
    }
}

static void norm_quant(const float *x, const float *v, long T, qi_a8 *a) {
    qi_a8_reserve(a, T, D);
    nq_ctx c = {x, v, a, T};
    qi_pool_for((T + 15) / 16, nq_task, &c);
}

/* ------------------------------------------------------------ the prefix */

void qi_dit_prefix(qi_dit *m, qi_prefix *p, const float *ctx /* [L][D] */, long L) {
    qi_dit_prefix_img(m, p, ctx, L, NULL, 0, NULL, NULL, NULL);
}

/* The prefix with reference images (editing): the conditioning's runs of image slots are
 * replaced by those images' latents (4 latent tokens per vision token), each a segment that
 * sees everything before it and itself; text sees everything up to itself. Positions: text
 * (p,p,p) one by one; an image (p, y - (h - h/2), x - (w - w/2)), then p += max(h, w). */
void qi_dit_prefix_img(qi_dit *m, qi_prefix *p, const float *ctx, long Lc, const int32_t *slots, int nref,
                       const float *const *ref, const int *rh, const int *rw) {
    /* lay out the sequence */
    long L = 0;
    for (long i = 0; i < Lc;) {
        int tag = slots ? slots[i] : 0;
        long j = i;
        while (j < Lc && (slots ? slots[j] : 0) == tag)
            j++;
        if (tag) {
            if (tag > nref)
                qi_die("dit: image slot %d without a reference latent", tag);
            if ((j - i) * 4 != (long)rh[tag - 1] * rw[tag - 1])
                qi_die("dit: image %d has %ld vision tokens for a %dx%d latent", tag, j - i, rw[tag - 1], rh[tag - 1]);
            L += (long)rh[tag - 1] * rw[tag - 1];
        } else {
            L += j - i;
        }
        i = j;
    }
    p->L = L;
    p->img = NULL;
    p->nimg = 0;
    p->k = qi_alloc(sizeof(float) * QI_DIT_L * L * D);
    p->v = qi_alloc(sizeof(float) * QI_DIT_L * L * D);
    float *x = qi_alloc(sizeof(float) * L * D), *h = qi_alloc(sizeof(float) * L * D);
    float *q = qi_alloc(sizeof(float) * L * D), *a = qi_alloc(sizeof(float) * L * D);
    float *g = qi_alloc(sizeof(float) * L * 2 * FF), *f = qi_alloc(sizeof(float) * L * FF);
    qi_a8 sc = {0};
    float (*pos)[3] = malloc(sizeof(float) * 3 * L);
    int32_t *lim = slots ? malloc(sizeof(int32_t) * L) : NULL;
    /* txt_in over all the conditioning (image rows are dropped afterwards) */
    float *txt = qi_alloc(sizeof(float) * Lc * D), *tn = qi_alloc(sizeof(float) * Lc * D);
    rows(OP_TXTNORM, Lc, (float *)ctx, NULL, NULL, tn, D, m->txt_norm, NULL);
    qi_lin_fwd(&m->txt_in1, tn, D, Lc, txt, D, &sc);
    rows(OP_GELU, Lc, txt, NULL, NULL, NULL, D, NULL, NULL);
    qi_lin_fwd(&m->txt_in2, txt, D, Lc, tn, D, &sc);
    {
        long o = 0, position = 0;
        for (long i = 0; i < Lc;) {
            int tag = slots ? slots[i] : 0;
            long j = i;
            while (j < Lc && (slots ? slots[j] : 0) == tag)
                j++;
            if (!tag) {
                for (long t = i; t < j; t++, o++, position++) {
                    memcpy(x + o * D, tn + t * D, sizeof(float) * D);
                    pos[o][0] = pos[o][1] = pos[o][2] = (float)position;
                    if (lim)
                        lim[o] = (int32_t)(o + 1);
                }
            } else {
                const int H = rh[tag - 1], W = rw[tag - 1];
                const long n = (long)H * W;
                const float *lat = ref[tag - 1];
                float *tok = malloc(sizeof(float) * n * 64);
                for (long e = 0; e < n; e++)
                    for (int c = 0; c < 64; c++)
                        tok[e * 64 + c] = lat[c * n + e];
                qi_gemm_bf16(m->img_in.bf, D, 64, tok, 64, n, x + o * D, D);
                free(tok);
                p->img = realloc(p->img, sizeof(int32_t) * (p->nimg + n));
                for (long e = 0; e < n; e++)
                    p->img[p->nimg++] = (int32_t)(o + e);
                for (int yy = 0; yy < H; yy++)
                    for (int xx = 0; xx < W; xx++) {
                        long e = o + (long)yy * W + xx;
                        pos[e][0] = (float)position;
                        pos[e][1] = (float)(yy - (H - H / 2));
                        pos[e][2] = (float)(xx - (W - W / 2));
                        if (lim)
                            lim[e] = (int32_t)(o + n);
                    }
                o += n;
                position += H > W ? H : W;
            }
            i = j;
        }
        p->pos_next = position;
    }
    qi_free(txt);
    qi_free(tn);
    modv *mv = malloc(sizeof *mv);
    modulation(m, 0.f, mv);
    float *cs = malloc(sizeof(float) * L * 128);
    rope_table((const float (*)[3])pos, L, cs);
    for (int l = 0; l < QI_DIT_L; l++) {
        qi_dit_block *b = &m->blk[l];
        float *K = p->k + (size_t)l * L * D, *V = p->v + (size_t)l * L * D;
        rows(OP_NORM_SCALE, L, x, NULL, mv->sa, h, D, NULL, NULL);
        qi_lin_fwd(&b->q, h, D, L, q, D, &sc);
        qi_lin_fwd(&b->k, h, D, L, K, D, &sc);
        qi_lin_fwd(&b->v, h, D, L, V, D, &sc);
        rows(OP_QNORM, L, q, NULL, NULL, NULL, D, b->nq, cs);
        rows(OP_QNORM, L, K, NULL, NULL, NULL, D, b->nk, cs);
        attn_job J = {.q = q, .ldq = D, .k0 = NULL, .v0 = NULL, .n0 = 0, .k1 = K, .v1 = V, .n1 = L, .o = a, .T = L,
                      .causal = lim == NULL, .lim = lim};
        attention(&J, 1);
        qi_lin_fwd(&b->o, a, D, L, h, D, &sc);
        rows(OP_GATE_ADD, L, x, h, mv->ga, NULL, D, NULL, NULL);
        rows(OP_NORM_SCALE, L, x, NULL, mv->sm, h, D, NULL, NULL);
        mlp_in(&b->gu, h, L, g, f, &sc);
        qi_lin_fwd(&b->down, f, FF, L, h, D, &sc);
        rows(OP_GATE_ADD, L, x, h, mv->gm, NULL, D, NULL, NULL);
    }
    free(pos);
    free(lim);
    free(cs);
    free(mv);
    qi_free(x); qi_free(h); qi_free(q); qi_free(a); qi_free(g); qi_free(f);
    qi_a8_free(&sc);
}

void qi_prefix_free(qi_prefix *p) {
    qi_free(p->k);
    qi_free(p->v);
    free(p->img);
    memset(p, 0, sizeof *p);
}

/* ------------------------------------------------------------ a step */

/* lat: nb latents [64][H][W] (channel-major, as the VAE has them); out likewise */
void qi_dit_forward(qi_dit *m, int nb, const float *const *lat, const qi_prefix *const *pre, int H, int W, float t,
                    float *const *out) {
    const long n = (long)H * W, T = nb * n;
    double t0 = qi_now();
    float *x = qi_alloc(sizeof(float) * T * D), *h = qi_alloc(sizeof(float) * T * D);
    float *q = qi_alloc(sizeof(float) * T * D), *k = qi_alloc(sizeof(float) * T * D);
    float *v = qi_alloc(sizeof(float) * T * D), *a = qi_alloc(sizeof(float) * T * D);
    float *g = qi_alloc(sizeof(float) * T * 2 * FF);
    float *f = qi_alloc(sizeof(float) * T * FF);
    qi_a8 sc = {0};
    /* patchify (1x1) and img_in */
    float *tok = qi_alloc(sizeof(float) * T * 64);
    for (int b = 0; b < nb; b++)
        for (long i = 0; i < n; i++)
            for (int c = 0; c < 64; c++)
                tok[(b * n + i) * 64 + c] = lat[b][c * n + i];
    qi_gemm_bf16(m->img_in.bf, D, 64, tok, 64, T, x, D);
    modv *mv = malloc(sizeof *mv);
    modulation(m, t, mv);
    /* rope per sequence: its axis-0 position is the length of its own prefix */
    float *cs = malloc(sizeof(float) * T * 128);
    float (*pos)[3] = malloc(sizeof(float) * 3 * n);
    for (int b = 0; b < nb; b++) {
        for (int y = 0; y < H; y++)
            for (int xx = 0; xx < W; xx++) {
                long i = (long)y * W + xx;
                pos[i][0] = (float)pre[b]->pos_next;
                pos[i][1] = (float)(y - (H - H / 2));
                pos[i][2] = (float)(xx - (W - W / 2));
            }
        rope_table((const float (*)[3])pos, n, cs + b * n * 128);
    }
    free(pos);
    double tg = 0, ta = 0, tt;
    for (int l = 0; l < QI_DIT_L; l++) {
        qi_dit_block *bk = &m->blk[l];
        const int fused = !qi_env_int("QI_NOFUSE", 0) && bk->q.has8 && bk->k.has8 && bk->v.has8 && bk->o.has8 && bk->gu.has8 && bk->gu.w8.glu &&
                          bk->down.has8;
        if (fused)
            norm_quant(x, mv->sa, T, &sc);
        else
            rows(OP_NORM_SCALE, T, x, NULL, mv->sa, h, D, NULL, NULL);
        tt = qi_now();
        if (fused) {
            qi_gemm(&bk->q.w8, &sc, q, D);
            qi_gemm(&bk->k.w8, &sc, k, D);
            qi_gemm(&bk->v.w8, &sc, v, D);
        } else {
            qi_lin_fwd(&bk->q, h, D, T, q, D, &sc);
            qi_lin_fwd(&bk->k, h, D, T, k, D, &sc);
            qi_lin_fwd(&bk->v, h, D, T, v, D, &sc);
        }
        tg += qi_now() - tt;
        rows(OP_QNORM, T, q, NULL, NULL, NULL, D, bk->nq, cs);
        rows(OP_QNORM, T, k, NULL, NULL, NULL, D, bk->nk, cs);
        tt = qi_now();
        attn_job J[8];
        for (int b = 0; b < nb; b++) {
            const qi_prefix *p = pre[b];
            J[b] = (attn_job){.q = q + b * n * D, .ldq = D,
                              .k0 = p->k + (size_t)l * p->L * D, .v0 = p->v + (size_t)l * p->L * D, .n0 = p->L,
                              .k1 = k + b * n * D, .v1 = v + b * n * D, .n1 = n,
                              .o = a + b * n * D, .T = n, .causal = 0};
        }
        if (qi_env_int("QI_ATTN_CMP", 0)) {
            /* diagnosis: int8 attention against the fp32 one, per layer */
            attention(J, nb);
            float *a8 = qi_alloc(sizeof(float) * T * D);
            for (int b = 0; b < nb; b++)
                qi_attn8(NH, D, J[b].q, n, J[b].k0, J[b].v0, J[b].n0, pre[b]->img, pre[b]->nimg, J[b].k1, J[b].v1, n,
                         a8 + b * n * D);
            double e2 = 0, s2 = 0;
            for (long i = 0; i < T * D; i++) {
                e2 += (double)(a8[i] - a[i]) * (a8[i] - a[i]);
                s2 += (double)a[i] * a[i];
            }
            fprintf(stderr, "qi: layer %2d attention int8 vs fp32: rel-rms %.4f\n", l, sqrt(e2 / s2));
            qi_free(a8);
        } else if (m->int8 && qi_env_int("QI_ATTN8", 1)) {
            for (int b = 0; b < nb; b++)
                qi_attn8(NH, D, J[b].q, n, J[b].k0, J[b].v0, J[b].n0, pre[b]->img, pre[b]->nimg, J[b].k1, J[b].v1, n,
                         J[b].o);
        } else {
            attention(J, nb);
        }
        ta += qi_now() - tt;
        tt = qi_now();
        if (fused) {
            /* x += tanh(g_a) * o(a); x += tanh(g_m) * down(swiglu(gate_up(LN(x) * s_m))) */
            qi_a8_quant(&sc, a, D, T, D);
            qi_gemm_gated(&bk->o.w8, &sc, x, D, mv->ga);
            norm_quant(x, mv->sm, T, &sc);
            qi_gemm(&bk->gu.w8, &sc, f, FF);
            qi_a8_quant(&sc, f, FF, T, FF);
            qi_gemm_gated(&bk->down.w8, &sc, x, D, mv->gm);
            tg += qi_now() - tt;
            continue;
        }
        qi_lin_fwd(&bk->o, a, D, T, h, D, &sc);
        tg += qi_now() - tt;
        rows(OP_GATE_ADD, T, x, h, mv->ga, NULL, D, NULL, NULL);
        rows(OP_NORM_SCALE, T, x, NULL, mv->sm, h, D, NULL, NULL);
        tt = qi_now();
        mlp_in(&bk->gu, h, T, g, f, &sc);
        tg += qi_now() - tt;
        tt = qi_now();
        qi_lin_fwd(&bk->down, f, FF, T, h, D, &sc);
        tg += qi_now() - tt;
        rows(OP_GATE_ADD, T, x, h, mv->gm, NULL, D, NULL, NULL);
    }
    /* norm_out (scale only) and proj_out */
    rows(OP_NORM_SCALE, T, x, NULL, mv->so, h, D, NULL, NULL);
    float *po = qi_alloc(sizeof(float) * T * 64);
    qi_lin_fwd(&m->proj_out, h, D, T, po, 64, &sc);
    for (int b = 0; b < nb; b++)
        for (long i = 0; i < n; i++)
            for (int c = 0; c < 64; c++)
                out[b][c * n + i] = po[(b * n + i) * 64 + c];
    m->last_gemm = tg;
    m->last_attn = ta;
    m->last_total = qi_now() - t0;
    free(cs);
    free(mv);
    qi_free(po); qi_free(tok);
    qi_free(x); qi_free(h); qi_free(q); qi_free(k); qi_free(v); qi_free(a); qi_free(g); qi_free(f);
    qi_a8_free(&sc);
}
