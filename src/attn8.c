/* attn8.c - flash attention in int8 for the image tokens of a DiT layer.
 *
 * S = Q K^T and O = P V are both vpdpbusd products, laid out like the GEMM's tiles:
 *
 *   K is smoothed (its mean over the keys of a head is subtracted: softmax does not see a
 *   constant added to a query's scores) and quantized per key and head; packed in panels of
 *   eight keys, four dims per 32-byte step. Q is quantized per query and head, biased +128
 *   to u8, the bias paid back by a per-key correction 128 * sum(k).
 *   P (after the online softmax, so in [0, 1]) is quantized to u8 per query and block of
 *   128 keys against the block's own largest value; V per channel over all keys, packed in
 *   panels of eight dims, four keys per step. P is unsigned already: no correction.
 *
 * A task is one head and 48 queries; it sweeps the keys in blocks of 128, and for each
 * block runs its eight groups of six queries, so a block of K and V is read from L1 eight
 * times. The text prefix's keys are simply the first keys. */
#include "attn8.h"

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define HD 128
#define KB 128                 /* keys per block */
#define QG 6                   /* queries per register tile */
#define QT 48                  /* queries per task */

/* 2^x for x <= 0: degree-5 polynomial on the fraction, ~2e-6 relative - P is 8-bit and the
 * row sums need no more. Scores are kept in log2 units (log2 e is folded into Q's scale). */
static inline __m256 exp2_256(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-126.f));
    const __m256 xi = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(x, xi);
    __m256 p = _mm256_set1_ps(1.3333558146e-3f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.6181291076e-3f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.5504108665e-2f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.4022650696e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.9314718056e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_cvtps_epi32(xi), 23);
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), e));
}

#define LOG2E 1.4426950408889634f

static inline float hmax(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

static inline float hsum(__m256 v) {
    __m128 m = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    m = _mm_add_ps(m, _mm_movehl_ps(m, m));
    m = _mm_add_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

typedef struct {
    int H;                     /* heads */
    long D;                    /* row stride of q, k, v, o (floats) */
    long nq, nk, nkp;          /* queries, keys, keys padded to KB */
    const float *q;
    const float *k0, *v0;      /* prefix keys/values */
    long n0;
    const int32_t *ix;         /* the prefix rows swept in int8 (reference images) */
    long ni;
    int32_t *ex;               /* the prefix rows done exactly (text) */
    long ne;
    const float *k1, *v1;
    float *o;
    /* per head */
    int8_t *kp;                /* [H][nkp/8][32][32] */
    float *ks;                 /* [H][nkp] key scales (0 on padding) */
    int32_t *kc;               /* [H][nkp] 128 * sum(k8) */
    int8_t *vp;                /* [H][16][nkp/4][32] */
    float *vs;                 /* [H][nkp/KB][128] channel scales per key block */
    float *km;                 /* [H][128] key means */
    uint8_t *q8;               /* [H][nq][128] */
    float *qs;                 /* [H][nq] query scales (with 1/sqrt(128)) */
} at_ctx;

/* The int8 sweep covers the reference images' latent rows of the prefix (ix, ni of them) and
 * then the image's own keys; the prefix's text rows (ex, ne of them: where the attention
 * sinks are) are done in fp32 first. */
static inline const float *krow(const at_ctx *c, long j) {
    return j < c->ni ? c->k0 + (long)c->ix[j] * c->D : c->k1 + (j - c->ni) * c->D;
}
static inline const float *vrow(const at_ctx *c, long j) {
    return j < c->ni ? c->v0 + (long)c->ix[j] * c->D : c->v1 + (j - c->ni) * c->D;
}

/* the prefix's text keys exactly: scores, softmax state and O for queries [q0, q0+nr) of head
 * h, in chunks of PC keys with the sweep's online rescaling, so any length works */
#define PC 512
static void prefix_exact(const at_ctx *c, int h, long q0, int nr, float *M, float *L, float (*O)[HD]) {
    const float sc = 1.f / sqrtf((float)HD);
    float s[PC];
    const float *mu = c->km + h * HD;
    for (int r = 0; r < nr; r++) {
        const float *q = c->q + (q0 + r) * c->D + h * HD;
        /* the swept keys are smoothed by their mean: shift these scores alike */
        __m256 qm = _mm256_setzero_ps();
        for (int d = 0; d < HD; d += 8)
            qm = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(mu + d), qm);
        const float qmu = hsum(qm);
        float mx = -INFINITY, l = 0;
        __m256 o[HD / 8];
        for (int u = 0; u < HD / 8; u++)
            o[u] = _mm256_setzero_ps();
        for (long j0 = 0; j0 < c->ne; j0 += PC) {
            const int nc = (int)(c->ne - j0 < PC ? c->ne - j0 : PC);
            float cm = -INFINITY;
            for (int j = 0; j < nc; j++) {
                const float *k = c->k0 + (long)c->ex[j0 + j] * c->D + h * HD;
                __m256 a = _mm256_setzero_ps();
                for (int d = 0; d < HD; d += 8)
                    a = _mm256_fmadd_ps(_mm256_loadu_ps(q + d), _mm256_loadu_ps(k + d), a);
                s[j] = (hsum(a) - qmu) * sc * LOG2E;
                if (s[j] > cm)
                    cm = s[j];
            }
            if (cm > mx) {
                const float corr = mx == -INFINITY ? 0.f : exp2f(mx - cm);
                l *= corr;
                const __m256 cv = _mm256_set1_ps(corr);
                for (int u = 0; u < HD / 8; u++)
                    o[u] = _mm256_mul_ps(o[u], cv);
                mx = cm;
            }
            for (int j = 0; j < nc; j++) {
                const float p = exp2f(s[j] - mx);
                l += p;
                const float *v = c->v0 + (long)c->ex[j0 + j] * c->D + h * HD;
                const __m256 pv = _mm256_set1_ps(p);
                for (int u = 0; u < HD / 8; u++)
                    o[u] = _mm256_fmadd_ps(pv, _mm256_loadu_ps(v + 8 * u), o[u]);
            }
        }
        M[r] = mx;
        L[r] = l;
        for (int u = 0; u < HD / 8; u++)
            _mm256_store_ps(O[r] + 8 * u, o[u]);
    }
}

/* ------------------------------------------------------------ preparation
 *
 * Q and K are both multiplied by the same orthonormal R = H Dg / sqrt(128) (Hadamard, fixed
 * signs) before they are quantized: q.k is unchanged, a head's outlier dims are spread over
 * all 128. V's channel scales are per block of KB keys, so text-prefix and image tokens of
 * very different size do not share one. */

static float sg128[HD] __attribute__((aligned(32)));
static int rot_on = -1;

static void rot128(float *x) {
    const __m256 s1 = _mm256_setr_ps(1, -1, 1, -1, 1, -1, 1, -1);
    const __m256 s2 = _mm256_setr_ps(1, 1, -1, -1, 1, 1, -1, -1);
    const __m256 s4 = _mm256_setr_ps(1, 1, 1, 1, -1, -1, -1, -1);
    __m256 v[16];
    for (int i = 0; i < 16; i++) {
        __m256 a = _mm256_mul_ps(_mm256_loadu_ps(x + 8 * i), _mm256_load_ps(sg128 + 8 * i));
        a = _mm256_fmadd_ps(a, s1, _mm256_permute_ps(a, 0xB1));
        a = _mm256_fmadd_ps(a, s2, _mm256_permute_ps(a, 0x4E));
        a = _mm256_fmadd_ps(a, s4, _mm256_permute2f128_ps(a, a, 1));
        v[i] = a;
    }
    for (int hh = 1; hh < 16; hh <<= 1)
        for (int i = 0; i < 16; i += 2 * hh)
            for (int j = i; j < i + hh; j++) {
                __m256 a = v[j], b = v[j + hh];
                v[j] = _mm256_add_ps(a, b);
                v[j + hh] = _mm256_sub_ps(a, b);
            }
    const __m256 sc = _mm256_set1_ps(0.08838834764831845f);
    for (int i = 0; i < 16; i++)
        _mm256_storeu_ps(x + 8 * i, _mm256_mul_ps(v[i], sc));
}

/* 128 floats -> int8 with one scale (amax / 127); returns the scale, *sum gets sum(q) */
static inline float quant128(const float *x, int8_t *q, int32_t *sum) {
    const __m256 sm = _mm256_set1_ps(-0.0f);
    __m256 mx = _mm256_setzero_ps();
    for (int d = 0; d < HD; d += 8)
        mx = _mm256_max_ps(mx, _mm256_andnot_ps(sm, _mm256_loadu_ps(x + d)));
    const float amax = hmax(mx);
    const __m256 id = _mm256_set1_ps(amax > 0 ? 127.f / amax : 0.f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    __m256i acc = _mm256_setzero_si256();
    for (int d = 0; d < HD; d += 32) {
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + d), id));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + d + 8), id));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + d + 16), id));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + d + 24), id));
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3)));
        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(i0, i2), perm);
        _mm256_storeu_si256((__m256i *)(q + d), i0);
    }
    if (sum) {
        __m128i h = _mm_add_epi32(_mm256_extracti128_si256(acc, 1), _mm256_castsi256_si128(acc));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xB1));
        *sum = _mm_cvtsi128_si32(h);
    }
    return amax / 127.f;
}

static void kmean_task(void *vctx, long h, int tid) {
    at_ctx *c = vctx;
    double mu[HD] = {0};
    for (long j = 0; j < c->nk; j++) {
        const float *k = krow(c, j) + h * HD;
        for (int d = 0; d < HD; d++)
            mu[d] += k[d];
    }
    for (int d = 0; d < HD; d++)
        c->km[h * HD + d] = (float)(mu[d] / c->nk);
}

/* one head's block of KB keys: K and V */
static void kv_task(void *vctx, long idx, int tid) {
    at_ctx *c = vctx;
    const long nkb = c->nkp / KB;
    const int h = (int)(idx / nkb);
    const long kb = idx % nkb;
    const long nk = c->nk, nkp = c->nkp;
    const float *m = c->km + h * HD;
    int8_t *kp = c->kp + (size_t)h * nkp * HD;
    float *ks = c->ks + (size_t)h * nkp;
    int32_t *kc = c->kc + (size_t)h * nkp;
    for (long j = kb * KB; j < (kb + 1) * KB; j++) {
        int8_t q[HD];
        if (j < nk) {
            const float *k = krow(c, j) + h * HD;
            float x[HD] __attribute__((aligned(32))), amax = 0;
            for (int d = 0; d < HD; d++)
                x[d] = k[d] - m[d];
            if (rot_on)
                rot128(x);
            int32_t sum;
            (void)amax;
            ks[j] = quant128(x, q, &sum);
            kc[j] = 128 * sum;
        } else {
            memset(q, 0, sizeof q);
            ks[j] = 0;
            kc[j] = 0;
        }
        /* panel j/8, lane j%8: step st holds dims 4st..4st+3 */
        int8_t *dst = kp + (size_t)(j / 8) * (32 * 32) + (j % 8) * 4;
        for (int st = 0; st < 32; st++)
            memcpy(dst + st * 32, q + 4 * st, 4);
    }
    /* V: per channel over this block */
    float *vs = c->vs + ((size_t)h * nkb + kb) * HD;
    float vmax[HD] = {0};
    for (long j = kb * KB; j < (kb + 1) * KB && j < nk; j++) {
        const float *v = vrow(c, j) + h * HD;
        for (int d = 0; d < HD; d++)
            vmax[d] = fmaxf(vmax[d], fabsf(v[d]));
    }
    float iv[HD];
    for (int d = 0; d < HD; d++) {
        vs[d] = vmax[d] / 127.f;
        iv[d] = vs[d] > 0 ? 1.f / vs[d] : 0.f;
    }
    int8_t *vp = c->vp + (size_t)h * nkp * HD;
    const long nsteps = nkp / 4;
    for (long j = kb * KB; j < (kb + 1) * KB; j++) {
        const float *v = j < nk ? vrow(c, j) + h * HD : NULL;
        for (int d = 0; d < HD; d++) {
            int8_t q = v ? (int8_t)lrintf(v[d] * iv[d]) : 0;
            /* dim panel d/8, step j/4, lane d%8, byte j%4 */
            vp[((size_t)(d / 8) * nsteps + j / 4) * 32 + (d % 8) * 4 + (j % 4)] = q;
        }
    }
}

#define QCH 256
static void q_task(void *vctx, long idx, int tid) {
    at_ctx *c = vctx;
    const long nqc = (c->nq + QCH - 1) / QCH;
    const int h = (int)(idx / nqc);
    const long i0 = (idx % nqc) * QCH, i1 = i0 + QCH < c->nq ? i0 + QCH : c->nq;
    const float qscale = 1.f / sqrtf((float)HD);
    uint8_t *q8 = c->q8 + (size_t)h * c->nq * HD;
    float *qs = c->qs + (size_t)h * c->nq;
    for (long i = i0; i < i1; i++) {
        float x[HD] __attribute__((aligned(32)));
        memcpy(x, c->q + i * c->D + h * HD, sizeof x);
        if (rot_on)
            rot128(x);
        int8_t t8[HD] __attribute__((aligned(32)));
        const float s = quant128(x, t8, NULL);
        const __m256i bias = _mm256_set1_epi8((char)0x80);
        for (int d = 0; d < HD; d += 32)
            _mm256_storeu_si256((__m256i *)(q8 + i * HD + d),
                                _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(t8 + d)), bias));
        qs[i] = s * qscale * LOG2E;
    }
}

/* ------------------------------------------------------------ the sweep */

double qi_attn8_prep_s, qi_attn8_sweep_s;

/* scores of QG queries against 16 keys (two panels) */
static inline void qk_tile(const uint8_t *q8, const int8_t *kp0, __m256 *s0, __m256 *s1, const float *qs,
                           const float *ks, const int32_t *kc) {
    __m256i a0[QG], a1[QG];
    for (int t = 0; t < QG; t++)
        a0[t] = a1[t] = _mm256_setzero_si256();
    const int8_t *kp1 = kp0 + 32 * 32;
    for (int st = 0; st < 32; st++) {
        const __m256i w0 = _mm256_load_si256((const __m256i *)(kp0 + st * 32));
        const __m256i w1 = _mm256_load_si256((const __m256i *)(kp1 + st * 32));
        for (int t = 0; t < QG; t++) {
            int32_t xv;
            memcpy(&xv, q8 + t * HD + st * 4, 4);
            const __m256i b = _mm256_set1_epi32(xv);
            a0[t] = _mm256_dpbusd_avx_epi32(a0[t], b, w0);
            a1[t] = _mm256_dpbusd_avx_epi32(a1[t], b, w1);
        }
    }
    const __m256 k0 = _mm256_loadu_ps(ks), k1 = _mm256_loadu_ps(ks + 8);
    const __m256i c0 = _mm256_loadu_si256((const __m256i *)kc), c1 = _mm256_loadu_si256((const __m256i *)(kc + 8));
    for (int t = 0; t < QG; t++) {
        const __m256 qv = _mm256_set1_ps(qs[t]);
        s0[t] = _mm256_mul_ps(_mm256_mul_ps(qv, k0), _mm256_cvtepi32_ps(_mm256_sub_epi32(a0[t], c0)));
        s1[t] = _mm256_mul_ps(_mm256_mul_ps(qv, k1), _mm256_cvtepi32_ps(_mm256_sub_epi32(a1[t], c1)));
    }
}

/* QG queries' P (u8, [QG][KB]) against 16 dims over KB keys: int32 sums */
static inline void pv_tile(const uint8_t *p8, const int8_t *vp0, long nsteps, __m256i *a0, __m256i *a1) {
    for (int t = 0; t < QG; t++)
        a0[t] = a1[t] = _mm256_setzero_si256();
    const int8_t *vp1 = vp0 + nsteps * 32;
    for (int st = 0; st < KB / 4; st++) {
        const __m256i w0 = _mm256_load_si256((const __m256i *)(vp0 + st * 32));
        const __m256i w1 = _mm256_load_si256((const __m256i *)(vp1 + st * 32));
        for (int t = 0; t < QG; t++) {
            int32_t xv;
            memcpy(&xv, p8 + t * KB + st * 4, 4);
            const __m256i b = _mm256_set1_epi32(xv);
            a0[t] = _mm256_dpbusd_avx_epi32(a0[t], b, w0);
            a1[t] = _mm256_dpbusd_avx_epi32(a1[t], b, w1);
        }
    }
}

static void sweep_task(void *vctx, long idx, int tid) {
    at_ctx *c = vctx;
    const long nqb = (c->nq + QT - 1) / QT;
    const int h = (int)(idx / nqb);
    const long q0 = (idx % nqb) * QT;
    const long q1 = q0 + QT < c->nq ? q0 + QT : c->nq;
    const long nkp = c->nkp, nsteps = nkp / 4;
    const int8_t *kp = c->kp + (size_t)h * nkp * HD;
    const float *ks = c->ks + (size_t)h * nkp;
    const int32_t *kc = c->kc + (size_t)h * nkp;
    const int8_t *vp = c->vp + (size_t)h * nkp * HD;
    const float *vsb = c->vs + (size_t)h * (nkp / KB) * HD;
    const uint8_t *q8 = c->q8 + (size_t)h * c->nq * HD;
    const float *qs = c->qs + (size_t)h * c->nq;

    /* padded so every group is a full QG: rows past q1 are computed and discarded */
    static __thread uint8_t qpad[QT * HD] __attribute__((aligned(64)));
    static __thread float qspad[QT];
    static __thread float O[QT][HD] __attribute__((aligned(32)));
    static __thread float M[QT], L[QT];
    static __thread uint8_t P8[QG * KB] __attribute__((aligned(32)));
    static __thread float S[QG][KB] __attribute__((aligned(32)));
    const long nq = q1 - q0;
    const int ng = (int)((nq + QG - 1) / QG);
    memcpy(qpad, q8 + q0 * HD, nq * HD);
    memset(qpad + nq * HD, 128, (QT - nq) * HD);
    memcpy(qspad, qs + q0, sizeof(float) * nq);
    for (long i = nq; i < QT; i++)
        qspad[i] = 0;
    for (int i = 0; i < QT; i++) {
        M[i] = -INFINITY;
        L[i] = 0;
    }
    memset(O, 0, sizeof O);
    if (c->ne > 0)
        prefix_exact(c, h, q0, (int)nq, M, L, O);
    const long nkb = nkp / KB;
    for (long kb = 0; kb < nkb; kb++) {
        const long kbase = kb * KB;
        const long kvalid = c->nk - kbase < KB ? c->nk - kbase : KB;
        for (int g = 0; g < ng; g++) {
            const uint8_t *qg = qpad + g * QG * HD;
            const float *qsg = qspad + g * QG;
            /* scores, and each query's largest in this block */
            __m256 bm[QG];
            for (int t = 0; t < QG; t++)
                bm[t] = _mm256_set1_ps(-INFINITY);
            for (int pp = 0; pp < KB / 16; pp++) {
                __m256 s0[QG], s1[QG];
                const long kk = kbase + pp * 16;
                qk_tile(qg, kp + (size_t)(kk / 8) * (32 * 32), s0, s1, qsg, ks + kk, kc + kk);
                for (int t = 0; t < QG; t++) {
                    _mm256_store_ps(&S[t][pp * 16], s0[t]);
                    _mm256_store_ps(&S[t][pp * 16 + 8], s1[t]);
                    bm[t] = _mm256_max_ps(bm[t], _mm256_max_ps(s0[t], s1[t]));
                }
            }
            if (kvalid < KB)
                for (int t = 0; t < QG; t++) {
                    for (long j = kvalid; j < KB; j++)
                        S[t][j] = -INFINITY;
                    __m256 mx = _mm256_set1_ps(-INFINITY);
                    for (int j = 0; j < KB; j += 8)
                        mx = _mm256_max_ps(mx, _mm256_load_ps(&S[t][j]));
                    bm[t] = mx;
                }
            /* online softmax; P quantized per query against this block's largest p */
            float corr[QG], psc[QG];
            for (int t = 0; t < QG; t++) {
                const int r = g * QG + t;
                float bmax = hmax(bm[t]);
                float mnew = M[r] > bmax ? M[r] : bmax;
                corr[t] = M[r] == -INFINITY ? 0.f : exp2f(M[r] - mnew);
                M[r] = mnew;
                float pmax = exp2f(bmax - mnew); /* the block's largest p */
                const __m256 mv = _mm256_set1_ps(mnew);
                const __m256 qsc = _mm256_set1_ps(pmax > 0 ? 255.f / pmax : 0.f);
                __m256 sum = _mm256_setzero_ps();
                for (int j = 0; j < KB; j += 32) {
                    __m256 p0 = exp2_256(_mm256_sub_ps(_mm256_load_ps(&S[t][j]), mv));
                    __m256 p1 = exp2_256(_mm256_sub_ps(_mm256_load_ps(&S[t][j + 8]), mv));
                    __m256 p2 = exp2_256(_mm256_sub_ps(_mm256_load_ps(&S[t][j + 16]), mv));
                    __m256 p3 = exp2_256(_mm256_sub_ps(_mm256_load_ps(&S[t][j + 24]), mv));
                    sum = _mm256_add_ps(sum, _mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3)));
                    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(p0, qsc));
                    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(p1, qsc));
                    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(p2, qsc));
                    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(p3, qsc));
                    i0 = _mm256_packus_epi32(i0, i1);
                    i2 = _mm256_packus_epi32(i2, i3);
                    i0 = _mm256_packus_epi16(i0, i2);
                    i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                    _mm256_store_si256((__m256i *)(P8 + t * KB + j), i0);
                }
                L[r] = L[r] * corr[t] + hsum(sum);
                psc[t] = pmax / 255.f;
            }
            /* O = O * corr + psc * vs * (P8 . V8) */
            for (int dp = 0; dp < HD / 16; dp++) {
                __m256i a0[QG], a1[QG];
                pv_tile(P8, vp + ((size_t)(2 * dp) * nsteps + kbase / 4) * 32, nsteps, a0, a1);
                const float *vs = vsb + kb * HD;
                const __m256 v0 = _mm256_loadu_ps(vs + dp * 16), v1 = _mm256_loadu_ps(vs + dp * 16 + 8);
                for (int t = 0; t < QG; t++) {
                    float *o = O[g * QG + t] + dp * 16;
                    const __m256 cr = _mm256_set1_ps(corr[t]), ps = _mm256_set1_ps(psc[t]);
                    __m256 r0 = _mm256_mul_ps(_mm256_load_ps(o), cr);
                    __m256 r1 = _mm256_mul_ps(_mm256_load_ps(o + 8), cr);
                    r0 = _mm256_fmadd_ps(_mm256_mul_ps(ps, v0), _mm256_cvtepi32_ps(a0[t]), r0);
                    r1 = _mm256_fmadd_ps(_mm256_mul_ps(ps, v1), _mm256_cvtepi32_ps(a1[t]), r1);
                    _mm256_store_ps(o, r0);
                    _mm256_store_ps(o + 8, r1);
                }
            }
        }
    }
    for (long i = 0; i < nq; i++) {
        float *o = c->o + (q0 + i) * c->D + h * HD;
        const float inv = L[i] > 0 ? 1.f / L[i] : 0.f;
        for (int d = 0; d < HD; d++)
            o[d] = O[i][d] * inv;
    }
}

void qi_attn8(int H, long D, const float *q, long nq, const float *k0, const float *v0, long n0,
              const int32_t *img0, long nimg0, const float *k1, const float *v1, long n1, float *o) {
    at_ctx c = {.H = H, .D = D, .nq = nq, .q = q, .k0 = k0, .v0 = v0, .n0 = n0, .k1 = k1, .v1 = v1, .o = o};
    c.ix = img0;
    c.ni = img0 ? nimg0 : 0;
    c.ex = malloc(sizeof(int32_t) * (n0 > 0 ? n0 : 1));
    for (long j = 0, t = 0; j < n0; j++) {
        while (t < c.ni && c.ix[t] < j)
            t++;
        if (t < c.ni && c.ix[t] == j)
            continue;
        c.ex[c.ne++] = (int32_t)j;
    }
    c.nk = c.ni + n1;
    c.nkp = (c.nk + KB - 1) / KB * KB;
    c.kp = qi_alloc((size_t)H * c.nkp * HD);
    c.ks = qi_alloc(sizeof(float) * H * c.nkp);
    c.kc = qi_alloc(sizeof(int32_t) * H * c.nkp);
    c.vp = qi_alloc((size_t)H * c.nkp * HD);
    c.vs = qi_alloc(sizeof(float) * H * (c.nkp / KB) * HD);
    c.km = qi_alloc(sizeof(float) * H * HD);
    if (rot_on < 0) {
        rot_on = qi_env_int("QI_A8_ROT", 1);
        uint32_t r = 0x9E3779B9u;
        for (int i = 0; i < HD; i++) {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            sg128[i] = (r >> 9) & 1 ? -1.f : 1.f;
        }
    }
    c.q8 = qi_alloc((size_t)H * nq * HD);
    c.qs = qi_alloc(sizeof(float) * H * nq);
    double t0 = qi_now();
    qi_pool_for(H, kmean_task, &c);
    qi_pool_for((long)H * (c.nkp / KB), kv_task, &c);
    qi_pool_for((long)H * ((nq + QCH - 1) / QCH), q_task, &c);
    double t1 = qi_now();
    qi_pool_for((long)H * ((nq + QT - 1) / QT), sweep_task, &c);
    qi_attn8_prep_s += t1 - t0;
    qi_attn8_sweep_s += qi_now() - t1;
    qi_free(c.kp);
    qi_free(c.ks);
    qi_free(c.kc);
    qi_free(c.vp);
    qi_free(c.vs);
    qi_free(c.km);
    qi_free(c.q8);
    qi_free(c.qs);
    free(c.ex);
}
