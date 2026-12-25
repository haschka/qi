/* gemm.c - the int8 matrix product every large layer of the engine runs on.
 *
 * Layout (see qi.h): weights in panels of eight rows; per 256-wide block of K, 64 steps
 * of 32 bytes, each step eight rows x four consecutive k. Activations are u8 biased by
 * +128 with a scale per (token, 256 block). One vpdpbusd of a 4-byte activation
 * broadcast against a 32-byte step adds four products into each of eight rows' lanes.
 *
 * The register tile is two panels (16 rows) by six tokens: twelve int32 accumulators,
 * two weight registers and one broadcast - fifteen of sixteen ymm. The float work
 * (subtract the bias correction, convert, scale, accumulate) happens once per 256 of K
 * per accumulator, against 64 dot products: under 5 % of the instructions. */
#include "qi.h"

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------ rotation
 *
 * Every 256-wide block of a weight row and of an activation row is multiplied by the same
 * orthonormal matrix R = H D / 16 (H the Sylvester Hadamard matrix, D a fixed diagonal of
 * signs) before it is quantized. R^T R = I, so the product is unchanged; what changes is
 * that a block's energy is spread over all 256 values, so one outlier channel no longer
 * sets the scale that every other channel of its block is rounded to. */

int qi_rotate = 1;
static float sgn256[QI_QB] __attribute__((aligned(32)));

static void sgn_init(void) {
    static int done;
    if (done)
        return;
    qi_rotate = qi_env_int("QI_ROTATE", 1);
    uint32_t s = 0x2545F491u;
    for (int i = 0; i < QI_QB; i++) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        sgn256[i] = (s >> 7) & 1 ? -1.f : 1.f;
    }
    done = 1;
}

/* in place: x <- H D x / 16 */
static void rot256(float *x) {
    const __m256 s1 = _mm256_setr_ps(1, -1, 1, -1, 1, -1, 1, -1);
    const __m256 s2 = _mm256_setr_ps(1, 1, -1, -1, 1, 1, -1, -1);
    const __m256 s4 = _mm256_setr_ps(1, 1, 1, 1, -1, -1, -1, -1);
    const __m256 sc = _mm256_set1_ps(1.f / 16.f);
    __m256 v[32];
    for (int i = 0; i < 32; i++) {
        __m256 a = _mm256_mul_ps(_mm256_loadu_ps(x + 8 * i), _mm256_load_ps(sgn256 + 8 * i));
        a = _mm256_fmadd_ps(a, s1, _mm256_permute_ps(a, 0xB1));
        a = _mm256_fmadd_ps(a, s2, _mm256_permute_ps(a, 0x4E));
        a = _mm256_fmadd_ps(a, s4, _mm256_permute2f128_ps(a, a, 1));
        v[i] = a;
    }
    for (int h = 1; h < 32; h <<= 1)
        for (int i = 0; i < 32; i += 2 * h)
            for (int j = i; j < i + h; j++) {
                __m256 a = v[j], b = v[j + h];
                v[j] = _mm256_add_ps(a, b);
                v[j + h] = _mm256_sub_ps(a, b);
            }
    for (int i = 0; i < 32; i++)
        _mm256_storeu_ps(x + 8 * i, _mm256_mul_ps(v[i], sc));
}

/* ------------------------------------------------------------ weights */

static void pack_rows(qi_w8 *w, const float *rows8 /* [8][K] */, long panel) {
    const long K = w->K, nb = w->nb;
    for (long b = 0; b < nb; b++) {
        int8_t q[8][QI_QB];
        for (int j = 0; j < 8; j++) {
            float x[QI_QB] __attribute__((aligned(32)));
            memcpy(x, rows8 + (size_t)j * K + b * QI_QB, sizeof x);
            if (qi_rotate)
                rot256(x);
            float amax = 0;
            for (int k = 0; k < QI_QB; k++)
                amax = fmaxf(amax, fabsf(x[k]));
            float d = amax / 127.f, id = d > 0 ? 1.f / d : 0.f;
            int32_t sum = 0;
            for (int k = 0; k < QI_QB; k++) {
                int v = (int)nearbyintf(x[k] * id);
                v = v > 127 ? 127 : v < -127 ? -127 : v;
                q[j][k] = (int8_t)v;
                sum += v;
            }
            w->s[(panel * nb + b) * 8 + j] = d;
            w->c[(panel * nb + b) * 8 + j] = 128 * sum;
        }
        int8_t *dst = w->q + ((size_t)panel * nb + b) * (QI_QB * 8);
        for (int st = 0; st < QI_QB / 4; st++)
            for (int j = 0; j < 8; j++)
                for (int kk = 0; kk < 4; kk++)
                    dst[st * 32 + j * 4 + kk] = q[j][st * 4 + kk];
    }
}

static void w8_alloc(qi_w8 *w, long N, long K) {
    sgn_init();
    if (K % QI_QB)
        qi_die("qi_w8: K=%ld is not a multiple of %d", K, QI_QB);
    long Np = (N + 15) & ~15L;
    w->N = N;
    w->K = K;
    w->nb = K / QI_QB;
    w->q = qi_alloc((size_t)Np * K);
    w->s = qi_alloc((size_t)(Np / 8) * w->nb * 8 * sizeof(float));
    w->c = qi_alloc((size_t)(Np / 8) * w->nb * 8 * sizeof(int32_t));
    w->bias = NULL;
    w->glu = 0;
}

typedef struct {
    qi_w8 *w;
    const uint16_t *bf;
    const float *f;
    const int32_t *map;
} pack_ctx;

static void pack_task(void *vctx, long panel, int tid) {
    pack_ctx *c = vctx;
    qi_w8 *w = c->w;
    const long K = w->K;
    float *rows = malloc(sizeof(float) * 8 * K);
    for (int j = 0; j < 8; j++) {
        long r = panel * 8 + j;
        float *dst = rows + (size_t)j * K;
        if (r >= w->N) {
            memset(dst, 0, sizeof(float) * K);
        } else if (c->bf) {
            const uint16_t *src = c->bf + (size_t)(c->map ? c->map[r] : r) * K;
            for (long k = 0; k < K; k++)
                dst[k] = qi_bf16_to_f32(src[k]);
        } else {
            memcpy(dst, c->f + (size_t)r * K, sizeof(float) * K);
        }
    }
    pack_rows(w, rows, panel);
    free(rows);
}

void qi_w8_from_bf16_map(qi_w8 *w, const uint16_t *src, long N, long K, const int32_t *map) {
    w8_alloc(w, N, K);
    pack_ctx c = {w, src, NULL, map};
    qi_pool_for((N + 15) / 16 * 2, pack_task, &c);
}

void qi_w8_from_bf16(qi_w8 *w, const uint16_t *src, long N, long K) {
    w8_alloc(w, N, K);
    pack_ctx c = {w, src, NULL, NULL};
    qi_pool_for((N + 15) / 16 * 2, pack_task, &c);
}

void qi_w8_from_f32(qi_w8 *w, const float *src, long N, long K) {
    w8_alloc(w, N, K);
    pack_ctx c = {w, NULL, src, NULL};
    qi_pool_for((N + 15) / 16 * 2, pack_task, &c);
}

void qi_w8_free(qi_w8 *w) {
    qi_free(w->q);
    qi_free(w->s);
    qi_free(w->c);
    qi_free(w->bias);
    memset(w, 0, sizeof *w);
}

/* ------------------------------------------------------------ activations */

void qi_a8_reserve(qi_a8 *a, long T, long K) {
    long nb = K / QI_QB;
    if (K % QI_QB)
        qi_die("qi_a8: K=%ld is not a multiple of %d", K, QI_QB);
    /* tokens are padded to a multiple of 6 with zero rows so the kernel never branches */
    long Tp = (T + 5) / 6 * 6;
    if ((size_t)Tp * K > (size_t)a->cap) {
        qi_free(a->q);
        qi_free(a->s);
        a->cap = (long)((size_t)Tp * K);
        a->q = qi_alloc((size_t)Tp * K);
        a->s = qi_alloc(sizeof(float) * (size_t)Tp * nb);
    }
    a->T = T;
    a->K = K;
    a->nb = nb;
    /* pad rows: value 128 (= zero), scale 0 */
    if (Tp > T) {
        memset(a->q + (size_t)T * K, 128, (size_t)(Tp - T) * K);
        memset(a->s + (size_t)T * nb, 0, sizeof(float) * (size_t)(Tp - T) * nb);
    }
}

void qi_a8_free(qi_a8 *a) {
    qi_free(a->q);
    qi_free(a->s);
    memset(a, 0, sizeof *a);
}

static inline float hmax8(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

static void quant_row(const float *x, long K, uint8_t *q, float *s) {
    const __m256 sm = _mm256_set1_ps(-0.0f);
    const __m256i bias = _mm256_set1_epi8((char)0x80);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    float rb[QI_QB] __attribute__((aligned(32)));
    for (long b = 0; b < K / QI_QB; b++) {
        const float *xb = x + b * QI_QB;
        if (qi_rotate) {
            memcpy(rb, xb, sizeof rb);
            rot256(rb);
            xb = rb;
        }
        __m256 mx = _mm256_setzero_ps();
        for (int j = 0; j < QI_QB; j += 8)
            mx = _mm256_max_ps(mx, _mm256_andnot_ps(sm, _mm256_loadu_ps(xb + j)));
        float amax = hmax8(mx);
        const __m256 id = _mm256_set1_ps(amax > 0 ? 127.f / amax : 0.f);
        for (int j = 0; j < QI_QB; j += 32) {
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + j), id));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 8), id));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 16), id));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + j + 24), id));
            i0 = _mm256_packs_epi32(i0, i1);
            i2 = _mm256_packs_epi32(i2, i3);
            i0 = _mm256_packs_epi16(i0, i2);
            i0 = _mm256_permutevar8x32_epi32(i0, perm);
            _mm256_storeu_si256((__m256i *)(q + b * QI_QB + j), _mm256_xor_si256(i0, bias));
        }
        s[b] = amax / 127.f;
    }
}

void qi_a8_set_row(qi_a8 *a, long t, const float *x) {
    quant_row(x, a->K, a->q + (size_t)t * a->K, a->s + (size_t)t * a->nb);
}

void qi_a8_quant_rows(qi_a8 *a, const float *x, long ldx, long t0, long t1) {
    for (long t = t0; t < t1; t++)
        quant_row(x + (size_t)t * ldx, a->K, a->q + (size_t)t * a->K, a->s + (size_t)t * a->nb);
}

typedef struct {
    qi_a8 *a;
    const float *x;
    long ldx;
    long per;
} quant_ctx;

static void quant_task(void *vctx, long i, int tid) {
    quant_ctx *c = vctx;
    long t0 = i * c->per, t1 = t0 + c->per;
    if (t1 > c->a->T)
        t1 = c->a->T;
    qi_a8_quant_rows(c->a, c->x, c->ldx, t0, t1);
}

void qi_a8_quant(qi_a8 *a, const float *x, long ldx, long T, long K) {
    sgn_init();
    qi_a8_reserve(a, T, K);
    quant_ctx c = {a, x, ldx, 16};
    qi_pool_for((T + 15) / 16, quant_task, &c);
}

/* ------------------------------------------------------------ the kernel */

/* silu(x) = x / (1 + e^-x), with a polynomial 2^y (|rel err| ~2e-6) */
static inline __m256 silu256(__m256 x) {
    __m256 y = _mm256_mul_ps(x, _mm256_set1_ps(-1.4426950408889634f));
    y = _mm256_min_ps(_mm256_max_ps(y, _mm256_set1_ps(-126.f)), _mm256_set1_ps(126.f));
    const __m256 yi = _mm256_round_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(y, yi);
    __m256 p = _mm256_set1_ps(1.3333558146e-3f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.6181291076e-3f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.5504108665e-2f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.4022650696e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.9314718056e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_cvtps_epi32(yi), 23);
    const __m256 ex = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), e));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.f), ex));
}

/* NT tokens (1..6) against two panels, over all of K; adds into nothing - writes y */
#define KERNEL(NT)                                                                              \
    static void __attribute__((noinline)) kern_##NT(const qi_w8 *w, long panel, const qi_a8 *a, \
                                                     long t0, float *y, long ldy,              \
                                                     const float *gate) {                      \
        const long K = w->K, nb = w->nb;                                                        \
        const int8_t *W0 = w->q + (size_t)panel * nb * (QI_QB * 8);                             \
        const int8_t *W1 = W0 + (size_t)nb * (QI_QB * 8);                                       \
        const float *s0 = w->s + (size_t)panel * nb * 8, *s1 = s0 + nb * 8;                     \
        const int32_t *c0 = w->c + (size_t)panel * nb * 8, *c1 = c0 + nb * 8;                   \
        const uint8_t *X = a->q + (size_t)t0 * K;                                               \
        const float *xs = a->s + (size_t)t0 * nb;                                               \
        __m256 f0[NT], f1[NT];                                                                  \
        for (int t = 0; t < NT; t++)                                                            \
            f0[t] = f1[t] = _mm256_setzero_ps();                                                \
        for (long b = 0; b < nb; b++) {                                                         \
            __m256i a0[NT], a1[NT];                                                             \
            for (int t = 0; t < NT; t++)                                                        \
                a0[t] = a1[t] = _mm256_setzero_si256();                                         \
            const int8_t *w0 = W0 + b * (QI_QB * 8), *w1 = W1 + b * (QI_QB * 8);                \
            const uint8_t *xb = X + b * QI_QB;                                                  \
            for (int st = 0; st < QI_QB / 4; st++) {                                            \
                const __m256i v0 = _mm256_load_si256((const __m256i *)(w0 + st * 32));          \
                const __m256i v1 = _mm256_load_si256((const __m256i *)(w1 + st * 32));          \
                for (int t = 0; t < NT; t++) {                                                  \
                    int32_t xv;                                                                 \
                    memcpy(&xv, xb + (size_t)t * K + st * 4, 4);                                \
                    const __m256i bx = _mm256_set1_epi32(xv);                                   \
                    a0[t] = _mm256_dpbusd_avx_epi32(a0[t], bx, v0);                             \
                    a1[t] = _mm256_dpbusd_avx_epi32(a1[t], bx, v1);                             \
                }                                                                               \
            }                                                                                   \
            const __m256 ws0 = _mm256_load_ps(s0 + b * 8), ws1 = _mm256_load_ps(s1 + b * 8);    \
            const __m256i cc0 = _mm256_load_si256((const __m256i *)(c0 + b * 8));               \
            const __m256i cc1 = _mm256_load_si256((const __m256i *)(c1 + b * 8));               \
            for (int t = 0; t < NT; t++) {                                                      \
                const __m256 sx = _mm256_set1_ps(xs[(size_t)t * nb + b]);                       \
                f0[t] = _mm256_fmadd_ps(_mm256_mul_ps(ws0, sx),                                 \
                                        _mm256_cvtepi32_ps(_mm256_sub_epi32(a0[t], cc0)), f0[t]); \
                f1[t] = _mm256_fmadd_ps(_mm256_mul_ps(ws1, sx),                                 \
                                        _mm256_cvtepi32_ps(_mm256_sub_epi32(a1[t], cc1)), f1[t]); \
            }                                                                                   \
        }                                                                                       \
        const float *bias = w->bias;                                                            \
        if (w->glu) {                                                                           \
            for (int t = 0; t < NT; t++)                                                        \
                _mm256_storeu_ps(y + (size_t)(t0 + t) * ldy + (panel / 2) * 8,                  \
                                 _mm256_mul_ps(silu256(f0[t]), f1[t]));                         \
            return;                                                                             \
        }                                                                                       \
        if (gate) { /* y += gate * (W a): a gated residual branch */                            \
            const __m256 g0 = _mm256_loadu_ps(gate + panel * 8);                                \
            const __m256 g1 = _mm256_loadu_ps(gate + panel * 8 + 8);                            \
            for (int t = 0; t < NT; t++) {                                                      \
                float *yr = y + (size_t)(t0 + t) * ldy + panel * 8;                             \
                _mm256_storeu_ps(yr, _mm256_fmadd_ps(g0, f0[t], _mm256_loadu_ps(yr)));          \
                _mm256_storeu_ps(yr + 8, _mm256_fmadd_ps(g1, f1[t], _mm256_loadu_ps(yr + 8)));  \
            }                                                                                   \
            return;                                                                             \
        }                                                                                       \
        for (int t = 0; t < NT; t++) {                                                          \
            float *yr = y + (size_t)(t0 + t) * ldy + panel * 8;                                 \
            __m256 r0 = f0[t], r1 = f1[t];                                                      \
            if (bias) {                                                                         \
                r0 = _mm256_add_ps(r0, _mm256_loadu_ps(bias + panel * 8));                      \
                r1 = _mm256_add_ps(r1, _mm256_loadu_ps(bias + panel * 8 + 8));                  \
            }                                                                                   \
            _mm256_storeu_ps(yr, r0);                                                           \
            _mm256_storeu_ps(yr + 8, r1);                                                       \
        }                                                                                       \
    }

KERNEL(6)
KERNEL(5)
KERNEL(4)
KERNEL(3)
KERNEL(2)
KERNEL(1)

static void gemm_tile(const qi_w8 *w, const qi_a8 *a, float *y, long ldy, long r0, long r1, long t0, long t1,
                      const float *gate) {
    for (long r = r0; r < r1; r += 16) {
        long panel = r / 8;
        long t = t0;
        for (; t + 6 <= t1; t += 6)
            kern_6(w, panel, a, t, y, ldy, gate);
        switch (t1 - t) {
        case 5: kern_5(w, panel, a, t, y, ldy, gate); break;
        case 4: kern_4(w, panel, a, t, y, ldy, gate); break;
        case 3: kern_3(w, panel, a, t, y, ldy, gate); break;
        case 2: kern_2(w, panel, a, t, y, ldy, gate); break;
        case 1: kern_1(w, panel, a, t, y, ldy, gate); break;
        default: break;
        }
    }
}

void qi_gemm_tile(const qi_w8 *w, const qi_a8 *a, float *y, long ldy, long r0, long r1, long t0, long t1) {
    gemm_tile(w, a, y, ldy, r0, r1, t0, t1, NULL);
}

/* Tasks: token super-blocks of SB tokens outermost (their activations stay in L3), then
 * row blocks of RB, then token blocks of TB inside the super-block - so the threads that
 * pick consecutive indices share one row block's weights through L3 and each reads its
 * own token block from L2. */
typedef struct {
    const qi_w8 *w;
    const qi_a8 *a;
    float *y;
    long ldy, RB, TB, SB, nrb, ntb_sb, nsb, Np;
    const float *gate;
} gemm_ctx;

static void gemm_task(void *vctx, long i, int tid) {
    gemm_ctx *c = vctx;
    long per_sb = c->nrb * c->ntb_sb;
    long sb = i / per_sb, rem = i % per_sb;
    long rb = rem / c->ntb_sb, tb = rem % c->ntb_sb;
    long t0 = sb * c->SB + tb * c->TB;
    long t1 = t0 + c->TB;
    long tend = (sb + 1) * c->SB;
    if (t1 > tend)
        t1 = tend;
    if (t1 > c->a->T)
        t1 = c->a->T;
    if (t0 >= t1)
        return;
    long r0 = rb * c->RB, r1 = r0 + c->RB;
    if (r1 > c->Np)
        r1 = c->Np;
    gemm_tile(c->w, c->a, c->y, c->ldy, r0, r1, t0, t1, c->gate);
}

void qi_gemm(const qi_w8 *w, const qi_a8 *a, float *y, long ldy) { qi_gemm_gated(w, a, y, ldy, NULL); }

void qi_gemm_gated(const qi_w8 *w, const qi_a8 *a, float *y, long ldy, const float *gate) {
    if (a->K != w->K)
        qi_die("qi_gemm: K mismatch %ld vs %ld", a->K, w->K);
    gemm_ctx c = {.w = w, .a = a, .y = y, .ldy = ldy, .gate = gate};
    c.Np = (w->N + 15) & ~15L;
    c.RB = qi_env_int("QI_GEMM_RB", 64);
    c.TB = qi_env_int("QI_GEMM_TB", w->K > 4096 ? 48 : 96);
    c.SB = qi_env_int("QI_GEMM_SB", 768);
    if (c.SB < c.TB)
        c.SB = c.TB;
    long T = a->T;
    /* small products: shrink the blocks so every thread has work */
    long nthr = qi_pool_size();
    while (c.RB > 16 && ((c.Np + c.RB - 1) / c.RB) * ((T + c.TB - 1) / c.TB) < 4 * nthr)
        c.RB /= 2;
    while (c.TB > 6 && ((c.Np + c.RB - 1) / c.RB) * ((T + c.TB - 1) / c.TB) < 4 * nthr)
        c.TB = (c.TB / 2 + 5) / 6 * 6;
    c.nrb = (c.Np + c.RB - 1) / c.RB;
    c.ntb_sb = (c.SB + c.TB - 1) / c.TB;
    c.nsb = (T + c.SB - 1) / c.SB;
    qi_pool_for(c.nsb * c.nrb * c.ntb_sb, gemm_task, &c);
}

void qi_gemm_ref(const qi_w8 *w, const qi_a8 *a, float *y, long ldy) {
    const long K = w->K, nb = w->nb;
    for (long t = 0; t < a->T; t++)
        for (long r = 0; r < w->N; r++) {
            long panel = r / 8;
            int j = (int)(r % 8);
            double acc = 0;
            for (long b = 0; b < nb; b++) {
                const int8_t *wb = w->q + ((size_t)panel * nb + b) * (QI_QB * 8);
                long si = 0;
                for (int k = 0; k < QI_QB; k++) {
                    int wq = wb[(k / 4) * 32 + j * 4 + (k % 4)];
                    int xq = (int)a->q[(size_t)t * K + b * QI_QB + k] - 128;
                    si += (long)wq * xq;
                }
                acc += (double)w->s[(panel * nb + b) * 8 + j] * a->s[t * nb + b] * si;
            }
            y[(size_t)t * ldy + r] = (float)acc + (w->bias ? w->bias[r] : 0.f);
        }
    if (w->glu) /* the raw rows came out in place; fold the pairs as the kernel does */
        for (long t = 0; t < a->T; t++)
            for (long r = 0; r < w->N; r += 16)
                for (int j = 0; j < 8; j++) {
                    float g = y[(size_t)t * ldy + r + j], u = y[(size_t)t * ldy + r + 8 + j];
                    y[(size_t)t * ldy + r / 2 + j] = g / (1.f + expf(-g)) * u;
                }
}

/* ------------------------------------------------------------ exact bf16 path */

typedef struct {
    const uint16_t *W;
    long N, K, T, ldx, ldy;
    const float *x;
    float *y;
} bf_ctx;

static void bf_task(void *vctx, long i, int tid) {
    bf_ctx *c = vctx;
    long r0 = i * 8, r1 = r0 + 8 < c->N ? r0 + 8 : c->N;
    float *wr = malloc(sizeof(float) * c->K);
    for (long r = r0; r < r1; r++) {
        const uint16_t *src = c->W + (size_t)r * c->K;
        for (long k = 0; k < c->K; k++)
            wr[k] = qi_bf16_to_f32(src[k]);
        for (long t = 0; t < c->T; t++) {
            const float *x = c->x + (size_t)t * c->ldx;
            __m256 s0 = _mm256_setzero_ps(), s1 = s0;
            long k = 0;
            for (; k + 16 <= c->K; k += 16) {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 8), _mm256_loadu_ps(x + k + 8), s1);
            }
            s0 = _mm256_add_ps(s0, s1);
            __m128 h = _mm_add_ps(_mm256_extractf128_ps(s0, 1), _mm256_castps256_ps128(s0));
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            h = _mm_add_ss(h, _mm_movehdup_ps(h));
            float s = _mm_cvtss_f32(h);
            for (; k < c->K; k++)
                s += wr[k] * x[k];
            c->y[(size_t)t * c->ldy + r] = s;
        }
    }
    free(wr);
}

void qi_gemm_bf16(const uint16_t *W, long N, long K, const float *x, long ldx, long T, float *y, long ldy) {
    bf_ctx c = {W, N, K, T, ldx, ldy, x, y};
    qi_pool_for((N + 7) / 8, bf_task, &c);
}

/* ------------------------------------------------------------ small kernels */

void qi_layernorm(const float *x, float *y, long n, float eps) {
    double s = 0, s2 = 0;
    for (long i = 0; i < n; i++)
        s += x[i];
    float mean = (float)(s / n);
    for (long i = 0; i < n; i++) {
        float d = x[i] - mean;
        s2 += d * d;
    }
    float inv = 1.f / sqrtf((float)(s2 / n) + eps);
    for (long i = 0; i < n; i++)
        y[i] = (x[i] - mean) * inv;
}

void qi_rmsnorm(const float *x, const float *w, float *y, long n, float eps) {
    double s2 = 0;
    for (long i = 0; i < n; i++)
        s2 += (double)x[i] * x[i];
    float inv = 1.f / sqrtf((float)(s2 / n) + eps);
    if (w)
        for (long i = 0; i < n; i++)
            y[i] = x[i] * inv * w[i];
    else
        for (long i = 0; i < n; i++)
            y[i] = x[i] * inv;
}

float qi_silu(float x) { return x / (1.f + expf(-x)); }

float qi_gelu_tanh(float x) {
    const float c = 0.7978845608028654f;
    return 0.5f * x * (1.f + tanhf(c * (x + 0.044715f * x * x * x)));
}

/* ------------------------------------------------------------ fp32 GEMM
 * Weights in panels of 16 rows, k-major inside a panel (16 floats per k): a 6-token by
 * 16-row tile is twelve accumulators fed by two weight loads and six broadcasts per k. */

typedef struct {
    qi_wf *w;
    const float *f;
    const uint16_t *bf;
} wfp_ctx;

static void wfp_task(void *vctx, long panel, int tid) {
    wfp_ctx *c = vctx;
    const long K = c->w->K;
    float *dst = c->w->p + (size_t)panel * K * 16;
    for (int j = 0; j < 16; j++) {
        long r = panel * 16 + j;
        if (r >= c->w->N) {
            for (long k = 0; k < K; k++)
                dst[k * 16 + j] = 0;
        } else if (c->bf) {
            const uint16_t *s = c->bf + (size_t)r * K;
            for (long k = 0; k < K; k++)
                dst[k * 16 + j] = qi_bf16_to_f32(s[k]);
        } else {
            const float *s = c->f + (size_t)r * K;
            for (long k = 0; k < K; k++)
                dst[k * 16 + j] = s[k];
        }
    }
}

static void wf_pack(qi_wf *w, const float *f, const uint16_t *bf, long N, long K) {
    long Np = (N + 15) & ~15L;
    w->N = N;
    w->K = K;
    w->p = qi_alloc(sizeof(float) * Np * K);
    w->bias = NULL;
    wfp_ctx c = {w, f, bf};
    qi_pool_for(Np / 16, wfp_task, &c);
}

void qi_wf_from_f32(qi_wf *w, const float *src, long N, long K) { wf_pack(w, src, NULL, N, K); }
void qi_wf_from_bf16(qi_wf *w, const uint16_t *src, long N, long K) { wf_pack(w, NULL, src, N, K); }

void qi_wf_free(qi_wf *w) {
    qi_free(w->p);
    qi_free(w->bias);
    memset(w, 0, sizeof *w);
}

#define FKERNEL(NT)                                                                                   \
    static void __attribute__((noinline)) fk_##NT(const qi_wf *w, long panel, const float *x, long ldx, \
                                                   float *y, long ldy) {                              \
        const long K = w->K;                                                                          \
        const float *W = w->p + (size_t)panel * K * 16;                                               \
        __m256 a0[NT], a1[NT];                                                                        \
        for (int t = 0; t < NT; t++)                                                                  \
            a0[t] = a1[t] = _mm256_setzero_ps();                                                      \
        for (long k = 0; k < K; k++) {                                                                \
            const __m256 w0 = _mm256_load_ps(W + k * 16), w1 = _mm256_load_ps(W + k * 16 + 8);        \
            for (int t = 0; t < NT; t++) {                                                            \
                const __m256 b = _mm256_broadcast_ss(x + (size_t)t * ldx + k);                        \
                a0[t] = _mm256_fmadd_ps(b, w0, a0[t]);                                                \
                a1[t] = _mm256_fmadd_ps(b, w1, a1[t]);                                                \
            }                                                                                         \
        }                                                                                             \
        for (int t = 0; t < NT; t++) {                                                                \
            __m256 r0 = a0[t], r1 = a1[t];                                                            \
            if (w->bias) {                                                                            \
                r0 = _mm256_add_ps(r0, _mm256_loadu_ps(w->bias + panel * 16));                        \
                r1 = _mm256_add_ps(r1, _mm256_loadu_ps(w->bias + panel * 16 + 8));                    \
            }                                                                                         \
            _mm256_storeu_ps(y + (size_t)t * ldy + panel * 16, r0);                                   \
            _mm256_storeu_ps(y + (size_t)t * ldy + panel * 16 + 8, r1);                               \
        }                                                                                             \
    }
FKERNEL(6)
FKERNEL(5)
FKERNEL(4)
FKERNEL(3)
FKERNEL(2)
FKERNEL(1)

typedef struct {
    const qi_wf *w;
    const float *x;
    long ldx, T;
    float *y;
    long ldy, RB, TB, nrb, Np;
} fg_ctx;

static void fg_task(void *vctx, long i, int tid) {
    fg_ctx *c = vctx;
    long tb = i / c->nrb, rb = i % c->nrb;
    long t0 = tb * c->TB, t1 = t0 + c->TB < c->T ? t0 + c->TB : c->T;
    long r0 = rb * c->RB, r1 = r0 + c->RB < c->Np ? r0 + c->RB : c->Np;
    for (long r = r0; r < r1; r += 16) {
        long t = t0;
        const float *x = c->x;
        for (; t + 6 <= t1; t += 6)
            fk_6(c->w, r / 16, x + t * c->ldx, c->ldx, c->y + t * c->ldy, c->ldy);
        switch (t1 - t) {
        case 5: fk_5(c->w, r / 16, x + t * c->ldx, c->ldx, c->y + t * c->ldy, c->ldy); break;
        case 4: fk_4(c->w, r / 16, x + t * c->ldx, c->ldx, c->y + t * c->ldy, c->ldy); break;
        case 3: fk_3(c->w, r / 16, x + t * c->ldx, c->ldx, c->y + t * c->ldy, c->ldy); break;
        case 2: fk_2(c->w, r / 16, x + t * c->ldx, c->ldx, c->y + t * c->ldy, c->ldy); break;
        case 1: fk_1(c->w, r / 16, x + t * c->ldx, c->ldx, c->y + t * c->ldy, c->ldy); break;
        default: break;
        }
    }
}

void qi_gemm_f32(const qi_wf *w, const float *x, long ldx, long T, float *y, long ldy) {
    fg_ctx c = {.w = w, .x = x, .ldx = ldx, .T = T, .y = y, .ldy = ldy};
    c.Np = (w->N + 15) & ~15L;
    c.RB = 64;
    c.TB = 48;
    long nthr = qi_pool_size();
    while (c.RB > 16 && ((c.Np + c.RB - 1) / c.RB) * ((T + c.TB - 1) / c.TB) < 4 * nthr)
        c.RB /= 2;
    while (c.TB > 6 && ((c.Np + c.RB - 1) / c.RB) * ((T + c.TB - 1) / c.TB) < 4 * nthr)
        c.TB = (c.TB / 2 + 5) / 6 * 6;
    c.nrb = (c.Np + c.RB - 1) / c.RB;
    qi_pool_for(c.nrb * ((T + c.TB - 1) / c.TB), fg_task, &c);
}

/* ------------------------------------------------------------ Q8_0 rows, fp32 arithmetic
 * The text encoder's GGUF matrices as the file stores them: a task decodes one 16-row panel
 * into an fp32 panel (L2-resident) and runs the fp32 tile over every token. */

typedef struct {
    const uint8_t *W;
    long N, K;
    const float *x;
    long ldx, T;
    float *y;
    long ldy;
} q8g_ctx;

static void q8g_task(void *vctx, long panel, int tid) {
    q8g_ctx *c = vctx;
    const long K = c->K, nbk = K / 32;
    const size_t rb = (size_t)nbk * 34;
    float *p = qi_alloc(sizeof(float) * 16 * K);
    for (int j = 0; j < 16; j++) {
        long r = panel * 16 + j;
        if (r >= c->N) {
            for (long k = 0; k < K; k++)
                p[k * 16 + j] = 0;
            continue;
        }
        const uint8_t *row = c->W + (size_t)r * rb;
        for (long b = 0; b < nbk; b++) {
            uint16_t dh;
            memcpy(&dh, row + b * 34, 2);
            float d = qi_f16_to_f32(dh);
            const int8_t *q = (const int8_t *)(row + b * 34 + 2);
            for (int i = 0; i < 32; i++)
                p[(b * 32 + i) * 16 + j] = d * q[i];
        }
    }
    qi_wf w = {.N = 16, .K = K, .p = p, .bias = NULL};
    long t = 0;
    float *y = c->y + panel * 16;
    float ybuf[6 * 16];
    const int full = panel * 16 + 16 <= c->N;
    for (; t < c->T; t += 6) {
        long nt = c->T - t < 6 ? c->T - t : 6;
        float *dst = full ? y + t * c->ldy : ybuf;
        long ld = full ? c->ldy : 16;
        const float *x = c->x + t * c->ldx;
        switch (nt) {
        case 6: fk_6(&w, 0, x, c->ldx, dst, ld); break;
        case 5: fk_5(&w, 0, x, c->ldx, dst, ld); break;
        case 4: fk_4(&w, 0, x, c->ldx, dst, ld); break;
        case 3: fk_3(&w, 0, x, c->ldx, dst, ld); break;
        case 2: fk_2(&w, 0, x, c->ldx, dst, ld); break;
        default: fk_1(&w, 0, x, c->ldx, dst, ld); break;
        }
        if (!full)
            for (long i = 0; i < nt; i++)
                for (long j = 0; j < c->N - panel * 16; j++)
                    y[(t + i) * c->ldy + j] = ybuf[i * 16 + j];
    }
    qi_free(p);
}

void qi_gemm_q8_0(const void *W, long N, long K, const float *x, long ldx, long T, float *y, long ldy) {
    q8g_ctx c = {W, N, K, x, ldx, T, y, ldy};
    qi_pool_for((N + 15) / 16, q8g_task, &c);
}

void qi_dequant_q8_0_row(const void *row, long K, float *out) {
    const uint8_t *r = row;
    for (long b = 0; b < K / 32; b++) {
        uint16_t dh;
        memcpy(&dh, r + b * 34, 2);
        float d = qi_f16_to_f32(dh);
        for (int i = 0; i < 32; i++)
            out[b * 32 + i] = d * ((const int8_t *)(r + b * 34 + 2))[i];
    }
}
