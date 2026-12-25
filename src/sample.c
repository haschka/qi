/* sample.c - the noise, the sigma schedules and the samplers.
 *
 * A port of stable-diffusion.cpp's runtime/denoiser.hpp (tools/sd-dump.base) for this model:
 * a flow model ("FLOW_PRED", DiscreteFlowDenoiser with shift 3), so every sampler takes the
 * reference's is_flow_denoiser path. Method and scheduler names, eta defaults, extra arguments
 * and the order in which noise is drawn are the reference's, so a seed here is the same image
 * as the same seed in sd-cli, whatever the sampler.
 *
 * The noise is the reference's default ("cuda" RNG): Philox 4x32-10 keyed by the seed, one
 * counter per element, Box-Muller on the first two words - torch's CUDA randn. */
#include "sample.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* built with -ffp-contract=off (Makefile): the reference rounds every product, no fused
 * multiply-adds, and so the noise here is bit for bit its noise */

void qi_randn(uint64_t seed, uint32_t offset, float *out, uint32_t n) {
    const uint32_t m0 = 0xD2511F53u, m1 = 0xCD9E8D57u, w0 = 0x9E3779B9u, w1 = 0xBB67AE85u;
    const float two32 = 2.3283064e-10f, two32pi = 2.3283064e-10f * 6.2831855f;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t c0 = offset, c1 = 0, c2 = i, c3 = 0;
        uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
        for (int r = 0; r < 10; r++) {
            uint64_t v1 = (uint64_t)c0 * m0, v2 = (uint64_t)c2 * m1;
            uint32_t n0 = (uint32_t)(v2 >> 32) ^ c1 ^ k0;
            uint32_t n1 = (uint32_t)v2;
            uint32_t n2 = (uint32_t)(v1 >> 32) ^ c3 ^ k1;
            uint32_t n3 = (uint32_t)v1;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
            if (r < 9) {
                k0 += w0;
                k1 += w1;
            }
        }
        float u = (float)c0 * two32 + two32 / 2;
        float v = (float)c1 * two32pi + two32pi / 2;
        /* as the reference compiles it: log, sqrt and sin in double */
        float s = (float)sqrt(-2.0 * log((double)u));
        out[i] = (float)((double)s * sin((double)v));
    }
}

/* ================================================================ the other RNGs */

/* MT19937 with torch's CPU normal (core/rng_mt19937.hpp) */
static void mt_seed(qi_rng *r, uint64_t seed) {
    r->mt[0] = (uint32_t)(seed & 0xffffffffu);
    for (int j = 1; j < 624; j++) {
        uint32_t prev = r->mt[j - 1];
        r->mt[j] = 1812433253u * (prev ^ (prev >> 30)) + (uint32_t)j;
    }
    r->mt_left = 1;
    r->mt_next = 0;
    r->has_gauss = 0;
}

static inline uint32_t mt_twist(uint32_t u, uint32_t v) {
    return ((((u & 0x80000000u) | (v & 0x7fffffffu)) >> 1) ^ ((v & 1) ? 0x9908b0dfu : 0));
}

static uint32_t mt_u32(qi_rng *r) {
    if (--r->mt_left == 0) {
        uint32_t *p = r->mt;
        r->mt_left = 624;
        r->mt_next = 0;
        for (int j = 624 - 397 + 1; --j; p++)
            p[0] = p[397] ^ mt_twist(p[0], p[1]);
        for (int j = 397; --j; p++)
            p[0] = p[397 - 624] ^ mt_twist(p[0], p[1]);
        p[0] = p[397 - 624] ^ mt_twist(p[0], r->mt[0]);
    }
    uint32_t y = r->mt[r->mt_next++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= (y >> 18);
    return y;
}

static void mt_fill16(float *d) {
    for (int j = 0; j < 8; ++j) {
        float u1 = 1.0f - d[j], u2 = d[j + 8];
        float r = sqrtf(-2.0f * logf(u1));
        float th = 2.0f * 3.14159265358979323846f * u2;
        d[j] = r * cosf(th);
        d[j + 8] = r * sinf(th);
    }
}

static void mt_randn(qi_rng *r, float *d, long n) {
    const float div = 1.0f / 16777216.0f;
    if (n >= 16) {
        for (long i = 0; i < n; i++)
            d[i] = (float)(mt_u32(r) & 0xffffffu) * div;
        for (long i = 0; i < n - 15; i += 16)
            mt_fill16(d + i);
        if (n % 16) {
            float *t = d + n - 16;
            for (int i = 0; i < 16; i++)
                t[i] = (float)(mt_u32(r) & 0xffffffu) * div;
            mt_fill16(t);
        }
    } else {
        for (long i = 0; i < n; i++) {
            if (r->has_gauss) {
                r->has_gauss = 0;
                d[i] = (float)r->gauss;
                continue;
            }
            const double dv = 1.0 / 9007199254740992.0;
            uint64_t a = (uint64_t)mt_u32(r) << 32;
            a |= mt_u32(r);
            uint64_t b = (uint64_t)mt_u32(r) << 32;
            b |= mt_u32(r);
            double u1 = (double)(a & ((1ull << 53) - 1)) * dv, u2 = (double)(b & ((1ull << 53) - 1)) * dv;
            double rr = sqrt(-2.0 * log1p(-u2)), th = 2.0 * 3.14159265358979323846 * u1;
            r->gauss = rr * sin(th);
            r->has_gauss = 1;
            d[i] = (float)(rr * cos(th));
        }
    }
}

/* libstdc++ (GCC 16, the reference's compiler): minstd_rand0, generate_canonical<float, 24> after
 * P0952 (one draw / 127, retried when it reaches 2^24), normal_distribution<float> (Marsaglia
 * polar); the reference makes a fresh distribution per randn call, so no pair survives a call */
static float std_canon(qi_rng *r) {
    for (;;) {
        r->lcg = (r->lcg * 16807u) % 2147483647u;
        uint32_t sum = (uint32_t)(r->lcg - 1);
        float ret = (float)(sum / 127u) / 16777216.0f;
        if (ret < 1.0f)
            return ret;
    }
}

static void std_randn(qi_rng *r, float *d, long n) {
    int saved_ok = 0;
    float saved = 0;
    for (long i = 0; i < n; i++) {
        if (saved_ok) {
            saved_ok = 0;
            d[i] = saved;
            continue;
        }
        float x, y, r2;
        do {
            x = (float)((double)(2.0f * std_canon(r)) - 1.0);
            y = (float)((double)(2.0f * std_canon(r)) - 1.0);
            r2 = x * x + y * y;
        } while (r2 > 1.0f || r2 == 0.0f);
        float mult = sqrtf(-2 * logf(r2) / r2);
        saved = x * mult;
        saved_ok = 1;
        d[i] = y * mult;
    }
}

int qi_rng_type(const char *name) {
    if (!strcmp(name, "std_default")) return QI_RNG_STD_DEFAULT;
    if (!strcmp(name, "cuda")) return QI_RNG_CUDA;
    if (!strcmp(name, "cpu")) return QI_RNG_CPU;
    return -1;
}

void qi_rng_seed(qi_rng *r, int type, uint64_t seed) {
    r->type = type;
    r->seed = seed;
    r->offset = 0;
    if (type == QI_RNG_CPU)
        mt_seed(r, seed);
    if (type == QI_RNG_STD_DEFAULT) {
        uint64_t s = (unsigned int)seed;
        r->lcg = s % 2147483647u == 0 ? 1 : s % 2147483647u;
    }
}

void qi_rng_randn(qi_rng *r, float *out, uint32_t n) {
    if (r->type == QI_RNG_CPU)
        mt_randn(r, out, n);
    else if (r->type == QI_RNG_STD_DEFAULT)
        std_randn(r, out, n);
    else
        qi_randn(r->seed, r->offset++, out, n);
}

/* ================================================================ key=value arguments */

/* the value of the last "key=value" in a comma/semicolon list, trimmed; 0 if absent */
static int kv_get(const char *args, const char *key, char *val, size_t cap) {
    int found = 0;
    if (!args)
        return 0;
    const char *p = args;
    while (*p) {
        const char *e = p;
        while (*e && *e != ',' && *e != ';')
            e++;
        const char *eq = memchr(p, '=', (size_t)(e - p));
        if (eq) {
            const char *k0 = p, *k1 = eq;
            while (k0 < k1 && (*k0 == ' ' || *k0 == '\t')) k0++;
            while (k1 > k0 && (k1[-1] == ' ' || k1[-1] == '\t')) k1--;
            if ((size_t)(k1 - k0) == strlen(key) && !memcmp(k0, key, (size_t)(k1 - k0))) {
                const char *v0 = eq + 1, *v1 = e;
                while (v0 < v1 && (*v0 == ' ' || *v0 == '\t')) v0++;
                while (v1 > v0 && (v1[-1] == ' ' || v1[-1] == '\t')) v1--;
                size_t l = (size_t)(v1 - v0) < cap - 1 ? (size_t)(v1 - v0) : cap - 1;
                memcpy(val, v0, l);
                val[l] = 0;
                found = 1;
            }
        }
        p = *e ? e + 1 : e;
    }
    return found;
}

static int kv_float(const char *args, const char *key, float *out) {
    char v[128], *end;
    if (!kv_get(args, key, v, sizeof v))
        return 0;
    float f = strtof(v, &end);
    if (end == v || *end) {
        qi_log("ignoring invalid extra arg '%s=%s'", key, v);
        return 0;
    }
    *out = f;
    return 1;
}

static int kv_int(const char *args, const char *key, int *out) {
    char v[128], *end;
    if (!kv_get(args, key, v, sizeof v))
        return 0;
    long l = strtol(v, &end, 10);
    if (end == v || *end) {
        qi_log("ignoring invalid extra arg '%s=%s'", key, v);
        return 0;
    }
    *out = (int)l;
    return 1;
}

static int kv_bool(const char *args, const char *key, int *out) {
    char v[128];
    if (!kv_get(args, key, v, sizeof v))
        return 0;
    for (char *c = v; *c; c++)
        if (*c >= 'A' && *c <= 'Z') *c = (char)(*c - 'A' + 'a');
    if (!strcmp(v, "1") || !strcmp(v, "true") || !strcmp(v, "yes") || !strcmp(v, "on")) *out = 1;
    else if (!strcmp(v, "0") || !strcmp(v, "false") || !strcmp(v, "no") || !strcmp(v, "off")) *out = 0;
    else {
        qi_log("ignoring invalid extra arg '%s=%s'", key, v);
        return 0;
    }
    return 1;
}

/* ================================================================ schedules */

const char *const qi_schedulers[] = {"discrete", "karras", "exponential", "ays", "gits", "sgm_uniform", "simple",
                                     "smoothstep", "kl_optimal", "lcm", "bong_tangent", "ltx2", "logit_normal",
                                     "flux2", "flux", "beta", "llada_image", NULL};

#define TIMESTEPS 1000

/* DiscreteFlowDenoiser */
static float t_to_sigma(float shift, float t) {
    t = t + 1;
    t = t / 1000.f;
    if (shift == 1.0f)
        return t;
    return shift * t / (1 + (shift - 1) * t);
}

static float *linear_space(float start, float end, int num) {
    float *r = malloc(sizeof(float) * (size_t)(num > 0 ? num : 1));
    float inc = (end - start) / ((float)(num - 1));
    if (num > 0) {
        r[0] = start;
        for (int i = 1; i < num; i++)
            r[i] = r[i - 1] + inc;
    }
    return r;
}

/* log-linear interpolation of a descending sigma list to new_len values (AYS, GITS) */
static float *log_linear_interp(const float *in, int len, int new_len) {
    float *xv = linear_space(0.f, 1.f, len), *yv = malloc(sizeof(float) * (size_t)len);
    for (int i = 0; i < len; i++)
        yv[i] = logf(in[len - i - 1]);
    float *nx = linear_space(0.f, 1.f, new_len);
    double *ny = calloc((size_t)new_len, sizeof(double));
    if (nx[0] < xv[0]) nx[0] = xv[0];
    if (nx[new_len - 1] > xv[len - 1]) nx[new_len - 1] = xv[len - 1];
    for (int i = 0, j = 0; i < new_len;) {
        if (xv[j] > nx[i] || nx[i] > xv[j + 1]) {
            j++;
            continue;
        }
        double perc = (double)(nx[i] - xv[j]) / (double)(xv[j + 1] - xv[j]);
        ny[i] = (double)yv[j] * (1. - perc) + (double)yv[j + 1] * perc;
        i++;
    }
    float *out = malloc(sizeof(float) * (size_t)new_len);
    for (int i = 0; i < new_len; i++)
        out[i] = (float)exp(ny[new_len - i - 1]);
    free(xv), free(yv), free(nx), free(ny);
    return out;
}

/* GITS_NOISE_1_20 (the reference's fixed coefficient 1.20 selects it), rows for n = 2..20 */
static const float gits_1_20[19][21] = {
    {14.61464119f, 0.803307f, 0.02916753f},
    {14.61464119f, 1.56271636f, 0.52423614f, 0.02916753f},
    {14.61464119f, 2.36326075f, 0.92192322f, 0.36617002f, 0.02916753f},
    {14.61464119f, 2.84484982f, 1.24153244f, 0.59516323f, 0.25053367f, 0.02916753f},
    {14.61464119f, 5.85520077f, 2.05039096f, 0.95350921f, 0.45573691f, 0.17026083f, 0.02916753f},
    {14.61464119f, 5.85520077f, 2.45070267f, 1.24153244f, 0.64427125f, 0.29807833f, 0.09824532f, 0.02916753f},
    {14.61464119f, 5.85520077f, 2.45070267f, 1.36964464f, 0.803307f, 0.45573691f, 0.25053367f, 0.09824532f, 0.02916753f},
    {14.61464119f, 5.85520077f, 2.84484982f, 1.61558151f, 0.95350921f, 0.59516323f, 0.36617002f, 0.19894916f, 0.09824532f, 0.02916753f},
    {14.61464119f, 5.85520077f, 2.84484982f, 1.67050016f, 1.08895338f, 0.74807048f, 0.50118381f, 0.32104823f, 0.19894916f, 0.09824532f, 0.02916753f},
    {14.61464119f, 5.85520077f, 2.95596409f, 1.84880662f, 1.24153244f, 0.83188516f, 0.59516323f, 0.41087446f, 0.27464288f, 0.17026083f, 0.09824532f, 0.02916753f},
    {14.61464119f, 5.85520077f, 3.07277966f, 1.98035145f, 1.36964464f, 0.95350921f, 0.69515091f, 0.50118381f, 0.36617002f, 0.25053367f, 0.17026083f, 0.09824532f, 0.02916753f},
    {14.61464119f, 6.77309084f, 3.46139455f, 2.36326075f, 1.56271636f, 1.08895338f, 0.803307f, 0.59516323f, 0.45573691f, 0.34370604f, 0.25053367f, 0.17026083f, 0.09824532f, 0.02916753f},
    {14.61464119f, 6.77309084f, 3.46139455f, 2.45070267f, 1.61558151f, 1.162866f, 0.86115354f, 0.64427125f, 0.50118381f, 0.38853383f, 0.29807833f, 0.22545385f, 0.17026083f, 0.09824532f, 0.02916753f},
    {14.61464119f, 7.49001646f, 4.65472794f, 3.07277966f, 2.12350607f, 1.51179266f, 1.08895338f, 0.83188516f, 0.64427125f, 0.50118381f, 0.38853383f, 0.29807833f, 0.22545385f, 0.17026083f, 0.09824532f, 0.02916753f},
    {14.61464119f, 7.49001646f, 4.65472794f, 3.07277966f, 2.12350607f, 1.51179266f, 1.08895338f, 0.83188516f, 0.64427125f, 0.50118381f, 0.41087446f, 0.32104823f, 0.25053367f, 0.19894916f, 0.13792117f, 0.09824532f, 0.02916753f},
    {14.61464119f, 7.49001646f, 4.65472794f, 3.07277966f, 2.12350607f, 1.51179266f, 1.08895338f, 0.83188516f, 0.64427125f, 0.50118381f, 0.41087446f, 0.34370604f, 0.27464288f, 0.22545385f, 0.17026083f, 0.13792117f, 0.09824532f, 0.02916753f},
    {14.61464119f, 7.49001646f, 4.65472794f, 3.07277966f, 2.19988537f, 1.61558151f, 1.20157266f, 0.92192322f, 0.72133851f, 0.57119018f, 0.45573691f, 0.36617002f, 0.29807833f, 0.25053367f, 0.19894916f, 0.17026083f, 0.13792117f, 0.09824532f, 0.02916753f},
    {14.61464119f, 7.49001646f, 4.65472794f, 3.07277966f, 2.19988537f, 1.61558151f, 1.24153244f, 0.95350921f, 0.74807048f, 0.59516323f, 0.4783645f, 0.38853383f, 0.32104823f, 0.27464288f, 0.22545385f, 0.19894916f, 0.17026083f, 0.13792117f, 0.09824532f, 0.02916753f},
    {14.61464119f, 7.49001646f, 4.65472794f, 3.07277966f, 2.19988537f, 1.61558151f, 1.24153244f, 0.95350921f, 0.74807048f, 0.59516323f, 0.50118381f, 0.41087446f, 0.34370604f, 0.29807833f, 0.25053367f, 0.22545385f, 0.19894916f, 0.17026083f, 0.13792117f, 0.09824532f, 0.02916753f},
};

/* BetaScheduler's incomplete beta and its inverse */
static double log_beta(double a, double b) { return lgamma(a) + lgamma(b) - lgamma(a + b); }

static double incbeta(double x, double a, double b) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double eps = 3.0e-7, tiny = 1e-30, qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (fabs(d) < tiny) d = tiny;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= 200; m++) {
        const int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (fabs(d) < tiny) d = tiny;
        c = 1.0 + aa / c;
        if (fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (fabs(d) < tiny) d = tiny;
        c = 1.0 + aa / c;
        if (fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (fabs(del - 1.0) < eps) break;
    }
    return exp(a * log(x) + b * log(1.0 - x) - log_beta(a, b)) / a * h;
}

static double beta_cdf(double x, double a, double b) {
    if (x == 0.0) return 0.0;
    if (x == 1.0) return 1.0;
    if (x < (a + 1.0) / (a + b + 2.0)) return incbeta(x, a, b);
    return 1.0 - incbeta(1.0 - x, b, a);
}

static double beta_ppf(double u, double a, double b) {
    double x = 0.5;
    for (int i = 0; i < 30; i++) {
        const double f = beta_cdf(x, a, b) - u;
        if (fabs(f) < 1e-10) break;
        const double df = exp((a - 1.0) * log(x) + (b - 1.0) * log(1.0 - x) - log_beta(a, b));
        x -= f / df;
        if (x <= 0.0) x = 1e-10;
        if (x >= 1.0) x = 1.0 - 1e-10;
    }
    return x;
}

/* Acklam's normal quantile (LogitNormalScheduler) */
static double ndtri(double p) {
    if (p <= 0.0) return -INFINITY;
    if (p >= 1.0) return INFINITY;
    static const double c[6] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00};
    static const double d[5] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                3.754408661907416e+00, 1.0};
    static const double a[6] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                                1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[6] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                6.680131188771972e+01,  -1.328068155288572e+01, 1.0};
    const double p_low = 0.02425, p_high = 1.0 - p_low;
    if (p < p_low || p > p_high) {
        double q = p < p_low ? sqrt(-2.0 * log(p)) : sqrt(-2.0 * log(1.0 - p));
        double num = c[0], den = d[0];
        for (int i = 1; i < 6; ++i) num = num * q + c[i];
        for (int i = 1; i < 5; ++i) den = den * q + d[i];
        return p < p_low ? num / den : -(num / den);
    }
    double q = p - 0.5, r = q * q;
    double num = a[0], den = b[0];
    for (int i = 1; i < 6; ++i) num = num * r + a[i];
    num *= q;
    for (int i = 1; i < 6; ++i) den = den * r + b[i];
    return num / den;
}

static float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

static void bong_tangent_part(float *out, int steps, float slope, float pivot, float start, float end) {
    const float kPi = 3.14159265358979323846f;
    if (steps <= 0)
        return;
    float smax = ((2.0f / kPi) * atanf(-slope * (0.0f - pivot)) + 1.0f) * 0.5f;
    float smin = ((2.0f / kPi) * atanf(-slope * ((float)(steps - 1) - pivot)) + 1.0f) * 0.5f;
    float srange = smax - smin, sscale = start - end;
    if (fabsf(srange) < 1e-8f) {
        if (steps == 1) {
            out[0] = start;
            return;
        }
        for (int i = 0; i < steps; ++i)
            out[i] = start + (end - start) * ((float)i / (float)(steps - 1));
        return;
    }
    float inv = 1.0f / srange;
    for (int x = 0; x < steps; ++x) {
        float v = ((2.0f / kPi) * atanf(-slope * ((float)x - pivot)) + 1.0f) * 0.5f;
        out[x] = ((v - smin) * inv) * sscale + end;
    }
}

static float flux_time_shift(float mu, float sigma, float t) {
    return expf(mu) / (expf(mu) + powf((1.0f / t - 1.0f), sigma));
}

const char *qi_default_scheduler(const char *method) {
    if (!strcmp(method, "lcm") || !strcmp(method, "tcd"))
        return "lcm";
    if (!strcmp(method, "ddim_trailing"))
        return "simple";
    return "flux";
}

float *qi_schedule(const char *name, int steps, long seq_len, float flow_shift, const char *args, int *count) {
    const unsigned n = (unsigned)steps;
    const float shift = (isfinite(flow_shift) && flow_shift > 0) ? flow_shift : 3.0f;
    const float sigma_min = t_to_sigma(shift, 0), sigma_max = t_to_sigma(shift, TIMESTEPS - 1);
    const int t_max = TIMESTEPS - 1;
    float *s = calloc(n + 3, sizeof(float));
    int cnt = (int)n + 1;
    if (!strcmp(name, "normal"))
        name = "discrete";
    if (steps < 1) {
        qi_log("a schedule needs at least one step");
        free(s);
        return NULL;
    }

    if (!strcmp(name, "discrete")) {
        if (n == 1)
            s[0] = t_to_sigma(shift, (float)t_max);
        else {
            float step = (float)t_max / (float)(n - 1);
            for (unsigned i = 0; i < n; ++i)
                s[i] = t_to_sigma(shift, t_max - step * i);
        }
        s[n] = 0;
    } else if (!strcmp(name, "karras")) {
        float rho = 7.f, smin = sigma_min <= 1e-6f ? 1e-6f : sigma_min;
        float min_inv = (float)pow(smin, (double)(1.f / rho)), max_inv = (float)pow(sigma_max, (double)(1.f / rho));
        for (unsigned i = 0; i < n; i++)
            s[i] = (float)pow(max_inv + (float)i / ((float)n - 1.f) * (min_inv - max_inv), rho);
        s[n] = 0;
    } else if (!strcmp(name, "exponential")) {
        float lmin = logf(sigma_min), lmax = logf(sigma_max), step = (lmax - lmin) / (float)(n - 1);
        for (unsigned i = 0; i < n; ++i)
            s[i] = expf(lmax - step * i);
        s[n] = 0;
    } else if (!strcmp(name, "ays")) {
        /* the reference has noise levels for SD1.x, SDXL and SVD only: for this model it logs
         * "Version not compatible" and returns all zeros, which the sampler then refuses */
        qi_log("scheduler ays: not compatible with this model (the reference has no levels for it)");
        free(s);
        return NULL;
    } else if (!strcmp(name, "gits")) {
        if (n <= 20) {
            if (n < 2) {
                qi_log("scheduler gits needs at least 2 steps");
                free(s);
                return NULL;
            }
            for (unsigned i = 0; i <= n; i++)
                s[i] = gits_1_20[n - 2][i];
        } else {
            float *r = log_linear_interp(gits_1_20[18], 21, (int)n + 1);
            free(s);
            s = r;
        }
        s[n] = 0;
    } else if (!strcmp(name, "sgm_uniform")) {
        float *ts = linear_space((float)t_max, 0.f, (int)n + 1);
        for (unsigned i = 0; i < n; i++)
            s[i] = t_to_sigma(shift, ts[i]);
        s[n] = 0;
        free(ts);
    } else if (!strcmp(name, "simple")) {
        float f = (float)TIMESTEPS / (float)n;
        for (unsigned i = 0; i < n; ++i) {
            int idx = TIMESTEPS - 1 - (int)((float)i * f);
            s[i] = t_to_sigma(shift, (float)(idx < 0 ? 0 : idx));
        }
        s[n] = 0;
    } else if (!strcmp(name, "smoothstep")) {
        if (n == 1)
            s[0] = t_to_sigma(shift, (float)t_max);
        else
            for (unsigned i = 0; i < n; i++) {
                float u = 1.f - (float)i / (float)n;
                s[i] = t_to_sigma(shift, roundf(u * u * (3.0f - 2.0f * u) * t_max));
            }
        s[n] = 0;
    } else if (!strcmp(name, "kl_optimal")) {
        if (n == 1)
            s[0] = sigma_max;
        else {
            float smin = sigma_min <= 1e-6f ? 1e-6f : sigma_min;
            float amin = atanf(smin), amax = atanf(sigma_max);
            for (unsigned i = 0; i < n; ++i) {
                float t = (float)i / (float)(n - 1);
                s[i] = tanf(t * amin + (1.0f - t) * amax);
            }
        }
        s[n] = 0;
    } else if (!strcmp(name, "lcm")) {
        const int orig = 50, k = TIMESTEPS / orig;
        for (unsigned i = 0; i < n; i++) {
            int index = (int)((i * orig) / n);
            s[i] = t_to_sigma(shift, (float)((orig - index) * k - 1));
        }
        s[n] = 0;
    } else if (!strcmp(name, "bong_tangent")) {
        float start = sigma_max, end = sigma_min, middle = sigma_min + (sigma_max - sigma_min) * 0.5f;
        float pivot_1 = 0.6f, pivot_2 = 0.6f, slope_1 = 0.2f, slope_2 = 0.2f;
        int st = (int)n + 2;
        int midpoint = (int)(((float)st * pivot_1 + (float)st * pivot_2) * 0.5f);
        int p1 = (int)((float)st * pivot_1), p2 = (int)((float)st * pivot_2);
        float slope_scale = (float)st / 40.0f;
        slope_1 /= slope_scale;
        slope_2 /= slope_scale;
        int l2 = st - midpoint, l1 = st - l2;
        float *a = calloc((size_t)st + 2, sizeof(float)), *b = calloc((size_t)st + 2, sizeof(float));
        bong_tangent_part(a, l1, slope_1, (float)p1, start, middle);
        bong_tangent_part(b, l2, slope_2, (float)(p2 - l1), middle, end);
        int na = l1 > 0 ? l1 - 1 : 0, k = 0;
        for (int i = 0; i < na && k < (int)n + 1; i++) s[k++] = a[i];
        for (int i = 0; i < l2 && k < (int)n + 1; i++) s[k++] = b[i];
        while (k < (int)n + 1) s[k++] = end;
        s[n] = 0;
        free(a), free(b);
    } else if (!strcmp(name, "ltx2")) {
        float max_shift = 2.05f, base_shift = 0.95f, terminal = 0.1f;
        int stretch = 1;
        kv_float(args, "max_shift", &max_shift);
        kv_float(args, "base_shift", &base_shift);
        kv_float(args, "terminal", &terminal);
        kv_bool(args, "stretch", &stretch);
        int tokens = seq_len > 0 ? (int)seq_len : 4096;
        float m = (max_shift - base_shift) / (4096.0f - 1024.0f), b = base_shift - m * 1024.0f;
        float e = expf((float)tokens * m + b);
        float tt = terminal < 0 ? 0 : terminal > 0.99f ? 0.99f : terminal;
        for (unsigned i = 0; i <= n; ++i) {
            float sg = 1.0f - (float)i / (float)n;
            if (sg != 0.0f)
                sg = e / (e + (1.0f / sg - 1.0f));
            s[i] = sg;
        }
        if (stretch && n + 1 > 2) {
            float scale = (1.0f - s[n - 1]) / (1.0f - tt);
            if (scale > 1e-8f)
                for (unsigned i = 0; i < n; ++i)
                    s[i] = 1.0f - (1.0f - s[i]) / scale;
        }
        s[n] = 0;
    } else if (!strcmp(name, "logit_normal")) {
        float mean = 0.0f, sd = 1.75f, lmin = -15.0f, lmax = 18.0f;
        int res_aware = 1;
        kv_float(args, "mu", &mean);
        kv_float(args, "std", &sd);
        kv_float(args, "logsnr_min", &lmin);
        kv_float(args, "logsnr_max", &lmax);
        kv_bool(args, "resolution_aware", &res_aware);
        if (seq_len > 0 && res_aware)
            mean += 0.5f * logf((float)seq_len / (float)((512 * 512) / (16 * 16)));
        float omt_min = sigmoidf_(0.5f * lmax), omt_max = sigmoidf_(0.5f * lmin);
        for (unsigned i = 0; i <= n; ++i) {
            float t = (float)i / (float)n;
            float z = (float)(-ndtri(t));
            float ts = sigmoidf_(mean + sd * z);
            if (ts > omt_min) ts = omt_min;
            if (ts < omt_max) ts = omt_max;
            s[i] = ts;
        }
        s[n] = 0;
    } else if (!strcmp(name, "flux2")) {
        const float a1 = 8.73809524e-05f, b1 = 1.89833333f, a2 = 0.00016927f, b2 = 0.45666666f;
        int L = (int)seq_len;
        float mu;
        if (L > 4300)
            mu = a2 * L + b2;
        else {
            float m200 = a2 * L + b2, m10 = a1 * L + b1;
            float a = (m200 - m10) / 190.0f, b = m200 - 200.0f * a;
            mu = a * n + b;
        }
        for (unsigned i = 0; i <= n; ++i) {
            float t = 1.0f - (float)i / (float)n;
            s[i] = t <= 0.0f ? 0.0f : t >= 1.0f ? 1.0f : flux_time_shift(mu, 1.0f, t);
        }
        s[n] = 0;
    } else if (!strcmp(name, "flux")) {
        /* FluxScheduler with the reference's QWEN_IMAGE_2_1 overrides: mu linear in the token
         * count between (256, 0.5) and (8192, 0.9), the last model evaluation stretched to 0.02 */
        float base_shift = 0.5f, max_shift = 0.9f;
        const float terminal = 0.02f;
        kv_float(args, "base_shift", &base_shift);
        kv_float(args, "max_shift", &max_shift);
        float m = (max_shift - base_shift) / (float)(8192 - 256);
        float b = base_shift - m * 256.0f;
        float mu = (float)(int)seq_len * m + b;
        for (unsigned i = 0; i <= n; ++i) {
            float t = 1.0f - (float)i / (float)n;
            s[i] = t <= 0.0f ? 0.0f : flux_time_shift(mu, 1.0f, t);
        }
        if (terminal > 0.0f && n > 1) {
            float scale = (1.0f - s[n - 1]) / (1.0f - terminal);
            if (isfinite(scale) && scale > 0.0f)
                for (unsigned i = 0; i < n; ++i)
                    s[i] = 1.0f - (1.0f - s[i]) / scale;
        }
        s[n] = 0;
    } else if (!strcmp(name, "beta")) {
        float fa = 0.6f, fb = 0.6f;
        double alpha = 0.6, beta = 0.6;
        if (kv_float(args, "alpha", &fa) && fa > 0) alpha = fa;
        if (kv_float(args, "beta", &fb) && fb > 0) beta = fb;
        if (n == 1) {
            s[0] = t_to_sigma(shift, (float)t_max);
            s[1] = 0;
        } else {
            int last = -1, k = 0;
            for (unsigned i = 0; i < n; i++) {
                double u = 1.0 - (double)i / (double)n;
                int t = (int)lround(beta_ppf(u, alpha, beta) * t_max);
                if (t != last) {
                    s[k++] = t_to_sigma(shift, (float)t);
                    last = t;
                }
            }
            s[k++] = 0;
            cnt = k;
        }
    } else if (!strcmp(name, "llada_image")) {
        int uniform = 0;
        kv_bool(args, "uniform", &uniform);
        for (unsigned i = 0; i < n; ++i) {
            float pr = (float)i / (float)n;
            if (uniform)
                s[i] = 1.0f - pr;
            else {
                float t = 0.001f + pr * (1.0f - 0.001f);
                s[i] = 1.0f - powf(1.0f - powf(1.0f - powf(t, 1.17f), 0.8f), 1.1f);
            }
        }
        s[n] = 0;
    } else {
        qi_log("unknown scheduler '%s'", name);
        free(s);
        return NULL;
    }
    *count = cnt;
    return s;
}

void qi_sigmas(int steps, long seq_len, float *sig /* steps + 1 */) {
    int c;
    float *s = qi_schedule("flux", steps, seq_len, 0, NULL, &c);
    memcpy(sig, s, sizeof(float) * (size_t)(steps + 1));
    free(s);
}

/* ================================================================ noise samplers */

typedef struct {
    qi_rng *rng;
    long n;
    int bt;                    /* Brownian tree, else iid */
    /* the tree */
    double tmin, tmax;
    int node_type, init;
    qi_rng node;
    uint64_t root;
    float *wmax, *A, *C, *M, *Z, *wb;
    double ct[2];
    float *cw[2];
    int cn, cnext;
} noise_s;

static uint64_t mix64(uint64_t v, uint64_t salt) {
    uint64_t z = v + salt;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* the Brownian path at t: bisection from (tmin, 0) to (tmax, W(tmax)), one seeded node per level */
static void bt_w(noise_s *ns, double t, float *out) {
    for (int c = 0; c < ns->cn; c++)
        if (ns->ct[c] == t) {
            memcpy(out, ns->cw[c], sizeof(float) * (size_t)ns->n);
            return;
        }
    const long n = ns->n;
    double a = ns->tmin, c = ns->tmax;
    float *A = ns->A, *C = ns->C, *M = ns->M, *Z = ns->Z;
    memset(A, 0, sizeof(float) * (size_t)n);
    memcpy(C, ns->wmax, sizeof(float) * (size_t)n);
    uint64_t seed = ns->root;
    for (int depth = 24;; depth--) {
        if (depth <= 0 || c - a < 1e-9) {
            float al = (c > a) ? (float)((t - a) / (c - a)) : 0.5f;
            for (long i = 0; i < n; i++)
                out[i] = (1.0f - al) * A[i] + al * C[i];
            break;
        }
        double m = 0.5 * (a + c), sd = sqrt((c - m) * (m - a) / (c - a));
        qi_rng_seed(&ns->node, ns->node_type, seed);
        qi_rng_randn(&ns->node, Z, (uint32_t)n);
        float fs = (float)sd;
        for (long i = 0; i < n; i++)
            M[i] = 0.5f * (A[i] + C[i]) + fs * Z[i];
        if (t == m) {
            memcpy(out, M, sizeof(float) * (size_t)n);
            break;
        }
        float *tmp;
        if (t < m) {
            c = m, tmp = C, C = M, M = tmp;
            seed = mix64(seed, 1);
        } else {
            a = m, tmp = A, A = M, M = tmp;
            seed = mix64(seed, 2);
        }
    }
    ns->A = A, ns->C = C, ns->M = M;
    int k = ns->cnext;
    ns->cnext = (k + 1) % 2;
    if (ns->cn < 2) ns->cn++;
    ns->ct[k] = t;
    memcpy(ns->cw[k], out, sizeof(float) * (size_t)n);
}

static void noise(noise_s *ns, double sa, double sb, float *out) {
    if (!ns->bt) {
        qi_rng_randn(ns->rng, out, (uint32_t)ns->n);
        return;
    }
    const long n = ns->n;
    if (!ns->init) {
        float d[2];
        uint64_t seed;
        qi_rng_randn(ns->rng, d, 2);
        memcpy(&seed, d, sizeof seed);
        ns->root = mix64(seed, 0x9E3779B97F4A7C15ULL);
        qi_rng_seed(&ns->node, ns->node_type, mix64(seed, 0xBF58476D1CE4E5B9ULL));
        qi_rng_randn(&ns->node, ns->wmax, (uint32_t)n);
        float sc = sqrtf((float)(ns->tmax - ns->tmin));
        for (long i = 0; i < n; i++)
            ns->wmax[i] *= sc;
        ns->init = 1;
    }
    double lo = sa < sb ? sa : sb, hi = sa < sb ? sb : sa;
    lo = fmin(fmax(lo, ns->tmin), ns->tmax);
    hi = fmin(fmax(hi, ns->tmin), ns->tmax);
    bt_w(ns, hi, out);
    bt_w(ns, lo, ns->wb);
    float span = (float)fmax(fabs(sb - sa), 1e-12);
    float sc = 1.0f / sqrtf(span);
    for (long i = 0; i < n; i++)
        out[i] = (out[i] - ns->wb[i]) * sc;
}

static void noise_init(noise_s *ns, qi_rng *rng, long n, const char *method, const float *sig, int nsig,
                       const char *args) {
    memset(ns, 0, sizeof *ns);
    ns->rng = rng;
    ns->n = n;
    int bt = !strcmp(method, "dpm++2m_sde_bt");
    char v[64];
    int node_type = QI_RNG_CPU, node_clone = 0;
    if (kv_get(args, "noise_sampler", v, sizeof v)) {
        if (!strcmp(v, "iid")) bt = 0;
        else if (!strcmp(v, "brownian_tree")) bt = 1;
        else qi_log("unknown noise_sampler value '%s'; using default", v);
    }
    if (kv_get(args, "brownian_tree_rng", v, sizeof v)) {
        if (!strcmp(v, "sampler_rng")) node_clone = 1;
        else if (qi_rng_type(v) >= 0) node_type = qi_rng_type(v);
        else qi_log("ignoring invalid brownian_tree_rng value '%s'", v);
    }
    if (!bt)
        return;
    double smax = 0.0, smin = INFINITY;
    for (int i = 0; i < nsig; i++)
        if (sig[i] > 0.0f) {
            smax = fmax(smax, (double)sig[i]);
            smin = fmin(smin, (double)sig[i]);
        }
    if (!(smax > smin))
        return;
    ns->bt = 1;
    ns->tmin = smin;
    ns->tmax = smax;
    ns->node_type = node_clone ? rng->type : node_type;
    size_t b = sizeof(float) * (size_t)n;
    ns->wmax = malloc(b), ns->A = malloc(b), ns->C = malloc(b), ns->M = malloc(b), ns->Z = malloc(b);
    ns->wb = malloc(b), ns->cw[0] = malloc(b), ns->cw[1] = malloc(b);
}

static void noise_free(noise_s *ns) {
    free(ns->wmax), free(ns->A), free(ns->C), free(ns->M), free(ns->Z), free(ns->wb);
    free(ns->cw[0]), free(ns->cw[1]);
}

/* ================================================================ samplers */

const char *const qi_sample_methods[] = {"euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2",
                                         "ipndm", "ipndm_v", "lcm", "ddim_trailing", "tcd", "res_multistep",
                                         "res_2s", "er_sde", "euler_cfg_pp", "euler_a_cfg_pp", "euler_ge",
                                         "dpm++2m_sde", "dpm++2m_sde_bt", "lms", NULL};

int qi_sample_known(const char *m) {
    for (int i = 0; qi_sample_methods[i]; i++)
        if (!strcmp(m, qi_sample_methods[i]))
            return 1;
    return 0;
}

int qi_sample_needs_uncond(const char *m) { return !strcmp(m, "euler_cfg_pp") || !strcmp(m, "euler_a_cfg_pp"); }

float qi_sample_default_eta(const char *m) {
    return (!strcmp(m, "euler_a") || !strcmp(m, "dpm++2s_a") || !strcmp(m, "er_sde") || !strcmp(m, "euler_a_cfg_pp") ||
            !strcmp(m, "dpm++2m_sde") || !strcmp(m, "dpm++2m_sde_bt"))
               ? 1.0f
               : 0.0f;
}

typedef struct {
    qi_denoise_fn fn;
    void *ctx;
    long n;
    noise_s ns;
    float *nz;                 /* a noise draw */
} smp;

#define FOR for (long j = 0; j < n; j++)

static void model(smp *s, const float *x, float sigma, float *den) { s->fn(s->ctx, x, sigma, den, NULL); }
static void draw(smp *s, float sa, float sb) { noise(&s->ns, sa, sb, s->nz); }
static float *buf(long n) { return malloc(sizeof(float) * (size_t)n); }

/* get_ancestral_step_flow */
static void anc_flow(float sf, float st, float eta, float *sd, float *su, float *as) {
    *sd = st, *su = 0.0f, *as = 1.0f;
    if (eta <= 0.0f || sf <= 0.0f || st <= 0.0f)
        return;
    eta = fminf(eta, 1.0f);
    float r = st / sf;
    float d = st * (1.0f + (r - 1.0f) * eta);
    d = fmaxf(0.0f, fminf(st, d));
    *sd = d;
    float denom = 1.0f - d;
    if (denom <= 0.0f) {
        *sd = st;
        return;
    }
    *as = (1.0f - st) / denom;
    float term = (d / st) * *as;
    term = fmaxf(-1.0f, fminf(1.0f, term));
    *su = st * sqrtf(fmaxf(1.0f - term * term, 0.0f));
}

/* get_ancestral_step (the k-diffusion one; euler_a_cfg_pp uses it even for flow models) */
static void anc_plain(float sf, float st, float eta, float *sd, float *su) {
    *su = 0.0f, *sd = st;
    if (eta <= 0.0f)
        return;
    float f2 = sf * sf, t2 = st * st;
    if (f2 > 0.0f) {
        float term = t2 * (f2 - t2) / f2;
        *su = fminf(st, eta * sqrtf(fmaxf(term, 0.0f)));
    }
    float d2 = t2 - *su * *su;
    *sd = d2 > 0.0f ? sqrtf(d2) : 0.0f;
}

static void s_euler(smp *s, float *x, const float *sg, int steps) {
    const long n = s->n;
    float *den = buf(n);
    for (int i = 0; i < steps; i++) {
        float sigma = sg[i];
        if (sigma == sg[i + 1])
            continue;
        model(s, x, sigma, den);
        const float dt = sg[i + 1] - sigma;
        FOR {
            const float d = (x[j] - den[j]) / sigma;
            x[j] += d * dt;
        }
    }
    free(den);
}

/* euler_a, and ddim_trailing */
static void s_euler_a(smp *s, float *x, const float *sg, int steps, float eta) {
    const long n = s->n;
    float *den = buf(n);
    for (int i = 0; i < steps; i++) {
        float sigma = sg[i], st = sg[i + 1];
        model(s, x, sigma, den);
        if (st == 0.f) {
            memcpy(x, den, sizeof(float) * (size_t)n);
        } else if (eta == 0.f) {
            float r = st / sigma, r1 = (float)(1.0 - r);
            FOR x[j] = r * x[j] + r1 * den[j];
        } else {
            float sd, su, as;
            anc_flow(sigma, st, eta, &sd, &su, &as);
            float r = sd / sigma;
            FOR x[j] = r * x[j] + (1.0f - r) * den[j];
            if (su > 0.f) {
                FOR x[j] *= as;
                draw(s, sigma, st);
                FOR x[j] += s->nz[j] * su;
            }
        }
    }
    free(den);
}

static void s_heun(smp *s, float *x, const float *sg, int steps) {
    const long n = s->n;
    float *den = buf(n), *d = buf(n), *x2 = buf(n);
    for (int i = 0; i < steps; i++) {
        model(s, x, sg[i], den);
        FOR d[j] = (x[j] - den[j]) / sg[i];
        float dt = sg[i + 1] - sg[i];
        if (sg[i + 1] == 0) {
            FOR x[j] += d[j] * dt;
        } else {
            FOR x2[j] = x[j] + d[j] * dt;
            model(s, x2, sg[i + 1], den);
            FOR {
                float dd = (d[j] + (x2[j] - den[j]) / sg[i + 1]) / 2.0f;
                x[j] += dd * dt;
            }
        }
    }
    free(den), free(d), free(x2);
}

static void s_dpm2(smp *s, float *x, const float *sg, int steps) {
    const long n = s->n;
    float *den = buf(n), *d = buf(n), *x2 = buf(n);
    for (int i = 0; i < steps; i++) {
        model(s, x, sg[i], den);
        FOR d[j] = (x[j] - den[j]) / sg[i];
        if (sg[i + 1] == 0) {
            float dt = sg[i + 1] - sg[i];
            FOR x[j] += d[j] * dt;
        } else {
            float mid = (float)exp(0.5f * (log(sg[i]) + log(sg[i + 1])));
            float dt1 = mid - sg[i], dt2 = sg[i + 1] - sg[i];
            FOR x2[j] = x[j] + d[j] * dt1;
            model(s, x2, mid, den);
            FOR x[j] += ((x2[j] - den[j]) / mid) * dt2;
        }
    }
    free(den), free(d), free(x2);
}

/* dpm++2s_a, the flow variant */
static void s_dpmpp_2s_a(smp *s, float *x, const float *sg, int steps, float eta) {
    const long n = s->n;
    float *den = buf(n), *u = buf(n), *D = buf(n);
    for (int i = 0; i < steps; i++) {
        float sigma = sg[i], st = sg[i + 1];
        int first = (1.0 - sigma < 1e-6);
        model(s, x, sigma, den);
        if (st == 0.0f) {
            memcpy(x, den, sizeof(float) * (size_t)n);
            continue;
        }
        float sd, su, as;
        anc_flow(sigma, st, eta, &sd, &su, &as);
        const float *Di = den;
        if (!first) {
            float exp_s = sqrtf(((1 - sigma) / sigma) * ((1 - sd) / sd));
            float ss = 1.0f / (exp_s + 1.0f);
            float r = ss / sigma;
            FOR u[j] = (x[j] * r) + (den[j] * (1.0f - r));
            model(s, u, ss, D);
            Di = D;
        }
        float r = sd / sigma;
        FOR x[j] = (x[j] * r) + (Di[j] * (1.0f - r));
        if (st > 0.0f && eta > 0.0f) {
            draw(s, sigma, st);
            FOR x[j] = as * x[j] + s->nz[j] * su;
        }
    }
    free(den), free(u), free(D);
}

/* the reference calls the double log and exp here (unqualified, on floats) */
static float tlog(float sg) { return (float)-log((double)sg); }

static void s_dpmpp_2m(smp *s, float *x, const float *sg, int steps, int v2) {
    const long n = s->n;
    float *den = buf(n), *old = buf(n);
    for (int i = 0; i < steps; i++) {
        model(s, x, sg[i], den);
        float t = tlog(sg[i]), tn = tlog(sg[i + 1]), h = tn - t, a = sg[i + 1] / sg[i];
        if (i == 0 || sg[i + 1] == 0) {
            float b = (float)(exp((double)-h) - 1.f);
            FOR x[j] = a * x[j] - b * den[j];
        } else {
            float hl = t - tlog(sg[i - 1]), r, b;
            if (!v2) {
                r = hl / h;
                b = (float)(exp((double)-h) - 1.f);
            } else {
                float hmin = fminf(hl, h), hmax = fmaxf(hl, h);
                r = hmax / hmin;
                b = (float)(exp((double)-((hmax + hmin) / 2.f)) - 1.f);
            }
            float c1 = 1.f + 1.f / (2.f * r), c2 = 1.f / (2.f * r);
            FOR x[j] = a * x[j] - b * (c1 * den[j] - c2 * old[j]);
        }
        memcpy(old, den, sizeof(float) * (size_t)n);
    }
    free(den), free(old);
}

/* dpm++2m_sde and dpm++2m_sde_bt (the noise sampler differs) */
static void s_dpmpp_2m_sde(smp *s, float *x, const float *sg, int steps, float eta) {
    const long n = s->n;
    float *den = buf(n), *old = buf(n);
    int have_old = 0;
    float h_last = 0.f;
    for (int i = 0; i < steps; i++) {
        model(s, x, sg[i], den);
        if (sg[i + 1] == 0.f) {
            memcpy(x, den, sizeof(float) * (size_t)n);
        } else {
            float t = -logf(sg[i]), sn = -logf(sg[i + 1]), h = sn - t, eh = eta * h;
            float a = sg[i + 1] / sg[i] * expf(-eh), b = -expm1f(-h - eh);
            FOR x[j] = a * x[j] + b * den[j];
            if (have_old) {
                float r = h_last / h, c = 0.5f * b / r;
                FOR x[j] += c * (den[j] - old[j]);
            }
            if (eta > 0.f) {
                draw(s, sg[i], sg[i + 1]);
                float c = sg[i + 1] * sqrtf(-expm1f(-2.f * eh));
                FOR x[j] += s->nz[j] * c;
            }
            h_last = h;
        }
        memcpy(old, den, sizeof(float) * (size_t)n);
        have_old = 1;
    }
    free(den), free(old);
}

static void s_lcm(smp *s, float *x, const float *sg, int steps, const char *args) {
    const long n = s->n;
    float clip_std = 0.0f, ns0 = 1.0f, ns1 = 1.0f;
    kv_float(args, "noise_clip_std", &clip_std);
    int s0 = kv_float(args, "noise_scale_start", &ns0), s1 = kv_float(args, "noise_scale_end", &ns1);
    if (s0 && !s1)
        ns1 = ns0;
    for (int i = 0; i < steps; i++) {
        model(s, x, sg[i], x);
        if (sg[i + 1] > 0) {
            float k = 1 - sg[i + 1];
            FOR x[j] *= k;
            draw(s, sg[i], sg[i + 1]);
            float *nz = s->nz;
            if (clip_std > 0.0f && n > 0) {
                double mean = 0.0, var = 0.0;
                FOR mean += (double)nz[j];
                mean /= (double)n;
                FOR {
                    double c = (double)nz[j] - mean;
                    var += c * c;
                }
                var /= (double)n;
                float cv = clip_std * (float)sqrt(var);
                FOR nz[j] = nz[j] < -cv ? -cv : nz[j] > cv ? cv : nz[j];
            }
            float t = steps > 1 ? (float)i / (float)(steps - 1) : 0.0f;
            float sc = ns0 + (ns1 - ns0) * t;
            float c = sg[i + 1] * sc;
            FOR x[j] += nz[j] * c;
        }
    }
}

static void s_ipndm(smp *s, float *x, const float *sg, int steps, int variable) {
    const long n = s->n;
    float *den = buf(n), *h[4];
    for (int k = 0; k < 4; k++) h[k] = buf(n);
    int nh = 0;                /* history: h[0] oldest .. h[nh-1] newest */
    for (int i = 0; i < steps; i++) {
        float sigma = sg[i], next = sg[i + 1];
        model(s, x, sigma, den);
        float *d = h[nh];      /* the free slot */
        FOR d[j] = (x[j] - den[j]) / sigma;
        int order = i + 1 < 4 ? i + 1 : 4;
        float dt = next - sigma;
        const float *h1 = nh >= 1 ? h[nh - 1] : NULL, *h2 = nh >= 2 ? h[nh - 2] : NULL, *h3 = nh >= 3 ? h[nh - 3] : NULL;
        switch (order) {
        case 1:
            FOR x[j] += d[j] * dt;
            break;
        case 2:
            if (!variable) {
                FOR x[j] += ((3.f * d[j] - h1[j]) / 2.f) * dt;
            } else {
                float hn1 = sigma - sg[i - 1], q = dt / hn1;
                FOR x[j] += (((2.f + q) * d[j] - q * h1[j]) / 2.f) * dt;
            }
            break;
        case 3:
            FOR x[j] += ((23.f * d[j] - 16.f * h1[j] + 5.f * h2[j]) / 12.f) * dt;
            break;
        case 4:
            FOR x[j] += ((55.f * d[j] - 59.f * h1[j] + 37.f * h2[j] - 9.f * h3[j]) / 24.f) * dt;
            break;
        }
        if (nh == 3) {         /* drop the oldest, d becomes the newest */
            float *t = h[0];
            h[0] = h[1], h[1] = h[2], h[2] = h[3], h[3] = t;
        } else
            nh++;
    }
    free(den);
    for (int k = 0; k < 4; k++) free(h[k]);
}

static float phi1(float t) { return fabsf(t) < 1e-6f ? 1.0f + t * 0.5f + (t * t) / 6.0f : (expf(t) - 1.0f) / t; }
static float phi2(float t) { return fabsf(t) < 1e-6f ? 0.5f + t / 6.0f + (t * t) / 24.0f : (phi1(t) - 1.0f) / t; }

static void s_res_multistep(smp *s, float *x, const float *sg, int steps, float eta) {
    const long n = s->n;
    float *den = buf(n), *old = buf(n);
    int have_old = 0;
    float old_sd = 0.0f;
    for (int i = 0; i < steps; i++) {
        model(s, x, sg[i], den);
        float sf = sg[i], st = sg[i + 1], sd, su, as;
        anc_flow(sf, st, eta, &sd, &su, &as);
        if (sd == 0.0f || !have_old) {
            float dt = sd - sf;
            FOR x[j] += ((x[j] - den[j]) / sf) * dt;
        } else {
            float t = -logf(sf), t_old = -logf(old_sd), t_next = -logf(sd), t_prev = -logf(sg[i - 1]);
            float h = t_next - t, c2 = (t_prev - t_old) / h;
            float p1 = phi1(-h), p2 = phi2(-h);
            float b1 = p1 - p2 / c2, b2 = p2 / c2;
            if (!isfinite(b1)) b1 = 0.0f;
            if (!isfinite(b2)) b2 = 0.0f;
            float e = expf(-h);
            FOR x[j] = e * x[j] + h * (b1 * den[j] + b2 * old[j]);
        }
        if (st > 0.0f && su > 0.0f) {
            FOR x[j] *= as;
            draw(s, sf, st);
            FOR x[j] += s->nz[j] * su;
        }
        memcpy(old, den, sizeof(float) * (size_t)n);
        old_sd = sd;
        have_old = 1;
    }
    free(den), free(old);
}

static void s_res_2s(smp *s, float *x, const float *sg, int steps, float eta) {
    const long n = s->n;
    const float c2 = 0.5f;
    float *den = buf(n), *x2 = buf(n), *den2 = buf(n);
    for (int i = 0; i < steps; i++) {
        float sf = sg[i], st = sg[i + 1], sd, su, as;
        model(s, x, sf, den);
        anc_flow(sf, st, eta, &sd, &su, &as);
        if (sd == 0.0f || sf == 0.0f) {
            memcpy(x, den, sizeof(float) * (size_t)n);
        } else {
            float t = -logf(sf), tn = -logf(sd), h = tn - t;
            float a21 = c2 * phi1(-h * c2), p1 = phi1(-h), p2 = phi2(-h);
            float b2 = p2 / c2, b1 = p1 - b2;
            float sc2 = expf(-(t + h * c2));
            FOR x2[j] = x[j] + (den[j] - x[j]) * (h * a21);
            model(s, x2, sc2, den2);
            FOR {
                float e1 = den[j] - x[j], e2 = den2[j] - x[j];
                x[j] = x[j] + h * (b1 * e1 + b2 * e2);
            }
        }
        if (st > 0.0f && su > 0.0f) {
            FOR x[j] *= as;
            draw(s, sf, st);
            FOR x[j] += s->nz[j] * su;
        }
    }
    free(den), free(x2), free(den2);
}

static float er_clamp(float sg) { return fminf(fmaxf(sg, 1e-6f), 1.0f - 1e-4f); }
static float er_lambda(float sg) {
    sg = er_clamp(sg);
    return sg / fmaxf(1.0f - sg, 1e-6f);
}
static float er_alpha(float sg) { return 1.0f - er_clamp(sg); }
static float er_scaler(float x) {
    x = fmaxf(x, 0.0f);
    return x * (expf(powf(x, 0.3f)) + 10.0f);
}

static void s_er_sde(smp *s, float *x, const float *sg_in, int steps, float eta) {
    const long n = s->n;
    const int nsig = steps + 1;
    float *sg = buf(nsig), *lam = buf(nsig);
    memcpy(sg, sg_in, sizeof(float) * (size_t)nsig);
    for (int i = 0; i + 1 < nsig; ++i)
        if (sg[i] > 1.0f)
            sg[i] = er_clamp(sg[i]);
    for (int i = 0; i < nsig; ++i)
        lam[i] = er_lambda(sg[i]);
    float *den = buf(n), *old = buf(n), *old_d = buf(n), *dd = buf(n);
    int have_old = 0, have_old_d = 0;
    for (int i = 0; i < steps; i++) {
        model(s, x, sg[i], den);
        int stage = i + 1 < 3 ? i + 1 : 3;
        if (sg[i + 1] == 0.0f) {
            memcpy(x, den, sizeof(float) * (size_t)n);
        } else {
            float ls = lam[i], lt = lam[i + 1];
            float as = er_alpha(sg[i]), at = er_alpha(sg[i + 1]);
            float ss = er_scaler(ls), st = er_scaler(lt);
            float ra = as > 0.0f ? at / as : 0.0f, r = ss > 0.0f ? st / ss : 0.0f;
            float c1 = ra * r, c2 = at * (1.0f - r);
            FOR x[j] = c1 * x[j] + c2 * den[j];
            if (stage >= 2 && have_old) {
                float dt = lt - ls, step = -dt / 200.0f, S = 0.0f, Su = 0.0f;
                for (int p = 0; p < 200; ++p) {
                    float lp = lt + p * step, sp = er_scaler(lp);
                    if (sp <= 0.0f)
                        continue;
                    S += 1.0f / sp;
                    if (stage >= 3 && have_old_d)
                        Su += (lp - ls) / sp;
                }
                S *= step;
                float denom_d = ls - lam[i - 1];
                if (fabsf(denom_d) > 1e-12f) {
                    float cd = at * (dt + S * st);
                    FOR {
                        dd[j] = (den[j] - old[j]) / denom_d;
                        x[j] += cd * dd[j];
                    }
                    if (stage >= 3 && have_old_d) {
                        float denom_u = (ls - lam[i - 2]) * 0.5f;
                        if (fabsf(denom_u) > 1e-12f) {
                            Su *= step;
                            float cu = at * (0.5f * dt * dt + Su * st);
                            FOR x[j] += cu * ((dd[j] - old_d[j]) / denom_u);
                        }
                    }
                    memcpy(old_d, dd, sizeof(float) * (size_t)n);
                    have_old_d = 1;
                }
            }
            float nsq = lt * lt - ls * ls * r * r;
            if (eta > 0.0f && nsq > 0.0f) {
                float c = at * sqrtf(fmaxf(nsq, 0.0f));
                draw(s, sg[i], sg[i + 1]);
                FOR x[j] += s->nz[j] * c;
            }
        }
        memcpy(old, den, sizeof(float) * (size_t)n);
        have_old = 1;
    }
    free(sg), free(lam), free(den), free(old), free(old_d), free(dd);
}

static void s_tcd(smp *s, float *x, const float *sg, int steps, float eta) {
    const long n = s->n;
    const float bs = 0.00085f, be = 0.0120f;
    static double ac[TIMESTEPS], cs[TIMESTEPS];
    for (int i = 0; i < TIMESTEPS; i++) {
        ac[i] = (i == 0 ? 1.0f : ac[i - 1]) *
                (1.0f - pow(sqrtf(bs) + (sqrtf(be) - sqrtf(bs)) * ((float)i / (TIMESTEPS - 1)), 2));
        cs[i] = sqrt((1 - ac[i]) / ac[i]);
    }
    float *den = buf(n), *d = buf(n);
    for (int i = 0; i < steps; i++) {
        float st = sg[i + 1], sigma = sg[i];
        /* lower_bound, then the nearer neighbour */
        int lo = 0, hi = TIMESTEPS;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (cs[mid] < (double)st) lo = mid + 1;
            else hi = mid;
        }
        int prev_t;
        if (lo == 0) prev_t = 0;
        else if (lo == TIMESTEPS) prev_t = TIMESTEPS - 1;
        else prev_t = fabs(cs[lo] - st) < fabs(cs[lo - 1] - st) ? lo : lo - 1;
        int ts = (int)floor((1 - eta) * prev_t);
        if (ts < 0) ts = 0;
        if (ts > TIMESTEPS - 1) ts = TIMESTEPS - 1;
        model(s, x, sigma, den);
        FOR d[j] = (x[j] - den[j]) / sigma;
        float aptp = 1.0f / (st * st + 1.0f);
        float aps = (float)ac[ts], bps = 1.0f - aps;
        float c1 = sqrtf(aps / aptp), c2 = sqrtf(bps / aptp);
        FOR x[j] = c1 * den[j] + c2 * d[j];
        if (eta > 0 && st > 0.0f) {
            float k1 = sqrtf(aptp / aps), k2 = sqrtf(1.0f / aptp - 1.0f / aps);
            draw(s, sigma, st);
            FOR x[j] = k1 * x[j] + k2 * s->nz[j];
        }
    }
    free(den), free(d);
}

static void s_lms(smp *s, float *x, const float *sg, int steps, const char *args) {
    const long n = s->n;
    int divisions = 1000, max_order = 4, shift = 1, v;
    if (kv_int(args, "lms_max_order", &v)) max_order = v < 1 ? 1 : v;
    if (kv_int(args, "lms_shift", &v)) shift = v < 0 ? 0 : v;
    if (kv_int(args, "lms_divisions", &v)) divisions = v;
    if (max_order > steps) max_order = steps;
    float *coeff = malloc(sizeof(float) * (size_t)max_order);
    float **hist = malloc(sizeof(float *) * (size_t)(max_order + 1));
    for (int k = 0; k <= max_order; k++) hist[k] = buf(n);
    int nh = 0;
    float *den = buf(n);
    for (int i = 0; i < steps; i++) {
        const float sigma = sg[i];
        model(s, x, sigma, den);
        const int order = max_order < i + 1 ? max_order : i + 1;
        for (int c = 0; c < order; c++) {     /* linear_multistep_coeff(order, i, c) */
            const int m = i, jj = c;
            if (!divisions) {
                coeff[c] = sg[m + 1] - sg[m];
                continue;
            }
            const float a = sg[m], dx = (sg[m + 1] - a) / divisions, sj = sg[m - jj];
            const float b0 = a + 0.5f * dx;
            float sum = 0.0f;
            for (int h = 0; h < divisions; h++) {
                const float b = h * dx + b0;
                float prod = 1.0f;
                for (int k = 0; k < jj; k++) {
                    const float t = sg[m - k];
                    prod *= (b - t) / (sj - t);
                }
                for (int k = jj + 1; k < order; k++) {
                    const float t = sg[m - k];
                    prod *= (b - t) / (sj - t);
                }
                sum += prod;
            }
            coeff[c] = sum * dx;
        }
        float *d = hist[nh];
        FOR d[j] = (x[j] - den[j]) / sigma;
        FOR x[j] += d[j] * coeff[0];
        if (max_order > 1) {
            int hs1 = nh + 1;
            if (i) {
                int hmax = nh - 1;
                for (int c = 2; c <= order; c++) {
                    int idx = hs1 - c + shift < hmax ? hs1 - c + shift : hmax;
                    const float *hv = hist[idx];
                    float cf = coeff[c - 1];
                    FOR x[j] += hv[j] * cf;
                }
            }
            if (hs1 == max_order) {        /* erase the oldest, push d */
                float *t = hist[0];
                for (int k = 0; k < nh; k++) hist[k] = hist[k + 1];
                hist[nh] = t;
            } else
                nh++;
        }
    }
    for (int k = 0; k <= max_order; k++) free(hist[k]);
    free(hist), free(coeff), free(den);
}

static void s_euler_cfg_pp(smp *s, float *x, const float *sg, int steps, int ancestral, float eta) {
    const long n = s->n;
    float *den = buf(n), *unc = buf(n);
    for (int i = 0; i < steps; i++) {
        float sigma = sg[i];
        s->fn(s->ctx, x, sigma, den, unc);
        float sd = sg[i + 1], su = 0;
        if (ancestral)
            anc_plain(sg[i], sg[i + 1], eta, &sd, &su);
        FOR {
            float d = (x[j] - unc[j]) / sigma;
            x[j] = den[j] + d * sd;
        }
        if (ancestral && sg[i + 1] > 0) {
            draw(s, sg[i], sg[i + 1]);
            FOR x[j] += s->nz[j] * su;
        }
    }
    free(den), free(unc);
}

static void s_euler_ge(smp *s, float *x, const float *sg, int steps, float eta, const char *args) {
    const long n = s->n;
    float gamma = 2.0f;
    kv_float(args, "gamma", &gamma);
    float *den = buf(n), *d = buf(n), *old = buf(n);
    int has_old = 0;
    for (int i = 0; i < steps; i++) {
        float sigma = sg[i], st = sg[i + 1];
        model(s, x, sigma, den);
        if (st == 0.f) {
            memcpy(x, den, sizeof(float) * (size_t)n);
            continue;
        }
        float sd, su, as;
        anc_flow(sigma, st, eta, &sd, &su, &as);
        FOR d[j] = (x[j] - den[j]) / sigma;
        float dt = sd - sigma;
        if (has_old) {
            FOR x[j] += (d[j] * gamma + old[j] * (1.0f - gamma)) * dt;
        } else {
            FOR x[j] += d[j] * dt;
        }
        float *t = old;
        old = d, d = t;
        has_old = 1;
        if (su > 0.f) {
            FOR x[j] *= as;
            draw(s, sigma, st);
            FOR x[j] += s->nz[j] * su;
        }
    }
    free(den), free(d), free(old);
}

int qi_sample(const char *method, qi_denoise_fn fn, void *ctx, float *x, long n, const float *sg, int nsig,
              qi_rng *rng, float eta, const char *args) {
    if (!qi_sample_known(method)) {
        qi_log("unknown sampling method '%s'", method);
        return -1;
    }
    if (nsig == 1)
        return 0;
    if (nsig < 2 || !(sg[0] > 0.f)) {
        qi_log("sampling requires at least two sigmas and a positive first sigma");
        return -1;
    }
    for (int i = 0; i < nsig; i++)
        if (!isfinite(sg[i]) || sg[i] < 0.f || (i && sg[i] >= sg[i - 1])) {
            qi_log("sigmas must be finite, nonnegative and strictly decreasing (sigma[%d] = %g)", i, sg[i]);
            return -1;
        }
    if (isnan(eta))
        eta = qi_sample_default_eta(method);
    smp s = {.fn = fn, .ctx = ctx, .n = n};
    s.nz = buf(n);
    noise_init(&s.ns, rng, n, method, sg, nsig, args);
    const int steps = nsig - 1;
    const char *m = method;
    if (!strcmp(m, "euler")) s_euler(&s, x, sg, steps);
    else if (!strcmp(m, "euler_a") || !strcmp(m, "ddim_trailing")) s_euler_a(&s, x, sg, steps, eta);
    else if (!strcmp(m, "heun")) s_heun(&s, x, sg, steps);
    else if (!strcmp(m, "dpm2")) s_dpm2(&s, x, sg, steps);
    else if (!strcmp(m, "dpm++2s_a")) s_dpmpp_2s_a(&s, x, sg, steps, eta);
    else if (!strcmp(m, "dpm++2m")) s_dpmpp_2m(&s, x, sg, steps, 0);
    else if (!strcmp(m, "dpm++2mv2")) s_dpmpp_2m(&s, x, sg, steps, 1);
    else if (!strcmp(m, "lcm")) s_lcm(&s, x, sg, steps, args);
    else if (!strcmp(m, "ipndm")) s_ipndm(&s, x, sg, steps, 0);
    else if (!strcmp(m, "ipndm_v")) s_ipndm(&s, x, sg, steps, 1);
    else if (!strcmp(m, "res_multistep")) s_res_multistep(&s, x, sg, steps, eta);
    else if (!strcmp(m, "res_2s")) s_res_2s(&s, x, sg, steps, eta);
    else if (!strcmp(m, "er_sde")) s_er_sde(&s, x, sg, steps, eta);
    else if (!strcmp(m, "dpm++2m_sde") || !strcmp(m, "dpm++2m_sde_bt")) s_dpmpp_2m_sde(&s, x, sg, steps, eta);
    else if (!strcmp(m, "tcd")) s_tcd(&s, x, sg, steps, eta);
    else if (!strcmp(m, "lms")) s_lms(&s, x, sg, steps, args);
    else if (!strcmp(m, "euler_cfg_pp")) s_euler_cfg_pp(&s, x, sg, steps, 0, eta);
    else if (!strcmp(m, "euler_a_cfg_pp")) s_euler_cfg_pp(&s, x, sg, steps, 1, eta);
    else if (!strcmp(m, "euler_ge")) s_euler_ge(&s, x, sg, steps, eta, args);
    noise_free(&s.ns);
    free(s.nz);
    return 0;
}
