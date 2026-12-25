/* engine.c - one request, end to end: conditioning (with reference pictures), the sampler of
 * choice over the DiT, the VAE. The networks stay resident between requests. */
#include "engine.h"
#include "dit.h"
#include "sample.h"
#include "te.h"
#include "vae.h"
#include "vision.h"

#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

/* the hook is loaded once: a panel that stops clears it while a generation may still run */
#define PHASE(name)                                                                     \
    do {                                                                                \
        void (*phase_)(const char *) = __atomic_load_n(&qi_phase_hook, __ATOMIC_ACQUIRE); \
        if (phase_)                                                                     \
            phase_(name);                                                               \
    } while (0)

struct qi_engine {
    qi_te *te;
    qi_vision *vis;
    qi_dit *dit;
    qi_vae *vae;
    char models[1024];
};

void qi_request_defaults(qi_request *r) {
    memset(r, 0, sizeof *r);
    r->prompt = "";
    r->negative = "";
    /* the maker's pipeline (diffusers QwenImage21Pipeline): 40 steps, no guidance ("meant to
     * be sampled without guidance"), 1024 x 1024; width/height 0 = from the last reference */
    r->width = r->height = 0;
    r->steps = 40;
    r->batch = 1;
    r->cfg = 1.0f;
    r->seed = 42;
    r->eta = NAN;
    r->strength = 0.75f;
    r->hr_scale = 2.0f;
    r->hr_strength = 0.7f;
}

void qi_request_size(const qi_request *r, int *w, int *h) {
    *w = r->width;
    *h = r->height;
    if (*w > 0 && *h > 0)
        return;
    /* no size: as the maker's pipeline, the last reference's shape at 1024 x 1024's area, sides
     * rounded to 32; without references 1024 x 1024 */
    *w = *h = 1024;
    if (r->nref > 0 && r->refs[r->nref - 1].w > 0 && r->refs[r->nref - 1].h > 0) {
        const double a = (double)r->refs[r->nref - 1].w / r->refs[r->nref - 1].h;
        int W = (int)lround(sqrt(1024.0 * 1024.0 * a) / 32) * 32, H = (int)lround(sqrt(1024.0 * 1024.0 / a) / 32) * 32;
        *w = W < 64 ? 64 : W > 4096 ? 4096 : W;
        *h = H < 64 ? 64 : H > 4096 ? 4096 : H;
    }
}

void qi_picture_free(qi_picture *p) {
    free(p->rgba);
    p->rgba = NULL;
}

const char *qi_engine_model_name(const qi_engine *e) {
    (void)e;
    return "Qwen-Image 2.1";
}

qi_engine *qi_engine_open(const char *dir, int load_vision) {
    qi_engine *e = calloc(1, sizeof *e);
    char p[1100];
    snprintf(e->models, sizeof e->models, "%s", dir);
    snprintf(p, sizeof p, "%s/Qwen3VL-8B-Instruct-Q8_0.gguf", dir);
    e->te = qi_te_open(p);
    if (load_vision) {
        snprintf(p, sizeof p, "%s/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf", dir);
        e->vis = qi_vision_open(p);
    }
    snprintf(p, sizeof p, "%s/qwen_image_2.1_bf16.safetensors", dir);
    e->dit = qi_dit_open(p, !qi_env_int("QI_EXACT", 0));
    snprintf(p, sizeof p, "%s/qwen_image_2.1_vae_bf16.safetensors", dir);
    e->vae = qi_vae_open(p);
    return e;
}

static int fail(char *err, size_t n, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, n, fmt, ap);
    va_end(ap);
    return -1;
}

/* ------------------------------------------------------------ the denoiser */

typedef struct {
    qi_dit *dit;
    const qi_prefix *pc, *pu;
    int h, w, guided, calls, steps, image;
    int step0, total;                  /* progress: steps before this pass, steps of all passes */
    long nl;
    float cfg;
    float *vc, *vu;
    const float *base, *mask;          /* inpainting: the clean latent, the mask [h][w] (1 = repaint) */
    qi_progress_fn cb;
    void *user;
    int stop;
    const char *dump, *replay;
    int *dit_calls;                    /* DiT evaluations so far (cond and uncond counted apart, as the
                                          reference's dumps number them), over all passes */
} gen_ctx;

static float *replay_read(const char *dir, int i, const char *what, long n) {
    char pth[1100];
    qi_dump d;
    snprintf(pth, sizeof pth, "%s/dit.%d.%s.bin", dir, i, what);
    if (qi_dump_read(pth, &d))
        return NULL;
    if (d.n != n) {
        free(d.data);
        return NULL;
    }
    return d.data;
}

/* QI_REPLAY=dir: the reference's own DiT outputs instead of the DiT, each input compared with the
 * reference's (the sampler path, exactly) */
static void replay_call(gen_ctx *g, const float *x, float t) {
    const int k = *g->dit_calls;
    for (int b = 0; b < (g->guided ? 2 : 1); b++) {
        float *rx = replay_read(g->replay, k + b, "x", g->nl), *rt = replay_read(g->replay, k + b, "t", 1);
        float *ro = replay_read(g->replay, k + b, "out", g->nl);
        if (!rx || !rt || !ro) {
            fprintf(stderr, "qi: replay: call %d missing or of another size in %s\n", k + b, g->replay);
            memset(b ? g->vu : g->vc, 0, sizeof(float) * g->nl);
        } else {
            double num = 0, den = 0;
            for (long i = 0; i < g->nl; i++) {
                num += (double)(x[i] - rx[i]) * (x[i] - rx[i]);
                den += (double)rx[i] * rx[i];
            }
            fprintf(stderr, "qi: replay call %3d  t %.6f %s ref %.6f  x rel-rms %.3g\n", k + b, t,
                    t == rt[0] ? "==" : "!=", rt[0], den > 0 ? sqrt(num / den) : 0.0);
            memcpy(b ? g->vu : g->vc, ro, sizeof(float) * g->nl);
        }
        free(rx); free(rt); free(ro);
    }
}

static void denoise(void *p, const float *x, float sigma, float *den, float *den_u) {
    gen_ctx *g = p;
    const float t = sigma * 1000.f;
    if (g->stop) { /* stopped: the sampler runs out without the model */
        memcpy(den, x, sizeof(float) * g->nl);
        if (den_u)
            memcpy(den_u, x, sizeof(float) * g->nl);
        return;
    }
    if (g->dump) {
        char pth[1100];
        int64_t ne[4] = {g->w, g->h, 64, 1}, one = 1;
        for (int b = 0; b < (g->guided ? 2 : 1); b++) {
            snprintf(pth, sizeof pth, "%s/dit.%d.x.bin", g->dump, *g->dit_calls + b);
            qi_dump_write(pth, x, g->nl, 4, ne);
            snprintf(pth, sizeof pth, "%s/dit.%d.t.bin", g->dump, *g->dit_calls + b);
            qi_dump_write(pth, &t, 1, 1, &one);
        }
    }
    if (g->replay) {
        replay_call(g, x, t);
    } else {
        const float *lat[2] = {x, x};
        const qi_prefix *pre[2] = {g->pc, g->pu};
        float *o[2] = {g->vc, g->vu};
        qi_dit_forward(g->dit, g->guided ? 2 : 1, lat, pre, g->h, g->w, t, o);
    }
    *g->dit_calls += g->guided ? 2 : 1;
    for (long i = 0; i < g->nl; i++) {
        float dc = x[i] - sigma * g->vc[i];
        if (g->guided) {
            float du = x[i] - sigma * g->vu[i];
            den[i] = du + g->cfg * (dc - du);
            if (den_u)
                den_u[i] = du;
        } else {
            den[i] = dc;
            if (den_u)
                den_u[i] = dc;
        }
    }
    if (g->mask) { /* the reference blends the (guided) prediction only: pred*m + base*(1-m) */
        const long n = (long)g->h * g->w;
        for (int c = 0; c < 64; c++)
            for (long q = 0; q < n; q++) {
                const float m = g->mask[q];
                const long i = c * n + q;
                den[i] = den[i] * m + g->base[i] * (1.f - m);
            }
    }
    g->calls++;
    if (g->cb && g->cb(g->user, g->image, g->step0 + (g->calls < g->steps ? g->calls : g->steps), g->total, den, g->h,
                       g->w))
        g->stop = 1;
}

/* ------------------------------------------------------------ resampling, as the reference's ops */

/* The build fuses a*b+c into FMAs (-ffp-contract=fast, which clang applies over its own pragmas);
 * the reference's resampling weights and add_noise round every product: these functions are
 * compiled without FMA so they match it bit for bit. */
#if defined(__x86_64__)
#define QI_NOFUSE __attribute__((target("no-fma"), noinline))
#else
#define QI_NOFUSE __attribute__((noinline))
#endif

/* sd::ops::InterpolateMode, the ones these paths use */
enum { RS_NEAREST, RS_NEAREST_EXACT, RS_NEAREST_MAX, RS_BILINEAR, RS_BICUBIC, RS_LANCZOS };

typedef struct {
    long idx;
    double w;
} rs_tap;

QI_NOFUSE static double rs_weight(int mode, double x) {
    x = fabs(x);
    if (mode == RS_BILINEAR)
        return x < 1.0 ? 1.0 - x : 0.0;
    if (mode == RS_BICUBIC) {
        const double a = -0.75;
        if (x <= 1.0)
            return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0)
            return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
        return 0.0;
    }
    if (x >= 3.0)
        return 0.0;
    const double pi = 3.14159265358979323846;
    double s1 = x < 1e-12 ? 1.0 : sin(pi * x) / (pi * x);
    double y = x / 3.0;
    double s2 = y < 1e-12 ? 1.0 : sin(pi * y) / (pi * y);
    return s1 * s2;
}

/* make_interpolate_contributors: taps[o * cap ...], n[o] of them */
QI_NOFUSE static rs_tap *rs_taps(long in, long out, int mode, int aa, int **count, int *capp) {
    const double scale = (double)in / (double)out, fs = aa ? fmax(1.0, scale) : 1.0;
    const double sup = (mode == RS_BILINEAR ? 1.0 : mode == RS_BICUBIC ? 2.0 : 3.0) * fs;
    const int cap = (int)ceil(2 * sup) + 3;
    rs_tap *t = malloc(sizeof(rs_tap) * cap * out);
    int *n = calloc(out, sizeof(int));
    for (long o = 0; o < out; o++) {
        const double c = ((double)o + 0.5) * scale - 0.5;
        const long a = (long)ceil(c - sup), b = (long)floor(c + sup);
        double sum = 0;
        rs_tap *to = t + o * cap;
        for (long i = a; i <= b; i++) {
            double wt = rs_weight(mode, (c - (double)i) / fs);
            if (wt == 0.0)
                continue;
            to[n[o]].idx = i < 0 ? 0 : i > in - 1 ? in - 1 : i;
            to[n[o]++].w = wt;
            sum += wt;
        }
        if ((aa || mode == RS_LANCZOS) && fabs(sum) > 1e-12)
            for (int j = 0; j < n[o]; j++)
                to[j].w /= sum;
        if (!n[o]) {
            long q = (long)floor(c + 0.5);
            to[0].idx = q < 0 ? 0 : q > in - 1 ? in - 1 : q;
            to[0].w = 1.0;
            n[o] = 1;
        }
    }
    *count = n;
    *capp = cap;
    return t;
}

QI_NOFUSE static long rs_nearest_exact(long o, long in, long out) {
    const double scale = (double)in / (double)out, c = ((double)o + 0.5) * scale - 0.5;
    long q = (long)floor(c + 0.5);
    return q < 0 ? 0 : q > in - 1 ? in - 1 : q;
}

/* sd::ops::interpolate on a float tensor [C][ih][iw] -> [C][oh][ow] (align_corners off) */
QI_NOFUSE static void rs_resize(const float *in, int C, int ih, int iw, int oh, int ow, int mode, int aa, float *out) {
    const long ip = (long)ih * iw, op = (long)oh * ow;
    if (ih == oh && iw == ow) {
        memcpy(out, in, sizeof(float) * C * ip);
        return;
    }
    if (mode == RS_BILINEAR || mode == RS_BICUBIC || mode == RS_LANCZOS) {
        int *nx, *ny, cx, cy;
        rs_tap *tx = rs_taps(iw, ow, mode, aa, &nx, &cx), *ty = rs_taps(ih, oh, mode, aa, &ny, &cy);
        for (int c = 0; c < C; c++)
            for (int y = 0; y < oh; y++)
                for (int x = 0; x < ow; x++) {
                    double v = 0.0;
                    for (int j = 0; j < ny[y]; j++) {
                        const float *row = in + c * ip + ty[y * cy + j].idx * iw;
                        for (int i = 0; i < nx[x]; i++)
                            v += (double)row[tx[x * cx + i].idx] * tx[x * cx + i].w * ty[y * cy + j].w;
                    }
                    out[c * op + (long)y * ow + x] = (float)v;
                }
        free(tx); free(ty); free(nx); free(ny);
        return;
    }
    const int down = ih > oh || iw > ow;
    for (int c = 0; c < C; c++)
        for (int y = 0; y < oh; y++)
            for (int x = 0; x < ow; x++) {
                float v;
                if (mode != RS_NEAREST_MAX || !down) {
                    long sy, sx;
                    if (mode == RS_NEAREST_EXACT) {
                        sy = rs_nearest_exact(y, ih, oh);
                        sx = rs_nearest_exact(x, iw, ow);
                    } else {
                        sy = (long)y * ih / oh;
                        sx = (long)x * iw / ow;
                    }
                    v = in[c * ip + sy * iw + sx];
                } else { /* the max over each output's window */
                    long y0 = (long)y * ih / oh, y1 = ((long)(y + 1) * ih + oh - 1) / oh;
                    long x0 = (long)x * iw / ow, x1 = ((long)(x + 1) * iw + ow - 1) / ow;
                    if (y1 > ih) y1 = ih;
                    if (x1 > iw) x1 = iw;
                    v = -INFINITY;
                    for (long yy = y0; yy < y1; yy++)
                        for (long xx = x0; xx < x1; xx++)
                            v = fmaxf(v, in[c * ip + yy * iw + xx]);
                }
                out[c * op + (long)y * ow + x] = v;
            }
}

/* fit_canvas: the largest centered crop of the target's aspect, then resized to W x H by picking
 * pixels: "nearest" (index o*in/out, the init picture) or byte "nearest_exact" ((2o+1)*in/(2out),
 * the mask). planes: C planes of the source [C][ih][iw]. */
static void fit_canvas(const float *in, int C, int ih, int iw, int W, int H, int exact, float *out) {
    long cw = (long)ih * W / H, ch = (long)iw * H / W;
    if (cw > iw) cw = iw;
    if (ch > ih) ch = ih;
    const long x0 = (iw - cw) / 2, y0 = (ih - ch) / 2;
    for (int c = 0; c < C; c++)
        for (int y = 0; y < H; y++) {
            const long sy = y0 + (exact ? (2l * y + 1) * ch / (2l * H) : (long)y * ch / H);
            for (int x = 0; x < W; x++) {
                const long sx = x0 + (exact ? (2l * x + 1) * cw / (2l * W) : (long)x * cw / W);
                out[((long)c * H + y) * W + x] = in[((long)c * ih + sy) * iw + sx];
            }
        }
}

/* image_inpaint.dgl's mask_latent: the picture's luma (stb's 1-channel load: (77r+150g+29b)>>8),
 * fitted (nearest_exact), thresholded at 0.5 (>= 128/255), max-pooled over 16x16 */
static float *mask_latent(const qi_image *m, int invert, int W, int H) {
    const long P = (long)m->w * m->h;
    float *gray = malloc(sizeof(float) * P), *fit = malloc(sizeof(float) * (long)W * H);
    for (long p = 0; p < P; p++) {
        int v[3];
        for (int c = 0; c < 3; c++)
            v[c] = (int)(m->rgba[c * P + p] * 255.f + 0.5f);
        int y = (77 * v[0] + 150 * v[1] + 29 * v[2]) >> 8;
        gray[p] = (float)(invert ? 255 - y : y);
    }
    fit_canvas(gray, 1, m->h, m->w, W, H, 1, fit);
    const int h = H / 16, w = W / 16;
    float *lat = malloc(sizeof(float) * h * w);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float v = 0.f;
            for (int dy = 0; dy < 16; dy++)
                for (int dx = 0; dx < 16; dx++)
                    if (fit[(long)(16 * y + dy) * W + 16 * x + dx] >= 128.f)
                        v = 1.f;
            lat[y * w + x] = v;
        }
    free(gray);
    free(fit);
    return lat;
}

/* sd::align_image_dimension: to the nearest multiple, ties up, at least one multiple */
static int align_dim(int size, int multiple) {
    int rem = size % multiple, down = size - rem;
    if (rem >= multiple - rem)
        return down + multiple;
    return down > multiple ? down : multiple;
}

/* add_noise for a flow model: base*(1-sigma) + noise*sigma, unfused as the reference computes it */
QI_NOFUSE static void add_noise(float *x, const float *base, long n, float sigma) {
    for (long i = 0; i < n; i++) {
        x[i] = base[i] * (1.0f - sigma) + x[i] * sigma;
    }
}

static const struct {
    const char *name, *alias;
    int mode, aa, pixels;
} hr_modes[] = {
    {"latent", "Latent", RS_BILINEAR, 0, 0},
    {"latent_nearest", "Latent (nearest)", RS_NEAREST, 0, 0},
    {"latent_nearest_exact", "Latent (nearest-exact)", RS_NEAREST_EXACT, 0, 0},
    {"latent_antialiased", "Latent (antialiased)", RS_BILINEAR, 1, 0},
    {"latent_bicubic", "Latent (bicubic)", RS_BICUBIC, 0, 0},
    {"latent_bicubic_antialiased", "Latent (bicubic antialiased)", RS_BICUBIC, 1, 0},
    {"lanczos", "Lanczos", RS_LANCZOS, 0, 1},
    {"nearest", "Nearest", RS_NEAREST, 0, 1},
};

/* ------------------------------------------------------------ a request */

/* a reference picture: fitted as the reference fits it, through the vision tower and the VAE */
typedef struct {
    qi_image fit;
    float *emb, *deep, *lat;
    int gh, gw, lh, lw;
} ref_t;

static void ref_free(ref_t *r) {
    qi_image_free(&r->fit);
    free(r->emb);
    free(r->deep);
    free(r->lat);
}

/* the first pass's picture as RGBA bytes */
static void to_picture(const float *rgba, int W, int H, int64_t seed, qi_picture *p) {
    p->w = W;
    p->h = H;
    p->seed = seed;
    p->rgba = malloc((size_t)W * H * 4);
    const long P = (long)W * H;
    for (long q = 0; q < P; q++)
        for (int c = 0; c < 4; c++) {
            float v = (rgba[c * P + q] + 1.f) * 0.5f;
            v = v < 0 ? 0 : v > 1 ? 1 : v;
            p->rgba[q * 4 + c] = (uint8_t)floorf(v * 255.f + 0.5f);
        }
}

int qi_generate(qi_engine *e, const qi_request *r, qi_progress_fn cb, void *user, qi_picture *out, char *err,
                size_t errn) {
    int W, H;
    qi_request_size(r, &W, &H);
    if (W < 64 || H < 64 || W % 16 || H % 16 || W > 4096 || H > 4096)
        return fail(err, errn, "size %dx%d: both sides must be multiples of 16 between 64 and 4096", W, H);
    if (r->steps < 1 || r->steps > 1000)
        return fail(err, errn, "steps must be 1 to 1000");
    if (r->batch < 1 || r->batch > 64)
        return fail(err, errn, "batch must be 1 to 64");
    if (!isfinite(r->cfg) || fabsf(r->cfg) > 1000.f)
        return fail(err, errn, "cfg scale must be a finite number (at most 1000 in size)");
    if (r->nref < 0 || r->nref > QI_MAX_REFS)
        return fail(err, errn, "at most %d reference pictures", QI_MAX_REFS);
    const char *method = r->sampler && *r->sampler ? r->sampler : "euler";
    if (!qi_sample_known(method))
        return fail(err, errn, "unknown sampling method '%s'", method);
    const char *sched = r->scheduler && *r->scheduler && strcmp(r->scheduler, "default") ? r->scheduler
                                                                                          : qi_default_scheduler(method);
    const int rng_type = qi_rng_type(r->rng && *r->rng ? r->rng : "cuda");
    const int srng_type = r->sampler_rng && *r->sampler_rng && strcmp(r->sampler_rng, "same") ? qi_rng_type(r->sampler_rng)
                                                                                              : rng_type;
    if (rng_type < 0 || srng_type < 0)
        return fail(err, errn, "unknown RNG (cuda, cpu or std_default)");
    if (r->nref && !e->vis)
        return fail(err, errn, "reference pictures need the vision tower (mmproj)");
    if (r->mask && !r->init)
        return fail(err, errn, "a mask needs an init picture");
    if (r->init) {
        if (W % 32 || H % 32)
            return fail(err, errn, "img2img: width and height must be multiples of 32 (the VAE's encoder)");
        if (!(r->strength >= 0.f && r->strength <= 1.f))
            return fail(err, errn, "strength must be 0 to 1");
    }
    /* the hires fix (image_hires.dgl, generation_hires.cpp) */
    int hr = r->hires, hr_mode = 0, W2 = W, H2 = H;
    if (hr) {
        const char *u = r->hr_upscaler && *r->hr_upscaler ? r->hr_upscaler : "latent";
        if (!strcasecmp(u, "none"))
            hr = 0;
        else {
            hr_mode = -1;
            for (int i = 0; i < (int)(sizeof hr_modes / sizeof *hr_modes); i++)
                if (!strcasecmp(u, hr_modes[i].name) || !strcmp(u, hr_modes[i].alias))
                    hr_mode = i;
            if (hr_mode < 0)
                return fail(err, errn, "unknown hires upscaler '%s' (latent, latent_nearest, latent_nearest_exact, "
                            "latent_antialiased, latent_bicubic, latent_bicubic_antialiased, lanczos, nearest)", u);
            if (!(r->hr_strength > 0.f && r->hr_strength <= 1.f))
                return fail(err, errn, "hires denoising strength must be above 0 and at most 1");
            if (r->hr_steps < 0 || r->hr_steps > 1000)
                return fail(err, errn, "hires steps must be 0 (the steps) to 1000");
            double tw = r->hr_width ? r->hr_width : r->hr_height ? r->hr_height : round(W * (double)r->hr_scale);
            double th = r->hr_height ? r->hr_height : r->hr_width ? r->hr_width : round(H * (double)r->hr_scale);
            if (!(tw >= 1 && th >= 1 && tw <= 4096 && th <= 4096))
                return fail(err, errn, "hires target %.0fx%.0f: both sides must be 1 to 4096", tw, th);
            W2 = align_dim((int)tw, 32);
            H2 = align_dim((int)th, 32);
            if (W2 > 4096 || H2 > 4096)
                return fail(err, errn, "hires target %dx%d is above 4096", W2, H2);
        }
    }
    const float eta = isnan(r->eta) ? qi_sample_default_eta(method) : r->eta;
    const int h = H / 16, w = W / 16, h2 = H2 / 16, w2 = W2 / 16;
    const long n = (long)h * w, nl = 64 * n, nl2 = 64l * h2 * w2;
    const int guided = r->cfg != 1.0f || qi_sample_needs_uncond(method);
    if (!guided && r->negative && *r->negative)
        qi_log("the negative prompt is unused at cfg 1 (no guidance): set cfg above 1 for it");
    const char *sargs = r->sampler_args ? r->sampler_args : "";
    const float shift = isnan(r->flow_shift) ? 0 : r->flow_shift;

    /* the budget, before anything is computed: the text encoder's text tokens, and the DiT
     * prefixes (every layer's keys and values: 1 MiB a token, one prefix per guided branch) */
    qi_te_set_system(e->te, r->system_prompt);
    {
        int npad[QI_MAX_REFS];
        long pads = 0, lats = 0;
        for (int i = 0; i < r->nref; i++) {
            int fw, fh;
            qi_ref_size(r->refs[i].w, r->refs[i].h, W, H, &fw, &fh);
            npad[i] = (fh / 32) * (fw / 32);
            pads += npad[i];
            lats += (long)(fh / 16) * (fw / 16);
        }
        long prefix = 0;
        for (int b = 0; b < (guided ? 2 : 1); b++) {
            const char *p = b ? (r->negative ? r->negative : "") : r->prompt;
            long start, T = qi_te_tokens_img(e->te, p, r->nref, npad, NULL, 0, &start, NULL);
            if (T - pads > QI_MAX_TEXT_TOKENS)
                return fail(err, errn, "the %s is %ld tokens: at most %d", b ? "negative prompt" : "prompt", T - pads,
                            QI_MAX_TEXT_TOKENS);
            prefix += T - start - pads + lats;
        }
        if (prefix > QI_MAX_PREFIX_TOKENS)
            return fail(err, errn, "the conditioning is %ld tokens (prompts%s, %ld of them from %d reference "
                        "picture%s at %dx%d): at most %d; use fewer or smaller pictures or a shorter prompt",
                        prefix, guided ? " and negative" : "", lats * (guided ? 2 : 1), r->nref,
                        r->nref == 1 ? "" : "s", W, H, QI_MAX_PREFIX_TOKENS);
    }

    /* everything below is freed at done: */
    int rc = 0;
    float *sig = NULL, *sig2 = NULL;
    ref_t *refs = NULL;
    qi_te_image *ti = NULL;
    const float **rl = NULL;
    int *rh = NULL, *rw = NULL;
    float *base = NULL, *mlat = NULL, *mlat2 = NULL;
    float *cc = NULL, *cu = NULL;
    int32_t *sc = NULL, *su = NULL;
    qi_prefix pc = {0}, pu = {0};
    float *x = NULL, *vc = NULL, *vu = NULL, *x2 = NULL, *base2 = NULL, *rgba = NULL;

    /* the schedule */
    int nsig = 0;
    if (r->sigmas && *r->sigmas) {
        sig = malloc(sizeof(float) * (strlen(r->sigmas) + 2));
        for (const char *c = r->sigmas; *c;) {
            char *end;
            sig[nsig++] = strtof(c, &end);
            if (end == c) {
                rc = fail(err, errn, "bad sigmas '%s'", r->sigmas);
                goto done;
            }
            c = *end == ',' ? end + 1 : end;
        }
    } else if (!(sig = qi_schedule(sched, r->steps, n, shift, sargs, &nsig))) {
        rc = fail(err, errn, "scheduler '%s' gives no schedule for this model", sched);
        goto done;
    }
    const int full_steps = r->sigmas && *r->sigmas ? nsig - 1 : r->steps;
    if (r->init && nsig >= 2) { /* slice_sigmas_by_strength: the last floor(steps*strength)+1 steps */
        const int steps = nsig - 1;
        int keep = (int)floor(steps * (double)r->strength) + 1;
        if (keep > steps)
            keep = steps;
        memmove(sig, sig + (steps - keep), sizeof(float) * (keep + 1));
        nsig = keep + 1;
    }
    /* the second pass's: steps / strength scheduler steps on the target's sequence, the last ones kept */
    int nsig2 = 0;
    if (hr) {
        const int steps2 = r->hr_steps > 0 ? r->hr_steps : full_steps;
        const double raw = steps2 / (double)r->hr_strength;
        int ssteps = (int)(raw < 10000.0 ? raw : 10000.0);
        if (ssteps < 1)
            ssteps = 1;
        if (r->hr_strength < 1.f && ssteps == steps2)
            ssteps++;
        int c2;
        float *full = qi_schedule(sched, ssteps, (long)h2 * w2, shift, sargs, &c2);
        if (!full) {
            rc = fail(err, errn, "scheduler '%s' gives no schedule for this model", sched);
            goto done;
        }
        nsig2 = c2 < steps2 + 1 ? c2 : steps2 + 1;
        sig2 = malloc(sizeof(float) * nsig2);
        memcpy(sig2, full + (c2 - nsig2), sizeof(float) * nsig2);
        free(full);
    }

    /* reference pictures */
    refs = calloc(r->nref ? r->nref : 1, sizeof(ref_t));
    ti = calloc(r->nref ? r->nref : 1, sizeof(qi_te_image));
    rl = calloc(r->nref ? r->nref : 1, sizeof(float *));
    rh = calloc(r->nref ? r->nref : 1, sizeof(int));
    rw = calloc(r->nref ? r->nref : 1, sizeof(int));
    for (int i = 0; i < r->nref; i++) {
        ref_t *f = &refs[i];
        int fw, fh;
        qi_ref_size(r->refs[i].w, r->refs[i].h, W, H, &fw, &fh);
        qi_image_resize(&r->refs[i], fw, fh, &f->fit);
        f->gh = fh / 32, f->gw = fw / 32;
        f->lh = fh / 16, f->lw = fw / 16;
        float *rgb = malloc(sizeof(float) * 3 * fw * fh), *rgba = malloc(sizeof(float) * 4 * fw * fh);
        qi_image_vision_input(&f->fit, rgb);
        f->emb = malloc(sizeof(float) * f->gh * f->gw * 4096);
        f->deep = malloc(sizeof(float) * 3 * f->gh * f->gw * 4096);
        PHASE("vision");
        qi_vision_encode(e->vis, rgb, fh, fw, f->emb, f->deep);
        qi_image_vae_input(&f->fit, rgba);
        f->lat = malloc(sizeof(float) * 64 * f->lh * f->lw);
        PHASE("vae encode");
        qi_vae_encode(e->vae, rgba, fh, fw, f->lat);
        free(rgb);
        free(rgba);
        ti[i] = (qi_te_image){f->emb, f->deep, f->gh, f->gw};
        rl[i] = f->lat;
        rh[i] = f->lh;
        rw[i] = f->lw;
    }

    /* img2img: the init picture fitted to the canvas (nearest), through the VAE (its posterior mean:
     * the reference's Wan-type VAE ignores the encode RNG); the mask as the reference makes it */
    if (r->init) {
        const char *bf = getenv("QI_BASE_FROM"); /* comparisons: the reference's own encoded latent */
        base = malloc(sizeof(float) * nl);
        qi_dump d;
        char pth[1100];
        snprintf(pth, sizeof pth, "%s/vae.enc.dit.bin", bf ? bf : "");
        if (bf && !qi_dump_read(pth, &d) && d.n == nl) {
            memcpy(base, d.data, sizeof(float) * nl);
            free(d.data);
        } else {
            float *fit = malloc(sizeof(float) * 4 * (size_t)W * H);
            qi_image fi = {W, H, fit};
            fit_canvas(r->init->rgba, 4, r->init->h, r->init->w, W, H, 0, fit);
            qi_image_vae_input(&fi, fit);
            PHASE("vae encode");
            qi_vae_encode(e->vae, fit, H, W, base);
            free(fit);
        }
        if (r->mask)
            mlat = mask_latent(r->mask, r->mask_invert, W, H);
        const char *dd = getenv("QI_DUMP_DIR");
        if (dd) {
            int64_t ne[4] = {w, h, 64, 1}, nm[4] = {w, h, 1, 1};
            snprintf(pth, sizeof pth, "%s/vae.enc.dit.bin", dd);
            qi_dump_write(pth, base, nl, 4, ne);
            if (mlat) {
                snprintf(pth, sizeof pth, "%s/mask.bin", dd);
                qi_dump_write(pth, mlat, n, 4, nm);
            }
        }
    }

    /* conditioning: both prompts see the pictures */
    long lc = 0, lu = 0;
    const char *ctx_from = getenv("QI_CTX_FROM");
    if (ctx_from && !r->nref) {
        /* comparisons: the reference's own dumped text states (dit.0.ctx / dit.1.ctx) */
        char pth[1100];
        qi_dump d0, d1;
        snprintf(pth, sizeof pth, "%s/dit.0.ctx.bin", ctx_from);
        if (qi_dump_read(pth, &d0)) {
            rc = fail(err, errn, "cannot read %s", pth);
            goto done;
        }
        cc = d0.data;
        lc = d0.ne[1];
        if (guided) {
            snprintf(pth, sizeof pth, "%s/dit.1.ctx.bin", ctx_from);
            if (qi_dump_read(pth, &d1)) {
                rc = fail(err, errn, "cannot read %s", pth);
                goto done;
            }
            cu = d1.data;
            lu = d1.ne[1];
        }
    } else {
        PHASE("text");
        cc = qi_te_encode_img(e->te, r->prompt, r->nref, ti, &lc, &sc);
        cu = guided ? qi_te_encode_img(e->te, r->negative ? r->negative : "", r->nref, ti, &lu, &su) : NULL;
    }
    PHASE("prefix");
    qi_dit_prefix_img(e->dit, &pc, cc, lc, r->nref ? sc : NULL, r->nref, rl, rh, rw);
    if (guided)
        qi_dit_prefix_img(e->dit, &pu, cu, lu, r->nref ? su : NULL, r->nref, rl, rh, rw);

    /* the hires fix's mask: the first's, "nearest_max" to the target's latent */
    if (hr && mlat) {
        mlat2 = malloc(sizeof(float) * h2 * w2);
        rs_resize(mlat, 1, h, w, h2, w2, RS_NEAREST_MAX, 0, mlat2);
    }

    /* the batch: seeds count up from the first, as the reference's batch does */
    int64_t seed0 = r->seed;
    if (seed0 < 0) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        seed0 = ((int64_t)ts.tv_nsec ^ ((int64_t)ts.tv_sec << 20)) & 0x7fffffff;
    }
    const long nmax = nl2 > nl ? nl2 : nl;
    x = malloc(sizeof(float) * nmax), vc = malloc(sizeof(float) * nmax), vu = malloc(sizeof(float) * nmax);
    x2 = hr ? malloc(sizeof(float) * nl2) : NULL, base2 = hr ? malloc(sizeof(float) * nl2) : NULL;
    rgba = malloc(sizeof(float) * 4 * (size_t)W2 * H2);
    const char *dump = getenv("QI_DUMP_DIR"), *replay = getenv("QI_REPLAY");
    const int total = (nsig - 1) + (hr ? nsig2 - 1 : 0);
    memset(out, 0, sizeof(qi_picture) * r->batch);
    for (int b = 0; b < r->batch && !rc; b++) {
        const int64_t seed = (int64_t)((uint64_t)seed0 + (uint64_t)b); /* wraps, never overflows */
        int dit_calls = 0;
        qi_rng rng, srng;
        qi_rng_seed(&rng, rng_type, (uint64_t)seed);
        qi_rng_randn(&rng, x, (uint32_t)nl);
        if (base)
            add_noise(x, base, nl, sig[0]);
        else
            for (long i = 0; i < nl; i++)
                x[i] *= sig[0];
        qi_rng *sampler_rng = &rng;
        if (srng_type != rng_type) {
            qi_rng_seed(&srng, srng_type, (uint64_t)seed);
            sampler_rng = &srng;
        }
        gen_ctx g = {.dit = e->dit, .pc = &pc, .pu = &pu, .h = h, .w = w, .guided = guided, .nl = nl, .cfg = r->cfg,
                     .vc = vc, .vu = vu, .cb = cb, .user = user, .image = b, .steps = nsig - 1, .step0 = 0,
                     .total = total, .base = mlat ? base : NULL, .mask = mlat, .dump = dump, .replay = replay,
                     .dit_calls = &dit_calls};
        PHASE("sampling");
        if (qi_sample(method, denoise, &g, x, nl, sig, nsig, sampler_rng, eta, sargs)) {
            rc = fail(err, errn, "sampling with %s failed", method);
            break;
        }
        if (g.stop) {
            rc = 1;
            break;
        }
        if (!hr) {
            PHASE("vae decode");
            qi_vae_decode(e->vae, x, h, w, rgba);
            to_picture(rgba, W, H, seed, &out[b]);
            continue;
        }

        /* the second pass: the first's latent upscaled (or its picture, resized and encoded again),
         * noised to the slice's first sigma with a fresh RNG of the same seed, sampled again */
        if (hr_modes[hr_mode].pixels) {
            float *px = malloc(sizeof(float) * 4 * (size_t)W * H);
            qi_vae_decode(e->vae, x, h, w, px);
            for (long i = 0; i < 4l * W * H; i++) { /* vae_decode(dtype f32): [0, 1], clamped */
                float v = (px[i] + 1.0f) * 0.5f;
                px[i] = v < 0.f ? 0.f : v > 1.f ? 1.f : v;
            }
            rs_resize(px, 4, H, W, H2, W2, hr_modes[hr_mode].mode, 0, rgba);
            for (long i = 0; i < 4l * W2 * H2; i++)
                rgba[i] = rgba[i] * 2.0f - 1.0f;
            qi_vae_encode(e->vae, rgba, H2, W2, base2);
            free(px);
        } else {
            rs_resize(x, 64, h, w, h2, w2, hr_modes[hr_mode].mode, hr_modes[hr_mode].aa, base2);
        }
        qi_rng_seed(&rng, rng_type, (uint64_t)seed);
        qi_rng_randn(&rng, x2, (uint32_t)nl2);
        add_noise(x2, base2, nl2, sig2[0]);
        sampler_rng = &rng;
        if (srng_type != rng_type) {
            qi_rng_seed(&srng, srng_type, (uint64_t)seed);
            sampler_rng = &srng;
        }
        gen_ctx g2 = {.dit = e->dit, .pc = &pc, .pu = &pu, .h = h2, .w = w2, .guided = guided, .nl = nl2,
                      .cfg = r->cfg, .vc = vc, .vu = vu, .cb = cb, .user = user, .image = b, .steps = nsig2 - 1,
                      .step0 = nsig - 1, .total = total, .base = mlat2 ? base2 : NULL, .mask = mlat2, .dump = dump,
                      .replay = replay, .dit_calls = &dit_calls};
        PHASE("hires sampling");
        if (qi_sample(method, denoise, &g2, x2, nl2, sig2, nsig2, sampler_rng, eta, sargs)) {
            rc = fail(err, errn, "sampling with %s failed", method);
            break;
        }
        if (g2.stop) {
            rc = 1;
            break;
        }
        PHASE("vae decode");
        qi_vae_decode(e->vae, x2, h2, w2, rgba);
        to_picture(rgba, W2, H2, seed, &out[b]);
    }
done:
    free(x); free(vc); free(vu); free(rgba); free(x2); free(base2);
    free(base); free(mlat); free(mlat2);
    free(cc); free(cu); free(sc); free(su);
    qi_prefix_free(&pc);
    qi_prefix_free(&pu);
    if (refs)
        for (int i = 0; i < r->nref; i++)
            ref_free(&refs[i]);
    free(refs); free(ti); free((void *)rl); free(rh); free(rw);
    free(sig); free(sig2);
    return rc;
}
