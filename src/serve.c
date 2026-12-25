/* qi-serve - the engine behind the two image APIs clients speak, every weight resident.
 *
 *   Stable Diffusion WebUI API: POST /sdapi/v1/txt2img, /sdapi/v1/img2img, /sdapi/v1/interrupt;
 *     GET /sdapi/v1/progress (with a live preview), /samplers, /schedulers, /sd-models, /options
 *   OpenAI images API: POST /v1/images/generations (JSON), /v1/images/edits (multipart);
 *     GET /v1/models
 *   qi: GET /qi/v1/capabilities - what this model takes, its limits and defaults
 *
 * Field names follow stable-diffusion.cpp's sd-server where WebUI has none (extra_images for
 * edit references, scheduler, flow_shift, eta), so a client of either works with both.
 * One picture is made at a time - a step needs every core - and the others wait their turn.
 * Pictures go out as PNG with a WebUI-style "parameters" text chunk. */
#include "engine.h"
#include "http.h"
#include "json.h"
#include "preview.h"
#include "sample.h"
#include "tui.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#include "stb_image_write.h"
#pragma GCC diagnostic pop

#define MAX_REFS QI_MAX_REFS
#define MAX_BATCH 64           /* pictures a request may ask for (batch_size * n_iter, n) */
#define MAX_WAITING 8          /* requests queued behind the one generating; more get 503 */
#define MAX_PROMPT (64 << 10)  /* bytes of a prompt, negative prompt or system prompt */

static qi_engine *engine;
static const char *model_name = "Qwen-Image 2.1";

/* ------------------------------------------------------------ output helpers */

static const char b64c[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static void b64_append(qi_str *s, const unsigned char *p, size_t n) {
    char q[4];
    size_t i;
    for (i = 0; i + 2 < n; i += 3) {
        q[0] = b64c[p[i] >> 2];
        q[1] = b64c[(p[i] & 3) << 4 | p[i + 1] >> 4];
        q[2] = b64c[(p[i + 1] & 15) << 2 | p[i + 2] >> 6];
        q[3] = b64c[p[i + 2] & 63];
        qi_str_append(s, q, 4);
    }
    if (i < n) {
        q[0] = b64c[p[i] >> 2];
        if (i + 1 < n) {
            q[1] = b64c[(p[i] & 3) << 4 | p[i + 1] >> 4];
            q[2] = b64c[(p[i + 1] & 15) << 2];
        } else {
            q[1] = b64c[(p[i] & 3) << 4];
            q[2] = '=';
        }
        q[3] = '=';
        qi_str_append(s, q, 4);
    }
}

/* t as valid UTF-8: undecodable bytes become U+FFFD, a cut-off last character is dropped.
 * malloc'd (NULL only when out of memory). */
static char *utf8_clean(const char *t, size_t n) {
    qi_utf8_out u = {0};
    qi_str o = {0};
    qi_utf8_feed(&u, &o, t ? t : "", t ? n : 0);
    qi_utf8_finish(&u);
    qi_utf8_free(&u);
    qi_str_append(&o, "", 0); /* a string even when t is empty */
    if (o.err) {
        qi_str_free(&o);
        return NULL;
    }
    return o.p;
}

/* a JSON string literal of t: escaped, and valid UTF-8 whatever the bytes were */
static void json_esc(qi_str *s, const char *t) {
    char *u = utf8_clean(t, t ? strlen(t) : 0);
    qi_str_json_str(s, u ? u : "", u ? strlen(u) : 0);
    free(u);
}

static void sprintf_str(qi_str *s, const char *fmt, ...) {
    char buf[1024];
    va_list ap, aq;
    va_start(ap, fmt);
    va_copy(aq, ap);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n >= (int)sizeof buf) { /* any length: an infotext carries whole prompts */
        char *b = malloc((size_t)n + 1);
        if (b) {
            vsnprintf(b, (size_t)n + 1, fmt, aq);
            qi_str_append(s, b, (size_t)n);
            free(b);
        } else
            s->err = 1;
    } else if (n > 0)
        qi_str_append(s, buf, (size_t)n);
    va_end(aq);
}

static uint32_t crc_table[256];
static pthread_once_t crc_once = PTHREAD_ONCE_INIT;

static void crc_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t v = i;
        for (int k = 0; k < 8; k++)
            v = v & 1 ? 0xedb88320u ^ (v >> 1) : v >> 1;
        crc_table[i] = v;
    }
}

static uint32_t crc32_png(const unsigned char *p, size_t n, uint32_t c) {
    pthread_once(&crc_once, crc_init); /* replies are encoded on many threads at once */
    c = ~c;
    for (size_t i = 0; i < n; i++)
        c = crc_table[(c ^ p[i]) & 255] ^ (c >> 8);
    return ~c;
}

/* A PNG of the picture with a "parameters" text chunk after IHDR, as WebUI writes them: tEXt
 * (Latin-1) when the text is ASCII, else iTXt (UTF-8; params must be valid UTF-8). NULL when
 * out of memory. */
static unsigned char *png_with_text(const qi_picture *p, int alpha, const char *params, int *len) {
    const int ch = alpha ? 4 : 3;
    *len = 0;
    uint8_t *px = malloc((size_t)p->w * p->h * ch);
    if (!px)
        return NULL;
    for (long i = 0; i < (long)p->w * p->h; i++)
        for (int c = 0; c < ch; c++)
            px[i * ch + c] = p->rgba[i * 4 + c];
    int n = 0;
    unsigned char *png = stbi_write_png_to_mem(px, p->w * ch, p->w, p->h, ch, &n);
    free(px);
    if (!png)
        return NULL;
    *len = n;
    if (!params)
        return png;
    int utf8 = 0;
    for (const char *c = params; *c; c++)
        if ((unsigned char)*c >= 0x80)
            utf8 = 1;
    static const char key[] = "parameters"; /* sizeof: with its NUL */
    /* iTXt: keyword NUL, compression flag 0, method 0, empty language NUL, empty translated keyword NUL */
    const size_t hl = sizeof key + (utf8 ? 4 : 0);
    const size_t tl = strlen(params), clen = hl + tl;
    if (clen > (size_t)0x7fffffff - 12 - (size_t)n)
        return png;
    unsigned char *o = malloc((size_t)n + 12 + clen);
    if (!o)
        return png; /* the picture without its text */
    const size_t ihdr_end = 8 + 25;              /* signature + IHDR chunk */
    memcpy(o, png, ihdr_end);
    unsigned char *q = o + ihdr_end;
    q[0] = (unsigned char)(clen >> 24), q[1] = (unsigned char)(clen >> 16), q[2] = (unsigned char)(clen >> 8),
    q[3] = (unsigned char)clen;
    memcpy(q + 4, utf8 ? "iTXt" : "tEXt", 4);
    memcpy(q + 8, key, sizeof key);
    memset(q + 8 + sizeof key, 0, hl - sizeof key);
    memcpy(q + 8 + hl, params, tl);
    uint32_t c = crc32_png(q + 4, 4 + clen, 0);
    q[8 + clen] = (unsigned char)(c >> 24), q[9 + clen] = (unsigned char)(c >> 16), q[10 + clen] = (unsigned char)(c >> 8),
    q[11 + clen] = (unsigned char)c;
    memcpy(q + 12 + clen, png + ihdr_end, (size_t)n - ihdr_end);
    *len = n + 12 + (int)clen;
    STBIW_FREE(png);
    return o;
}

/* ------------------------------------------------------------ the generation slot */

static pthread_mutex_t gen_lock = PTHREAD_MUTEX_INITIALIZER;   /* held while generating */
static pthread_mutex_t st_lock = PTHREAD_MUTEX_INITIALIZER;    /* the state below */
static struct {
    int busy, waiting, interrupt;
    int image, images, step, steps;
    double t0;
    float *latent;
    int lh, lw;
    long latent_seq;
    unsigned char *preview_png;
    int preview_len;
    long preview_seq;
} st;

/* ------------------------------------------------------------ time estimates
 *
 * One estimator for /sdapi/v1/progress and the panel, under st_lock. Seconds a step: the median
 * of the measured steps of the pass (the first pass and hires separately); before any, the rate
 * this server measured last for the same token count and guidance, else this machine's cost
 * model. Time left: the rest of the running step (counted down), the steps after it, a hires
 * pass, the VAE decode (its rate measured as it runs) and the pictures still to come. */

#define EST_N 32
static struct {
    int on;
    int W, H, hW, hH, guided, hires, images;
    int S, hS;                 /* the passes' steps (the engine counts them on: S + hS in all) */
    int pass;                  /* 0 preparing, 1 sampling, 2 hires sampling, 3 decoding */
    int image, step;           /* step: the engine's counter, over both passes */
    double t_step;             /* the last step's end (or the pass's start) */
    double d[2][EST_N];        /* the measured steps of each pass */
    int nd[2];
    double t_dec;
    long dec_px;
    double t_begin;
} es;
static struct {
    long T;
    int guided;
    double per;
} rates[8];
static int nrates;
static double dec_rate = 11.9 / (1024.0 * 1024.0); /* s per decoded pixel: 1024x1024 in 11.9 s */

/* this machine's step at T image tokens, both guidance passes when guided, at the clock it holds
 * once the turbo budget is spent (a minute in: 8 % slower than the first steps): 11.5 s at
 * 1024x1024 without guidance, 2.6 s at 512x512 (the GEMMs linear in T, attention quadratic) */
static double step_model(long T, int guided) { return (guided ? 2 : 1) * 1.08 * (2.26e-3 * T + 8.0e-8 * (double)T * T); }

static double median(const double *v, int n) {
    double t[EST_N];
    memcpy(t, v, sizeof(double) * n);
    for (int i = 1; i < n; i++)
        for (int k = i; k > 0 && t[k - 1] > t[k]; k--) {
            double x = t[k];
            t[k] = t[k - 1];
            t[k - 1] = x;
        }
    return n % 2 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
}

/* the rate a pass holds: the median of its last steps (the clock only comes down, then stays) */
#define EST_RECENT 5
static double recent(int p) {
    const int k = es.nd[p] < EST_RECENT ? es.nd[p] : EST_RECENT;
    return median(es.d[p] + es.nd[p] - k, k);
}

static long tokens_of(int w, int h) { return (long)(w / 16) * (h / 16); }

static void est_begin(const qi_request *r, int images) {
    memset(&es, 0, sizeof es);
    es.on = 1;
    es.W = r->width, es.H = r->height, es.images = images;
    es.guided = r->cfg != 1.0f || qi_sample_needs_uncond(r->sampler && *r->sampler ? r->sampler : "euler");
    es.S = r->init ? (int)floor(r->steps * (double)r->strength) : r->steps;
    if (es.S < 1)
        es.S = 1;
    es.hires = r->hires;
    if (r->hires) {
        double tw = r->hr_width ? r->hr_width : r->hr_height ? r->hr_height : round(r->width * (double)r->hr_scale);
        double th = r->hr_height ? r->hr_height : r->hr_width ? r->hr_width : round(r->height * (double)r->hr_scale);
        es.hW = ((int)tw + 31) / 32 * 32, es.hH = ((int)th + 31) / 32 * 32;
        es.hS = r->hr_steps > 0 ? r->hr_steps : r->steps; /* the engine: hr_steps, else all the steps */
    }
    es.t_step = es.t_begin = qi_now();
}

/* the sustained seconds of a step at T tokens: as this server measured it last, else the model */
static double prior(long T) {
    for (int i = nrates - 1; i >= 0; i--)
        if (rates[i].T == T && rates[i].guided == es.guided)
            return rates[i].per;
    return step_model(T, es.guided);
}

/* the CPU runs its first minute or so on a turbo budget, ~8 % faster than it then holds: steps
 * measured in that time do not pull the rate below the sustained one */
#define EST_TURBO_S 75.0

/* the seconds of a step of pass p (0 first, 1 hires); *measured when from this request */
static double est_per(int p, int *measured) {
    const long T = p ? tokens_of(es.hW, es.hH) : tokens_of(es.W, es.H);
    const int turbo = qi_now() - es.t_begin < EST_TURBO_S;
    *measured = es.nd[p] > 0;
    if (es.nd[p])
        return turbo ? fmax(recent(p), prior(T)) : recent(p);
    if (p && es.nd[0]) { /* hires before its first step: the first pass's, scaled by the model */
        const double r = recent(0) * step_model(T, es.guided) / step_model(tokens_of(es.W, es.H), es.guided);
        return turbo ? fmax(r, prior(T)) : r;
    }
    return prior(T);
}

/* the rest of a running stretch expected to take `full` seconds, `el` of them gone: counts down,
 * and stays at a small part of it when it runs over */
static double rest(double full, double el) { return el < 0.95 * full ? full - el : 0.05 * full; }

/* now: seconds a step of the running pass, seconds left; *measured: the step rate is measured */
static void est_now(double t, double *per, double *left, int *measured) {
    int m0, m1;
    const double pb = est_per(0, &m0), ph = es.hires ? est_per(1, &m1) : 0;
    if (!es.hires)
        m1 = 0;
    const long dpx = es.hires ? (long)es.hW * es.hH : (long)es.W * es.H;
    const double dec = dec_rate * dpx;
    const double pic = es.S * pb + (es.hires ? es.hS * ph : 0) + dec;
    double cur;
    switch (es.pass) {
    case 1:
        cur = (es.S - es.step - 1) * pb + rest(pb, t - es.t_step) + (es.hires ? es.hS * ph : 0) + dec;
        if (es.step >= es.S)
            cur = (es.hires ? es.hS * ph : 0) + dec;
        break;
    case 2: {
        const int done = es.step - es.S; /* the hires steps done */
        cur = (es.hS - done - 1) * ph + rest(ph, t - es.t_step) + dec;
        if (done >= es.hS)
            cur = dec;
    } break;
    case 3: cur = rest(dec, t - es.t_dec); break;
    default: cur = pic;
    }
    *left = cur + (es.images - es.image - 1) * pic;
    *per = es.pass == 2 ? ph : pb;
    *measured = es.pass == 2 ? m1 : m0;
}

/* the engine's phases: they switch the pass and time the decode */
static void est_phase(const char *name) {
    const double t = qi_now();
    pthread_mutex_lock(&st_lock);
    if (es.on) {
        if (es.pass == 3 && es.dec_px > 0 && t > es.t_dec) /* a decode ended */
            dec_rate = 0.5 * dec_rate + 0.5 * (t - es.t_dec) / es.dec_px;
        int was = es.pass;
        es.pass = !strcmp(name, "sampling") ? 1 : !strcmp(name, "hires sampling") ? 2 : !strcmp(name, "vae decode") ? 3 : 0;
        if (es.pass == 1 && was == 3 && es.image + 1 < es.images) /* the pictures go one after another */
            es.image++;
        if (es.pass == 1 || es.pass == 2) {
            es.step = es.pass == 2 ? es.S : 0, es.t_step = t;
            st.step = es.step, st.image = es.image;
        }
        if (es.pass == 3) {
            es.t_dec = t;
            es.dec_px = was == 2 || (es.hires && was != 1) ? (long)es.hW * es.hH : (long)es.W * es.H;
        }
    }
    pthread_mutex_unlock(&st_lock);
    if (qi_ui_on())
        qi_ui_phase(name);
}

/* the request ended: its decode, and its rate for the next request alike */
static void est_end(void) {
    const double t = qi_now();
    pthread_mutex_lock(&st_lock);
    if (es.pass == 3 && es.dec_px > 0 && t > es.t_dec)
        dec_rate = 0.5 * dec_rate + 0.5 * (t - es.t_dec) / es.dec_px;
    if (es.nd[0]) {
        if (nrates == 8) {
            memmove(rates, rates + 1, sizeof rates[0] * 7);
            nrates--;
        }
        rates[nrates].T = tokens_of(es.W, es.H);
        rates[nrates].guided = es.guided;
        rates[nrates++].per = recent(0);
    }
    es.on = 0;
    pthread_mutex_unlock(&st_lock);
}

/* for the panel */
static int est_for_ui(double *per, double *left, int *measured) {
    pthread_mutex_lock(&st_lock);
    int on = es.on;
    if (on)
        est_now(qi_now(), per, left, measured);
    pthread_mutex_unlock(&st_lock);
    return on;
}

static int progress_cb(void *u, int image, int step, int steps, const float *lat, int h, int w) {
    (void)u;
    const double tnow = qi_now();
    pthread_mutex_lock(&st_lock);
    if (es.on) {
        const int p = es.pass == 2 ? 1 : 0;
        if (image != es.image)
            es.image = image, es.step = 0;
        if ((es.pass == 1 || es.pass == 2) && step == es.step + 1 && tnow > es.t_step) {
            if (es.nd[p] == EST_N) {
                memmove(es.d[p], es.d[p] + 1, sizeof(double) * (EST_N - 1));
                es.nd[p]--;
            }
            es.d[p][es.nd[p]++] = tnow - es.t_step;
        }
        /* the engine's total is both passes' steps */
        if (es.hires && es.pass == 2)
            es.hS = steps - es.S;
        else if (es.hires)
            es.S = steps - es.hS;
        else
            es.S = steps;
        es.step = step;
        es.t_step = tnow;
    }
    st.image = image;
    st.step = step;
    st.steps = steps;
    if (lat) {
        if (st.lh != h || st.lw != w || !st.latent) {
            free(st.latent);
            st.latent = malloc(sizeof(float) * 64 * h * w);
            st.lh = h, st.lw = w;
        }
        if (st.latent) { /* no memory: no preview */
            memcpy(st.latent, lat, sizeof(float) * 64 * h * w);
            st.latent_seq++;
        }
    }
    int stop = st.interrupt;
    pthread_mutex_unlock(&st_lock);
    qi_ui_step(image, step, steps);
    return stop;
}

/* ------------------------------------------------------------ requests */

static const struct {
    const char *webui, *qi;
} sampler_names[] = {
    {"Euler", "euler"}, {"Euler a", "euler_a"}, {"Heun", "heun"}, {"DPM2", "dpm2"}, {"DPM++ 2S a", "dpm++2s_a"},
    {"DPM++ 2M", "dpm++2m"}, {"DPM++ 2M v2", "dpm++2mv2"}, {"DPM++ 2M SDE", "dpm++2m_sde"}, {"LCM", "lcm"},
    {"iPNDM", "ipndm"}, {"iPNDM_v", "ipndm_v"}, {"DDIM", "ddim_trailing"}, {"TCD", "tcd"}, {"LMS", "lms"},
    {"Res Multistep", "res_multistep"}, {"Res 2s", "res_2s"}, {"ER SDE", "er_sde"},
};

static const char *sampler_of(const char *s) {
    if (!s || !*s)
        return NULL;
    for (size_t i = 0; i < sizeof sampler_names / sizeof *sampler_names; i++)
        if (!strcasecmp(s, sampler_names[i].webui) || !strcasecmp(s, sampler_names[i].qi))
            return sampler_names[i].qi;
    for (int i = 0; qi_sample_methods[i]; i++)
        if (!strcasecmp(s, qi_sample_methods[i]))
            return qi_sample_methods[i];
    return s; /* the engine names what it does not know */
}

static const char *scheduler_of(const char *s) {
    if (!s || !*s || !strcasecmp(s, "automatic") || !strcasecmp(s, "default"))
        return NULL;
    for (int i = 0; qi_schedulers[i]; i++)
        if (!strcasecmp(s, qi_schedulers[i]))
            return qi_schedulers[i];
    if (!strcasecmp(s, "normal"))
        return "discrete";
    return s;
}

/* a base64 or data-URL picture */
static int pic_of(const char *b64, qi_image *im) {
    const char *c = strchr(b64, ',');
    if (!strncmp(b64, "data:", 5) && c)
        b64 = c + 1;
    size_t n = strlen(b64);
    unsigned char *buf = malloc(n * 3 / 4 + 4);
    if (!buf)
        return -1;
    long len = qi_b64_decode(b64, n, buf, n * 3 / 4 + 4);
    int r = len > 0 ? qi_image_load_mem(buf, len, im) : -1;
    free(buf);
    return r;
}

typedef struct {
    qi_request r;
    qi_image refs[MAX_REFS], init, mask;
    int have_init, have_mask;
    char sampler[64], scheduler[64];
    int total;                 /* batch_size * n_iter */
} job_t;

static void job_free(job_t *j) {
    for (int i = 0; i < j->r.nref; i++)
        qi_image_free(&j->refs[i]);
    if (j->have_init)
        qi_image_free(&j->init);
    if (j->have_mask)
        qi_image_free(&j->mask);
}

/* Numbers from the network, clamped before they are converted: a double out of an int's range
 * converts to anything (undefined). The engine checks the ranges that matter. */
static int clamp_int(double v, int d) {
    if (!(v == v))
        return d;
    return v > 1e9 ? 1000000000 : v < -1e9 ? -1000000000 : (int)v;
}
static int int_at(const qi_json *o, const char *k, int d) { return clamp_int(qi_json_num_at(o, k, d), d); }
static int int_of(const char *s) { return clamp_int(strtod(s, NULL), 0); }
static int64_t seed_of(double v) { /* < 0 (or not a number): random */
    return !(v >= 0) ? -1 : v >= 9.2e18 ? (int64_t)9200000000000000000ll : (int64_t)v;
}
static int total_of(long long a, long long b) { /* pictures: a * b, each at least 1, saturated */
    long long t = (a < 1 ? 1 : a) * (b < 1 ? 1 : b);
    return t > 1000000 ? 1000000 : (int)t;
}

static const char *prompts_ok(const qi_request *r) {
    if ((r->prompt && strlen(r->prompt) > MAX_PROMPT) || (r->negative && strlen(r->negative) > MAX_PROMPT) ||
        (r->system_prompt && strlen(r->system_prompt) > MAX_PROMPT))
        return "a prompt is over 64 KiB";
    return NULL;
}

/* the WebUI / sd-server request body to a qi_request; 0 or an error message */
static const char *parse_webui(const qi_json *o, job_t *j, int img2img) {
    qi_request *r = &j->r;
    qi_request_defaults(r);
    r->prompt = qi_json_str_at(o, "prompt", "");
    r->negative = qi_json_str_at(o, "negative_prompt", "");
    r->width = int_at(o, "width", 0); /* 0: the engine's (from the last reference, or 1024) */
    r->height = int_at(o, "height", 0);
    r->steps = int_at(o, "steps", 40);
    r->cfg = (float)qi_json_num_at(o, "cfg_scale", 1);
    r->seed = seed_of(qi_json_num_at(o, "seed", -1));
    j->total = total_of(int_at(o, "batch_size", 1), int_at(o, "n_iter", 1));
    r->batch = j->total;
    const char *s = sampler_of(qi_json_str_at(o, "sampler_name", qi_json_str_at(o, "sampler_index", NULL)));
    if (s) {
        snprintf(j->sampler, sizeof j->sampler, "%s", s);
        r->sampler = j->sampler;
    }
    s = scheduler_of(qi_json_str_at(o, "scheduler", NULL));
    if (s) {
        snprintf(j->scheduler, sizeof j->scheduler, "%s", s);
        r->scheduler = j->scheduler;
    }
    const qi_json *v = qi_json_at(o, "eta");
    if (v && v->kind == QI_JSON_NUM)
        r->eta = (float)v->num;
    v = qi_json_at(o, "flow_shift");
    if (v && v->kind == QI_JSON_NUM)
        r->flow_shift = (float)v->num;
    r->rng = qi_json_str_at(o, "rng", NULL);
    r->sampler_rng = qi_json_str_at(o, "sampler_rng", NULL);
    r->sampler_args = qi_json_str_at(o, "sampler_args", NULL);
    r->sigmas = qi_json_str_at(o, "sigmas", NULL);
    v = qi_json_at(o, "system_prompt");
    if (v && v->kind == QI_JSON_STR)
        r->system_prompt = v->str;
    const char *bad = prompts_ok(r);
    if (bad)
        return bad;
    /* edit references: sd-server's extra_images (also accepted: ref_images) */
    const qi_json *a = qi_json_at(o, "extra_images");
    if (!a)
        a = qi_json_at(o, "ref_images");
    if (a && a->kind == QI_JSON_ARR)
        for (const qi_json *e = a->child; e && r->nref < MAX_REFS; e = e->next) {
            if (e->kind != QI_JSON_STR)
                continue;
            if (pic_of(e->str, &j->refs[r->nref]))
                return "a reference picture is not a PNG, JPEG or BMP (of at most 16384 px a side, 64 MP)";
            r->nref++;
        }
    r->refs = j->refs;
    if (img2img) {
        a = qi_json_at(o, "init_images");
        if (a && a->kind == QI_JSON_ARR && a->child && a->child->kind == QI_JSON_STR) {
            if (pic_of(a->child->str, &j->init))
                return "the init picture is not a PNG, JPEG or BMP (of at most 16384 px a side, 64 MP)";
            j->have_init = 1;
            r->init = &j->init;
        }
        r->strength = (float)qi_json_num_at(o, "denoising_strength", 0.75);
        const char *m = qi_json_str_at(o, "mask", NULL);
        if (m && *m) {
            if (pic_of(m, &j->mask))
                return "the mask is not a PNG, JPEG or BMP (of at most 16384 px a side, 64 MP)";
            j->have_mask = 1;
            r->mask = &j->mask;
        }
        r->mask_invert = int_at(o, "inpainting_mask_invert", 0) != 0 || qi_json_bool_at(o, "inpainting_mask_invert", 0);
    } else if (qi_json_bool_at(o, "enable_hr", 0)) {
        r->hires = 1;
        r->hr_scale = (float)qi_json_num_at(o, "hr_scale", 2);
        r->hr_steps = int_at(o, "hr_steps", int_at(o, "hr_second_pass_steps", 0));
        r->hr_strength = (float)qi_json_num_at(o, "denoising_strength", 0.7);
        r->hr_width = int_at(o, "hr_resize_x", 0);
        r->hr_height = int_at(o, "hr_resize_y", 0);
        r->hr_upscaler = qi_json_str_at(o, "hr_upscaler", NULL);
    }
    return NULL;
}

static const char *total_ok(const job_t *j) {
    return j->total < 1 || j->total > MAX_BATCH ? "at most 64 pictures a request (batch_size * n_iter, or n)" : NULL;
}

/* WebUI-style infotext of a picture, valid UTF-8 (malloc'd; NULL when out of memory) */
static char *infotext(const qi_request *r, const qi_picture *p) {
    qi_str s = {0};
    qi_str_append(&s, r->prompt, strlen(r->prompt));
    if (r->negative && *r->negative)
        sprintf_str(&s, "\nNegative prompt: %s", r->negative);
    sprintf_str(&s, "\nSteps: %d, Sampler: %s, Schedule type: %s, CFG scale: %g, Seed: %lld, Size: %dx%d, Model: %s",
                r->steps, r->sampler ? r->sampler : "euler", r->scheduler ? r->scheduler : "default", r->cfg,
                (long long)p->seed, p->w, p->h, model_name);
    if (r->nref)
        sprintf_str(&s, ", Reference images: %d", r->nref);
    if (r->init)
        sprintf_str(&s, ", Denoising strength: %g", r->strength);
    if (r->hires)
        sprintf_str(&s, ", Hires upscale: first pass %dx%d", r->width, r->height);
    char *u = s.err ? NULL : utf8_clean(s.p, s.len);
    qi_str_free(&s);
    return u;
}

/* The generation runs on a thread of its own with a large stack: connection threads have
 * 256 KiB, and the engine's kernels (and the pool, which runs task 0 on the calling thread)
 * keep tens of KiB of tiles on the stack. */
typedef struct {
    job_t *j;
    qi_picture *out;
    char *err;
    size_t errn;
    int rc;
} gen_arg;

static void *gen_thread(void *p) {
    gen_arg *g = p;
    qi_pool_pin0(); /* task 0 of every pooled loop runs here: on the pool's cpu 0 */
    g->rc = qi_generate(engine, &g->j->r, progress_cb, NULL, g->out, g->err, g->errn);
    return NULL;
}

static int generate_big_stack(job_t *j, qi_picture *out, char *err, size_t errn) {
    gen_arg g = {j, out, err, errn, -1};
    pthread_t t;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setstacksize(&at, 64u << 20);
    if (pthread_create(&t, &at, gen_thread, &g)) {
        pthread_attr_destroy(&at);
        snprintf(err, errn, "cannot start the generation thread");
        return -1;
    }
    pthread_attr_destroy(&at);
    pthread_join(t, NULL);
    return g.rc;
}

/* run_job's outcomes beside the engine's 0 (done), 1 (interrupted), -1 (refused, err) */
#define JOB_BUSY -2            /* the queue is full */
#define JOB_NOMEM -3

/* runs a job in the slot; pictures out (*out NULL unless 0 or 1), or an error.
 * A client that disconnects while waiting or generating is not noticed: qi_http_conn does
 * not expose its socket, so the job runs out and the reply goes nowhere. The queue is
 * capped (MAX_WAITING) so that abandoned requests cannot pile up without bound. */
static int run_job(job_t *j, qi_picture **out, char *err, size_t errn) {
    qi_request_size(&j->r, &j->r.width, &j->r.height); /* none given: from the references, as the engine */
    *out = calloc(j->total, sizeof(qi_picture));
    if (!*out) {
        snprintf(err, errn, "out of memory");
        return JOB_NOMEM;
    }
    pthread_mutex_lock(&st_lock);
    if (st.waiting >= MAX_WAITING) {
        pthread_mutex_unlock(&st_lock);
        free(*out);
        *out = NULL;
        snprintf(err, errn, "%d requests are waiting already; try again later", MAX_WAITING);
        return JOB_BUSY;
    }
    st.waiting++;
    qi_ui_queue(st.waiting - (st.busy ? 0 : 1) > 0 ? st.waiting - (st.busy ? 0 : 1) : 0);
    pthread_mutex_unlock(&st_lock);
    pthread_mutex_lock(&gen_lock);
    pthread_mutex_lock(&st_lock);
    st.waiting--;
    qi_ui_queue(st.waiting);
    st.busy = 1;
    st.interrupt = 0;
    st.image = 0;
    st.images = j->total;
    st.step = 0;
    st.steps = j->r.steps;
    st.t0 = qi_now();
    est_begin(&j->r, j->total);
    st.steps = es.S + (es.hires ? es.hS : 0); /* the engine counts both passes on */
    free(st.preview_png);
    st.preview_png = NULL;
    free(st.latent);
    st.latent = NULL;
    pthread_mutex_unlock(&st_lock);
    double t0 = qi_now();
    qi_ui_job_begin(j->r.nref ? "EDIT" : j->r.mask ? "INPAINT" : j->r.init ? "IMG2IMG" : "PAINT", j->r.width,
                    j->r.height, j->r.steps, j->total, j->r.sampler, j->r.scheduler, j->r.cfg, (long long)j->r.seed,
                    j->r.nref, j->r.prompt);
    int rc = generate_big_stack(j, *out, err, errn), got = 0;
    est_end();
    for (int i = 0; rc >= 0 && i < j->total; i++)
        got += (*out)[i].rgba != NULL;
    if (qi_ui_on())
        qi_ui_job_end(rc < 0 ? -1 : rc, got, rc < 0 ? err : NULL);
    else
        qi_log("%dx%d x%d, %d steps, %s: %s in %.1f s", j->r.width, j->r.height, j->total, j->r.steps,
               j->r.nref ? "edit" : j->r.mask ? "inpaint" : j->r.init ? "img2img" : "txt2img", rc < 0 ? err : rc ? "interrupted" : "done", qi_now() - t0);
    pthread_mutex_lock(&st_lock);
    st.busy = 0;
    pthread_mutex_unlock(&st_lock);
    pthread_mutex_unlock(&gen_lock);
    return rc;
}

/* a job that did not give pictures: its one reply */
static int reply_failed(qi_http_conn *c, int rc, const char *err) {
    if (rc == JOB_BUSY)
        return qi_http_error(c, 503, "server_error", err);
    if (rc == JOB_NOMEM)
        return qi_http_error(c, 500, "server_error", err);
    return qi_http_error(c, 422, "invalid_request_error", err);
}

static void pics_free(qi_picture *pics, int n) {
    for (int i = 0; pics && i < n; i++)
        qi_picture_free(&pics[i]);
    free(pics);
}

/* The pictures a job made: all of them, or on an interrupt the ones finished before it. */
static int reply_webui(qi_http_conn *c, const qi_json *body, job_t *j, qi_picture *pics, int rc) {
    qi_str s = {0};
    int done[MAX_BATCH], n = 0;
    for (int i = 0; i < j->total; i++)
        if (pics[i].rgba)
            done[n++] = i;
    qi_str_append(&s, "{\"images\":[", 11);
    for (int k = 0; k < n && !s.err; k++) {
        const qi_picture *p = &pics[done[k]];
        char *params = infotext(&j->r, p);
        int len;
        unsigned char *png = params ? png_with_text(p, 0, params, &len) : NULL;
        if (!png)
            s.err = 1;
        else {
            if (k)
                qi_str_append(&s, ",", 1);
            qi_str_append(&s, "\"", 1);
            b64_append(&s, png, (size_t)len);
            qi_str_append(&s, "\"", 1);
        }
        free(png);
        free(params);
    }
    qi_str_append(&s, "],\"parameters\":", 15);
    {
        /* the echoed request without its pictures would be kinder, but WebUI echoes it all;
         * through the UTF-8 filter, since the parser passes bytes through as they came */
        long need = qi_json_write(body, NULL, 0);
        char *b = need >= 0 ? malloc((size_t)need + 1) : NULL;
        if (b) {
            qi_json_write(body, b, (size_t)need + 1);
            qi_utf8_out u = {0};
            qi_utf8_feed(&u, &s, b, (size_t)need);
            qi_utf8_finish(&u);
            qi_utf8_free(&u);
            free(b);
        } else
            s.err = 1;
    }
    qi_str_append(&s, ",\"info\":", 8);
    {
        qi_str info = {0};
        char *it = n ? infotext(&j->r, &pics[done[0]]) : NULL;
        qi_str_append(&info, "{\"all_seeds\":[", 14);
        for (int k = 0; k < n; k++)
            sprintf_str(&info, "%s%lld", k ? "," : "", (long long)pics[done[k]].seed);
        sprintf_str(&info, "],\"seed\":%lld,\"interrupted\":%s,\"infotexts\":[", n ? (long long)pics[done[0]].seed : -1LL,
                    rc ? "true" : "false");
        if (it)
            json_esc(&info, it);
        qi_str_append(&info, "]}", 2);
        if (info.err)
            s.err = 1;
        else
            json_esc(&s, info.p);
        free(it);
        qi_str_free(&info);
    }
    qi_str_append(&s, "}", 1);
    int r = s.err ? qi_http_error(c, 500, "server_error", "out of memory") : qi_http_json(c, 200, s.p);
    qi_str_free(&s);
    return r;
}

static int handle_webui(qi_http_conn *c, const qi_http_req *req, int img2img) {
    char perr[256] = "";
    qi_json *o = qi_json_parse(req->body, req->body_len, perr, sizeof perr);
    if (!o || o->kind != QI_JSON_OBJ) {
        qi_json_free(o);
        return qi_http_error(c, 400, "invalid_request_error", *perr ? perr : "the body must be a JSON object");
    }
    job_t *j = calloc(1, sizeof *j);
    if (!j) {
        qi_json_free(o);
        return qi_http_error(c, 500, "server_error", "out of memory");
    }
    const char *bad = parse_webui(o, j, img2img);
    if (!bad)
        bad = total_ok(j);
    if (bad) {
        job_free(j);
        free(j);
        qi_json_free(o);
        return qi_http_error(c, 400, "invalid_request_error", bad);
    }
    qi_picture *pics;
    char err[512] = "";
    int rc = run_job(j, &pics, err, sizeof err);
    int r = rc < 0 ? reply_failed(c, rc, err) : reply_webui(c, o, j, pics, rc);
    pics_free(pics, j->total);
    job_free(j);
    free(j);
    qi_json_free(o);
    return r;
}

/* ------------------------------------------------------------ OpenAI images */

static int reply_openai(qi_http_conn *c, job_t *j, qi_picture *pics, int rc) {
    (void)rc; /* an interrupted job: the pictures finished before it */
    qi_str s = {0};
    sprintf_str(&s, "{\"created\":%ld,\"data\":[", (long)time(NULL));
    for (int i = 0, k = 0; i < j->total && !s.err; i++) {
        if (!pics[i].rgba)
            continue;
        char *params = infotext(&j->r, &pics[i]);
        int len;
        unsigned char *png = params ? png_with_text(&pics[i], 0, params, &len) : NULL;
        if (!png)
            s.err = 1;
        else {
            sprintf_str(&s, "%s{\"b64_json\":\"", k++ ? "," : "");
            b64_append(&s, png, (size_t)len);
            sprintf_str(&s, "\",\"revised_prompt\":");
            json_esc(&s, j->r.prompt);
            sprintf_str(&s, ",\"seed\":%lld}", (long long)pics[i].seed);
        }
        free(png);
        free(params);
    }
    qi_str_append(&s, "]}", 2);
    int r = s.err ? qi_http_error(c, 500, "server_error", "out of memory") : qi_http_json(c, 200, s.p);
    qi_str_free(&s);
    return r;
}

/* "1024x768" (1 when it is one), "auto" */
static int size_of(const char *s, qi_request *r) {
    char *e;
    if (!s)
        return 0;
    double w = strtod(s, &e);
    if (e == s || (*e != 'x' && *e != 'X'))
        return 0;
    const char *t = e + 1;
    double h = strtod(t, &e);
    if (e == t)
        return 0;
    r->width = clamp_int(w, 0);
    r->height = clamp_int(h, 0);
    return 1;
}

static int handle_openai_gen(qi_http_conn *c, const qi_http_req *req) {
    char perr[256] = "";
    qi_json *o = qi_json_parse(req->body, req->body_len, perr, sizeof perr);
    if (!o || o->kind != QI_JSON_OBJ) {
        qi_json_free(o);
        return qi_http_error(c, 400, "invalid_request_error", *perr ? perr : "the body must be a JSON object");
    }
    job_t *j = calloc(1, sizeof *j);
    if (!j) {
        qi_json_free(o);
        return qi_http_error(c, 500, "server_error", "out of memory");
    }
    const char *bad = parse_webui(o, j, 0); /* the WebUI names are accepted as extensions */
    size_of(qi_json_str_at(o, "size", NULL), &j->r);
    j->total = j->r.batch = total_of(int_at(o, "n", j->total), 1);
    if (!bad)
        bad = total_ok(j);
    qi_picture *pics = NULL;
    char err[512] = "";
    int r;
    if (bad)
        r = qi_http_error(c, 400, "invalid_request_error", bad);
    else {
        int rc = run_job(j, &pics, err, sizeof err);
        r = rc < 0 ? reply_failed(c, rc, err) : reply_openai(c, j, pics, rc);
    }
    pics_free(pics, j->total);
    job_free(j);
    free(j);
    qi_json_free(o);
    return r;
}

/* multipart/form-data: each part's name, filename and bytes */
typedef struct {
    char name[64];
    int is_file;
    const char *data;
    size_t len;
} part_t;

/* a parameter of a part's headers: `key="` at the start of a word, so that name= is not
 * found inside filename= */
static const char *param_at(const char *p, const char *end, const char *key) {
    const size_t kl = strlen(key);
    for (const char *q = p; q < end && (q = memmem(q, end - q, key, kl)); q += kl)
        if (q > p && (q[-1] == ';' || q[-1] == ' ' || q[-1] == '\t'))
            return q + kl;
    return NULL;
}

static int multipart(const qi_http_req *req, part_t *parts, int maxp) {
    const char *ct = qi_http_hdr(req, "content-type"), *b = ct ? strstr(ct, "boundary=") : NULL;
    char bound[200];
    int n = 0;
    if (!b)
        return -1;
    b += 9;
    if (*b == '"')
        b++;
    snprintf(bound, sizeof bound, "--%.*s", (int)strcspn(b, "\";"), b);
    const char *p = req->body, *end = req->body + req->body_len;
    size_t bl = strlen(bound);
    p = memmem(p, end - p, bound, bl);
    while (p && n < maxp) {
        p += bl;
        if (p + 2 <= end && p[0] == '-' && p[1] == '-')
            break;
        p += strspn(p, "\r\n");
        const char *hend = memmem(p, end - p, "\r\n\r\n", 4);
        if (!hend)
            break;
        part_t *pt = &parts[n];
        memset(pt, 0, sizeof *pt);
        const char *nm = param_at(p, hend, "name=\"");
        if (nm)
            snprintf(pt->name, sizeof pt->name, "%.*s", (int)strcspn(nm, "\""), nm);
        pt->is_file = param_at(p, hend, "filename=") != NULL;
        pt->data = hend + 4;
        const char *next = memmem(pt->data, end - pt->data, bound, bl);
        if (!next)
            break;
        pt->len = (size_t)(next - pt->data);
        if (pt->len >= 2 && pt->data[pt->len - 2] == '\r')
            pt->len -= 2;
        n++;
        p = next;
    }
    return n;
}

/* OpenAI's mask: transparent (alpha 0) is repainted. As the engine's mask (white repainted):
 * 1 - alpha. A mask without any transparency is taken as a black-and-white one. */
static void mask_from_alpha(qi_image *m) {
    const long P = (long)m->w * m->h;
    const float *a = m->rgba + 3 * P;
    int transparent = 0;
    for (long p = 0; p < P && !transparent; p++)
        transparent = a[p] < 0.999f;
    if (!transparent)
        return;
    for (int c = 0; c < 3; c++)
        for (long p = 0; p < P; p++)
            m->rgba[c * P + p] = 1.f - a[p];
}

/* to a multiple of 32 within the engine's sizes */
static int align32(double v) {
    int a = (int)(v / 32 + 0.5) * 32;
    return a < 64 ? 64 : a > 4096 ? 4096 : a;
}

static int handle_openai_edit(qi_http_conn *c, const qi_http_req *req) {
    part_t parts[48];
    int np = multipart(req, parts, 48);
    if (np < 0)
        return qi_http_error(c, 400, "invalid_request_error", "expected multipart/form-data");
    job_t *j = calloc(1, sizeof *j);
    if (!j)
        return qi_http_error(c, 500, "server_error", "out of memory");
    qi_request_defaults(&j->r);
    j->r.seed = -1;
    j->total = 1;
    char *texts[48] = {0};
    qi_image imgs[MAX_REFS + 1];
    int nimg = 0, have_size = 0;
    float strength = NAN;
    const char *bad = NULL;
    for (int i = 0; i < np && !bad; i++) {
        part_t *p = &parts[i];
        if (p->is_file && (!strcmp(p->name, "image") || !strcmp(p->name, "image[]"))) {
            if (nimg < MAX_REFS + 1) {
                if (qi_image_load_mem((const unsigned char *)p->data, (long)p->len, &imgs[nimg]))
                    bad = "an image is not a PNG, JPEG or BMP (of at most 16384 px a side, 64 MP)";
                else
                    nimg++;
            }
            continue;
        }
        if (p->is_file && !strcmp(p->name, "mask")) {
            if (j->have_mask) { /* the last one counts */
                qi_image_free(&j->mask);
                j->have_mask = 0;
                j->r.mask = NULL;
            }
            if (qi_image_load_mem((const unsigned char *)p->data, (long)p->len, &j->mask))
                bad = "the mask is not a PNG, JPEG or BMP (of at most 16384 px a side, 64 MP)";
            else {
                j->have_mask = 1;
                j->r.mask = &j->mask;
            }
            continue;
        }
        texts[i] = strndup(p->data, p->len);
        const char *v = texts[i];
        if (!v) {
            bad = "out of memory";
            break;
        }
        if (!strcmp(p->name, "prompt")) j->r.prompt = v;
        else if (!strcmp(p->name, "negative_prompt")) j->r.negative = v;
        else if (!strcmp(p->name, "n")) j->total = j->r.batch = total_of(int_of(v), 1);
        else if (!strcmp(p->name, "size")) have_size = size_of(v, &j->r);
        else if (!strcmp(p->name, "steps")) j->r.steps = int_of(v);
        else if (!strcmp(p->name, "cfg_scale")) j->r.cfg = strtof(v, NULL);
        else if (!strcmp(p->name, "seed")) j->r.seed = seed_of(strtod(v, NULL));
        else if (!strcmp(p->name, "sampler_name")) j->r.sampler = sampler_of(v);
        else if (!strcmp(p->name, "scheduler")) j->r.scheduler = scheduler_of(v);
        else if (!strcmp(p->name, "strength") || !strcmp(p->name, "denoising_strength")) strength = strtof(v, NULL);
    }
    if (!bad && !nimg)
        bad = "an edit needs at least one image";
    if (!bad)
        bad = prompts_ok(&j->r);
    if (!bad)
        bad = total_ok(j);
    int k = 0;
    if (!bad && j->have_mask) {
        /* inpainting: the first image is the picture repainted where the mask is transparent,
         * the others are references; the size is the picture's unless one is asked for */
        j->init = imgs[k++];
        j->have_init = 1;
        j->r.init = &j->init;
        j->r.strength = isnan(strength) ? 1.0f : strength;
        mask_from_alpha(&j->mask);
        if (have_size) {
            j->r.width = align32(j->r.width);
            j->r.height = align32(j->r.height);
        } else {
            const double side = j->init.w > j->init.h ? j->init.w : j->init.h, s = side > 4096 ? 4096 / side : 1;
            j->r.width = align32(j->init.w * s);
            j->r.height = align32(j->init.h * s);
        }
    }
    if (!bad)
        while (k < nimg && j->r.nref < MAX_REFS)
            j->refs[j->r.nref++] = imgs[k++];
    for (; k < nimg; k++) /* not taken (or refused) */
        qi_image_free(&imgs[k]);
    j->r.refs = j->refs;
    qi_picture *pics = NULL;
    char err[512] = "";
    int r;
    if (bad)
        r = qi_http_error(c, 400, "invalid_request_error", bad);
    else {
        int rc = run_job(j, &pics, err, sizeof err);
        r = rc < 0 ? reply_failed(c, rc, err) : reply_openai(c, j, pics, rc);
    }
    pics_free(pics, j->total);
    for (int i = 0; i < np; i++)
        free(texts[i]);
    job_free(j);
    free(j);
    return r;
}

/* ------------------------------------------------------------ small endpoints */

static int handle_progress(qi_http_conn *c) {
    qi_str s = {0};
    pthread_mutex_lock(&st_lock);
    /* the preview: the newest step's denoised latent through the linear projection */
    if (st.latent && st.preview_seq != st.latent_seq) {
        uint8_t *rgb = malloc((size_t)st.lh * st.lw * 3);
        free(st.preview_png);
        st.preview_png = NULL;
        if (rgb) {
            qi_preview_rgb(st.latent, st.lh, st.lw, rgb);
            st.preview_png = stbi_write_png_to_mem(rgb, st.lw * 3, st.lw, st.lh, 3, &st.preview_len);
            free(rgb);
        }
        st.preview_seq = st.latent_seq;
    }
    const double tn = qi_now(), el = st.busy ? tn - st.t0 : 0;
    double per = 0, left = 0;
    int measured = 0;
    if (st.busy && es.on)
        est_now(tn, &per, &left, &measured);
    const double done = st.busy && el + left > 0 ? el / (el + left) : 0;
    static const char *const pass_name[] = {"preparing", "sampling", "hires sampling", "decoding"};
    sprintf_str(&s, "{\"progress\":%.4f,\"eta_relative\":%.1f,\"state\":{\"skipped\":false,\"interrupted\":%s,"
                    "\"job\":\"%s\",\"job_count\":%d,\"job_no\":%d,\"sampling_step\":%d,\"sampling_steps\":%d},"
                    "\"qi\":{\"phase\":\"%s\",\"step_seconds\":%.2f,\"measured\":%s,\"eta\":%.1f,\"elapsed\":%.1f,"
                    "\"image\":%d,\"images\":%d},"
                    "\"textinfo\":null,\"current_image\":",
                done, left, st.interrupt ? "true" : "false", st.busy ? "generating" : "",
                st.busy + st.waiting, st.image, st.busy ? st.step : 0, st.busy ? st.steps : 0,
                st.busy && es.on ? pass_name[es.pass] : "", per, measured ? "true" : "false", left, el,
                es.on ? es.image : st.image,
                st.busy ? st.images : 0);
    if (st.busy && st.preview_png) {
        qi_str_append(&s, "\"", 1);
        b64_append(&s, st.preview_png, (size_t)st.preview_len);
        qi_str_append(&s, "\"", 1);
    } else
        qi_str_append(&s, "null", 4);
    pthread_mutex_unlock(&st_lock);
    qi_str_append(&s, "}", 2);
    int r = qi_http_json(c, 200, s.p);
    qi_str_free(&s);
    return r;
}

static int handle_capabilities(qi_http_conn *c) {
    qi_str s = {0};
    sprintf_str(&s, "{\"engine\":\"qi\",\"model\":\"%s\",\"samplers\":[", model_name);
    for (int i = 0; qi_sample_methods[i]; i++)
        sprintf_str(&s, "%s\"%s\"", i ? "," : "", qi_sample_methods[i]);
    qi_str_append(&s, "],\"schedulers\":[\"default\"", 25);
    for (int i = 0; qi_schedulers[i]; i++)
        if (strcmp(qi_schedulers[i], "ays")) /* the reference refuses it for this model */
            sprintf_str(&s, ",\"%s\"", qi_schedulers[i]);
    sprintf_str(&s, "],\"rngs\":[\"cuda\",\"cpu\",\"std_default\"],"
                    "\"defaults\":{\"width\":1024,\"height\":1024,\"steps\":40,\"cfg_scale\":1,\"sampler\":\"euler\","
                    "\"scheduler\":\"default\",\"rng\":\"cuda\",\"source\":\"the maker's pipeline: 40 steps, "
                    "no guidance (cfg 1; a negative prompt needs cfg > 1), 1024x1024, an edit takes the last "
                    "reference's shape at 1 MP\"},"
                    "\"aspect_sizes\":{\"1:1\":[1024,1024],\"4:3\":[1184,896],\"3:4\":[896,1184],\"3:2\":[1248,832],"
                    "\"2:3\":[832,1248],\"16:9\":[1376,768],\"9:16\":[768,1376]},"
                    "\"native_sizes\":{\"1:1\":[2048,2048],\"4:3\":[2400,1792],\"3:4\":[1792,2400],\"3:2\":[2528,1696],"
                    "\"2:3\":[1696,2528],\"16:9\":[2752,1536],\"9:16\":[1536,2752]},"
                    "\"limits\":{\"size_multiple\":16,\"size_min\":64,\"size_max\":4096,\"steps_max\":1000,"
                    "\"batch_max\":64,\"max_ref_images\":%d,\"max_prefix_tokens\":%d,"
                    "\"prefix_note\":\"a reference costs about its pixels/256 tokens, in the prompt and again in the "
                    "negative when cfg > 1\"},"
                    "\"features\":{\"ref_images\":true,\"img2img\":true,\"mask\":true,\"hires\":true,\"eta\":true,"
                    "\"flow_shift\":true,\"rng\":true,\"system_prompt\":true,\"sampler_args\":true,\"sigmas\":true,"
                    "\"negative_prompt\":true,\"batch\":true,\"preview\":true},"
                    "\"hr_upscalers\":[\"Latent\",\"Latent (nearest)\",\"Latent (nearest-exact)\",\"Latent (antialiased)\","
                    "\"Latent (bicubic)\",\"Latent (bicubic antialiased)\",\"Lanczos\",\"Nearest\"]}",
                MAX_REFS, QI_MAX_PREFIX_TOKENS);
    int r = qi_http_json(c, 200, s.p);
    qi_str_free(&s);
    return r;
}

static int handle(qi_http_conn *c, const qi_http_req *req, void *ctx) {
    (void)ctx;
    const char *p = req->path;
    const int get = !strcmp(req->method, "GET"), post = !strcmp(req->method, "POST");
    if (get && !strcmp(p, "/"))
        return qi_http_json(c, 200, "{\"engine\":\"qi\",\"apis\":[\"/sdapi/v1\",\"/v1/images\",\"/qi/v1/capabilities\"]}");
    if (get && !strcmp(p, "/qi/v1/capabilities"))
        return handle_capabilities(c);
    if (post && !strcmp(p, "/sdapi/v1/txt2img"))
        return handle_webui(c, req, 0);
    if (post && !strcmp(p, "/sdapi/v1/img2img"))
        return handle_webui(c, req, 1);
    if (get && !strcmp(p, "/sdapi/v1/progress"))
        return handle_progress(c);
    if (post && (!strcmp(p, "/sdapi/v1/interrupt") || !strcmp(p, "/sdapi/v1/skip"))) {
        pthread_mutex_lock(&st_lock);
        if (st.busy)
            st.interrupt = 1;
        pthread_mutex_unlock(&st_lock);
        return qi_http_json(c, 200, "{}");
    }
    if (get && !strcmp(p, "/sdapi/v1/samplers")) {
        qi_str s = {0};
        qi_str_append(&s, "[", 1);
        for (int i = 0; qi_sample_methods[i]; i++) {
            const char *alias = NULL;
            for (size_t k = 0; k < sizeof sampler_names / sizeof *sampler_names; k++)
                if (!strcmp(sampler_names[k].qi, qi_sample_methods[i]))
                    alias = sampler_names[k].webui;
            sprintf_str(&s, "%s{\"name\":\"%s\",\"aliases\":[%s%s%s],\"options\":{}}", i ? "," : "", qi_sample_methods[i],
                        alias ? "\"" : "", alias ? alias : "", alias ? "\"" : "");
        }
        qi_str_append(&s, "]", 2);
        int r = qi_http_json(c, 200, s.p);
        qi_str_free(&s);
        return r;
    }
    if (get && !strcmp(p, "/sdapi/v1/schedulers")) {
        qi_str s = {0};
        qi_str_puts(&s, "[{\"name\":\"default\",\"label\":\"Automatic\"}");
        for (int i = 0; qi_schedulers[i]; i++)
            if (strcmp(qi_schedulers[i], "ays"))
                sprintf_str(&s, ",{\"name\":\"%s\",\"label\":\"%s\"}", qi_schedulers[i], qi_schedulers[i]);
        qi_str_append(&s, "]", 2);
        int r = qi_http_json(c, 200, s.p);
        qi_str_free(&s);
        return r;
    }
    if (get && !strcmp(p, "/sdapi/v1/sd-models")) {
        char b[512];
        snprintf(b, sizeof b, "[{\"title\":\"%s\",\"model_name\":\"qwen-image-2.1\",\"hash\":null,\"filename\":\"qwen_image_2.1_bf16.safetensors\"}]", model_name);
        return qi_http_json(c, 200, b);
    }
    if (get && !strcmp(p, "/sdapi/v1/options")) {
        char b[256];
        snprintf(b, sizeof b, "{\"sd_model_checkpoint\":\"%s\",\"samples_format\":\"png\"}", model_name);
        return qi_http_json(c, 200, b);
    }
    if (get && !strcmp(p, "/v1/models")) {
        char b[256];
        snprintf(b, sizeof b, "{\"object\":\"list\",\"data\":[{\"id\":\"qwen-image-2.1\",\"object\":\"model\",\"owned_by\":\"qi\"}]}");
        return qi_http_json(c, 200, b);
    }
    if (post && !strcmp(p, "/v1/images/generations"))
        return handle_openai_gen(c, req);
    if (post && !strcmp(p, "/v1/images/edits"))
        return handle_openai_edit(c, req);
    return qi_http_error(c, 404, "not_found", "no such endpoint");
}

/* ------------------------------------------------------------ main */

static volatile int listen_fd = -1;
/* whichever thread the signal lands on: shutting the listener down wakes the accept loop */
static void on_signal(int s) {
    (void)s;
    qi_http_stop = 1;
    if (listen_fd >= 0)
        shutdown(listen_fd, SHUT_RDWR);
}

int main(int argc, char **argv) {
    const char *models = qi_env_str("QI_MODELS", "/mnt/data/data/ai-models/stablediffusion-cpp/Qwen-Image-2.1");
    qi_http_opts o = {0};
    int ui = -1;
    qi_http_opts_default(&o);
    o.port = 7860;
    o.host = "127.0.0.1";
    o.max_body = 512u << 20; /* several base64 pictures */
    o.id = "qi-serve";
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--port") && v) o.port = atoi(argv[++i]);
        else if (!strcmp(a, "--host") && v) o.host = argv[++i];
        else if (!strcmp(a, "--models") && v) models = argv[++i];
        else if (!strcmp(a, "--ui") && v) {
            v = argv[++i];
            ui = !strcmp(v, "on") ? 1 : !strcmp(v, "off") ? 0 : -1;
        }
        else {
            fprintf(stderr, "usage: qi-serve [--host 127.0.0.1] [--port 7860] [--models DIR] [--ui auto|on|off]\n"
                            "  --host 0.0.0.0 (or *) listens on every interface\n");
            return 2;
        }
    }
    qi_pool_init(0);
    qi_pool_unpin(); /* the pool pinned this thread to its cpu 0: the server's threads are not the pool's */
    qi_b64_decode("", 0, NULL, 0); /* its table, built before handler threads decode at once */
    double t0 = qi_now();
    engine = qi_engine_open(models, 1);
    qi_log("model resident in %.0f s", qi_now() - t0);
    int lfd = qi_http_listen(&o);
    if (lfd < 0)
        qi_die("cannot listen on %s:%d", o.host, o.port);
    char where[128];
    qi_http_bound(lfd, where, sizeof where);
    qi_log("listening on http://%s  (WebUI /sdapi/v1, OpenAI /v1/images, /qi/v1/capabilities)", where);
    listen_fd = lfd;
    struct sigaction sa = {.sa_handler = on_signal}; /* no SA_RESTART */
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
    {
        char head[256], sub[256];
        snprintf(head, sizeof head, "%s \u00b7 %s \u00b7 %d threads", model_name,
                 qi_env_int("QI_EXACT", 0) ? "exact fp32" : "int8", qi_pool_size());
        snprintf(sub, sizeof sub, "http://%s   WebUI /sdapi/v1 \u00b7 OpenAI /v1/images \u00b7 /qi/v1/capabilities", where);
        qi_ui_start(ui, head, sub);
    }
    /* the phases go through the estimator (which hands them on to the panel) */
    __atomic_store_n(&qi_phase_hook, est_phase, __ATOMIC_RELEASE);
    qi_ui_set_eta(est_for_ui);
    qi_http_serve(lfd, handle, NULL, &o);
    qi_log("stopping: waiting up to 5 s for open requests");
    int live = 0;
    qi_http_drain(5, &live);
    qi_ui_stop();
    return 0;
}
