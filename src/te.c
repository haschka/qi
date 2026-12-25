/* te.c - the text encoder: Qwen3-VL-8B's language model, text only, from its Q8_0 GGUF.
 *
 * The DiT is conditioned on the last layer's hidden states (no final norm) of
 *
 *   [im_start]system\nComprehend and analyze the provided prompt.[im_end]\n
 *   [im_start]user\n<prompt>[im_end]\n[im_start]assistant\n
 *
 * from the first token after the system turn on. The markers are found by name in the
 * file's vocabulary; the prompt itself is encoded with special tokens disabled, so a
 * marker typed into a prompt stays text.
 *
 * For text, Qwen3-VL's interleaved M-RoPE has all three position components equal, which
 * is ordinary NEOX rotation (dims i and i + 64) with theta 5e6. */
#include "te.h"

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define D 4096
#define NL 36
#define NH 32
#define NKV 8
#define HD 128
#define FF 12288

typedef struct {
    const void *q, *k, *v, *o, *g, *u, *d;
    float an[D], fn[D], qn[HD], kn[HD];
} layer;

struct qi_te {
    qi_file *f;
    qi_tok *tok;
    const uint8_t *emb;
    layer L[NL];
    int im_start, im_end, vis_start, vis_end, img_pad;
    double theta;
    char *system;              /* NULL: the model's system turn; "": none; else this text */
};

/* the reference's system_message(): NULL keeps the default, "" drops the system turn */
void qi_te_set_system(qi_te *te, const char *text) {
    free(te->system);
    te->system = text ? strdup(text) : NULL;
}

static void f32_vec(qi_file *f, const char *name, float *out, long n) {
    const qi_tensor *t = qi_file_need(f, name);
    if (t->dtype != QI_F32 || (long)(t->bytes / 4) != n)
        qi_die("%s: expected %ld f32", name, n);
    memcpy(out, t->data, sizeof(float) * n);
}

static const void *q8(qi_file *f, const char *name, long N, long K) {
    const qi_tensor *t = qi_file_need(f, name);
    if (t->dtype != QI_Q8_0 || t->shape[0] != N || t->shape[1] != K)
        qi_die("%s: expected Q8_0 %ld x %ld", name, N, K);
    return t->data;
}

qi_te *qi_te_open(const char *path) {
    qi_te *te = calloc(1, sizeof *te);
    te->f = qi_gguf_open(path);
    double t0 = qi_now();
    qi_file_prefault(te->f);
    char err[256];
    te->tok = qi_tok_open(te->f, err, sizeof err);
    if (!te->tok)
        qi_die("tokenizer: %s", err);
    te->im_start = qi_tok_find(te->tok, "<|im_start|>");
    te->im_end = qi_tok_find(te->tok, "<|im_end|>");
    te->vis_start = qi_tok_find(te->tok, "<|vision_start|>");
    te->vis_end = qi_tok_find(te->tok, "<|vision_end|>");
    te->img_pad = qi_tok_find(te->tok, "<|image_pad|>");
    if (te->im_start < 0 || te->im_end < 0 || te->vis_start < 0 || te->vis_end < 0 || te->img_pad < 0)
        qi_die("text encoder: chat markers missing from the vocabulary");
    double th = 5e6;
    qi_gguf_float(te->f, "qwen3vl.rope.freq_base", &th);
    te->theta = th;
    te->emb = q8(te->f, "token_embd.weight", 151936, D);
    char nm[128];
    for (int l = 0; l < NL; l++) {
        layer *y = &te->L[l];
#define T(field, suf, n, k)                                 \
    snprintf(nm, sizeof nm, "blk.%d.%s.weight", l, suf);    \
    y->field = q8(te->f, nm, n, k);
        T(q, "attn_q", D, D)
        T(k, "attn_k", NKV * HD, D)
        T(v, "attn_v", NKV * HD, D)
        T(o, "attn_output", D, D)
        T(g, "ffn_gate", FF, D)
        T(u, "ffn_up", FF, D)
        T(d, "ffn_down", D, FF)
#undef T
        snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", l);
        f32_vec(te->f, nm, y->an, D);
        snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", l);
        f32_vec(te->f, nm, y->fn, D);
        snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", l);
        f32_vec(te->f, nm, y->qn, HD);
        snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", l);
        f32_vec(te->f, nm, y->kn, HD);
    }
    qi_log("te: text encoder ready in %.1f s", qi_now() - t0);
    return te;
}

/* ------------------------------------------------------------ tokens */

/* The template, with images: "user\n<image1>" [vision_start] n x [image_pad] [vision_end]
 * " <image2>" ... then the prompt. The text between two markers is one tokenizer segment, as the
 * reference tokenizes the whole string with its specials. pad_at[i] gets the index of image i's
 * first pad token. */
long qi_te_tokens_img(qi_te *te, const char *prompt, int nimg, const int *npad, int *ids, long cap, long *start,
                      long *pad_at) {
    long n = 0;
#define PUT(id)                     \
    do {                            \
        if (n < cap)                \
            ids[n] = (id);          \
        n++;                        \
    } while (0)
    char *seg = NULL;
    size_t segcap = 0;
#define TXT(str)                                                               \
    do {                                                                       \
        const char *s_ = (str);                                                \
        long m = qi_tok_encode_plain(te->tok, s_, NULL, 0);                    \
        int *pb = malloc(sizeof(int) * (m + 1));                               \
        qi_tok_encode_plain(te->tok, s_, pb, m + 1);                           \
        for (long i = 0; i < m; i++)                                           \
            PUT(pb[i]);                                                        \
        free(pb);                                                              \
    } while (0)
    const char *text = prompt && *prompt ? prompt : " ";
    {
        const char *sys = te->system ? te->system : "Comprehend and analyze the provided prompt.";
        if (*sys) {
            size_t need = strlen(sys) + 16;
            char *t = malloc(need);
            snprintf(t, need, "system\n%s", sys);
            PUT(te->im_start);
            TXT(t);
            PUT(te->im_end);
            TXT("\n");
            free(t);
        }
    }
    *start = n;
    PUT(te->im_start);
    if (nimg == 0) {
        size_t need = strlen(text) + 8;
        seg = malloc(need);
        snprintf(seg, need, "user\n%s", text);
        TXT(seg);
    } else {
        for (int i = 0; i < nimg; i++) {
            char m[64];
            snprintf(m, sizeof m, "%s<image%d>", i == 0 ? "user\n" : " ", i + 1);
            TXT(m);
            PUT(te->vis_start);
            if (pad_at)
                pad_at[i] = n;
            for (int j = 0; j < npad[i]; j++)
                PUT(te->img_pad);
            PUT(te->vis_end);
        }
        TXT(text);
    }
    (void)segcap;
    free(seg);
    PUT(te->im_end);
    TXT("\n");
    PUT(te->im_start);
    TXT("assistant\n");
#undef PUT
#undef TXT
    return n;
}

long qi_te_tokens(qi_te *te, const char *prompt, int *ids, long cap, long *start) {
    return qi_te_tokens_img(te, prompt, 0, NULL, ids, cap, start, NULL);
}

/* ------------------------------------------------------------ forward */

/* QI_TE_Q8ACT=1 rounds the activations of every product to Q8_0 (int8, a scale per 32), the
 * way ggml's CPU matmul does - only to show that a difference to the reference is that */
static void mm(const void *W, long N, long K, float *x, long T, float *y, long ldy) {
    static int q8act = -1;
    if (q8act < 0)
        q8act = qi_env_int("QI_TE_Q8ACT", 0);
    if (q8act) {
        for (long i = 0; i < T * K; i += 32) {
            float amax = 0;
            for (int j = 0; j < 32; j++)
                amax = fmaxf(amax, fabsf(x[i + j]));
            float d = amax / 127.f;
            uint16_t dh = _cvtss_sh(d, 0);
            d = qi_f16_to_f32(dh);
            float id = d ? 1.f / d : 0.f;
            for (int j = 0; j < 32; j++)
                x[i + j] = roundf(x[i + j] * id) * d;
        }
    }
    qi_gemm_q8_0(W, N, K, x, K, T, y, ldy);
}

typedef struct {
    float *q, *k, *v, *o;
    long T;
} att_ctx;

static void att_task(void *vctx, long h, int tid) {
    att_ctx *c = vctx;
    const long T = c->T;
    const int kvh = (int)h / (NH / NKV);
    const float scale = 1.f / sqrtf((float)HD);
    float *s = malloc(sizeof(float) * T);
    for (long i = 0; i < T; i++) {
        const float *q = c->q + i * D + h * HD;
        float mx = -INFINITY;
        for (long j = 0; j <= i; j++) {
            const float *k = c->k + j * NKV * HD + kvh * HD;
            float d = 0;
            for (int e = 0; e < HD; e++)
                d += q[e] * k[e];
            s[j] = d * scale;
            if (s[j] > mx)
                mx = s[j];
        }
        double sum = 0;
        for (long j = 0; j <= i; j++) {
            s[j] = expf(s[j] - mx);
            sum += s[j];
        }
        float *o = c->o + i * D + h * HD;
        memset(o, 0, sizeof(float) * HD);
        for (long j = 0; j <= i; j++) {
            const float *v = c->v + j * NKV * HD + kvh * HD;
            for (int e = 0; e < HD; e++)
                o[e] += s[j] * v[e];
        }
        float inv = (float)(1.0 / sum);
        for (int e = 0; e < HD; e++)
            o[e] *= inv;
    }
    free(s);
}

/* Qwen3-VL's interleaved M-RoPE (ggml IMROPE, sections 24/20/20): frequency pair s rotates by
 * the h position when s % 3 == 1 and s < 60, w when s % 3 == 2 and s < 60, t when s % 3 == 0,
 * and by the fourth component (always 0 here) otherwise; NEOX pairs (s, s + 64). */
static void head_norm_rope(float *x, int nh, const float *w, const int32_t *pos /* t,h,w */, double theta) {
    float c[HD / 2], sn[HD / 2];
    for (int i = 0; i < HD / 2; i++) {
        double freq = pow(theta, -2.0 * i / HD);
        int p = i % 3 == 1 && i < 60 ? pos[1] : i % 3 == 2 && i < 60 ? pos[2] : i % 3 == 0 ? pos[0] : 0;
        float a = (float)(p * freq);
        c[i] = cosf(a);
        sn[i] = sinf(a);
    }
    for (int h = 0; h < nh; h++) {
        float *v = x + h * HD;
        qi_rmsnorm(v, w, v, HD, 1e-6f);
        for (int i = 0; i < HD / 2; i++) {
            float x0 = v[i], x1 = v[i + HD / 2];
            v[i] = x0 * c[i] - x1 * sn[i];
            v[i + HD / 2] = x0 * sn[i] + x1 * c[i];
        }
    }
}

float *qi_te_encode(qi_te *te, const char *prompt, long *len) {
    return qi_te_encode_img(te, prompt, 0, NULL, len, NULL);
}

float *qi_te_encode_img(qi_te *te, const char *prompt, int nimg, const qi_te_image *img, long *len, int32_t **slots) {
    int npad[16];
    long pad_at[16];
    if (nimg > 16)
        qi_die("at most 16 reference images");
    for (int i = 0; i < nimg; i++)
        npad[i] = img[i].gh * img[i].gw;
    long start;
    long T = qi_te_tokens_img(te, prompt, nimg, npad, NULL, 0, &start, NULL);
    int *ids = malloc(sizeof(int) * T);
    qi_te_tokens_img(te, prompt, nimg, npad, ids, T, &start, pad_at);
    /* positions (t, h, w): text runs on; an image's tokens sit at (p, p + row, p + col) and the
     * text after it continues from p + max(rows, cols) */
    int32_t (*pos)[3] = malloc(sizeof(int32_t) * 3 * T);
    {
        long next = 0, t = 0;
        for (int i = 0; i <= nimg; i++) {
            long end = i < nimg ? pad_at[i] : T;
            for (; t < end; t++, next++)
                pos[t][0] = pos[t][1] = pos[t][2] = (int32_t)next;
            if (i == nimg)
                break;
            for (int j = 0; j < npad[i]; j++, t++) {
                pos[t][0] = (int32_t)next;
                pos[t][1] = (int32_t)(next + j / img[i].gw);
                pos[t][2] = (int32_t)(next + j % img[i].gw);
            }
            next += img[i].gh > img[i].gw ? img[i].gh : img[i].gw;
        }
    }
    double t0 = qi_now();
    float *x = qi_alloc(sizeof(float) * T * D), *h = qi_alloc(sizeof(float) * T * D);
    float *q = qi_alloc(sizeof(float) * T * D), *k = qi_alloc(sizeof(float) * T * NKV * HD);
    float *v = qi_alloc(sizeof(float) * T * NKV * HD), *o = qi_alloc(sizeof(float) * T * D);
    float *g = qi_alloc(sizeof(float) * T * FF), *u = qi_alloc(sizeof(float) * T * FF);
    const size_t erow = (size_t)D / 32 * 34;
    for (long t = 0; t < T; t++)
        qi_dequant_q8_0_row(te->emb + (size_t)ids[t] * erow, D, x + t * D);
    for (int i = 0; i < nimg; i++)
        memcpy(x + pad_at[i] * D, img[i].emb, sizeof(float) * npad[i] * D);
    for (int l = 0; l < NL; l++) {
        layer *y = &te->L[l];
        for (long t = 0; t < T; t++)
            qi_rmsnorm(x + t * D, y->an, h + t * D, D, 1e-6f);
        mm(y->q, D, D, h, T, q, D);
        mm(y->k, NKV * HD, D, h, T, k, NKV * HD);
        mm(y->v, NKV * HD, D, h, T, v, NKV * HD);
        for (long t = 0; t < T; t++) {
            head_norm_rope(q + t * D, NH, y->qn, pos[t], te->theta);
            head_norm_rope(k + t * NKV * HD, NKV, y->kn, pos[t], te->theta);
        }
        att_ctx ac = {q, k, v, o, T};
        qi_pool_for(NH, att_task, &ac);
        mm(y->o, D, D, o, T, h, D);
        for (long i = 0; i < T * D; i++)
            x[i] += h[i];
        for (long t = 0; t < T; t++)
            qi_rmsnorm(x + t * D, y->fn, h + t * D, D, 1e-6f);
        mm(y->g, FF, D, h, T, g, FF);
        mm(y->u, FF, D, h, T, u, FF);
        for (long i = 0; i < T * FF; i++)
            g[i] = qi_silu(g[i]) * u[i];
        mm(y->d, D, FF, g, T, h, D);
        for (long i = 0; i < T * D; i++)
            x[i] += h[i];
        if (l < 3) /* deepstack: the vision tower's intermediate features join after layers 0-2 */
            for (int i = 0; i < nimg; i++)
                if (img[i].deep) {
                    const float *ds = img[i].deep + (size_t)l * npad[i] * D;
                    float *xr = x + pad_at[i] * D;
                    for (long e = 0; e < (long)npad[i] * D; e++)
                        xr[e] += ds[e];
                }
    }
    long n = T - start;
    float *out = malloc(sizeof(float) * n * D);
    memcpy(out, x + start * D, sizeof(float) * n * D);
    qi_log("te: %ld tokens encoded in %.2f s (%ld conditioning)", T, qi_now() - t0, n);
    qi_free(x); qi_free(h); qi_free(q); qi_free(k); qi_free(v); qi_free(o); qi_free(g); qi_free(u);
    *len = n;
    if (slots) {
        *slots = calloc(n, sizeof(int32_t));
        for (int i = 0; i < nimg; i++)
            for (int j = 0; j < npad[i]; j++)
                (*slots)[pad_at[i] - start + j] = i + 1;
    }
    free(pos);
    free(ids);
    return out;
}
