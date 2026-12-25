#ifndef QI_ENGINE_H
#define QI_ENGINE_H
#include "qi.h"
#include "image.h"

/* limits a request is checked against before anything is computed */
#define QI_MAX_REFS 10                 /* reference pictures: the maker supports up to 10 */
#define QI_MAX_TEXT_TOKENS 8192        /* a prompt's text tokens (the text encoder is quadratic in them) */
#define QI_MAX_PREFIX_TOKENS 32768     /* DiT conditioning tokens over both prompts: 1 MiB each, 32 GiB */

/* the whole model, resident: text encoder, vision tower, transformer, VAE */
typedef struct qi_engine qi_engine;

typedef struct {
    const char *prompt, *negative;
    const char *system_prompt;         /* NULL: the model's; "": none */
    int width, height;                 /* multiples of 16 */
    int steps, batch;
    float cfg;
    int64_t seed;                      /* < 0: random */
    const char *sampler, *scheduler;   /* NULL: euler, the sampler's default scheduler */
    const char *sampler_args;          /* "k=v,k=v" (sd-cli's --extra-sample-args) */
    const char *sigmas;                /* explicit "s0,s1,...", overrides the scheduler */
    const char *rng, *sampler_rng;     /* NULL: cuda, the same */
    float eta;                         /* NaN: the sampler's default */
    float flow_shift;                  /* <= 0 or NaN: the model's (3) */
    int nref;                          /* edit: reference pictures (RGBA [0,1]) */
    const qi_image *refs;
    const qi_image *init;              /* img2img: start from this picture (center-cropped to the
                                          target's aspect, nearest-resized; width/height multiples of 32) */
    float strength;                    /* img2img: 0 keeps it, 1 ignores it (0.75) */
    const qi_image *mask;              /* inpainting (needs init): white (luma >= 128) repainted, the
                                          rest kept; with mask_invert black is repainted */
    int mask_invert;
    int hires;                         /* hires fix: a second pass at hr_scale (or hr_width x hr_height) */
    float hr_scale, hr_strength;       /* 2, 0.7 (sd-cli's --hires-scale, --hires-denoising-strength) */
    int hr_steps;                      /* 0: steps */
    int hr_width, hr_height;           /* 0: from hr_scale (one given: square) */
    const char *hr_upscaler;           /* NULL: "latent"; latent_nearest, latent_nearest_exact,
                                          latent_antialiased, latent_bicubic, latent_bicubic_antialiased,
                                          lanczos, nearest (or sd-cli's names, "Latent (nearest)", ...) */
} qi_request;

void qi_request_defaults(qi_request *r);
/* the size a request paints at: its width/height, or (0) the last reference's shape at 1 MP, or 1024 x 1024 */
void qi_request_size(const qi_request *r, int *w, int *h);

typedef struct {
    int w, h;
    uint8_t *rgba;                     /* w*h*4 */
    int64_t seed;
} qi_picture;

/* per step: step (1-based) of steps, counted over both passes of a hires fix (first pass steps,
 * then the second's; h and w change with the pass); latent is the step's denoised prediction [64][h][w] (may
 * be NULL); return nonzero to stop. Called from the generating thread. */
typedef int (*qi_progress_fn)(void *user, int image, int step, int steps, const float *latent, int h, int w);

qi_engine *qi_engine_open(const char *models_dir, int load_vision);
/* fills out[0..batch-1]; returns 0, 1 if stopped by the callback, -1 with err on failure */
int qi_generate(qi_engine *e, const qi_request *r, qi_progress_fn cb, void *user, qi_picture *out, char *err,
                size_t errn);
void qi_picture_free(qi_picture *p);
const char *qi_engine_model_name(const qi_engine *e);
#endif
