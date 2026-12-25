#ifndef QI_SAMPLE_H
#define QI_SAMPLE_H
#include "qi.h"

void qi_randn(uint64_t seed, uint32_t offset, float *out, uint32_t n);
void qi_sigmas(int steps, long seq_len, float *sig);   /* the default (flux) schedule, steps + 1 values */

/* The reference's three RNGs (sd-cli --rng / --sampler-rng): "cuda" = Philox, torch's CUDA randn
 * (one counter offset per randn call), "cpu" = MT19937, torch's CPU randn, "std_default" =
 * libstdc++'s default_random_engine with normal_distribution<float>. */
enum { QI_RNG_STD_DEFAULT = 0, QI_RNG_CUDA = 1, QI_RNG_CPU = 2 };
typedef struct {
    int type;
    uint64_t seed;
    uint32_t offset;                       /* cuda */
    uint32_t mt[624];                      /* cpu */
    int mt_left, mt_next, has_gauss;
    double gauss;
    uint64_t lcg;                          /* std_default */
} qi_rng;
int qi_rng_type(const char *name);         /* -1 if unknown */
void qi_rng_seed(qi_rng *r, int type, uint64_t seed);
void qi_rng_randn(qi_rng *r, float *out, uint32_t n);

/* Sigma schedules by the reference's names (sd-cli --scheduler; "normal" = "discrete"), for this
 * model (a flow model, t_to_sigma = shift*t/(1+(shift-1)*t) with t = (step+1)/1000). flow_shift <= 0
 * or not finite means the model's default, 3. seq_len is the image's token count (H/16 * W/16).
 * extra_args is sd-cli's --extra-sample-args ("k=v,k=v"). Returns a malloc'd array of *count
 * sigmas (normally steps + 1, ending in 0), or NULL with a message. */
float *qi_schedule(const char *scheduler, int steps, long seq_len, float flow_shift, const char *extra_args,
                   int *count);
const char *qi_default_scheduler(const char *method);  /* the reference's choice when none is given */

/* The denoiser: denoised = x - sigma * v for the guided velocity v; denoised_uncond (only when
 * non-NULL, i.e. for the CFG++ samplers) the unguided one. */
typedef void (*qi_denoise_fn)(void *ctx, const float *x, float sigma, float *denoised, float *denoised_uncond);

/* sample_k_diffusion of the reference, flow paths: x (n values, already noised to sigmas[0]) is
 * integrated in place along sigmas[0..nsig-1]. The noise of the stochastic samplers is drawn from
 * rng (the reference shares it with the initial noise). eta NaN = the method's default. Returns 0,
 * or -1 with a message (unknown method, invalid schedule). */
int qi_sample(const char *method, qi_denoise_fn fn, void *ctx, float *x, long n, const float *sigmas, int nsig,
              qi_rng *rng, float eta, const char *extra_args);
int qi_sample_known(const char *method);
int qi_sample_needs_uncond(const char *method);   /* euler_cfg_pp, euler_a_cfg_pp */
float qi_sample_default_eta(const char *method);
extern const char *const qi_sample_methods[];     /* NULL-terminated */
extern const char *const qi_schedulers[];
#endif
