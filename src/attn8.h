#ifndef QI_ATTN8_H
#define QI_ATTN8_H
#include "qi.h"

/* o[i] = softmax(q[i] . K^T / sqrt(128)) V over the keys [k0 (n0 rows) ; k1 (n1 rows)], for H
 * heads of 128 at row stride D; no mask. The prefix rows listed in img0 (ascending; reference
 * images' latents) are swept in int8 with k1; the other prefix rows (text) are exact. */
void qi_attn8(int H, long D, const float *q, long nq, const float *k0, const float *v0, long n0,
              const int32_t *img0, long nimg0, const float *k1, const float *v1, long n1, float *o);
extern double qi_attn8_prep_s, qi_attn8_sweep_s; /* accumulated seconds */
#endif
