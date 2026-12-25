#ifndef QI_DIT_H
#define QI_DIT_H
#include "qi.h"

#define QI_DIT_L 32
#define QI_DIT_D 4096

typedef struct {
    const uint16_t *bf;        /* the file's bf16 rows */
    long N, K;
    qi_w8 w8;
    qi_wf wf;
    int has8, hasf;
} qi_lin;

void qi_lin_fwd(const qi_lin *l, const float *x, long ldx, long T, float *y, long ldy, qi_a8 *scratch);

typedef struct {
    qi_lin q, k, v, o, gu, down;
    float nq[128], nk[128];
} qi_dit_block;

typedef struct {
    qi_file *f;
    int int8;
    qi_lin img_in, txt_in1, txt_in2, t1, t2, mod, norm_out, proj_out;
    float *txt_norm;
    qi_dit_block blk[QI_DIT_L];
    double last_gemm, last_attn, last_total;
} qi_dit;

/* a prompt's keys and values in every layer */
typedef struct {
    long L;
    long pos_next;             /* the target image's first rope position */
    float *k, *v;              /* [layer][L][4096] */
    int32_t *img;              /* the rows that are reference-image latents, ascending */
    long nimg;
} qi_prefix;

qi_dit *qi_dit_open(const char *path, int int8);
void qi_dit_prefix(qi_dit *m, qi_prefix *p, const float *ctx, long L);
/* with reference images: slots from qi_te_encode_img, ref[i] the DiT-space latent [64][rh][rw] */
void qi_dit_prefix_img(qi_dit *m, qi_prefix *p, const float *ctx, long L, const int32_t *slots, int nref,
                       const float *const *ref, const int *rh, const int *rw);
void qi_prefix_free(qi_prefix *p);
void qi_dit_forward(qi_dit *m, int nb, const float *const *lat, const qi_prefix *const *pre, int H, int W, float t,
                    float *const *out);
#endif
