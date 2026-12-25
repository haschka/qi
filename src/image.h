#ifndef QI_IMAGE_H
#define QI_IMAGE_H
#include "qi.h"

typedef struct {
    int w, h;
    float *rgba;               /* [4][h][w] in [0, 1] */
} qi_image;

int qi_image_load(const char *path, qi_image *im);                       /* PNG, JPEG, BMP */
int qi_image_load_mem(const unsigned char *buf, long len, qi_image *im);
void qi_image_free(qi_image *im);
/* the size the reference fits a reference image to for a target_w x target_h generation */
void qi_ref_size(int iw, int ih, int target_w, int target_h, int *ow, int *oh);
void qi_image_resize(const qi_image *in, int ow, int oh, qi_image *out);  /* bilinear, as the reference */
void qi_image_vae_input(const qi_image *im, float *rgba);   /* [4][h][w] in [-1, 1] */
void qi_image_vision_input(const qi_image *im, float *rgb); /* [3][h][w] over white, in [-1, 1] */
#endif
