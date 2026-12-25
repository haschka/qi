#ifndef QI_PREVIEW_H
#define QI_PREVIEW_H
#include "qi.h"
/* the latent's preview: h x w RGB bytes (one pixel per latent token) */
void qi_preview_rgb(const float *lat, int h, int w, uint8_t *rgb);
#endif
