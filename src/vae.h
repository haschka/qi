#ifndef QI_VAE_H
#define QI_VAE_H
#include "qi.h"

typedef struct qi_vae qi_vae;
qi_vae *qi_vae_open(const char *path);
/* lat: the DiT's latent [64][h][w]; rgba: [4][16h][16w] in [-1, 1] */
void qi_vae_decode(qi_vae *v, const float *lat, int h, int w, float *rgba);
/* rgba: [4][H][W] in [-1, 1] (alpha 1 for an opaque image), H and W multiples of 32;
 * lat: the DiT's latent [64][H/16][W/16] (the posterior mean, (mu - mean) / std).
 * The encoder's weights are loaded on the first call. */
void qi_vae_encode(qi_vae *v, const float *rgba, int H, int W, float *lat);
#endif
