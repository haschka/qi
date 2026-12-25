#ifndef QI_VISION_H
#define QI_VISION_H
#include "qi.h"

typedef struct qi_vision qi_vision;
qi_vision *qi_vision_open(const char *mmproj_gguf);
/* rgb [3][H][W] in [-1,1], H and W multiples of 32. emb gets n4 = H*W/1024 rows of 4096 (the
 * placeholder embeddings, in merge order = row-major over the 32-px grid); deep (may be NULL)
 * gets the three deepstack feature sets [3][n4][4096]. Returns n4. */
int qi_vision_encode(qi_vision *v, const float *rgb, int H, int W, float *emb, float *deep);
#endif
