#ifndef QI_TE_H
#define QI_TE_H
#include "qi.h"
#include "tok.h"

typedef struct qi_te qi_te;
qi_te *qi_te_open(const char *gguf_path);
void qi_te_set_system(qi_te *te, const char *text);   /* NULL: model default; "": no system turn */
/* the template's ids; *start is the first conditioning token */
long qi_te_tokens(qi_te *te, const char *prompt, int *ids, long cap, long *start);
/* hidden states [len][4096] of the conditioning tokens (malloc'd) */
float *qi_te_encode(qi_te *te, const char *prompt, long *len);

/* a reference image as the vision tower gave it */
typedef struct {
    const float *emb;          /* [gh*gw][4096] */
    const float *deep;         /* [3][gh*gw][4096] or NULL */
    int gh, gw;                /* the 32-px grid */
} qi_te_image;
long qi_te_tokens_img(qi_te *te, const char *prompt, int nimg, const int *npad, int *ids, long cap, long *start,
                      long *pad_at);
/* with images: *slots (malloc'd, len entries) marks each conditioning token 0 (text) or i+1 (image i) */
float *qi_te_encode_img(qi_te *te, const char *prompt, int nimg, const qi_te_image *img, long *len, int32_t **slots);
#endif
