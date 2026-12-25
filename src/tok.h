#ifndef QI_TOK_H
#define QI_TOK_H
#include "qi.h"

typedef struct qi_tok qi_tok;
typedef qi_file qi_model_file;
qi_tok *qi_tok_open(qi_file *m, char *err, size_t errn);
void qi_tok_close(qi_tok *t);
long qi_tok_n_vocab(const qi_tok *t);
long qi_tok_encode(const qi_tok *t, const char *text, int *ids, long max_ids);
long qi_tok_encode_plain(qi_tok *t, const char *text, int *ids, long max_ids);
int qi_tok_find(const qi_tok *t, const char *s);
long qi_tok_decode(const qi_tok *t, const int *ids, long n, char *out, size_t cap);
void qi_tok_describe(const qi_tok *t, char *buf, size_t n);
#endif
