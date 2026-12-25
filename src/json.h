/* JSON for request bodies, and base64 for data URLs. Internal to qe.

   Written by hand because the alternative is a dependency, and the parsing
   surface an OpenAI request actually exercises is small: objects, arrays,
   strings with escapes, numbers, booleans, null. What is not small is getting
   the string cases right, because the two biggest inputs a request can carry
   are a multi-megabyte base64 image and user text with quotes, newlines, and
   non-ASCII in it. bench_json covers those.

   Depth is bounded so a hostile body cannot recurse the parser off the stack,
   and the parser never reads past the length it was handed. */
#ifndef QI_JSON_H
#define QI_JSON_H

#include <stddef.h>

typedef enum {
    QI_JSON_NULL,
    QI_JSON_BOOL,
    QI_JSON_NUM,
    QI_JSON_STR,
    QI_JSON_ARR,
    QI_JSON_OBJ
} qi_json_kind;

typedef struct qi_json {
    qi_json_kind kind;
    char *key; /* set when this value is a member of an object */
    double num;
    int boolean;
    char *str; /* unescaped, NUL-terminated; str_len excludes the NUL. For a number,
                * the literal as it was written. */
    size_t str_len;
    struct qi_json *child, *next;
    size_t n_child;
} qi_json;

/* err is filled with a one-line reason on failure; both may be NULL. */
qi_json *qi_json_parse(const char *s, size_t n, char *err, size_t errn);
void qi_json_free(qi_json *v);

/* Object accessors. NULL / dflt when absent or the wrong type. */
const qi_json *qi_json_at(const qi_json *obj, const char *key);
const char *qi_json_str_at(const qi_json *obj, const char *key, const char *dflt);
double qi_json_num_at(const qi_json *obj, const char *key, double dflt);
int qi_json_bool_at(const qi_json *obj, const char *key, int dflt);
/* An array's element count, or 0 if it is not an array. */
size_t qi_json_len(const qi_json *arr);

/* Compact re-serialisation, key order and all: this is how the tool schema
 * block gets built, and the model's template compacts each tool object to one
 * line, so anything that reorders or prettifies changes the prompt. snprintf
 * semantics - returns the length written excluding the NUL, or the length that
 * would be needed when cap is too small (call with cap 0 to size), -1 on
 * allocation failure. Numbers print with the fewest digits that read back as
 * the same double, so a schema bound survives the round trip. */
long qi_json_write(const qi_json *v, char *out, size_t cap);

/* Standard alphabet with '=' padding. Tolerates the whitespace and the URL
 * alphabet, because clients that send image data are not consistent about it.
 * Returns bytes written, or -1 if the input is not valid base64. */
long qi_b64_decode(const char *in, size_t n, unsigned char *out, size_t outcap);

#endif /* QI_JSON_H */
