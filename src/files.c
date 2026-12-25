/* files.c - safetensors and GGUF readers (mmap), and the reference dump format */
#define _GNU_SOURCE
#include "qi.h"

#include <ctype.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    char *key;
    int type;              /* gguf value type */
    long long i;
    double f;
    char *s;
    size_t n;              /* array length */
    int atype;
    char **as;             /* string array */
    long long *ai;         /* int array */
} kv;

struct qi_file {
    void *map;
    size_t size;
    long n;
    qi_tensor *t;
    long nkv;
    kv *kvs;
};

static qi_file *map_file(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0)
        qi_die("cannot open %s", path);
    struct stat st;
    fstat(fd, &st);
    void *m = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED)
        qi_die("cannot map %s", path);
    qi_file *f = calloc(1, sizeof *f);
    f->map = m;
    f->size = st.st_size;
    return f;
}

/* ------------------------------------------------------------ safetensors */

/* The header is a JSON object of "name": {"dtype": "...", "shape": [...], "data_offsets": [a, b]}
 * plus "__metadata__". A small dedicated scanner is enough for that grammar. */
static const char *skip_ws(const char *p) {
    while (*p && isspace((unsigned char)*p))
        p++;
    return p;
}

static const char *parse_str(const char *p, char *out, size_t cap) {
    if (*p != '"')
        qi_die("safetensors: expected string");
    p++;
    size_t n = 0;
    while (*p && *p != '"') {
        if (*p == '\\')
            p++;
        if (n + 1 < cap)
            out[n++] = *p;
        p++;
    }
    out[n] = 0;
    return p + 1;
}

static const char *skip_value(const char *p) {
    p = skip_ws(p);
    if (*p == '"') {
        char tmp[4096];
        return parse_str(p, tmp, sizeof tmp);
    }
    if (*p == '{' || *p == '[') {
        int depth = 0;
        int instr = 0;
        for (; *p; p++) {
            if (instr) {
                if (*p == '\\')
                    p++;
                else if (*p == '"')
                    instr = 0;
                continue;
            }
            if (*p == '"')
                instr = 1;
            else if (*p == '{' || *p == '[')
                depth++;
            else if (*p == '}' || *p == ']') {
                if (--depth == 0)
                    return p + 1;
            }
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']')
        p++;
    return p;
}

qi_file *qi_st_open(const char *path) {
    qi_file *f = map_file(path);
    uint64_t hlen;
    memcpy(&hlen, f->map, 8);
    char *hdr = malloc(hlen + 1);
    memcpy(hdr, (char *)f->map + 8, hlen);
    hdr[hlen] = 0;
    const uint8_t *base = (const uint8_t *)f->map + 8 + hlen;
    long cap = 1024;
    f->t = calloc(cap, sizeof(qi_tensor));
    const char *p = skip_ws(hdr);
    if (*p != '{')
        qi_die("%s: not a safetensors header", path);
    p++;
    for (;;) {
        p = skip_ws(p);
        if (*p == '}')
            break;
        if (*p == ',') {
            p++;
            continue;
        }
        char name[1024];
        p = parse_str(p, name, sizeof name);
        p = skip_ws(p);
        if (*p != ':')
            qi_die("safetensors: expected ':'");
        p = skip_ws(p + 1);
        if (!strcmp(name, "__metadata__")) {
            p = skip_value(p);
            continue;
        }
        if (*p != '{')
            qi_die("safetensors: expected object for %s", name);
        p++;
        qi_tensor t = {0};
        t.name = strdup(name);
        uint64_t off0 = 0, off1 = 0;
        for (;;) {
            p = skip_ws(p);
            if (*p == '}') {
                p++;
                break;
            }
            if (*p == ',') {
                p++;
                continue;
            }
            char key[64];
            p = parse_str(p, key, sizeof key);
            p = skip_ws(p);
            p = skip_ws(p + 1); /* ':' */
            if (!strcmp(key, "dtype")) {
                char dt[32];
                p = parse_str(p, dt, sizeof dt);
                t.dtype = !strcmp(dt, "BF16") ? QI_BF16 : !strcmp(dt, "F16") ? QI_F16 : !strcmp(dt, "F32") ? QI_F32 : -1;
                if (t.dtype < 0)
                    qi_die("%s: unsupported dtype %s", name, dt);
            } else if (!strcmp(key, "shape")) {
                p = skip_ws(p) + 1;
                for (;;) {
                    p = skip_ws(p);
                    if (*p == ']') {
                        p++;
                        break;
                    }
                    if (*p == ',') {
                        p++;
                        continue;
                    }
                    char *e;
                    long long v = strtoll(p, &e, 10);
                    if (t.ndim < 4)
                        t.shape[t.ndim] = v;
                    else
                        t.shape[3] *= v; /* fold a trailing 5th dim (conv kernels) */
                    t.ndim += t.ndim < 4;
                    p = e;
                }
            } else if (!strcmp(key, "data_offsets")) {
                p = skip_ws(p) + 1;
                char *e;
                off0 = strtoull(skip_ws(p), &e, 10);
                p = skip_ws(e);
                if (*p == ',')
                    p++;
                off1 = strtoull(skip_ws(p), &e, 10);
                p = skip_ws(e);
                if (*p == ']')
                    p++;
            } else {
                p = skip_value(p);
            }
        }
        t.data = base + off0;
        t.bytes = off1 - off0;
        if (f->n == cap) {
            cap *= 2;
            f->t = realloc(f->t, cap * sizeof(qi_tensor));
        }
        f->t[f->n++] = t;
    }
    free(hdr);
    return f;
}

/* safetensors keeps 5-d conv kernels [O, I, T, H, W]; the scanner above folds the last
 * dimension into the fourth so [O, I, T, H*W] - callers that need the true shape read
 * bytes / element size. */

/* ------------------------------------------------------------ GGUF */

enum { G_U8, G_I8, G_U16, G_I16, G_U32, G_I32, G_F32, G_BOOL, G_STR, G_ARR, G_U64, G_I64, G_F64 };

typedef struct {
    const uint8_t *p, *end;
} rd;

static uint64_t rd_u64(rd *r) { uint64_t v; memcpy(&v, r->p, 8); r->p += 8; return v; }
static uint32_t rd_u32(rd *r) { uint32_t v; memcpy(&v, r->p, 4); r->p += 4; return v; }
static char *rd_str(rd *r) {
    uint64_t n = rd_u64(r);
    char *s = malloc(n + 1);
    memcpy(s, r->p, n);
    s[n] = 0;
    r->p += n;
    return s;
}

static size_t scalar_size(int t) {
    switch (t) {
    case G_U8: case G_I8: case G_BOOL: return 1;
    case G_U16: case G_I16: return 2;
    case G_U32: case G_I32: case G_F32: return 4;
    default: return 8;
    }
}

static long long rd_int(rd *r, int t) {
    long long v = 0;
    switch (t) {
    case G_U8: v = *r->p; break;
    case G_I8: v = *(int8_t *)r->p; break;
    case G_BOOL: v = *r->p; break;
    case G_U16: { uint16_t x; memcpy(&x, r->p, 2); v = x; } break;
    case G_I16: { int16_t x; memcpy(&x, r->p, 2); v = x; } break;
    case G_U32: { uint32_t x; memcpy(&x, r->p, 4); v = x; } break;
    case G_I32: { int32_t x; memcpy(&x, r->p, 4); v = x; } break;
    case G_U64: case G_I64: { int64_t x; memcpy(&x, r->p, 8); v = x; } break;
    case G_F32: { float x; memcpy(&x, r->p, 4); v = (long long)x; } break;
    case G_F64: { double x; memcpy(&x, r->p, 8); v = (long long)x; } break;
    }
    r->p += scalar_size(t);
    return v;
}

static double rd_real(rd *r, int t) {
    if (t == G_F32) { float x; memcpy(&x, r->p, 4); r->p += 4; return x; }
    if (t == G_F64) { double x; memcpy(&x, r->p, 8); r->p += 8; return x; }
    return (double)rd_int(r, t);
}

static size_t ggml_row_bytes(int type, int64_t ne0) {
    switch (type) {
    case 0: return 4 * ne0;            /* F32 */
    case 1: return 2 * ne0;            /* F16 */
    case 30: return 2 * ne0;           /* BF16 */
    case 8: return ne0 / 32 * 34;      /* Q8_0 */
    default: qi_die("gguf: tensor type %d not supported", type);
    }
}

qi_file *qi_gguf_open(const char *path) {
    qi_file *f = map_file(path);
    rd r = {f->map, (const uint8_t *)f->map + f->size};
    if (memcmp(r.p, "GGUF", 4))
        qi_die("%s: not GGUF", path);
    r.p += 4;
    uint32_t ver = rd_u32(&r);
    if (ver < 2)
        qi_die("%s: GGUF v%u unsupported", path, ver);
    uint64_t nt = rd_u64(&r), nkv = rd_u64(&r);
    f->nkv = (long)nkv;
    f->kvs = calloc(nkv, sizeof(kv));
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
        kv *k = &f->kvs[i];
        k->key = rd_str(&r);
        k->type = (int)rd_u32(&r);
        if (k->type == G_STR) {
            k->s = rd_str(&r);
        } else if (k->type == G_ARR) {
            k->atype = (int)rd_u32(&r);
            k->n = rd_u64(&r);
            if (k->atype == G_STR) {
                k->as = malloc(sizeof(char *) * k->n);
                for (size_t j = 0; j < k->n; j++)
                    k->as[j] = rd_str(&r);
            } else {
                k->ai = malloc(sizeof(long long) * (k->n ? k->n : 1));
                for (size_t j = 0; j < k->n; j++)
                    k->ai[j] = k->atype == G_F32 || k->atype == G_F64 ? (long long)rd_real(&r, k->atype) : rd_int(&r, k->atype);
            }
        } else if (k->type == G_F32 || k->type == G_F64) {
            k->f = rd_real(&r, k->type);
            k->i = (long long)k->f;
        } else {
            k->i = rd_int(&r, k->type);
            k->f = (double)k->i;
        }
        if (!strcmp(k->key, "general.alignment"))
            align = (uint64_t)k->i;
    }
    f->n = (long)nt;
    f->t = calloc(nt, sizeof(qi_tensor));
    uint64_t *offs = malloc(sizeof(uint64_t) * nt);
    int *types = malloc(sizeof(int) * nt);
    for (uint64_t i = 0; i < nt; i++) {
        qi_tensor *t = &f->t[i];
        t->name = rd_str(&r);
        uint32_t nd = rd_u32(&r);
        int64_t ne[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < nd; d++)
            ne[d] = (int64_t)rd_u64(&r);
        t->ndim = (int)nd;
        for (uint32_t d = 0; d < nd; d++)
            t->shape[d] = ne[nd - 1 - d]; /* outermost first */
        types[i] = (int)rd_u32(&r);
        offs[i] = rd_u64(&r);
        t->dtype = types[i] == 0 ? QI_F32 : types[i] == 1 ? QI_F16 : types[i] == 30 ? QI_BF16 : types[i] == 8 ? QI_Q8_0 : -types[i];
        size_t rows = 1;
        for (uint32_t d = 1; d < nd; d++)
            rows *= ne[d];
        t->bytes = ggml_row_bytes(types[i], ne[0]) * rows;
    }
    size_t data0 = ((size_t)(r.p - (const uint8_t *)f->map) + align - 1) / align * align;
    for (uint64_t i = 0; i < nt; i++)
        f->t[i].data = (const uint8_t *)f->map + data0 + offs[i];
    free(offs);
    free(types);
    return f;
}

static kv *find_kv(qi_file *f, const char *key) {
    for (long i = 0; i < f->nkv; i++)
        if (!strcmp(f->kvs[i].key, key))
            return &f->kvs[i];
    return NULL;
}

int qi_gguf_int(qi_file *f, const char *key, long long *out) {
    kv *k = find_kv(f, key);
    if (!k || k->type == G_STR || k->type == G_ARR)
        return -1;
    *out = k->i;
    return 0;
}
int qi_gguf_float(qi_file *f, const char *key, double *out) {
    kv *k = find_kv(f, key);
    if (!k || k->type == G_STR || k->type == G_ARR)
        return -1;
    *out = k->f;
    return 0;
}
int qi_gguf_str(qi_file *f, const char *key, const char **out) {
    kv *k = find_kv(f, key);
    if (!k || k->type != G_STR)
        return -1;
    *out = k->s;
    return 0;
}
int qi_gguf_arr_str(qi_file *f, const char *key, const char *const **out, size_t *n) {
    kv *k = find_kv(f, key);
    if (!k || k->type != G_ARR || k->atype != G_STR)
        return -1;
    *out = (const char *const *)k->as;
    *n = k->n;
    return 0;
}
int qi_gguf_arr_int(qi_file *f, const char *key, const long long **out, size_t *n) {
    kv *k = find_kv(f, key);
    if (!k || k->type != G_ARR || k->atype == G_STR)
        return -1;
    *out = k->ai;
    *n = k->n;
    return 0;
}

/* ------------------------------------------------------------ common */

void qi_file_close(qi_file *f) {
    if (!f)
        return;
    munmap(f->map, f->size);
    free(f->t);
    free(f);
}

const qi_tensor *qi_file_get(qi_file *f, const char *name) {
    for (long i = 0; i < f->n; i++)
        if (!strcmp(f->t[i].name, name))
            return &f->t[i];
    return NULL;
}

const qi_tensor *qi_file_need(qi_file *f, const char *name) {
    const qi_tensor *t = qi_file_get(f, name);
    if (!t)
        qi_die("tensor %s missing", name);
    return t;
}

long qi_file_count(qi_file *f) { return f->n; }
const qi_tensor *qi_file_at(qi_file *f, long i) { return &f->t[i]; }

typedef struct {
    const uint8_t *p;
    size_t n;
    volatile uint64_t sink;
} touch_ctx;

static void touch_task(void *vctx, long i, int tid) {
    touch_ctx *c = vctx;
    size_t a = (size_t)i << 24, b = a + (1 << 24);
    if (b > c->n)
        b = c->n;
    uint64_t s = 0;
    for (size_t o = a; o < b; o += 4096)
        s += c->p[o];
    c->sink += s;
}

void qi_file_prefault(qi_file *f) {
    madvise(f->map, f->size, MADV_WILLNEED);
    touch_ctx c = {f->map, f->size, 0};
    qi_pool_for((long)((f->size + (1 << 24) - 1) >> 24), touch_task, &c);
}

/* ------------------------------------------------------------ dumps */

int qi_dump_read(const char *path, qi_dump *d) {
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return -1;
    char magic[4];
    int32_t kind, nd;
    if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "SDD1", 4) || fread(&kind, 4, 1, fp) != 1 ||
        fread(&nd, 4, 1, fp) != 1 || nd > 8) {
        fclose(fp);
        return -1;
    }
    d->kind = kind;
    d->ndim = nd;
    d->n = 1;
    for (int i = 0; i < nd; i++) {
        if (fread(&d->ne[i], 8, 1, fp) != 1) {
            fclose(fp);
            return -1;
        }
        d->n *= d->ne[i];
    }
    d->data = malloc(4 * (size_t)d->n);
    size_t got = fread(d->data, 4, d->n, fp);
    fclose(fp);
    if ((long)got != d->n)
        d->n = (long)got;
    return 0;
}

void qi_dump_write(const char *path, const float *x, long n, int ndim, const int64_t *ne) {
    FILE *fp = fopen(path, "wb");
    if (!fp)
        return;
    int32_t kind = 0, nd = ndim;
    fwrite("SDD1", 1, 4, fp);
    fwrite(&kind, 4, 1, fp);
    fwrite(&nd, 4, 1, fp);
    fwrite(ne, 8, ndim, fp);
    fwrite(x, 4, n, fp);
    fclose(fp);
}
