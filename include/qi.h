/* qi - a CPU image engine for Qwen-Image 2.1, hand-tuned to one machine
 * (Core Ultra 7 265: 8 Lion Cove + 12 Skymont cores, AVX2 + AVX-VNNI(-INT8), no AVX-512).
 *
 * Everything the engine shares lives here: the pool, the tensor files, the kernels,
 * the three networks (text encoder, DiT, VAE decoder) and the sampler. */
#ifndef QI_H
#define QI_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* ---------------------------------------------------------------- utilities */

double qi_now(void);                       /* monotonic seconds */
void qi_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
/* while a panel owns the terminal, log lines go to it instead of stderr */
extern void (*qi_log_hook)(const char *line);
/* the stage a request is in ("text", "vision", "prefix", "sampling", "vae"); may be NULL */
extern void (*qi_phase_hook)(const char *phase);
void qi_die(const char *fmt, ...) __attribute__((format(printf, 1, 2), noreturn));
void *qi_alloc(size_t bytes);              /* 64-byte aligned, huge-page advised, zeroed, dies on failure */
void qi_free(void *p);
int qi_env_int(const char *name, int def);
const char *qi_env_str(const char *name, const char *def);

static inline float qi_bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } v = {.u = (uint32_t)h << 16};
    return v.f;
}
static inline uint16_t qi_f32_to_bf16(float f) { /* round to nearest even */
    union { uint32_t u; float f; } v = {.f = f};
    uint32_t r = 0x7fff + ((v.u >> 16) & 1);
    return (uint16_t)((v.u + r) >> 16);
}
float qi_f16_to_f32(uint16_t h);

/* ---------------------------------------------------------------- the pool
 * One thread per cpu, pinned. Work is handed out from an atomic cursor, never in
 * equal slices: eight fast and twelve slow cores finish equal slices on the slow ones. */

typedef void (*qi_task_fn)(void *ctx, long index, int tid);
void qi_pool_init(int nthreads);           /* 0 = all online cpus; pins the caller to the pool's cpu 0 */
/* the caller's cpu set as it was before qi_pool_init (a server's other threads inherit it) */
void qi_pool_unpin(void);
/* pins the calling thread to the pool's cpu 0: the thread that calls qi_pool_for runs task 0 there */
void qi_pool_pin0(void);
int qi_pool_size(void);
void qi_pool_for(long n, qi_task_fn fn, void *ctx);   /* runs fn(ctx, i, tid) for i in [0,n) */
int qi_cpu_is_fast(int tid);               /* 1 for a P-core */

/* ---------------------------------------------------------------- tensor files */

enum { QI_F32 = 0, QI_F16 = 1, QI_BF16 = 2, QI_Q8_0 = 8, QI_I32 = 100 };

typedef struct {
    const char *name;
    int dtype;
    int ndim;
    int64_t shape[4];          /* outermost first, as the file states it (safetensors order) */
    const void *data;
    size_t bytes;
} qi_tensor;

typedef struct qi_file qi_file;
qi_file *qi_st_open(const char *path);     /* safetensors */
qi_file *qi_gguf_open(const char *path);   /* GGUF v3; shapes are reported outermost first too */
void qi_file_close(qi_file *f);
const qi_tensor *qi_file_get(qi_file *f, const char *name);   /* NULL if absent */
const qi_tensor *qi_file_need(qi_file *f, const char *name);  /* dies if absent */
long qi_file_count(qi_file *f);
const qi_tensor *qi_file_at(qi_file *f, long i);
void qi_file_prefault(qi_file *f);         /* touch every page with the pool */
/* GGUF metadata */
int qi_gguf_int(qi_file *f, const char *key, long long *out);
int qi_gguf_float(qi_file *f, const char *key, double *out);
int qi_gguf_str(qi_file *f, const char *key, const char **out);
int qi_gguf_arr_str(qi_file *f, const char *key, const char *const **out, size_t *n);
int qi_gguf_arr_int(qi_file *f, const char *key, const long long **out, size_t *n);

/* raw dumps written by the patched reference (tools/sd-dump.patch): "SDD1" files */
typedef struct {
    int kind;                  /* 0 f32, 1 i32 */
    int ndim;
    int64_t ne[8];             /* ggml order: innermost first */
    long n;
    void *data;
} qi_dump;
int qi_dump_read(const char *path, qi_dump *d);
void qi_dump_write(const char *path, const float *x, long n, int ndim, const int64_t *ne);

/* ---------------------------------------------------------------- int8 matrices
 * A weight matrix of N rows by K columns is stored in panels of eight rows: for every
 * 256-wide block of K, 64 steps of 32 bytes (eight rows x four consecutive k), so that
 * a broadcast of four activation bytes against one 32-byte load gives eight rows' dot
 * products in the eight lanes of one register - no horizontal sums, ever. Each panel and
 * block carries eight row scales and eight corrections (128 * the row's sum over the
 * block), the latter because activations are stored biased by +128 as u8 (vpdpbusd is
 * full rate on both core classes; the signed form is not). */

#define QI_QB 256              /* activation / weight scale block along K */

typedef struct {
    long N, K, nb;             /* rows, columns, K / QI_QB */
    int8_t *q;                 /* [N/8][nb][64][32] */
    float *s;                  /* [N/8][nb][8] */
    int32_t *c;                /* [N/8][nb][8] */
    float *bias;               /* [N] or NULL */
    int glu;                   /* rows come in pairs of panels (8 gate, 8 up): the product writes
                                  silu(gate) * up, N/2 columns, column block r/16 */
} qi_w8;

/* activations: T rows of K, u8 (biased +128) with one scale per QI_QB block */
typedef struct {
    long T, K, nb, cap;
    uint8_t *q;                /* [T][K] */
    float *s;                  /* [T][nb] */
} qi_a8;

extern int qi_rotate;           /* QI_ROTATE: Hadamard-rotate the 256-blocks (default 1) */
void qi_w8_from_bf16(qi_w8 *w, const uint16_t *src, long N, long K);   /* pooled */
/* packed row i is source row map[i] */
void qi_w8_from_bf16_map(qi_w8 *w, const uint16_t *src, long N, long K, const int32_t *map);
void qi_w8_from_f32(qi_w8 *w, const float *src, long N, long K);
void qi_w8_free(qi_w8 *w);
void qi_a8_reserve(qi_a8 *a, long T, long K);
void qi_a8_free(qi_a8 *a);
/* quantize rows: x is T x K (row stride ldx) */
void qi_a8_quant(qi_a8 *a, const float *x, long ldx, long T, long K);  /* pooled */
void qi_a8_quant_rows(qi_a8 *a, const float *x, long ldx, long t0, long t1);  /* one thread */
void qi_a8_set_row(qi_a8 *a, long t, const float *x);  /* quantize x into row t (after qi_a8_reserve) */
/* y[T][ldy] (columns [0,N)) = a . w^T (+bias); pooled over (row block, token block) tiles */
void qi_gemm(const qi_w8 *w, const qi_a8 *a, float *y, long ldy);
/* y[t][r] += gate[r] * (a . w^T)[t][r]: a residual branch added in the product's epilogue */
void qi_gemm_gated(const qi_w8 *w, const qi_a8 *a, float *y, long ldy, const float *gate);
/* one tile: rows [r0,r1) (multiples of 16), tokens [t0,t1) */
void qi_gemm_tile(const qi_w8 *w, const qi_a8 *a, float *y, long ldy, long r0, long r1, long t0, long t1);
/* the reference for tests */
void qi_gemm_ref(const qi_w8 *w, const qi_a8 *a, float *y, long ldy);

/* fp32 weights in 16-row panels (k-major): the exact path's fast form */
typedef struct {
    long N, K;
    float *p;                  /* [N/16][K][16] */
    float *bias;               /* [Npad] or NULL */
} qi_wf;
void qi_wf_from_f32(qi_wf *w, const float *src, long N, long K);
void qi_wf_from_bf16(qi_wf *w, const uint16_t *src, long N, long K);
void qi_wf_free(qi_wf *w);
/* y[T][ldy] = x[T][ldx] . w^T (+bias); ldy >= N rounded up to 16 */
void qi_gemm_f32(const qi_wf *w, const float *x, long ldx, long T, float *y, long ldy);

/* fp32 arithmetic against Q8_0 rows (GGUF layout): y[T][ldy] = x . W^T */
void qi_gemm_q8_0(const void *W, long N, long K, const float *x, long ldx, long T, float *y, long ldy);
void qi_dequant_q8_0_row(const void *row, long K, float *out);

/* float GEMM against bf16 weights (exact path, for validation): y[T][N] = x[T][K] . W^T */
void qi_gemm_bf16(const uint16_t *W, long N, long K, const float *x, long ldx, long T, float *y, long ldy);

/* ---------------------------------------------------------------- small kernels */
void qi_layernorm(const float *x, float *y, long n, float eps);             /* no affine */
void qi_rmsnorm(const float *x, const float *w, float *y, long n, float eps);  /* w may be NULL */
float qi_silu(float x);
float qi_gelu_tanh(float x);

#endif
