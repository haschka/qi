/* image.c - reading reference images and fitting them the way the reference does.
 *
 * A reference image becomes RGBA in [0, 1] (alpha 1 when the file has none), is stretched to
 * the size the reference chooses for it (the target's area at the image's aspect, multiples
 * of 32) with separable half-pixel bilinear weights clamped at the edges, no antialiasing
 * (sd::ops::interpolate's Bilinear), and is then given to the VAE as RGBA in [-1, 1] and to
 * the vision tower as RGB composited over white, in [-1, 1]. */
#include "image.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_NO_STDIO_WARNINGS
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#include "stb_image.h"
#pragma GCC diagnostic pop

/* Pictures come from the network: a few-MB PNG can claim 23000x23000 (2 GB of bytes, 8 GB as
 * floats). Inputs are refused above these before they are decoded; the engine resizes them
 * to the target anyway. */
#define QI_IMAGE_MAX_SIDE 16384
#define QI_IMAGE_MAX_PIXELS (64l << 20)

static int size_ok(int w, int h) {
    return w > 0 && h > 0 && w <= QI_IMAGE_MAX_SIDE && h <= QI_IMAGE_MAX_SIDE && (long)w * h <= QI_IMAGE_MAX_PIXELS;
}

/* stb's RGBA bytes to planes of floats; frees px */
static int to_planes(unsigned char *px, int w, int h, qi_image *im) {
    im->rgba = malloc(sizeof(float) * 4 * (size_t)w * h);
    if (!im->rgba) {
        stbi_image_free(px);
        return -1;
    }
    im->w = w;
    im->h = h;
    for (long p = 0; p < (long)w * h; p++)
        for (int k = 0; k < 4; k++)
            im->rgba[k * (size_t)w * h + p] = px[p * 4 + k] / 255.f;
    stbi_image_free(px);
    return 0;
}

int qi_image_load(const char *path, qi_image *im) {
    int w, h, c;
    if (!stbi_info(path, &w, &h, &c) || !size_ok(w, h))
        return -1;
    unsigned char *px = stbi_load(path, &w, &h, &c, 4);
    if (!px)
        return -1;
    return to_planes(px, w, h, im);
}

int qi_image_load_mem(const unsigned char *buf, long len, qi_image *im) {
    int w, h, c;
    if (len <= 0 || len > 0x7fffffffl || !stbi_info_from_memory(buf, (int)len, &w, &h, &c) || !size_ok(w, h))
        return -1;
    unsigned char *px = stbi_load_from_memory(buf, (int)len, &w, &h, &c, 4);
    if (!px)
        return -1;
    if (!size_ok(w, h)) {
        stbi_image_free(px);
        return -1;
    }
    return to_planes(px, w, h, im);
}

void qi_image_free(qi_image *im) {
    free(im->rgba);
    im->rgba = NULL;
}

/* the reference's size for a reference image (generation_image.cpp, Qwen-Image 2.1) */
void qi_ref_size(int iw, int ih, int target_w, int target_h, int *ow, int *oh) {
    const int factor = 32;
    const double pixels = (double)target_w * target_h;
    const double w = sqrt(pixels * iw / ih);
    int h2 = (int)lround(w * ih / iw / factor) * factor;
    int w2 = (int)lround(w / factor) * factor;
    *oh = h2 > factor ? h2 : factor;
    *ow = w2 > factor ? w2 : factor;
}

typedef struct {
    int n;                     /* contributors */
    int idx[3];
    double wt[3];
} contrib;

static contrib *contributors(int in, int out) {
    contrib *cs = calloc(out, sizeof(contrib));
    const double scale = (double)in / out;
    for (int o = 0; o < out; o++) {
        const double center = (o + 0.5) * scale - 0.5;
        const long start = (long)ceil(center - 1.0), end = (long)floor(center + 1.0);
        for (long i = start; i <= end && cs[o].n < 3; i++) {
            double w = 1.0 - fabs(center - (double)i);
            if (w <= 0)
                continue;
            long c = i < 0 ? 0 : i > in - 1 ? in - 1 : i;
            cs[o].idx[cs[o].n] = (int)c;
            cs[o].wt[cs[o].n] = w;
            cs[o].n++;
        }
        if (!cs[o].n) {
            long c = (long)floor(center + 0.5);
            cs[o].idx[0] = (int)(c < 0 ? 0 : c > in - 1 ? in - 1 : c);
            cs[o].wt[0] = 1;
            cs[o].n = 1;
        }
    }
    return cs;
}

void qi_image_resize(const qi_image *in, int ow, int oh, qi_image *out) {
    const int iw = in->w, ih = in->h;
    contrib *cx = contributors(iw, ow), *cy = contributors(ih, oh);
    out->w = ow;
    out->h = oh;
    out->rgba = malloc(sizeof(float) * 4 * (size_t)ow * oh);
    double *tmp = malloc(sizeof(double) * (size_t)ow * ih);
    for (int k = 0; k < 4; k++) {
        const float *src = in->rgba + (size_t)k * iw * ih;
        for (int y = 0; y < ih; y++)
            for (int x = 0; x < ow; x++) {
                double s = 0;
                for (int j = 0; j < cx[x].n; j++)
                    s += cx[x].wt[j] * src[(size_t)y * iw + cx[x].idx[j]];
                tmp[(size_t)y * ow + x] = s;
            }
        float *dst = out->rgba + (size_t)k * ow * oh;
        for (int y = 0; y < oh; y++)
            for (int x = 0; x < ow; x++) {
                double s = 0;
                for (int j = 0; j < cy[y].n; j++)
                    s += cy[y].wt[j] * tmp[(size_t)cy[y].idx[j] * ow + x];
                dst[(size_t)y * ow + x] = (float)s;
            }
    }
    free(tmp);
    free(cx);
    free(cy);
}

void qi_image_vae_input(const qi_image *im, float *rgba) {
    const long n = 4l * im->w * im->h;
    for (long i = 0; i < n; i++)
        rgba[i] = 2.f * im->rgba[i] - 1.f;
}

void qi_image_vision_input(const qi_image *im, float *rgb) {
    const long P = (long)im->w * im->h;
    const float *a = im->rgba + 3 * P;
    for (int c = 0; c < 3; c++)
        for (long p = 0; p < P; p++)
            rgb[c * P + p] = 2.f * (im->rgba[c * P + p] * a[p] + 1.f - a[p]) - 1.f;
}
