/* qi-gen - pictures from a prompt (and pictures), Qwen-Image 2.1 on this machine's CPU.
 *
 * Defaults are stable-diffusion.cpp's for this model, and a seed is the same noise as the
 * same seed there. Everything the engine does is a flag; see usage(). */
#include "engine.h"
#include "sample.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#include "stb_image_write.h"
#pragma GCC diagnostic pop

static void usage(void) {
    fprintf(stderr,
            "usage: qi-gen -p PROMPT [options]\n"
            "  -n, --negative TEXT        negative prompt (default empty)\n"
            "  -W, --width N  -H, --height N   multiples of 16 (default 1024 x 1024; an edit: the last\n"
            "                             reference's shape at 1 MP)\n"
            "  --steps N                  (40)        --cfg F       (1: none, as the maker's pipeline;\n"
            "                                                      a negative prompt needs cfg > 1)\n"
            "  -s, --seed N               (42; -1 random)   -b, --batch N   pictures, seeds counting up\n"
            "  --sampling-method NAME     (euler)     --scheduler NAME   (the method's default)\n"
            "  --eta F  --flow-shift F  --sampler-args k=v,..  --sigmas s0,s1,..\n"
            "  --rng NAME  --sampler-rng NAME   cuda (default), cpu, std_default\n"
            "  -r, --ref-image FILE       an edit reference (repeatable)\n"
            "  -i, --init-img FILE        img2img: start from this picture (sets -W/-H when not given)\n"
            "  --strength F               img2img: 0 keeps the picture, 1 ignores it (0.75)\n"
            "  --mask FILE                inpainting: white repainted, black kept (needs --init-img)\n"
            "  --mask-invert              black repainted, white kept\n"
            "  --hires                    hires fix: a second pass at the larger size\n"
            "  --hires-scale F (2)  --hires-width N  --hires-height N  --hires-steps N (0: --steps)\n"
            "  --hires-denoising-strength F (0.7)   --hires-upscaler NAME (latent; latent_nearest,\n"
            "      latent_nearest_exact, latent_antialiased, latent_bicubic, latent_bicubic_antialiased,\n"
            "      lanczos, nearest)  (also --hr-scale, --hr-steps, --hr-strength)\n"
            "  --system TEXT              the text encoder's system turn (\"\" for none)\n"
            "  -o, --output FILE          (qi.png; a batch writes FILE-1.png, FILE-2.png, ...)\n"
            "  --models DIR  --alpha      write RGBA\n"
            "methods:");
    for (int i = 0; qi_sample_methods[i]; i++)
        fprintf(stderr, " %s", qi_sample_methods[i]);
    fprintf(stderr, "\nschedulers:");
    for (int i = 0; qi_schedulers[i]; i++)
        fprintf(stderr, " %s", qi_schedulers[i]);
    fprintf(stderr, "\nQI_CTX_FROM=dir uses a reference dump's text states; QI_DUMP_DIR=dir dumps each call\n");
    exit(2);
}

static int progress(void *u, int image, int step, int steps, const float *lat, int h, int w) {
    static double t0, last;
    double t = qi_now();
    (void)u; (void)lat; (void)h; (void)w;
    if (step == 1)
        t0 = last = t;
    fprintf(stderr, "qi: picture %d  step %2d/%d  %.2f s\n", image + 1, step, steps, t - last);
    last = t;
    (void)t0;
    return 0;
}

int main(int argc, char **argv) {
    const char *out = "qi.png";
    const char *models = qi_env_str("QI_MODELS", "/mnt/data/data/ai-models/stablediffusion-cpp/Qwen-Image-2.1");
    const char *refpaths[16], *initpath = NULL, *maskpath = NULL;
    int nref = 0, alpha = 0, wset = 0, hset = 0;
    qi_request r;
    qi_request_defaults(&r);
    r.prompt = NULL;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
#define ARG(s) (!strcmp(a, s) && v && (i++, 1))
        if (ARG("-p") || ARG("--prompt")) r.prompt = v;
        else if (ARG("-n") || ARG("--negative")) r.negative = v;
        else if (ARG("-W") || ARG("--width")) r.width = atoi(v), wset = 1;
        else if (ARG("-H") || ARG("--height")) r.height = atoi(v), hset = 1;
        else if (ARG("-i") || ARG("--init-img")) initpath = v;
        else if (ARG("--strength")) r.strength = (float)atof(v);
        else if (ARG("--mask")) maskpath = v;
        else if (!strcmp(a, "--mask-invert")) r.mask_invert = 1;
        else if (!strcmp(a, "--hires")) r.hires = 1;
        else if (ARG("--hires-scale") || ARG("--hr-scale")) r.hr_scale = (float)atof(v);
        else if (ARG("--hires-width")) r.hr_width = atoi(v);
        else if (ARG("--hires-height")) r.hr_height = atoi(v);
        else if (ARG("--hires-steps") || ARG("--hr-steps")) r.hr_steps = atoi(v);
        else if (ARG("--hires-denoising-strength") || ARG("--hr-strength")) r.hr_strength = (float)atof(v);
        else if (ARG("--hires-upscaler")) r.hr_upscaler = v;
        else if (ARG("--steps")) r.steps = atoi(v);
        else if (ARG("--cfg")) r.cfg = (float)atof(v);
        else if (ARG("-s") || ARG("--seed")) r.seed = strtoll(v, NULL, 10);
        else if (ARG("-b") || ARG("--batch")) r.batch = atoi(v);
        else if (ARG("-o") || ARG("--output")) out = v;
        else if (ARG("--models")) models = v;
        else if (ARG("--sampling-method")) r.sampler = v;
        else if (ARG("--scheduler")) r.scheduler = v;
        else if (ARG("--eta")) r.eta = (float)atof(v);
        else if (ARG("--flow-shift")) r.flow_shift = (float)atof(v);
        else if (ARG("--sampler-args") || ARG("--extra-sample-args")) r.sampler_args = v;
        else if (ARG("--sigmas")) r.sigmas = v;
        else if (ARG("--rng")) r.rng = v;
        else if (ARG("--sampler-rng")) r.sampler_rng = v;
        else if (ARG("--system")) r.system_prompt = v;
        else if ((ARG("-r") || ARG("--ref-image")) && nref < 16) refpaths[nref++] = v;
        else if (!strcmp(a, "--alpha")) alpha = 1;
        else usage();
#undef ARG
    }
    if (!r.prompt)
        usage();
    qi_image refs[16];
    for (int i = 0; i < nref; i++)
        if (qi_image_load(refpaths[i], &refs[i]))
            qi_die("cannot read %s", refpaths[i]);
    r.nref = nref;
    r.refs = refs;
    if (wset != hset) { /* one side given: the other is 1024, as before */
        if (!wset)
            r.width = 1024;
        if (!hset)
            r.height = 1024;
    }
    qi_image init, mask;
    if (initpath) {
        if (qi_image_load(initpath, &init))
            qi_die("cannot read %s", initpath);
        r.init = &init;
        /* sd-cli: the init picture's size when none is given, aligned (nearest, ties up) to 32 */
        if (!wset)
            r.width = init.w % 32 >= 32 - init.w % 32 ? init.w - init.w % 32 + 32
                                                      : init.w - init.w % 32 > 32 ? init.w - init.w % 32 : 32;
        if (!hset)
            r.height = init.h % 32 >= 32 - init.h % 32 ? init.h - init.h % 32 + 32
                                                       : init.h - init.h % 32 > 32 ? init.h - init.h % 32 : 32;
    }
    if (maskpath) {
        if (qi_image_load(maskpath, &mask))
            qi_die("cannot read %s", maskpath);
        r.mask = &mask;
    }

    qi_pool_init(0);
    double t0 = qi_now();
    static qi_engine *e; /* lives as long as the process; static so leak checkers see it */
    e = qi_engine_open(models, nref > 0);
    double t1 = qi_now();
    qi_picture *pics = calloc(r.batch, sizeof(qi_picture));
    char err[512];
    int rc = qi_generate(e, &r, progress, NULL, pics, err, sizeof err);
    if (rc < 0)
        qi_die("%s", err);
    double t2 = qi_now();
    for (int b = 0; b < r.batch; b++) {
        char name[1100];
        if (r.batch == 1)
            snprintf(name, sizeof name, "%s", out);
        else {
            const char *dot = strrchr(out, '.');
            int stem = dot ? (int)(dot - out) : (int)strlen(out);
            snprintf(name, sizeof name, "%.*s-%d%s", stem, out, b + 1, dot ? dot : ".png");
        }
        const int ch = alpha ? 4 : 3, W = pics[b].w, H = pics[b].h;
        uint8_t *img = malloc((size_t)W * H * ch);
        for (long p = 0; p < (long)W * H; p++)
            for (int c = 0; c < ch; c++)
                img[p * ch + c] = pics[b].rgba[p * 4 + c];
        if (!stbi_write_png(name, W, H, ch, img, W * ch))
            qi_die("cannot write %s", name);
        free(img);
        qi_log("%dx%d, %d steps%s, cfg %.1f, seed %lld -> %s", W, H, r.steps, r.hires ? " + hires" : "", r.cfg,
               (long long)pics[b].seed, name);
    }
    qi_log("time: generation %.1f s (load %.1f s)", t2 - t1, t1 - t0);
    for (int b = 0; b < r.batch; b++)
        qi_picture_free(&pics[b]);
    free(pics);
    for (int i = 0; i < nref; i++)
        qi_image_free(&refs[i]);
    if (initpath)
        qi_image_free(&init);
    if (maskpath)
        qi_image_free(&mask);
    return 0;
}
