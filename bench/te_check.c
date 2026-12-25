/* te_check - the text encoder against the reference's dumps.
 *   qi-te-check <encoder.gguf> <dumpdir> "<prompt>" [call]
 * Compares the template's token ids with te.<call>.ids and the hidden states with the
 * DiT's context dit.<call>.ctx (the conditional prompt is call 0, the negative call 1). */
#include "te.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 4)
        qi_die("usage: qi-te-check <encoder.gguf> <dumpdir> \"<prompt>\" [call]");
    qi_pool_init(0);
    int call = argc > 4 ? atoi(argv[4]) : 0;
    qi_te *te = qi_te_open(argv[1]);
    char p[1024];
    snprintf(p, sizeof p, "%s/te.%d.ids.bin", argv[2], call);
    qi_dump ref;
    if (qi_dump_read(p, &ref))
        qi_die("cannot read %s", p);
    int ids[4096];
    long start;
    long n = qi_te_tokens(te, argv[3], ids, 4096, &start);
    int same = n == ref.ne[0] && start == ref.ne[1];
    for (long i = 0; same && i < n; i++)
        same = ids[i] == ((int *)ref.data)[i];
    printf("tokens: %ld (start %ld) vs reference %ld (start %ld): %s\n", n, start, (long)ref.ne[0], (long)ref.ne[1],
           same ? "identical" : "DIFFERENT");
    if (!same) {
        for (long i = 0; i < n || i < ref.ne[0]; i++)
            printf("  %3ld: %6d %6d\n", i, i < n ? ids[i] : -1, i < ref.ne[0] ? ((int *)ref.data)[i] : -1);
    }
    long len;
    float *h = qi_te_encode(te, argv[3], &len);
    snprintf(p, sizeof p, "%s/dit.%d.ctx.bin", argv[2], call);
    qi_dump ctx;
    if (qi_dump_read(p, &ctx))
        qi_die("cannot read %s", p);
    if (ctx.ne[1] != len)
        qi_die("length %ld vs reference %ld", len, (long)ctx.ne[1]);
    for (long t = 0; t < len; t += (len > 4 ? len / 4 : 1)) {
        double e2 = 0, s2 = 0;
        for (int d = 0; d < 4096; d++) {
            double a = h[t * 4096 + d], b = ((float *)ctx.data)[t * 4096 + d];
            e2 += (a - b) * (a - b);
            s2 += b * b;
        }
        printf("  token %2ld: rel-rms %.5f\n", t, sqrt(e2 / s2));
    }
    double e2 = 0, s2 = 0;
    for (long i = 0; i < len * 4096; i++) {
        double a = h[i], b = ((float *)ctx.data)[i];
        e2 += (a - b) * (a - b);
        s2 += b * b;
    }
    printf("hidden states: rel-rms %.5f over %ld tokens\n", sqrt(e2 / s2), len);
    return 0;
}
