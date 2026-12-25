/* tui.c - the panel qi-serve draws while it serves, after me-serve's.
 *
 * The question it answers from outside: what is it doing, and how long until it is done. A
 * 1024x1024 picture holds the engine for minutes; the panel shows the request, its phase, the
 * step bar with seconds a step and the time left, a trend of the last steps, the queue, and
 * the requests that finished.
 *
 * me's rules: it draws only when stdout is a terminal (otherwise the log lines come back);
 * one writer (while it is on, log lines land in it, not on stderr); a frame is composed to
 * the width the terminal reports, so nothing wraps, and only lines that changed are written,
 * inside one synchronised update. It takes no lock the engine takes: the engine's side is a
 * few stores under a mutex nobody else holds for long. */
#define _GNU_SOURCE
#include "tui.h"

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#define ROWS_MAX 40
#define LINE 8192                /* bytes of a composed line: 400 columns of 3-byte glyphs and the styles */
#define LOG_N 64
#define SPARK_N 64

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_t th;
static _Atomic int running, stop_req;
static char head[256], sub[256];
static double t_start;

static struct {
    int busy;
    char kind[16], what[256], prompt[256];
    int w, h, steps, images, nref;
    int image, step;
    double t0, t_step, t_first, last_step_s;
    char phase[32];
    int phase_from_engine;
    int waiting;
} cur;

static float spark[SPARK_N];
static int nspark;
static char log_lines[LOG_N][256];
static int nlog;
static long n_pics, n_steps, n_fail;
static double t_paint;

/* ------------------------------------------------------------ the engine's side */

/* s into d (size n), at most max bytes, cut on a glyph boundary; control bytes (an escape
 * sequence in a prompt would drive the operator's terminal) become spaces */
static void text_cut(char *d, size_t n, const char *s, size_t max) {
    s = s ? s : "";
    size_t lim = n - 1 < max ? n - 1 : max, i = 0;
    while (i < lim && s[i])
        i++;
    if (s[i]) /* cut: not inside a character */
        while (i > 0 && ((unsigned char)s[i] & 0xc0) == 0x80)
            i--;
    for (size_t k = 0; k < i; k++)
        d[k] = (unsigned char)s[k] < 0x20 || s[k] == 0x7f ? ' ' : s[k];
    d[i] = 0;
}

static void local_hm(char *hm, size_t n) {
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    strftime(hm, n, "%H:%M", &tm);
}

void qi_ui_job_begin(const char *kind, int w, int h, int steps, int images, const char *sampler, const char *sched,
                     float cfg, long long seed, int nref, const char *prompt) {
    pthread_mutex_lock(&mu);
    cur.busy = 1;
    text_cut(cur.kind, sizeof cur.kind, kind, sizeof cur.kind);
    cur.w = w, cur.h = h, cur.steps = steps, cur.images = images, cur.nref = nref;
    cur.image = 0, cur.step = 0;
    cur.t0 = cur.t_step = time(NULL) ? 0 : 0;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    cur.t0 = cur.t_step = ts.tv_sec + ts.tv_nsec * 1e-9;
    cur.t_first = 0;
    snprintf(cur.phase, sizeof cur.phase, "%s", nref ? "vision + text" : "text");
    char sd[32];
    if (seed < 0)
        snprintf(sd, sizeof sd, "random");
    else
        snprintf(sd, sizeof sd, "%lld", seed);
    snprintf(cur.what, sizeof cur.what, "%d×%d · %s/%s · %d steps · cfg %g · seed %s%s", w, h,
             sampler ? sampler : "euler", sched ? sched : "default", steps, cfg, sd, nref ? "" : "");
    if (nref) {
        size_t l = strlen(cur.what);
        snprintf(cur.what + l, sizeof cur.what - l, " · %d ref%s", nref, nref > 1 ? "s" : "");
    }
    char what[sizeof cur.what];
    memcpy(what, cur.what, sizeof what); /* the sampler's and scheduler's names are the client's */
    text_cut(cur.what, sizeof cur.what, what, sizeof cur.what);
    text_cut(cur.prompt, sizeof cur.prompt, prompt, sizeof cur.prompt);
    pthread_mutex_unlock(&mu);
}

static double mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

void qi_ui_step(int image, int step, int steps) {
    double t = mono();
    pthread_mutex_lock(&mu);
    if (step == 1 || image != cur.image) {
        cur.t_first = t;
    } else if (step > cur.step) {
        cur.last_step_s = t - cur.t_step;
        if (nspark == SPARK_N) {
            memmove(spark, spark + 1, sizeof(float) * (SPARK_N - 1));
            nspark--;
        }
        spark[nspark++] = (float)cur.last_step_s;
        n_steps++;
    }
    cur.t_step = t;
    cur.image = image;
    cur.step = step;
    cur.steps = steps;
    if (!cur.phase_from_engine)
        snprintf(cur.phase, sizeof cur.phase, "%s", step >= steps ? "decoding" : "sampling");
    pthread_mutex_unlock(&mu);
}

void qi_ui_phase(const char *phase) {
    pthread_mutex_lock(&mu);
    cur.phase_from_engine = 1;
    snprintf(cur.phase, sizeof cur.phase, "%s", phase);
    pthread_mutex_unlock(&mu);
}

void qi_ui_queue(int waiting) {
    pthread_mutex_lock(&mu);
    cur.waiting = waiting;
    pthread_mutex_unlock(&mu);
}

static void log_push(const char *line) {
    if (nlog == LOG_N) {
        memmove(log_lines, log_lines + 1, sizeof log_lines[0] * (LOG_N - 1));
        nlog--;
    }
    text_cut(log_lines[nlog++], sizeof log_lines[0], line, sizeof log_lines[0]);
}

void qi_ui_job_end(int status, int pictures, const char *msg) {
    double t = mono();
    char line[512], hm[16], p60[64];
    local_hm(hm, sizeof hm);
    pthread_mutex_lock(&mu);
    text_cut(p60, sizeof p60, cur.prompt, 60);
    double el = t - cur.t0;
    t_paint += el;
    if (status >= 0) /* an interrupt keeps the pictures finished before it */
        n_pics += pictures;
    else if (status < 0)
        n_fail++;
    snprintf(line, sizeof line, "%c%s  %4d×%-4d %3d st  %s  %6.1f s  \"%.60s\"%s%s",
             status == 0 ? 'o' : status > 0 ? 'i' : 'x', hm, cur.w, cur.h, cur.steps,
             status == 0 ? "done       " : status > 0 ? "interrupted" : "failed     ", el, p60,
             msg && *msg ? "  " : "", msg ? msg : "");
    log_push(line);
    cur.busy = 0;
    pthread_mutex_unlock(&mu);
}

static void log_hook(const char *line) {
    char l[512];
    char hm[16];
    local_hm(hm, sizeof hm);
    snprintf(l, sizeof l, "-%s  %s", hm, line);
    pthread_mutex_lock(&mu);
    log_push(l);
    pthread_mutex_unlock(&mu);
}

/* ------------------------------------------------------------ composing */

enum { S_PLAIN, S_HEAD, S_DIM, S_LABEL, S_BAR, S_HOT, S_TRACK, S_PART, S_OK, S_BAD, S_BADGE, S_BORDER, S_VIS, S_N };
static char sgr[S_N][48];
static const char *RESET = "\033[0m";
static int tty, cols = 100, rows_term = 30;

static void palette(void) {
    /* the system's: #66CCFF for the work, its warm complement for the time, grey for the rest */
    snprintf(sgr[S_HEAD], sizeof sgr[0], "\033[1m");
    snprintf(sgr[S_DIM], sizeof sgr[0], "\033[38;2;122;122;122m");
    snprintf(sgr[S_LABEL], sizeof sgr[0], "\033[38;2;150;160;170m");
    snprintf(sgr[S_BAR], sizeof sgr[0], "\033[38;2;102;204;255m");
    snprintf(sgr[S_HOT], sizeof sgr[0], "\033[38;2;255;255;102m");
    /* the track is a background, and the partly filled cell is the blue on that background:
     * a glyph of the track's colour would leave the terminal's black between the two */
    snprintf(sgr[S_TRACK], sizeof sgr[0], "\033[48;2;34;48;58m");
    snprintf(sgr[S_PART], sizeof sgr[0], "\033[38;2;102;204;255;48;2;34;48;58m");
    snprintf(sgr[S_OK], sizeof sgr[0], "\033[38;2;102;255;102m");
    snprintf(sgr[S_BAD], sizeof sgr[0], "\033[38;2;255;102;102m");
    snprintf(sgr[S_BADGE], sizeof sgr[0], "\033[1;38;2;0;0;0;48;2;102;204;255m");
    snprintf(sgr[S_BORDER], sizeof sgr[0], "\033[38;2;76;76;76m");
    snprintf(sgr[S_VIS], sizeof sgr[0], "\033[1;38;2;204;102;255m");
}

typedef struct {
    char s[LINE];
    size_t len;
    int used, width;
    int style;                 /* the style the terminal is in at the end of s */
} ln;

static int u8len(const char *s, size_t n) { /* columns: every glyph here is one column */
    int c = 0;
    for (size_t i = 0; i < n; i++)
        if (((unsigned char)s[i] & 0xc0) != 0x80)
            c++;
    return c;
}

/* the SGR goes out only when the style changes: a bar of 400 cells is one sequence, not 400 */
static void put(ln *l, int st, const char *s) {
    size_t n = strlen(s);
    int w = u8len(s, n);
    if (l->used + w > l->width) { /* cut at the width, on a glyph boundary */
        int keep = l->width - l->used;
        size_t i = 0;
        int c = 0;
        while (i < n && c < keep) {
            i++;
            while (i < n && ((unsigned char)s[i] & 0xc0) == 0x80)
                i++;
            c++;
        }
        n = i;
        w = c;
    }
    if (!n)
        return;
    const int sw = tty && st != l->style;
    /* room for the switch (a reset and a style), the text, and the line's closing reset */
    const size_t over = 4 + sizeof sgr[0] + 4 + 1;
    if (l->len + over >= LINE)
        return;
    if (l->len + over + n >= LINE) { /* out of bytes: cut, on a glyph boundary */
        n = LINE - over - l->len - 1;
        while (n > 0 && ((unsigned char)s[n] & 0xc0) == 0x80)
            n--;
        w = u8len(s, n);
        if (!n)
            return;
    }
    if (sw) {
        if (l->style != S_PLAIN) {
            memcpy(l->s + l->len, RESET, 4);
            l->len += 4;
        }
        if (st != S_PLAIN) {
            size_t k = strlen(sgr[st]);
            memcpy(l->s + l->len, sgr[st], k);
            l->len += k;
        }
        l->style = st;
    }
    memcpy(l->s + l->len, s, n);
    l->len += n;
    l->used += w;
    l->s[l->len] = 0;
}

/* the line's last style closed: the frame's border follows it */
static void put_end(ln *l) {
    if (tty && l->style != S_PLAIN) {
        memcpy(l->s + l->len, RESET, 4);
        l->len += 4;
        l->s[l->len] = 0;
        l->style = S_PLAIN;
    }
}

static void putf(ln *l, int st, const char *fmt, ...) {
    char b[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    put(l, st, b);
}

static void pad_to(ln *l, int col) {
    while (l->used < col && l->used < l->width)
        put(l, S_PLAIN, " ");
}

/* right-aligned text ending at the width */
static void put_right(ln *l, int st, const char *s) {
    int w = u8len(s, strlen(s));
    pad_to(l, l->width - w);
    put(l, st, s);
}

static void bar(ln *l, int width, double frac, int st) {
    static const char *part[] = {"", "▏", "▎", "▍", "▌", "▋", "▊", "▉"};
    if (frac < 0) frac = 0;
    if (frac > 1) frac = 1;
    double cells = frac * width;
    int full = (int)cells, eighth = (int)((cells - full) * 8);
    for (int i = 0; i < full; i++)
        put(l, st, "█");
    if (full < width) {
        if (eighth)
            put(l, S_PART, part[eighth]);
        for (int i = full + (eighth ? 1 : 0); i < width; i++)
            put(l, S_TRACK, " ");
    }
}

static void hms(char *d, size_t n, double s) {
    if (s < 0) s = 0;
    long t = (long)(s + 0.5);
    if (t >= 3600)
        snprintf(d, n, "%ldh %02ldm", t / 3600, t / 60 % 60);
    else if (t >= 60)
        snprintf(d, n, "%ldm %02lds", t / 60, t % 60);
    else
        snprintf(d, n, "%ld s", t);
}

static int (*eta_fn)(double *per, double *left, int *measured);

void qi_ui_set_eta(int (*fn)(double *per, double *left, int *measured)) {
    __atomic_store_n(&eta_fn, fn, __ATOMIC_RELEASE);
}

static int compose(char out[][LINE]) {
    int n = 0, W = cols - 2; /* inside the box */
    ln l;
    double t = mono();
    /* asked before taking mu: the estimator takes the server's lock, which is taken before mu */
    double e_per = 0, e_left = 0;
    int e_meas = 0;
    int (*ef)(double *, double *, int *) = __atomic_load_n(&eta_fn, __ATOMIC_ACQUIRE);
    const int e_on = ef && ef(&e_per, &e_left, &e_meas);
#define NEW() (memset(&l, 0, sizeof l), l.width = W)
#define END() (pad_to(&l, W), put_end(&l), snprintf(out[n++], LINE, "%s", l.s))
    pthread_mutex_lock(&mu);
    /* header: the badge, the model line, the clock */
    NEW();
    put(&l, S_BADGE, " qi ");
    put(&l, S_PLAIN, " ");
    put(&l, S_HEAD, head);
    {
        char clk[32], up[32];
        time_t now = time(NULL);
        struct tm tm;
        localtime_r(&now, &tm);
        strftime(clk, sizeof clk, "%H:%M:%S", &tm);
        hms(up, sizeof up, t - t_start);
        char r[64];
        snprintf(r, sizeof r, "up %s  %s", up, clk);
        put_right(&l, S_DIM, r);
    }
    END();
    NEW();
    put(&l, S_DIM, sub);
    END();
    NEW();
    END();
    /* the request */
    NEW();
    if (cur.busy) {
        put(&l, S_BAR, cur.kind[0] ? cur.kind : "PAINT");
        pad_to(&l, 9);
        put(&l, S_PLAIN, cur.what);
        if (cur.images > 1)
            putf(&l, S_DIM, " · picture %d/%d", cur.image + 1, cur.images);
    } else {
        put(&l, S_LABEL, "idle");
        pad_to(&l, 9);
        put(&l, S_DIM, "waiting for a request");
    }
    END();
    NEW();
    if (cur.busy && cur.prompt[0]) {
        pad_to(&l, 9);
        putf(&l, S_DIM, "“%s”", cur.prompt);
    }
    END();
    /* the step bar */
    NEW();
    if (cur.busy) {
        const int sampling = cur.t_first > 0;
        double per = cur.last_step_s;
        if (nspark >= 2) { /* the mean of the recent steps, which is what predicts the rest */
            int k = nspark < 5 ? nspark : 5;
            per = 0;
            for (int i = nspark - k; i < nspark; i++)
                per += spark[i];
            per /= k;
        }
        int pstate = !sampling ? S_VIS : S_HOT;
        put(&l, pstate, !sampling ? "PREP" : cur.step >= cur.steps ? "DECODE" : "STEP");
        pad_to(&l, 9);
        int bw = W - 9 - 42;
        if (bw < 10) bw = 10;
        double frac = cur.steps ? ((double)cur.step) / cur.steps : 0;
        bar(&l, bw, frac, S_BAR);
        putf(&l, S_PLAIN, " %3d/%-3d", cur.step, cur.steps);
        if (e_on) { /* the server's estimator: measured rates, the decode, the pictures to come */
            char left[32];
            hms(left, sizeof left, e_left);
            putf(&l, S_HOT, "  %s%5.1f s/step", e_meas ? "" : "\u2248", e_per);
            putf(&l, S_DIM, "  %s%s left", e_meas ? "" : "\u2248", left);
        } else if (sampling && per > 0) {
            char left[32];
            double rem = per * (cur.steps - cur.step) + per * cur.steps * (cur.images - cur.image - 1);
            hms(left, sizeof left, rem);
            putf(&l, S_HOT, "  %5.1f s/step", per);
            putf(&l, S_DIM, "  %s left", left);
        }
    }
    END();
    NEW();
    if (cur.busy) {
        char el[32];
        hms(el, sizeof el, t - cur.t0);
        put(&l, S_LABEL, "phase");
        pad_to(&l, 9);
        put(&l, S_VIS, cur.phase);
        putf(&l, S_DIM, "   %s so far", el);
    }
    END();
    /* the trend of the last steps */
    NEW();
    put(&l, S_LABEL, "s/step");
    pad_to(&l, 9);
    if (nspark) {
        static const char *bl[] = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
        float mn = spark[0], mx = spark[0];
        int show = nspark < W - 30 ? nspark : W - 30;
        for (int i = nspark - show; i < nspark; i++) {
            mn = fminf(mn, spark[i]);
            mx = fmaxf(mx, spark[i]);
        }
        for (int i = nspark - show; i < nspark; i++) {
            int k = mx > mn ? (int)((spark[i] - mn) / (mx - mn) * 7.99f) : 3;
            put(&l, S_BAR, bl[k]);
        }
        putf(&l, S_DIM, "  %.1f – %.1f s", mn, mx);
    } else
        put(&l, S_DIM, "no steps yet");
    END();
    NEW();
    put(&l, S_LABEL, "queue");
    pad_to(&l, 9);
    if (cur.waiting)
        putf(&l, S_HOT, "%d waiting", cur.waiting);
    else
        put(&l, S_DIM, "empty");
    {
        char tp[32], r[128];
        hms(tp, sizeof tp, t_paint);
        snprintf(r, sizeof r, "%ld picture%s · %ld steps · %s painting%s", n_pics, n_pics == 1 ? "" : "s", n_steps, tp,
                 n_fail ? " · failures" : "");
        put_right(&l, S_DIM, r);
    }
    END();
    /* the log, newest last, as many as fit */
    NEW();
    put(&l, S_BORDER, "── recent ");
    while (l.used < W)
        put(&l, S_BORDER, "─");
    END();
    int room = rows_term - 2 - n - 1;
    if (room > ROWS_MAX - n - 2)
        room = ROWS_MAX - n - 2;
    if (room < 3)
        room = 3;
    int first = nlog > room ? nlog - room : 0;
    for (int i = 0; i < room; i++) {
        NEW();
        if (first + i < nlog) {
            const char *s = log_lines[first + i];
            int st = s[0] == 'o' ? S_OK : s[0] == 'x' ? S_BAD : s[0] == 'i' ? S_HOT : S_DIM;
            put(&l, st, s[0] == '-' ? "· " : s[0] == 'o' ? "✓ " : s[0] == 'x' ? "✗ " : "◌ ");
            put(&l, s[0] == '-' ? S_DIM : S_PLAIN, s + 1);
        }
        END();
    }
    pthread_mutex_unlock(&mu);
#undef NEW
#undef END
    return n;
}

/* ------------------------------------------------------------ drawing */

static char shown_lines[ROWS_MAX + 2][LINE];
static int shown_n, drawn_once;

static void measure(void) {
    struct winsize ws;
    if (tty && !ioctl(1, TIOCGWINSZ, &ws) && ws.ws_col) {
        cols = ws.ws_col < 400 ? ws.ws_col : 400;
        rows_term = ws.ws_row;
    }
    if (cols < 40)
        cols = 40;
}

static void draw(void) {
    static char body[ROWS_MAX][LINE];
    static char frame[ROWS_MAX + 2][LINE]; /* 340 KiB: not on the stack */
    int prev_cols = cols;
    measure();
    int n = compose(body);
    /* the box */
    {
        char *f = frame[0];
        size_t o = 0;
        o += (size_t)snprintf(f + o, LINE - o, "%s╭", tty ? sgr[S_BORDER] : "");
        for (int i = 0; i < cols - 2; i++)
            o += (size_t)snprintf(f + o, LINE - o, "─");
        snprintf(f + o, LINE - o, "╮%s", tty ? RESET : "");
    }
    for (int i = 0; i < n; i++)
        snprintf(frame[i + 1], LINE, "%s│%s%s%s│%s", tty ? sgr[S_BORDER] : "", tty ? RESET : "", body[i],
                 tty ? sgr[S_BORDER] : "", tty ? RESET : "");
    {
        char *f = frame[n + 1];
        size_t o = 0;
        o += (size_t)snprintf(f + o, LINE - o, "%s╰", tty ? sgr[S_BORDER] : "");
        for (int i = 0; i < cols - 2; i++)
            o += (size_t)snprintf(f + o, LINE - o, "─");
        snprintf(f + o, LINE - o, "╯%s", tty ? RESET : "");
    }
    const int total = n + 2;
    const int full = !drawn_once || prev_cols != cols || total != shown_n;
    fputs("\033[?2026h", stdout); /* one frame, one update */
    if (drawn_once)
        printf("\033[%dA\r", shown_n);
    if (full)
        fputs("\033[J", stdout);
    for (int i = 0; i < total; i++) {
        if (!full && !strcmp(frame[i], shown_lines[i])) {
            fputs("\033[1B\r", stdout);
            continue;
        }
        printf("\033[2K%s\r\n", frame[i]);
        snprintf(shown_lines[i], LINE, "%s", frame[i]);
    }
    fputs("\033[?2026l", stdout);
    fflush(stdout);
    shown_n = total;
    drawn_once = 1;
}

static void *render(void *p) {
    (void)p;
    fputs("\033[?25l", stdout); /* no cursor while the panel is live */
    while (!atomic_load(&stop_req)) {
        draw();
        struct timespec ts = {0, 150 * 1000000L};
        nanosleep(&ts, NULL);
    }
    draw();
    fputs("\033[?25h", stdout);
    fflush(stdout);
    return NULL;
}

void qi_ui_start(int want, const char *h, const char *s) {
    tty = isatty(1);
    t_start = mono();
    snprintf(head, sizeof head, "%s", h ? h : "");
    snprintf(sub, sizeof sub, "%s", s ? s : "");
    if (want == 0 || (want < 0 && !tty))
        return;
    palette();
    __atomic_store_n(&qi_log_hook, log_hook, __ATOMIC_RELEASE);
    __atomic_store_n(&qi_phase_hook, qi_ui_phase, __ATOMIC_RELEASE);
    atomic_store(&running, 1);
    pthread_create(&th, NULL, render, NULL);
}

void qi_ui_stop(void) {
    if (!atomic_load(&running))
        return;
    atomic_store(&stop_req, 1);
    pthread_join(th, NULL);
    /* a generation that outlived the drain may still log: it loads each hook once */
    __atomic_store_n(&qi_log_hook, NULL, __ATOMIC_RELEASE);
    __atomic_store_n(&qi_phase_hook, NULL, __ATOMIC_RELEASE);
    atomic_store(&running, 0);
}

int qi_ui_on(void) { return atomic_load(&running); }
