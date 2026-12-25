#ifndef QI_TUI_H
#define QI_TUI_H
#include "qi.h"

/* the panel qi-serve draws on its terminal. want: 1 on, 0 off, -1 only if stdout is a tty */
void qi_ui_start(int want, const char *head, const char *sub);
void qi_ui_stop(void);
int qi_ui_on(void);

void qi_ui_job_begin(const char *kind, int w, int h, int steps, int images, const char *sampler, const char *sched,
                     float cfg, long long seed, int nref, const char *prompt);
void qi_ui_step(int image, int step, int steps);
void qi_ui_phase(const char *phase);
/* where the panel asks for seconds a step and seconds left (1 while a request runs); NULL: its own */
void qi_ui_set_eta(int (*fn)(double *per, double *left, int *measured));
void qi_ui_queue(int waiting);
/* status 0 done, 1 interrupted, -1 failed */
void qi_ui_job_end(int status, int pictures, const char *msg);
#endif
