/* All-core sustained peak of one instruction kind, with package power from RAPL.
   ./peak_all <dpbssd|dpbusd|fma> <seconds> <cpulist like 0-19> */
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static volatile int stop; static int kind; static double secs;
typedef struct {int cpu; double ops;} job;
static void *worker(void *p){job*j=p;cpu_set_t s;CPU_ZERO(&s);CPU_SET(j->cpu,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  long it=0;
  if(kind<2){__m256i a[12]; for(int i=0;i<12;i++)a[i]=_mm256_set1_epi32(i); __m256i w=_mm256_set1_epi8(3),x=_mm256_set1_epi8(5);
    while(!stop){ for(int r=0;r<10000;r++){
#pragma GCC unroll 12
      for(int k=0;k<12;k++) a[k]= kind==0?_mm256_dpbssd_epi32(a[k],w,x):_mm256_dpbusd_avx_epi32(a[k],w,x);
      __asm__ volatile("":"+x"(w));} it+=10000;}
    int s=0; for(int i=0;i<12;i++) s+=_mm256_extract_epi32(a[i],0); if(s==42)puts(""); j->ops=(double)it*12*32;}
  else {__m256 a[12]; for(int i=0;i<12;i++)a[i]=_mm256_set1_ps(i); __m256 w=_mm256_set1_ps(1.0f),x=_mm256_set1_ps(0.0f);
    while(!stop){ for(int r=0;r<10000;r++){
#pragma GCC unroll 12
      for(int k=0;k<12;k++) a[k]=_mm256_fmadd_ps(a[k],w,x);
      __asm__ volatile("":"+x"(w));} it+=10000;}
    float s=0; for(int i=0;i<12;i++) s+=_mm256_cvtss_f32(a[i]); if(s==42)puts(""); j->ops=(double)it*12*8;}
  return 0;}
static long long rapl(void){FILE*f=fopen("/sys/class/powercap/intel-rapl:0/energy_uj","r"); long long v=-1; if(f){if(fscanf(f,"%lld",&v)!=1)v=-1;fclose(f);} return v;}
int main(int c,char**v){
  kind=!strcmp(v[1],"dpbssd")?0:!strcmp(v[1],"dpbusd")?1:2; secs=atof(v[2]);
  int lo=0,hi=19; sscanf(v[3],"%d-%d",&lo,&hi); int n=hi-lo+1;
  job J[32]; pthread_t T[32]; long long e0=rapl(); double t0=now();
  for(int i=0;i<n;i++){J[i].cpu=lo+i; pthread_create(&T[i],0,worker,&J[i]);}
  struct timespec ts={(time_t)secs,(long)((secs-(time_t)secs)*1e9)}; nanosleep(&ts,0); stop=1;
  double P=0,E=0; for(int i=0;i<n;i++){pthread_join(T[i],0); if(J[i].cpu<8)P+=J[i].ops; else E+=J[i].ops;}
  double t=now()-t0; long long e1=rapl();
  printf("%s cpus %d-%d %.0fs: total %.2f T/s  (P %.2f, E %.2f)  power %.0f W\n",v[1],lo,hi,t,(P+E)/t/1e12,P/t/1e12,E/t/1e12, e0>=0&&e1>=0?(e1-e0)/1e6/t:-1.0);
}
