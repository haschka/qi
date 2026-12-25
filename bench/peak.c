/* Register-only peak of the arithmetic a DiT GEMM can use, per core class.
   ./peak <cpu>  (one thread pinned)   ./peak all  (one thread per cpu) */
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
#define N 200000000L
static volatile int sink;
static double run_dpbssd(void){
  __m256i a[12]; for(int i=0;i<12;i++)a[i]=_mm256_set1_epi32(i);
  __m256i w=_mm256_set1_epi8(3),x=_mm256_set1_epi8(5);
  double t=now();
  for(long i=0;i<N/12;i++){
#pragma GCC unroll 12
    for(int j=0;j<12;j++) a[j]=_mm256_dpbssd_epi32(a[j],w,x);
    __asm__ volatile("":"+x"(w));
  }
  t=now()-t; int s=0; for(int i=0;i<12;i++) s+=_mm256_extract_epi32(a[i],0); sink=s;
  return (double)(N/12)*12*32/t; /* MAC/s */
}
static double run_dpbusd(void){
  __m256i a[12]; for(int i=0;i<12;i++)a[i]=_mm256_set1_epi32(i);
  __m256i w=_mm256_set1_epi8(3),x=_mm256_set1_epi8(5);
  double t=now();
  for(long i=0;i<N/12;i++){
#pragma GCC unroll 12
    for(int j=0;j<12;j++) a[j]=_mm256_dpbusd_avx_epi32(a[j],w,x);
    __asm__ volatile("":"+x"(w));
  }
  t=now()-t; int s=0; for(int i=0;i<12;i++) s+=_mm256_extract_epi32(a[i],0); sink=s;
  return (double)(N/12)*12*32/t;
}
static double run_fma(void){
  __m256 a[12]; for(int i=0;i<12;i++)a[i]=_mm256_set1_ps(i);
  __m256 w=_mm256_set1_ps(1.0001f),x=_mm256_set1_ps(0.9999f);
  double t=now();
  for(long i=0;i<N/12;i++){
#pragma GCC unroll 12
    for(int j=0;j<12;j++) a[j]=_mm256_fmadd_ps(a[j],w,x);
    __asm__ volatile("":"+x"(w));
  }
  t=now()-t; float s=0; for(int i=0;i<12;i++) s+=_mm256_cvtss_f32(a[i]); sink=(int)s;
  return (double)(N/12)*12*8/t; /* FMA/s */
}
typedef struct {int cpu; double r[3];} job;
static void *worker(void *p){job*j=p;cpu_set_t s;CPU_ZERO(&s);CPU_SET(j->cpu,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  j->r[0]=run_dpbssd(); j->r[1]=run_dpbusd(); j->r[2]=run_fma(); return 0;}
int main(int c,char**v){
  int all = c>1 && !strcmp(v[1],"all"); int n = all?20:1;
  job J[20]; pthread_t T[20];
  for(int i=0;i<n;i++){J[i].cpu= all?i:(c>1?atoi(v[1]):0); pthread_create(&T[i],0,worker,&J[i]);}
  double s[3]={0};
  for(int i=0;i<n;i++){pthread_join(T[i],0); for(int k=0;k<3;k++) s[k]+=J[i].r[k];
    if(!all||i==0||i==8) printf("cpu %2d: dpbssd %.0f GMAC/s  dpbusd %.0f GMAC/s  fma %.0f GFMA/s\n",J[i].cpu,J[i].r[0]/1e9,J[i].r[1]/1e9,J[i].r[2]/1e9);}
  if(all) printf("sum of 20 (concurrent, but phases not aligned): dpbssd %.2f TMAC/s dpbusd %.2f fma %.2f TFMA/s\n",s[0]/1e12,s[1]/1e12,s[2]/1e12);
}
