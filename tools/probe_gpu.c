/* probe_gpu - is the integrated GPU worth anything to qi on this host?
 *
 * Prints the device, then its arithmetic ceilings (register-only loops: DP4a int8, fp16
 * and fp32 FMA), and with --seconds S keeps one of them running for S seconds so that
 * qi-bench-gemm can run beside it: the question is not the GPU's rate alone but the sum
 * of both devices' rates when they share the package's power and the cores' clock.
 *
 *   cc -O2 -o bin/probe-gpu tools/probe_gpu.c -lOpenCL
 *   ./bin/probe-gpu [--kind dp4a|half|float] [--seconds S]
 */
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
#define CK(x)                                                                         \
    do {                                                                              \
        cl_int e_ = (x);                                                              \
        if (e_ != CL_SUCCESS) {                                                       \
            fprintf(stderr, "%s:%d: %s = %d\n", __FILE__, __LINE__, #x, e_);          \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

static const char *src =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "__kernel void dp4a(__global int *out, int n) {\n"
    "  int a0=get_global_id(0),a1=a0+1,a2=a0+2,a3=a0+3,a4=a0+4,a5=a0+5,a6=a0+6,a7=a0+7;\n"
    "  uint x=0x01020304u+get_global_id(0), y=0x05060708u;\n"
    "  for(int i=0;i<n;i++){\n"
    "    a0=dot_acc_sat(as_char4(x),as_char4(y),a0); a1=dot_acc_sat(as_char4(y),as_char4(x),a1);\n"
    "    a2=dot_acc_sat(as_char4(x),as_char4(x),a2); a3=dot_acc_sat(as_char4(y),as_char4(y),a3);\n"
    "    a4=dot_acc_sat(as_char4(x),as_char4(y),a4); a5=dot_acc_sat(as_char4(y),as_char4(x),a5);\n"
    "    a6=dot_acc_sat(as_char4(x),as_char4(x),a6); a7=dot_acc_sat(as_char4(y),as_char4(y),a7);\n"
    "    x+=a0&1;\n"
    "  }\n"
    "  out[get_global_id(0)]=a0+a1+a2+a3+a4+a5+a6+a7;\n"
    "}\n"
    "__kernel void hfma(__global half *out, int n) {\n"
    "  half2 a0=(half2)(get_global_id(0)*1e-6h),a1=a0+(half)1,a2=a0+(half)2,a3=a0+(half)3,a4=a0+(half)4,a5=a0+(half)5,a6=a0+(half)6,a7=a0+(half)7;\n"
    "  half2 m=(half2)(0.999h), c=(half2)(0.001h);\n"
    "  for(int i=0;i<n;i++){\n"
    "    a0=fma(a0,m,c);a1=fma(a1,m,c);a2=fma(a2,m,c);a3=fma(a3,m,c);a4=fma(a4,m,c);a5=fma(a5,m,c);a6=fma(a6,m,c);a7=fma(a7,m,c);\n"
    "  }\n"
    "  half2 s=a0+a1+a2+a3+a4+a5+a6+a7; out[get_global_id(0)]=s.x+s.y;\n"
    "}\n"
    "__kernel void ffma(__global float *out, int n) {\n"
    "  float a0=get_global_id(0)*1e-6f,a1=a0+1,a2=a0+2,a3=a0+3,a4=a0+4,a5=a0+5,a6=a0+6,a7=a0+7;\n"
    "  float m=0.999f, c=0.001f;\n"
    "  for(int i=0;i<n;i++){\n"
    "    a0=fma(a0,m,c);a1=fma(a1,m,c);a2=fma(a2,m,c);a3=fma(a3,m,c);a4=fma(a4,m,c);a5=fma(a5,m,c);a6=fma(a6,m,c);a7=fma(a7,m,c);\n"
    "  }\n"
    "  out[get_global_id(0)]=a0+a1+a2+a3+a4+a5+a6+a7;\n"
    "}\n";

int main(int argc, char **argv) {
    const char *kind = "all";
    double seconds = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--kind") && i + 1 < argc) kind = argv[++i];
        else if (!strcmp(argv[i], "--seconds") && i + 1 < argc) seconds = atof(argv[++i]);
    }
    cl_platform_id pl;
    cl_device_id dev;
    CK(clGetPlatformIDs(1, &pl, NULL));
    CK(clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &dev, NULL));
    char name[256], ver[256];
    cl_uint cu, mhz;
    cl_ulong gmem, maxalloc, lmem;
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, NULL);
    clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof ver, ver, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof mhz, &mhz, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof gmem, &gmem, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof maxalloc, &maxalloc, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof lmem, &lmem, NULL);
    printf("device: %s, driver %s, %u EUs @ %u MHz, global %.1f GiB, max alloc %.1f GiB, SLM %lu KiB\n", name, ver,
           cu, mhz, gmem / 1073741824.0, maxalloc / 1073741824.0, (unsigned long)(lmem / 1024));
    size_t extn = 0;
    clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, 0, NULL, &extn);
    char *ext = malloc(extn + 1);
    clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, extn, ext, NULL);
    printf("dpas/matrix: %s, int dot: %s, fp16: %s, usm: %s\n",
           strstr(ext, "matrix_multiply_accumulate") ? "yes" : "no",
           strstr(ext, "cl_khr_integer_dot_product") ? "yes" : "no", strstr(ext, "cl_khr_fp16") ? "yes" : "no",
           strstr(ext, "unified_shared_memory") ? "yes" : "no");

    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, NULL);
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, NULL, NULL);
    cl_int err;
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CK(err);
    if (clBuildProgram(prog, 1, &dev, "-cl-std=CL3.0", NULL, NULL) != CL_SUCCESS) {
        char log[8192];
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "%s\n", log);
        return 1;
    }
    size_t gsz = (size_t)cu * 8 * 16 * 8; /* many waves per EU */
    cl_mem out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, gsz * 4, NULL, &err);
    const char *names[3] = {"dp4a", "hfma", "ffma"};
    const double opi[3] = {8 * 4, 8 * 2, 8}; /* MAC (or FMA lanes) per iteration per work item */
    for (int k = 0; k < 3; k++) {
        if (strcmp(kind, "all") && strcmp(kind, k == 0 ? "dp4a" : k == 1 ? "half" : "float"))
            continue;
        cl_kernel kr = clCreateKernel(prog, names[k], &err);
        CK(err);
        int n = 20000;
        clSetKernelArg(kr, 0, sizeof out, &out);
        clSetKernelArg(kr, 1, sizeof n, &n);
        size_t lsz = 128;
        CK(clEnqueueNDRangeKernel(q, kr, 1, NULL, &gsz, &lsz, 0, NULL, NULL));
        clFinish(q);
        double t0 = now(), last = t0;
        long runs = 0, since = 0;
        do {
            CK(clEnqueueNDRangeKernel(q, kr, 1, NULL, &gsz, &lsz, 0, NULL, NULL));
            clFinish(q);
            runs++;
            since++;
            double t = now();
            if (seconds > 0 && t - last >= 5) {
                printf("  %s: %.2f T/s over the last %.1f s\n", names[k], since * gsz * (double)n * opi[k] / (t - last) / 1e12, t - last);
                fflush(stdout);
                last = t;
                since = 0;
            }
        } while (now() - t0 < (seconds > 0 ? seconds : 1.0));
        double dt = now() - t0;
        printf("%s: %.2f T%s/s\n", names[k], runs * gsz * (double)n * opi[k] / dt / 1e12, k == 0 ? "MAC" : "FMA");
        clReleaseKernel(kr);
    }
    return 0;
}
