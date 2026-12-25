# qi - Qwen-Image 2.1 image engine for one machine (Core Ultra 7 265, CPU)
#
# -march=native on this host is arrowlake-s: AVX2, FMA, F16C, AVX-VNNI, AVX-VNNI-INT8,
# AVX-NE-CONVERT - and no AVX-512 (fused off). The engine's arithmetic is vpdpbusd.

# make's built-in default for CC is cc; the numbers in docs/ were taken with clang
ifeq ($(origin CC),default)
CC      := clang
endif
ARCH    ?= -march=native
OPT     ?= -O3 -fno-math-errno -fno-trapping-math -ffp-contract=fast -funroll-loops -fomit-frame-pointer
CFLAGS  += -std=gnu17 -g $(ARCH) $(OPT) -Iinclude -Isrc -pthread -Wall -Wextra -Wno-unused-parameter -Wno-format-truncation
LDFLAGS += -pthread -lm

KILLGRACE ?= 10
TO := timeout -k $(KILLGRACE)

MODELS ?= /mnt/data/data/ai-models/stablediffusion-cpp/Qwen-Image-2.1
DIT    := $(MODELS)/qwen_image_2.1_bf16.safetensors
VAE    := $(MODELS)/qwen_image_2.1_vae_bf16.safetensors
TE     := $(MODELS)/Qwen3VL-8B-Instruct-Q8_0.gguf
# a directory of reference dumps (tools/sd-dump.patch applied to stable-diffusion.cpp)
REF    ?= /tmp/qi-ref512

CORE := src/util.c src/gemm.c src/files.c
NETS := src/dit.c src/attn8.c src/vae.c src/te.c src/tok.c src/sample.c src/vision.c src/image.c src/engine.c src/preview.c
COREOBJ := $(CORE:.c=.o)
NETOBJ := $(NETS:.c=.o)
HDRS := include/qi.h src/dit.h src/attn8.h src/vae.h src/te.h src/tok.h src/sample.h src/vision.h src/image.h src/engine.h src/preview.h

BIN := bin/qi-gen bin/qi-bench-gemm bin/qi-bench-attn bin/qi-dit-check bin/qi-vae-check bin/qi-vae-enc-check bin/qi-te-check bin/qi-edit-check bin/qi-serve

.PHONY: all clean test check check-dit check-vae check-vae-enc check-te bench probe-gpu

all: $(BIN)

bin:
	mkdir -p bin

src/%.o: src/%.c $(HDRS)
	$(CC) $(CFLAGS) -c -o $@ $<

# the sampler rounds like the reference (g++ -O3 without -march: no fused multiply-adds), so the
# noise of every RNG is bit for bit the reference's
src/sample.o: CFLAGS += -ffp-contract=off

src/main.o: src/main.c $(HDRS) src/stb_image_write.h
	$(CC) $(CFLAGS) -Wno-sign-compare -Wno-missing-field-initializers -c -o $@ $<

bin/qi-gen: $(COREOBJ) $(NETOBJ) src/main.o | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

bin/qi-serve: $(COREOBJ) $(NETOBJ) src/serve.o src/http.o src/json.o src/tui.o | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

src/serve.o: src/serve.c $(HDRS) src/http.h src/json.h src/stb_image_write.h
	$(CC) $(CFLAGS) -Wno-sign-compare -Wno-missing-field-initializers -c -o $@ $<

bin/qi-bench-gemm: $(COREOBJ) bench/bench_gemm.c | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

bin/qi-bench-attn: $(COREOBJ) src/attn8.o bench/bench_attn.c | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

bin/qi-dit-check: $(COREOBJ) src/dit.o src/attn8.o bench/dit_check.c | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

bin/qi-vae-check: $(COREOBJ) src/vae.o src/sample.o bench/vae_check.c | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

bin/qi-vae-enc-check: $(COREOBJ) src/vae.o bench/vae_enc_check.c | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

bin/qi-edit-check: $(COREOBJ) $(NETOBJ) bench/edit_check.c | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

src/image.o: src/image.c $(HDRS) src/stb_image.h
	$(CC) $(CFLAGS) -Wno-sign-compare -c -o $@ $<

bin/qi-te-check: $(COREOBJ) src/te.o src/tok.o bench/te_check.c | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

bin/probe-gpu: tools/probe_gpu.c | bin
	$(CC) -O2 -o $@ $< -lOpenCL

# the only binaries that link OpenCL
bin/qi-probe-gpu-gemm: $(COREOBJ) tools/probe_gpu_gemm.c | bin
	$(CC) $(CFLAGS) -Wno-deprecated-declarations -o $@ $^ $(LDFLAGS) -lOpenCL

# the kernels against their references (no checkpoint)
test: bin/qi-bench-gemm
	$(TO) 600 ./bin/qi-bench-gemm 1

# every stage against the reference's dumps in $(REF)
check: check-te check-dit check-vae
check-te: bin/qi-te-check
	$(TO) 600 ./bin/qi-te-check $(TE) $(REF) "A red fox sitting in fresh snow, morning light" 0
check-dit: bin/qi-dit-check
	$(TO) 900 ./bin/qi-dit-check $(DIT) $(REF) 0 1
	$(TO) 900 ./bin/qi-dit-check $(DIT) $(REF) 6 7
check-vae: bin/qi-vae-check
	$(TO) 900 ./bin/qi-vae-check $(VAE) $(REF) 4 4
# the encoder against an edit run's dumps (vae.enc.in / vae.enc.dit)
check-vae-enc: bin/qi-vae-enc-check
	$(TO) 900 ./bin/qi-vae-enc-check $(VAE) $(REF)

bench: bin/qi-bench-gemm
	$(TO) 900 ./bin/qi-bench-gemm 20

probe-gpu: bin/probe-gpu
	$(TO) 120 ./bin/probe-gpu

clean:
	rm -f src/*.o $(BIN) bin/probe-gpu
