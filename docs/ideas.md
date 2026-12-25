# qi - measured decisions and what is next

Every row here was measured on this host (Core Ultra 7 265, 20 cores, 125 GB, PL1 125 W) with
nothing else heavy running, unless it says otherwise. "rel-rms" is ||ours - ref|| / ||ref|| over a
tensor; the reference is stable-diffusion.cpp 43c763e (tools/sd-dump.base) on the same files.

## 1. The machine

| what | measured |
|---|---|
| vpdpbusd, register-only, all 20 cores, 60 s | 4.82 TMAC/s (P 2.44 + E 2.38) |
| fp32 FMA, all cores | 0.94 TFMA/s |
| E-core vpdpbssd (signed x signed) | about half its vpdpbusd rate: the engine never uses it |
| qi_gemm at the DiT's shapes (T = 4096) | 3.97 (qkv/out), 3.86 (gate_up), 3.76 (mlp.out) TMAC/s: 80 % of the register peak |

## 2. The iGPU (asked for: "use whatever there is")

Arrow Lake-S Graphics, 64 EUs @ 1.95 GHz, OpenCL 3.0 and Level Zero 1.32, USM, **no DPAS/XMX**.
`tools/probe_gpu.c`: DP4a 2.31 TMAC/s, fp32 0.94 TFLOPS, fp16 (half2) 0.71.

Co-run (CPU GEMM bench beside a GPU DP4a loop): CPU 3.83 → 2.76-2.97 TMAC/s (cores ~3.4 GHz, dips
to 2.0), GPU unchanged at 2.30. At 65 W (qe's probe, 2026-11) the CPU lost >50 %; at 125 W it
loses ~25 %. **The GPU pays only if a real DP4a GEMM there beats ~1 TMAC/s** (what the CPU loses).
Dense GEMM without matrix engines typically reaches 50-70 % of DP4a peak → expected net gain
10-20 % on the DiT's matrix products.

**Built and measured (`tools/probe_gpu_gemm.c`, `bin/qi-probe-gpu-gemm`):** an OpenCL kernel over
the CPU's own packed int8 panels and quantized activations, zero-copy (`CL_MEM_USE_HOST_PTR`),
**bit-identical** to `qi_gemm` (rel-rms 0). Rates at T = 4096:

| kernel | GPU alone | CPU + GPU, rows split by rate |
|---|---|---|
| v1: 64x64 group tile, 4x4 per work-item, W and A in SLM | 0.24-0.28 TMAC/s (12 % of DP4a peak) | 0.90-1.06x CPU |
| v2: one 8-row panel x 4 tokens per work-item, SIMD16 | 0.09-0.10 | 1.0x |
| v3: v2 + bank-conflict-free SLM + SIMD8 + unroll hints | 0.09-0.10 | 1.0x |

**Parked.** The bar is ~1 TMAC/s (what the CPU loses to the shared power budget). v2/v3 not moving
at all says the compiler is spilling or serialising, not that SLM is the limit: the next step is
reading IGC's ISA dump (`IGC_ShaderDumpEnable=1`), then subgroup block reads
(`intel_sub_group_block_read`) for both operands, before any more blind variants.

## 3. Precision, stage by stage (512x512 dumps, 4 steps, cfg 4)

| stage | arithmetic | vs reference |
|---|---|---|
| noise (Philox) / sigmas / Euler+cfg | exact | 1e-6 / exact / 6e-8 |
| text encoder | fp32 on Q8_0 weights | 3.7 % (16 % on the 9-token negative); with ggml's Q8_0 activation rounding imitated 3.1 % / 5.6 %: the reference's own arithmetic |
| DiT call, exact fp32 | bf16 weights | 0.36 % (t=1000), 0.97 % (t=20) - the reference's bf16 activations |
| DiT call, int8, no rotation | | 1.3 % / 5.3 % |
| DiT call, int8, Hadamard-rotated 256-blocks | | 0.81 % / 2.5 % |
| + int8 attention, first version | | 1.35 % / 3.2 % (layer 0: 5.8 %) |
| + V scales per key block, Q/K rotated | | layer 0 still 5.7 %: an attention sink in the text prefix |
| + prefix keys in fp32 (scores shifted by q.mu) | | **0.72 % / 2.6 %**, layer error 0.2-1 % |
| VAE all int8 | | 47.3 dB, worst pixel 0.65 |
| VAE stages 0-3 fp32 (default) | | **61.7 dB, worst 0.014** |
| VAE all fp32 | | 78.4 dB |

**Whole images** (512x512, 20 steps, cfg 4, seed 7, lighthouse prompt; `tools/imgcmp.py`):

| pair | PSNR | SSIM |
|---|---|---|
| reference vs qi exact (reference's conditioning) | 44.0 dB | 0.997 |
| qi exact, own vs reference conditioning (fp32 vs ggml's Q8_0-activation text encoder) | **34.5 dB** | 0.991 |
| qi exact vs qi int8 (reference conditioning) | **34.9 dB** | 0.989 |
| qi exact vs qi int8 (own conditioning) | 40.4 dB | 0.994 |
| reference vs qi default, every stage its own | 32.6 dB | 0.984 |

Same picture in all of them; the differences are fine texture (foam). The reference's own
text-encoder arithmetic moves the image as far as qi's int8 DiT does: int8 is inside the model's
numerical noise as the reference itself defines it. Attribution (one stage exact, vs qi exact):

| stage made exact | PSNR vs exact |
|---|---|
| none | 34.9 dB |
| attention (fp32) | 34.9 - int8 attention costs nothing |
| VAE (all fp32) | 35.0 - nothing |
| q/k/v/o products | 37.9 |
| MLP products | 39.0 |

No single cheap layer: the rest is spread over every DiT product. The tighter option is int16
activations (vpdpwssd, half the int8 rate) - a "precise" mode at roughly 1.7x the step time
instead of the exact path's 5x.

## 4. Speed (512x512, cfg 4, 1024 image tokens per pass, two passes)

| | step | |
|---|---|---|
| reference (sd-cli -t 20 --fa) | 60.6 s | |
| qi, int8 GEMM, fp32 attention | 6.43 s | 9.4x |
| qi, int8 GEMM + int8 attention | 4.72 s (GEMM 3.9, attention 0.47) | 12.8x |
| VAE 512x512 | 10.0 s → 2.65 s | 3.8x |
| qi, fused (SwiGLU epilogue, gated residual epilogue, LN→quant) | 4.84 s | no gain at 512 |

1024x1024, cfg 4 (8192 image tokens per step): **21.2 s/step** (GEMM incl. quantization/norms
15.8-17.1 s ≈ 3.4 TMAC/s, attention 3.9-4.2 s), VAE 11.9 s, text 1.5 s.
`qi-bench-attn` at that shape: 59 ms a call, 2.33 TMAC/s (prep 11 ms, sweep 47 ms).

## 5. Next, in order

1. The step's GEMM share runs at ~3.4 TMAC/s in the pipeline against 3.9 in the bench: find
   the 15 % (quantization passes, norms, the K=12288 tile sizes).
2. Attention prep (11 of 59 ms) and the softmax share of the sweep.
3. int16-activation "precise" mode (§3).
4. The iGPU GEMM (§2), with the ISA in hand.
5. VAE: int16 (vpdpwssd) for the stages now in fp32 - 2x the fp32 rate at ~15-bit precision.
6. A server and a panel, like qe/me.

## 6. img2img, inpainting masks, hires fix (ported from the reference's DGL templates)

What the reference does for this model (flow, not an inpaint model, 64-channel latent, `{2,64,4}` geometry):
- **init**: `fit_canvas` = the largest centered crop of the target's aspect (integer floors), byte "nearest"
  (index o*in/out) to W x H, RGBA [0,1] -> VAE (posterior mean: the Wan-type VAE ignores the encode RNG).
  Sigmas: `slice_sigmas_by_strength` keeps the last min(floor(steps*strength)+1, steps) steps. Start =
  base*(1-s0) + noise*s0 (fresh RNG of the seed, the same noise as txt2img).
- **mask**: luma loaded as 1 channel ((77r+150g+29b)>>8), fitted with byte "nearest_exact", >= 0.5 (>= 128),
  max-pooled 16x16 -> mask_latent. The sampler blends each guided prediction: pred*m + base*(1-m) (not the
  uncond prediction of the CFG++ samplers, not the input). No concat conditioning, no 3x3 dilation (those are
  inpaint-model only). `--mask-invert` is qi's (sd-cli has none): 255-luma before the threshold.
- **hires**: target = round(W*scale) (or --hires-width/height) aligned to 32 (nearest, ties up). Latent modes
  interpolate the first pass's latent (bilinear/nearest/nearest_exact/bicubic, antialiased variants); lanczos
  and nearest decode to [0,1] (clamped), resize the pixels, encode again. Schedule: steps2/strength scheduler
  steps (+1 if that equals steps2 and strength < 1) on the target's sequence length, last steps2+1 kept. Noise
  and sampler RNG restart from the seed. The mask follows as nearest_max to the target latent.
- Progress counts steps over both passes (h/w of the latent change with the pass).

Verification (256x256, cfg 4, seed 7, 6 steps, reference's conditioning):

| check | result |
|---|---|
| fit_canvas, mask_latent, nearest_max up/down, bilinear, bicubic, antialiased bilinear, nearest_exact, lanczos vs the reference's own ops (sd-cli -M dgl) | bit-exact (needs no FMA: those functions are compiled with target("no-fma")) |
| inpainting (strength 0.8 + mask), qi's sampler path on the reference's DiT outputs (QI_REPLAY, QI_BASE_FROM) | t exact in all 10 calls, x0 bit-exact, max x rel-rms 1.3e-7; picture 52.8 dB (VAE decode only) |
| inpainting, qi exact (its own VAE encode and DiT) | init latent 1.0e-3, t exact, x0 1.8e-4, x 0.4 % / 0.8 % / 4.2 % / 4.4 % over the steps; picture 27.4 dB vs the reference (the repainted region, 5 steps from strength 0.8) |
