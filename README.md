# qi

![qi: about 12 times faster than stable-diffusion.cpp per step and per picture, Qwen-Image 2.1 on one CPU](marketing.svg)

**A CPU-only image engine for Qwen-Image 2.1, hand-tuned to one machine: an Intel Core Ultra 7
265 (8 Lion Cove + 12 Skymont cores, AVX2 + AVX-VNNI + AVX-VNNI-INT8, no AVX-512) with 128 GB
of DDR5 and no GPU in the picture.**

qi is a sibling of [qe](https://github.com/haschka/qe), [qe2](https://github.com/haschka/qe2)
and [me](https://github.com/haschka/me), for pictures instead of text: the safetensors and GGUF
readers, the int8 kernels, the four networks (the Qwen3-VL text encoder and vision tower, the
diffusion transformer, the VAE), the 21 samplers, the server and its panel are all in this tree.
It links `libpthread` and `libm`. No libggml, no CUDA/Vulkan/OpenCL in the engine.

The picture side is [pinsel](https://github.com/haschka/pinsel), an X11 window that speaks the
same API (and any other WebUI-style server's).

## The numbers

Measured on this host, the same model files, never resident beside each other. The reference
is [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) at the commit in
`tools/sd-dump.base`, built here with `-DGGML_NATIVE=ON`, run with `-t 20 --fa`.

| | qi | stable-diffusion.cpp | |
|---|---|---|---|
| **one sampling step, 1024 x 1024, cfg on** | **21.2 s** | 256 s | **12.1x** |
| one sampling step, 512 x 512, cfg on | 4.7 s | 60.6 s | 12.8x |
| **one picture, 512 x 512, 20 steps, cfg 4** | **103 s** | 1,221 s | **11.9x** |
| VAE decode, 1024 x 1024 | 11.9 s | 40.6 s | 3.4x |
| VAE encode (edit references), 512 x 512 | 0.9 s | 2.4-2.7 s | ~3x |

A 1024 x 1024 picture of 20 steps is about 7 minutes here, against about 86 for the reference.
The text encoder is the one part that is not faster (~0.7 s a prompt, fp32 on purpose).

Where a 1024 x 1024 step goes: the DiT's matrix products 16-17 s (~57 TMAC in int8 at
3.4-3.9 TMAC/s, the machine's VNNI peak being 4.8), attention 3.9-4.2 s (int8, 2.3 TMAC/s).

## Quality

Held against the reference's own dumps of every stage (`tools/sd-dump.patch`), and where the
reference is itself in doubt, against the official implementation:

- **The vision tower** matches the official transformers Qwen3-VL code to **0.006 %** with the
  same weights; stable-diffusion.cpp is 12.9 % away from it (its f16/int8 arithmetic).
- **Token ids** identical; **noise** bit-identical for a seed (all three of the reference's
  RNGs); **samplers** bit-identical when fed the reference's model outputs (21 methods,
  16 schedules); **resizes, crops, masks** bit-identical.
- **The DiT** runs in int8 with Hadamard-rotated scale blocks and int8 attention (the text
  prefix, where an attention sink lives, in fp32). On whole pictures the int8 default is as far
  from qi's exact fp32 mode (34.9 dB) as the reference's own text-encoder rounding moves the
  picture (34.5 dB): the model at its own precision. `QI_EXACT=1` is the fp32 path.
- **The VAE** decodes at 61.7 dB from the reference (worst pixel under 2 levels) with its
  first stages in fp32; the encoder is within 0.15 % of it.

The measured decisions are in [docs/ideas.md](docs/ideas.md).

## What it does

Everything stable-diffusion.cpp does with this model:

- **Text to picture** at any size (multiples of 16 up to 4096), negative prompt, cfg, steps,
  seed, batch (seeds counting up), the system prompt of the text encoder.
- **Editing** with up to 10 reference pictures (the maker's limit) (the vision tower and the VAE encoder, as the
  model was trained). Each reference costs about its pixels / 256 tokens of key/value cache,
  1 MiB a token, in the prompt and again in the negative: qi refuses a request above 32768
  such tokens (32 GiB): at 1024 x 1024 that is seven references without guidance (the
  default) and three with it.
- **img2img** (init picture and strength) and **inpainting** (a mask), **hires fix** (latent or
  pixel upscalers, second pass at its own steps and strength).
- **All 21 samplers and 16 schedules** of the reference (euler, euler_a, heun, dpm2,
  dpm++2s_a, dpm++2m, dpm++2mv2, ipndm, ipndm_v, lcm, ddim_trailing, tcd, res_multistep,
  res_2s, er_sde, euler_cfg_pp, euler_a_cfg_pp, euler_ge, dpm++2m_sde, dpm++2m_sde_bt, lms;
  discrete, karras, exponential, gits, sgm_uniform, simple, smoothstep, kl_optimal, lcm,
  bong_tangent, ltx2, logit_normal, flux, flux2, beta, llada_image), eta, flow shift, explicit
  sigmas, the three RNGs.

## Running it

The defaults are the model maker's pipeline (diffusers' `QwenImage21Pipeline`): **40 steps,
no guidance (cfg 1), 1024 x 1024**, euler on the dynamically shifted schedule, and an edit
without a size takes its last reference's shape at 1 MP. Without guidance a step is one pass
of the model, half the time of a guided one; a negative prompt needs cfg above 1.

```sh
make all
bin/qi-gen -p "A lighthouse on a rocky coast at sunset" -s 7 -o out.png             # the maker's defaults
bin/qi-gen -p "Turn it into a winter night" -r photo.png -o edit.png         # edit
bin/qi-gen -p "..." -i photo.png --strength 0.6 [--mask mask.png] -o out.png  # img2img, inpainting
bin/qi-gen -p "..." --hires --hires-scale 2 -o out.png                        # hires fix
bin/qi-gen --help                                                             # everything else
```

The models directory (`--models DIR` or `QI_MODELS`) holds `qwen_image_2.1_bf16.safetensors`,
`qwen_image_2.1_vae_bf16.safetensors`, `Qwen3VL-8B-Instruct-Q8_0.gguf` and, for editing,
`mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf`.

## The server

```sh
bin/qi-serve [--host 127.0.0.1] [--port 7860] [--models DIR] [--ui auto|on|off]
```

Every weight is resident before the port opens. One picture is made at a time (a step needs
every core); the others wait their turn.

| API | endpoints |
|---|---|
| Stable Diffusion WebUI | `POST /sdapi/v1/txt2img`, `/img2img`, `/interrupt`; `GET /sdapi/v1/progress` (with a live preview of each step), `/samplers`, `/schedulers`, `/sd-models`, `/options` |
| OpenAI images | `POST /v1/images/generations` (JSON), `/v1/images/edits` (multipart); `GET /v1/models` |
| qi | `GET /qi/v1/capabilities`: this model's options, limits and defaults |

Edit references are `extra_images` (base64), as stable-diffusion.cpp's sd-server names them,
so a client of either server works with both; WebUI sampler names (`Euler a`, `DPM++ 2M`, ...)
are understood. Pictures come back as PNG with a WebUI-style `parameters` text chunk.

On a terminal the server draws a panel: the request, its phase, the step bar with seconds a
step and the time left, the trend of the last steps, the queue, and the finished requests.

## How it is fast

- **The matrix products are int8.** Weights in panels of eight rows, four `k` per 32-byte step,
  so a 4-byte broadcast of the activations against one load gives eight rows' dot products in
  one `vpdpbusd`, with no horizontal sums; the float work happens once per 256 of `K`. Every
  256-block of weights and activations is multiplied by the same randomized Hadamard matrix
  before rounding, which spreads outlier channels and halves the error for free.
- **Attention is int8 too**, as flash attention with K smoothed by its mean, Q/K rotated, P
  quantized against each key block's largest value and V per channel per block; the text
  prefix's keys (an attention sink) are done exactly.
- **The prompt is read once.** Its tokens are modulated with t = 0 at every step, so their keys
  and values in every layer are computed once and reused by all steps.
- **Both guidance passes are one pass**: the conditional and unconditional image tokens go
  through the same matrix products.
- **Work is handed out from a cursor**, not in equal slices, so the eight fast cores take more.
- **Fused epilogues**: SwiGLU and the gated residuals happen in the product's epilogue, and the
  layer norm writes the quantized activations directly.

What was tried and parked is in docs/ideas.md - among it the integrated GPU (DP4a, zero-copy
on the same panels, bit-identical, but slower than what it costs the cores' clock).

## Checking it

```sh
make test                 # the int8 kernels against their scalar references
make check REF=<dumps>    # text encoder, DiT, VAE against the reference's dumps
make bench                # the product's rate at the DiT's shapes
bin/qi-bench-attn         # int8 attention at 1024 x 1024: rate and accuracy
```

## License

MIT.
