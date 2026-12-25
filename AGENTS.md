# qi: instructions for agents

qi is a CPU image engine for **Qwen-Image 2.1** (`qwen_image_2.1_bf16.safetensors`, its VAE, and
the Qwen3-VL-8B Q8_0 text encoder), hand-tuned to one machine: Core Ultra 7 265 (8 Lion Cove +
12 Skymont cores, AVX2 + AVX-VNNI + AVX-VNNI-INT8, no AVX-512), 128 GB DDR5. It is a sibling of
github.com/haschka/{qe,qe2,me} (local copies in ~/qe, ~/qe2, ~/me): same rules, its own names.

Where things are: `src/gemm.c` the int8 matrix product (and the fp32/Q8_0 ones), `src/attn8.c`
the int8 flash attention, `src/dit.c` the transformer (prefix with image segments), `src/vae.c`
the decoder and encoder, `src/te.c` + `src/tok.c` the text encoder (with images, M-RoPE,
deepstack) and tokenizer, `src/vision.c` the Qwen3-VL vision tower, `src/image.c` picture
loading and the reference's resize, `src/sample.c` RNGs, schedules and the 21 samplers,
`src/engine.c` one request end to end (txt2img, edit, img2img, mask, hires), `src/preview.c` the
latent preview, `src/serve.c` + `src/http.c` + `src/json.c` qi-serve, `src/tui.c` its panel,
`src/main.c` qi-gen. Measured decisions are in `docs/ideas.md`. The interface is a separate
program, pinsel (its own repository), which only talks HTTP.

## Names

Nothing qi produces may share a name with qe, qe2 or me: binaries are `bin/qi-*`, env vars
`QI_*`, log lines start with `qi:`, temp files are `/tmp/qi-*`.

## 0. The bar

**Quality: the model at its own precision.** The reference is stable-diffusion.cpp
(`tools/sd-dump.base`) with `tools/sd-dump.patch`, which dumps every stage (token ids, each DiT
call's inputs and output, the VAE's input and output) under `SD_DUMP_DIR`. Every stage of qi is
checked against those dumps (`make check REF=dir`), and an arithmetic change is priced on whole
images (reference vs qi exact vs qi default), not only on one call's rel-rms. The reference's own
arithmetic (bf16/f16 activations, Q8_0 activations in the text encoder) is the yardstick for how
much noise is "the model".

**Then speed**, against the reference on the same files and host, never with both resident.

## 1. Never measure while something else runs

The reference takes 60 s a step at 512x512 on all 20 cores; anything heavy beside it (or beside
a qi timing) makes both numbers fiction. Check `uptime` first. The disk load is never timed.

## 2. Seeds are the reference's

`qi_randn` is the reference's default RNG (Philox, torch-CUDA compatible): the same seed gives
the same noise, so a qi image and an sd-cli image of the same seed are comparable pixel for pixel.

## 3. Control tokens are found by name

The chat markers of the text encoder's template are looked up in the GGUF vocabulary at run time;
user prompts are encoded with special-token matching off.

## Commands

```sh
make all
make test                 # int8 GEMM (plain, GLU, gated) against the scalar reference
make check REF=<dumpdir>  # text encoder, DiT (t=1000 and t=20), VAE against the reference
make bench                # GEMM rates at the DiT's shapes
bin/qi-bench-attn         # int8 attention at 1024x1024's shape: rate and accuracy
bin/qi-gen -p "..." -s 42 -o out.png      # the maker's defaults: 1024x1024, 40 steps, cfg 1
bin/qi-serve --port 7860            # WebUI + OpenAI images APIs, panel on a terminal
bin/qi-edit-check MODELS REF ref.png "prompt" W H   # the editing path against an edit run's dumps
bin/qi-vae-enc-check VAE REF        # the VAE encoder
```

Debug switches: `QI_EXACT=1` (fp32 DiT), `QI_ATTN8=0`, `QI_ATTN_CMP=1`, `QI_NOFUSE=1`,
`QI_ROTATE=0`, `QI_VAE_F32=all|digits`, `QI_VAE_ENC_F32=...`, `QI_EXACT_LIN=q,k,...`,
`QI_CTX_FROM=dumpdir`, `QI_DUMP_DIR=dir`, `QI_REPLAY=dumpdir`, `QI_TE_Q8ACT=1`, `QI_VIS_Q8ACT=1`.
Never kill processes by name on this machine (`pkill xterm` would close the user's terminals):
stop what you started by PID.
