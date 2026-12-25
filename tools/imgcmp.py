#!/usr/bin/env python3
"""Compare images pairwise: PSNR and SSIM (luma, 8x8 windows), and optionally a side-by-side.

  python3 -I tools/imgcmp.py a.png b.png [c.png ...] [--strip out.png]

Every pair is printed, so with (reference, qi-exact, qi-int8) the question "is qi's default as far
from exact as the reference is" can be read off directly.
"""
import sys
import numpy as np
from PIL import Image


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)


def psnr(a, b):
    mse = ((a - b) ** 2).mean()
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b, w=8):
    ya = a @ [0.299, 0.587, 0.114]
    yb = b @ [0.299, 0.587, 0.114]
    h, wd = (ya.shape[0] // w) * w, (ya.shape[1] // w) * w
    A = ya[:h, :wd].reshape(h // w, w, wd // w, w).transpose(0, 2, 1, 3).reshape(-1, w * w)
    B = yb[:h, :wd].reshape(h // w, w, wd // w, w).transpose(0, 2, 1, 3).reshape(-1, w * w)
    ma, mb = A.mean(1), B.mean(1)
    va, vb = A.var(1), B.var(1)
    cov = ((A - ma[:, None]) * (B - mb[:, None])).mean(1)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return float(s.mean())


def main():
    args = sys.argv[1:]
    strip = None
    if "--strip" in args:
        i = args.index("--strip")
        strip = args[i + 1]
        del args[i : i + 2]
    imgs = [load(p) for p in args]
    for i in range(len(args)):
        for j in range(i + 1, len(args)):
            print(f"{args[i]}  vs  {args[j]}:  PSNR {psnr(imgs[i], imgs[j]):6.2f} dB   SSIM {ssim(imgs[i], imgs[j]):.4f}")
    if strip:
        Image.fromarray(np.concatenate(imgs, 1).astype(np.uint8)).save(strip)


if __name__ == "__main__":
    main()
