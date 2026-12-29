"""Hands-on step 1: see the forward diffusion process on YOUR OWN images.

No torch, no GPU. Run:
    python demo_forward.py
Produces  docs/forward_demo.png  and prints the alpha-bar table.
"""
import os

import numpy as np
from PIL import Image, ImageDraw

DATA = r"D:\AIGC\paired_virtual_staining"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "forward_demo.png")

# two contrasting samples: one cell-rich field, one nearly blank
SAMPLES = [
    ("86_2_2.jpg", "train/A/86_2_2.jpg"),
    ("10_1_1.jpg", "train/A/10_1_1.jpg"),
]
STEPS = [0, 100, 250, 400, 550, 700, 850, 1000]
T = 1000


def beta_linear(t_max=T, b0=1e-4, b1=2e-2):
    return np.linspace(b0, b1, t_max)


def alpha_bar(betas):
    return np.cumprod(1.0 - betas)


def load_normalised_from_array(g, lo=180.0, hi=235.0):
    """Same fixed-window contrast stretch used by the training pipeline."""
    return np.clip((g - lo) / (hi - lo), 0.0, 1.0)


def main():
    betas = beta_linear()
    ab = alpha_bar(betas)

    print("t     alpha_bar   sqrt(ab)   sqrt(1-ab)   signal share")
    for t in STEPS:
        a = ab[t - 1] if t > 0 else 1.0
        print(f"{t:4d}  {a:9.4f}  {np.sqrt(a):8.4f}  {np.sqrt(1-a):10.4f}  {a*100:9.1f}%")

    rng = np.random.default_rng(0)
    W = 200
    cols = len(STEPS)
    rows = len(SAMPLES)
    pad = 22
    canvas = Image.new("RGB", (W * cols, (W + pad) * rows), "white")
    d = ImageDraw.Draw(canvas)

    for r, (label, rel) in enumerate(SAMPLES):
        path = os.path.join(DATA, rel.replace("/", os.sep))
        img = Image.open(path).convert("L").resize((W, W), Image.LANCZOS)
        x0 = load_normalised_from_array(np.asarray(img, dtype=np.float32))
        noise = rng.standard_normal(x0.shape).astype(np.float32)
        y = r * (W + pad)
        for c, t in enumerate(STEPS):
            a = ab[t - 1] if t > 0 else 1.0
            xt = np.sqrt(a) * x0 + np.sqrt(1.0 - a) * noise
            xt = np.clip(xt, 0, 1)
            canvas.paste(Image.fromarray((xt * 255).astype(np.uint8)), (c * W, y + pad))
            if r == 0:
                d.text((c * W + 3, y + 4), f"t={t}  a_bar={a:.3f}", fill="black")
        d.text((3, y + pad + 3), label, fill="yellow")

    canvas.save(OUT)
    print("saved", OUT, canvas.size)


if __name__ == "__main__":
    main()
