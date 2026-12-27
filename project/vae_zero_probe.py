"""What colour does the VAE decode from a zero latent?

Hypothesis under test (never actually verified, only inferred):
the diffusion model renders the background grey because its latent there is near 0,
and the SD VAE decodes latent≈0 to mid-grey rather than white.

This measures it directly: decode a range of synthetic latents plus real ones encoded
from target images, and report the resulting CIELAB values.

    python vae_zero_probe.py
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

import vsdata
from color_calibrate import rgb_to_lab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sd", default="/root/autodl-tmp/models/sd15")
    p.add_argument("--vae-decode", default="/root/autodl-tmp/models/vae-ft-mse")
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--out", default="/root/autodl-tmp/runs/vae_probe")
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--n-real", type=int, default=4)
    args = p.parse_args()

    from diffusers import AutoencoderKL

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  (this works fine on CPU)")

    vaes = {}
    vaes["sd15 (original)"] = AutoencoderKL.from_pretrained(
        args.sd, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
    if args.vae_decode and os.path.isdir(args.vae_decode):
        vaes["ft-mse"] = AutoencoderKL.from_pretrained(
            args.vae_decode, torch_dtype=torch.float32).to(device).eval()

    os.makedirs(args.out, exist_ok=True)
    lat_hw = args.res // 8

    def decode(vae, lat):
        with torch.no_grad():
            img = vae.decode(lat.to(device, torch.float32) / vae.config.scaling_factor).sample
        img = ((img.float() + 1) / 2).clamp(0, 1)
        return (img[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

    probes = [("zero (0.0)", 0.0), ("+0.5", 0.5), ("-0.5", -0.5),
              ("+1.0", 1.0), ("-1.0", -1.0), ("+2.0", 2.0), ("-2.0", -2.0)]

    print(f"\n{'latent value':16s} " + "".join(f"{n:>22s}" for n in vaes))
    print(f"{'':16s} " + "".join(f"{'L / a / b':>22s}" for _ in vaes))
    for name, val in probes:
        lat = torch.full((1, 4, lat_hw, lat_hw), val, dtype=torch.float32)
        cells = []
        for vname, vae in vaes.items():
            img = decode(vae, lat)
            lab = rgb_to_lab(img.astype(np.float64))
            L, A, B = lab[..., 0].mean(), lab[..., 1].mean(), lab[..., 2].mean()
            cells.append(f"{L:6.2f} /{A:5.2f} /{B:6.2f}")
            if name.startswith("zero"):
                Image.fromarray(img).save(
                    os.path.join(args.out, f"zero_{vname.split()[0]}.png"))
        print(f"{name:16s} " + "".join(f"{c:>22s}" for c in cells))

    # real images, to see where the target's own background lands in latent space
    print(f"\n--- latents encoded from real targets ({args.n_real} images) ---")
    rows = vsdata.read_manifest(args.root, args.pairs, "test")[:args.n_real]
    vae0 = vaes["sd15 (original)"]
    for r in rows:
        b = vsdata.load_b(r["b_path"])
        H, W = b.shape[:2]
        y, x = (H - args.res) // 2, (W - args.res) // 2
        crop = b[y:y + args.res, x:x + args.res]
        t = torch.from_numpy((crop / 127.5 - 1).transpose(2, 0, 1)[None]).to(device, torch.float32)
        with torch.no_grad():
            lat = vae0.encode(t).latent_dist.mode() * vae0.config.scaling_factor
        lab_gt = rgb_to_lab(crop.astype(np.float64))
        ch = np.sqrt(lab_gt[..., 1] ** 2 + lab_gt[..., 2] ** 2)
        bg = ch <= 8.0
        # latent magnitude inside the background region (downsample the mask by 8)
        m = torch.from_numpy(bg.astype(np.float32))[None, None].to(device)
        m = torch.nn.functional.avg_pool2d(m, 8)
        mlat = (m > 0.5)[0, 0]
        if not bool(mlat.any()):
            continue
        vals = lat[0][:, mlat]
        print(f"{r['name']:14s} bg latent mean={vals.mean().item():+.4f} "
              f"|abs|={vals.abs().mean().item():.4f}  "
              f"gt bg L={lab_gt[..., 0][bg].mean():.2f}")

    print("\nInterpretation: if 'zero' decodes to L well below 89.5 (the measured target")
    print("background), the grey-cast hypothesis is confirmed. Check whether the real")
    print("background latents sit near 0 — if they do NOT, the cause lies elsewhere.")


if __name__ == "__main__":
    main()