"""Score pix2pix on FULL images with the same metrics used for the diffusion model.

The diffusion model now has full-image numbers (infer_full.py); until pix2pix is scored
the same way, the two are not comparable. This runs pix2pix on 1150x900 inputs directly
(its generator is fully convolutional, so no tiling is needed for inference) and reports
the identical metric set.

    python eval_pix2pix_full.py --ckpt /root/autodl-tmp/runs/pix2pix_v2/best.pt \
        --out /root/autodl-tmp/runs/pix2pix_v2/eval_full
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image

import metrics
import models
import vsdata
from color_calibrate import rgb_to_lab
from eval_extra import dice, stain_mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--ckpt", default="/root/autodl-tmp/runs/pix2pix_v2/best.pt")
    p.add_argument("--out", default="/root/autodl-tmp/runs/pix2pix_v2/eval_full")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device)
    targs = ckpt.get("args", {}) or {}
    G = models.build_generator(base=targs.get("base", 64),
                               norm=targs.get("norm", "instance")).to(device).eval()
    G.load_state_dict(ckpt["G"])
    print(f"loaded {args.ckpt} (epoch {ckpt.get('epoch')}), device={device}")

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(os.path.join(args.out, "pred"), exist_ok=True)

    recs = []
    for r in rows:
        a = vsdata.load_a(r["a_path"])
        gt = vsdata.load_b(r["b_path"]).round().astype(np.uint8)
        H, W = a.shape[:2]
        # the generator has 4 stride-2 downsamplings and needs every intermediate size to be
        # even, so pad to a multiple of 16 (900->912, 1150->1152) and crop back
        ph, pw = (-H) % 16, (-W) % 16
        a_in = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="reflect") if (ph or pw) else a
        t = torch.from_numpy((a_in / 127.5 - 1).astype(np.float32)).permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            out = G(t)
        pred = (((out[0].permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5)
                .clip(0, 255).round().astype(np.uint8))[:H, :W]
        Image.fromarray(pred).save(os.path.join(args.out, "pred", r["name"]))

        mp, mg = stain_mask(pred.astype(np.float64)), stain_mask(gt.astype(np.float64))
        bg = ~mg
        lp = rgb_to_lab(pred.astype(np.float64))
        bg_L = lp[..., 0][bg]
        recs.append({
            "name": r["name"],
            "psnr": round(metrics.psnr(pred, gt), 3),
            "ssim": round(metrics.ssim(pred, gt), 4),
            "dice_stain": round(dice(mp, mg), 4),
            "fp_stain": round(float(np.logical_and(mp, bg).sum() / max(mp.sum(), 1)), 4),
            "dE": round(float(np.linalg.norm(
                rgb_to_lab(gt.astype(np.float64)) - lp, axis=-1)[mg].mean()), 3),
            "bg_L": round(float(bg_L.mean()) if bg_L.size else float("nan"), 2),
            "bg_std": round(float(bg_L.std()) if bg_L.size else float("nan"), 2),
        })
        if len(recs) % 10 == 0:
            print(f"  {len(recs)} images")

    keys = ["psnr", "ssim", "dice_stain", "fp_stain", "dE", "bg_L", "bg_std"]
    print(f"\n=== n={len(recs)} full images ({args.split}) ===")
    for k in keys:
        print(f"  {k:11s} = {float(np.mean([x[k] for x in recs])):.4f}")
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name"] + keys)
        w.writeheader()
        w.writerows(recs)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"n={len(recs)} split={args.split} full-image\n")
        for k in keys:
            f.write(f"{k}={float(np.mean([x[k] for x in recs])):.4f}\n")
    print("saved to", args.out)


if __name__ == "__main__":
    main()