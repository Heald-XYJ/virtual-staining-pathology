"""Evaluate the pix2pix model on the SAME 512 crops used for the ControlNet eval.

Without this the two models are not comparable (v2 was scored on full 1150x900 images,
the ControlNet on 512 crops).

    python eval_pix2pix_crops.py --ckpt /root/autodl-tmp/runs/pix2pix_v2/best.pt \
        --out /root/autodl-tmp/runs/pix2pix_v2/eval_crops512 --crops 2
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


def delta_e(pred, gt, mask):
    """Mean CIELAB colour error inside the target's stained region.

    Same definition as in sample_controlnet.py so the two models' colour error is
    directly comparable. dice/fp only measure *where* stain is; this measures whether
    the colour itself is right.
    """
    d = np.linalg.norm(rgb_to_lab(pred.astype(np.float64)) - rgb_to_lab(gt.astype(np.float64)), axis=-1)
    return float(d[mask].mean()) if mask.any() else float(d.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--ckpt", default="/root/autodl-tmp/runs/pix2pix_v2/best.pt")
    p.add_argument("--out", default="/root/autodl-tmp/runs/pix2pix_v2/eval_crops512")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--crops", type=int, default=2)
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
        a_full = vsdata.load_a(r["a_path"])
        b_full = vsdata.load_b(r["b_path"])
        h, w = a_full.shape[:2]
        for k in range(args.crops):
            y = (h - args.res) * (k + 1) // (args.crops + 1)
            x = (w - args.res) * (k + 1) // (args.crops + 1)
            a = a_full[y:y + args.res, x:x + args.res]
            b = b_full[y:y + args.res, x:x + args.res]
            t = torch.from_numpy((a / 127.5 - 1).astype(np.float32)).permute(2, 0, 1)[None].to(device)
            with torch.no_grad():
                out = G(t)
            pred = ((out[0].permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5)
            pred = pred.clip(0, 255).round().astype(np.uint8)
            gt = b.round().astype(np.uint8)

            mp, mg = stain_mask(pred.astype(np.float64)), stain_mask(gt.astype(np.float64))
            bg = ~mg
            recs.append({
                "name": f"{r['name']}#c{k}",
                "psnr": round(metrics.psnr(pred, gt), 3),
                "ssim": round(metrics.ssim(pred, gt), 4),
                "dice_stain": round(dice(mp, mg), 4),
                "fp_stain": round(float(np.logical_and(mp, bg).sum() / max(mp.sum(), 1)), 4),
                "dE": round(delta_e(pred, gt, mg), 3),
            })
            Image.fromarray(pred).save(
                os.path.join(args.out, "pred", f"{r['name'].rsplit('.',1)[0]}_c{k}.png"))

    keys = ["psnr", "ssim", "dice_stain", "fp_stain", "dE"]
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=["name"] + keys)
        wtr.writeheader()
        wtr.writerows(recs)
    summary = {k: float(np.mean([x[k] for x in recs])) for k in keys}
    print(f"n={len(recs)} (crops of {args.split}, res={args.res})")
    for k in keys:
        print(f"  {k:11s} = {summary[k]:.4f}")
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"n={len(recs)} split={args.split} res={args.res} crops={args.crops}\n")
        for k in keys:
            f.write(f"{k}={summary[k]:.4f}\n")


if __name__ == "__main__":
    main()
