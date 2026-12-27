"""Extra metrics for virtual staining: LPIPS + stain-area Dice + background purity.

PSNR/SSIM alone reward blur and ignore the failure mode that matters clinically
(stain appearing where there is no cell). This adds three measures:

  dice_stain : Dice between the predicted and ground-truth "stained area" masks
  fp_stain   : fraction of predicted stained area that is background in the target
               (a direct measure of hallucinated stain)
  lpips      : perceptual distance (needs the `lpips` package, skipped if absent)

    python eval_extra.py --root /root/autodl-tmp/data --pairs /root/autodl-tmp/data/pairs.csv \
        --pred /root/autodl-tmp/runs/pix2pix_v2/eval/pred --out /root/autodl-tmp/runs/pix2pix_v2/eval_extra
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image

import color_calibrate as cc
import metrics
import vsdata

THR = 8.0  # chroma threshold separating Pap stain from background


def stain_mask(rgb, thr=THR):
    lab = cc.rgb_to_lab(rgb.astype(np.float64))
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    return chroma > thr


def dice(a, b, eps=1e-6):
    inter = np.logical_and(a, b).sum()
    return float(2 * inter / (a.sum() + b.sum() + eps))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--thr", type=float, default=THR)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-lpips", action="store_true")
    args = p.parse_args()

    lpips_fn = None
    if not args.no_lpips:
        try:
            import lpips
            lpips_fn = lpips.LPIPS(net="alex", verbose=False).eval()
            print("LPIPS: alex backbone loaded")
        except Exception as exc:
            print(f"LPIPS unavailable ({exc}); skipping")

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(args.out, exist_ok=True)

    recs = []
    for r in rows:
        stem = r["name"].rsplit(".", 1)[0]
        pp = os.path.join(args.pred, stem + ".png")
        if not os.path.exists(pp):
            print("  missing:", pp)
            continue
        pred = np.asarray(Image.open(pp).convert("RGB"), dtype=np.float64)
        gt = np.asarray(Image.open(r["b_path"]).convert("RGB"), dtype=np.float64)

        mp, mg = stain_mask(pred, args.thr), stain_mask(gt, args.thr)
        bg = ~mg
        fp = float(np.logical_and(mp, bg).sum() / max(mp.sum(), 1))

        row = {"name": r["name"],
               "psnr": round(metrics.psnr(pred, gt), 3),
               "ssim": round(metrics.ssim(pred, gt), 4),
               "dice_stain": round(dice(mp, mg), 4),
               "fp_stain": round(fp, 4)}

        if lpips_fn is not None:
            def to_t(x):
                t = torch.from_numpy(x).permute(2, 0, 1)[None] / 127.5 - 1.0
                return t.float()
            with torch.no_grad():
                row["lpips"] = round(float(lpips_fn(to_t(pred), to_t(gt)).item()), 4)
        recs.append(row)
        if len(recs) % 10 == 0:
            print(f"  {len(recs)}/{len(rows)}")

    if not recs:
        raise SystemExit("no predictions found")

    keys = [k for k in ("psnr", "ssim", "lpips", "dice_stain", "fp_stain") if k in recs[0]]
    with open(os.path.join(args.out, "metrics_extra.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name"] + keys)
        w.writeheader()
        w.writerows(recs)

    summary = {k: float(np.mean([x[k] for x in recs])) for k in keys}
    print(f"n={len(recs)}")
    for k in keys:
        print(f"  {k:11s} = {summary[k]:.4f}")
    with open(os.path.join(args.out, "summary_extra.txt"), "w", encoding="utf-8") as f:
        f.write(f"n={len(recs)}\n")
        for k in keys:
            f.write(f"{k}={summary[k]:.4f}\n")


if __name__ == "__main__":
    main()
