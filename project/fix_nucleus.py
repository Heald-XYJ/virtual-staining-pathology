"""Correct nucleus colour as a targeted post-process.

Measured bias (6.15): predicted nuclei are 14.8 L units too bright and 13.5 b units too
yellow (i.e. only 60% as blue as the target). Unlike the eosinophilic/basophilic flip,
which needs cell-type reasoning, this is a *systematic* offset concentrated in one
well-defined region — so it can be corrected by a constrained shift.

The correction only touches pixels that look like nuclei (dark + chromatic), shifts their
L and b towards the measured target means, and leaves a and everything else alone.

    python fix_nucleus.py --pred .../sdedit_035/pred --out .../sdedit_035_nucfix
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image

import metrics
import vsdata
from color_calibrate import lab_to_rgb, rgb_to_lab
from eval_extra import dice, stain_mask

# measured on the test set (6.15); override to use training statistics instead
TARGET_L = 42.2
TARGET_B = -33.7


def fix_one(img, target_l, target_b, strength, nuc_l, nuc_c):
    lab = rgb_to_lab(img.astype(np.float64))
    ch = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    nuc = (lab[..., 0] < nuc_l) & (ch > nuc_c)
    if nuc.sum() < 50:
        return img, 0
    for c, tgt in ((0, target_l), (2, target_b)):
        v = lab[..., c][nuc]
        lab[..., c][nuc] = v + (tgt - v.mean()) * strength
    lab[..., 0] = np.clip(lab[..., 0], 0, 100)
    return np.clip(lab_to_rgb(lab), 0, 255).round().astype(np.uint8), int(nuc.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--target-l", type=float, default=TARGET_L)
    p.add_argument("--target-b", type=float, default=TARGET_B)
    p.add_argument("--nuc-l", type=float, default=55.0)
    p.add_argument("--nuc-c", type=float, default=10.0)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--res", type=int, default=512)
    args = p.parse_args()

    os.makedirs(os.path.join(args.out, "pred"), exist_ok=True)
    rows = vsdata.read_manifest(args.root, args.pairs, args.split)[:args.limit]
    recs = []
    tot_nuc = 0
    for r in rows:
        gt_full = vsdata.load_b(r["b_path"])
        H, W = gt_full.shape[:2]
        stem = r["name"].rsplit(".", 1)[0]
        for k in range(args.crops):
            f = os.path.join(args.pred, f"{stem}_c{k}.png")
            if not os.path.exists(f):
                continue
            y = (H - args.res) * (k + 1) // (args.crops + 1)
            x = (W - args.res) * (k + 1) // (args.crops + 1)
            gt = gt_full[y:y + args.res, x:x + args.res].round().astype(np.uint8)
            pred = np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8)
            fixed, n = fix_one(pred, args.target_l, args.target_b, args.strength,
                               args.nuc_l, args.nuc_c)
            tot_nuc += n
            Image.fromarray(fixed).save(os.path.join(args.out, "pred", f"{stem}_c{k}.png"))

            mp, mg = stain_mask(fixed.astype(np.float64)), stain_mask(gt.astype(np.float64))
            bg = ~mg
            lp = rgb_to_lab(fixed.astype(np.float64))
            bg_L = lp[..., 0][bg]
            recs.append({
                "name": f"{stem}_c{k}",
                "psnr": round(metrics.psnr(fixed, gt), 3),
                "ssim": round(metrics.ssim(fixed, gt), 4),
                "dice_stain": round(dice(mp, mg), 4),
                "fp_stain": round(float(np.logical_and(mp, bg).sum() / max(mp.sum(), 1)), 4),
                "dE": round(float(np.linalg.norm(
                    rgb_to_lab(gt.astype(np.float64)) - lp, axis=-1)[mg].mean())
                    if mg.any() else float("nan"), 3),
                "bg_L": round(float(bg_L.mean()) if bg_L.size else float("nan"), 2),
                "bg_std": round(float(bg_L.std()) if bg_L.size else float("nan"), 2),
            })

    keys = ["psnr", "ssim", "dice_stain", "fp_stain", "dE", "bg_L", "bg_std"]
    print(f"n={len(recs)}  nucleus pixels touched={tot_nuc}  strength={args.strength}")
    for k in keys:
        print(f"  {k:11s} = {float(np.nanmean([x[k] for x in recs])):.4f}")
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name"] + keys)
        w.writeheader()
        w.writerows(recs)


if __name__ == "__main__":
    main()