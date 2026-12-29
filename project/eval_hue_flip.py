"""How often does a model get the hue *sign* wrong?

dE and the mean-a statistics hide the most damaging failure mode: a cell that should be
pink rendered blue (or vice versa). Those pixels are not "slightly off" — they carry the
opposite diagnostic meaning.

This measures, inside regions the target clearly marks as eosinophilic (a > thr) or
basophilic (a < -thr), how much of the prediction lands on the wrong side of zero.

    python eval_hue_flip.py --pred /root/autodl-tmp/runs/edge_best/sdedit_035/pred
"""
import argparse
import os

import numpy as np
from PIL import Image

import vsdata
from color_calibrate import rgb_to_lab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--pred", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--thr", type=float, default=6.0,
                   help="how strongly the target must lean before we count it")
    args = p.parse_args()

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)[:args.limit]
    n_eo = n_ba = 0
    flip_eo = flip_ba = 0
    used = 0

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
            gt = gt_full[y:y + args.res, x:x + args.res].astype(np.float64)
            pr = np.asarray(Image.open(f).convert("RGB"), dtype=np.float64)
            used += 1
            lg, lp = rgb_to_lab(gt), rgb_to_lab(pr)
            stain = np.sqrt(lg[..., 1] ** 2 + lg[..., 2] ** 2) > 8.0
            eo = stain & (lg[..., 1] > args.thr)     # truth: pink / red
            ba = stain & (lg[..., 1] < -args.thr)    # truth: blue / cyan
            n_eo += int(eo.sum())
            n_ba += int(ba.sum())
            flip_eo += int((eo & (lp[..., 1] < 0)).sum())   # predicted blue where truth is pink
            flip_ba += int((ba & (lp[..., 1] > 0)).sum())   # predicted pink where truth is blue

    if not used:
        raise SystemExit("no predictions matched")

    print(f"n={used} crops, threshold |a| > {args.thr}")
    print(f"\n{'truth region':16s} {'pixels':>9s} {'hue flipped':>12s} {'rate':>7s}")
    for name, tot, fl in (("eosinophilic", n_eo, flip_eo), ("basophilic", n_ba, flip_ba)):
        rate = fl / max(tot, 1) * 100
        print(f"{name:16s} {tot:9d} {fl:12d} {rate:6.2f}%")
    total, tf = n_eo + n_ba, flip_eo + flip_ba
    print(f"{'overall':16s} {total:9d} {tf:12d} {tf / max(total, 1) * 100:6.2f}%")


if __name__ == "__main__":
    main()