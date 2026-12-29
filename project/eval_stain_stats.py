"""Measure saturation / chroma of a prediction against the ground truth.

Motivation: visually the diffusion output looks more saturated than the target while
pix2pix looks flatter. This quantifies it, restricted to the target's stained region so
the vast white background cannot dilute the numbers.

    python eval_stain_stats.py --pred /root/autodl-tmp/runs/edge_best/cnvaeftmse_1.4/pred
    python eval_stain_stats.py --pred /root/autodl-tmp/runs/pix2pix_v2/eval_crops512/pred
"""
import argparse
import os

import numpy as np
from PIL import Image

import vsdata
from color_calibrate import rgb_to_lab

THR = 8.0


def chroma(lab):
    return np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--pred", required=True, help="directory of predicted PNGs")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)
    if args.limit:
        rows = rows[:args.limit]

    # map "10_1_1_c0" -> (b_path, crop index) so we can fetch the matching target crop
    index = {}
    for r in rows:
        a_full = vsdata.load_a(r["a_path"])
        h, w = a_full.shape[:2]
        stem = r["name"].rsplit(".", 1)[0]
        for k in (0, 1):
            y = (h - 512) * (k + 1) // 3
            x = (w - 512) * (k + 1) // 3
            index[f"{stem}_c{k}"] = (r["b_path"], y, x)

    stats = {"p_chroma": [], "t_chroma": [], "p_a": [], "p_b": [], "t_a": [], "t_b": [],
             "p_L": [], "t_L": []}
    used = 0
    for fn in sorted(os.listdir(args.pred)):
        if not fn.endswith(".png"):
            continue
        key = fn.rsplit(".", 1)[0]
        if key not in index:
            continue
        b_path, y, x = index[key]
        gt = vsdata.load_b(b_path)[y:y + 512, x:x + 512]
        pred = np.asarray(Image.open(os.path.join(args.pred, fn)).convert("RGB"), dtype=np.float64)

        lg, lp = rgb_to_lab(gt), rgb_to_lab(pred)
        m = chroma(lg) > THR          # the target's stained region
        if m.sum() < 500:
            continue
        used += 1
        for name, lab in (("p", lp), ("t", lg)):
            stats[f"{name}_chroma"].append(float(chroma(lab)[m].mean()))
            stats[f"{name}_a"].append(float(lab[..., 1][m].mean()))
            stats[f"{name}_b"].append(float(lab[..., 2][m].mean()))
            stats[f"{name}_L"].append(float(lab[..., 0][m].mean()))

    if not used:
        raise SystemExit("no matching predictions found")

    mean = {k: float(np.mean(v)) for k, v in stats.items()}
    print(f"n={used} crops (stained region only, chroma > {THR})")
    print(f"{'':10s} {'chroma':>8s} {'a':>7s} {'b':>7s} {'L':>7s}")
    for tag, label in (("t", "truth"), ("p", "pred")):
        print(f"{label:10s} {mean[tag + '_chroma']:>8.2f} {mean[tag + '_a']:>7.2f} "
              f"{mean[tag + '_b']:>7.2f} {mean[tag + '_L']:>7.2f}")
    ratio = mean["p_chroma"] / max(mean["t_chroma"], 1e-6)
    print(f"\nsaturation ratio (pred/truth) = {ratio:.3f}")
    if ratio > 1.15:
        print("  -> OVER-SATURATED (pred is markedly more chromatic than the target)")
    elif ratio < 0.85:
        print("  -> UNDER-SATURATED (pred is flatter than the target)")
    else:
        print("  -> saturation is in a reasonable range")
    print(f"hue offset  da = {mean['p_a'] - mean['t_a']:+.2f}   "
          f"db = {mean['p_b'] - mean['t_b']:+.2f}")
    print(f"lightness   dL = {mean['p_L'] - mean['t_L']:+.2f}")


if __name__ == "__main__":
    main()