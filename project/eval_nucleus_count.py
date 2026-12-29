"""Count nuclei: does the model merge or miss adjacent nuclei?

Two related failure modes observed visually:
  * a bare nucleus (no cytoplasm) comes out blank / under-stained
  * three adjacent nuclei get rendered as one

Both are resolution problems that aggregate metrics cannot see, because a missing
nucleus is a tiny fraction of the frame. Counting connected nucleus regions makes them
visible.

A nucleus pixel = dark + chromatic (Lab L < 55, chroma > 10), the same criterion used
in eval_nucleus.py. Small specks are dropped so noise does not inflate the count.

    python eval_nucleus_count.py --pred .../nucfix_over/pred
"""
import argparse
import os

import numpy as np
from PIL import Image

import vsdata
from color_calibrate import rgb_to_lab

try:
    from scipy import ndimage
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


def count_regions(mask, min_area):
    """Number of connected components larger than min_area (4-connectivity)."""
    if not HAS_SCIPY:
        raise SystemExit("scipy required: pip install scipy")
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0, []
    areas = ndimage.sum(mask, lab, range(1, n + 1))
    keep = areas >= min_area
    return int(keep.sum()), [float(a) for a in areas[keep]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--pred", required=True)
    p.add_argument("--name", default="model")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--nuc-l", type=float, default=55.0)
    p.add_argument("--nuc-c", type=float, default=10.0)
    p.add_argument("--min-area", type=int, default=50)
    args = p.parse_args()

    if not HAS_SCIPY:
        raise SystemExit("scipy is required for connected-component counting")

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)[:args.limit]
    gt_counts, pr_counts = [], []
    gt_areas, pr_areas = [], []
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
            used += 1

            def nucleus_mask(rgb):
                lab = rgb_to_lab(rgb.astype(np.float64))
                ch = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
                return (lab[..., 0] < args.nuc_l) & (ch > args.nuc_c)

            g = gt_full[y:y + args.res, x:x + args.res]
            pr = np.asarray(Image.open(f).convert("RGB"))
            ng, ag = count_regions(nucleus_mask(g), args.min_area)
            np_, ap = count_regions(nucleus_mask(pr), args.min_area)
            gt_counts.append(ng)
            pr_counts.append(np_)
            gt_areas += ag
            pr_areas += ap

    if not used:
        raise SystemExit("no predictions matched")

    tg, tp = sum(gt_counts), sum(pr_counts)
    print(f"n={used} crops, min nucleus area={args.min_area}px")
    print(f"\n{'':14s} {'total nuclei':>13s} {'per crop':>9s} {'median area':>12s}")
    for name, cnt, areas in (("ground truth", tg, gt_areas), (args.name, tp, pr_areas)):
        med = float(np.median(areas)) if areas else float("nan")
        print(f"{name:14s} {cnt:13d} {cnt/used:9.2f} {med:12.0f}")
    print(f"\nrecall = {tp / max(tg, 1) * 100:.1f}%  (nuclei found / nuclei present)")
    if tp < tg * 0.9:
        print("  -> the model MISSES nuclei (merging adjacent ones or dropping small ones)")
    elif tp > tg * 1.1:
        print("  -> the model over-segments (splitting one nucleus into several)")
    else:
        print("  -> count is in a reasonable range")

    per_crop = [(g, p_) for g, p_ in zip(gt_counts, pr_counts) if g > 0]
    worst = sorted(per_crop, key=lambda z: z[1] / z[0])[:5]
    print("\nworst crops (gt, pred, ratio):")
    for g, p_ in worst:
        print(f"  {g:3d} -> {p_:3d}   ({p_/g*100:5.1f}%)")


if __name__ == "__main__":
    main()