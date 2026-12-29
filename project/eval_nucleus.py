"""Check nucleus colour specifically.

Nuclei are the darkest, most chromatic structures in a Pap smear, and their hue matters:
normal nuclei read as blue-purple (low a, strongly negative b). If a model renders them
pink-purple (higher a), the nuclei look wrong even when the overall dE looks acceptable,
because the error is concentrated in the smallest but most diagnostic regions.

    python eval_nucleus.py --pred-a .../pix2pix_v2/eval_crops512/pred \
                           --pred-b .../edge_best/sdedit_035/pred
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
    p.add_argument("--pred-a", default="", help="reference model (e.g. pix2pix)")
    p.add_argument("--pred-b", default="", help="second model (e.g. SDEdit)")
    p.add_argument("--name-a", default="pix2pix v2")
    p.add_argument("--name-b", default="SDEdit")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--res", type=int, default=512)
    # a nucleus: dark and chromatic. Tuned from the measured background (L~89) and stain
    # (L~74) so this selects only the dense, deeply stained material.
    p.add_argument("--nuc-l", type=float, default=55.0, help="max Lab L for a nucleus pixel")
    p.add_argument("--nuc-c", type=float, default=10.0, help="min chroma for a nucleus pixel")
    args = p.parse_args()

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)[:args.limit]
    acc = {"gt": [], "a": [], "b": []}
    counts = []

    for r in rows:
        gt_full = vsdata.load_b(r["b_path"])
        H, W = gt_full.shape[:2]
        stem = r["name"].rsplit(".", 1)[0]
        for k in range(args.crops):
            y = (H - args.res) * (k + 1) // (args.crops + 1)
            x = (W - args.res) * (k + 1) // (args.crops + 1)
            gt = gt_full[y:y + args.res, x:x + args.res].astype(np.float64)
            lg = rgb_to_lab(gt)
            chg = np.sqrt(lg[..., 1] ** 2 + lg[..., 2] ** 2)
            nuc = (lg[..., 0] < args.nuc_l) & (chg > args.nuc_c)
            if nuc.sum() < 200:
                continue
            counts.append(int(nuc.sum()))
            acc["gt"].append(lg[nuc])
            for tag, d in (("a", args.pred_a), ("b", args.pred_b)):
                if not d:
                    continue
                f = os.path.join(d, f"{stem}_c{k}.png")
                if not os.path.exists(f):
                    continue
                pr = np.asarray(Image.open(f).convert("RGB"), dtype=np.float64)
                acc[tag].append(rgb_to_lab(pr)[nuc])

    if not counts:
        raise SystemExit("no nucleus pixels found — check the crop paths / thresholds")

    print(f"n={len(counts)} crops, nucleus pixels per crop: "
          f"median {int(np.median(counts))}, total {sum(counts)}")
    print(f"nucleus criterion: Lab L < {args.nuc_l} and chroma > {args.nuc_c}\n")
    print(f"{'':18s} {'L':>7s} {'a':>7s} {'b':>7s}  interpretation")
    for tag, name in (("gt", "ground truth"), ("a", args.name_a), ("b", args.name_b)):
        if not acc[tag]:
            continue
        arr = np.concatenate(acc[tag], axis=0)
        L, A, B = arr[:, 0].mean(), arr[:, 1].mean(), arr[:, 2].mean()
        hue = "blue-purple" if B < -10 and A < 6 else ("pink-purple" if A >= 6 else "neutral")
        print(f"{name:18s} {L:7.2f} {A:7.2f} {B:7.2f}  {hue}")
    print("\nReference: a = red(+) / green(-),  b = yellow(+) / blue(-)")
    print("Normal Pap nuclei are blue-purple: a should stay low, b clearly negative.")


if __name__ == "__main__":
    main()