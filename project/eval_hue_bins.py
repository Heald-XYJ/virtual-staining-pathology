"""Does a model preserve the eosinophilic / basophilic distinction?

Pap staining carries diagnostic meaning in its hue: eosophilic cells are pink/red
(superficial, keratinised) while basophilic ones are blue/cyan (parabasal, metaplastic).
A model that paints everything one hue destroys that cue even if its mean colour looks
fine -- the mean hides the distribution.

This bins the *target's* stained pixels by their Lab `a` value (red-green axis) and
reports what each model predicted inside those same bins.
"""
import argparse
import os

import numpy as np
from PIL import Image

import vsdata
from color_calibrate import rgb_to_lab

BINS = [(-100, -5, "basophilic (blue)"),
        (-5, 0, "mildly baso"),
        (0, 5, "near neutral"),
        (5, 12, "mildly eosino (pink)"),
        (12, 100, "eosinophilic (red)")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--pred", required=True, help="directory of predicted full images")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--crops", type=int, default=0,
                   help="set to 2 to read crop predictions named {stem}_c{k}.png "
                        "instead of full images")
    p.add_argument("--res", type=int, default=512, help="crop size when --crops > 0")
    args = p.parse_args()

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)[:args.limit]
    acc = {tag: {"n": 0, "gt_a": 0.0, "pr_a": 0.0, "pr_chroma": 0.0} for _, _, tag in BINS}
    used = 0

    def score(gt, pr):
        """Accumulate the per-bin statistics for one image/crop pair."""
        nonlocal used
        used += 1
        lg, lp = rgb_to_lab(gt), rgb_to_lab(pr)
        stain = np.sqrt(lg[..., 1] ** 2 + lg[..., 2] ** 2) > 8.0
        for lo, hi, tag in BINS:
            m = stain & (lg[..., 1] >= lo) & (lg[..., 1] < hi)
            n = int(m.sum())
            if n == 0:
                continue
            acc[tag]["n"] += n
            acc[tag]["gt_a"] += float(lg[..., 1][m].sum())
            acc[tag]["pr_a"] += float(lp[..., 1][m].sum())
            acc[tag]["pr_chroma"] += float(np.sqrt(lp[..., 1][m] ** 2 + lp[..., 2][m] ** 2).sum())

    for r in rows:
        gt_full = vsdata.load_b(r["b_path"])
        if args.crops > 0:
            stem = r["name"].rsplit(".", 1)[0]
            H, W = gt_full.shape[:2]
            for k in range(args.crops):
                f = os.path.join(args.pred, f"{stem}_c{k}.png")
                if not os.path.exists(f):
                    continue
                y = (H - args.res) * (k + 1) // (args.crops + 1)
                x = (W - args.res) * (k + 1) // (args.crops + 1)
                pr = np.asarray(Image.open(f).convert("RGB"), dtype=np.float64)
                score(gt_full[y:y + args.res, x:x + args.res], pr)
        else:
            f = os.path.join(args.pred, r["name"])
            if not os.path.exists(f):
                continue
            pr = np.asarray(Image.open(f).convert("RGB"), dtype=np.float64)
            if pr.shape[:2] != gt_full.shape[:2]:
                continue
            score(gt_full, pr)

    if not used:
        raise SystemExit(f"no predictions matched in {args.pred}")

    total = sum(v["n"] for v in acc.values())
    print(f"{args.pred}")
    print(f"n={used} images, stained pixels={total}")
    print(f"\n{'target region':22s} {'share':>7s} {'gt a':>7s} {'pred a':>7s} {'pred chroma':>12s} {'verdict':>10s}")
    for _, _, tag in BINS:
        v = acc[tag]
        if v["n"] < 500:
            print(f"{tag:22s} {'--':>7s}  (too few pixels)")
            continue
        gt_a = v["gt_a"] / v["n"]
        pr_a = v["pr_a"] / v["n"]
        pr_c = v["pr_chroma"] / v["n"]
        # the model preserves the cue if prediction still tracks the target's sign
        ok = "OK" if (gt_a > 5 and pr_a > 3) or (gt_a < -3 and pr_a < 0) else "LOST"
        print(f"{tag:22s} {v['n']/total*100:6.1f}% {gt_a:7.2f} {pr_a:7.2f} {pr_c:12.2f} {ok:>10s}")

    print("\nThe 'a' axis spans red (+) to green (-).")
    print("If every row converges to a similar pred a, the hue distinction is destroyed")
    print("regardless of how close the average colour looks.")


if __name__ == "__main__":
    main()