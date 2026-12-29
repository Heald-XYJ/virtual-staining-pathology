"""Aggregate an early-stop sweep: one eval directory per checkpoint -> table + curves.

    python sweep_report.py --dirs /root/autodl-tmp/runs/controlnet_es/sweep_005 \
                                   /root/autodl-tmp/runs/controlnet_es/sweep_010 ... \
        --out /root/autodl-tmp/runs/controlnet_es/sweep_report
"""
import argparse
import csv
import os
import re

from make_log import plot


def read_summary(d):
    p = os.path.join(d, "summary.txt")
    if not os.path.exists(p):
        return None
    vals = {}
    for line in open(p, encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            try:
                vals[k] = float(v)
            except ValueError:
                pass
    return vals


def epoch_of(name):
    m = re.search(r"(\d{3})", os.path.basename(name.rstrip("/")))
    return int(m.group(1)) if m else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for d in args.dirs:
        s = read_summary(d)
        if not s:
            print("skip (no summary):", d)
            continue
        rows.append({"epoch": epoch_of(d), "dir": os.path.basename(d.rstrip("/")), **s})
    if not rows:
        raise SystemExit("nothing to aggregate")
    rows.sort(key=lambda r: r["epoch"])

    keys = ["psnr", "ssim", "dice_stain", "fp_stain"]
    keys = [k for k in keys if k in rows[0]]

    with open(os.path.join(args.out, "sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "dir"] + keys)
        w.writeheader()
        w.writerows(rows)

    print(f"{'epoch':>6} " + " ".join(f"{k:>11}" for k in keys))
    for r in rows:
        print(f"{r['epoch']:>6} " + " ".join(f"{r[k]:>11.4f}" for k in keys))

    plot([(r["epoch"], r["dice_stain"]) for r in rows if "dice_stain" in r],
         os.path.join(args.out, "dice_vs_epoch.png"),
         "stain Dice vs epoch (higher better)", (20, 150, 90), higher_better=True)
    plot([(r["epoch"], r["fp_stain"]) for r in rows if "fp_stain" in r],
         os.path.join(args.out, "fp_vs_epoch.png"),
         "background false-positive vs epoch (lower better)", (200, 60, 60), higher_better=False)
    if "psnr" in rows[0]:
        plot([(r["epoch"], r["psnr"]) for r in rows],
             os.path.join(args.out, "psnr_vs_epoch.png"),
             "PSNR vs epoch (higher better)", (30, 90, 200), higher_better=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
