"""Colour calibration for predicted stain images (post-processing, no retraining).

Virtual-staining models typically get the structure right but the stain *gain* wrong
(pale predictions). Matching the chroma statistics of the prediction to the training
set's stain distribution fixes most of that for free.

    python color_calibrate.py --root /root/autodl-tmp/data \
        --pairs /root/autodl-tmp/data/pairs.csv \
        --pred /root/autodl-tmp/runs/pix2pix_v2/eval/pred \
        --out /root/autodl-tmp/runs/pix2pix_v2/eval_cal
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image

import metrics
import vsdata

# sRGB (D65) -> CIELAB, 8-bit in / out with L in 0..100, a,b in ~-128..127
_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)


def rgb_to_lab(rgb):
    """rgb: float array HxWx3 in 0..255 -> Lab float array."""
    x = rgb / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_rgb(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16.0 / 116.0) / 7.787) * _WHITE
    lin = xyz @ np.linalg.inv(_M).T
    lin = np.clip(lin, 0.0, 1.0)
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(rgb * 255.0, 0, 255)


def reference_stats(root, pairs, n=80):
    """Mean/std of L,a,b over training targets (the stain distribution to match)."""
    rows = vsdata.read_manifest(root, pairs, "train")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
    acc = []
    for i in idx:
        img = vsdata.load_b(rows[i]["b_path"])
        lab = rgb_to_lab(img)
        acc.append(lab.reshape(-1, 3))
    allpix = np.concatenate(acc, axis=0)
    return allpix.mean(axis=0), allpix.std(axis=0)


def calibrate(pred_rgb, ref_mean, ref_std, mode="ab", strength=1.0):
    lab = rgb_to_lab(pred_rgb)
    out = lab.copy()
    chans = [1, 2] if mode == "ab" else [0, 1, 2]
    for c in chans:
        m, s = lab[..., c].mean(), lab[..., c].std()
        if s < 1e-6:
            continue
        target_m = m + (ref_mean[c] - m) * strength
        target_s = s + (ref_std[c] - s) * strength
        out[..., c] = (lab[..., c] - m) * (target_s / s) + target_m
    return np.clip(lab_to_rgb(out), 0, 255)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--pred", required=True, help="directory of predicted PNGs")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--mode", default="ab", choices=["ab", "lab"])
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    ref_mean, ref_std = reference_stats(args.root, args.pairs)
    print("stain reference (L,a,b): mean", np.round(ref_mean, 1), "std", np.round(ref_std, 1))

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(args.out, exist_ok=True)

    before, after, table = [], [], []
    for r in rows:
        stem = r["name"].rsplit(".", 1)[0]
        pred_path = os.path.join(args.pred, stem + ".png")
        if not os.path.exists(pred_path):
            print("  missing prediction:", pred_path)
            continue
        pred = np.asarray(Image.open(pred_path).convert("RGB"), dtype=np.float64)
        gt = np.asarray(Image.open(r["b_path"]).convert("RGB"), dtype=np.float64)

        cal = calibrate(pred, ref_mean, ref_std, args.mode, args.strength)
        Image.fromarray(cal.round().astype(np.uint8)).save(os.path.join(args.out, stem + ".png"))

        b_ps, b_ss = metrics.psnr(pred, gt), metrics.ssim(pred, gt)
        a_ps, a_ss = metrics.psnr(cal, gt), metrics.ssim(cal, gt)
        before.append((b_ps, b_ss))
        after.append((a_ps, a_ss))
        table.append({"name": r["name"], "psnr_before": round(b_ps, 3), "psnr_after": round(a_ps, 3),
                      "ssim_before": round(b_ss, 4), "ssim_after": round(a_ss, 4)})

    b = np.array(before).mean(axis=0)
    a = np.array(after).mean(axis=0)
    print(f"n={len(table)}  mode={args.mode} strength={args.strength}")
    print(f"before: PSNR={b[0]:.2f}  SSIM={b[1]:.4f}")
    print(f"after : PSNR={a[0]:.2f}  SSIM={a[1]:.4f}   "
          f"(delta {a[0]-b[0]:+.2f} dB / {a[1]-b[1]:+.4f})")

    with open(os.path.join(args.out, "metrics_cal.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "psnr_before", "psnr_after",
                                          "ssim_before", "ssim_after"])
        w.writeheader()
        w.writerows(table)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"n={len(table)} mode={args.mode} strength={args.strength}\n")
        f.write(f"before psnr={b[0]:.3f} ssim={b[1]:.4f}\n")
        f.write(f"after  psnr={a[0]:.3f} ssim={a[1]:.4f}\n")


if __name__ == "__main__":
    main()
