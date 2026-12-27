"""Cascade: take structure from diffusion, colour and clean background from pix2pix.

Both models were scored on the same 512 crops, so their outputs are pixel-aligned.

The mixture works in CIELAB:

  * everywhere      -> start from v2 (its background is near-white and its colour is right)
  * inside the stain -> take the diffusion L (that is where its structure advantage lives),
                        keep v2's a/b (that is where its colour error lives)
  * background      -> stay with v2 entirely, which fixes both the grey cast and the mottling

Writes a four-column figure and the full metric set, so the result is directly comparable
to both parents.

    python cascade_mix.py --diff .../cnvaeftmse_1.4/pred --v2 .../eval_crops512/pred
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import metrics
import vsdata
from color_calibrate import lab_to_rgb, rgb_to_lab
from eval_extra import dice, stain_mask

THR = 8.0


def chroma(lab):
    return np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)


def mix_one(diff, v2, mode="structure"):
    """Combine one pair of predictions. Both are HxWx3 uint8."""
    ld = rgb_to_lab(diff.astype(np.float64))
    lv = rgb_to_lab(v2.astype(np.float64))
    if mode == "structure":
        # v2 everywhere, diffusion lightness only where diffusion says there is stain
        m = chroma(ld) > THR
        out = lv.copy()
        out[..., 0][m] = ld[..., 0][m]
    elif mode == "full":
        # diffusion L over the whole frame (keeps its fine texture), v2 colour
        out = lv.copy()
        out[..., 0] = ld[..., 0]
    else:  # "colour" — v2 lightness everywhere, diffusion colour inside its stain
        m = chroma(ld) > THR
        out = ld.copy()
        out[..., 1][m] = lv[..., 1][m]
        out[..., 2][m] = lv[..., 2][m]
    return np.clip(lab_to_rgb(out), 0, 255).round().astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--diff", required=True, help="diffusion prediction dir")
    p.add_argument("--v2", required=True, help="pix2pix prediction dir")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--mode", default="structure",
                   choices=["structure", "full", "colour"])
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--crops", type=int, default=0,
                   help="0 = full images (name.jpg), >0 = crops (name_c{k}.png)")
    p.add_argument("--res", type=int, default=512, help="crop size when --crops > 0")
    args = p.parse_args()

    os.makedirs(os.path.join(args.out, "pred"), exist_ok=True)
    rows = vsdata.read_manifest(args.root, args.pairs, args.split)

    # map the prediction filename back to (target path, y, x)
    index = {}
    for r in rows:
        if args.crops > 0:
            a_full = vsdata.load_a(r["a_path"])
            h, w = a_full.shape[:2]
            stem = r["name"].rsplit(".", 1)[0]
            for k in range(args.crops):
                y = (h - args.res) * (k + 1) // (args.crops + 1)
                x = (w - args.res) * (k + 1) // (args.crops + 1)
                index[f"{stem}_c{k}.png"] = (r["b_path"], y, x)
        else:
            index[r["name"]] = (r["b_path"], 0, 0)

    recs, items = [], []
    for fn in sorted(os.listdir(args.diff)):
        # predictions keep the source extension (.jpg for full images, .png for crops)
        if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        key = fn.rsplit(".", 1)[0]
        v2p = os.path.join(args.v2, fn)
        if fn not in index or not os.path.exists(v2p):
            continue
        b_path, y, x = index[fn]
        gt_full = vsdata.load_b(b_path)
        if args.crops > 0:
            gt = gt_full[y:y + args.res, x:x + args.res].round().astype(np.uint8)
        else:
            gt = gt_full.round().astype(np.uint8)
        diff = np.asarray(Image.open(os.path.join(args.diff, fn)).convert("RGB"), dtype=np.uint8)
        v2 = np.asarray(Image.open(v2p).convert("RGB"), dtype=np.uint8)

        mix = mix_one(diff, v2, args.mode)
        Image.fromarray(mix).save(os.path.join(args.out, "pred", fn))

        mm, mg = stain_mask(mix.astype(np.float64)), stain_mask(gt.astype(np.float64))
        bg = ~mg
        lm = rgb_to_lab(mix.astype(np.float64))
        bg_L = lm[..., 0][bg]
        recs.append({
            "name": key,
            "psnr": round(metrics.psnr(mix, gt), 3),
            "ssim": round(metrics.ssim(mix, gt), 4),
            "dice_stain": round(dice(mm, mg), 4),
            "fp_stain": round(float(np.logical_and(mm, bg).sum() / max(mm.sum(), 1)), 4),
            "dE": round(float(np.linalg.norm(
                rgb_to_lab(gt.astype(np.float64)) - lm, axis=-1)[mg].mean()), 3),
            "bg_L": round(float(bg_L.mean()) if bg_L.size else float("nan"), 2),
            "bg_std": round(float(bg_L.std()) if bg_L.size else float("nan"), 2),
        })
        items.append((float(mg.mean()), key, v2, diff, mix, gt))

    if not recs:
        raise SystemExit("nothing matched — check that both pred dirs use the same names")

    keys = ["psnr", "ssim", "dice_stain", "fp_stain", "dE", "bg_L", "bg_std"]
    print(f"n={len(recs)}  mode={args.mode}")
    for k in keys:
        print(f"  {k:11s} = {float(np.mean([r[k] for r in recs])):.4f}")
    print("\nreference: truth background L=89.5 std=1.2")

    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name"] + keys)
        w.writeheader()
        w.writerows(recs)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"n={len(recs)} mode={args.mode}\n")
        for k in keys:
            f.write(f"{k}={float(np.mean([r[k] for r in recs])):.4f}\n")

    # figure: v2 | diffusion | cascade | truth
    items.sort(key=lambda z: z[0])
    if len(items) > args.rows:
        idx = np.linspace(0, len(items) - 1, args.rows).round().astype(int)
        items = [items[i] for i in idx]
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    T, bar, gap = 300, 20, 6
    canvas = Image.new("RGB", (T * 4 + gap * 3, (T + bar) * len(items) + gap * (len(items) - 1)), "white")
    d = ImageDraw.Draw(canvas)
    labels = ["pix2pix v2", "diffusion", "cascade", "ground truth"]
    for i, (_, key, v2, diff, mix, gt) in enumerate(items):
        for j, (img, lb) in enumerate(zip((v2, diff, mix, gt), labels)):
            im = Image.fromarray(img).resize((T, T), Image.LANCZOS)
            ox, oy = j * (T + gap), i * (T + bar + gap)
            canvas.paste(im, (ox, oy + bar))
            d.text((ox + 3, oy + 3), lb, fill="black", font=font)
    canvas.save(os.path.join(args.out, "grid.png"))
    print("\nsaved", os.path.join(args.out, "grid.png"))


if __name__ == "__main__":
    main()