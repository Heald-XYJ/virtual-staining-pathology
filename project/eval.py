"""Evaluate a trained generator on the test split: full-image inference + metrics."""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

import infer
import metrics
import models
import vsdata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data/paired_virtual_staining")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--ckpt", default="/root/autodl-tmp/runs/pix2pix/best.pt")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--out", default="/root/autodl-tmp/runs/pix2pix/eval")
    p.add_argument("--tile", type=int, default=256)
    p.add_argument("--stride", type=int, default=192)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--grids", type=int, default=6)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device)
    targs = ckpt.get("args", {}) or {}
    G = models.build_generator(base=targs.get("base", 64),
                               norm=targs.get("norm", "instance")).to(device)
    G.load_state_dict(ckpt["G"])
    G.eval()
    print(f"loaded {args.ckpt} (epoch {ckpt.get('epoch')}, val_l1 {ckpt.get('val_l1'):.4f})")

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "pred"), exist_ok=True)

    acc = metrics.MetricAccumulator()
    per_image = []
    tiles = []
    for i, r in enumerate(rows):
        a = vsdata.load_a(r["a_path"])
        b = vsdata.load_b(r["b_path"])
        pred = infer.predict_tiled(G, a, tile=args.tile, stride=args.stride, device=device)
        pred_u8 = pred.round().astype(np.uint8)
        b_u8 = b.round().astype(np.uint8)
        acc.add(pred_u8, b_u8)
        per_image.append({"name": r["name"], "split": r["split"],
                          "psnr": round(metrics.psnr(pred_u8, b_u8), 3),
                          "ssim": round(metrics.ssim(pred_u8, b_u8), 4)})
        Image.fromarray(pred_u8).save(
            os.path.join(args.out, "pred", r["name"].rsplit(".", 1)[0] + ".png"))
        if len(tiles) < args.grids:
            W = 420
            h = int(round(a.shape[0] * W / a.shape[1]))
            to_img = lambda x: Image.fromarray(x).resize((W, h), Image.LANCZOS)
            tiles.append((r["name"], to_img(a.round().astype(np.uint8)),
                          to_img(pred_u8), to_img(b_u8)))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(rows)}")

    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "split", "psnr", "ssim"])
        w.writeheader()
        w.writerows(per_image)

    s = acc.summary()
    print(f"{args.split}: n={s['n']}  PSNR={s['psnr']:.2f}  SSIM={s['ssim']:.4f}")
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"split={args.split} n={s['n']} psnr={s['psnr']:.3f} ssim={s['ssim']:.4f}\n")

    if tiles:
        th, tw = tiles[0][1].size
        canvas = Image.new("RGB", (tw * 3, (th + 16) * len(tiles)), "white")
        d = ImageDraw.Draw(canvas)
        for k, (name, a_img, p_img, b_img) in enumerate(tiles):
            y = k * (th + 16)
            canvas.paste(a_img, (0, y + 16))
            canvas.paste(p_img, (tw, y + 16))
            canvas.paste(b_img, (2 * tw, y + 16))
            d.text((3, y + 2), f"A  {name}", fill="black")
            d.text((tw + 3, y + 2), "pred", fill="black")
            d.text((2 * tw + 3, y + 2), "target", fill="black")
        canvas.save(os.path.join(args.out, "grid.png"))
        print("saved", os.path.join(args.out, "grid.png"))


if __name__ == "__main__":
    main()
