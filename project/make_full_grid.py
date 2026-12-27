"""Figure for full-image results: input A | prediction | ground truth, at full resolution.

    python make_full_grid.py --pred /root/autodl-tmp/runs/edge_best/full --rows 3
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import vsdata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--rows", type=int, default=3)
    p.add_argument("--width", type=int, default=560, help="panel width in the figure")
    args = p.parse_args()

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)
    picked = []
    for r in rows:
        f = os.path.join(args.pred, r["name"])
        if os.path.exists(f):
            picked.append((r, f))
    if not picked:
        raise SystemExit(f"no predictions found under {args.pred}")

    if len(picked) > args.rows:
        idx = np.linspace(0, len(picked) - 1, args.rows).round().astype(int)
        picked = [picked[i] for i in idx]

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    panels = []
    for r, f in picked:
        a = vsdata.load_a(r["a_path"])
        gt = vsdata.load_b(r["b_path"])
        pr = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32)
        h, w = gt.shape[:2]
        tw = args.width
        th = int(round(h * tw / w))
        row = []
        for img, lb in ((a, "A (input)"), (pr, "diffusion (full image)"), (gt, "ground truth")):
            arr = img if img.dtype == np.uint8 else np.clip(img, 0, 255).round().astype(np.uint8)
            row.append((Image.fromarray(arr).resize((tw, th), Image.LANCZOS), lb))
        panels.append(row)

    bar, gap = 22, 8
    pw, ph = panels[0][0][0].size
    canvas = Image.new("RGB", (pw * 3 + gap * 2, (ph + bar) * len(panels) + gap * (len(panels) - 1)), "white")
    d = ImageDraw.Draw(canvas)
    for i, row in enumerate(panels):
        for j, (im, lb) in enumerate(row):
            ox, oy = j * (pw + gap), i * (ph + bar + gap)
            canvas.paste(im, (ox, oy + bar))
            d.text((ox + 4, oy + 4), lb, fill="black", font=font)
    canvas.save(args.out)
    print("saved", args.out, canvas.size)


if __name__ == "__main__":
    main()