"""Post-processing chain comparison, 7 columns on the SAME 512 crops.

Columns: A input | pix2pix v2 | pure diffusion | SDEdit 0.35 | safe (v2+nucfix)
         | vivid (sdedit+nucfix) | target B

Nothing is re-inferred: every prediction already exists on disk. This script only
slices the identical crops and arranges them, stamping each column header with the
measured metrics so the figure is self-contained in the report.

    python make_chain_grid.py --out /root/autodl-tmp/sheets/chain_grid.png
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import vsdata
from eval_extra import stain_mask

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

COLUMNS = [
    ("A  input", "", ""),
    ("pix2pix v2", "PSNR 26.48   dice .784", "nucleus recall 102.8%"),
    ("pure diffusion", "dice .847   dE 14.61", "hue span 2.62  COLLAPSE"),
    ("SDEdit 0.35", "PSNR 28.27   dice .799", "nucleus recall 74.6%  LOSS"),
    ("safe  v2+nucfix", "PSNR 27.63   dE 13.12", "nucleus recall 102.8%  BEST"),
    ("vivid  sdedit+nucfix", "PSNR 28.27", "nucleus recall 74.6%  LOSS"),
    ("B  target", "", ""),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--v2", default="/root/autodl-tmp/runs/pix2pix_v2/eval_crops512/pred")
    p.add_argument("--diff", default="/root/autodl-tmp/runs/edge_best/cnvaeftmse_1.4/pred")
    p.add_argument("--sdedit", default="/root/autodl-tmp/runs/edge_best/sdedit_0.35/pred")
    p.add_argument("--safe", default="/root/autodl-tmp/runs/edge_best/v2_nucfix/pred")
    p.add_argument("--vivid", default="/root/autodl-tmp/runs/edge_best/nucfix_over/pred")
    p.add_argument("--out", default="/root/autodl-tmp/sheets/chain_grid.png")
    p.add_argument("--split", default="test")
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--rows", type=int, default=6)
    args = p.parse_args()

    pred_dirs = [args.v2, args.diff, args.sdedit, args.safe, args.vivid]
    for d in pred_dirs:
        if not os.path.isdir(d):
            raise SystemExit("missing prediction dir: " + d)

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)[:args.limit]
    items = []
    for r in rows:
        a_full = vsdata.load_a(r["a_path"])
        b_full = vsdata.load_b(r["b_path"])
        h, w = a_full.shape[:2]
        stem = r["name"].rsplit(".", 1)[0]
        for k in range(args.crops):
            y = (h - args.res) * (k + 1) // (args.crops + 1)
            x = (w - args.res) * (k + 1) // (args.crops + 1)
            a = a_full[y:y + args.res, x:x + args.res]
            b = b_full[y:y + args.res, x:x + args.res]
            paths = [os.path.join(d, f"{stem}_c{k}.png") for d in pred_dirs]
            missing = [q for q in paths if not os.path.exists(q)]
            if missing:
                print(f"  skip {stem}_c{k}: missing {len(missing)} of 5 -> {missing[0]}")
                continue
            imgs = [Image.open(q).convert("RGB").resize((args.res, args.res), Image.LANCZOS)
                    for q in paths]
            frac = float(stain_mask(b.astype(np.float64)).mean())
            items.append((frac, stem, k, a, imgs, b))

    print(f"collected {len(items)} crops from {len(rows)} images")
    if not items:
        raise SystemExit("no crops matched all five prediction dirs")

    if len(items) > args.rows:
        items.sort(key=lambda z: z[0])
        idx = np.linspace(0, len(items) - 1, args.rows).round().astype(int)
        items = [items[i] for i in sorted(set(idx.tolist()))]

    try:
        fhd = ImageFont.truetype(FONT_PATH, 17)
        fsm = ImageFont.truetype(FONT_PATH, 15)
    except Exception:
        fhd = fsm = ImageFont.load_default()

    T = args.res
    head = 50
    ncol = len(COLUMNS)
    gap = 4
    sheet_w = ncol * T + (ncol - 1) * gap
    sheet_h = head + len(items) * (T + gap)
    canvas = Image.new("RGB", (sheet_w, sheet_h), "white")
    d = ImageDraw.Draw(canvas)

    for j, (title, line1, line2) in enumerate(COLUMNS):
        x0 = j * (T + gap)
        d.text((x0 + 5, 4), title, fill=(0, 0, 0), font=fhd)
        if line1:
            d.text((x0 + 5, 24), line1, fill=(40, 40, 40), font=fsm)
            d.text((x0 + 5, 40), line2, fill=(150, 20, 20) if "LOSS" in line2 or "COLLAPSE" in line2
                   else (20, 90, 30), font=fsm)

    for i, (frac, stem, k, a, imgs, b) in enumerate(items):
        y0 = head + i * (T + gap)
        canvas.paste(Image.fromarray(a.astype(np.uint8)), (0, y0))
        for j, im in enumerate(imgs):
            canvas.paste(im, ((j + 1) * (T + gap), y0))
        canvas.paste(Image.fromarray(np.clip(b, 0, 255).round().astype(np.uint8)),
                     ((ncol - 1) * (T + gap), y0))

    canvas.save(args.out)
    print(f"saved {args.out}  size={canvas.size[0]}x{canvas.size[1]}  rows={len(items)}")
    print("rows (stain fraction):", [f"{f:.3f}" for f, *_ in items])


if __name__ == "__main__":
    main()