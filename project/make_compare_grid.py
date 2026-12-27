"""Build one side-by-side figure: input A | pix2pix v2 | diffusion | ground truth.

Both models are evaluated on identical 512 crops (same slicing rule as
sample_controlnet.py), so the columns are directly comparable.

    python make_compare_grid.py \
        --ckpt /root/autodl-tmp/runs/pix2pix_v2/best.pt \
        --diff /root/autodl-tmp/vs/edge_best/lora_0.4/pred \
        --out /root/autodl-tmp/vs/compare.png
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import models
import vsdata
from eval_extra import stain_mask


def label(img, text, font):
    w, h = img.size
    bar = 22
    canvas = Image.new("RGB", (w, h + bar), "white")
    canvas.paste(img, (0, bar))
    ImageDraw.Draw(canvas).text((4, 4), text, fill=(20, 20, 20), font=font)
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/vs/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/vs/data/pairs.csv")
    p.add_argument("--ckpt", default="/root/autodl-tmp/runs/pix2pix_v2/best.pt")
    p.add_argument("--diff", default="/root/autodl-tmp/vs/edge_best/lora_0.4/pred")
    p.add_argument("--out", default="/root/autodl-tmp/vs/compare.png")
    p.add_argument("--split", default="test")
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--thumb", type=int, default=300)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device)
    targs = ckpt.get("args", {}) or {}
    G = models.build_generator(base=targs.get("base", 64),
                               norm=targs.get("norm", "instance")).to(device).eval()
    G.load_state_dict(ckpt["G"])
    print(f"loaded v2 (epoch {ckpt.get('epoch')}), device={device}")

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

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
            t = torch.from_numpy((a / 127.5 - 1).astype(np.float32)).permute(2, 0, 1)[None].to(device)
            with torch.no_grad():
                out = G(t)
            v2 = (((out[0].permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5)
                  .clip(0, 255).round().astype(np.uint8))
            gt = b.round().astype(np.uint8)

            dp = os.path.join(args.diff, f"{stem}_c{k}.png")
            if not os.path.exists(dp):
                print("  skip (no diffusion output):", dp)
                continue
            diff = np.asarray(Image.open(dp).convert("RGB"), dtype=np.uint8)

            # rank by how much real stain is present, so the figure covers blank
            # fields and cell-dense fields rather than six near-identical crops
            frac = float(stain_mask(gt.astype(np.float64)).mean())
            items.append((frac, r["name"], k, a, v2, diff, gt))
    print(f"collected {len(items)} crops")

    if len(items) > args.rows:
        items.sort(key=lambda z: z[0])
        idx = np.linspace(0, len(items) - 1, args.rows).round().astype(int)
        items = [items[i] for i in idx]

    T = args.thumb
    panels = []
    for frac, name, k, a, v2, diff, gt in items:
        row = []
        for img, txt in ((a, "A (input)"), (v2, "pix2pix v2"),
                         (diff, "diffusion"), (gt, "ground truth")):
            arr = img if img.dtype == np.uint8 else np.clip(img, 0, 255).round().astype(np.uint8)
            im = Image.fromarray(arr).resize((T, T), Image.LANCZOS)
            row.append(label(im, txt, font))
        panels.append(row)

    pw, ph = panels[0][0].size
    gap = 6
    canvas = Image.new("RGB", (pw * 4 + gap * 3, ph * len(panels) + gap * (len(panels) - 1)), "white")
    for i, row in enumerate(panels):
        for j, im in enumerate(row):
            canvas.paste(im, (j * (pw + gap), i * (ph + gap)))
    canvas.save(args.out)
    print("saved", args.out, canvas.size)


if __name__ == "__main__":
    main()