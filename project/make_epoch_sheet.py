"""One tall sheet: one row per training epoch, three columns.

The training scripts already write <run>/samples/epochNNN.png, which is
3 columns (A input | prediction | target B) x N stacked validation samples.
For a single screenshot that is unreadable: it shows one epoch only.

This script slices ONE chosen validation row out of every epoch's grid and
stacks the requested epochs vertically with an "epoch N" label on the left,
so the colour/quality progression across training fits in one picture.

    python make_epoch_sheet.py \
        --samples /root/autodl-tmp/runs/pix2pix_v2/samples \
        --out /root/autodl-tmp/runs/pix2pix_v2/epoch_sheet.png

Works for any run whose save_grid used the same 3-column layout
(pix2pix: 256px cells, controlnet: 512px cells). Cell size is inferred.
"""
import argparse
import csv
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def list_epochs(d):
    """[(epoch_int, filename), ...] sorted, from epochNNN.png only (steps ignored)."""
    out = []
    for f in os.listdir(d):
        m = re.match(r"^epoch(\d+)\.png$", f)
        if m:
            out.append((int(m.group(1)), f))
    return sorted(out)


def load_metrics(run_dir):
    """epoch -> (val_l1, val_psnr) strings, if the run wrote metrics.csv."""
    p = os.path.join(run_dir, "metrics.csv")
    if not os.path.isfile(p):
        return {}
    m = {}
    with open(p, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            try:
                m[int(r["epoch"])] = (r.get("val_l1", ""), r.get("val_psnr", ""))
            except (KeyError, ValueError):
                continue
    return m


def pick(all_eps, wanted, n):
    """Explicit --epochs list if given, else n evenly spaced epochs (includes ends)."""
    have = dict(all_eps)
    if wanted:
        sel = [(e, f"epoch{e:03d}.png") for e in wanted if e in have]
        if not sel:
            raise SystemExit(f"none of {wanted} exist; available: {sorted(have)[:5]} ... "
                             f"{sorted(have)[-5:]}")
        return sel
    if len(all_eps) <= n:
        return all_eps
    idx = np.linspace(0, len(all_eps) - 1, n).round().astype(int)
    return [all_eps[i] for i in sorted(set(idx.tolist()))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", required=True, help="the run's samples/ directory")
    p.add_argument("--out", required=True)
    p.add_argument("--row", type=int, default=0,
                   help="which stacked validation sample to keep (0..N-1); -1 = all rows")
    p.add_argument("--pick", type=int, default=12, help="epochs to show when --epochs is omitted")
    p.add_argument("--epochs", type=str, default="",
                   help="explicit list, e.g. 1,5,10,20,30,50,75,100,125,150")
    p.add_argument("--label-w", type=int, default=124)
    p.add_argument("--gap", type=int, default=5)
    args = p.parse_args()

    eps = list_epochs(args.samples)
    if not eps:
        raise SystemExit("no epochNNN.png in " + args.samples)

    wanted = [int(x) for x in args.epochs.split(",") if x.strip()] if args.epochs.strip() else []
    sel = pick(eps, wanted, args.pick)

    run_dir = os.path.dirname(os.path.abspath(args.samples))
    met = load_metrics(run_dir)

    first = Image.open(os.path.join(args.samples, sel[0][1])).convert("RGB")
    W, H = first.size
    if W % 3:
        raise SystemExit(f"width {W} is not 3 columns")
    cw = W // 3
    nrow = H // cw
    if nrow < 1:
        raise SystemExit(f"height {H} smaller than cell {cw}")
    rows = list(range(nrow)) if args.row < 0 else [min(max(args.row, 0), nrow - 1)]

    try:
        font = ImageFont.truetype(FONT, 16)
        fsm = ImageFont.truetype(FONT, 12)
        fhd = ImageFont.truetype(FONT, 15)
    except Exception:
        font = fsm = fhd = ImageFont.load_default()

    head = 30
    block_h = len(rows) * cw
    lw = args.label_w
    sheet_w = lw + W
    sheet_h = head + len(sel) * (block_h + args.gap)
    canvas = Image.new("RGB", (sheet_w, sheet_h), "white")
    d = ImageDraw.Draw(canvas)

    titles = ["A  input (unrendered)", "rendered (prediction)", "B  target (original)"]
    for j, t in enumerate(titles):
        d.text((lw + j * cw + 6, 6), t, fill=(0, 0, 0), font=fhd)

    for i, (ep, fn) in enumerate(sel):
        y = head + i * (block_h + args.gap)
        img = Image.open(os.path.join(args.samples, fn)).convert("RGB")
        strip = Image.new("RGB", (W, block_h), "white")
        for k, r in enumerate(rows):
            strip.paste(img.crop((0, r * cw, W, (r + 1) * cw)), (0, k * cw))
        canvas.paste(strip, (lw, y))

        cy = y + block_h // 2
        d.text((6, cy - 18), f"epoch {ep}", fill=(0, 0, 0), font=font)
        if ep in met:
            l1, psnr = met[ep]
            d.text((6, cy + 2), f"l1 {l1[:6]}", fill=(70, 70, 70), font=fsm)
            d.text((6, cy + 17), f"psnr {psnr[:5]}", fill=(70, 70, 70), font=fsm)
        d.line([(0, y + block_h + args.gap // 2), (sheet_w, y + block_h + args.gap // 2)],
               fill=(215, 215, 215))

    canvas.save(args.out)
    print(f"saved {args.out}  size={canvas.size[0]}x{canvas.size[1]}  "
          f"epochs={[e for e, _ in sel]}  row={rows} of {nrow}  cells={cw}px")


if __name__ == "__main__":
    main()