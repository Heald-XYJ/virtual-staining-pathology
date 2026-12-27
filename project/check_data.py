"""Sanity-check the data pipeline WITHOUT torch: random crops, stats, preview grid.

Run anywhere with numpy + pillow:
    python check_data.py --root D:\\AIGC\\paired_virtual_staining --pairs dataset/pairs.csv
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw

import vsdata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\AIGC\paired_virtual_staining")
    ap.add_argument("--pairs", default=os.path.join(os.path.dirname(__file__), "..", "dataset", "pairs.csv"))
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "qc", "crops.png"))
    args = ap.parse_args()

    for split in ("train", "val", "test"):
        rows = vsdata.read_manifest(args.root, args.pairs, split)
        groups = {r["group"] for r in rows}
        print(f"{split:5s}: {len(rows):4d} pairs, {len(groups):3d} groups")
    tr = {r["group"] for r in vsdata.read_manifest(args.root, args.pairs, "train")}
    for s in ("val", "test"):
        o = {r["group"] for r in vsdata.read_manifest(args.root, args.pairs, s)}
        print(f"group overlap train/{s}: {len(tr & o)} (must be 0)")

    ds = vsdata.PairDataset(args.root, args.pairs, "train", crop=args.crop,
                            augment=False, cell_bias=4)
    print("dataset len:", len(ds))

    np.random.seed(0)
    all_rows = vsdata.read_manifest(args.root, args.pairs, "train")
    tiles = []
    for i in range(args.n):
        idx = np.random.randint(len(ds))
        smp = ds[idx]
        a = ((smp["a"] + 1) * 127.5).clip(0, 255).astype(np.uint8)
        b = ((smp["b"] + 1) * 127.5).clip(0, 255).astype(np.uint8)
        a_auto = vsdata.load_a(all_rows[idx]["a_path"], mode="auto").astype(np.uint8)
        tiles.append((smp["name"], a, a_auto, b))
        print(f"  {smp['name']:16s} a[{a.min():3d},{a.max():3d}] mean={a.mean():6.1f} "
              f"std={a.astype(np.float32).std():5.2f} | auto mean={a_auto.mean():6.1f} "
              f"| b mean={b.mean():6.1f}")

    cw = args.crop
    pad = 18
    canvas = Image.new("RGB", (cw * 3, args.n * (cw + pad)), "white")
    d = ImageDraw.Draw(canvas)
    for r, (name, a, a_auto, b) in enumerate(tiles):
        y = r * (cw + pad) + pad
        canvas.paste(Image.fromarray(a), (0, y))
        canvas.paste(Image.fromarray(a_auto), (cw, y))
        canvas.paste(Image.fromarray(b), (2 * cw, y))
        d.text((3, y - 14), f"A global  {name}", fill="black")
        d.text((cw + 3, y - 14), "A auto (per-image)", fill="black")
        d.text((2 * cw + 3, y - 14), "B", fill="black")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    canvas.save(args.out)
    print("saved", args.out, canvas.size)


if __name__ == "__main__":
    main()
