"""Render one sample group: its 4 fields, A (contrast enhanced) next to B, with real paths."""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

import analyze_pairs as ap

ROOT = ap.ROOT
OUT = ap.OUT


def robust_stretch(x, lo=1, hi=99.5):
    a, b = np.percentile(x, lo), np.percentile(x, hi)
    if b <= a:
        b = a + 1
    return np.clip((x - a) / (b - a) * 255, 0, 255).astype(np.uint8)


def pair_paths(group):
    a_dir = {}
    b_dir = {}
    for s in ("train", "val"):
        for f in os.listdir(os.path.join(ROOT, s, "A")):
            a_dir[f] = os.path.join(ROOT, s, "A", f)
        for f in os.listdir(os.path.join(ROOT, s, "B")):
            stem = f[len("transformed_"):] if f.startswith("transformed_") else f
            b_dir[stem] = os.path.join(ROOT, s, "B", f)
    names = sorted(n for n in a_dir if n.split("_")[0] == str(group))
    return [(n, a_dir[n], b_dir.get(n)) for n in names]


def sheet(group, W=430):
    rows = pair_paths(group)
    tiles = []
    for name, pa, pb in rows:
        with Image.open(pa) as im:
            A = np.asarray(im.convert("L"), dtype=np.float32)
        st = Image.fromarray(robust_stretch(A), "L")
        h = int(round(st.height * W / st.width))
        Aimg = st.convert("RGB").resize((W, h), Image.LANCZOS)
        Bimg = Image.open(pb).convert("RGB").resize((W, h), Image.LANCZOS) if pb else None
        tiles.append((name, pa, pb, Aimg, Bimg))

    pad = 26
    th, tw = tiles[0][3].size
    canvas = Image.new("RGB", (tw * 2 + 8, len(tiles) * (th + pad)), "white")
    d = ImageDraw.Draw(canvas)
    for r, (name, pa, pb, Aimg, Bimg) in enumerate(tiles):
        y = r * (th + pad) + pad
        canvas.paste(Aimg, (0, y))
        d.text((3, y - 22), f"A  {name}", fill="black")
        d.text((3, y - 10), os.path.dirname(pa).replace(ROOT + os.sep, ""), fill=(90, 90, 90))
        if Bimg:
            canvas.paste(Bimg, (tw + 8, y))
            d.text((tw + 11, y - 22), f"B  transformed_{name}", fill="black")
            d.text((tw + 11, y - 10), os.path.dirname(pb).replace(ROOT + os.sep, ""), fill=(90, 90, 90))
    path = os.path.join(OUT, "qc", f"group_{group}.png")
    canvas.save(path)
    return path, canvas.size, rows


def ncc(a, b):
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 1e-8 else 0.0


def field_similarity(group):
    rows = pair_paths(group)
    imgs = []
    for name, pa, _ in rows:
        with Image.open(pa) as im:
            imgs.append(np.asarray(im.convert("L").resize((192, 150), Image.BOX), dtype=np.float32))
    out = []
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            out.append((rows[i][0], rows[j][0], ncc(imgs[i], imgs[j])))
    return out


if __name__ == "__main__":
    g = sys.argv[1] if len(sys.argv) > 1 else "1"
    path, size, rows = sheet(g)
    print("saved", path, size)
    for name, pa, pb in rows:
        print(f"  A: {pa}")
        print(f"  B: {pb}")
    print("pairwise NCC among the 4 A fields:")
    for a, b, v in field_similarity(g):
        print(f"  {a} vs {b}: {v:+.3f}")
