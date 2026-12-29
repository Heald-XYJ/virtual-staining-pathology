"""Visual + numeric evidence that A (unlabeled) and B (stained) are the same field."""
import os

import numpy as np
from PIL import Image

from analyze_pairs import ROOT, OUT, box_blur, collect, load_gray

import analyze_pairs as ap

SEL = 5


def local_norm(x, k=61):
    mu = box_blur(x, k)
    sd = np.sqrt(np.maximum(box_blur((x - mu) ** 2, k), 1e-6))
    z = (x - mu) / (sd + 1e-3)
    z = np.clip(z, -2.5, 2.5)
    return ((z + 2.5) / 5.0 * 255).astype(np.uint8)


def robust_stretch(x, lo=1, hi=99.5):
    a, b = np.percentile(x, lo), np.percentile(x, hi)
    if b <= a:
        b = a + 1
    return np.clip((x - a) / (b - a) * 255, 0, 255).astype(np.uint8)


def to_rgb(g):
    return np.stack([g, g, g], axis=-1)


def corr(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    a -= a.mean(); b -= b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 1e-9 else 0.0


def main():
    pairs, _, _ = collect()
    rng = np.random.default_rng(7)
    idx = sorted(rng.choice(len(pairs), size=min(40, len(pairs)), replace=False))
    rows = []
    for i in idx:
        p = pairs[i]
        with Image.open(p["a"]) as im:
            A = np.asarray(im.convert("RGB"), dtype=np.float32)
        with Image.open(p["b"]) as im:
            B = np.asarray(im.convert("RGB"), dtype=np.float32)
        ag = A.mean(axis=2)
        bg = B.mean(axis=2)
        bsat = B.max(axis=2) - B.min(axis=2)
        abl = box_blur(ag, 41)
        bbl = box_blur(bg, 41)
        rows.append({
            "name": p["name"],
            "r_A_B": corr(abl, bbl),
            "r_A_dark": corr(abl, 255 - bbl),
            "r_A_sat": corr(abl, box_blur(bsat, 41)),
        })
    keys = ["r_A_B", "r_A_dark", "r_A_sat"]
    print("blurred (k=41) Pearson correlations, n=%d" % len(rows))
    for k in keys:
        v = np.array([r[k] for r in rows])
        print(f"  {k:9s} p10/p50/p90 = {np.percentile(v,10):+.2f} / {np.percentile(v,50):+.2f} / {np.percentile(v,90):+.2f}")

    # ---- montage: local-norm A | stretched A | B | A-edge overlay on B
    picks = [pairs[i] for i in idx[:SEL]]
    W = 380
    tiles = []
    for p in picks:
        with Image.open(p["a"]) as im:
            A = np.asarray(im.convert("L"), dtype=np.float32)
        with Image.open(p["b"]) as im:
            Bimg = im.convert("RGB")
            B = np.asarray(Bimg, dtype=np.float32)
            h = int(round(Bimg.height * W / Bimg.width))
            Bs = Bimg.resize((W, h), Image.LANCZOS)
        scale_y = A.shape[0] / B.shape[0]
        ln = local_norm(A)
        st = robust_stretch(A)
        # resize float maps to tile size
        ln_s = np.asarray(Image.fromarray(ln, "L").resize((W, h), Image.LANCZOS), dtype=np.float32)
        st_s = np.asarray(Image.fromarray(st, "L").resize((W, h), Image.LANCZOS), dtype=np.float32)
        ov = np.asarray(Bs, dtype=np.float32).copy()
        edge = (ln_s > 165)
        ov[edge] = ov[edge] * 0.35 + np.array([0, 255, 0]) * 0.65
        tiles.append((p["name"], to_rgb(ln_s).astype(np.uint8), to_rgb(st_s).astype(np.uint8),
                      np.asarray(Bs, dtype=np.uint8), ov.astype(np.uint8)))

    pad, head = 22, 0
    th, tw = tiles[0][1].shape[:2]
    canvas = Image.new("RGB", (tw * 4, len(tiles) * (th + pad) + head), "white")
    from PIL import ImageDraw
    d = ImageDraw.Draw(canvas)
    for r, (name, ln, st, b, ov) in enumerate(tiles):
        y = head + r * (th + pad) + pad
        canvas.paste(Image.fromarray(ln), (0, y))
        canvas.paste(Image.fromarray(st), (tw, y))
        canvas.paste(Image.fromarray(b), (2 * tw, y))
        canvas.paste(Image.fromarray(ov), (3 * tw, y))
        d.text((4, y - 15), f"A local-norm  {name}", fill="black")
        d.text((tw + 4, y - 15), "A contrast stretch", fill="black")
        d.text((2 * tw + 4, y - 15), "B target (Pap stain)", fill="black")
        d.text((3 * tw + 4, y - 15), "A high-contrast edges on B", fill="black")
    os.makedirs(os.path.join(OUT, "qc"), exist_ok=True)
    path = os.path.join(OUT, "qc", "evidence.png")
    canvas.save(path)
    print("saved", path, canvas.size)


if __name__ == "__main__":
    main()
