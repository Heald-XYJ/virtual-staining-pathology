"""Audit every pair: alignment shift, structural correlation, signal strength.

Flags pairs worth eyeballing before spending GPU time.
"""
import csv
import os

import numpy as np
from PIL import Image, ImageDraw

import analyze_pairs as ap
from analyze_pairs import box_blur, highpass, load_gray, ncc, phase_shift

ROOT = ap.ROOT
OUT = ap.OUT
PAIRS = os.path.join(OUT, "dataset", "pairs.csv")


def stretch(x, lo=1, hi=99.5):
    a, b = np.percentile(x, lo), np.percentile(x, hi)
    if b <= a:
        b = a + 1
    return np.clip((x - a) / (b - a) * 255, 0, 255).astype(np.uint8)


def main():
    with open(PAIRS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"auditing {len(rows)} pairs")

    out = []
    for i, r in enumerate(rows):
        a_path = os.path.join(ROOT, r["a_rel"].replace("/", os.sep))
        b_path = os.path.join(ROOT, r["b_rel"].replace("/", os.sep))
        ga = load_gray(a_path)
        gb = load_gray(b_path)
        dy, dx, peak = phase_shift(ga, gb)
        r_hp = ncc(highpass(ga), highpass(gb))
        full_a = np.asarray(Image.open(a_path).convert("L"), dtype=np.float32)
        p2, p998 = np.percentile(full_a, [2, 99.8])
        with Image.open(b_path) as im:
            bb = np.asarray(im.convert("RGB"), dtype=np.float32)
        sat = float(np.mean(bb.max(axis=2) - bb.min(axis=2)))
        out.append({
            "pair_id": r["pair_id"], "group": r["group"], "name": r["name"], "split": r["split"],
            "dy": dy, "dx": dx, "ncc_hp": round(r_hp, 4), "a_p2": round(float(p2), 1),
            "a_p998": round(float(p998), 1), "a_range": round(float(p998 - p2), 1),
            "b_sat": round(sat, 2),
        })
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(rows)}")

    qpath = os.path.join(OUT, "dataset", "pair_quality.csv")
    with open(qpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    ncc_v = np.array([o["ncc_hp"] for o in out])
    sh = np.array([[o["dy"], o["dx"]] for o in out], dtype=float)
    print(f"ncc_hp  p1/p5/p50/p95: {np.percentile(ncc_v,[1,5,50,95]).round(3)}")
    print(f"|shift| p50/p95/max: {np.median(np.abs(sh)):.1f} "
          f"{np.percentile(np.abs(sh),95):.1f} {np.abs(sh).max():.0f}")

    bad = [o for o in out if o["ncc_hp"] < 0.35 or max(abs(o["dy"]), abs(o["dx"])) > 10]
    print(f"flagged (ncc<0.35 or |shift|>10): {len(bad)}")
    for o in bad[:15]:
        print(f"  {o['name']:16s} split={o['split']:5s} ncc={o['ncc_hp']:.3f} shift=({o['dy']},{o['dx']})")

    # review sheet of the 12 lowest-correlation pairs
    worst = sorted(out, key=lambda o: o["ncc_hp"])[:12]
    W = 260
    tiles = []
    for o in worst:
        r = next(x for x in rows if x["pair_id"] == o["pair_id"])
        A = Image.open(os.path.join(ROOT, r["a_rel"].replace("/", os.sep))).convert("L")
        A = Image.fromarray(stretch(np.asarray(A, dtype=np.float32))).convert("RGB")
        B = Image.open(os.path.join(ROOT, r["b_rel"].replace("/", os.sep))).convert("RGB")
        h = int(round(A.height * W / A.width))
        tiles.append((o, A.resize((W, h), Image.LANCZOS), B.resize((W, h), Image.LANCZOS)))

    th, tw = tiles[0][1].size
    cols = 4
    rowsn = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (tw * 2 * cols, rowsn * (th + 26)), "white")
    d = ImageDraw.Draw(canvas)
    for k, (o, a_img, b_img) in enumerate(tiles):
        rr, cc = divmod(k, cols)
        x, y = cc * tw * 2, rr * (th + 26)
        canvas.paste(a_img, (x, y + 26))
        canvas.paste(b_img, (x + tw, y + 26))
        d.text((x + 2, y + 2), f"{o['name']} ncc={o['ncc_hp']:.2f}", fill="black")
        d.text((x + 2, y + 13), f"shift=({o['dy']},{o['dx']})", fill="black")
    path = os.path.join(OUT, "qc", "worst_pairs.png")
    canvas.save(path)
    print("saved", path, canvas.size)


if __name__ == "__main__":
    main()
