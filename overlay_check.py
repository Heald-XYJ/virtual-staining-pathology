"""1:1 structural overlay: A's high-frequency structure painted on B, cropped at native resolution."""
import os

import numpy as np
from PIL import Image, ImageDraw

import analyze_pairs as ap
from analyze_pairs import box_blur

ROOT = ap.ROOT
OUT = ap.OUT


def local_z(x, k=41):
    mu = box_blur(x, k)
    sd = np.sqrt(np.maximum(box_blur((x - mu) ** 2, k), 1e-6))
    return (x - mu) / (sd + 1e-3)


def dist_transform_bool(m, iters=2):
    m = m.copy()
    for _ in range(iters):
        p = np.pad(m, 1, mode="edge")
        m = (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | m)
    return m


def run(name, crops=3, cw=380, ch=300):
    a_path = None
    for s in ("train", "val"):
        p = os.path.join(ROOT, s, "A", name)
        if os.path.exists(p):
            a_path = p
    b_path = None
    for s in ("train", "val"):
        p = os.path.join(ROOT, s, "B", "transformed_" + name)
        if os.path.exists(p):
            b_path = p
    A = np.asarray(Image.open(a_path).convert("L"), dtype=np.float32)
    Bim = Image.open(b_path).convert("RGB")
    B = np.asarray(Bim, dtype=np.float32)

    z = local_z(A)
    strong = np.abs(z) > 2.2
    # keep the darker-than-local parts: nuclei / cell borders in phase contrast
    strong &= z < 0
    strong = dist_transform_bool(strong, 1)

    ov = B.copy()
    ov[strong] = ov[strong] * 0.25 + np.array([255, 40, 40]) * 0.75
    ov = ov.astype(np.uint8)

    dy, dx, pk = ap.phase_shift(ap.load_gray(a_path), ap.load_gray(b_path))
    r = ap.ncc(ap.highpass(ap.load_gray(a_path)), ap.highpass(ap.load_gray(b_path)))

    # choose crops with the most detected structure
    H, W = A.shape
    ys, xs = np.mgrid[0:H, 0:W]
    score = box_blur(strong.astype(np.float32), 121)
    cand = []
    for gy in range(0, H - ch, ch // 2):
        for gx in range(0, W - cw, cw // 2):
            cand.append((score[gy:gy + ch, gx:gx + cw].sum(), gy, gx))
    cand.sort(reverse=True)
    picks = []
    for sc, gy, gx in cand:
        if all(abs(gy - py) > ch * 0.7 or abs(gx - px) > cw * 0.7 for _, py, px in picks):
            picks.append((sc, gy, gx))
        if len(picks) == crops:
            break

    tiles = []
    for sc, gy, gx in picks:
        a_c = np.clip((A[gy:gy + ch, gx:gx + cw] - A.min()) / max(float(np.ptp(A)), 1) * 255, 0, 255).astype(np.uint8)
        b_c = ov[gy:gy + ch, gx:gx + cw]
        tiles.append((np.stack([a_c] * 3, -1), b_c, (gy, gx)))

    canvas = Image.new("RGB", (cw * 2 * len(tiles), ch + 20), "white")
    d = ImageDraw.Draw(canvas)
    for i, (a_c, b_c, pos) in enumerate(tiles):
        canvas.paste(Image.fromarray(a_c), (i * 2 * cw, 20))
        canvas.paste(Image.fromarray(b_c), (i * 2 * cw + cw, 20))
        d.text((i * 2 * cw + 2, 4), f"A raw crop @{pos}", fill="black")
        d.text((i * 2 * cw + cw + 2, 4), "B + A structure (red)", fill="black")
    path = os.path.join(OUT, "qc", f"overlay_{name[:-4]}.png")
    canvas.save(path)
    print(f"{name}: shift=({dy},{dx}) ncc={r:.3f} -> {path} size={canvas.size}")


if __name__ == "__main__":
    for n in ("1_1_1.jpg", "1_2_1.jpg", "27_1_1.jpg"):
        run(n)
