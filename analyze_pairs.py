"""Dataset QC for paired virtual staining: pairing integrity, image stats, A/B alignment."""
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageFilter

ROOT = r"D:\AIGC\paired_virtual_staining"
OUT = r"C:\Users\zyx\Documents\deepseek-harness\default-workspace\virtual_staining"


def collect():
    pairs, a_only, b_only = [], [], []
    for split in ("train", "val"):
        a_dir = os.path.join(ROOT, split, "A")
        b_dir = os.path.join(ROOT, split, "B")
        a = {f: os.path.join(a_dir, f) for f in os.listdir(a_dir)}
        b = {}
        for f in os.listdir(b_dir):
            stem = f[len("transformed_"):] if f.startswith("transformed_") else f
            b[stem] = os.path.join(b_dir, f)
        for name, ap in sorted(a.items()):
            if name in b:
                pairs.append({"name": name, "split": split, "a": ap, "b": b[name]})
            else:
                a_only.append({"name": name, "split": split, "a": ap})
        for name in b:
            if name not in a:
                b_only.append({"name": name, "split": split, "b": b[name]})
    return pairs, a_only, b_only


def probe(path):
    with Image.open(path) as im:
        info = {
            "w": im.width, "h": im.height, "mode": im.mode,
            "size_kb": round(os.path.getsize(path) / 1024, 1),
        }
        exif = im.getexif()
        info["software"] = str(exif.get(305, ""))[:60]
        q = getattr(im, "quantization", None)
        info["qtable0"] = q[0][:8] if q else None
    return info


def load_gray(path, width=384):
    with Image.open(path) as im:
        im = im.convert("L")
        h = int(round(im.height * width / im.width))
        return np.asarray(im.resize((width, h), Image.BOX), dtype=np.float32)


def box_blur(x, k=15):
    """Separable moving-average blur via integral image (PIL lacks GaussianBlur on 'F')."""
    p = k // 2
    xp = np.pad(x, ((p, p), (p, p)), mode="reflect")
    c = np.cumsum(np.cumsum(xp, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    h, w = x.shape
    return (c[k:k + h, k:k + w] - c[0:h, k:k + w]
            - c[k:k + h, 0:w] + c[0:h, 0:w]) / float(k * k)


def highpass(x, sigma=6.0):
    return x - box_blur(x, int(sigma * 2) | 1)


def phase_shift(a, b):
    ha, hb = highpass(a), highpass(b)
    z = np.fft.fft2(ha) * np.conj(np.fft.fft2(hb))
    z /= np.abs(z) + 1e-8
    corr = np.fft.ifft2(z).real
    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
    h, w = a.shape
    dy = iy - h if iy > h // 2 else iy
    dx = ix - w if ix > w // 2 else ix
    return int(dy), int(dx), float(corr.max())


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = (np.linalg.norm(a) * np.linalg.norm(b))
    return float((a * b).sum() / d) if d > 1e-8 else 0.0


def stretch(x):
    lo, hi = np.percentile(x, 2), np.percentile(x, 99.5)
    if hi <= lo:
        hi = lo + 1
    return np.clip((x - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def main():
    pairs, a_only, b_only = collect()
    print(f"pairs={len(pairs)}  A-only={len(a_only)}  B-only={len(b_only)}")
    for x in a_only:
        print("  unmatched A:", x["split"], x["name"])
    for x in b_only:
        print("  unmatched B:", x["split"], x["name"])

    split_of_b = defaultdict(list)
    for p in pairs:
        split_of_b[p["name"]].append(p["split"])
    cross = sum(1 for v in split_of_b.values() if len(set(v)) > 1)

    # ---- per-image properties
    props = {"A": Counter(), "B": Counter()}
    modes, sizes = Counter(), Counter()
    soft = Counter()
    qtables = Counter()
    for p in pairs[:120]:
        for side in ("a", "b"):
            info = probe(p[side])
            modes[(side, info["mode"])] += 1
            sizes[(side, info["w"], info["h"])] += 1
            soft[(side, info["software"])] += 1
            qtables[(side, tuple(info["qtable0"]) if info["qtable0"] else None)] += 1

    # ---- intensity stats
    rng = np.random.default_rng(0)
    idx = rng.choice(len(pairs), size=min(120, len(pairs)), replace=False)
    stats = {"A": [], "B": []}
    sat = {"A": [], "B": []}
    scores = []
    shifts = []
    for i in idx:
        p = pairs[i]
        with Image.open(p["a"]) as im:
            arr_a = np.asarray(im.convert("RGB"), dtype=np.float32)
        with Image.open(p["b"]) as im:
            arr_b = np.asarray(im.convert("RGB"), dtype=np.float32)
        for side, arr in (("A", arr_a), ("B", arr_b)):
            g = arr.mean(axis=2)
            stats[side].append((g.mean(), g.std(), np.percentile(g, 1), np.percentile(g, 99)))
            sat[side].append(float(np.mean(arr.max(axis=2) - arr.min(axis=2))))
        ga = load_gray(p["a"])
        gb = load_gray(p["b"])
        dy, dx, pk = phase_shift(ga, gb)
        shifts.append((p["name"], dy, dx, pk, ncc(highpass(ga), highpass(gb))))

    def agg(rows):
        a = np.array(rows)
        return {k: [round(float(v), 3) for v in np.percentile(a[:, j], [10, 50, 90])]
                for j, k in enumerate(["mean", "std", "p1", "p99"])}

    report = {
        "totals": {"pairs": len(pairs), "a_only": len(a_only), "b_only": len(b_only)},
        "pairs_split_inconsistent": cross,
        "split_counts": dict(Counter(p["split"] for p in pairs)),
        "modes": {f"{k[0]}/{k[1]}": v for k, v in modes.items()},
        "sizes": {f"{k[0]}:{k[1]}x{k[2]}": v for k, v in sizes.items()},
        "software": {f"{k[0]}:{k[1]!r}": v for k, v in soft.most_common(6)},
        "qtables_top": [{str(k): v} for k, v in qtables.most_common(4)],
        "intensity_A": agg(stats["A"]),
        "intensity_B": agg(stats["B"]),
        "saturation_A": [round(float(v), 2) for v in np.percentile(sat["A"], [10, 50, 90])],
        "saturation_B": [round(float(v), 2) for v in np.percentile(sat["B"], [10, 50, 90])],
    }
    sh = np.array([[s[1], s[2]] for s in shifts], dtype=float)
    report["shift_px_at_384"] = {
        "abs_median": [float(np.median(np.abs(sh[:, 0]))), float(np.median(np.abs(sh[:, 1])))],
        "p90_abs": [float(np.percentile(np.abs(sh[:, 0]), 90)), float(np.percentile(np.abs(sh[:, 1]), 90))],
        "frac_shift_gt4px": float(np.mean((np.abs(sh) > 4).any(axis=1))),
    }
    report["ncc_hp_A_vs_B"] = [round(float(v), 3) for v in np.percentile([s[4] for s in shifts], [10, 50, 90])]
    report["peak"] = [round(float(v), 3) for v in np.percentile([s[3] for s in shifts], [10, 50, 90])]

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False)[:4000])

    with open(os.path.join(OUT, "pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "split", "a_path", "b_path", "shift_dy", "shift_dx", "ncc"])
        look = {s[0]: s for s in shifts}
        for p in pairs:
            s = look.get(p["name"], ("", "", "", "", ""))
            w.writerow([p["name"], p["split"], p["a"], p["b"], s[1], s[2], s[4] if s[0] else ""])

    with open(os.path.join(OUT, "shifts.tsv"), "w", encoding="utf-8") as f:
        f.write("name\tdy\tdx\tpeak\tncc\n")
        for s in sorted(shifts, key=lambda t: -abs(t[1]) - abs(t[2])):
            f.write(f"{s[0]}\t{s[1]}\t{s[2]}\t{s[3]:.4f}\t{s[4]:.3f}\n")
    print("wrote pairs.csv, shifts.tsv, report.json")


if __name__ == "__main__":
    main()
