"""Data pipeline for paired virtual staining.

Conventions
-----------
A : label-free / brightfield input, nearly grayscale and very low contrast.
B : stained target (Pap), RGB.

The manifest (pairs.csv) is the single source of truth; never rely on directory order.
All preprocessing here is torch-free so it can be checked on a laptop.
"""
import csv
import os

import numpy as np
from PIL import Image, ImageFilter

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


# ----------------------------------------------------------------------------- io
def read_manifest(root, csv_path, split=None):
    """Return list of dicts with absolute paths. a_rel / b_rel are relative to root."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if split and r["split"] != split:
                continue
            r = dict(r)
            r["a_path"] = os.path.join(root, r["a_rel"].replace("/", os.sep))
            r["b_path"] = os.path.join(root, r["b_rel"].replace("/", os.sep))
            rows.append(r)
    return rows


def robust_stretch(x, lo=2.0, hi=99.8):
    """Percentile stretch to 0..255 for a float array (per image)."""
    a, b = np.percentile(x, [lo, hi])
    if b - a < 1e-6:
        return np.zeros_like(x)
    return np.clip((x - a) / (b - a) * 255.0, 0.0, 255.0)


# Label-free images are brightfield with ~24 grey levels of dynamic range; a per-image
# stretch multiplies sensor/JPEG noise by ~10x on blank fields. A fixed window keeps the
# "amount of signal" meaningful and is identical at train and inference time.
A_LO, A_HI = 180.0, 235.0


def load_a(path, mode="global", lo=A_LO, hi=A_HI, stretch=(2.0, 99.8),
           min_range=40.0, preblur=0.6):
    """Label-free input -> float32 HxWx3 in 0..255.

    mode="global": fixed window lo..hi (recommended, stable, no noise amplification)
    mode="auto"  : per-image percentile stretch, with the range floored at min_range
    preblur      : light gaussian to suppress 8x8 JPEG blocking before stretching
    """
    im = Image.open(path).convert("L")
    if preblur:
        im = im.filter(ImageFilter.GaussianBlur(preblur))
    g = np.asarray(im, dtype=np.float32)
    if mode == "auto":
        a, b = np.percentile(g, stretch)
        b = max(b, a + min_range)
    else:
        a, b = lo, hi
    g = np.clip((g - a) / max(b - a, 1e-6) * 255.0, 0.0, 255.0)
    return np.stack([g, g, g], axis=-1)


def load_b(path):
    """Stained target -> float32 HxWx3 in 0..255."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


# ------------------------------------------------------------------- augmentation
def rand_crop(arrs, size, tries=1, bias=None):
    """Crop all arrays with identical coordinates. bias: HxW map, pick the crop with
    the largest bias mass (used to oversample cell-rich regions)."""
    h, w = arrs[0].shape[:2]
    ch = min(size, h)
    cw = min(size, w)
    if cw == w and ch == h:
        return arrs
    best, best_score = None, -1.0
    for _ in range(max(1, tries)):
        y = np.random.randint(0, h - ch + 1)
        x = np.random.randint(0, w - cw + 1)
        if bias is None:
            return [a[y:y + ch, x:x + cw] for a in arrs]
        score = bias[y:y + ch, x:x + cw].mean()
        if score > best_score:
            best_score, best = score, (y, x)
    y, x = best
    return [a[y:y + ch, x:x + cw] for a in arrs]


def augment_pair(a, b):
    """Geometric augmentation applied identically to input and target."""
    if np.random.rand() < 0.5:
        a, b = a[:, ::-1], b[:, ::-1]
    if np.random.rand() < 0.5:
        a, b = a[::-1], b[::-1]
    k = np.random.randint(4)
    if k:
        a, b = np.rot90(a, k), np.rot90(b, k)
    return np.ascontiguousarray(a), np.ascontiguousarray(b)


# ------------------------------------------------------------------------ dataset
class PairDataset:
    """Yields numpy arrays; torch's default collate converts them to tensors."""

    def __init__(self, root, csv_path, split, crop=256, augment=True,
                 cell_bias=4, a_mode="global", a_lo=A_LO, a_hi=A_HI, preblur=0.6, repeat=1):
        self.items = read_manifest(root, csv_path, split)
        if not self.items:
            raise RuntimeError(f"no samples for split={split!r} in {csv_path}")
        self.crop = crop
        self.augment = augment
        self.cell_bias = cell_bias
        self.a_mode = a_mode
        self.a_lo = a_lo
        self.a_hi = a_hi
        self.preblur = preblur
        self.repeat = repeat

    def __len__(self):
        return len(self.items) * self.repeat

    def __getitem__(self, i):
        r = self.items[i % len(self.items)]
        a = load_a(r["a_path"], mode=self.a_mode, lo=self.a_lo, hi=self.a_hi,
                        preblur=self.preblur)
        b = load_b(r["b_path"])
        if a.shape != b.shape:
            raise ValueError(f"shape mismatch {r['name']}: {a.shape} vs {b.shape}")

        # bias towards darker (cell-containing) regions of the label-free image
        bias = None
        if self.cell_bias > 1:
            g = a[..., 0]
            bias = np.clip((200.0 - g) / 200.0, 0.0, 1.0).astype(np.float32)

        a, b = rand_crop([a, b], self.crop,
                         tries=self.cell_bias if bias is not None else 1, bias=bias)
        if self.augment:
            a, b = augment_pair(a, b)

        a = a / 127.5 - 1.0
        b = b / 127.5 - 1.0
        return {"a": a.astype(np.float32), "b": b.astype(np.float32), "name": r["name"]}


# ------------------------------------------------------------------------ tiling
def hann_window(h, w, margin=1.0):
    wy = np.hanning(h) if h > 2 else np.ones(h)
    wx = np.hanning(w) if w > 2 else np.ones(w)
    win = np.outer(wy, wx).astype(np.float32)
    return np.maximum(win, 1e-3)


def make_condition(a, mode="gray"):
    """Build the ControlNet condition from the label-free image.

    a   : HxWx3 float32 in 0..255 (already contrast-normalised by load_a)
    mode: "gray" -> the image itself
          "edge" -> channel 0 = Sobel edge magnitude, channels 1-2 = the grey image.
                    On near-blank fields an edge map carries far more information than
                    the raw grey levels, which is why this is worth trying.

    Train and inference MUST use the same function, otherwise the condition distribution
    shifts silently.
    """
    if mode == "gray":
        return a
    g = a[..., 0]
    gy, gx = np.gradient(g)
    e = np.clip(np.hypot(gx, gy) * 4.0, 0, 255)
    return np.stack([e, g, g], axis=-1)
