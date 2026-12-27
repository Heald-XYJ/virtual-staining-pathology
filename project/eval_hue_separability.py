"""Is the eosinophilic / basophilic cue even present in the grey input?

Before spending hours on architecture changes, check whether the information exists at
all. A linear classifier on local statistics of the *input* image tries to predict the
sign of the target's Lab `a`: positive = eosinophilic (pink), negative = basophilic (blue).

  * accuracy >> 50%  -> the cue is there; the model is failing to use it (architecture work
                        is worth doing)
  * accuracy ~= 50%  -> the cue is not in the input at this scale; no model can recover it,
                        and the only fix is a different imaging modality

    python eval_hue_separability.py
"""
import argparse

import numpy as np
from PIL import Image

import vsdata
from color_calibrate import rgb_to_lab


def box_mean(img, k):
    """Mean over a k x k window, via an integral image.

    k is forced odd: with an even window the integral-image indexing returns H+1 rows
    instead of H, which breaks the stacking of features.
    """
    k = int(k) | 1
    pad = k // 2
    p = np.pad(img, pad, mode="edge")
    cs = np.cumsum(np.cumsum(p, 0), 1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    return (cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]) / (k * k)


def features(a_gray, k):
    """Local statistics of the grey input around each pixel."""
    m = box_mean(a_gray, k)
    sq = box_mean(a_gray ** 2, k)
    std = np.sqrt(np.maximum(sq - m ** 2, 1e-6))
    gy, gx = np.gradient(a_gray)
    g = box_mean(np.hypot(gx, gy), k)
    # a second, wider context: how does this neighbourhood compare to its surroundings
    m2 = box_mean(a_gray, k * 4)
    return np.stack([m, std, g, m2, m - m2], axis=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--window", type=int, default=31)
    p.add_argument("--n-train", type=int, default=0, help="0 = all rows")
    args = p.parse_args()

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)
    if args.n_train:
        rows = rows[:args.n_train]

    X, y = [], []
    for r in rows:
        a = vsdata.load_a(r["a_path"])
        b = vsdata.load_b(r["b_path"])
        H, W = a.shape[:2]
        if H < args.res or W < args.res:
            continue
        y0 = (H - args.res) // 2
        x0 = (W - args.res) // 2
        a = a[y0:y0 + args.res, x0:x0 + args.res]
        b = b[y0:y0 + args.res, x0:x0 + args.res]
        lab = rgb_to_lab(b.astype(np.float64))
        ch = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
        stain = ch > 10.0
        if stain.sum() < 2000:
            continue
        F = features(a[..., 0], args.window)
        # subsample stained pixels to keep the arrays manageable
        idx = np.flatnonzero(stain.ravel())
        if idx.size > 4000:
            idx = np.random.default_rng(0).choice(idx, 4000, replace=False)
        X.append(F.reshape(-1, F.shape[-1])[idx])
        y.append((lab[..., 1].ravel()[idx] > 0).astype(np.float32))

    if not X:
        raise SystemExit("no usable crops")

    X = np.concatenate(X, 0)
    y = np.concatenate(y, 0)
    print(f"samples={len(y)}  features={X.shape[1]}  eosinophilic share={y.mean()*100:.1f}%")

    # standardise, then fit a plain logistic regression with numpy (no sklearn needed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    n = len(y)
    perm = np.random.default_rng(0).permutation(n)
    cut = int(n * 0.75)
    tr, te = perm[:cut], perm[cut:]
    Xtr, ytr = Xs[tr], y[tr]
    Xte, yte = Xs[te], y[te]

    Xtr1 = np.concatenate([Xtr, np.ones((len(Xtr), 1), np.float32)], 1)
    Xte1 = np.concatenate([Xte, np.ones((len(Xte), 1), np.float32)], 1)
    w = np.zeros(Xtr1.shape[1], np.float32)
    lr, l2 = 0.5, 1e-3
    for _ in range(400):
        z = Xtr1 @ w
        pr = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        grad = Xtr1.T @ (pr - ytr) / len(ytr) + l2 * w
        w -= lr * grad

    def acc(Xa, ya):
        pr = 1 / (1 + np.exp(-np.clip(Xa @ w, -30, 30)))
        return float(((pr > 0.5).astype(np.float32) == ya).mean())

    base = max(yte.mean(), 1 - yte.mean())
    print(f"\n{'majority-class baseline':30s} {base*100:6.2f}%")
    print(f"{'logistic regression (train)':30s} {acc(Xtr1, ytr)*100:6.2f}%")
    print(f"{'logistic regression (test)':30s} {acc(Xte1, yte)*100:6.2f}%")
    a = acc(Xte1, yte)
    print()
    if a > 0.80:
        print("-> the cue IS in the input. Architecture work can plausibly recover it.")
    elif a > 0.65:
        print("-> the cue is partially present. Expect only partial improvement from any model.")
    else:
        print("-> the cue is NOT reliably in the input at this scale.")
        print("   No architecture change can fix this; a different modality is required.")


if __name__ == "__main__":
    main()