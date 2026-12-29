"""Pixel metrics for virtual staining (numpy only, no scikit-image dependency)."""
import numpy as np


def _box(x, k):
    p = k // 2
    xp = np.pad(x, ((p, p), (p, p)), mode="reflect")
    c = np.cumsum(np.cumsum(xp, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)), mode="constant")
    h, w = x.shape
    return (c[k:k + h, k:k + w] - c[0:h, k:k + w] - c[k:k + h, 0:w] + c[0:h, 0:w]) / float(k * k)


def psnr(a, b, data_range=255.0):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(data_range ** 2 / mse))


def ssim(a, b, data_range=255.0, k=11):
    """Mean SSIM over channels. a, b: HxWx3 (or HxW) uint8/float."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.ndim == 2:
        a, b = a[..., None], b[..., None]
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    out = []
    for c in range(a.shape[2]):
        x, y = a[..., c], b[..., c]
        mx, my = _box(x, k), _box(y, k)
        sxx = _box(x * x, k) - mx * mx
        syy = _box(y * y, k) - my * my
        sxy = _box(x * y, k) - mx * my
        num = (2 * mx * my + c1) * (2 * sxy + c2)
        den = (mx ** 2 + my ** 2 + c1) * (sxx + syy + c2)
        out.append((num / den).mean())
    return float(np.mean(out))


class MetricAccumulator:
    def __init__(self):
        self.psnr, self.ssim, self.n = [], [], 0

    def add(self, pred, target):
        self.psnr.append(psnr(pred, target))
        self.ssim.append(ssim(pred, target))
        self.n += 1

    def summary(self):
        return {
            "n": self.n,
            "psnr": float(np.mean(self.psnr)) if self.psnr else 0.0,
            "ssim": float(np.mean(self.ssim)) if self.ssim else 0.0,
        }
