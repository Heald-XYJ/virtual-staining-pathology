"""Full-image inference with overlapping tiles (Hann blending)."""
import numpy as np
import torch

import vsdata


def predict_tiled(model, a_hwc, tile=256, stride=192, device="cuda", batch_tiles=1, pad=16):
    """a_hwc: float32 HxWx3 in 0..255. Returns float32 HxWx3 in 0..255.

    Each tile is reflect-padded by `pad` before the network and cropped back afterwards,
    which removes the border artefacts that otherwise show up as seams after blending.
    """
    model.eval()
    h, w = a_hwc.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.float32)
    wsum = np.zeros((h, w, 1), dtype=np.float32)
    win = vsdata.hann_window(tile, tile)[..., None]

    ys = list(range(0, max(h - tile, 0) + 1, stride))
    xs = list(range(0, max(w - tile, 0) + 1, stride))
    if ys[-1] + tile < h:
        ys.append(h - tile)
    if xs[-1] + tile < w:
        xs.append(w - tile)

    coords = [(y, x) for y in ys for x in xs]
    pad = min(pad, max(0, tile // 4))
    for i in range(0, len(coords), batch_tiles):
        chunk = coords[i:i + batch_tiles]
        crops = [a_hwc[y:y + tile, x:x + tile] for y, x in chunk]
        if pad:
            crops = [np.pad(c, ((pad, pad), (pad, pad), (0, 0)), mode="reflect") for c in crops]
        batch = np.stack(crops)
        batch = torch.from_numpy((batch / 127.5 - 1.0).astype(np.float32)).permute(0, 3, 1, 2).to(device)
        with torch.no_grad():
            if device == "cuda":
                with torch.autocast("cuda"):
                    pred = model(batch)
            else:
                pred = model(batch)
        pred = ((pred.float().cpu().numpy() + 1.0) * 127.5).transpose(0, 2, 3, 1)
        if pad:
            pred = pred[:, pad:pad + tile, pad:pad + tile]
        for (y, x), p in zip(chunk, pred):
            out[y:y + tile, x:x + tile] += p * win
            wsum[y:y + tile, x:x + tile] += win
    return np.clip(out / np.maximum(wsum, 1e-6), 0, 255)


def predict_full(model, a_path, a_mode="global", a_lo=vsdata.A_LO, a_hi=vsdata.A_HI, **kw):
    a = vsdata.load_a(a_path, mode=a_mode, lo=a_lo, hi=a_hi)
    return predict_tiled(model, a, **kw)
