"""LPIPS: perceptual similarity, the metric that rewards fine detail.

PSNR/SSIM are computed pixel-by-pixel and therefore favour smooth, conservative outputs
(which is exactly what pix2pix produces). LPIPS compares deep features, so it scores how
"perceptually alike" two images look — crisp texture and correct high-frequency structure
help rather than hurt.

This gives the diffusion model a fair shot at the dimension where it visibly wins: detail.

    pip install lpips
    python eval_lpips.py --pred-a .../pix2pix_v2/eval_crops512/pred \
                         --pred-b .../cnvaeftmse_1.4/pred --crops 2
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image

import vsdata


def to_tensor(img):
    """uint8 HxWx3 -> 1x3xHxW in [-1, 1] as LPIPS expects."""
    t = torch.from_numpy(img.astype(np.float32) / 127.5 - 1.0)
    return t.permute(2, 0, 1)[None]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--pred-a", required=True, help="e.g. pix2pix predictions")
    p.add_argument("--pred-b", required=True, help="e.g. diffusion predictions")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--net", default="alex", choices=["alex", "vgg"])
    p.add_argument("--name-a", default="pix2pix v2")
    p.add_argument("--name-b", default="diffusion")
    args = p.parse_args()

    import lpips
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loss_fn = lpips.LPIPS(net=args.net).to(device).eval()
    print(f"LPIPS backbone={args.net}  device={device}")

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)[:args.limit]
    va, vb = [], []
    for r in rows:
        gt_full = vsdata.load_b(r["b_path"]).round().astype(np.uint8)
        H, W = gt_full.shape[:2]
        stem = r["name"].rsplit(".", 1)[0]
        for k in range(args.crops):
            y = (H - args.res) * (k + 1) // (args.crops + 1)
            x = (W - args.res) * (k + 1) // (args.crops + 1)
            gt = gt_full[y:y + args.res, x:x + args.res]
            fa = os.path.join(args.pred_a, f"{stem}_c{k}.png")
            fb = os.path.join(args.pred_b, f"{stem}_c{k}.png")
            if not (os.path.exists(fa) and os.path.exists(fb)):
                continue
            gt_t = to_tensor(gt).to(device)
            with torch.no_grad():
                da = float(loss_fn(to_tensor(np.asarray(Image.open(fa).convert("RGB"))).to(device), gt_t).item())
                db = float(loss_fn(to_tensor(np.asarray(Image.open(fb).convert("RGB"))).to(device), gt_t).item())
            va.append(da)
            vb.append(db)

    if not va:
        raise SystemExit("no matching predictions found in both directories")

    ma, mb = float(np.mean(va)), float(np.mean(vb))
    print(f"\nn={len(va)} crops")
    print(f"  {args.name_a:16s} LPIPS = {ma:.4f}")
    print(f"  {args.name_b:16s} LPIPS = {mb:.4f}")
    better = args.name_b if mb < ma else args.name_a
    print(f"\n  lower is better -> {better} wins (gap {abs(mb - ma):.4f})")
    print(f"  relative: {(mb / ma - 1) * 100:+.1f}% for {args.name_b}")


if __name__ == "__main__":
    main()