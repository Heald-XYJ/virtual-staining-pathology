"""Full-image DDIM inference + evaluation for the diffusion model.

Two sampling modes:
  --tile 0     whole image at once (needs H,W divisible by 8 after reflect padding)
  --tile 256   tile-by-tile with Hann blending. Use this when the model was trained on
               256 crops: sampling a 1150x900 image in one shot is out of distribution.

    python sample_diffusion.py --ckpt /root/autodl-tmp/runs/diff4/best.pt \
        --out /root/autodl-tmp/runs/diff4/eval --steps 50 --guidance 2.0 --tile 256
"""
import argparse
import csv
import math
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

import diffusion as df
import metrics
import vsdata


def pad_to(x, m=8):
    h, w = x.shape[-2:]
    ph = math.ceil(h / m) * m - h
    pw = math.ceil(w / m) * m - w
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


def sample_full(model, diff, cond, steps, guidance, tile, stride, seed=0, shared=True):
    """cond: 1x3xHxW in [-1,1]. Returns 1x3xHxW.

    shared=True gives every tile the corresponding slice of ONE noise field, so
    neighbouring tiles start from consistent noise. Independent per-tile noise is
    what produced the checkerboard colours in the first tiled attempt.
    """
    _, _, H, W = cond.shape
    if not tile or (H <= tile and W <= tile):
        c, h, w = pad_to(cond, 8)
        out = diff.ddim(model, c, steps=steps, guidance=guidance)
        return out[:, :, :h, :w]

    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(1, 3, H, W, generator=g).to(cond.device) if shared else None

    out = torch.zeros_like(cond)
    wsum = torch.zeros(1, 1, H, W, device=cond.device)
    win = torch.from_numpy(vsdata.hann_window(tile, tile)).to(cond.device)[None, None]
    ys = list(range(0, max(H - tile, 0) + 1, stride))
    xs = list(range(0, max(W - tile, 0) + 1, stride))
    if ys[-1] + tile < H:
        ys.append(H - tile)
    if xs[-1] + tile < W:
        xs.append(W - tile)
    for y in ys:
        for x in xs:
            c = cond[:, :, y:y + tile, x:x + tile]
            if noise is None:
                p = diff.ddim(model, c, steps=steps, guidance=guidance)
            else:
                x0 = noise[:, :, y:y + tile, x:x + tile]
                p = diff.ddim(model, c, steps=steps, guidance=guidance,
                              t_start=diff.T - 1, x_init=x0)
            out[:, :, y:y + tile, x:x + tile] += p * win
            wsum[:, :, y:y + tile, x:x + tile] += win
    return out / wsum.clamp(min=1e-6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--ckpt", default="/root/autodl-tmp/runs/diff/best.pt")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--out", default="/root/autodl-tmp/runs/diff/eval")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=2.0, help="CFG weight, 1.0 = off")
    p.add_argument("--tile", type=int, default=256, help="0 = whole image at once")
    p.add_argument("--stride", type=int, default=192)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--grids", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--indep-noise", action="store_true",
                   help="give every tile its own noise (old buggy behaviour, for comparison)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device)
    targs = ckpt.get("args", {}) or {}
    T = ckpt.get("T", targs.get("T", 1000))
    model = df.TimeUNet(in_nc=6, out_nc=3, base=targs.get("base", 64)).to(device)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    diff = df.Diffusion(T=T, schedule=targs.get("schedule", "linear"), device=device)
    print(f"loaded {args.ckpt} (epoch {ckpt.get('epoch')}, val_l1 {ckpt.get('val_l1'):.4f}, "
          f"T={T}, sched={targs.get('schedule', 'linear')}), device={device}")
    print(f"sampling: steps={args.steps} guidance={args.guidance} "
          f"tile={args.tile or 'full'} stride={args.stride}")

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(os.path.join(args.out, "pred"), exist_ok=True)

    per_image, tiles = [], []
    for i, r in enumerate(rows):
        a_np = vsdata.load_a(r["a_path"])
        b_np = vsdata.load_b(r["b_path"])
        cond = torch.from_numpy((a_np / 127.5 - 1.0).astype(np.float32))
        cond = cond.permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            pred = sample_full(model, diff, cond, args.steps, args.guidance,
                               args.tile, args.stride, seed=args.seed + i,
                               shared=not args.indep_noise)
        pred_u8 = ((pred[0].permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5)
        pred_u8 = pred_u8.clip(0, 255).round().astype(np.uint8)
        b_u8 = b_np.round().astype(np.uint8)

        per_image.append({"name": r["name"], "split": r["split"],
                          "psnr": round(metrics.psnr(pred_u8, b_u8), 3),
                          "ssim": round(metrics.ssim(pred_u8, b_u8), 4)})
        Image.fromarray(pred_u8).save(
            os.path.join(args.out, "pred", r["name"].rsplit(".", 1)[0] + ".png"))

        if len(tiles) < args.grids:
            W = 420
            hh = int(round(a_np.shape[0] * W / a_np.shape[1]))
            small = lambda x: Image.fromarray(x).resize((W, hh), Image.LANCZOS)
            tiles.append((r["name"], small(a_np.round().astype(np.uint8)),
                          small(pred_u8), small(b_u8)))
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(rows)}")

    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "split", "psnr", "ssim"])
        w.writeheader()
        w.writerows(per_image)

    ps = float(np.mean([x["psnr"] for x in per_image]))
    ss = float(np.mean([x["ssim"] for x in per_image]))
    print(f"{args.split}: n={len(per_image)}  PSNR={ps:.2f}  SSIM={ss:.4f}  "
          f"(steps={args.steps}, guidance={args.guidance})")
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"split={args.split} n={len(per_image)} psnr={ps:.3f} ssim={ss:.4f} "
                f"steps={args.steps} guidance={args.guidance}\n")

    if tiles:
        th, tw = tiles[0][1].size
        canvas = Image.new("RGB", (tw * 3, (th + 16) * len(tiles)), "white")
        d = ImageDraw.Draw(canvas)
        for k, (name, a_img, p_img, b_img) in enumerate(tiles):
            y = k * (th + 16)
            canvas.paste(a_img, (0, y + 16))
            canvas.paste(p_img, (tw, y + 16))
            canvas.paste(b_img, (2 * tw, y + 16))
            d.text((3, y + 2), f"A  {name}", fill="black")
            d.text((tw + 3, y + 2), "DDIM sample", fill="black")
            d.text((2 * tw + 3, y + 2), "target", fill="black")
        canvas.save(os.path.join(args.out, "grid.png"))
        print("saved", os.path.join(args.out, "grid.png"))


if __name__ == "__main__":
    main()
