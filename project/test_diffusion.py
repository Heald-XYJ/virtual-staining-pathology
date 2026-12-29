"""Diagnostic: can the model denoise a real image back to itself?

If reconstruction from t=200/500 is good, model + sampler are consistent and the
problem is conditioning from pure noise. If reconstruction is garbage, the model or
the DDIM update is broken.

    python test_diffusion.py --ckpt /root/autodl-tmp/runs/diff2/best.pt \
        --out /root/autodl-tmp/runs/diff2/diag
"""
import argparse
import os

import torch
from PIL import Image, ImageDraw

import diffusion as df
import vsdata


def to_uint8(t):
    x = ((t.detach().float().cpu() + 1) * 127.5).clamp(0, 255)
    return x.permute(0, 2, 3, 1).numpy().astype("uint8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--ckpt", default="/root/autodl-tmp/runs/diff2/best.pt")
    p.add_argument("--out", default="/root/autodl-tmp/runs/diff2/diag")
    p.add_argument("--crop", type=int, default=384)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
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

    rows = vsdata.read_manifest(args.root, args.pairs, "val")[:2]
    ds = vsdata.PairDataset(args.root, args.pairs, "val", crop=args.crop,
                            augment=False, cell_bias=1)
    os.makedirs(args.out, exist_ok=True)

    tiles = []
    for idx, r in enumerate(rows):
        smp = ds[idx]
        a = torch.from_numpy(smp["a"]).permute(2, 0, 1)[None].to(device)
        b = torch.from_numpy(smp["b"]).permute(2, 0, 1)[None].to(device)
        for t0 in (200, 500, 800):
            g = torch.Generator(device="cpu").manual_seed(1000 + t0 + idx)
            noise = torch.randn(b.shape, generator=g).to(device)
            t = torch.full((1,), t0, device=device, dtype=torch.long)
            x = diff.q_sample(b, t, noise)
            rec = diff.ddim(model, a, steps=args.steps, t_start=t0, x_init=x)
            tiles.append((f"{r['name']} t0={t0}", a, b, x, rec))

    W = 300
    canvas = Image.new("RGB", (W * 4, (W + 18) * len(tiles)), "white")
    d = ImageDraw.Draw(canvas)
    for i, (name, a, b, x, rec) in enumerate(tiles):
        y = i * (W + 18)
        for j, (lab, t_) in enumerate([("A cond", a), ("B target", b),
                                       ("noised input", x), ("denoised", rec)]):
            im = Image.fromarray(to_uint8(t_)[0]).resize((W, W), Image.LANCZOS)
            canvas.paste(im, (j * W, y + 18))
            d.text((j * W + 3, y + 3), f"{lab}  [{name}]", fill="black")
    path = os.path.join(args.out, "reconstruct.png")
    canvas.save(path)
    print("saved", path, canvas.size)


if __name__ == "__main__":
    main()
