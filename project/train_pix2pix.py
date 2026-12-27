"""pix2pix baseline: label-free (A) -> stained (B).

AutoDL usage:
    python train_pix2pix.py --root /root/autodl-tmp/data/paired_virtual_staining \
        --pairs /root/autodl-tmp/data/pairs.csv --out /root/autodl-tmp/runs/pix2pix
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

import models
import vsdata


def to_uint8(t):
    """tensor in [-1,1], NCHW -> uint8 NHWC"""
    x = ((t.detach().float().cpu() + 1.0) * 127.5).clamp(0, 255)
    return x.permute(0, 2, 3, 1).numpy().astype(np.uint8)


def save_grid(a, pred, b, path, n=4):
    a, pred, b = to_uint8(a)[:n], to_uint8(pred)[:n], to_uint8(b)[:n]
    h, w = a.shape[1:3]
    canvas = Image.new("RGB", (w * 3, h * len(a)), "white")
    for i in range(len(a)):
        canvas.paste(Image.fromarray(a[i]), (0, i * h))
        canvas.paste(Image.fromarray(pred[i]), (w, i * h))
        canvas.paste(Image.fromarray(b[i]), (2 * w, i * h))
    d = ImageDraw.Draw(canvas)
    d.text((4, 2), "A input", fill="yellow")
    d.text((w + 4, 2), "prediction", fill="yellow")
    d.text((2 * w + 4, 2), "target B", fill="yellow")
    canvas.save(path)


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def grad_loss(x, y):
    """L1 between image gradients: cheap edge/texture term, no extra weights to download."""
    dx = torch.abs((x[:, :, 1:, :] - x[:, :, :-1, :]) - (y[:, :, 1:, :] - y[:, :, :-1, :])).mean()
    dy = torch.abs((x[:, :, :, 1:] - x[:, :, :, :-1]) - (y[:, :, :, 1:] - y[:, :, :, :-1])).mean()
    return dx + dy


class Perceptual(nn.Module):
    """VGG16 relu1_2..relu4_3 features for perceptual loss. Disabled if torchvision is absent."""

    TAPS = (3, 8, 15, 22)

    def __init__(self, device):
        super().__init__()
        import torchvision
        try:
            weights = torchvision.models.VGG16_Weights.DEFAULT
        except AttributeError:
            weights = "DEFAULT"
        vgg = torchvision.models.vgg16(weights=weights).features[:23]
        self.net = vgg.to(device).eval()
        for prm in self.net.parameters():
            prm.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to(device)  # buffers are created on CPU; move them with the module

    def forward(self, x):
        """x in [0,1]."""
        x = (x - self.mean) / self.std
        feats = []
        for i, layer in enumerate(self.net):
            x = layer(x)
            if i in self.TAPS:
                feats.append(x)
        return feats


def build_perceptual(device):
    try:
        return Perceptual(device)
    except Exception as exc:  # torchvision missing, or weights cannot be downloaded
        print(f"[warn] perceptual loss disabled: {exc}", flush=True)
        return None


def rgb_to_lab01(x):
    """Differentiable sRGB -> CIELAB for a [-1,1] tensor. Returns (L, a, b) each Bx1xHxW.

    The existing losses all live in RGB, where a colour shift costs relatively little —
    that is why v2 could lose the eosinophilic/basophilic distinction without the total
    loss noticing (see 6.15). Optimising directly on the a/b axes targets that failure.
    """
    rgb = ((x + 1) * 0.5).clamp(1e-4, 1 - 1e-4)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = torch.tensor([[0.412453, 0.357580, 0.180423],
                      [0.212671, 0.715160, 0.072169],
                      [0.019334, 0.119193, 0.950227]],
                     dtype=lin.dtype, device=lin.device)
    shp = lin.shape
    xyz = (lin.flatten(2).transpose(1, 2) @ m.T).transpose(1, 2).reshape(shp)
    white = torch.tensor([0.95047, 1.0, 1.08883], dtype=lin.dtype, device=lin.device).view(1, 3, 1, 1)
    xyz = xyz / white
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-8) ** (1 / 3), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[:, 1:2] - 16.0
    A = 500.0 * (f[:, 0:1] - f[:, 1:2])
    B = 200.0 * (f[:, 1:2] - f[:, 2:3])
    return L, A, B


def chroma_loss(pred, gt, weight_region=True):
    """L1 on the CIELAB a/b axes, restricted to the target's stained region.

    Restricting to the stain avoids the 71-86% blank background dominating the term,
    and ignoring L keeps the already-correct brightness out of this objective.
    """
    lg, ag, bg = rgb_to_lab01(gt)
    lp, ap, bp = rgb_to_lab01(pred)
    ch = torch.sqrt(ag ** 2 + bg ** 2)
    region = (ch > 8.0).to(pred.dtype) if weight_region else torch.ones_like(ch)
    num = (torch.abs(ap - ag) + torch.abs(bp - bg)) * region
    return num.sum() / region.sum().clamp_min(1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data/paired_virtual_staining")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--out", default="/root/autodl-tmp/runs/pix2pix")
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--beta1", type=float, default=0.5)
    p.add_argument("--l1", type=float, default=100.0)
    p.add_argument("--perceptual", type=float, default=0.0, help="VGG perceptual loss weight (0=off)")
    p.add_argument("--grad", type=float, default=0.0, help="gradient/edge loss weight (0=off)")
    p.add_argument("--chroma", type=float, default=0.0,
                   help="CIELAB a/b L1 inside the stained region (0=off). Targets the "
                        "eosinophilic/basophilic confusion that RGB L1 does not penalise")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--norm", default="instance", choices=["instance", "batch"])
    p.add_argument("--cell-bias", type=int, default=4)
    p.add_argument("--sample-every", type=int, default=200)
    p.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke test)")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
    log_path = os.path.join(args.out, "log.txt")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device={device} {torch.cuda.get_device_name(0) if device == 'cuda' else ''}")

    train_ds = vsdata.PairDataset(args.root, args.pairs, "train", crop=args.crop,
                                  augment=True, cell_bias=args.cell_bias)
    val_ds = vsdata.PairDataset(args.root, args.pairs, "val", crop=args.crop,
                                augment=False, cell_bias=1)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, pin_memory=True, drop_last=True,
                          persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=min(args.batch, 8), shuffle=False,
                        num_workers=min(2, args.workers), pin_memory=True)
    log(f"train {len(train_ds)} pairs / val {len(val_ds)} pairs, crop={args.crop}")

    G = models.build_generator(base=args.base, norm=args.norm).to(device)
    D = models.build_discriminator(norm=args.norm).to(device)
    log(f"G params={sum(x.numel() for x in G.parameters())/1e6:.2f}M  "
        f"D params={sum(x.numel() for x in D.parameters())/1e6:.2f}M")
    perc = build_perceptual(device) if args.perceptual > 0 else None
    log(f"loss weights: l1={args.l1} perceptual={args.perceptual if perc else 0.0} "
        f"grad={args.grad} chroma={args.chroma}")

    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()
    amp = (not args.no_amp) and device == "cuda"
    scaler = make_scaler(amp)

    fixed_val = next(iter(val_dl))
    fixed_a = fixed_val["a"].permute(0, 3, 1, 2).contiguous()
    fixed_b = fixed_val["b"].permute(0, 3, 1, 2).contiguous()
    best = float("inf")
    step = 0
    for epoch in range(1, args.epochs + 1):
        G.train()
        D.train()
        t0 = time.time()
        agg = {"g": 0.0, "d": 0.0, "l1": 0.0}
        stop = False
        for batch in train_dl:
            a = batch["a"].to(device, non_blocking=True).permute(0, 3, 1, 2).contiguous()
            b = batch["b"].to(device, non_blocking=True).permute(0, 3, 1, 2).contiguous()

            # ---- discriminator
            with torch.no_grad():
                fake = G(a)
            opt_d.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                pred_real = D(a, b)
                pred_fake = D(a, fake.detach())
                loss_d = 0.5 * (bce(pred_real, torch.ones_like(pred_real))
                                + bce(pred_fake, torch.zeros_like(pred_fake)))
            scaler.scale(loss_d).backward()
            scaler.step(opt_d)

            # ---- generator
            opt_g.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                fake = G(a)
                pred_fake = D(a, fake)
                loss_g_adv = bce(pred_fake, torch.ones_like(pred_fake))
                loss_l1 = l1(fake, b) * args.l1
                loss_g = loss_g_adv + loss_l1
                if args.grad > 0:
                    loss_g = loss_g + grad_loss(fake, b) * args.grad
                if args.chroma > 0:
                    loss_g = loss_g + chroma_loss(fake, b) * args.chroma
            if perc is not None:
                # VGG in fp32: fp16 features of shallow layers are unstable
                with torch.autocast("cuda", enabled=False):
                    pf = perc(((fake.float() + 1) * 0.5))
                    pb = perc(((b.float() + 1) * 0.5))
                    loss_perc = sum(l1(x, y) for x, y in zip(pf, pb)) * args.perceptual
                loss_g = loss_g + loss_perc
            scaler.scale(loss_g).backward()
            scaler.step(opt_g)
            scaler.update()

            agg["g"] += loss_g_adv.item()
            agg["d"] += loss_d.item()
            agg["l1"] += loss_l1.item()
            step += 1

            if step % args.sample_every == 0:
                G.eval()
                with torch.no_grad():
                    pred = G(fixed_a.to(device))
                save_grid(fixed_a, pred.cpu(), fixed_b,
                          os.path.join(args.out, "samples", f"step{step:06d}.png"))
                G.train()
                n = args.sample_every
                log(f"ep{epoch} step{step} d={agg['d']/n:.3f} g={agg['g']/n:.3f} l1={agg['l1']/n:.3f}")
                agg = {"g": 0.0, "d": 0.0, "l1": 0.0}

            if args.max_steps and step >= args.max_steps:
                stop = True
                break

        # ---- validation
        G.eval()
        val_l1 = 0.0
        val_mse = 0.0
        with torch.no_grad():
            for batch in val_dl:
                a = batch["a"].to(device).permute(0, 3, 1, 2).contiguous()
                b = batch["b"].to(device).permute(0, 3, 1, 2).contiguous()
                with torch.autocast("cuda", enabled=amp):
                    pred = G(a)
                p32 = pred.float()
                val_l1 += l1(p32, b).item()
                val_mse += ((p32 - b) ** 2).mean().item()
        val_l1 /= max(1, len(val_dl))
        val_mse /= max(1, len(val_dl))
        val_psnr = 10.0 * np.log10(4.0 / max(val_mse, 1e-12))  # data_range=2 for [-1,1]

        ckpt = {"G": G.state_dict(), "D": D.state_dict(), "epoch": epoch,
                "val_l1": val_l1, "args": vars(args)}
        torch.save(ckpt, os.path.join(args.out, "last.pt"))
        if val_l1 < best:
            best = val_l1
            torch.save(ckpt, os.path.join(args.out, "best.pt"))
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump({"epoch": epoch, "val_l1": val_l1, "val_psnr": val_psnr, "best": best,
                       "epoch_time_s": round(time.time() - t0, 1)}, f, indent=2)

        # one row per epoch, append-only, so the run can be plotted / logged at any time
        ep_csv = os.path.join(args.out, "metrics.csv")
        fields = ["epoch", "time", "val_l1", "val_psnr", "best_l1", "epoch_sec", "total"]
        new_file = not os.path.exists(ep_csv)
        with open(ep_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                w.writeheader()
            w.writerow({"epoch": epoch, "time": time.strftime("%H:%M:%S"),
                        "val_l1": round(val_l1, 6), "val_psnr": round(float(val_psnr), 4),
                        "best_l1": round(best, 6), "epoch_sec": round(time.time() - t0, 1),
                        "total": args.epochs})
        log(f"epoch {epoch}/{args.epochs} val_l1={val_l1:.4f} val_psnr={val_psnr:.2f} "
            f"best={best:.4f} ({time.time() - t0:.0f}s)")

        with torch.no_grad():
            pred = G(fixed_a.to(device))
        save_grid(fixed_a, pred.cpu(), fixed_b,
                  os.path.join(args.out, "samples", f"epoch{epoch:03d}.png"))

        if stop:
            log(f"max-steps {args.max_steps} reached, stopping")
            break

    log("done")


if __name__ == "__main__":
    main()
