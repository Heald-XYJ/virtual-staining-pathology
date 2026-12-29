"""Train a conditional DDPM for A -> B virtual staining.

    python train_diffusion.py --root /root/autodl-tmp/data \
        --pairs /root/autodl-tmp/data/pairs.csv --out /root/autodl-tmp/runs/diff

Validation every epoch runs a short DDIM sample on a few fixed images so the
numbers are directly comparable with the pix2pix runs (same L1 / PSNR definitions).
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

import diffusion as df
import vsdata


def to_uint8(t):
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
    d.text((w + 4, 2), "DDIM sample", fill="yellow")
    d.text((2 * w + 4, 2), "target B", fill="yellow")
    canvas.save(path)


def psnr_from_l1(pred, target):
    mse = float(((pred - target) ** 2).mean().item())
    return 10.0 * np.log10(4.0 / max(mse, 1e-12))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--out", default="/root/autodl-tmp/runs/diff")
    p.add_argument("--crop", type=int, default=384)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--schedule", default="cosine", choices=["linear", "cosine"])
    p.add_argument("--val-steps", type=int, default=20)
    p.add_argument("--val-n", type=int, default=4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cell-bias", type=int, default=1,
                   help="1 = uniform crops (true distribution, required for diffusion); "
                        ">1 oversamples cell-dense crops (pix2pix only)")
    p.add_argument("--cond-drop", type=float, default=0.1,
                   help="probability of dropping the condition, enables CFG at sampling")
    p.add_argument("--sample-every", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=0)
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
    val_dl = DataLoader(val_ds, batch_size=args.val_n, shuffle=False,
                        num_workers=min(2, args.workers), pin_memory=True)
    log(f"train {len(train_ds)} pairs / val {len(val_ds)} pairs, crop={args.crop}")

    model = df.TimeUNet(in_nc=6, out_nc=3, base=args.base).to(device)
    log(f"params={sum(x.numel() for x in model.parameters())/1e6:.2f}M  T={args.T}")
    diff = df.Diffusion(T=args.T, schedule=args.schedule, device=device)
    ema = df.EMA(model, decay=args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    amp = (not args.no_amp) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if hasattr(torch, "amp") else None

    fixed = next(iter(val_dl))
    fixed_a = fixed["a"].permute(0, 3, 1, 2).contiguous()[:args.val_n].to(device)
    fixed_b = fixed["b"].permute(0, 3, 1, 2).contiguous()[:args.val_n].to(device)

    best = float("inf")
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        agg = 0.0
        stop = False
        for batch in train_dl:
            a = batch["a"].to(device, non_blocking=True).permute(0, 3, 1, 2).contiguous()
            b = batch["b"].to(device, non_blocking=True).permute(0, 3, 1, 2).contiguous()
            noise = torch.randn_like(b)
            t = torch.randint(0, args.T, (b.shape[0],), device=device)
            x_t = diff.q_sample(b, t, noise)

            # classifier-free guidance training: sometimes hide the condition
            cond_in = a
            if args.cond_drop > 0:
                keep = (torch.rand(b.shape[0], 1, 1, 1, device=device) >= args.cond_drop).float()
                cond_in = a * keep

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                eps = model(x_t, cond_in, t)
                loss = F.mse_loss(eps.float(), noise.float())
            scaler.scale(loss).backward() if scaler else loss.backward()
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            ema.update(model)
            agg += loss.item()
            step += 1
            if args.max_steps and step >= args.max_steps:
                stop = True
                break

        # ---- validation: short DDIM sample on fixed images (same metrics as pix2pix)
        model.eval()
        eval_model = df.TimeUNet(in_nc=6, out_nc=3, base=args.base).to(device)
        ema.copy_to(eval_model)
        eval_model.eval()
        with torch.no_grad():
            pred = diff.ddim(eval_model, fixed_a, steps=args.val_steps)
        del eval_model
        val_l1 = float((pred - fixed_b).abs().mean().item())  # same scale as pix2pix
        val_psnr = psnr_from_l1(pred, fixed_b)

        ckpt = {"model": ema.shadow, "args": vars(args), "epoch": epoch,
                "val_l1": val_l1, "T": args.T}
        torch.save(ckpt, os.path.join(args.out, "last.pt"))
        if val_l1 < best:
            best = val_l1
            torch.save(ckpt, os.path.join(args.out, "best.pt"))

        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump({"epoch": epoch, "train_loss": agg / max(1, len(train_dl)),
                       "val_l1": val_l1, "val_psnr": val_psnr, "best": best,
                       "epoch_time_s": round(time.time() - t0, 1)}, f, indent=2)

        ep_csv = os.path.join(args.out, "metrics.csv")
        fields = ["epoch", "time", "val_l1", "val_psnr", "best_l1", "epoch_sec", "total"]
        new_file = not os.path.exists(ep_csv)
        with open(ep_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                w.writeheader()
            w.writerow({"epoch": epoch, "time": time.strftime("%H:%M:%S"),
                        "val_l1": round(val_l1, 6), "val_psnr": round(val_psnr, 4),
                        "best_l1": round(best, 6), "epoch_sec": round(time.time() - t0, 1),
                        "total": args.epochs})

        log(f"epoch {epoch}/{args.epochs} val_l1={val_l1:.4f} val_psnr={val_psnr:.2f} "
            f"best={best:.4f} ({time.time() - t0:.0f}s)")

        if epoch % args.sample_every == 0:
            model.eval()
            ema_model = df.TimeUNet(in_nc=6, out_nc=3, base=args.base).to(device)
            ema.copy_to(ema_model)
            ema_model.eval()
            with torch.no_grad():
                pv = diff.ddim(ema_model, fixed_a, steps=args.val_steps)
            save_grid(fixed_a, pv, fixed_b,
                      os.path.join(args.out, "samples", f"epoch{epoch:03d}.png"))
            del ema_model

        if stop:
            log(f"max-steps {args.max_steps} reached, stopping")
            break

    log("done")


if __name__ == "__main__":
    main()
