"""Train a ControlNet on top of a frozen Stable Diffusion 1.5 for virtual staining.

The control branch is initialised from the SD UNet encoder (ControlNetModel.from_unet),
which is the original paper's initialisation and is better suited here than the
canny-pretrained weights (our condition is a grey-scale cell image, not an edge map).

    # smoke test: 2 steps, 256px, batch 1
    python train_controlnet_sd.py --smoke

    # real run
    python train_controlnet_sd.py --epochs 40 --batch 2 --res 512
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

PROMPT = ("pap smear, papanicolaou stain, cervical cytology, pink and blue cytoplasm, "
          "purple nuclei, light background, high quality")


class PairCrops(Dataset):
    """Random crops, condition = A (optionally with an edge map), target = B.

    cond_mode:
      gray : [g, g, g]        - the normalised label-free image
      edge : [e, g, g]        - Sobel edge magnitude + the grey image, which raises the
                                information density on near-blank fields
    """

    def __init__(self, root, pairs, split, res=512, repeat=1, cond_mode="gray"):
        import vsdata
        self.rows = vsdata.read_manifest(root, pairs, split)
        self.res = res
        self.repeat = repeat
        self.cond_mode = cond_mode

    def __len__(self):
        return len(self.rows) * self.repeat

    def __getitem__(self, i):
        import vsdata
        r = self.rows[i % len(self.rows)]
        a = vsdata.load_a(r["a_path"])
        b = vsdata.load_b(r["b_path"])
        h, w = a.shape[:2]
        ch = min(self.res, h)
        cw = min(self.res, w)
        y = np.random.randint(0, h - ch + 1)
        x = np.random.randint(0, w - cw + 1)
        a, b = a[y:y + ch, x:x + cw], b[y:y + ch, x:x + cw]
        if a.shape[0] != self.res or a.shape[1] != self.res:
            a = np.asarray(Image.fromarray(a.astype(np.uint8)).resize((self.res, self.res), Image.LANCZOS), np.float32)
            b = np.asarray(Image.fromarray(b.astype(np.uint8)).resize((self.res, self.res), Image.LANCZOS), np.float32)
        a = vsdata.make_condition(a, self.cond_mode)
        a = a / 127.5 - 1.0
        b = b / 127.5 - 1.0
        return {"cond": a.transpose(2, 0, 1), "target": b.transpose(2, 0, 1),
                "name": r["name"]}


def save_grid(cond, pred, target, path, n=2):
    def to_u8(t):
        x = ((t.detach().float().cpu() + 1) * 127.5).clamp(0, 255)
        return x.permute(0, 2, 3, 1).numpy().astype(np.uint8)
    c, p, t = to_u8(cond)[:n], to_u8(pred)[:n], to_u8(target)[:n]
    h, w = c.shape[1:3]
    canvas = Image.new("RGB", (w * 3, h * len(c)), "white")
    for i in range(len(c)):
        canvas.paste(Image.fromarray(c[i]), (0, i * h))
        canvas.paste(Image.fromarray(p[i]), (w, i * h))
        canvas.paste(Image.fromarray(t[i]), (2 * w, i * h))
    d = ImageDraw.Draw(canvas)
    d.text((4, 2), "A (control)", fill="yellow")
    d.text((w + 4, 2), "pred", fill="yellow")
    d.text((2 * w + 4, 2), "target B", fill="yellow")
    canvas.save(path)


def bg_mask(target):
    """1 where the target is a flat, bright, near-neutral pixel (i.e. empty background).

    The measured background is RGB ~ [223, 224, 226] — channel spread 2-3 and very bright.
    A per-channel spread below 12 with mean above 200 matches it while excluding both
    cytoplasm (spread 15-30) and nuclei (dark and strongly coloured).
    """
    x = (target + 1.0) * 127.5
    spread = x.max(dim=1, keepdim=True).values - x.min(dim=1, keepdim=True).values
    bright = x.mean(dim=1, keepdim=True)
    return ((spread < 12.0) & (bright > 200.0)).float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--sd", default="/root/autodl-tmp/models/sd15")
    p.add_argument("--out", default="/root/autodl-tmp/runs/controlnet")
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--sample-every", type=int, default=5)
    p.add_argument("--hue-weight", type=float, default=0.0,
                   help="penalty on the red-green / blue-green contrast of the decoded x0 "
                        "inside the stained region; the noise objective alone never sees "
                        "colour, which is why eosinophilic and basophilic cells collapse "
                        "to the same hue (0 = off)")
    p.add_argument("--hue-every", type=int, default=4,
                   help="apply the hue loss every N steps (decoding is expensive)")
    p.add_argument("--hue-batch", type=int, default=2,
                   help="how many samples of the batch to decode for the hue loss")
    p.add_argument("--bg-weight", type=float, default=0.0,
                   help="extra loss on the predicted x0 inside the true background region, "
                        "so the model learns the latent that decodes to white (0 = off)")
    p.add_argument("--cond-drop", type=float, default=0.0,
                   help="drop the text condition with this probability so the model learns "
                        "the null branch needed for classifier-free guidance")
    p.add_argument("--save-every", type=int, default=0,
                   help="also save ckpt_epochNNN every N epochs (0 = off); needed for early-stop sweeps")
    p.add_argument("--cond", default="gray", choices=["gray", "edge"],
                   help="control condition: grey image, or grey + Sobel edge in channel 0")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.smoke:
        args.res, args.batch, args.epochs, args.workers = 256, 1, 1, 0
        args.max_steps = args.max_steps or 2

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
    # bf16 has fp32 range -> no GradScaler needed; the trainable ControlNet stays fp32
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    log(f"device={device} res={args.res} batch={args.batch}")

    from diffusers import (AutoencoderKL, ControlNetModel, DDPMScheduler,
                           UNet2DConditionModel)
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(args.sd, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.sd, subfolder="text_encoder",
                                                 torch_dtype=dtype).to(device).eval()
    vae = AutoencoderKL.from_pretrained(args.sd, subfolder="vae",
                                        torch_dtype=torch.float32).to(device).eval()
    unet = UNet2DConditionModel.from_pretrained(args.sd, subfolder="unet",
                                                torch_dtype=dtype).to(device).eval()
    noise_sched = DDPMScheduler.from_pretrained(args.sd, subfolder="scheduler")
    abar = noise_sched.alphas_cumprod.to(device)

    controlnet = ControlNetModel.from_unet(unet).to(device)  # fp32 master weights
    controlnet.train()
    for m in (vae, unet, text_encoder):
        for prm in m.parameters():
            prm.requires_grad_(False)

    # the prompt is constant -> encode once
    with torch.no_grad():
        ids = tokenizer(PROMPT, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids.to(device)
        text_emb = text_encoder(ids)[0]
        # null condition for classifier-free guidance
        null_ids = tokenizer("", padding="max_length", max_length=tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").input_ids.to(device)
        te_null = text_encoder(null_ids)[0]
    if args.cond_drop > 0:
        log(f"cond-drop={args.cond_drop} (CFG will be available at sampling time)")

    ds = PairCrops(args.root, args.pairs, "train", res=args.res, cond_mode=args.cond)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=(device == "cuda"),
                    persistent_workers=args.workers > 0)
    log(f"train {len(ds)} pairs, prompt='{PROMPT[:40]}...'")
    log(f"controlnet params={sum(x.numel() for x in controlnet.parameters())/1e6:.1f}M")

    opt = torch.optim.AdamW(controlnet.parameters(), lr=args.lr)
    best = float("inf")
    step = 0
    fixed = next(iter(dl))

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        agg, n = 0.0, 0
        controlnet.train()
        for batch in dl:
            cond = batch["cond"].to(device, non_blocking=True).to(dtype)
            target = batch["target"].to(device, non_blocking=True).to(dtype)
            with torch.no_grad():
                latents = vae.encode(target.float()).latent_dist.sample() * vae.config.scaling_factor
            latents = latents.to(dtype)
            noise = torch.randn_like(latents)
            t = torch.randint(0, noise_sched.config.num_train_timesteps,
                              (latents.shape[0],), device=device).long()
            noisy = noise_sched.add_noise(latents, noise, t)
            te = text_emb.expand(latents.shape[0], -1, -1)
            if args.cond_drop > 0 and torch.rand(1).item() < args.cond_drop:
                # classifier-free guidance needs the model to have seen the null
                # condition; otherwise the unconditional branch is meaningless
                te = te_null.expand(latents.shape[0], -1, -1)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                down, mid = controlnet(noisy, t, encoder_hidden_states=te,
                                       controlnet_cond=cond, return_dict=False)
                pred = unet(noisy, t, encoder_hidden_states=te,
                            down_block_additional_residuals=down,
                            mid_block_additional_residual=mid).sample
                loss = F.mse_loss(pred.float(), noise.float())
                a_t = abar[t].view(-1, 1, 1, 1)
                x0 = (noisy.float() - (1 - a_t).sqrt() * pred.float()) / a_t.sqrt()
                if args.bg_weight > 0:
                    # The model renders the (70-85% blank) background as grey because its
                    # latent there sits near 0, which the VAE decodes to mid-grey. Adding a
                    # loss on the predicted x0 inside the *true* background region teaches
                    # it the latent value that actually decodes to the target's white.
                    bg = bg_mask(target.float())
                    bg_lat = (F.avg_pool2d(bg, 8) > 0.5).to(x0.dtype)
                    # x0 is only reliable at moderate noise levels; weight by SNR
                    w = (t < 500).float().view(-1, 1, 1, 1)
                    denom = (bg_lat * w).sum().clamp_min(1.0) * x0.shape[1]
                    loss_bg = (((x0 - latents.float()) ** 2) * bg_lat * w).sum() / denom
                    loss = loss + args.bg_weight * loss_bg
                if args.hue_weight > 0 and step % max(args.hue_every, 1) == 0:
                    # The model collapses the Lab `a` axis: eosinophilic (pink) and
                    # basophilic (blue) cells both come out the same average hue, which
                    # destroys a diagnostic cue even though the mean colour looks right.
                    # The noise-prediction objective never sees colour, so add a direct
                    # penalty on the red-green contrast of the decoded x0.
                    #
                    # Only ONE sample is decoded per applied step: decoding a full batch of
                    # 512x512 in fp32 is what blew up memory (23.5 GiB) on the first try.
                    sel = torch.nonzero(t < 400).flatten()
                    # decode one sample at a time (a full batch of 512x512 in fp32 OOMs)
                    # but accumulate over ALL selected samples so the signal is not diluted
                    hue_acc, hue_den = 0.0, 0.0
                    for i in sel[:args.hue_batch].tolist():
                        dec = vae.decode((x0[i:i + 1] / vae.config.scaling_factor).float()).sample
                        rgb_p = ((dec.float() + 1) / 2).clamp(0, 1)
                        rgb_g = ((target.float()[i:i + 1] + 1) / 2).clamp(0, 1)
                        # stained region of the target: chroma proxy = channel spread
                        st = (rgb_g.amax(dim=1, keepdim=True)
                              - rgb_g.amin(dim=1, keepdim=True)) > 0.05
                        if bool(st.any()):
                            rg_p = rgb_p[:, 0] - rgb_p[:, 1]
                            rg_g = rgb_g[:, 0] - rgb_g[:, 1]
                            bg_p = rgb_p[:, 2] - rgb_p[:, 1]
                            bg_g = rgb_g[:, 2] - rgb_g[:, 1]
                            hue_acc = hue_acc + (((rg_p - rg_g) ** 2
                                                  + (bg_p - bg_g) ** 2) * st.squeeze(1)).sum()
                            hue_den = hue_den + st.sum()
                        del dec, rgb_p, rgb_g, st
                    if float(hue_den) > 0:
                        loss = loss + args.hue_weight * (hue_acc / hue_den.clamp_min(1.0))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(controlnet.parameters(), 1.0)
            opt.step()
            agg += loss.item()
            n += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                break

        train_loss = agg / max(n, 1)
        if args.smoke:
            log(f"epoch {epoch}/{args.epochs} loss={train_loss:.4f} ({time.time()-t0:.0f}s) "
                f"steps={step}")
            log("smoke OK")
            return

        controlnet.save_pretrained(os.path.join(args.out, "last"))
        if args.save_every and epoch % args.save_every == 0:
            controlnet.save_pretrained(os.path.join(args.out, f"ckpt_epoch{epoch:03d}"))
            log(f"  saved ckpt_epoch{epoch:03d}")
        if train_loss < best:
            best = train_loss
            controlnet.save_pretrained(os.path.join(args.out, "best"))

        ep_csv = os.path.join(args.out, "metrics.csv")
        fields = ["epoch", "time", "val_l1", "val_psnr", "best_l1", "epoch_sec", "total"]
        new_file = not os.path.exists(ep_csv)
        with open(ep_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                w.writeheader()
            w.writerow({"epoch": epoch, "time": time.strftime("%H:%M:%S"),
                        "val_l1": round(train_loss, 6), "val_psnr": "",
                        "best_l1": round(best, 6), "epoch_sec": round(time.time() - t0, 1),
                        "total": args.epochs})
        # make_log expects a val_psnr field only when present; keep the line parseable
        log(f"epoch {epoch}/{args.epochs} val_l1={train_loss:.4f} best={best:.4f} "
            f"({time.time()-t0:.0f}s)")

        if epoch % args.sample_every == 0:
            import sample_controlnet as sc
            sc.sample_fixed(controlnet, vae, unet, text_encoder, tokenizer, noise_sched,
                            fixed, device, dtype, args.res,
                            os.path.join(args.out, "samples", f"epoch{epoch:03d}.png"))

    log("done")


if __name__ == "__main__":
    main()
