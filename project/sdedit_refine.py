"""SDEdit refinement: let the diffusion model polish pix2pix's output at low strength.

Why this shape: the diffusion model loses the eosinophilic / basophilic hue distinction
(6.13), and no training trick recovers it (three hypotheses tested and rejected). pix2pix
keeps the hue but produces soft, slightly flat detail. So instead of asking diffusion to
paint from scratch, start from pix2pix's image, add a little noise, and denoise — the
colour and layout survive, only the fine texture is regenerated.

    python sdedit_refine.py --strength 0.25 --out .../sdedit_s25
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image

import metrics
import sample_controlnet as sc
import vsdata
from color_calibrate import rgb_to_lab
from eval_extra import dice, stain_mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--sd", default="/root/autodl-tmp/models/sd15")
    p.add_argument("--ckpt", default="/root/autodl-tmp/runs/edge_best/FINAL")
    p.add_argument("--lora", default="/root/autodl-tmp/lora_pap")
    p.add_argument("--lora-scale", type=float, default=0.4)
    p.add_argument("--vae-decode", default="/root/autodl-tmp/models/vae-ft-mse")
    p.add_argument("--init", required=True, help="pix2pix prediction dir (crops: name_c{k}.png)")
    p.add_argument("--out", required=True)
    p.add_argument("--strength", type=float, default=0.25,
                   help="how much noise to add before denoising; 0.2-0.35 keeps pix2pix's colour")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--cond", default="edge")
    p.add_argument("--cn-scale", type=float, default=1.4)
    p.add_argument("--pad", type=int, default=32)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=12)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    os.makedirs(os.path.join(args.out, "pred"), exist_ok=True)

    from diffusers import (AutoencoderKL, ControlNetModel, DDIMScheduler,
                           DDPMScheduler, UNet2DConditionModel)
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(args.sd, subfolder="tokenizer")
    te_model = CLIPTextModel.from_pretrained(args.sd, subfolder="text_encoder",
                                             torch_dtype=dtype).to(device).eval()
    vae = AutoencoderKL.from_pretrained(args.sd, subfolder="vae",
                                        torch_dtype=torch.float32).to(device).eval()
    unet = UNet2DConditionModel.from_pretrained(args.sd, subfolder="unet",
                                                torch_dtype=dtype).to(device).eval()
    noise_sched = DDPMScheduler.from_pretrained(args.sd, subfolder="scheduler")
    controlnet = ControlNetModel.from_pretrained(args.ckpt, torch_dtype=dtype).to(device).eval()
    vae_dec = (AutoencoderKL.from_pretrained(args.vae_decode, torch_dtype=torch.float32)
               .to(device).eval()) if args.vae_decode else None

    if args.lora:
        import json

        from peft import LoraConfig
        from safetensors.torch import load_file
        rank = 8
        aj = os.path.join(args.lora, "args.json")
        if os.path.exists(aj):
            rank = int(json.load(open(aj, encoding="utf-8")).get("rank", 8))
        sd = load_file(os.path.join(args.lora, "pytorch_lora_weights.safetensors"))
        if args.lora_scale != 1.0:
            for k in list(sd):
                if "lora_B" in k:
                    sd[k] = sd[k] * args.lora_scale
        unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                                    target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
        live = dict(unet.named_parameters())
        mapped = {}
        for k, v in sd.items():
            for cand in (k, k.replace("lora_A.", "lora_A.default."),
                         k.replace("lora_B.", "lora_B.default."), "unet." + k):
                if cand in live:
                    mapped[cand] = v
                    break
        unet.load_state_dict(mapped, strict=False)
        print(f"LoRA {len(mapped)}/{len(sd)}")

    with torch.no_grad():
        ids = tokenizer(sc.PROMPT, padding="max_length",
                        max_length=tokenizer.model_max_length, truncation=True,
                        return_tensors="pt").input_ids.to(device)
        te = te_model(ids)[0]

    ddim = DDIMScheduler.from_config(noise_sched.config)
    ddim.set_timesteps(args.steps)
    # `strength` is the fraction of the *noise schedule* we start from, so we keep the
    # LAST (low-noise) portion of the trajectory — taking the first portion would start
    # at t≈999 and destroy the initial image completely.
    init_steps = min(max(int(round(args.steps * args.strength)), 1), args.steps)
    t_begin = max(args.steps - init_steps, 0)
    timesteps = ddim.timesteps[t_begin:]
    print(f"SDEdit strength={args.strength} -> {init_steps}/{args.steps} denoising steps, "
          f"start t={int(timesteps[0])}")

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)[:args.limit]
    recs = []
    for r in rows:
        a_full = vsdata.load_a(r["a_path"])
        b_full = vsdata.load_b(r["b_path"])
        H, W = a_full.shape[:2]
        stem = r["name"].rsplit(".", 1)[0]
        for k in range(args.crops):
            y = (H - args.res) * (k + 1) // (args.crops + 1)
            x = (W - args.res) * (k + 1) // (args.crops + 1)
            init_path = os.path.join(args.init, f"{stem}_c{k}.png")
            if not os.path.exists(init_path):
                continue
            a = a_full[y:y + args.res, x:x + args.res]
            gt = b_full[y:y + args.res, x:x + args.res].round().astype(np.uint8)
            init = np.asarray(Image.open(init_path).convert("RGB"), dtype=np.float32).clip(0, 255)

            a_in = np.pad(a, ((args.pad,) * 2, (args.pad,) * 2, (0, 0)), mode="reflect") \
                if args.pad else a
            c = vsdata.make_condition(a_in, args.cond)
            cond = torch.from_numpy((c / 127.5 - 1).astype(np.float32)).permute(2, 0, 1)[None].to(device, dtype=dtype)

            with torch.no_grad():
                # the condition is reflect-padded to res+2*pad, so the initial image must
                # be padded identically — otherwise the latent (res/8) and the control
                # signal ((res+2*pad)/8) have different spatial sizes
                init_in = np.pad(init, ((args.pad, args.pad), (args.pad, args.pad), (0, 0)),
                                 mode="reflect") if args.pad else init
                init_t = torch.from_numpy((init_in / 127.5 - 1).transpose(2, 0, 1)[None]).to(device, torch.float32)
                lat = vae.encode(init_t).latent_dist.sample() * vae.config.scaling_factor
                lat = lat.to(dtype)
                g = torch.Generator(device="cpu").manual_seed(0)
                noise = torch.randn(lat.shape, generator=g).to(device, dtype=dtype)
                lat = ddim.add_noise(lat, noise, timesteps[0])
                for t in timesteps:
                    with torch.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                        down, mid = controlnet(lat, t, encoder_hidden_states=te,
                                               controlnet_cond=cond, return_dict=False)
                        if args.cn_scale != 1.0:
                            down = [d * args.cn_scale for d in down]
                            mid = mid * args.cn_scale
                        eps = unet(lat, t, encoder_hidden_states=te,
                                   down_block_additional_residuals=down,
                                   mid_block_additional_residual=mid).sample
                    lat = ddim.step(eps, t, lat, return_dict=False)[0]
                dec = vae_dec if vae_dec is not None else vae
                img = dec.decode((lat / vae.config.scaling_factor).float()).sample
                img = ((img.float() + 1) / 2).clamp(0, 1)
            if args.pad:
                img = img[:, :, args.pad:args.pad + args.res, args.pad:args.pad + args.res]
            pred = (img[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            Image.fromarray(pred).save(os.path.join(args.out, "pred", f"{stem}_c{k}.png"))

            mp, mg = stain_mask(pred.astype(np.float64)), stain_mask(gt.astype(np.float64))
            bg = ~mg
            lp = rgb_to_lab(pred.astype(np.float64))
            bg_L = lp[..., 0][bg]
            recs.append({
                "name": f"{stem}_c{k}",
                "psnr": round(metrics.psnr(pred, gt), 3),
                "ssim": round(metrics.ssim(pred, gt), 4),
                "dice_stain": round(dice(mp, mg), 4),
                "fp_stain": round(float(np.logical_and(mp, bg).sum() / max(mp.sum(), 1)), 4),
                "dE": round(float(np.linalg.norm(
                    rgb_to_lab(gt.astype(np.float64)) - lp, axis=-1)[mg].mean())
                    if mg.any() else float("nan"), 3),
                "bg_L": round(float(bg_L.mean()) if bg_L.size else float("nan"), 2),
                "bg_std": round(float(bg_L.std()) if bg_L.size else float("nan"), 2),
            })

    if not recs:
        raise SystemExit("no init predictions matched")

    keys = ["psnr", "ssim", "dice_stain", "fp_stain", "dE", "bg_L", "bg_std"]
    print(f"\n=== n={len(recs)}  strength={args.strength} ===")
    for k in keys:
        print(f"  {k:11s} = {float(np.nanmean([x[k] for x in recs])):.4f}")
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name"] + keys)
        w.writeheader()
        w.writerows(recs)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"n={len(recs)} strength={args.strength}\n")
        for k in keys:
            f.write(f"{k}={float(np.nanmean([x[k] for x in recs])):.4f}\n")


if __name__ == "__main__":
    main()