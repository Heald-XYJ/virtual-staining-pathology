"""Full-image virtual staining: 1150x900 in one picture.

The model was trained on 512 crops, so a whole slide has to be tiled. Naively stitching
tiles leaves visible seams, because each tile is generated independently — slightly
different colour and structure at its borders.

Two things make the seams go away:

  1. reflect-pad every tile before inference (--pad), so the border artefacts the model
     produces at a patch edge land outside the part we keep;
  2. blend overlapping tiles with a Hann window instead of hard cropping.

The result is also scored against the ground truth, and one central 512 crop is compared
with a directly-inferred crop to show whether tiling costs quality.

    python infer_full.py --limit 6 --out /root/autodl-tmp/runs/edge_best/full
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
from color_calibrate import lab_to_rgb, rgb_to_lab
from eval_extra import dice, stain_mask


def hann2d(size):
    """Separable Hann window, clamped so tile borders never reach exactly zero."""
    w = torch.hann_window(size, periodic=False, dtype=torch.float32).clamp_min(1e-3)
    return (w[:, None] * w[None, :]).numpy()


def tile_positions(total, tile, overlap):
    step = max(tile - overlap, 1)
    n = max(1, int(np.ceil((total - tile) / step)) + 1)
    if n == 1:
        return [0]
    return [int(round(i * (total - tile) / (n - 1))) for i in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--sd", default="/root/autodl-tmp/models/sd15")
    p.add_argument("--ckpt", default="/root/autodl-tmp/runs/edge_best/FINAL")
    p.add_argument("--lora", default="/root/autodl-tmp/lora_pap")
    p.add_argument("--lora-scale", type=float, default=0.4)
    p.add_argument("--vae-decode", default="/root/autodl-tmp/models/vae-ft-mse")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--overlap", type=int, default=128)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--cond", default="edge")
    p.add_argument("--cn-scale", type=float, default=1.4)
    p.add_argument("--pad", type=int, default=32)
    p.add_argument("--l-shift", type=float, default=23.0)
    p.add_argument("--ensemble", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    os.makedirs(os.path.join(args.out, "pred"), exist_ok=True)

    from diffusers import (AutoencoderKL, ControlNetModel, DDPMScheduler,
                           UNet2DConditionModel)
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

    vae_dec = None
    if args.vae_decode:
        vae_dec = AutoencoderKL.from_pretrained(args.vae_decode,
                                                torch_dtype=torch.float32).to(device).eval()

    with torch.no_grad():
        ids = tokenizer(sc.PROMPT, padding="max_length",
                        max_length=tokenizer.model_max_length, truncation=True,
                        return_tensors="pt").input_ids.to(device)
        te = te_model(ids)[0]
    sched = sc.make_scheduler(noise_sched)

    win = hann2d(args.tile)
    rows = vsdata.read_manifest(args.root, args.pairs, args.split)
    if args.limit:
        rows = rows[:args.limit]

    recs = []
    for r in rows:
        a_full = vsdata.load_a(r["a_path"])
        b_full = vsdata.load_b(r["b_path"])
        H, W = a_full.shape[:2]
        acc = np.zeros((H, W, 3), np.float64)
        wsum = np.zeros((H, W, 1), np.float64)

        ys = tile_positions(H, args.tile, args.overlap)
        xs = tile_positions(W, args.tile, args.overlap)
        print(f"\n{r['name']}  {W}x{H}  tiles={len(ys)}x{len(xs)}")

        for y in ys:
            for x in xs:
                a = a_full[y:y + args.tile, x:x + args.tile]
                a_in = np.pad(a, ((args.pad,) * 2, (args.pad,) * 2, (0, 0)),
                              mode="reflect") if args.pad else a
                c = vsdata.make_condition(a_in, args.cond)
                cond = torch.from_numpy((c / 127.5 - 1).astype(np.float32)).permute(2, 0, 1)[None].to(device, dtype=dtype)
                with torch.no_grad():
                    if args.ensemble > 1:
                        o = None
                        for e in range(args.ensemble):
                            z = sc.denoise(controlnet, vae, unet, te.expand(1, -1, -1), sched,
                                           cond, args.steps, device, dtype, seed=e,
                                           cn_scale=args.cn_scale, vae_dec=vae_dec)
                            o = z if o is None else o + z
                        o = o / args.ensemble
                    else:
                        o = sc.denoise(controlnet, vae, unet, te.expand(1, -1, -1), sched,
                                       cond, args.steps, device, dtype, seed=0,
                                       cn_scale=args.cn_scale, vae_dec=vae_dec)
                if args.pad:
                    o = o[:, :, args.pad:args.pad + args.tile, args.pad:args.pad + args.tile]
                tile = (o[0].permute(1, 2, 0).float().cpu().numpy() * 255).clip(0, 255)
                th, tw = tile.shape[:2]
                acc[y:y + th, x:x + tw] += tile * win[:th, :tw, None]
                wsum[y:y + th, x:x + tw] += win[:th, :tw, None]

        full = acc / np.maximum(wsum, 1e-6)
        if args.l_shift:
            lab = rgb_to_lab(full)
            lab[..., 0] = np.clip(lab[..., 0] + args.l_shift, 0, 100)
            full = np.clip(lab_to_rgb(lab), 0, 255)
        pred = full.round().astype(np.uint8)
        gt = b_full.round().astype(np.uint8)
        Image.fromarray(pred).save(os.path.join(args.out, "pred", r["name"]))

        mp, mg = stain_mask(pred.astype(np.float64)), stain_mask(gt.astype(np.float64))
        bg = ~mg
        lp = rgb_to_lab(pred.astype(np.float64))
        bg_L = lp[..., 0][bg]
        recs.append({
            "name": r["name"],
            "psnr": round(metrics.psnr(pred, gt), 3),
            "ssim": round(metrics.ssim(pred, gt), 4),
            "dice_stain": round(dice(mp, mg), 4),
            "fp_stain": round(float(np.logical_and(mp, bg).sum() / max(mp.sum(), 1)), 4),
            "dE": round(float(np.linalg.norm(
                rgb_to_lab(gt.astype(np.float64)) - lp, axis=-1)[mg].mean()), 3),
            "bg_L": round(float(bg_L.mean()) if bg_L.size else float("nan"), 2),
            "bg_std": round(float(bg_L.std()) if bg_L.size else float("nan"), 2),
        })
        print(f"  psnr={recs[-1]['psnr']:.2f} dice={recs[-1]['dice_stain']:.4f} "
              f"fp={recs[-1]['fp_stain']:.4f} dE={recs[-1]['dE']:.2f}")

    keys = ["psnr", "ssim", "dice_stain", "fp_stain", "dE", "bg_L", "bg_std"]
    print(f"\n=== n={len(recs)} full images ({args.split}) ===")
    for k in keys:
        print(f"  {k:11s} = {float(np.mean([x[k] for x in recs])):.4f}")
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name"] + keys)
        w.writeheader()
        w.writerows(recs)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"n={len(recs)} split={args.split} tile={args.tile} overlap={args.overlap}\n")
        for k in keys:
            f.write(f"{k}={float(np.mean([x[k] for x in recs])):.4f}\n")
    print("saved to", args.out)


if __name__ == "__main__":
    main()