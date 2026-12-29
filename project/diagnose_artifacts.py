"""Separate random artefacts (speckles) from systematic ones (shading bands).

The same crop is sampled with several seeds. Then:

  * high pixel-wise variance  -> the pattern moves between seeds -> RANDOM (noise)
  * near-zero variance        -> the pattern is identical every time -> SYSTEMATIC

Averaging over seeds removes the random part but does nothing to the systematic part,
so this test decides which fix applies. Outputs one figure (seeds + std map) and prints
where each kind of artefact lives.

    python diagnose_artifacts.py --limit 1 --crops 2 --seeds 4
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import sample_controlnet as sc
import vsdata
from color_calibrate import rgb_to_lab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--sd", default="/root/autodl-tmp/models/sd15")
    p.add_argument("--ckpt", default="/root/autodl-tmp/runs/edge_best/FINAL")
    p.add_argument("--lora", default="/root/autodl-tmp/lora_pap")
    p.add_argument("--lora-scale", type=float, default=0.4)
    p.add_argument("--vae-decode", default="/root/autodl-tmp/models/vae-ft-mse")
    p.add_argument("--out", default="/root/autodl-tmp/runs/edge_best/artifact_diag")
    p.add_argument("--split", default="test")
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--limit", type=int, default=2)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--cond", default="edge")
    p.add_argument("--cn-scale", type=float, default=1.4)
    p.add_argument("--pad", type=int, default=32)
    p.add_argument("--seeds", type=int, default=4)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    os.makedirs(args.out, exist_ok=True)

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

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)[:args.limit]
    panels = []
    for r in rows:
        a_full = vsdata.load_a(r["a_path"])
        b_full = vsdata.load_b(r["b_path"])
        h, w = a_full.shape[:2]
        for k in range(args.crops):
            y = (h - args.res) * (k + 1) // (args.crops + 1)
            x = (w - args.res) * (k + 1) // (args.crops + 1)
            a = a_full[y:y + args.res, x:x + args.res]
            b = b_full[y:y + args.res, x:x + args.res]
            a_in = np.pad(a, ((args.pad,) * 2, (args.pad,) * 2, (0, 0)), mode="reflect") \
                if args.pad else a
            c = vsdata.make_condition(a_in, args.cond)
            cond = torch.from_numpy((c / 127.5 - 1).astype(np.float32)).permute(2, 0, 1)[None].to(device, dtype=dtype)

            outs = []
            for s in range(args.seeds):
                with torch.no_grad():
                    o = sc.denoise(controlnet, vae, unet, te.expand(1, -1, -1), sched, cond,
                                   args.steps, device, dtype, seed=s,
                                   cn_scale=args.cn_scale, vae_dec=vae_dec)
                if args.pad:
                    o = o[:, :, args.pad:args.pad + args.res, args.pad:args.pad + args.res]
                outs.append((o[0].permute(1, 2, 0).float().cpu().numpy() * 255).clip(0, 255))
            stack = np.stack(outs)                     # S,H,W,3
            std = stack.std(axis=0).mean(axis=2)       # H,W

            lab_stack = np.stack([rgb_to_lab(z) for z in outs])
            chroma_std = np.stack([np.sqrt(z[..., 1] ** 2 + z[..., 2] ** 2) for z in lab_stack]).std(axis=0)

            # split the frame into a 3x3 grid and report where variance concentrates
            H, W = std.shape
            cells = []
            for gy in range(3):
                for gx in range(3):
                    sl = (slice(gy * H // 3, (gy + 1) * H // 3), slice(gx * W // 3, (gx + 1) * W // 3))
                    cells.append((gy, gx, float(std[sl].mean()), float(chroma_std[sl].mean())))
            cells.sort(key=lambda z: -z[2])
            print(f"\n{r['name']}#c{k}  mean std={std.mean():.2f}  p99={np.percentile(std,99):.2f}")
            print("  noisiest cells (row,col,variance,chroma_var):")
            for gy, gx, sv, cv in cells[:3]:
                print(f"    r{gy} c{gx}: std={sv:5.2f}  chroma_std={cv:5.2f}")
            sysmask = std < 0.5
            print(f"  systematic pixels (std<0.5): {100*sysmask.mean():.1f}% of frame")

            hp = 2000
            row_imgs = []
            for i, o in enumerate(outs):
                row_imgs.append(Image.fromarray(o.astype(np.uint8)).resize((hp // 6, hp // 6), Image.LANCZOS))
            heat = (std / max(std.max(), 1e-6) * 255).astype(np.uint8)
            heat = np.stack([heat] * 3, -1)
            row_imgs.append(Image.fromarray(heat).resize((hp // 6, hp // 6), Image.LANCZOS))
            panels.append(row_imgs)

    if panels:
        tw = panels[0][0].size[0]
        bar = 20
        ncol = len(panels[0])
        canvas = Image.new("RGB", (tw * ncol, (tw + bar) * len(panels)), "white")
        d = ImageDraw.Draw(canvas)
        labels = [f"seed{i}" for i in range(args.seeds)] + ["std map"]
        for pi, row in enumerate(panels):
            for ci, im in enumerate(row):
                canvas.paste(im, (ci * tw, pi * (tw + bar) + bar))
                d.text((ci * tw + 3, pi * (tw + bar) + 3), labels[ci], fill="black", font=font)
        out = os.path.join(args.out, "artifact_diag.png")
        canvas.save(out)
        print("\nsaved", out)
        print("\nHow to read: bright areas in 'std map' = moves between seeds = RANDOM noise;")
        print("dark areas = identical every seed = SYSTEMATIC structure.")


if __name__ == "__main__":
    main()