"""LoRA-fine-tune SD1.5's UNet on the stained targets, so the frozen backbone
stops painting grey-brown and starts speaking Pap-stain colour.

The ControlNet that we trained only controls *structure*; colour comes from the frozen
UNet, which only knows natural images. This adapter teaches it the stain palette.

    python train_lora_sd.py --epochs 3 --batch 2 --res 512 --out /root/autodl-tmp/vs/lora_pap
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPTextModel, CLIPTokenizer

import vsdata

PROMPT = ("pap smear, papanicolaou stain, cervical cytology, pink and blue cytoplasm, "
          "purple nuclei, light background, high quality")


class Targets(Dataset):
    def __init__(self, root, pairs, split="train", res=512):
        self.rows = vsdata.read_manifest(root, pairs, split)
        self.res = res

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        b = vsdata.load_b(self.rows[i]["b_path"])
        h, w = b.shape[:2]
        y, x = (h - self.res) // 2, (w - self.res) // 2
        b = b[y:y + self.res, x:x + self.res]
        return torch.from_numpy((b / 127.5 - 1).transpose(2, 0, 1).astype(np.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/vs/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/vs/data/pairs.csv")
    p.add_argument("--sd", default="/root/autodl-tmp/vs/sd15")
    p.add_argument("--out", default="/root/autodl-tmp/vs/lora_pap")
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    def log(m):
        t = time.strftime("%H:%M:%S")
        print(f"[{t}] {m}", flush=True)
        with open(os.path.join(args.out, "log.txt"), "a", encoding="utf-8") as f:
            f.write(f"[{t}] {m}\n")

    log(f"device={device} res={args.res} batch={args.batch} rank={args.rank}")

    tokenizer = CLIPTokenizer.from_pretrained(args.sd, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(args.sd, subfolder="text_encoder",
                                       torch_dtype=dtype).to(device).eval()
    vae = AutoencoderKL.from_pretrained(args.sd, subfolder="vae",
                                        torch_dtype=torch.float32).to(device).eval()
    unet = UNet2DConditionModel.from_pretrained(args.sd, subfolder="unet",
                                                torch_dtype=dtype).to(device)
    noise_sched = DDPMScheduler.from_pretrained(args.sd, subfolder="scheduler")

    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(
        r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    ))
    lora_params = [q for q in unet.parameters() if q.requires_grad]
    n_train = sum(q.numel() for q in lora_params)
    log(f"lora params={n_train/1e6:.2f}M")

    with torch.no_grad():
        ids = tokenizer(PROMPT, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids.to(device)
        text_emb = te(ids)[0]

    ds = Targets(args.root, args.pairs, "train", args.res)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(dl)
    total = args.epochs * steps_per_epoch
    if args.max_steps:
        total = min(total, args.max_steps)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    log(f"train {len(ds)} images, {steps_per_epoch} steps/epoch, total {total}")

    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        for batch in dl:
            batch = batch.to(device, dtype=dtype)
            with torch.no_grad():
                # the VAE is kept in fp32 on purpose; bf16 activations would break its convs
                lat = (vae.encode(batch.float()).latent_dist.sample()
                       * vae.config.scaling_factor).to(dtype)
            noise = torch.randn_like(lat)
            ts = torch.randint(0, noise_sched.config.num_train_timesteps, (lat.shape[0],),
                               device=device).long()
            noisy = noise_sched.add_noise(lat, noise, ts)
            with torch.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
                pred = unet(noisy, ts, encoder_hidden_states=text_emb.expand(noisy.shape[0], -1, -1)).sample
                loss = F.mse_loss(pred.float(), noise.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                log(f"step {step}/{total} loss={loss.item():.4f} ({(time.time()-t0)/step:.2f}s/step)")
            if step >= total:
                break
        if step >= total:
            break

    if hasattr(unet, "save_lora_adapter"):
        try:
            unet.save_lora_adapter(args.out)
        except Exception as e:
            log(f"save_lora_adapter failed ({e}); trying save_attn_procs")
            unet.save_attn_procs(args.out)
    else:
        unet.save_attn_procs(args.out)
    log("done")
    with open(os.path.join(args.out, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()
