"""Inference / evaluation for the SD+ControlNet virtual-staining model.

SD works at 512, so evaluation is done on 512 crops of the test images (same protocol
for every model compared). Metrics: PSNR, SSIM, stain Dice, background false-positive.

    python sample_controlnet.py --ckpt /root/autodl-tmp/runs/controlnet/best \
        --out /root/autodl-tmp/runs/controlnet/eval --crops 2
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

PROMPT = ("pap smear, papanicolaou stain, cervical cytology, pink and blue cytoplasm, "
          "purple nuclei, light background, high quality")


def make_scheduler(noise_sched):
    from diffusers import DDIMScheduler
    s = DDIMScheduler.from_config(noise_sched.config)
    return s


@torch.no_grad()
def decode_tiled(vae, lat, overlap=4, tile=32):
    """Decode the latent in overlapping tiles and blend with a Hann window.

    A 512px image becomes a 64x64 latent; decoding it in one shot tends to leave
    blocky colour patches in large flat areas (the background here is 70-85% of the
    frame). Splitting the decode and feathering the seams removes those patches.
    `tile` and `overlap` are in latent pixels (multiply by 8 for image pixels).
    """
    z = lat / vae.config.scaling_factor
    b, c, h, w = z.shape
    if h <= tile and w <= tile:
        return vae.decode(z.float()).sample

    # A separable Hann window over one tile, in IMAGE space: high in the middle so the
    # tile dominates its centre, low at the edges where the neighbouring tile takes over.
    wp = tile * 8
    wy = torch.hann_window(wp, periodic=False, device=z.device).clamp_min(1e-3)
    wgt = (wy[:, None] * wy[None, :])[None, None]

    acc = torch.zeros(b, 3, h * 8, w * 8, device=z.device, dtype=torch.float32)
    wsum = torch.zeros(1, 1, h * 8, w * 8, device=z.device, dtype=torch.float32)
    step = max(tile - overlap, 1)

    def grid(size):
        """Evenly spaced tile starts that cover [0, size-tile]."""
        n = max(1, int(np.ceil((size - tile) / step)) + 1)
        if n == 1:
            return [0]
        return [int(round(i * (size - tile) / (n - 1))) for i in range(n)]

    ys, xs = grid(h), grid(w)
    for y in ys:
        for x in xs:
            patch = z[:, :, y:y + tile, x:x + tile]
            dec = vae.decode(patch.float()).sample[:, :, :wp, :wp]
            ys8, xs8 = y * 8, x * 8
            acc[:, :, ys8:ys8 + wp, xs8:xs8 + wp] += dec * wgt
            wsum[:, :, ys8:ys8 + wp, xs8:xs8 + wp] += wgt
    return acc / wsum


@torch.no_grad()
def denoise(controlnet, vae, unet, text_emb, sched, cond, steps, device, dtype, seed=0,
            cn_scale=1.0, tile_decode=False, cfg_scale=1.0, neg_emb=None,
            vae_dec=None):
    """cn_scale scales the ControlNet residuals: >1 follows the condition harder.

    cfg_scale > 1 enables classifier-free guidance using a null/negative text branch;
    this required training with --cond-drop so the model actually learned the null
    condition. The ControlNet condition itself is kept in both branches — only the text
    is guided, which is what pushes the background towards white.

    vae_dec lets a different VAE decoder turn the latents into pixels. The latents keep
    the scaling factor of the original VAE (that is the space the UNet was trained in);
    only the decode step is swapped, which is the standard way to upgrade a VAE.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    lat = torch.randn(cond.shape[0], 4, cond.shape[2] // 8, cond.shape[3] // 8,
                      generator=g).to(device, dtype=dtype)
    sched.set_timesteps(steps)
    for t in sched.timesteps:
        # fp32 ControlNet + bf16 activations: autocast is required, not optional
        with torch.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
            down, mid = controlnet(lat, t, encoder_hidden_states=text_emb,
                                   controlnet_cond=cond, return_dict=False)
            if cn_scale != 1.0:
                down = [d * cn_scale for d in down]
                mid = mid * cn_scale
            eps = unet(lat, t, encoder_hidden_states=text_emb,
                       down_block_additional_residuals=down,
                       mid_block_additional_residual=mid).sample
            if cfg_scale != 1.0 and neg_emb is not None:
                down_u, mid_u = controlnet(lat, t, encoder_hidden_states=neg_emb,
                                           controlnet_cond=cond, return_dict=False)
                if cn_scale != 1.0:
                    down_u = [d * cn_scale for d in down_u]
                    mid_u = mid_u * cn_scale
                eps_u = unet(lat, t, encoder_hidden_states=neg_emb,
                             down_block_additional_residuals=down_u,
                             mid_block_additional_residual=mid_u).sample
                eps = eps_u + cfg_scale * (eps - eps_u)
        lat = sched.step(eps, t, lat, return_dict=False)[0]
    decoder = vae_dec if vae_dec is not None else vae
    if tile_decode:
        img = decode_tiled(decoder, lat)
    else:
        img = decoder.decode((lat / vae.config.scaling_factor).float()).sample
    return ((img.float() + 1) / 2).clamp(0, 1)


def save_grid(cond, pred, target, path, n=2):
    def u8(t):
        return (t.detach().float().cpu().numpy() * 255).clip(0, 255).astype(np.uint8).transpose(0, 2, 3, 1)
    c, p, t = u8(cond)[:n], u8(pred)[:n], u8(target)[:n]
    h, w = c.shape[1:3]
    canvas = Image.new("RGB", (w * 3, h * len(c)), "white")
    for i in range(len(c)):
        canvas.paste(Image.fromarray(c[i]), (0, i * h))
        canvas.paste(Image.fromarray(p[i]), (w, i * h))
        canvas.paste(Image.fromarray(t[i]), (2 * w, i * h))
    d = ImageDraw.Draw(canvas)
    d.text((4, 2), "A (control)", fill="yellow")
    d.text((w + 4, 2), "SD+ControlNet", fill="yellow")
    d.text((2 * w + 4, 2), "target", fill="yellow")
    canvas.save(path)


def sample_fixed(controlnet, vae, unet, text_encoder, tokenizer, noise_sched,
                 batch, device, dtype, res, path, steps=20):
    controlnet.eval()
    cond = batch["cond"][:2].to(device, dtype=dtype)
    target = batch["target"][:2].to(device, dtype=dtype)
    with torch.no_grad():
        ids = tokenizer(PROMPT, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids.to(device)
        te = text_encoder(ids)[0].expand(cond.shape[0], -1, -1)
    sched = make_scheduler(noise_sched)
    out = denoise(controlnet, vae, unet, te, sched, cond, steps, device, dtype)
    # cond/target are in [-1,1]; save_grid expects [0,1]
    save_grid((cond.float() + 1) / 2, out, (target.float() + 1) / 2, path)
    controlnet.train()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--sd", default="/root/autodl-tmp/models/sd15")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", default="/root/autodl-tmp/runs/controlnet/eval")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--crops", type=int, default=2, help="crops per image")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--cond", default="gray", choices=["gray", "edge"],
                   help="must match the condition used at training time")
    p.add_argument("--cn-scale", type=float, default=1.0,
                   help="ControlNet conditioning scale; >1 follows the input harder")
    p.add_argument("--prompt", default=PROMPT,
                   help="text condition; only affects colour/texture, not layout")
    p.add_argument("--post-color", action="store_true",
                   help="match the stain colour inside the predicted mask to the training distribution")
    p.add_argument("--post-strength", type=float, default=1.0)
    p.add_argument("--lora", default="",
                   help="LoRA adapter dir that teaches the frozen UNet the stain palette")
    p.add_argument("--lora-scale", type=float, default=1.0,
                   help="scale the adapter's effect; 1.0 = full strength")
    p.add_argument("--gate", type=float, default=-1.0,
                   help="blank-field gate: force stain to white where the input is brighter "
                        "than this (0..255). -1 disables. 235 is a good starting point")
    p.add_argument("--gate-soft", type=float, default=15.0,
                   help="softness of the brightness gate")
    p.add_argument("--tile-decode", action="store_true",
                   help="decode the VAE latent in feathered tiles to remove blocky "
                        "patches in flat background areas")
    p.add_argument("--cfg-scale", type=float, default=1.0,
                   help="classifier-free guidance scale; requires a model trained with "
                        "--cond-drop. >1 pushes away from the negative prompt")
    p.add_argument("--negative-prompt", default="",
                   help="text used as the negative branch for CFG")
    p.add_argument("--vae-decode", default="",
                   help="decode latents with a different VAE (e.g. sd-vae-ft-mse); the "
                        "latents stay in the original VAE space, only decoding changes")
    p.add_argument("--pad", type=int, default=0,
                   help="reflect-pad the input by N px before inference, then crop the "
                        "result back. Keeps conv/attention boundary seams out of the frame "
                        "(N should be a multiple of 8)")
    p.add_argument("--ensemble", type=int, default=1,
                   help="average N samples per crop. Diagnostics showed 100%% of pixels "
                        "vary between seeds (speckles and large-scale mottling are both "
                        "random), so averaging cuts that noise by sqrt(N)")
    p.add_argument("--l-shift", type=float, default=0.0,
                   help="add a constant to CIELAB L. Measured: the model renders both the "
                        "stain and the background ~23 L units darker than the target, so a "
                        "flat offset corrects it without touching hue or structure")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    import metrics
    import vsdata
    from eval_extra import dice, stain_mask
    import color_calibrate as cc

    def delta_e(pred, gt, mask):
        """Mean CIELAB colour error over the target's stained region.

        Needed because dice/fp only measure *where* stain is, not whether the colour
        is right: a grey-brown wash scores well on both while looking wrong.
        """
        lp = cc.rgb_to_lab(pred.astype(np.float64))
        lg = cc.rgb_to_lab(gt.astype(np.float64))
        d = np.linalg.norm(lp - lg, axis=-1)
        return float(d[mask].mean()) if mask.any() else float(d.mean())

    def blank_gate(gray, thr, soft):
        """1 where the label-free image is darker than `thr` (structure present), 0 on blank.

        After the global [180,235] stretch, empty background saturates near 255 while
        cells are markedly darker, so brightness is a far more reliable "is there
        anything here" signal than edges — a cell interior has no gradient of its own.
        """
        return np.clip((thr - gray.astype(np.float64)) / max(soft, 1e-3), 0, 1)[..., None]

    def chroma(lab):
        return np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)

    def stain_reference(root, pairs, n=60):
        """Lab mean/std of TRAINING targets, restricted to stained pixels only.

        The earlier global calibration failed because 90% of the pixels are white
        background, which dragged the reference mean towards white. Restricting the
        statistics to the stained region is the fix.
        """
        rows = vsdata.read_manifest(root, pairs, "train")
        rng = np.random.default_rng(0)
        idx = rng.choice(len(rows), size=min(n, len(rows)), replace=False)
        acc = []
        for i in idx:
            lab = cc.rgb_to_lab(vsdata.load_b(rows[i]["b_path"]))
            m = chroma(lab) > 8.0
            if m.any():
                acc.append(lab[m])
        allpix = np.concatenate(acc, axis=0)
        return allpix.mean(axis=0), allpix.std(axis=0)

    def match_in_mask(pred, ref_mean, ref_std, strength=1.0):
        """Pull the colour of stained pixels towards the training stain distribution."""
        lab = cc.rgb_to_lab(pred.astype(np.float64))
        m = chroma(lab) > 8.0
        if m.sum() < 50:
            return pred
        out = lab.copy()
        for c in range(3):
            v = lab[..., c][m]
            mu, sd = v.mean(), v.std()
            if sd < 1e-6:
                continue
            tgt_mu = mu + (ref_mean[c] - mu) * strength
            tgt_sd = sd + (ref_std[c] - sd) * strength
            out[..., c][m] = (v - mu) * (tgt_sd / sd) + tgt_mu
        return np.clip(cc.lab_to_rgb(out), 0, 255)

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
        import json as _json

        from peft import LoraConfig
        from safetensors.torch import load_file

        rank = 8
        _aj = os.path.join(args.lora, "args.json")
        if os.path.exists(_aj):
            rank = int(_json.load(open(_aj, encoding="utf-8")).get("rank", 8))
        _w = os.path.join(args.lora, "pytorch_lora_weights.safetensors")
        sd = load_file(_w)
        unet.add_adapter(LoraConfig(
            r=rank, lora_alpha=rank, init_lora_weights="gaussian",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        ))
        # Key names differ between diffusers versions: the saved file uses
        # "...to_k.lora_A.weight" while peft may register "...to_k.lora_A.default.weight".
        # Map every saved key onto whatever the live module actually calls it.
        if args.lora_scale != 1.0:
            for k in list(sd):
                if "lora_B" in k:   # scaling lora_B scales the whole adapter contribution
                    sd[k] = sd[k] * args.lora_scale
        live = dict(unet.named_parameters())
        mapped = {}
        for k, v in sd.items():
            for cand in (k,
                         k.replace("lora_A.", "lora_A.default."),
                         k.replace("lora_B.", "lora_B.default."),
                         "unet." + k,
                         ("unet." + k).replace("lora_A.", "lora_A.default."),
                         ("unet." + k).replace("lora_B.", "lora_B.default.")):
                if cand in live:
                    mapped[cand] = v
                    break
        unet.load_state_dict(mapped, strict=False)
        print(f"loaded LoRA {len(mapped)}/{len(sd)} tensors (rank {rank}, scale {args.lora_scale})")
        if len(mapped) == 0:
            print("  live lora keys e.g.:", [x for x in live if "lora" in x][:2])
            print("  saved keys e.g.:", list(sd)[:2])
    vae_dec = None
    if args.vae_decode:
        vae_dec = AutoencoderKL.from_pretrained(args.vae_decode,
                                                torch_dtype=torch.float32).to(device).eval()
        print(f"decoding with {args.vae_decode}")
    print(f"loaded controlnet from {args.ckpt}, device={device}")

    with torch.no_grad():
        ids = tokenizer(args.prompt, padding="max_length", max_length=tokenizer.model_max_length,
                        truncation=True, return_tensors="pt").input_ids.to(device)
        te = te_model(ids)[0]
        nids = tokenizer(args.negative_prompt, padding="max_length",
                         max_length=tokenizer.model_max_length, truncation=True,
                         return_tensors="pt").input_ids.to(device)
        neg_emb = te_model(nids)[0] if args.cfg_scale != 1.0 else None

    rows = vsdata.read_manifest(args.root, args.pairs, args.split)
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(os.path.join(args.out, "pred"), exist_ok=True)
    sched = make_scheduler(noise_sched)

    ref_stats = None
    if args.post_color:
        ref_stats = stain_reference(args.root, args.pairs)
        print("stain reference (L,a,b): mean", np.round(ref_stats[0], 1),
              "std", np.round(ref_stats[1], 1))

    recs, tiles = [], []
    for r in rows:
        a_full = vsdata.load_a(r["a_path"])
        b_full = vsdata.load_b(r["b_path"])
        h, w = a_full.shape[:2]
        for k in range(args.crops):
            y = (h - args.res) * (k + 1) // (args.crops + 1)
            x = (w - args.res) * (k + 1) // (args.crops + 1)
            a = a_full[y:y + args.res, x:x + args.res]
            b = b_full[y:y + args.res, x:x + args.res]
            # Reflect-pad before inference so the conv/attention boundary effects land
            # outside the region we keep; the dark seam the model leaves at a patch edge
            # otherwise shows up as a shading band on the left/right of every crop.
            if args.pad > 0:
                a_in = np.pad(a, ((args.pad, args.pad), (args.pad, args.pad), (0, 0)),
                              mode="reflect")
            else:
                a_in = a
            cond_np = vsdata.make_condition(a_in, args.cond)
            cond = torch.from_numpy((cond_np / 127.5 - 1).astype(np.float32)).permute(2, 0, 1)[None].to(device, dtype=dtype)
            with torch.no_grad():
                if args.ensemble > 1:
                    # average several draws; the diagnostics showed both speckles and the
                    # large-scale mottling move between seeds, so this is pure noise removal
                    acc = None
                    for e in range(args.ensemble):
                        o = denoise(controlnet, vae, unet, te.expand(1, -1, -1), sched,
                                    cond, args.steps, device, dtype, seed=k * 100 + e,
                                    cn_scale=args.cn_scale, tile_decode=args.tile_decode,
                                    cfg_scale=args.cfg_scale,
                                    neg_emb=neg_emb.expand(1, -1, -1) if neg_emb is not None else None,
                                    vae_dec=vae_dec)
                        acc = o if acc is None else acc + o
                    out = acc / args.ensemble
                else:
                    out = denoise(controlnet, vae, unet, te.expand(1, -1, -1), sched,
                                  cond, args.steps, device, dtype, seed=k,
                                  cn_scale=args.cn_scale, tile_decode=args.tile_decode,
                                  cfg_scale=args.cfg_scale,
                                  neg_emb=neg_emb.expand(1, -1, -1) if neg_emb is not None else None,
                                  vae_dec=vae_dec)
            if args.pad > 0:
                p = args.pad
                out = out[:, :, p:p + args.res, p:p + args.res]
                cond_np = cond_np[p:p + args.res, p:p + args.res]
            pred = (out[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            gt = b.round().astype(np.uint8)
            if args.l_shift:
                # uniform lightness correction; the offset is a constant, so hue and
                # spatial structure are untouched (unlike mean/std colour matching)
                lab_p = cc.rgb_to_lab(pred.astype(np.float64))
                lab_p[..., 0] = np.clip(lab_p[..., 0] + args.l_shift, 0, 100)
                pred = np.clip(cc.lab_to_rgb(lab_p), 0, 255).round().astype(np.uint8)
            if args.gate >= 0:
                # pull hallucinated stain back to white where the input is blank
                g = blank_gate(cond_np[..., 0] if args.cond == "gray" else cond_np[..., 1],
                               args.gate, args.gate_soft)
                pred = (pred * g + 255.0 * (1 - g)).clip(0, 255).round().astype(np.uint8)
            if ref_stats is not None:
                pred = np.clip(match_in_mask(pred, ref_stats[0], ref_stats[1],
                                             args.post_strength), 0, 255).round().astype(np.uint8)

            mp, mg = stain_mask(pred.astype(np.float64)), stain_mask(gt.astype(np.float64))
            bg = ~mg
            # Background quality, measured on the *target's* background mask so it reads
            # "where the truth is blank, how bright and how even is our prediction".
            # Truth reference: L = 89.5 +- 1.2, so bg_std exposes the mottling directly.
            lp = cc.rgb_to_lab(pred.astype(np.float64))
            bg_L = lp[..., 0][bg]
            recs.append({
                "name": f"{r['name']}#c{k}",
                "psnr": round(metrics.psnr(pred, gt), 3),
                "ssim": round(metrics.ssim(pred, gt), 4),
                "dice_stain": round(dice(mp, mg), 4),
                "fp_stain": round(float(np.logical_and(mp, bg).sum() / max(mp.sum(), 1)), 4),
                "dE": round(delta_e(pred, gt, mg), 3),
                "bg_L": round(float(bg_L.mean()) if bg_L.size else float("nan"), 2),
                "bg_std": round(float(bg_L.std()) if bg_L.size else float("nan"), 2),
            })
            Image.fromarray(pred).save(
                os.path.join(args.out, "pred", f"{r['name'].rsplit('.',1)[0]}_c{k}.png"))
            if len(tiles) < 3:
                tiles.append((torch.from_numpy((cond_np / 127.5 - 1).astype(np.float32)).permute(2, 0, 1)[None].to(device, dtype=dtype),
                              out, torch.from_numpy((b / 127.5 - 1).astype(np.float32)).permute(2, 0, 1)[None].to(device, dtype=dtype), f"{r['name']}#c{k}"))
        if len(recs) % 10 < args.crops:
            print(f"  {len(recs)} samples")

    keys = ["psnr", "ssim", "dice_stain", "fp_stain", "dE", "bg_L", "bg_std"]
    with open(os.path.join(args.out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=["name"] + keys)
        wtr.writeheader()
        wtr.writerows(recs)
    summary = {k: float(np.mean([x[k] for x in recs])) for k in keys}
    print(f"n={len(recs)} (crops of {args.split})")
    for k in keys:
        print(f"  {k:11s} = {summary[k]:.4f}")
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"n={len(recs)} split={args.split} res={args.res} crops={args.crops} steps={args.steps}\n")
        for k in keys:
            f.write(f"{k}={summary[k]:.4f}\n")

    if tiles:
        th, tw = args.res, args.res
        canvas = Image.new("RGB", (tw * 3, (th + 16) * len(tiles)), "white")
        d = ImageDraw.Draw(canvas)
        for i, (c, p_, t, nm) in enumerate(tiles):
            y = i * (th + 16)
            canvas.paste(Image.fromarray((c[0].float().cpu().numpy().transpose(1, 2, 0) * 127.5 + 127.5).clip(0, 255).astype(np.uint8)), (0, y + 16))
            canvas.paste(Image.fromarray((p_[0].float().cpu().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)), (tw, y + 16))
            canvas.paste(Image.fromarray((t[0].float().cpu().numpy().transpose(1, 2, 0) * 127.5 + 127.5).clip(0, 255).astype(np.uint8)), (2 * tw, y + 16))
            d.text((3, y + 2), nm, fill="black")
        canvas.save(os.path.join(args.out, "grid.png"))
        print("saved", os.path.join(args.out, "grid.png"))


if __name__ == "__main__":
    main()
