"""Sweep the ControlNet conditioning scale and report background quality.

Motivation: at cn_scale=1.5 the background follows the input's brightness (~218)
instead of the target's (~224) and picks up mottling, so the picture looks dirty and
dark. cn_scale also controls how strongly the model obeys the input, so lowering it
trades alignment for a cleaner background. This script maps that trade-off.

Truth reference for the background: Lab L = 89.5 +- 1.2 (RGB ~= [223, 224, 226]).

    python sweep_cn.py --scales 1.2 1.3 1.4 1.5 --tile-decode
"""
import argparse
import csv
import os
import subprocess
import sys

import numpy as np

KEYS = ["psnr", "ssim", "dice_stain", "fp_stain", "dE", "bg_L", "bg_std"]


def read_summary(d):
    p = os.path.join(d, "summary.txt")
    if not os.path.exists(p):
        return None
    out = {}
    for line in open(p, encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/autodl-tmp/vs/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/vs/data/pairs.csv")
    p.add_argument("--sd", default="/root/autodl-tmp/vs/sd15")
    p.add_argument("--ckpt", default="/root/autodl-tmp/vs/edge_best/FINAL")
    p.add_argument("--lora", default="/root/autodl-tmp/vs/lora_pap")
    p.add_argument("--lora-scale", type=float, default=0.4)
    p.add_argument("--out-root", default="/root/autodl-tmp/vs/edge_best")
    p.add_argument("--scales", nargs="+", type=float, default=[1.2, 1.3, 1.4, 1.5])
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--cond", default="edge")
    p.add_argument("--tile-decode", action="store_true")
    p.add_argument("--vae-decode", default="")
    p.add_argument("--cfg-scale", type=float, default=1.0)
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--pad", type=int, default=0,
                   help="reflect-pad before inference, then crop back (multiple of 8)")
    p.add_argument("--tag", default="",
                   help="output dir prefix override (default: tile/plain)")
    p.add_argument("--skip-run", action="store_true", help="only aggregate existing dirs")
    args = p.parse_args()

    if args.tag:
        tag = args.tag
    elif args.vae_decode:
        tag = "vaeftmse"
    elif args.cfg_scale != 1.0:
        tag = f"cfg{args.cfg_scale}"
    elif args.pad > 0:
        tag = f"pad{args.pad}"
    else:
        tag = "tile" if args.tile_decode else "plain"
    rows = []
    for s in args.scales:
        od = os.path.join(args.out_root, f"cn{tag}_{s}")
        if not args.skip_run:
            cmd = [sys.executable, "sample_controlnet.py",
                   "--root", args.root, "--pairs", args.pairs, "--sd", args.sd,
                   "--ckpt", args.ckpt, "--lora", args.lora,
                   "--lora-scale", str(args.lora_scale), "--out", od,
                   "--limit", str(args.limit), "--crops", str(args.crops),
                   "--steps", str(args.steps), "--cond", args.cond,
                   "--cn-scale", str(s)]
            if args.tile_decode:
                cmd.append("--tile-decode")
            if args.pad > 0:
                cmd += ["--pad", str(args.pad)]
            if args.vae_decode:
                cmd += ["--vae-decode", args.vae_decode]
            if args.cfg_scale != 1.0:
                cmd += ["--cfg-scale", str(args.cfg_scale)]
            if args.negative_prompt:
                cmd += ["--negative-prompt", args.negative_prompt]
            print(f"\n=== cn_scale={s} -> {od}")
            r = subprocess.run(cmd)
            if r.returncode != 0:
                print("  failed, skipping")
                continue
        summ = read_summary(od)
        if summ:
            rows.append({"cn_scale": s, **summ})

    if not rows:
        raise SystemExit("nothing to aggregate")

    rows.sort(key=lambda z: z["cn_scale"])
    keys = [k for k in KEYS if k in rows[0]]
    print(f"\n=== summary (tag={tag}, tile_decode={args.tile_decode}, pad={args.pad}) ===")
    hdr = " ".join(f"{k:>9}" for k in keys)
    print(f"{'cn_scale':>8} {hdr}")
    for r in rows:
        print(f"{r['cn_scale']:>8.2f} " + " ".join(f"{r[k]:>9.3f}" for k in keys))
    print("\nreference: truth background  L=89.5  std=1.2")

    out = os.path.join(args.out_root, f"sweep_cn_{tag}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cn_scale"] + keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()