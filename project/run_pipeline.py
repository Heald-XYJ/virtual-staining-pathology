"""Unified entry point for the two delivery modes.

safe  : pix2pix v2 + nucleus colour correction. No diffusion involved.
        Highest structural integrity (nucleus recall 102.8%).
vivid : adds SDEdit refinement before the nucleus correction.
        Higher PSNR / lower dE, but the diffusion pass merges or drops ~25% of nuclei.

Both write to <out>/{pred, metrics.csv, summary.txt} so downstream tools (compare grids,
nucleus counting, hue bins) work unchanged.

    python run_pipeline.py --mode safe  --init .../pix2pix_v2/eval_crops512/pred --out .../mode_safe
    python run_pipeline.py --mode vivid --init .../pix2pix_v2/eval_crops512/pred --out .../mode_vivid
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd):
    print("\n$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        raise SystemExit(f"step failed: {cmd[1]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["safe", "vivid"])
    p.add_argument("--init", default="/root/autodl-tmp/runs/pix2pix_v2/eval_crops512/pred",
                   help="pix2pix prediction directory")
    p.add_argument("--out", required=True)
    p.add_argument("--root", default="/root/autodl-tmp/data")
    p.add_argument("--pairs", default="/root/autodl-tmp/data/pairs.csv")
    p.add_argument("--sd", default="/root/autodl-tmp/models/sd15")
    p.add_argument("--ckpt", default="/root/autodl-tmp/runs/edge_best/FINAL")
    p.add_argument("--lora", default="/root/autodl-tmp/lora_pap")
    p.add_argument("--vae-decode", default="/root/autodl-tmp/models/vae-ft-mse")
    p.add_argument("--strength", type=float, default=0.35)
    p.add_argument("--crops", type=int, default=2)
    p.add_argument("--limit", type=int, default=12)
    # nucleus correction targets (see 6.16); overshoot so one pass lands on the truth
    p.add_argument("--target-l", type=float, default=32.0)
    p.add_argument("--target-b", type=float, default=-45.0)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    stage1 = args.init
    if args.mode == "vivid":
        mid = os.path.join(args.out, "_sdedit")
        run([sys.executable, "sdedit_refine.py",
             "--root", args.root, "--pairs", args.pairs, "--sd", args.sd,
             "--ckpt", args.ckpt, "--lora", args.lora,
             "--vae-decode", args.vae_decode,
             "--init", args.init, "--out", mid,
             "--strength", str(args.strength),
             "--crops", str(args.crops), "--limit", str(args.limit)])
        stage1 = os.path.join(mid, "pred")

    run([sys.executable, "fix_nucleus.py",
         "--root", args.root, "--pairs", args.pairs,
         "--pred", stage1, "--out", args.out,
         "--target-l", str(args.target_l), "--target-b", str(args.target_b),
         "--crops", str(args.crops), "--limit", str(args.limit)])

    print(f"\n=== {args.mode} pipeline done -> {args.out}")
    if args.mode == "vivid":
        print("NOTE: the SDEdit pass typically removes ~25% of nuclei; "
              "use 'safe' when structural integrity matters (see 6.17).")


if __name__ == "__main__":
    main()