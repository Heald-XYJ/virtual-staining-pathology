#!/usr/bin/env bash
# Retrain the ControlNet with a hue loss, then check whether it recovers the
# eosinophilic / basophilic distinction.
#
# Background: the noise-prediction objective never sees colour, so the model paints every
# cell the same average pink. eval_hue_bins showed the predicted Lab `a` axis spans only
# 2.62 (pix2pix manages 10.13) and the basophilic cells come out with the wrong sign.
#
# Success criteria (from eval_hue_bins output):
#   * a span  > 6      (currently 2.62)
#   * basophilic rows  pred a < 0   (currently +1.60, i.e. wrong direction)
#   * eosinophilic row pred a > 10  (currently 4.04)
#
# Usage:  bash run_hue_experiment.sh [hue_weight] [epochs]
set -euo pipefail

ROOT=${ROOT:-/root/autodl-tmp}
DATA=$ROOT/data
PROJ=$ROOT/project
SD=$ROOT/models/sd15
VAE=$ROOT/models/vae-ft-mse
LORA=$ROOT/lora_pap
BASE_CKPT=$ROOT/runs/edge_best/FINAL
OUT=$ROOT/runs/edge_hue
HUE_W=${1:-0.1}
EPOCHS=${2:-25}

cd "$PROJ"

echo "=== 1/4  train with hue loss (weight=$HUE_W, epochs=$EPOCHS) ==="
python train_controlnet_sd.py \
    --root "$DATA" --pairs "$DATA/pairs.csv" --sd "$SD" \
    --epochs "$EPOCHS" --batch 2 --res 512 --cond edge \
    --hue-weight "$HUE_W" --hue-every 4 \
    --out "$OUT" 2>&1 | tail -n 8

echo
echo "=== 2/4  sample with the new ControlNet ==="
python sample_controlnet.py \
    --root "$DATA" --pairs "$DATA/pairs.csv" --sd "$SD" \
    --ckpt "$OUT/last" --lora "$LORA" --lora-scale 0.4 \
    --limit 12 --crops 2 --steps 25 --cond edge \
    --cn-scale 1.4 --pad 32 --vae-decode "$VAE" --l-shift 23 \
    --out "$ROOT/runs/edge_hue_eval" 2>&1 | tail -n 10

echo
echo "=== 3/4  hue bins: new model ==="
python eval_hue_bins.py --pred "$ROOT/runs/edge_hue_eval/pred"

echo
echo "=== 4/4  hue bins: old model (reference) ==="
if [ -d "$ROOT/runs/edge_best/full72/pred" ]; then
    python eval_hue_bins.py --pred "$ROOT/runs/edge_best/full72/pred"
else
    echo "(reference not found, skipped)"
fi

echo
echo "Compare the two blocks: did the a span widen and did the basophilic row flip sign?"