#!/usr/bin/env bash
# 虚拟染色开工脚本（AutoDL）。用法：
#   bash vs.sh setup    # 解压数据 + 装依赖 + 打印配对统计
#   bash vs.sh check    # 数据管线自检（不训练）
#   bash vs.sh smoke    # 8 步冒烟训练（约 2 分钟），确认环境没问题
#   bash vs.sh train    # 基线 v1：纯 L1，256，120 轮
#   bash vs.sh train2   # 基线 v2：384 + 感知损失 + 梯度损失，150 轮（推荐）
#   bash vs.sh status   # v1 进度
#   bash vs.sh status2  # v2 进度
#   bash vs.sh eval     # v1 评估
#   bash vs.sh eval2    # v2 评估
#   bash vs.sh log      # 生成 v1 训练日志（metrics.csv + 曲线图 + training_log.md）
#   bash vs.sh log2     # 生成 v2 训练日志
#   bash vs.sh diff     # 扩散模型训练（384, 条件 DDPM）
#   bash vs.sh status3  # 扩散训练进度
#   bash vs.sh evald    # 扩散模型全图推理与评估
#   bash vs.sh logd     # 生成扩散训练日志
#
# 可用环境变量覆盖：ROOT / PROJ / RUN / RUN2 / B2 / EPOCHS2

set -eu

ROOT="${ROOT:-/root/autodl-tmp}"
DATA="$ROOT/data"
PROJ="${PROJ:-$ROOT/project}"
PAIRS="$DATA/pairs.csv"
RUN="${RUN:-$ROOT/runs/pix2pix}"
RUN2="${RUN2:-$ROOT/runs/pix2pix_v2}"
RUN3="${RUN3:-$ROOT/runs/diff}"
ZIP="$ROOT/paired_virtual_staining.zip"
CMD="${1:-help}"

gpu_batch() {
  mem=0
  if command -v nvidia-smi >/dev/null 2>&1; then
    mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 0)
  fi
  case "$mem" in
    ''|*[!0-9]*) mem=0 ;;
  esac
  if [ "$mem" -ge 40000 ]; then echo 32
  elif [ "$mem" -ge 20000 ]; then echo 16
  elif [ "$mem" -ge 10000 ]; then echo 8
  else echo 4
  fi
}

show_status() {
  dir="$1"
  label="$2"
  echo "== $label 训练日志 ($dir) =="
  tail -n 15 "$dir/log.txt" 2>/dev/null || echo "(还没有 log.txt，训练可能刚启动)"
  echo "== 最近 5 张样本图 =="
  ls -t "$dir/samples" 2>/dev/null | head -n 5 || true
  echo "== GPU =="
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
  fi
}

cd "$PROJ"

case "$CMD" in
setup)
  echo "== 环境 =="
  python -V
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
  python -c "import torchvision; print('torchvision', torchvision.__version__)" 2>/dev/null || echo "torchvision: 缺失（v2 感知损失会自动关闭）"
  if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; fi
  echo "== 依赖 =="
  python -m pip install -q numpy pillow
  if [ ! -d "$DATA/train" ]; then
    echo "== 解压数据 =="
    mkdir -p "$DATA"
    unzip -q "$ZIP" -d "$DATA"
  else
    echo "== 数据已存在，跳过解压 =="
  fi
  cp -f "$ROOT/pairs.csv" "$PAIRS"
  echo "== 配对统计 =="
  python - "$DATA" "$PAIRS" <<'PY'
import sys
sys.path.insert(0, ".")
import vsdata
root, pairs = sys.argv[1], sys.argv[2]
for s in ("train", "val", "test"):
    rows = vsdata.read_manifest(root, pairs, s)
    print("%-5s %4d pairs, %3d groups" % (s, len(rows), len({r["group"] for r in rows})))
PY
  echo "== 完成，下一步：bash vs.sh check =="
  ;;
check)
  python check_data.py --root "$DATA" --pairs "$PAIRS"
  ;;
smoke)
  python train_pix2pix.py --root "$DATA" --pairs "$PAIRS" --out /tmp/smoke \
    --crop 128 --batch 4 --workers 2 --epochs 1 --max-steps 8
  echo "== 冒烟通过后执行：bash vs.sh train =="
  ;;
train)
  B=$(gpu_batch)
  mkdir -p "$RUN"
  nohup python train_pix2pix.py --root "$DATA" --pairs "$PAIRS" --out "$RUN" \
    --batch "$B" --epochs 120 > "$RUN/train.out" 2>&1 &
  echo "已启动 v1，pid=$! , batch=$B"
  sleep 5
  tail -n 8 "$RUN/log.txt" 2>/dev/null || tail -n 8 "$RUN/train.out"
  ;;
train2)
  B="${B2:-16}"
  E="${EPOCHS2:-150}"
  mkdir -p "$RUN2"
  nohup python train_pix2pix.py --root "$DATA" --pairs "$PAIRS" --out "$RUN2" \
    --crop 384 --batch "$B" --epochs "$E" \
    --l1 20 --perceptual 10 --grad 5 > "$RUN2/train.out" 2>&1 &
  echo "已启动 v2（384, 感知+梯度损失），pid=$! , batch=$B , epochs=$E"
  sleep 10
  tail -n 12 "$RUN2/log.txt" 2>/dev/null || tail -n 12 "$RUN2/train.out"
  echo "---- 之后用：bash vs.sh status2 ----"
  ;;
status)
  show_status "$RUN" "v1"
  ;;
status2)
  show_status "$RUN2" "v2"
  ;;
eval)
  python eval.py --root "$DATA" --pairs "$PAIRS" --ckpt "$RUN/best.pt" --out "$RUN/eval"
  echo "== 结果：$RUN/eval/grid.png 和 summary.txt =="
  ;;
eval2)
  python eval.py --root "$DATA" --pairs "$PAIRS" --ckpt "$RUN2/best.pt" --out "$RUN2/eval" \
    --tile 384 --stride 288
  echo "== 结果：$RUN2/eval/grid.png 和 summary.txt =="
  ;;
log)
  python make_log.py --run "$RUN"
  ;;
log2)
  python make_log.py --run "$RUN2"
  ;;
diff)
  mkdir -p "$RUN3"
  nohup python train_diffusion.py --root "$DATA" --pairs "$PAIRS" --out "$RUN3" \
    --crop "${CROP3:-256}" --batch "${B3:-16}" --epochs "${E3:-800}" \
    --schedule "${SCHED3:-cosine}" --cell-bias "${BIAS3:-1}" \
    > "$RUN3/train.out" 2>&1 &
  echo "已启动扩散训练 pid=$!  crop=${CROP3:-256} batch=${B3:-16} epochs=${E3:-800} sched=${SCHED3:-cosine}"
  sleep 25
  tail -n 12 "$RUN3/log.txt" 2>/dev/null || tail -n 12 "$RUN3/train.out"
  ;;
status3)
  show_status "$RUN3" "diffusion"
  ;;
evald)
  python sample_diffusion.py --root "$DATA" --pairs "$PAIRS" --ckpt "$RUN3/best.pt" \
    --out "$RUN3/eval" --steps "${STEPS:-30}" --guidance "${GUID3:-2.0}" \
    --tile "${TILE3:-256}" --stride "${STRIDE3:-192}"
  ;;
logd)
  python make_log.py --run "$RUN3"
  ;;
*)
  sed -n '2,17p' "$0"
  ;;
esac
