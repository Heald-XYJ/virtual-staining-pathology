# 虚拟染色 · pix2pix 基线（AutoDL）

把极低对比度的黑白细胞图（A）映射为巴氏染色图（B）。本目录是**基线**，用来验证数据管线正确、
并给出扩散模型必须超过的参照分数。

## 文件

| 文件 | 作用 |
|---|---|
| `vsdata.py` | 读 `pairs.csv`、对比度归一化、细胞密集区优先随机裁剪、几何增强 |
| `models.py` | U-Net 生成器 + 70×70 条件 PatchGAN |
| `train_pix2pix.py` | 训练（AMP、按 val L1 存 best） |
| `infer.py` | 全图重叠 tile 推理 + Hann 窗融合 |
| `eval.py` | test 集全图推理、PSNR/SSIM、对比图 |
| `metrics.py` | 纯 numpy 的 PSNR/SSIM |
| `check_data.py` | **不需要 torch** 的数据自检（本地就能跑） |

## 已在本地验证（CPU）

- `models.py`：64/256 输入的前向形状正确，G/D 反向传播正常
- `train_pix2pix.py`：8 步真实数据训练跑通（loss 从 64 降到 34，val L1 0.315）
- `infer.py`：1150×900 全图 tile 推理跑通，加反射填充后无接缝
- `eval.py`：端到端出 PSNR/SSIM + 对比图
- `metrics.py`：自检 PSNR(自身)=99、SSIM(自身)=1.0、偏移 10 灰阶 → 28.2 dB

CPU 冒烟测试（约 1 分钟，验证改动没把管线弄坏）：

```bash
python train_pix2pix.py --root /root/autodl-tmp/data --pairs /root/autodl-tmp/data/pairs.csv \
  --out /tmp/smoke --crop 96 --batch 4 --workers 0 --epochs 1 --max-steps 8 --no-amp
```


## AutoDL 步骤

### 1. 传数据
本地打包（约 55 MB）：

```powershell
Compress-Archive -Path D:\AIGC\paired_virtual_staining -DestinationPath D:\pvs.zip
```

AutoDL 网页「文件」上传到 `/root/autodl-tmp/`，然后：

```bash
cd /root/autodl-tmp && unzip -q pvs.zip && mv paired_virtual_staining data
cp /path/to/pairs.csv /root/autodl-tmp/data/pairs.csv
```

`pairs.csv` 里的路径是相对 `data/` 的（如 `train/A/1_1_1.jpg`），所以 `--root` 指到
`/root/autodl-tmp/data`，`--pairs` 指到 `/root/autodl-tmp/data/pairs.csv`。

### 2. 环境
AutoDL 镜像选 `PyTorch 2.x / CUDA 12.x / Python 3.10`，然后：

```bash
pip install -q numpy pillow
```

### 3. 先自检（1 分钟）
```bash
cd /root/autodl-tmp/project
python check_data.py --root /root/autodl-tmp/data --pairs /root/autodl-tmp/data/pairs.csv
```
期望输出：`train 582 / val 72 / test 72`，且 `group overlap` 全为 0。

### 4. 训练
```bash
python train_pix2pix.py \
  --root /root/autodl-tmp/data --pairs /root/autodl-tmp/data/pairs.csv \
  --out /root/autodl-tmp/runs/pix2pix --batch 12 --epochs 120
```
后台跑：
```bash
nohup python train_pix2pix.py ... > train.out 2>&1 &
tail -f /root/autodl-tmp/runs/pix2pix/log.txt
```
24 GB 卡：`--batch 16` 也可以；8 GB 卡用 `--batch 4 --crop 256`。

### 5. 评估
```bash
python eval.py --root /root/autodl-tmp/data --pairs /root/autodl-tmp/data/pairs.csv \
  --ckpt /root/autodl-tmp/runs/pix2pix/best.pt --out /root/autodl-tmp/runs/pix2pix/eval
```

## 关键设计决定（别改坏）

1. **只认 `pairs.csv`**。原始目录里 A/B 被拆散在 train/val，按目录顺序 `zip` 会 93% 配错。
2. **`a_rel` / `b_rel` 是物理路径，`split` 是逻辑划分，两者不一致是正常的**。
   例如 `a_rel=train/A/101_1_2.jpg` 而 `b_rel=val/B/transformed_101_1_2.jpg`、`split=train`——
   这张图的染色图物理上躺在 `val/` 目录里（原始划分的 bug），但训练时它们属于同一对、同一个 split。
   不要"修正"路径，读清单即可。
3. **A 用全局固定窗口拉伸，不要逐图拉伸**。原始 A 亮度 227±7，动态范围中位数只有 24 个灰阶。
   逐图百分位拉伸会把每张图的噪声放大 10 倍，空白视野会变成满屏噪点（已实测对比）。
   `vsdata.load_a` 默认 `mode="global", lo=180, hi=235` 并做 σ=0.6 高斯去 JPEG 块效应；
   换仪器/换染色批次后需要重新标定这两个常数（跑 `check_data.py` 看 A 的分布）。
4. **评估用全图 tile 推理**，不要用 256 patch 的指标，patch 边界会严重拉低分数。
   推理时每个 tile 反射填充 16 px 再裁回，否则拼接会有可见接缝。
5. **不要对 B 做颜色增强**，会破坏染色的一致性。
6. **按组切分**。同一涂片的 4 个视野不跨 split，否则 PSNR 会虚高。

## 预期基线

- 训练 ~20 epoch 后 val L1 明显下降，预测应能复现细胞位置与大致色调
- PSNR 参考区间 22–28 dB。若低于 20，先查数据而不是调模型
- 基线的典型失败模式：细胞区域糊成一片淡粉色、核位置偏移、背景出现色斑——这些正是扩散模型要改善的点

## 下一步（扩散）

基线稳定后，把 `models.build_generator` 换成条件 DDPM（Palette 式），复用同一份 `vsdata`、
同一套 `eval.py`，就能直接和基线对比。**不要**在数据管线跑通之前动扩散模型。
