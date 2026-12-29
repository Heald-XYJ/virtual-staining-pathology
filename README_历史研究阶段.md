# 虚拟染色项目（黑白细胞图 → 巴氏染色图）

用扩散模型把**未染色/极低对比度**的细胞显微镜图映射为**巴氏染色图**。本目录是项目的全部家当。

数据本体在 `D:\AIGC\paired_virtual_staining\`（`train/`、`val/` 原始结构，勿改）。

---

## 先看哪个文件

| 你想做什么 | 打开 |
|---|---|
| **看项目全貌与最终结果** | **[项目报告.md](项目报告.md)** |
| 了解数据被查出了什么问题、怎么修的 | [report.md](report.md) |
| 上 AutoDL 开跑（拿到机器后照着做） | [dist/START_HERE.md](dist/START_HERE.md) |
| 看代码怎么用、设计决定为什么这么定 | [project/README.md](project/README.md) |
| 学扩散模型与虚拟染色的背景知识 | [docs/01_learning_path.md](docs/01_learning_path.md) |
| 要上传到服务器的文件 | [dist/](dist/) |

---

## 目录结构

```
D:\AIGC\virtual_staining\
├── README.md               ← 你在这里
├── report.md               ← 配对质检报告（划分错误、对齐、图像统计）
│
├── dataset\                ← 【核心】训练唯一依据
│   ├── pairs.csv           ←   726 对清单 + 无泄漏 train/val/test 划分
│   ├── pair_quality.csv    ←   每对的 NCC / 位移 / 信号强度（全量 726 对）
│   └── orphans.csv         ←   2 个无法配对的文件
│
├── project\                ← 【代码】AutoDL 上直接跑
│   ├── README.md           ←   用法与设计决定
│   ├── vsdata.py           ←   数据管线（清单读取、A 归一化、裁剪增强）
│   ├── models.py           ←   U-Net + PatchGAN
│   ├── train_pix2pix.py    ←   训练
│   ├── infer.py            ←   全图 tile 推理（带反射填充）
│   ├── eval.py             ←   test 集评估（PSNR/SSIM + 对比图）
│   ├── metrics.py          ←   纯 numpy 指标
│   └── check_data.py       ←   不需要 torch 的数据自检
│
├── qc\                     ← 【证据】质检图，出问题先看这里
│   ├── overview.png        ←   随机 12 对总览
│   ├── evidence.png        ←   A 增强 / B / 结构叠加对照
│   ├── group_1.png         ←   一个样本的 4 个视野
│   ├── overlay_*.png       ←   1:1 结构叠加（验证核位置重合）
│   ├── worst_pairs.png     ←   相关系数最低的 12 对
│   └── crops.png           ←   A 预处理方案对比（全局 vs 逐图）
│
├── dist\                   ← 【上传包】
│   ├── paired_virtual_staining.zip  (47 MB，已修正为正斜杠)
│   ├── pairs.csv
│   ├── project.zip
│   ├── vs.sh               ←   一键脚本
│   └── START_HERE.md
│
└── *.py                    ← 质检/分析脚本（analyze_pairs / verify_all / finalize_dataset …）
```

---

## 三个必须记住的结论

1. **原始 `train/val` 是坏的**。A 与 B 被各自独立打乱后切分，187 对跨 split，按目录顺序 `zip` 加载会 577/618 配错。
   已重建为 `dataset/pairs.csv`：726 对、182 个样本组、按组划分 train 582 / val 72 / test 72、零泄漏。
2. **A 与 B 同视野、已对齐**。全量 726 对实测：位移中位数 0 px、95% 分位 3 px，结构相关 NCC 中位数 0.65。
   不需要配准；`pairs.csv` 里的相对路径直接指到真实文件。
3. **A 必须先做对比度归一化**。原始 A 亮度 227±7、动态范围只有 24 个灰阶，逐图拉伸会把噪声放大 10 倍。
   代码里用全局固定窗口 `[180, 235]` + σ=0.6 去噪，换仪器后需要重新标定。

---

## 常用命令（本机，只做质检）

```powershell
# 数据自检（不需要 torch）
cd D:\AIGC\virtual_staining\project
python check_data.py --root D:\AIGC\paired_virtual_staining --pairs ..\dataset\pairs.csv
```

重新生成质检图 / 校验（需要 numpy + pillow）：

```powershell
$env:PYTHONPATH = "D:\AIGC\virtual_staining"
python D:\AIGC\virtual_staining\verify_all.py
```

训练在 AutoDL 上做，见 [dist/START_HERE.md](dist/START_HERE.md)。

---

## 当前状态

| 阶段 | 状态 |
|---|---|
| 0. 配对与质检 | 完成（726 对全量校验） |
| 1. 数据管线 | 完成（本地 CPU 跑通） |
| 2. pix2pix 基线 | **v1 26.11/0.8547；v2 25.66/0.8673（最终基线）** |
| 3. 条件扩散模型 | 四次尝试（调度/采样/CFG），均未达基线；已完成失败定位（见报告第 5 节） |
| 4. 评估 + 盲评 | 统计指标完成，专家盲评待做 |

详细结论见 [项目报告.md](项目报告.md)。
