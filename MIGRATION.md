# 新会话迁移说明

> 本文件写给"新开一个会话"后接手的人（或 AI）。读完这份就能无缝继续。

---

## 一、如何开新会话

1. 在 DeepSeek Harness 里新建会话
2. **工作区设为 `D:\AIGC`**（不是 C 盘）
3. 把下面「开场白」整段贴进对话框

### 开场白（直接复制）

```
继续之前的项目：用扩散模型给黑白细胞图做 Pap 染色（虚拟染色）。

请先读这三个文件，它们是完整的上下文：
- D:\AIGC\virtual_staining\PROJECT_STATE.md   （项目状态、结论、待办、全部路径）
- D:\AIGC\virtual_staining\问题清单.md          （6 个技术问题 + 查资料关键词）
- D:\AIGC\virtual_staining\研究路线参考.md      （外部评审建议：SPADE / Palette /
                                                 Brownian Bridge 三个架构 + 文献清单 +
                                                 裁剪后的实验优先级）

关键约定：
1. 工作区是 D:\AIGC，项目文件在 D:\AIGC\virtual_staining\
2. 跑 Python 前先设 $env:PYTHONPATH='D:\AIGC\.pylibs'（numpy/PIL/pypdf/markdown 都在里面）
3. 服务器是 AutoDL 克隆实例（557e4899），代码在 /root/autodl-tmp/project，
   数据在 /root/autodl-tmp/data；我手动在服务器终端执行命令，你只给命令+判读标准
4. 项目报告在 D:\AIGC\virtual_staining\项目报告.md（49 页 PDF 同名）

现在的状态：扩散模型的研究部分已基本完成，结论见 PROJECT_STATE.md 第二节。
下一步是待办列表里的「VAE 解码基准测试」（脚本已写好，无需 GPU）。

出对比图时务必注意 MIGRATION.md 第八节——最终效果来自后处理链路，
只按"训练轮次"出图会漏掉效果最好的版本。

给我第一条命令。
```

---

## 二、环境要点

| 项 | 值 |
|---|---|
| 工作区 | `D:\AIGC` |
| 项目目录 | `D:\AIGC\virtual_staining` |
| 代码 | `D:\AIGC\virtual_staining\project`（37 个 .py）|
| Python 依赖 | `D:\AIGC\.pylibs`（62 MB：numpy / PIL / pypdf / markdown）|
| 系统 Python | 无 numpy/PIL，**必须设 PYTHONPATH** |

### 每次跑 Python 前

```powershell
$env:PYTHONPATH='D:\AIGC\.pylibs'
```

### 打包上传（项目代码 → project.zip）

```powershell
$env:PYTHONPATH='D:\AIGC\.pylibs'
python 'D:\AIGC\virtual_staining\make_zip.py'
# 输出 D:\AIGC\virtual_staining\dist\project.zip，并打印 md5
```

### 重新生成 PDF 报告

```powershell
$env:PYTHONPATH='D:\AIGC\.pylibs'
python 'D:\AIGC\virtual_staining\build_pdf.py'
# 需要 Chrome，若沙箱拦截则用 danger-full-access
```

---

## 三、目录结构

```
D:\AIGC\
├── .pylibs\                       Python 依赖（62 MB）
├── paired_virtual_staining\       原始数据（train/A, train/B, val/...）
└── virtual_staining\
    ├── PROJECT_STATE.md           ★ 项目状态（先读这个）
    ├── 问题清单.md                 ★ 6 个技术问题 + 搜索关键词
    ├── 研究路线参考.md              ★ 外部评审建议 + 文献清单 + 实验优先级
    ├── 项目报告.md                 报告源文件（49 页）
    ├── 项目报告.pdf                报告成品（33 MB）
    ├── make_zip.py                打包脚本
    ├── build_pdf.py               报告转 PDF
    ├── dataset\                   pairs.csv（726 对）、质检结果
    ├── project\                   37 个 Python 脚本（训练/推理/评估）
    ├── results\                   对比图（compare/）、v2 结果、扩散结果
    ├── docs\                      指标示意图
    └── dist\                      project.zip（上传服务器用）
```

---

## 四、服务器端（AutoDL）

| 项 | 值 |
|---|---|
| 实例 | 克隆机 `557e4899`（RTX 4090 24G）|
| 备用 | 原机 `7dde4b87`（数据盘有早期结果，**不要释放**）|
| 代码 | `/root/autodl-tmp/project` |
| 数据 | `/root/autodl-tmp/data`（**root 就是 data**，pairs.csv 里是相对路径）|
| SD1.5 | `/root/autodl-tmp/models/sd15` |
| ft-mse VAE | `/root/autodl-tmp/models/vae-ft-mse` |
| 扩散模型 | `/root/autodl-tmp/runs/edge_best/FINAL` |
| LoRA | `/root/autodl-tmp/lora_pap` |
| v2 基线 | `/root/autodl-tmp/runs/pix2pix_v2/best.pt` |

### 上传新代码

```bash
cd /root/autodl-tmp && md5sum project.zip && unzip -oq project.zip -d project
```

---

## 五、当前进度（2026-11-30）

### 已完成

| 项 | 结果 |
|---|---|
| 数据修复 | 原数据 93% 配对错误，已重建 726 对 |
| v2 基线 | PSNR 26.48 / dice 0.784 / dE 14.44 / 核召回 102.8% |
| 扩散 24 组实验 | 独立生成失败；作为精修器（SDEdit）提升指标但丢 25% 核 |
| 三个上限 | 24 灰阶 / 背景 71–86% / **细胞类型可分性 57.65%** |
| 最终交付 | safe 模式（v2+核修正）PSNR 27.63、核完整 |
| 报告 | 49 页，24 组实验 |

### 未完成（待办）

| # | 任务 | 需要 GPU | 脚本是否就绪 |
|---|---|---|---|
| **1** | **VAE 解码基准测试** | ❌ 不需要 | ✅ `vae_zero_probe.py` 已就绪 |
| 2 | 深度特征可分性（ResNet18 等 4 组对照） | ⚠️ 需要但可 CPU | ❌ 待写 |
| 3 | 读 Zhang 2025 Nature Comm（Brownian Bridge） | ❌ | — |
| 4 | SPADE 软掩膜版空间条件 | ✅ | ❌ 待设计 |
| 5 | 核区域保护版 SDEdit | ✅ | ❌ 待写 |
| 6 | v3 重训（Lab 色度损失） | ✅ | ✅ `train_pix2pix.py --chroma` 已就绪 |
| 7 | 全图版本流水线 | ✅ | ✅ `infer_full.py` 已就绪 |
| 8 | 报告定稿 | ❌ | — |

### 第一个动作（不需要 GPU，1 分钟）

```bash
cd /root/autodl-tmp && md5sum project.zip && unzip -oq project.zip -d project && cd project && python vae_zero_probe.py
```

目的：验证一个从未证实的假设——"SD VAE 中 latent≈0 解码为中灰"。
它会输出全零 latent、各种常数 latent、以及真实图像 latent 解码后的 Lab 值。

---

## 六、重要的方法学约定

1. **每轮改动必须留对比图**（报告 8.6 节的约定）
2. **均值型指标必须配合分布型指标**（dE 会掩盖双峰分布，见"四次指标陷阱"）
3. **核计数是唯一能发现"丢核"的指标**
4. 给服务器命令时，如果涉及 `--root`，一定是 `/root/autodl-tmp/data`（不是 data/ 的子目录）

---

## 七、常见坑（已踩过）

| 坑 | 正确做法 |
|---|---|
| `--root` 写成 `data/paired_virtual_staining` | 必须写 `data` |
| PowerShell `Set-Content -Encoding utf8` 写 BOM | 用 `write` 工具或 `[System.IO.File]::WriteAllText` + UTF8Encoding(false) |
| `Compress-Archive` 写反斜杠，Linux 解压失败 | 用 `make_zip.py`（POSIX 分隔符）|
| Chrome headless 在沙箱内失败 | 用 `danger-full-access` |
| 训练命令接 `| tail` 会缓冲，看起来像卡住 | 重定向到日志文件，另起命令 `tail` |
| 比较两个模型的色相统计 | 必须同口径（全图 vs 裁剪差异很大）|
| **只对比"训练产物"，漏掉后处理链路** | 见第八节——最终效果来自"训练 + 后处理"，必须单独出图 |

---

## 八、重要：最终效果来自后处理链路，不在"训练轮次"里

如果只按训练产物出对比图（v1/v2/diff*/controlnet*），**会漏掉效果最好的几个版本**，
因为它们是"训练 + 后处理"的组合，不是独立的训练产物。

### 完整链路

```
pix2pix v2（训练产物）
    │
    ├─► [safe 模式]  + 核颜色修正  ──────────────► PSNR 27.63 / dice 0.792 / 核召回 102.8%  ★推荐
    │
    └─► SDEdit 精修（用扩散 Final）  ──► + 核修正 ─► PSNR 28.27 / 核召回 74.6%  ★视觉最好但丢核
```

### 各个后处理版本的预测文件位置

| 版本 | 目录 | 指标 |
|---|---|---|
| v2（基线） | `runs/pix2pix_v2/eval_crops512/pred` | PSNR 26.48 / dice 0.784 / 核 102.8% |
| 纯扩散（最终配置） | `runs/edge_best/cnvaeftmse_1.4/pred` | dice 0.847 / dE 14.61 / 色相跨度 2.62 |
| SDEdit 精修 | `runs/edge_best/sdedit_0.35/pred` | PSNR 28.27 / dice 0.799 / 核 74.6% |
| **safe（v2+核修正）** | `runs/edge_best/v2_nucfix/pred` | **PSNR 27.63 / dE 13.12 / 核 102.8%** |
| vivid（SDEdit+核修正） | `runs/edge_best/nucfix_over/pred` | PSNR 28.27 / 核 74.6% |

### 出图时应该做的

**图 1：训练产物演进**（已有，13 张 sheet 覆盖）
`A | v1 | v2 | diff4 | ControlNet(灰度) | ControlNet(边缘) | 真值`

**图 2：后处理链路**（这一张必须单独出，最容易被漏）
`A | v2 | 纯扩散 | SDEdit | 核修正(safe) | 真值`

两列的区别：图 1 回答"哪次训练更好"，图 2 回答"最终交付长什么样"。
**答辩/汇报时图 2 更重要。**

### 生成后处理图的命令（无需重新推理，文件已存在）

```bash
# 先确认这些目录还在
ls -d /root/autodl-tmp/runs/edge_best/{cnvaeftmse_1.4,sdedit_0.35,v2_nucfix,nucfix_over}/pred
```

如果某个目录被清理：
- `sdedit_0.35` 需重跑（`sdedit_refine.py`，约 10 分钟，要 GPU）
- `v2_nucfix` / `nucfix_over` 是纯 numpy 后处理，1 分钟可重建（`fix_nucleus.py`）