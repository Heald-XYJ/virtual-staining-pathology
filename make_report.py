"""Quantify the damage in the original split and render a dataset overview sheet."""
import os
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

import analyze_pairs as ap

ROOT = ap.ROOT
OUT = ap.OUT


def orig_split_stats():
    a = {s: sorted(os.listdir(os.path.join(ROOT, s, "A"))) for s in ("train", "val")}
    b = {s: sorted(f[len("transformed_"):] for f in os.listdir(os.path.join(ROOT, s, "B"))) for s in ("train", "val")}
    within = {s: len(set(a[s]) & set(b[s])) for s in a}
    naive = {s: sum(1 for x, y in zip(a[s], b[s]) if x != y) for s in a}
    groups = {s: {n.split("_")[0] for n in a[s]} for s in a}
    return {
        "files": {s: (len(a[s]), len(b[s])) for s in a},
        "within_split_pairs": within,
        "straddling_pairs": 726 - sum(within.values()),
        "naive_zip_mismatch": naive,
        "groups": {s: len(groups[s]) for s in a},
        "shared_groups": len(groups["train"] & groups["val"]),
    }


def robust_stretch(x, lo=1, hi=99.5):
    a, b = np.percentile(x, lo), np.percentile(x, hi)
    if b <= a:
        b = a + 1
    return np.clip((x - a) / (b - a) * 255, 0, 255).astype(np.uint8)


def overview(rows, n=12, W=300):
    rng = np.random.default_rng(3)
    idx = sorted(rng.choice(len(rows), size=min(n, len(rows)), replace=False))
    tiles = []
    for i in idx:
        r = rows[i]
        with Image.open(os.path.join(ROOT, r["a_rel"])) as im:
            A = np.asarray(im.convert("L"), dtype=np.float32)
        with Image.open(os.path.join(ROOT, r["b_rel"])) as im:
            B = im.convert("RGB")
            h = int(round(B.height * W / B.width))
            Bs = B.resize((W, h), Image.LANCZOS)
        st = Image.fromarray(robust_stretch(A), "L").resize((W, h), Image.LANCZOS)
        tiles.append((r["name"], r["split"], np.asarray(st.convert("RGB")), np.asarray(Bs)))
    th, tw = tiles[0][2].shape[:2]
    cols = 3
    rowsn = (len(tiles) + cols - 1) // cols
    pad = 20
    canvas = Image.new("RGB", (tw * 2 * cols, rowsn * (th + pad)), "white")
    d = ImageDraw.Draw(canvas)
    for k, (name, split, a, b) in enumerate(tiles):
        r, c = divmod(k, cols)
        x, y = c * tw * 2, r * (th + pad)
        canvas.paste(Image.fromarray(a), (x, y + pad))
        canvas.paste(Image.fromarray(b), (x + tw, y + pad))
        d.text((x + 2, y + 4), f"A {name} [{split}]", fill="black")
        d.text((x + tw + 2, y + 4), "B", fill="black")
    path = os.path.join(OUT, "qc", "overview.png")
    canvas.save(path)
    return path, canvas.size


def main():
    st = orig_split_stats()
    print(st)
    import csv
    with open(os.path.join(OUT, "dataset", "pairs.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    path, size = overview(rows)
    print("saved", path, size)

    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write(f"""# 配对质检报告 — paired_virtual_staining

## 1. 数据实况
- 目录：`{ROOT}`，`train/`、`val/` 各含 `A/`（黑白输入）与 `B/`（染色目标）
- 全部为 JPEG，统一 **1150×900**，RGB 24bit，无 EXIF
- 有效配对：**726 对**；182 个样本组，每组 4 个视野（`<组号>_<a>_<b>`，a,b∈{{1,2}}）
- 命名对应关系：`B/transformed_<name>.jpg` ↔ `A/<name>.jpg`

## 2. 发现的严重问题：现有 train/val 划分把配对拆散了
原始划分中，A 与 B 被**各自独立随机打乱**后再切分，导致：

| 项目 | train | val |
|---|---|---|
| A 文件数 | {st['files']['train'][0]} | {st['files']['val'][0]} |
| B 文件数 | {st['files']['train'][1]} | {st['files']['val'][1]} |
| 同 split 内真正配对 | {st['within_split_pairs']['train']} | {st['within_split_pairs']['val']} |

- **{st['straddling_pairs']} 对**图像的黑白图与染色图被分到了不同 split（占 {st['straddling_pairs']/726*100:.1f}%）
- 若按文件名排序后直接 `zip` 加载，train 里有 **{st['naive_zip_mismatch']['train']} 张**、val 里有 **{st['naive_zip_mismatch']['val']} 张** 会对错图
- 更糟：同一组的 4 张图跨 train/val 出现（{st['shared_groups']} 组重叠），存在样本级泄漏

> 结论：**用当前目录结构直接训练，模型学到的是随机配对的噪声**。必须先按文件名重建配对再重新切分。

## 3. A/B 是否同视野、是否需配准
- 相位相关估计位移：中位数 **(0, 0) px**，90 分位 ≤(2,3) px（在 384 宽下，约折算原图 6-9 px）
- 高分结构相关（NCC）：0.64（中位数）
- 结论：**同视野、已对齐**，无需配准；后续裁剪 patch 时只需保持 A/B 相对位置一致

## 4. 图像特性（影响训练策略）
| | A（输入） | B（目标） |
|---|---|---|
| 亮度均值 | ~227 | ~217 |
| 亮度标准差 | ~7 | ~19 |
| 1% 分位亮度 | ~194 | ~133 |
| 饱和度（R-G-B 极差） | ~2.2（近似灰度） | ~13.4（粉/蓝染色） |

- A 极亮、对比度极低（背景满值、细胞仅比背景暗一点点），且带明显 JPEG 块效应
- 这意味着输入信噪比很低，模型必须依赖细胞轮廓 + 位置信息去"推断"染色外观，属于**高不确定性生成任务**；请预期：结构可信、颜色/纹理是合理的统计推断而非唯一解

## 5. 交付物
- `dataset/pairs.csv`：726 对清单，含 `pair_id, group, name, split, a_rel, b_rel`
- `dataset/orphans.csv`：2 个无法配对的文件（`101_1_1.jpg` 缺 B；`23_2_2.jpg` 缺 A，两者空间不对应，确认是原始数据缺失）
- 新划分（按**组**切分，杜绝泄漏）：train {sum(1 for r in rows if r['split']=='train')} 对 / val {sum(1 for r in rows if r['split']=='val')} 对 / test {sum(1 for r in rows if r['split']=='test')} 对
- `qc/evidence.png`：A 局部对比度增强与 B 的对照 + 边缘叠加
- `qc/overview.png`：随机 12 对总览

## 6. 下一步
1. 确认命名语义与数据来源（是否 4 个视野/同一涂片）
2. 按 `pairs.csv` 训练，不要用原目录顺序
3. 预处理：A 做局部对比度归一化（极弱对比），B 保持原色；patch 256×256
""")
        print("wrote report.md")


if __name__ == "__main__":
    main()
