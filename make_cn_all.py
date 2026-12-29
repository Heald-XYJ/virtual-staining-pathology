"""Build Chinese-labelled copies of every figure produced tonight.

Output folder: D:\\AIGC\\virtual_staining\\交图_中文版\\

Three families handled:
  1. per-run epoch sheets (13 files)  -> Chinese column titles + Chinese run caption
  2. chain_grid.png                    -> Chinese 7-column headers + metrics
  3. progress_grid.png                 -> Chinese column headers

The row labels inside family 1 keep the numeric epoch from the source sheet
(they were rendered by the server-side script and the numbers are what matters).
all_runs_merged.png is intentionally skipped: it is the same 13 sheets stitched
together, so its Chinese version would be 100% redundant with family 1.
"""
import os

from PIL import Image, ImageDraw, ImageFont

SRC = r"D:\下载\all_sheets"
RES = r"D:\AIGC\virtual_staining\results"
OUT_DIR = r"D:\AIGC\virtual_staining\交图_中文版"

RUNS = [
    ("epoch_sheet_pix2pix_v2.png", "pix2pix v2（GAN 基线）训练轮次对比",
     "基线模型，epoch 1-150；三栏依次为未渲染输入、渲染输出、原图真值"),
    ("v_diff.png", "扩散模型 #1（runs/diff）训练轮次对比",
     "自研 UNet 扩散，384 裁剪、线性 β、cell_bias=4；训练失败"),
    ("v_diff2.png", "扩散模型 #2（runs/diff2）训练轮次对比",
     "自研 UNet 扩散，384 裁剪、线性 β、cell_bias=1；训练失败"),
    ("v_diff3.png", "扩散模型 #3（runs/diff3）训练轮次对比",
     "自研 UNet 扩散，256 裁剪、余弦 β、800 轮；部分改善"),
    ("v_diff4.png", "扩散模型 #4（runs/diff4）训练轮次对比",
     "自研 UNet 扩散，256 裁剪、余弦 β + CFG、800 轮；指标最好但伪影严重"),
    ("v_controlnet.png", "ControlNet 早期版训练轮次对比",
     "SD1.5 + ControlNet；三栏依次为未渲染输入、渲染输出、原图真值"),
    ("v_controlnet_edge.png", "ControlNet（边缘条件）训练轮次对比",
     "SD1.5 + ControlNet，边缘条件注入"),
    ("v_controlnet_es.png", "ControlNet（controlnet_es）训练轮次对比",
     "SD1.5 + ControlNet，早期条件实验"),
    ("v_edge_cfg.png", "ControlNet + CFG 引导训练轮次对比",
     "SD1.5 + ControlNet，分类器无关引导"),
    ("v_edge_hue.png", "ControlNet + 色相损失 v1 训练轮次对比",
     "SD1.5 + ControlNet，加入 Lab 色相损失"),
    ("v_edge_hue2.png", "ControlNet + 色相损失 v2 训练轮次对比",
     "SD1.5 + ControlNet，色相损失第二版"),
    ("epoch_sheet_diff_edge_best.png", "扩散模型最终版（edge_best）训练轮次对比",
     "SD1.5 + ControlNet，最终采用的扩散模型，epoch 5-25"),
    ("epoch_sheet_diff_edge75.png", "扩散模型长训练（edge75）训练轮次对比",
     "SD1.5 + ControlNet，epoch 5-75，用于对照 25 轮之后的过拟合"),
]

CHAIN_COLS = [
    ("未渲染输入", ""),
    ("pix2pix v2 基线", "PSNR 26.48 | dice 0.784 | 核召回 102.8%"),
    ("纯扩散", "dice 0.847 | dE 14.61 | 色相塌缩"),
    ("SDEdit 精修", "PSNR 28.27 | dice 0.799 | 核召回 74.6%"),
    ("核修正 safe（推荐）", "PSNR 27.63 | dE 13.12 | 核召回 102.8%"),
    ("核修正 vivid", "PSNR 28.27 | 核召回 74.6%"),
    ("原图真值", ""),
]

PROG_COLS = [
    "pix2pix v2", "扩散 #1", "扩散 #2", "扩散 #3", "扩散 #4",
    "CN 早期", "CN 边缘", "CN es", "CFG", "色相 v1", "色相 v2", "最终版", "长训练",
]


def font(sz, bold=False):
    cands = ([r"C:\Windows\Fonts\msyhbd.ttc"] if bold else []) + [
        r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]
    for p in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz)
            except OSError:
                pass
    return ImageFont.load_default()


def epoch_sheet(fn, title, sub, f_t, f_s):
    src = os.path.join(SRC, fn)
    im = Image.open(src).convert("RGB")
    W, H = im.size
    cw = (W - 124) // 3
    HEAD = 90
    canvas = Image.new("RGB", (W, H - 30 + HEAD), "white")
    d = ImageDraw.Draw(canvas)
    d.text((10, 6), title, fill=(0, 0, 0), font=f_t)
    d.text((10, 40), sub, fill=(85, 85, 85), font=f_s)
    for j, t in enumerate(["未渲染输入 (A)", "渲染输出 (预测)", "原图真值 (B)"]):
        d.text((124 + j * cw + 6, HEAD - 24), t, fill=(20, 20, 20), font=f_s)
    d.line([(0, HEAD - 3), (W, HEAD - 3)], fill=(190, 190, 190))
    canvas.paste(im.crop((0, 30, W, H)), (0, HEAD))
    dst = os.path.join(OUT_DIR, os.path.splitext(fn)[0] + "_中文.png")
    canvas.save(dst)
    return dst, canvas.size


def chain_grid(f_t, f_s, f_m):
    src = os.path.join(RES, "chain_grid.png")
    im = Image.open(src).convert("RGB")
    W, H = im.size
    cw = (W - 6 * 4) // 7
    HEAD = 96
    canvas = Image.new("RGB", (W, H - 50 + HEAD), "white")
    d = ImageDraw.Draw(canvas)
    d.text((10, 6), "后处理链路对比（同一批 512 裁剪，按真值染色比例分层取 6 行）",
           fill=(0, 0, 0), font=f_t)
    for j, (name, metric) in enumerate(CHAIN_COLS):
        x = j * (cw + 4)
        d.text((x + 6, 46), name, fill=(0, 0, 0), font=f_m)
        if metric:
            bad = ("塌缩" in metric) or ("74.6" in metric)
            d.text((x + 6, 70), metric, fill=(150, 20, 20) if bad else (20, 90, 30), font=f_s)
    d.line([(0, HEAD - 3), (W, HEAD - 3)], fill=(190, 190, 190))
    canvas.paste(im.crop((0, 50, W, H)), (0, HEAD))
    dst = os.path.join(OUT_DIR, "后处理链路对比图.png")
    canvas.save(dst)
    return dst, canvas.size


def progress_grid(f_t, f_s, f_m):
    src = os.path.join(RES, "progress_grid.png")
    im = Image.open(src).convert("RGB")
    W, H = im.size
    HEAD = 96
    canvas = Image.new("RGB", (W, H - 52 + HEAD), "white")
    d = ImageDraw.Draw(canvas)
    d.text((10, 6), "各版本训练进度对比（列=模型版本，行=该版本训练进度的 0%→100%）",
           fill=(0, 0, 0), font=f_t)
    for j, name in enumerate(PROG_COLS):
        x = 124 + j * (210 + 6)
        d.text((x + 4, 50), name, fill=(0, 0, 0), font=f_m)
    d.line([(0, HEAD - 3), (W, HEAD - 3)], fill=(190, 190, 190))
    canvas.paste(im.crop((0, 52, W, H)), (0, HEAD))
    dst = os.path.join(OUT_DIR, "各版本训练进度对比图.png")
    canvas.save(dst)
    return dst, canvas.size


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    f_t, f_s, f_m = font(26, True), font(17), font(19)
    out = []

    for fn, title, sub in RUNS:
        out.append(epoch_sheet(fn, title, sub, f_t, f_s))
    out.append(chain_grid(f_t, f_s, f_m))
    out.append(progress_grid(f_t, f_s, f_m))

    for path, size in out:
        print(f"  {os.path.basename(path):48s} {size[0]}x{size[1]}")
    print(f"\n{len(out)} files -> {OUT_DIR}")


if __name__ == "__main__":
    main()