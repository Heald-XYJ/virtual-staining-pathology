"""Relabel the final-diffusion epoch sheet in Chinese for the group submission.

Input : epoch_sheet_diff_edge_best.png (english labels, 1660x2615)
        5 epoch blocks x (A | prediction | B), each cell 512 px, left strip 124,
        top strip 30, gap 5.
Output: same three columns, Chinese column titles + "第 N 轮" row labels,
        plus a header line naming the model so the picture is self-explanatory.
"""
import os

from PIL import Image, ImageDraw, ImageFont

SRC = r"D:\下载\all_sheets\epoch_sheet_diff_edge_best.png"
OUT = r"D:\AIGC\virtual_staining\results\扩散模型训练轮次对比图.png"

CELL = 512
LABEL_W = 124
HEAD_H = 30
GAP = 5
NEW_LABEL_W = 168
NEW_HEAD_H = 76

ROWS = [5, 10, 15, 20, 25]


def font(sz, bold=False):
    cands = [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc"] if bold \
        else [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]
    for p in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz)
            except OSError:
                pass
    return ImageFont.load_default()


def main():
    im = Image.open(SRC).convert("RGB")
    w, h = im.size
    n = (h - HEAD_H) // (CELL + GAP)
    assert n == len(ROWS), f"expected {len(ROWS)} rows, found {n}"

    W = NEW_LABEL_W + 3 * CELL
    H = NEW_HEAD_H + n * (CELL + 10)
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)

    f_title = font(26, bold=True)
    f_sub = font(17)
    f_row = font(24, bold=True)

    d.text((10, 8), "扩散模型（SD1.5 + ControlNet，边缘条件）训练轮次对比", fill=(0, 0, 0), font=f_title)
    d.text((10, 46), "每行一个训练轮次；三栏依次为未渲染输入、渲染输出、原图真值", fill=(80, 80, 80), font=f_sub)

    cols = ["未渲染输入 (A)", "渲染输出 (预测)", "原图真值 (B)"]
    for j, t in enumerate(cols):
        d.rectangle([NEW_LABEL_W + j * CELL, NEW_HEAD_H - 4, NEW_LABEL_W + (j + 1) * CELL, NEW_HEAD_H - 1],
                    fill=(210, 215, 222))

    for i, ep in enumerate(ROWS):
        y_src = HEAD_H + i * (CELL + GAP)
        y_dst = NEW_HEAD_H + i * (CELL + 10)
        strip = im.crop((LABEL_W, y_src, LABEL_W + 3 * CELL, y_src + CELL))
        canvas.paste(strip, (NEW_LABEL_W, y_dst))
        d.text((14, y_dst + CELL // 2 - 16), f"第 {ep} 轮", fill=(0, 0, 0), font=f_row)
        d.line([(0, y_dst + CELL + 5), (W, y_dst + CELL + 5)], fill=(200, 200, 200))

    canvas.save(OUT)
    print(f"saved {OUT}  {canvas.size[0]}x{canvas.size[1]}  "
          f"{os.path.getsize(OUT) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()