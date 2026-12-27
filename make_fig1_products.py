"""Figure 1 of MIGRATION.md section 8: training-product comparison.

One row, seven columns, each showing the LAST epoch of that run (i.e. the
converged model), so the reader sees "which training product ended up best"
in a single glance -- something the tall per-run epoch sheets cannot show.

Source: the Chinese-labelled epoch sheets in 交图_中文版\\ (already built).
v1 (runs/pix2pix, 120 ep) is NOT available on this machine -- it only exists on
the original instance -- so the column is omitted rather than faked.

    python make_fig1_products.py
"""
import os

from PIL import Image, ImageDraw, ImageFont

SRC = r"D:\AIGC\virtual_staining\交图_中文版"
OUT = r"D:\AIGC\virtual_staining\交图_中文版\图1_训练产物横向对比.png"

LABEL_W = 124
HEAD_H = 90      # Chinese sheets add a 90 px header
GAP = 5

COLS = [
    ("epoch_sheet_pix2pix_v2_中文.png", "pix2pix v2", "1-150"),
    ("v_diff4_中文.png", "扩散 #4", "10-810"),
    ("v_controlnet_中文.png", "CN 早期", "5-40"),
    ("v_controlnet_edge_中文.png", "CN 边缘", "5-25"),
    ("epoch_sheet_diff_edge_best_中文.png", "扩散最终版", "5-25"),
]

CELL = 360
TITLE_H = 78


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


def last_row(path):
    """Return (A, pred, B) crops of the last epoch block in a Chinese sheet."""
    im = Image.open(path).convert("RGB")
    W, H = im.size
    cw = (W - LABEL_W) // 3
    y = H - GAP - cw
    return (im.crop((LABEL_W, y, LABEL_W + cw, y + cw)),
            im.crop((LABEL_W + cw, y, LABEL_W + 2 * cw, y + cw)),
            im.crop((LABEL_W + 2 * cw, y, LABEL_W + 3 * cw, y + cw)))


def main():
    f_t = font(24, True)
    f_c = font(18, True)
    f_s = font(14)

    tiles = []
    for fn, name, rng in COLS:
        a, p, b = last_row(os.path.join(SRC, fn))
        tiles.append((name, rng, a, p, b))
        print(f"  {name:12s} last epoch cell {a.width}px")

    ncol = len(COLS) + 2   # + A column + truth column
    W = ncol * CELL + (ncol - 1) * 4
    H = TITLE_H + CELL
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)

    d.text((10, 6), "图 1　训练产物横向对比（各模型训练完成时的最后一轮，同一固定验证样本）",
           fill=(0, 0, 0), font=f_t)
    d.line([(0, TITLE_H - 4), (W, TITLE_H - 4)], fill=(180, 180, 180))

    # A column from the baseline sheet (A is the same input for every model)
    a0 = tiles[0][2]
    canvas.paste(a0.resize((CELL, CELL), Image.LANCZOS), (0, TITLE_H))
    d.text((4, TITLE_H + 4), "未渲染输入 A", fill=(0, 0, 0), font=f_c)

    x = CELL + 4
    for name, rng, a, p, b in tiles:
        canvas.paste(p.resize((CELL, CELL), Image.LANCZOS), (x, TITLE_H))
        d.text((x + 4, TITLE_H + 4), name, fill=(0, 0, 0), font=f_c)
        d.text((x + 4, TITLE_H + 26), f"{rng} 轮", fill=(110, 110, 110), font=f_s)
        x += CELL + 4

    b0 = tiles[0][4]
    canvas.paste(b0.resize((CELL, CELL), Image.LANCZOS), (x, TITLE_H))
    d.text((x + 4, TITLE_H + 4), "原图真值 B", fill=(0, 0, 0), font=f_c)

    canvas.save(OUT)
    print(f"saved {OUT}  {canvas.size[0]}x{canvas.size[1]}  "
          f"{os.path.getsize(OUT) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()