"""Merge the per-run epoch sheets into one figure, three columns, ordered by experiment.

Input : the folder of epoch_sheet / v_*.png files produced by make_epoch_sheet.py
Output: one RGB png. Three columns keep the total height under the ~32k px limit
        that most viewers enforce.

    column 1  baseline + the four from-scratch diffusion runs
    column 2  ControlNet early variants
    column 3  ControlNet tuning + final + long-train check
"""
import os

from PIL import Image, ImageDraw, ImageFont

SRC = r"D:\下载\all_sheets"
OUT = r"D:\AIGC\virtual_staining\results\all_runs_merged.png"

COLUMNS = [
    [
        ("epoch_sheet_pix2pix_v2.png", "pix2pix v2 — BASELINE, epoch 1-150"),
        ("v_diff.png", "diffusion #1  linear beta, cell_bias 4 (failed)"),
        ("v_diff2.png", "diffusion #2  linear beta, cell_bias 1 (failed)"),
        ("v_diff3.png", "diffusion #3  cosine beta, 800 ep"),
        ("v_diff4.png", "diffusion #4  cosine beta + CFG, 800 ep"),
    ],
    [
        ("v_controlnet.png", "ControlNet  early run"),
        ("v_controlnet_edge.png", "ControlNet  edge condition"),
        ("v_controlnet_es.png", "ControlNet  controlnet_es"),
    ],
    [
        ("v_edge_cfg.png", "ControlNet  + CFG guidance"),
        ("v_edge_hue.png", "ControlNet  + hue loss v1"),
        ("v_edge_hue2.png", "ControlNet  + hue loss v2"),
        ("epoch_sheet_diff_edge_best.png", "FINAL  edge_best — epoch 5-25"),
        ("epoch_sheet_diff_edge75.png", "LONG TRAIN  edge75 — 5-75 (overfit check)"),
    ],
]

COL_W = 1100
LABEL_H = 40
GAP = 10
COL_GAP = 18


def font(sz):
    for p in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz)
            except OSError:
                pass
    return ImageFont.load_default()


def render_column(items, col_w, f_lbl):
    """Returns (image, height) for one column."""
    placed = []
    for fn, label in items:
        p = os.path.join(SRC, fn)
        if not os.path.exists(p):
            raise SystemExit("missing input: " + p)
        with Image.open(p) as im:
            w, h = im.size
        nh = round(h * col_w / w)
        placed.append((fn, label, nh))
        print(f"  {label:52s} {w}x{h} -> {col_w}x{nh}")

    total = sum(nh + LABEL_H + GAP for _, _, nh in placed)
    canvas = Image.new("RGB", (col_w, total), "white")
    d = ImageDraw.Draw(canvas)
    y = 0
    for fn, label, nh in placed:
        d.rectangle([0, y, col_w, y + LABEL_H - 1], fill=(233, 237, 243))
        d.text((8, y + 7), label, fill=(15, 15, 15), font=f_lbl)
        y += LABEL_H
        im = Image.open(os.path.join(SRC, fn)).convert("RGB").resize((col_w, nh), Image.LANCZOS)
        canvas.paste(im, (0, y))
        y += nh + GAP
        d.line([(0, y - GAP // 2), (col_w, y - GAP // 2)], fill=(175, 175, 175))
    return canvas, total


def main():
    f_lbl = font(20)
    rendered = []
    for i, col in enumerate(COLUMNS):
        print(f"column {i + 1}:")
        img, h = render_column(col, COL_W, f_lbl)
        rendered.append((img, h))

    sheet_h = max(h for _, h in rendered)
    sheet_w = len(rendered) * COL_W + (len(rendered) - 1) * COL_GAP
    canvas = Image.new("RGB", (sheet_w, sheet_h), "white")
    x = 0
    for img, _ in rendered:
        canvas.paste(img, (x, 0))
        x += COL_W + COL_GAP
        if x - COL_GAP < sheet_w:
            ImageDraw.Draw(canvas).line([(x - COL_GAP - 9, 0), (x - COL_GAP - 9, sheet_h)],
                                        fill=(120, 120, 120), width=2)

    canvas.save(OUT)
    print(f"saved {OUT}  {canvas.size[0]}x{canvas.size[1]}  "
          f"{os.path.getsize(OUT) / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()