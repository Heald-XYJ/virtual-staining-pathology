"""Rebuild the run comparison as a grid: columns = run, rows = training progress.

Reads the 13 per-run epoch sheets already on disk (from make_epoch_sheet.py) and
slices the PREDICTION column only, at 5 evenly spaced progress points per run.

Layout:
    rows    0% 25% 50% 75% 100% of that run's epoch list
    columns one per run, ordered baseline -> diffusion #1..#4 -> controlnet -> final

Why only the prediction column: three columns per cell would make the sheet
~6000 px wide and unreadable; A/B are constant within a run, so they are shown
once in the left margin instead.

    python make_progress_grid.py
"""
import os

from PIL import Image, ImageDraw, ImageFont

SRC = r"D:\下载\all_sheets"
OUT = r"D:\AIGC\virtual_staining\results\progress_grid.png"

LABEL_W = 124   # left strip inside every source sheet
HEAD_H = 30     # top title strip inside every source sheet
GAP = 5         # vertical gap between epoch blocks inside every source sheet

# (file, short name, epoch range for the subtitle)
RUNS = [
    ("epoch_sheet_pix2pix_v2.png",        "pix2pix v2",  "1-150"),
    ("v_diff.png",                        "diff #1",     "10-200"),
    ("v_diff2.png",                       "diff #2",     "10-80"),
    ("v_diff3.png",                       "diff #3",     "10-810"),
    ("v_diff4.png",                       "diff #4",     "10-810"),
    ("v_controlnet.png",                  "CN early",    "5-40"),
    ("v_controlnet_edge.png",             "CN edge",     "5-25"),
    ("v_controlnet_es.png",               "CN es",       "5-25"),
    ("v_edge_cfg.png",                    "CFG",         "5-25"),
    ("v_edge_hue.png",                    "hue v1",      "5-25"),
    ("v_edge_hue2.png",                   "hue v2",      "5-25"),
    ("epoch_sheet_diff_edge_best.png",    "BEST",        "5-25"),
    ("epoch_sheet_diff_edge75.png",       "edge75",      "5-75"),
]

CELL = 210
ROW_H = 34
TITLE_H = 52


def font(sz):
    for p in (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, sz)
            except OSError:
                pass
    return ImageFont.load_default()


def sheet_geometry(path):
    with Image.open(path) as im:
        w, h = im.size
    cw = (w - LABEL_W) // 3
    n = (h - HEAD_H) // (cw + GAP)
    return cw, n


def main():
    f_sm = font(15)
    f_hd = font(15)

    geo = {}
    for fn, short, rng in RUNS:
        p = os.path.join(SRC, fn)
        if not os.path.exists(p):
            raise SystemExit("missing " + p)
        geo[fn] = sheet_geometry(p)

    ncol = len(RUNS)
    nrow = 5
    w = LABEL_W + ncol * (CELL + 6)
    h = TITLE_H + nrow * (CELL + ROW_H + 6)
    canvas = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(canvas)

    for j, (fn, short, rng) in enumerate(RUNS):
        x = LABEL_W + j * (CELL + 6)
        d.rectangle([x, 0, x + CELL - 1, TITLE_H - 4], fill=(233, 237, 243))
        d.text((x + 4, 3), short, fill=(0, 0, 0), font=f_hd)
        d.text((x + 4, 21), rng, fill=(90, 90, 90), font=f_sm)

    for i in range(nrow):
        y = TITLE_H + i * (CELL + ROW_H + 6)
        pct = f"{int(round(i * 100 / (nrow - 1)))}%"
        d.text((8, y + CELL // 2), pct, fill=(0, 0, 0), font=f_hd)
        d.line([(0, y + CELL + 3), (w, y + CELL + 3)], fill=(210, 210, 210))

        for j, (fn, short, rng) in enumerate(RUNS):
            cw, n = geo[fn]
            idx = min(n - 1, int(round(i * (n - 1) / (nrow - 1))))
            x0 = LABEL_W + j * (CELL + 6)
            with Image.open(os.path.join(SRC, fn)) as im:
                box = (LABEL_W + cw, HEAD_H + idx * (cw + GAP),
                       LABEL_W + 2 * cw, HEAD_H + idx * (cw + GAP) + cw)
                tile = im.convert("RGB").crop(box).resize((CELL, CELL), Image.LANCZOS)
            canvas.paste(tile, (x0, y))

    canvas.save(OUT)
    print(f"saved {OUT}  {canvas.size[0]}x{canvas.size[1]}  "
          f"{os.path.getsize(OUT) / 1024 / 1024:.1f} MB")
    print("column order:", [s for _, s, _ in RUNS])


if __name__ == "__main__":
    main()