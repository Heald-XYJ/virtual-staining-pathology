"""Turn a training run into a readable log: metrics.csv + curves.png + training_log.md.

Works while the run is still going (re-run any time to refresh).

    python make_log.py --run /root/autodl-tmp/runs/pix2pix_v2
"""
import argparse
import csv
import os
import re

from PIL import Image, ImageDraw

# matches both the old "val_l1=... best=..." and new "val_l1=... val_psnr=... best=..." lines
EPOCH_RE = re.compile(
    r"\[(\d{2}:\d{2}:\d{2})\]\s+epoch\s+(\d+)/(\d+)\s+"
    r"val_l1=([0-9.]+)(?:\s+val_psnr=([0-9.]+))?\s+best=([0-9.]+)\s+\((\d+)s\)"
)

FIELDS = ["epoch", "time", "val_l1", "val_psnr", "best_l1", "epoch_sec", "total"]

W, H = 1100, 300
PAD_L, PAD_R, PAD_T, PAD_B = 70, 30, 40, 40


def parse_log(path):
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = EPOCH_RE.search(line)
            if not m:
                continue
            ts, ep, total, l1, psnr, best, sec = m.groups()
            rows.append({
                "epoch": int(ep), "total": int(total), "time": ts,
                "val_l1": float(l1), "val_psnr": float(psnr) if psnr else "",
                "best_l1": float(best), "epoch_sec": int(sec),
            })
    dedup = {}
    for r in rows:
        dedup[r["epoch"]] = r
    return [dedup[k] for k in sorted(dedup)]


def read_csv(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ps = r.get("val_psnr", "")
            rows.append({
                "epoch": int(r["epoch"]),
                "total": int(r.get("total") or 0),
                "time": r.get("time", ""),
                "val_l1": float(r["val_l1"]),
                "val_psnr": float(ps) if ps not in ("", None) else "",
                "best_l1": float(r.get("best_l1") or r["val_l1"]),
                "epoch_sec": int(float(r.get("epoch_sec") or 0)),
            })
    return rows


def plot(series, path, title, color, higher_better=True):
    vals = [(x, y) for x, y in series if y not in ("", None)]
    if not vals:
        return
    xs = [v[0] for v in vals]
    ys = [v[1] for v in vals]
    lo, hi = min(ys), max(ys)
    if hi - lo < 1e-9:
        hi = lo + 1e-6

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    x0, x1 = PAD_L, W - PAD_R
    y0, y1 = PAD_T, H - PAD_B

    d.rectangle([x0, y0, x1, y1], outline=(200, 200, 200))
    for i in range(1, 5):
        gy = y0 + (y1 - y0) * i / 5
        d.line([x0, gy, x1, gy], fill=(235, 235, 235))
        d.text((6, gy - 6), f"{hi - (hi - lo) * i / 5:.3f}", fill=(120, 120, 120))
    d.text((6, y0 - 12), f"{hi:.3f}", fill=(120, 120, 120))
    d.text((6, y1 - 4), f"{lo:.3f}", fill=(120, 120, 120))

    xmin, xmax = min(xs), max(xs)
    span_x = max(xmax - xmin, 1)
    px = lambda x: x0 + (x - xmin) / span_x * (x1 - x0)
    py = lambda y: y1 - (y - lo) / (hi - lo) * (y1 - y0)

    pts = [(px(x), py(y)) for x, y in vals]
    if len(pts) > 1:
        d.line(pts, fill=color, width=2)

    bx, by = (max(vals, key=lambda t: t[1]) if higher_better
              else min(vals, key=lambda t: t[1]))
    cx, cy = px(bx), py(by)
    d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(220, 40, 40))
    tx = min(max(cx + 7, x0 + 4), x1 - 100)
    ty = cy - 12 if cy - 12 > y0 + 4 else cy + 6
    d.text((tx, ty), f"best ep{bx}: {by:.4f}", fill=(180, 30, 30))

    d.text((x0, 12), title, fill=(30, 30, 30))
    d.text((x1 - 90, H - 22), f"epoch {xmin}-{xmax}", fill=(120, 120, 120))
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory containing log.txt")
    args = ap.parse_args()

    log_path = os.path.join(args.run, "log.txt")
    csv_path = os.path.join(args.run, "metrics.csv")

    if os.path.exists(log_path):
        rows = parse_log(log_path)          # log.txt is the complete record
    else:
        rows = []
    if not rows and os.path.exists(csv_path):
        rows = read_csv(csv_path)
    if not rows:
        raise SystemExit(f"no epoch lines in {args.run}")

    if not rows[0]["total"]:
        parsed = parse_log(log_path) if os.path.exists(log_path) else []
        total = parsed[0]["total"] if parsed else 0
        for r in rows:
            r["total"] = total

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})

    psnr_rows = [r for r in rows if r["val_psnr"] != ""]
    plot([(r["epoch"], r["val_l1"]) for r in rows],
         os.path.join(args.run, "curve_l1.png"),
         "val L1 (lower is better)", (30, 90, 200), higher_better=False)
    if psnr_rows:
        plot([(r["epoch"], r["val_psnr"]) for r in psnr_rows],
             os.path.join(args.run, "curve_psnr.png"),
             "val PSNR (higher is better)", (20, 150, 90), higher_better=True)

    best = min(rows, key=lambda r: r["val_l1"])
    last = rows[-1]
    total = last["total"]
    done = bool(total) and last["epoch"] >= total
    avg_sec = sum(r["epoch_sec"] for r in rows) / max(len(rows), 1)
    progress = (f"- 已跑 **{last['epoch']}/{total}** 轮" if total
                else f"- 已跑 **{last['epoch']}** 轮")
    progress += "（已完成）" if done else "（进行中）"

    lines = [
        f"# 训练日志 · {os.path.basename(args.run.rstrip(os.sep))}",
        "",
        f"- 目录：`{args.run}`",
        progress,
        f"- 平均 **{avg_sec:.1f} 秒/轮**，累计约 {sum(r['epoch_sec'] for r in rows) / 60:.1f} 分钟",
        "",
        "## 最佳结果",
        "",
        f"- 第 **{best['epoch']}** 轮：val_l1 = **{best['val_l1']:.4f}**"
        + (f"，val_psnr = **{best['val_psnr']:.2f}**" if best["val_psnr"] != "" else ""),
        f"- 最后一轮（ep{last['epoch']}）：val_l1 = {last['val_l1']:.4f}"
        + (f"，val_psnr = {last['val_psnr']:.2f}" if last["val_psnr"] != "" else ""),
        "",
    ]
    if psnr_rows:
        bp = max(psnr_rows, key=lambda r: r["val_psnr"])
        lines += [f"- 最高 PSNR：第 {bp['epoch']} 轮 = **{bp['val_psnr']:.2f}**", ""]

    lines += ["## 趋势图", "", "![val L1](curve_l1.png)", ""]
    if psnr_rows:
        lines += ["![val PSNR](curve_psnr.png)", ""]

    lines += ["## 分段记录", "",
              "| epoch | 时间 | val_l1 | val_psnr | 耗时(s) |",
              "|---|---|---|---|---|"]
    step = max(1, len(rows) // 12)
    picked = rows[::step]
    if rows[-1] not in picked:
        picked.append(rows[-1])
    for r in picked:
        lines.append(f"| {r['epoch']} | {r['time']} | {r['val_l1']:.4f} | "
                     f"{r['val_psnr'] if r['val_psnr'] != '' else '-'} | {r['epoch_sec']} |")
    lines += ["", f"完整数据见 `metrics.csv`（{len(rows)} 行）。", ""]

    with open(os.path.join(args.run, "training_log.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"epochs={len(rows)}  best=ep{best['epoch']} l1={best['val_l1']:.4f}  "
          f"avg={avg_sec:.1f}s/epoch  ->  {args.run}")
    print("wrote metrics.csv, curve_l1.png"
          + (", curve_psnr.png" if psnr_rows else "") + ", training_log.md")


if __name__ == "__main__":
    main()
