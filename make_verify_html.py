"""Build a single scrollable HTML page with every pair side by side, for human review."""
import csv
import html
import os

BASE = r"C:\Users\zyx\Documents\deepseek-harness\default-workspace\virtual_staining"
ROOT = r"D:\AIGC\paired_virtual_staining"
OUT = os.path.join(BASE, "verify_pairs.html")

HEAD = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>726 对配对核验</title>
<style>
 body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:16px;background:#fafafa;color:#222}
 h1{font-size:20px;margin:0 0 6px}
 .tip{background:#fff8e1;border-left:4px solid #f0b400;padding:10px 12px;margin:10px 0;font-size:13px;line-height:1.7}
 .split{font-size:16px;margin:26px 0 8px;padding-bottom:4px;border-bottom:2px solid #ddd}
 .row{display:flex;gap:10px;padding:8px;border-bottom:1px solid #eee;align-items:flex-start}
 .row:hover{background:#f0f6ff}
 .cell{width:300px;flex:0 0 auto}
 .cell img{width:100%;display:block;border:1px solid #ccc;background:#fff}
 .name{font-size:11px;color:#555;word-break:break-all;margin-top:3px}
 .idx{font-size:11px;color:#999;width:52px;flex:0 0 auto;padding-top:4px}
</style></head><body>
<h1>726 对配对核验</h1>
<div class="tip">
<b>怎么看：</b>左边是黑白输入（A，已做对比度增强便于观察），右边是染色目标（B）。
找到左图的细胞核，看右图<b>同一位置</b>是否也有核；找到细胞轮廓，看两边的边界是否贴合。<br>
<b>注意：</b>右侧文件名带 <code>transformed_</code> 前缀，去掉前缀后与左侧同名——这是唯一的配对依据，
<b>不要</b>按文件夹里的排序去对（排序后 A 和 B 的先后顺序是不一致的，这正是原始数据包的 bug）。
</div>
"""

TAIL = "</body></html>"


def main():
    with open(os.path.join(BASE, "dataset", "pairs.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    parts = [HEAD]
    cur = None
    for i, r in enumerate(rows, 1):
        if r["split"] != cur:
            cur = r["split"]
            n = sum(1 for x in rows if x["split"] == cur)
            parts.append(f'<div class="split">split = {cur}（{n} 对）</div>')
        a_rel = r["a_rel"]
        b_rel = r["b_rel"]
        a_url = "file:///" + os.path.join(ROOT, a_rel.replace("/", "\\")).replace("\\", "/")
        b_url = "file:///" + os.path.join(ROOT, b_rel.replace("/", "\\")).replace("\\", "/")
        parts.append(
            f'<div class="row"><div class="idx">#{i}<br>g{r["group"]}</div>'
            f'<div class="cell"><img loading="lazy" src="{html.escape(a_url)}">'
            f'<div class="name">A · {html.escape(a_rel)}</div></div>'
            f'<div class="cell"><img loading="lazy" src="{html.escape(b_url)}">'
            f'<div class="name">B · {html.escape(b_rel)}</div></div></div>'
        )
    parts.append(TAIL)

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"wrote {OUT}  pairs={len(rows)}  {os.path.getsize(OUT)/1024:.0f} KB")


if __name__ == "__main__":
    main()
