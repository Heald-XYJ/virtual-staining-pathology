"""Render the project report (Markdown) to a print-ready HTML, then Chrome -> PDF.

    python build_pdf.py
Writes 项目报告.pdf next to the markdown file.
"""
import os
import re
import subprocess
import sys

import markdown

BASE = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(BASE, "项目报告.md")
HTML = os.path.join(BASE, "_report.html")
PDF_TMP = os.path.join(BASE, "_report.pdf")
PDF = os.path.join(BASE, "项目报告.pdf")

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body {
  font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
  font-size: 10.2pt; line-height: 1.72; color: #1a1a1a; margin: 0;
}
h1 { font-size: 19pt; margin: 0 0 10pt; padding-bottom: 6pt;
     border-bottom: 2.5pt solid #2b6cb0; color: #1a365d; page-break-before: always; }
h1:first-of-type { page-break-before: avoid; }
h2 { font-size: 14pt; margin: 16pt 0 8pt; padding-left: 7pt;
     border-left: 4pt solid #2b6cb0; color: #1a365d; page-break-after: avoid; }
h3 { font-size: 11.8pt; margin: 12pt 0 6pt; color: #2c5282; page-break-after: avoid; }
p { margin: 5pt 0; text-align: justify; }
ul, ol { margin: 5pt 0 5pt 0; padding-left: 20pt; }
li { margin: 2.5pt 0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt;
       background: #f1f5f9; padding: 1pt 3pt; border-radius: 2pt; color: #b83280; }
pre { background: #f7fafc; border: 0.6pt solid #e2e8f0; border-left: 3pt solid #2b6cb0;
      padding: 7pt 9pt; overflow: visible; white-space: pre-wrap; word-break: break-all;
      page-break-inside: avoid; }
pre code { background: none; color: #1a202c; font-size: 8.6pt; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9.2pt;
        page-break-inside: avoid; }
th, td { border: 0.6pt solid #cbd5e0; padding: 3.5pt 6pt; text-align: left; vertical-align: top; }
th { background: #ebf4ff; font-weight: 600; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; background: #fffaf0;
             border-left: 3pt solid #dd9b26; color: #4a4a4a; }
img { max-width: 100%; max-height: 232mm; object-fit: contain;
      display: block; margin: 8pt auto; page-break-inside: avoid;
      break-inside: avoid; border: 0.6pt solid #e2e8f0; }
strong { color: #1a365d; }
hr { border: none; border-top: 0.6pt solid #cbd5e0; margin: 14pt 0; }
"""


def main():
    with open(MD, encoding="utf-8") as f:
        text = f.read()
    body = markdown.markdown(
        text, extensions=["tables", "fenced_code", "sane_lists", "attr_list"])
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>黑白细胞图虚拟染色项目报告</title>
<style>{CSS}</style></head>
<body>{body}</body></html>"""
    with open(HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print("html:", HTML, os.path.getsize(HTML), "bytes")

    if os.path.exists(PDF_TMP):
        os.remove(PDF_TMP)
    url = "file:///" + HTML.replace("\\", "/").lstrip("/")
    url = re.sub(r"([^\x00-\x7f])", lambda m: "%%%02X" % ord(m.group(1)), url)
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
           "--no-pdf-header-footer", "--virtual-time-budget=8000",
           f"--print-to-pdf={PDF_TMP}", url]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if not os.path.exists(PDF_TMP):
        print("STDOUT:", r.stdout[-2000:])
        print("STDERR:", r.stderr[-2000:])
        sys.exit("chrome did not produce a pdf")
    os.replace(PDF_TMP, PDF)
    print("pdf:", PDF, os.path.getsize(PDF), "bytes")


if __name__ == "__main__":
    main()
