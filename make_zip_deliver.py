"""Zip the Chinese deliverable folder (15 png + reading guide) with POSIX names."""
import os
import zipfile

SRC = r"D:\AIGC\virtual_staining\交图_中文版"
DST = r"D:\AIGC\virtual_staining\虚拟染色效果图_交付包.zip"

files = sorted(f for f in os.listdir(SRC) if f.endswith((".png", ".md")))
if os.path.exists(DST):
    os.remove(DST)

with zipfile.ZipFile(DST, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for f in files:
        z.write(os.path.join(SRC, f), f)

with zipfile.ZipFile(DST) as z:
    bad = [i.filename for i in z.infolist() if "\\" in i.filename]
    print(f"{os.path.basename(DST)}  {len(files)} files  "
          f"{os.path.getsize(DST) / 1024 / 1024:.1f} MB  backslashes={len(bad)}")
    for f in files:
        print("   ", f)