"""Create upload-ready zips with POSIX separators (Linux-friendly)."""
import os
import zipfile

BASE = os.path.dirname(os.path.abspath(__file__))

JOBS = [
    (r"D:\AIGC\paired_virtual_staining", os.path.join(BASE, "dist", "paired_virtual_staining.zip")),
    (os.path.join(BASE, "project"), os.path.join(BASE, "dist", "project.zip")),
]

SKIP_DIRS = {"__pycache__", ".pylibs", ".git"}
SKIP_FILES = {".DS_Store"}


def make(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    n = 0
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for dirpath, dirnames, filenames in os.walk(src):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for f in sorted(filenames):
                if f in SKIP_FILES or f.endswith(".pyc"):
                    continue
                full = os.path.join(dirpath, f)
                rel = os.path.relpath(full, src).replace(os.sep, "/")
                z.write(full, rel)
                n += 1
    with zipfile.ZipFile(dst) as z:
        bad = [i.filename for i in z.infolist() if "\\" in i.filename]
        print(f"{os.path.basename(dst):32s} {n:4d} entries  "
              f"{os.path.getsize(dst)/1024/1024:6.2f} MB  backslashes={len(bad)}")
        print("   ", [i.filename for i in z.infolist()[:3]])


if __name__ == "__main__":
    for src, dst in JOBS:
        make(src, dst)
