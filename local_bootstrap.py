"""Download and unpack wheels into a target dir (sandbox-friendly fallback for pip)."""
import json
import os
import sys
import urllib.request
import zipfile

TARGET = r"C:\Users\zyx\Documents\deepseek-harness\default-workspace\.pylibs"
PY_TAG = "cp315"


def pick_wheel(pkg):
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=60) as r:
        meta = json.load(r)
    ver = meta["info"]["version"]
    files = meta["releases"][ver]
    best = None
    score_best = -1
    for f in files:
        name = f["filename"]
        if not name.endswith(".whl"):
            continue
        parts = name[:-4].split("-")
        if "cp315t" in name:  # free-threaded build, incompatible with this interpreter
            continue
        # crude: prefer cp315-win_amd64, then py3-none-any
        score = 0
        if len(parts) >= 3 and parts[-3] == PY_TAG and parts[-1] == "win_amd64":
            score = 100
        elif "py3-none-any" in name or "py2.py3-none-any" in name:
            score = 50
        elif "none-any" in name:
            score = 40
        else:
            continue
        if score > score_best:
            score_best = score
            best = (name, f["url"])
    if best is None:
        raise RuntimeError(f"no compatible wheel for {pkg} {ver}")
    return best


def install(pkg):
    name, url = pick_wheel(pkg)
    local = os.path.join(TARGET, "_dl_" + name)
    os.makedirs(TARGET, exist_ok=True)
    print(f"downloading {name}")
    urllib.request.urlretrieve(url, local)
    with zipfile.ZipFile(local) as z:
        z.extractall(TARGET)
    os.remove(local)
    print(f"ok {pkg}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        install(p)
