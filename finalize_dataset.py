"""Build a trustworthy manifest: reconstruct pairs, verify uniqueness, assign leak-free splits."""
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict

import numpy as np

import analyze_pairs as ap

ROOT = ap.ROOT
OUT = ap.OUT
NEW_SPLIT_DIR = os.path.join(OUT, "dataset")


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    a_path, b_path = {}, {}
    for s in ("train", "val"):
        for f in os.listdir(os.path.join(ROOT, s, "A")):
            a_path[f] = os.path.join(ROOT, s, "A", f)
        for f in os.listdir(os.path.join(ROOT, s, "B")):
            stem = f[len("transformed_"):] if f.startswith("transformed_") else f
            b_path[stem] = os.path.join(ROOT, s, "B", f)

    common = sorted(set(a_path) & set(b_path))
    orphan_a = sorted(set(a_path) - set(b_path))
    orphan_b = sorted(set(b_path) - set(a_path))
    print(f"pairs={len(common)}  orphan_A={orphan_a}  orphan_B={orphan_b}")

    rows = []
    for name in common:
        stem = name[:-4]
        grp = stem.split("_")[0]
        rows.append({"name": name, "group": grp, "stem": stem,
                     "a": a_path[name], "b": b_path[name]})

    # duplicate detection
    seen = {}
    dup = []
    for r in rows:
        for side in ("a", "b"):
            h = md5(r[side])
            if h in seen:
                dup.append((r["name"], side, seen[h]))
            else:
                seen[h] = f"{r['name']}:{side}"
    print("duplicate files:", dup if dup else "none")

    # leak-free split by group
    groups = sorted({r["group"] for r in rows}, key=lambda g: int(g))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(groups))
    n = len(groups)
    n_val = int(round(n * 0.10))
    n_test = int(round(n * 0.10))
    split_of = {}
    for rank, i in enumerate(perm):
        g = groups[i]
        split_of[g] = "val" if rank < n_val else ("test" if rank < n_val + n_test else "train")
    for r in rows:
        r["split"] = split_of[r["group"]]

    os.makedirs(NEW_SPLIT_DIR, exist_ok=True)
    mpath = os.path.join(NEW_SPLIT_DIR, "pairs.csv")
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "group", "name", "split", "a_rel", "b_rel"])
        for i, r in enumerate(rows):
            w.writerow([i, r["group"], r["name"], r["split"],
                        os.path.relpath(r["a"], ROOT).replace("\\", "/"),
                        os.path.relpath(r["b"], ROOT).replace("\\", "/")])

    with open(os.path.join(NEW_SPLIT_DIR, "orphans.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["side", "name", "path", "reason"])
        for n in orphan_a:
            w.writerow(["A", n, os.path.relpath(a_path[n], ROOT).replace("\\", "/"), "no B counterpart"])
        for n in orphan_b:
            w.writerow(["B", n, os.path.relpath(b_path[n], ROOT).replace("\\", "/"), "no A counterpart"])

    cnt = Counter(r["split"] for r in rows)
    print("new split:", dict(cnt), " groups:", {s: sum(1 for g in split_of if split_of[g] == s) for s in ("train", "val", "test")})
    print("wrote", mpath)


if __name__ == "__main__":
    main()
