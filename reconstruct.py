"""Reconstruct the true pairing and inspect the group (slide/case) structure."""
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

import analyze_pairs as ap

ROOT = ap.ROOT


def names(split, side):
    d = os.path.join(ROOT, split, side)
    out = []
    for f in os.listdir(d):
        out.append(f[len("transformed_"):] if side == "B" and f.startswith("transformed_") else f)
    return set(out)


def main():
    A, B = set(), set()
    for s in ("train", "val"):
        A |= names(s, "A")
        B |= names(s, "B")
    print(f"A={len(A)} B={len(B)} common={len(A & B)}")
    print("A only:", sorted(A - B))
    print("B only:", sorted(B - A))

    # does the orphan A match the orphan B spatially?
    pa = os.path.join(ROOT, "val", "A", "101_1_1.jpg")
    pb = None
    for s in ("train", "val"):
        cand = os.path.join(ROOT, s, "B", "transformed_23_2_2.jpg")
        if os.path.exists(cand):
            pb = cand
    if pa and pb:
        ga, gb = ap.load_gray(pa), ap.load_gray(pb)
        dy, dx, pk = ap.phase_shift(ga, gb)
        r = ap.ncc(ap.highpass(ga), ap.highpass(gb))
        print(f"orphan test 101_1_1(A) vs 23_2_2(B): shift=({dy},{dx}) ncc={r:.3f}")

    # group structure
    groups = defaultdict(list)
    for n in sorted(A | B):
        stem = n[:-4]
        parts = stem.split("_")
        groups[parts[0]].append(stem)
    sizes = Counter(len(v) for v in groups.values())
    print("num groups:", len(groups), " images per group:", dict(sorted(sizes.items())))
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    print("sample group:", sorted(multi.items(), key=lambda kv: int(kv[0]))[:3])


if __name__ == "__main__":
    main()
