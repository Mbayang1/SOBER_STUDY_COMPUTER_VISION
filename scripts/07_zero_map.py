#!/usr/bin/env python3
"""Step 2b: where are the always-zero (frame-minimum) pixels?

Usage:
  py -3.12 scripts\\07_zero_map.py data\\working\\original data\\working\\face_manifest_v2\\face_manifest.csv data\\working\\zero_map_v2

For each face stack, finds pixels that equal the frame minimum in >=99% of the
50 frames. In normal-band stacks that minimum is 0; in high-band stacks it is the
offset value. Then reports whether the set of such pixels is the SAME fixed set
across stacks (a padding strip / dead region) or varies (true coldest pixels).
Writes fixed_zero_map.png (white = fixed pixel). The map contains no faces.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence


def load(path):
    with Image.open(path) as im:
        return np.stack([np.asarray(f, dtype=np.float64) for f in ImageSequence.Iterator(im)])


def ranges(idx):
    idx = sorted(int(i) for i in idx)
    out, start = [], None
    for i, v in enumerate(idx):
        if start is None:
            start = prev = v
        elif v == prev + 1:
            prev = v
        else:
            out.append((start, prev)); start = prev = v
    if start is not None:
        out.append((start, prev))
    return ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in out) or "none"


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    root, man_csv, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to write into non-empty folder: {out}")
    out.mkdir(parents=True, exist_ok=True)

    sets = {"normal": [], "high": []}
    normal_set = None
    for m in csv.DictReader(open(man_csv, newline="")):
        st = load(root / m["rel_path"])
        band = "high" if st.max() > 255 else "normal"
        at_min = (st == st.min(axis=(1, 2), keepdims=True)).mean(axis=0) >= 0.99
        sets[band].append(at_min)

    for band, lst in sets.items():
        if not lst:
            continue
        A = np.stack(lst)                       # (n_stacks, H, W)
        h, w = A.shape[1:]
        sizes = A.reshape(len(A), -1).sum(axis=1)
        inter, union = A.all(axis=0), A.any(axis=0)
        majority = A.mean(axis=0) >= 0.9
        print(f"\n=== {band} band: {len(A)} stacks, image {h}x{w}")
        print(f"  pixels at frame minimum in >=99% of frames, per stack: "
              f"min {sizes.min()}, median {int(np.median(sizes))}, max {sizes.max()}  "
              f"({100 * np.median(sizes) / (h * w):.2f}% of image)")
        print(f"  present in ALL stacks: {int(inter.sum())} px;  in ANY stack: {int(union.sum())} px;  "
              f"in >=90% of stacks: {int(majority.sum())} px")
        rows_any = np.flatnonzero(majority.any(axis=1))
        cols_any = np.flatnonzero(majority.any(axis=0))
        print(f"  rows containing such pixels (>=90% of stacks): {ranges(rows_any)}")
        print(f"  columns containing such pixels:                {ranges(cols_any)}")
        full_rows = np.flatnonzero(majority.all(axis=1))
        full_cols = np.flatnonzero(majority.all(axis=0))
        print(f"  rows that are entirely such pixels: {ranges(full_rows)}")
        print(f"  columns that are entirely such pixels: {ranges(full_cols)}")
        extra = [int((a & ~majority).sum()) for a in A]
        print(f"  per-stack pixels at minimum OUTSIDE the fixed set: median {int(np.median(extra))}, "
              f"max {max(extra)}")
        if band == "normal":
            normal_set = majority
        elif normal_set is not None:
            print(f"  overlap of high-band fixed set with normal-band fixed set: "
                  f"{int((majority & normal_set).sum())} of {int(majority.sum())} px")
        if band == "normal":
            Image.fromarray((majority * 255).astype(np.uint8)).resize((w * 3, h * 3), Image.NEAREST)\
                .save(out / "fixed_zero_map.png")
    print(f"\nWrote {out/'fixed_zero_map.png'} (white = fixed pixel; no faces in this image)")


if __name__ == "__main__":
    main()