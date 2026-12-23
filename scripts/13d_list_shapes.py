#!/usr/bin/env python3
"""Step 5f: list every shape in every labelme JSON (diagnostic, changes nothing).

Usage:
  py -3.12 scripts\\13d_list_shapes.py data\\working\\annotation_v2\\images

For each file prints: label, shape type, number of vertices and bounding-box
size (width x height in annotation pixels, images are x4 the original size).
Then prints a summary of (label, shape type) combinations across all files.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    combos = Counter()
    for f in sorted(folder.glob("*.json")):
        d = json.load(open(f, encoding="utf-8"))
        shapes = d.get("shapes")
        if shapes is None:
            print(f"{f.name}: unrecognised structure, keys {sorted(d)[:10]}")
            continue
        print(f"{f.name}:")
        for s in shapes:
            p = np.array(s["points"], float)
            w, h = (p[:, 0].max() - p[:, 0].min(), p[:, 1].max() - p[:, 1].min())
            t = s.get("shape_type", "?")
            combos[(s["label"], t)] += 1
            print(f"    {s['label']:14s} {t:10s} {len(p):3d} vertices   box {w:5.0f} x {h:5.0f}")
    print("\nSummary of (label, shape type) across all files:")
    for (lab, t), n in sorted(combos.items()):
        print(f"  {lab:14s} {t:10s} {n}")


if __name__ == "__main__":
    main()