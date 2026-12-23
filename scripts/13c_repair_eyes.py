#!/usr/bin/env python3
"""Step 5e: repair eye annotations in labelme JSON files.

Usage:
  py -3.12 scripts\\13c_repair_eyes.py data\\working\\annotation_v2\\images

Finds shapes labelled 'left eye', 'right eye', 'eye_left_img' or 'eye_right_img'
(of ANY shape type: point, circle, rectangle, polygon, ...), prints each shape's
type, converts each to a single point at its centre (circle: its centre;
others: mean of their points), and labels the one with the smaller x
'eye_left_img' and the other 'eye_right_img' (image left/right).
Files that do not contain exactly two eye shapes are reported and left unchanged.
Backs up the JSON files to <folder>_json_backup2 first (refuses if it exists).
Other shapes (face, nose_tip, mouth_center) are never modified.
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

EYE_NAMES = {"left eye", "right eye", "eye_left_img", "eye_right_img"}


def centre(shape):
    pts = np.array(shape["points"], float)
    if shape.get("shape_type") == "circle":
        return pts[0]  # labelme circle: [centre, point on circumference]
    return pts.mean(axis=0)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    backup = folder.parent / (folder.name + "_json_backup2")
    if backup.exists():
        sys.exit(f"Backup folder already exists, refusing to continue: {backup}")
    files = sorted(folder.glob("*.json"))
    backup.mkdir()
    for f in files:
        shutil.copy2(f, backup / f.name)
    print(f"Backed up {len(files)} JSON files to {backup}\n")

    type_counter, changed = Counter(), 0
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        if "shapes" not in d:
            print(f"{f.name}: unrecognised structure, skipped")
            continue
        eyes = [s for s in d["shapes"] if s["label"].lower() in EYE_NAMES]
        types = [s.get("shape_type", "?") for s in eyes]
        type_counter.update(types)
        if len(eyes) != 2:
            print(f"{f.name}: found {len(eyes)} eye shapes (types {types}); NOT changed - needs manual fix")
            continue
        c = sorted(((centre(s), s) for s in eyes), key=lambda t: t[0][0])
        for (cx_cy, s), new in zip(c, ("eye_left_img", "eye_right_img")):
            s["label"], s["shape_type"] = new, "point"
            s["points"] = [[float(cx_cy[0]), float(cx_cy[1])]]
        json.dump(d, open(f, "w", encoding="utf-8"), indent=2)
        changed += 1
        print(f"{f.name}: eye shapes were {types} -> two points "
              f"(left x={c[0][0][0]:.0f}, right x={c[1][0][0]:.0f})")

    print(f"\nChanged {changed}/{len(files)} files. Eye shape types found: {dict(type_counter)}")


if __name__ == "__main__":
    main()