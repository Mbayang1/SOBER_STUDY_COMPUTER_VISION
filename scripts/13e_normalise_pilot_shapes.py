#!/usr/bin/env python3
"""Step 5g: normalise pilot shapes drawn with the line tool.

Usage:
  py -3.12 scripts\\13e_normalise_pilot_shapes.py data\\working\\annotation_v2\\images

Backs up JSON files to <folder>_json_backup3 first (refuses if it exists), then:
  face (linestrip)            -> polygon (closed implicitly); reports the gap between
                                 its first and last vertex
  nose_tip / nose_center      -> single point 'nose_center' at the vertex mean
  mouth_center (linestrip)    -> single point 'mouth_center' at the vertex mean
Eyes and shapes that are already correct are left alone. Nothing else is edited.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    backup = folder.parent / (folder.name + "_json_backup3")
    if backup.exists():
        sys.exit(f"Backup folder already exists, refusing to continue: {backup}")
    files = sorted(folder.glob("*.json"))
    backup.mkdir()
    for f in files:
        shutil.copy2(f, backup / f.name)
    print(f"Backed up {len(files)} JSON files to {backup}\n")

    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        if "shapes" not in d:
            print(f"{f.name}: unrecognised structure, skipped")
            continue
        notes = []
        for s in d["shapes"]:
            p = np.array(s["points"], float)
            if s["label"] == "face" and s.get("shape_type") != "polygon":
                gap = float(np.linalg.norm(p[0] - p[-1]))
                s["shape_type"] = "polygon"
                notes.append(f"face {len(p)} vertices closed (first-last gap {gap:.0f}px)")
            elif s["label"] in ("nose_tip", "nose_center", "mouth_center") and s.get("shape_type") != "point":
                c = p.mean(axis=0)
                new = "nose_center" if s["label"].startswith("nose") else "mouth_center"
                notes.append(f"{s['label']} {s.get('shape_type')} -> point {new} at ({c[0]:.0f}, {c[1]:.0f})")
                s["label"], s["shape_type"], s["points"] = new, "point", [[float(c[0]), float(c[1])]]
            elif s["label"] == "nose_tip":
                s["label"] = "nose_center"
                notes.append("nose_tip -> nose_center (already a point)")
        json.dump(d, open(f, "w", encoding="utf-8"), indent=2)
        print(f"{f.name}: " + ("; ".join(notes) if notes else "no changes"))
    print("\nDone. Next: rename nose_tip to nose_center in labels.txt and the checker, then run the checker.")


if __name__ == "__main__":
    main()