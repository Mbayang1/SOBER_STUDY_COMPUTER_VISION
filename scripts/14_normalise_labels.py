#!/usr/bin/env python3
"""Step 5h: reusable normaliser for labelme files drawn with the line/polygon tool.

Usage:
  py -3.12 scripts\\14_normalise_labels.py data\\working\\annotation_v2\\images_dev

Safe to run after every labelling session (idempotent). For each JSON:
  - Removes any legacy 'point' shapes so only contours/polygons remain.
  - Converts 'linestrip' (and 'rectangle') shapes to 'polygon'.
  - eyes (any contour)  -> 'eye_left_img' (smaller x centroid) and
                           'eye_right_img' (larger x centroid), as polygons.
  - nose (any contour)  -> 'nose' polygon.
  - mouth (any contour) -> 'mouth' polygon.
  - face (any contour)  -> 'face' polygon; reports the first-last vertex gap.
Only files that change are rewritten; their originals are copied first into
<folder>_json_backup_normalise/<timestamp>/.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

EYE = {"left eye", "right eye", "eye_left_img", "eye_right_img", "eye", "eyes"}
NOSE = {"nose", "nose_tip", "nose_center"}
MOUTH = {"mouth", "mouth_center"}


def centroid(s):
    p = np.array(s["points"], float)
    return p.mean(axis=0)


def to_polygon(s):
    """Ensure shape is a polygon; returns True if modified."""
    changed = False
    stype = s.get("shape_type")
    if stype == "rectangle" and len(s["points"]) == 2:
        (x1, y1), (x2, y2) = s["points"]
        s["points"] = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        s["shape_type"] = "polygon"
        changed = True
    elif stype != "polygon":
        s["shape_type"] = "polygon"
        changed = True
    return changed


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = folder.parent / (folder.name + "_json_backup_normalise") / stamp
    files = sorted(folder.glob("*.json"))
    n_changed = n_warn = n_eye_order = 0

    for f in files:
        original_text = f.read_text(encoding="utf-8")
        d = json.loads(original_text)
        if "shapes" not in d:
            print(f"{f.name}: unrecognised structure, skipped")
            n_warn += 1
            continue

        notes, warns = [], []
        shapes = d["shapes"]

        kept = [s for s in shapes if s.get("shape_type") != "point"]
        n_removed_pts = len(shapes) - len(kept)
        if n_removed_pts:
            shapes = d["shapes"] = kept
            notes.append(f"removed {n_removed_pts} point shape(s)")

        eyes = [s for s in shapes if s["label"].lower() in EYE]
        if len(eyes) == 2:
            ordered = sorted(((centroid(s), s) for s in eyes), key=lambda t: t[0][0])
            for (_, s), lab in zip(ordered, ("eye_left_img", "eye_right_img")):
                old_lab = s["label"]
                poly_changed = to_polygon(s)
                if old_lab != lab or poly_changed:
                    if old_lab in ("eye_left_img", "eye_right_img") and old_lab != lab:
                        n_eye_order += 1
                        warns.append(f"{old_lab} was on the wrong side by position, relabelled {lab}")
                    s["label"] = lab
                    notes.append(f"{lab} -> polygon")
        else:
            warns.append(f"{len(eyes)} eye shapes (need 2)")

        noses = [s for s in shapes if s["label"].lower() in NOSE]
        mouths = [s for s in shapes if s["label"].lower() in MOUTH]

        if len(noses) == 2 and len(mouths) == 0:
            ordered = sorted(((centroid(s), s) for s in noses), key=lambda t: t[0][1])
            noses, mouths = [ordered[0][1]], [ordered[1][1]]
            warns.append("2 nose shapes and 0 mouth shapes: assigned lower shape to mouth by vertical position")

        for sel, target in ((noses, "nose"), (mouths, "mouth")):
            if len(sel) == 1:
                s = sel[0]
                old_lab = s["label"]
                poly_changed = to_polygon(s)
                if old_lab != target or poly_changed:
                    s["label"] = target
                    notes.append(f"{old_lab} -> {target} polygon")
            else:
                warns.append(f"{len(sel)} {target} shapes (need 1)")

        faces = [s for s in shapes if s["label"].lower() == "face"]
        if len(faces) == 1:
            s = faces[0]
            p = np.array(s["points"], float)
            old_lab = s["label"]
            poly_changed = to_polygon(s)
            if old_lab != "face" or poly_changed:
                s["label"] = "face"
                gap = float(np.linalg.norm(p[0] - p[-1])) if len(p) >= 2 else 0.0
                notes.append(f"face closed ({len(p)} vertices, first-last gap {gap:.0f}px)")
        else:
            warns.append(f"{len(faces)} face shapes (need 1)")

        if notes:
            backup.mkdir(parents=True, exist_ok=True)
            (backup / f.name).write_text(original_text, encoding="utf-8")
            f.write_text(json.dumps(d, indent=2), encoding="utf-8")
            n_changed += 1

        status = ("changed: " + "; ".join(notes)) if notes else "unchanged"
        if warns:
            n_warn += 1
            status += "   WARNING: " + "; ".join(warns)
        print(f"{f.name}: {status}")

    print(
        f"\n{len(files)} files, {n_changed} changed, {n_warn} with warnings, "
        f"{n_eye_order} eye labels corrected by position"
    )
    if n_changed:
        print(f"Originals of changed files saved in {backup}")


if __name__ == "__main__":
    main()
