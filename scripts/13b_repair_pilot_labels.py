#!/usr/bin/env python3
"""Step 5d: one-time repair of pilot label names in labelme JSON files.

Usage:
  py -3.12 scripts\\13b_repair_pilot_labels.py data\\working\\annotation_v2\\images

Backs up all JSON files to <folder>_json_backup first (refuses if it exists), then:
  nose / nose_tip            -> nose_tip
  mouth / mouth_center       -> mouth_center
  the two eye points         -> eye_left_img (smaller x) and eye_right_img (larger x),
                                whatever they were called, because 'left/right eye'
                                is ambiguous (person's side vs image side)
  a single polygon not named face -> face
Prints, per file, what it found and changed. It never moves or edits coordinates.
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

NOSE = {"nose", "nose_tip"}
MOUTH = {"mouth", "mouth_center"}
EYES = {"left eye", "right eye", "eye_left_img", "eye_right_img", "eye", "eyes"}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    backup = folder.parent / (folder.name + "_json_backup")
    if backup.exists():
        sys.exit(f"Backup folder already exists, refusing to continue: {backup}")
    files = sorted(folder.glob("*.json"))
    backup.mkdir()
    for f in files:
        shutil.copy2(f, backup / f.name)
    print(f"Backed up {len(files)} JSON files to {backup}\n")

    naming = Counter()
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        if "shapes" not in d:
            print(f"{f.name}: unrecognised structure, skipped")
            continue
        shapes = d["shapes"]
        notes = []
        types = Counter(s.get("shape_type", "?") for s in shapes)

        eyes = [s for s in shapes if s["label"].lower() in EYES and s.get("shape_type") == "point"]
        if len(eyes) == 2:
            eyes.sort(key=lambda s: s["points"][0][0])
            left_named = [s["label"] for s in eyes]
            naming["'left eye' on image-left" if eyes[0]["label"].lower() == "left eye"
                   else "'left eye' on image-RIGHT (anatomical naming)"] += 1
            eyes[0]["label"], eyes[1]["label"] = "eye_left_img", "eye_right_img"
            notes.append(f"eyes assigned by position (original names in x order: {left_named})")
        elif eyes:
            notes.append(f"WARNING: {len(eyes)} eye points found, expected 2; not changed")

        for s in shapes:
            if s["label"].lower() in NOSE and s["label"] != "nose_tip":
                s["label"] = "nose_tip"; notes.append("nose -> nose_tip")
            if s["label"].lower() in MOUTH and s["label"] != "mouth_center":
                s["label"] = "mouth_center"; notes.append("mouth -> mouth_center")

        polys = [s for s in shapes if s.get("shape_type") == "polygon"]
        if len(polys) == 1 and polys[0]["label"] != "face":
            notes.append(f"polygon '{polys[0]['label']}' -> face")
            polys[0]["label"] = "face"
        have = sorted(s["label"] for s in shapes)
        missing = [l for l in ("face", "eye_left_img", "eye_right_img", "nose_tip", "mouth_center")
                   if l not in have]
        json.dump(d, open(f, "w", encoding="utf-8"), indent=2)
        print(f"{f.name}: shapes {dict(types)}; " + ("; ".join(notes) or "no changes")
              + (f"; STILL MISSING: {missing}" if missing else "; complete"))

    print("\nHow you named the eyes:", dict(naming) or "n/a")
    print("Next: reopen the images in labelme and draw the face polygon wherever it says STILL MISSING: ['face'...].")


if __name__ == "__main__":
    main()