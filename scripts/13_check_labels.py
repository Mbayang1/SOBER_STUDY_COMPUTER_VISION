#!/usr/bin/env python3
"""Step 5c: sanity-check labelme annotation files (polygon-only schema).

Usage:
  py -3.12 scripts\\13_check_labels.py data\\working\\annotation_v2\\images_dev

Checks each *.json: exactly one polygon each of face, eye_left_img,
eye_right_img, nose, mouth; no point/linestrip or unexpected shapes; coordinates
inside the image; plausible areas; part centroids inside the face polygon;
left eye left of right eye; eyes above nose above mouth. Read-only; never opens
the private key.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PART_LABELS = ["eye_left_img", "eye_right_img", "nose", "mouth"]
ALL_LABELS = ["face"] + PART_LABELS


def polygon_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def inside(poly, pt, w, h):
    m = Image.new("L", (int(w), int(h)), 0)
    ImageDraw.Draw(m).polygon([tuple(p) for p in poly], fill=1)
    x, y = int(round(pt[0])), int(round(pt[1]))
    return 0 <= x < m.width and 0 <= y < m.height and m.getpixel((x, y)) == 1


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = Path(sys.argv[1])
    files = sorted(folder.glob("*.json"))
    print(f"JSON files found in {folder}: {len(files)}")
    n_ok, flag_count, areas = 0, Counter(), []

    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        if "shapes" not in d:
            print(f"  {f.name}: UNRECOGNISED STRUCTURE, top-level keys: {sorted(d)[:12]}")
            continue
        w, h = d.get("imageWidth"), d.get("imageHeight")
        if not w or not h:
            with Image.open(f.with_suffix(".png")) as im:
                w, h = im.size

        problems = []
        shapes = d["shapes"]
        by = {}
        for s in shapes:
            by.setdefault(s["label"], []).append(s)

        for lab in ALL_LABELS:
            polys = [s for s in by.get(lab, []) if s.get("shape_type") == "polygon"]
            others = [s for s in by.get(lab, []) if s.get("shape_type") != "polygon"]
            if len(polys) != 1:
                problems.append(f"{len(polys)} x {lab} polygon (need exactly 1)")
            if others:
                types = [s.get("shape_type", "?") for s in others]
                problems.append(f"{lab} has non-polygon shape(s): {types}")

        extra = sorted(set(by) - set(ALL_LABELS))
        if extra:
            problems.append(f"unexpected labels: {extra}")

        centroids = {}
        face_polys = [s for s in by.get("face", []) if s.get("shape_type") == "polygon"]
        face_poly = None
        face_area = None

        if len(face_polys) == 1:
            face_poly = np.array(face_polys[0]["points"], float)
            if len(face_poly) < 8 or len(face_poly) > 80:
                problems.append(f"face has {len(face_poly)} vertices (expected roughly 15-65)")
            if (
                face_poly[:, 0].min() < -1
                or face_poly[:, 1].min() < -1
                or face_poly[:, 0].max() > w + 1
                or face_poly[:, 1].max() > h + 1
            ):
                problems.append("face vertex outside image")
            face_area = polygon_area(face_poly)
            frac = face_area / (w * h)
            areas.append(frac)
            if not 0.15 <= frac <= 0.85:
                problems.append(f"face area fraction {frac:.2f} looks unusual")

        for lab in PART_LABELS:
            polys = [s for s in by.get(lab, []) if s.get("shape_type") == "polygon"]
            if len(polys) == 1:
                pts = np.array(polys[0]["points"], float)
                if len(pts) < 3:
                    problems.append(f"{lab} has < 3 vertices ({len(pts)})")
                    continue
                if (
                    pts[:, 0].min() < -1
                    or pts[:, 1].min() < -1
                    or pts[:, 0].max() > w + 1
                    or pts[:, 1].max() > h + 1
                ):
                    problems.append(f"{lab} vertex outside image")
                area = polygon_area(pts)
                if area <= 0:
                    problems.append(f"{lab} has zero area")
                elif face_area is not None and area >= face_area:
                    problems.append(f"{lab} area >= face area")
                c = pts.mean(axis=0)
                centroids[lab] = c
                if face_poly is not None and not inside(face_poly, c, w, h):
                    problems.append(f"{lab} centroid is outside the face polygon")

        if len(centroids) == 4:
            if centroids["eye_left_img"][0] >= centroids["eye_right_img"][0]:
                problems.append("eye_left_img is not left of eye_right_img (swapped?)")
            eye_y = (centroids["eye_left_img"][1] + centroids["eye_right_img"][1]) / 2
            if not eye_y < centroids["nose"][1] < centroids["mouth"][1]:
                problems.append("vertical order is not eyes < nose < mouth")

        for k, v in (d.get("flags") or {}).items():
            if v:
                flag_count[k] += 1

        print(f"  {f.name}: " + ("OK" if not problems else "; ".join(problems)))
        n_ok += not problems

    print(f"\n{n_ok}/{len(files)} files passed all checks")
    if areas:
        print(
            f"Face area fraction of image: min {min(areas):.2f}, "
            f"median {np.median(areas):.2f}, max {max(areas):.2f}"
        )
    print("Flags ticked:", dict(flag_count) or "none")


if __name__ == "__main__":
    main()
