#!/usr/bin/env python3
"""Step 6a: convert labelme polygon JSONs into native-resolution (122x160) masks.

Usage:
  py -3.12 scripts\\15_polygons_to_masks.py data\\working\\annotation_v2\\images_dev data\\working\\annotation_v2\\masks_dev [--scale 4]

For each *.json in <json_dir>, rasterizes the five polygons (face,
eye_left_img, eye_right_img, nose, mouth) from annotation coordinates (488x640)
to native mean-image coordinates (122x160) via 4x4 block majority, and saves:
  <out_dir>/<ann_id>.npz   boolean masks for face, eye_left_img, eye_right_img, nose, mouth
  <out_dir>/landmarks.json native-scale polygon vertices, centroids, areas, and flags

Never reads private/annotation_key.csv. Refuses a non-empty output folder
unless --overwrite is passed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LABELS = ("face", "eye_left_img", "eye_right_img", "nose", "mouth")


def rasterize_polygon(points, full_w, full_h, scale):
    """Rasterize polygon at annotation resolution and downsample via block majority."""
    m = Image.new("L", (full_w, full_h), 0)
    poly = [(float(x), float(y)) for x, y in points]
    ImageDraw.Draw(m).polygon(poly, fill=1)
    arr = np.asarray(m, dtype=np.float32)
    if scale == 1:
        return arr > 0.5
    h, w = full_h // scale, full_w // scale
    blocks = arr[: h * scale, : w * scale].reshape(h, scale, w, scale)
    return blocks.mean(axis=(1, 3)) >= 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    json_dir = Path(a.json_dir)
    out_dir = Path(a.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not a.overwrite:
        sys.exit(f"Refusing to write into non-empty folder (use --overwrite): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(json_dir.glob("*.json"))
    if not files:
        sys.exit(f"No JSON files found in {json_dir}")

    meta = {}
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        full_w = int(d.get("imageWidth") or 640)
        full_h = int(d.get("imageHeight") or 488)
        if full_w % a.scale != 0 or full_h % a.scale != 0:
            sys.exit(f"{f.name}: dimensions {full_w}x{full_h} not divisible by scale {a.scale}")

        by = {}
        for s in d["shapes"]:
            if s.get("shape_type") != "polygon":
                sys.exit(f"{f.name}: non-polygon shape {s.get('label')} ({s.get('shape_type')}); run 14_normalise_labels.py first")
            by.setdefault(s["label"], []).append(s)
        for lab in LABELS:
            if len(by.get(lab, [])) != 1:
                sys.exit(f"{f.name}: expected 1 '{lab}' polygon, found {len(by.get(lab, []))}")

        masks = {}
        entry = {
            "native_shape": [full_h // a.scale, full_w // a.scale],
            "scale": a.scale,
            "flags": {k: bool(v) for k, v in (d.get("flags") or {}).items()},
            "parts": {},
        }
        for lab in LABELS:
            pts_full = np.array(by[lab][0]["points"], dtype=float)
            mask = rasterize_polygon(pts_full, full_w, full_h, a.scale)
            masks[lab] = mask
            pts_nat = pts_full / float(a.scale)
            c_nat = pts_nat.mean(axis=0)
            entry["parts"][lab] = {
                "n_vertices": int(len(pts_nat)),
                "centroid_xy": [float(c_nat[0]), float(c_nat[1])],
                "mask_pixels": int(mask.sum()),
                "points_native": [[float(x), float(y)] for x, y in pts_nat],
            }

        ann_id = f.stem
        np.savez_compressed(out_dir / f"{ann_id}.npz", **masks)
        meta[ann_id] = entry

    (out_dir / "landmarks.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    face_fracs = [
        v["parts"]["face"]["mask_pixels"] / (v["native_shape"][0] * v["native_shape"][1])
        for v in meta.values()
    ]
    print(f"Converted {len(meta)} files to {out_dir} (native shape {next(iter(meta.values()))['native_shape']})")
    print(f"Face mask area fraction: min {min(face_fracs):.3f}, median {np.median(face_fracs):.3f}, max {max(face_fracs):.3f}")
    for lab in LABELS[1:]:
        px = [v["parts"][lab]["mask_pixels"] for v in meta.values()]
        print(f"  {lab:14s} native pixels: min {min(px)}, median {int(np.median(px))}, max {max(px)}")


if __name__ == "__main__":
    main()
