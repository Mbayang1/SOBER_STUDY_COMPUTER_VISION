#!/usr/bin/env python3
"""Step 5a: prepare blinded annotation material for face segmentation ground truth.

Usage:
  py -3.12 scripts\\10_prepare_annotation.py data\\working\\means_v2\\means_index.csv data\\working\\means_v2 data\\working\\annotation_v2

Samples 24 primary-cohort participants (seed fixed below), 3 stacks each
(sequence 1 + two distinct post sequences), splits participants 12 dev / 12 test,
adds 8 repeated images for intra-rater agreement, and writes:
  <out>/images/ann_###.png   blinded, contrast-stretched, scaled x4 (faces: keep local)
  <out>/labels.txt, flags.txt, README_annotation.txt
  <out>/private/annotation_key.csv   DO NOT OPEN while annotating
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 20261216
N_PARTICIPANTS, N_DEV = 24, 12
N_REPEATS = 8
SCALE = 4

LABELS = ["face", "eye_left_img", "eye_right_img", "nose_tip", "mouth_center"]
FLAGS = ["glasses", "hair_on_forehead", "partially_cropped", "not_frontal", "uncertain"]

README = """ANNOTATION RULES (fixed before labelling)

Labels
  face           polygon (20-40 vertices) around the visible face skin
  eye_left_img   point on the centre of the eye region on the LEFT side of the image
  eye_right_img  point on the centre of the eye region on the RIGHT side of the image
  nose_tip       point on the tip of the nose
  mouth_center   point on the centre of the mouth

Face polygon
  - Trace the anatomical face contour, NOT a temperature boundary.
  - Top edge: hairline; if hair covers the forehead, trace the visible skin edge.
  - Sides: along the cheeks; exclude ears and hair.
  - Bottom: chin line; exclude the neck.
  - Glasses: ignore them, trace the contour as if they were not there.
  - If the face is cut by the image edge, trace to the edge.

Flags (tick all that apply): glasses, hair_on_forehead, partially_cropped,
not_frontal, uncertain.

Procedure
  - Do NOT open private/annotation_key.csv and do NOT look at any automatic mask
    before finishing all images.
  - Label in sessions of at most 20 images.
  - Images are scaled x4; the converter divides coordinates by 4.
  - Do not delete images. If an image is unusable, tick 'uncertain' and still
    label your best guess.
"""


def stretch8(a):
    lo, hi = np.percentile(a, [1, 99])
    return (np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    idx_csv, means_root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to write into non-empty folder: {out}")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "private").mkdir(parents=True, exist_ok=True)

    rows = [r for r in csv.DictReader(open(idx_csv, newline="")) if r["in_primary"] == "1"]
    subjects = sorted({r["participant"] for r in rows})
    path_of = {(r["participant"], int(r["sequence"])): r["file"] for r in rows}
    rng = np.random.default_rng(SEED)
    chosen = list(rng.permutation(subjects)[:N_PARTICIPANTS])
    dev, test = chosen[:N_DEV], chosen[N_DEV:]

    items = []
    for s in chosen:
        post = rng.choice([2, 3, 4], size=2, replace=False)
        for q in [1, *sorted(int(x) for x in post)]:
            items.append(dict(participant=s, sequence=q, split="dev" if s in dev else "test",
                              repeat_of=""))
    repeat_src = rng.choice(len(items), size=N_REPEATS, replace=False)
    for i in repeat_src:
        it = dict(items[i]); it["repeat_of"] = "yes"
        items.append(it)

    order = rng.permutation(len(items))
    key = []
    for n, j in enumerate(order, start=1):
        it = items[j]
        ann_id = f"ann_{n:03d}"
        M = np.load(means_root / path_of[(it["participant"], it["sequence"])])
        img = Image.fromarray(stretch8(M)).resize((M.shape[1] * SCALE, M.shape[0] * SCALE),
                                                   Image.BICUBIC)
        img.save(out / "images" / f"{ann_id}.png")
        key.append(dict(ann_id=ann_id, participant=it["participant"], sequence=it["sequence"],
                        split=it["split"], is_repeat=int(bool(it["repeat_of"])),
                        mean_file=path_of[(it["participant"], it["sequence"])], scale=SCALE))
    key.sort(key=lambda r: r["ann_id"])
    with open(out / "private" / "annotation_key.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    (out / "labels.txt").write_text("\n".join(LABELS) + "\n")
    (out / "flags.txt").write_text("\n".join(FLAGS) + "\n")
    (out / "README_annotation.txt").write_text(README)

    base = [k for k in key if not k["is_repeat"]]
    print(f"Participants sampled: {len(chosen)} (dev {len(dev)}, test {len(test)}), seed {SEED}")
    print(f"Images: {len(key)} = {len(base)} unique + {len(key) - len(base)} repeats")
    print("Unique images by sequence:",
          {q: sum(k['sequence'] == q for k in base) for q in (1, 2, 3, 4)})
    print("Unique images by split:   ",
          {s: sum(k['split'] == s for k in base) for s in ('dev', 'test')})
    print(f"\nWrote {out/'images'} ({len(key)} PNGs), labels.txt, flags.txt, "
          f"README_annotation.txt, private/annotation_key.csv")


if __name__ == "__main__":
    main()