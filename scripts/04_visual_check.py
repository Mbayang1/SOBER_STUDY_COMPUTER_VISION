#!/usr/bin/env python3
"""Step 1d: contact sheet (frame 25 of each stack) for visual verification.

Usage:
  py -3.12 scripts\\04_visual_check.py data\\working\\original data\\working\\inventory_v2\\inventory.csv data\\working\\manifest_v2\\manifest_all.csv data\\working\\visual_check_v2.png

Each panel is contrast-stretched independently (display only). The sheet shows
recognisable faces: keep it local and do not share it.
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageSequence

PANELS = [
    "S01 seq1 f", "S01 seq1 h", "S01 seq2 f", "S11 seq1 f",
    "S09 seq1 UNPARSED", "S09 seq1 h", "S10 seq1 f", "S10 seq2 f",
    "S10 seq3 f", "S13 seq2 h", "S14 seq2 f", "S14 seq1 f",
]
COLS, SCALE, LABEL_H = 4, 2, 18


def frame25(path):
    with Image.open(path) as im:
        for i, f in enumerate(ImageSequence.Iterator(im)):
            if i == 24:
                return np.asarray(f, dtype=np.float64)
    raise ValueError("fewer than 25 frames")


def stretch(a):
    lo, hi = np.percentile(a, [1, 99])
    return (np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    root, inv_csv, man_csv, out_png = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    if out_png.exists():
        sys.exit(f"Refusing to overwrite {out_png}")
    man = {r["rel_path"]: r for r in csv.DictReader(open(man_csv, newline=""))}
    where = {}
    for r in csv.DictReader(open(inv_csv, newline="")):
        m = man.get(r["rel_path"])
        if m:
            where[f"{m['participant']} seq{m['sequence']} {m['content']}"] = r["rel_path"]
        else:
            mm = re.match(r"^(\d+)_[^_]+_(\d)_", Path(r["rel_path"]).name)
            if mm:
                where[f"S{int(mm.group(1)):02d} seq{mm.group(2)} UNPARSED"] = r["rel_path"]

    tiles = []
    for label in PANELS:
        if label not in where:
            print(f"  not found: {label}")
            continue
        a = frame25(root / where[label])
        img = Image.fromarray(stretch(a)).resize((a.shape[1] * SCALE, a.shape[0] * SCALE), Image.NEAREST)
        tile = Image.new("L", (img.width, img.height + LABEL_H), 0)
        tile.paste(img, (0, LABEL_H))
        ImageDraw.Draw(tile).text((4, 3), f"{label}  max={int(a.max())}", fill=255)
        tiles.append(tile)

    rows = (len(tiles) + COLS - 1) // COLS
    tw, th = tiles[0].size
    sheet = Image.new("L", (COLS * tw, rows * th), 0)
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % COLS) * tw, (i // COLS) * th))
    sheet.save(out_png)
    print(f"Wrote {out_png}  ({len(tiles)} panels)")


if __name__ == "__main__":
    main()