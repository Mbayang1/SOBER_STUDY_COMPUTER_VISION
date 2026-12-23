
#!/usr/bin/env python3
"""Step 5b: copy annotation images into images_dev / images_test.

Usage:
  py -3.12 scripts\\12_split_annotation_images.py data\\working\\annotation_v2

Reads private/annotation_key.csv but prints ONLY counts per split and image IDs
(not participants or sequences), so labelling stays blind. Copies (never moves)
each PNG, and its labelme JSON if it already exists, into
<dir>/images_dev or <dir>/images_test. Repeat images follow the split of their
source participant. Refuses to overwrite existing copies.
"""
import csv
import shutil
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    key = list(csv.DictReader(open(root / "private" / "annotation_key.csv", newline="")))
    dest = {"dev": root / "images_dev", "test": root / "images_test"}
    for d in dest.values():
        if d.exists() and any(d.iterdir()):
            sys.exit(f"Refusing to write into non-empty folder: {d}")
        d.mkdir(exist_ok=True)

    counts = {"dev": 0, "test": 0}
    json_copied = 0
    for r in key:
        split = r["split"]
        png = root / "images" / f"{r['ann_id']}.png"
        shutil.copy2(png, dest[split] / png.name)
        js = png.with_suffix(".json")
        if js.exists():
            shutil.copy2(js, dest[split] / js.name)
            json_copied += 1
        counts[split] += 1

    print(f"images_dev:  {counts['dev']} images")
    print(f"images_test: {counts['test']} images (label these LAST)")
    print(f"Existing labelme JSON files copied: {json_copied}")
    dev_ids = sorted(p.stem for p in dest["dev"].glob("*.png"))
    print(f"\nFirst 10 development images (pilot): {', '.join(dev_ids[:10])}")


if __name__ == "__main__":
    main()
