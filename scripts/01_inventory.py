#!/usr/bin/env python3
"""Step 1: inventory every TIFF under a folder. Read-only; makes no assumptions
about filename structure.

Usage:  py -3.12 scripts\\01_inventory.py data\\working\\original data\\working\\inventory_v2

Writes <out>/inventory.csv (one row per file) and prints:
  - file count, decode failures
  - distinct (pages, height, width, mode) combinations
  - filename "shapes" (letters kept, digit runs replaced by #) with counts,
    plus three example names per shape, so the naming scheme can be parsed next.
"""
import csv
import hashlib
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to write into non-empty folder: {out}")
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".tif", ".tiff"))
    rows, failures = [], []
    for p in files:
        rel = str(p.relative_to(root))
        try:
            with Image.open(p) as im:
                pages = [np.asarray(f) for f in ImageSequence.Iterator(im)]
            first, last = pages[0], pages[-1]
            rows.append(dict(
                rel_path=rel, size_bytes=p.stat().st_size, sha256=sha256(p),
                n_pages=len(pages), height=first.shape[0], width=first.shape[1],
                dtype=str(first.dtype),
                min_all=int(min(f.min() for f in pages)), max_all=int(max(f.max() for f in pages)),
                first_min=int(first.min()), first_max=int(first.max()),
                last_min=int(last.min()), last_max=int(last.max()),
            ))
        except Exception as e:  # keep going; report at the end
            failures.append((rel, repr(e)))

    with open(out / "inventory.csv", "w", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    if failures:
        with open(out / "decode_failures.csv", "w", newline="") as fh:
            csv.writer(fh).writerows([("rel_path", "error"), *failures])

    print(f"TIFF files found: {len(files)}   decoded: {len(rows)}   failed: {len(failures)}")
    combos = Counter((r["n_pages"], r["height"], r["width"], r["dtype"]) for r in rows)
    print("\n(pages, height, width, dtype) -> count")
    for k, v in combos.most_common():
        print(f"  {k}: {v}")

    shapes = defaultdict(list)
    for r in rows:
        name = Path(r["rel_path"]).name
        shapes[re.sub(r"\d+", "#", name)].append(r["rel_path"])
    print("\nFilename shapes (digits -> #):")
    for shape, names in sorted(shapes.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(names):4d}  {shape}")
        for ex in names[:3]:
            print(f"          e.g. {ex}")
    dup = Counter(r["sha256"] for r in rows)
    n_dup = sum(1 for v in dup.values() if v > 1)
    print(f"\nExact-duplicate content groups (same SHA-256): {n_dup}")
    print(f"\nWrote {out/'inventory.csv'}")


if __name__ == "__main__":
    main()