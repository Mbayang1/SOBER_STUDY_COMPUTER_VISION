#!/usr/bin/env python3
"""Step 1c: summarise an existing inventory.csv together with manifest_all.csv.

Usage:
  py -3.12 scripts\\03_check_inventory.py data\\working\\inventory_v2\\inventory.csv data\\working\\manifest_v2\\manifest_all.csv

Prints (no names, only S<NN> labels):
  1. decoded shape / dtype combinations
  2. exact-duplicate groups, labelled by subject / sequence / content
  3. files in the inventory that are not in the manifest (unparsed)
  4. face stacks whose maximum value exceeds 255, by sequence and subject
"""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    inv = list(csv.DictReader(open(sys.argv[1], newline="")))
    man = {r["rel_path"]: r for r in csv.DictReader(open(sys.argv[2], newline=""))}

    def label(r):
        m = man.get(r["rel_path"])
        if m:
            return f"{m['participant']} seq{m['sequence']} {m['content']}"
        mm = re.match(r"^(\d+)_[^_]+_(\d)_", Path(r["rel_path"]).name)
        who = f"S{int(mm.group(1)):02d} seq{mm.group(2)}" if mm else "?"
        return f"{who} <UNPARSED>"

    print("1. (pages, height, width, dtype) -> count")
    for k, v in Counter((r["n_pages"], r["height"], r["width"], r["dtype"]) for r in inv).most_common():
        print(f"   {k}: {v}")

    print("\n2. Exact-duplicate groups (identical file content)")
    groups = defaultdict(list)
    for r in inv:
        groups[r["sha256"]].append(r)
    dup = [g for g in groups.values() if len(g) > 1]
    if not dup:
        print("   none")
    for g in dup:
        print("   " + "  ==  ".join(label(r) for r in g))

    print("\n3. Inventory files missing from the manifest")
    missing = [r for r in inv if r["rel_path"] not in man]
    if not missing:
        print("   none")
    for r in missing:
        print(f"   {label(r)}   pages={r['n_pages']} max={r['max_all']} "
              f"in_duplicate_group={len(groups[r['sha256']]) > 1}")

    print("\n4. Face stacks with maximum value > 255")
    face = [(man[r["rel_path"]], r) for r in inv
            if r["rel_path"] in man and man[r["rel_path"]]["content"] == "f"]
    hi = [(m, r) for m, r in face if int(r["max_all"]) > 255]
    by_seq = Counter(int(m["sequence"]) for m, _ in hi)
    tot_seq = Counter(int(m["sequence"]) for m, _ in face)
    print("   by sequence (high / face stacks):",
          {s: f"{by_seq.get(s, 0)}/{tot_seq[s]}" for s in sorted(tot_seq)})
    subj = defaultdict(list)
    for m, r in hi:
        subj[m["participant"]].append(int(m["sequence"]))
    for s in sorted(subj):
        print(f"   {s}: sequences {sorted(subj[s])}")
    print("   (compare with the breathalyzer subjects S01-S10)")


if __name__ == "__main__":
    main()