#!/usr/bin/env python3
"""Step 1b: parse filenames into a pseudonymised manifest and check coverage.

Pattern:  <NN>_<name>_<seq>_<content>_<sex>_<age>_<num>[_<suffix>].tif
  NN       subject number            seq      sequence 1-4
  content  f/e/h/r (face/eyes/hand/ear-profile; letter meanings UNVERIFIED)
  sex      M/F                       age, num  numeric (num probably weight; UNVERIFIED)
  suffix   optional digits, seen on post-protocol files (meaning UNVERIFIED)

The subject's name is never written to the outputs; only S<NN> is.
Filename fields are metadata only -- never use them as model features.

Usage:
  py -3.12 scripts\\02_parse_manifest.py data\\working\\original data\\working\\manifest_v2 [--inventory data\\working\\inventory_v2\\inventory.csv]
"""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PATTERN = re.compile(
    r"^(?P<num>\d+)_(?P<name>[^_]+)_(?P<seq>\d+)_(?P<content>[a-zA-Z])_(?P<sex>[MFmf])_"
    r"(?P<age>\d+)_(?P<w>\d+)(?:_(?P<suffix>\d+))?\.tiff?$"
)
CONTENT_LABEL = {"f": "face", "e": "eyes", "h": "hand", "r": "ear_profile"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--inventory", help="inventory.csv from step 1 (adds duplicate flags)")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to write into non-empty folder: {out}")
    out.mkdir(parents=True, exist_ok=True)

    sha = {}
    if a.inventory:
        for r in csv.DictReader(open(a.inventory, newline="")):
            sha[r["rel_path"].replace("\\", "/")] = r["sha256"]
    sha_counts = Counter(sha.values())

    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".tif", ".tiff"))
    rows, unparsed = [], []
    name_by_num = defaultdict(set)
    for p in files:
        rel = str(p.relative_to(root))
        m = PATTERN.match(p.name)
        if not m:
            unparsed.append(rel)
            continue
        d = m.groupdict()
        name_by_num[d["num"]].add(d["name"].lower())
        h = sha.get(rel.replace("\\", "/"))
        rows.append(dict(
            participant=f"S{int(d['num']):02d}", sequence=int(d["seq"]),
            content=d["content"].lower(), content_label=CONTENT_LABEL.get(d["content"].lower(), "UNKNOWN"),
            sex=d["sex"].upper(), age=int(d["age"]), num_field=int(d["w"]),
            suffix=d["suffix"] or "", rel_path=rel,
            exact_duplicate=("" if h is None else int(sha_counts[h] > 1)),
        ))

    fields = list(rows[0])
    for fname, subset in (("manifest_all.csv", rows),
                          ("manifest_face.csv", [r for r in rows if r["content"] == "f"])):
        with open(out / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(subset)
    with open(out / "unparsed_filenames.txt", "w") as fh:
        fh.write("\n".join(unparsed))

    # ---------------- checks (printed without names)
    subs = sorted({r["participant"] for r in rows})
    print(f"TIFF files: {len(files)}   parsed: {len(rows)}   UNPARSED: {len(unparsed)}")
    print(f"Subjects: {len(subs)}")
    print("Content codes found:", dict(Counter(r["content"] for r in rows)))
    print("Sequences found:    ", dict(sorted(Counter(r["sequence"] for r in rows).items())))

    per_sub = Counter(r["participant"] for r in rows)
    print("Stacks per subject (count -> n subjects):", dict(sorted(Counter(per_sub.values()).items())))
    for s, n in sorted(per_sub.items()):
        if n != 16:
            have = {(r["sequence"], r["content"]) for r in rows if r["participant"] == s}
            miss = [(q, c) for q in (1, 2, 3, 4) for c in "efhr" if (q, c) not in have]
            print(f"  {s}: {n} stacks; missing (seq, content): {miss}")

    seen = Counter((r["participant"], r["sequence"], r["content"]) for r in rows)
    clash = [k for k, v in seen.items() if v > 1]
    print("Repeated (subject, sequence, content) keys:", clash or "none")

    multi = {n: v for n, v in name_by_num.items() if len(v) > 1}
    print("Subject numbers with more than one name token:", sorted(multi) or "none")

    # constant per-subject metadata?
    bad = []
    for s in subs:
        sr = [r for r in rows if r["participant"] == s]
        for fld in ("sex", "age", "num_field"):
            if len({r[fld] for r in sr}) > 1:
                bad.append((s, fld))
    print("Subjects whose sex/age/num field changes across files:", bad or "none")
    print("Sex counts (subjects):",
          dict(Counter({r["participant"]: r["sex"] for r in rows}.values())))

    # suffix pattern
    suf = [r for r in rows if r["suffix"]]
    print(f"\nFiles with an extra suffix: {len(suf)}")
    print("  by sequence:", dict(sorted(Counter(r["sequence"] for r in suf).items())))
    print("  by content: ", dict(Counter(r["content"] for r in suf)))
    suf_subs = sorted({r["participant"] for r in suf})
    print(f"  subjects with any suffix: {len(suf_subs)} -> {suf_subs}")
    vals = defaultdict(set)
    for r in suf:
        vals[r["participant"]].add((r["sequence"], r["suffix"]))
    for s in suf_subs:
        print(f"    {s}: {sorted(vals[s])}")
    inconsistent = [(s, q) for s in suf_subs for q in (2, 3, 4)
                    if len({r['suffix'] for r in suf if r['participant'] == s and r['sequence'] == q}) > 1]
    print("  suffix differs between files of the same subject+sequence:", inconsistent or "none")

    if sha:
        dups = [r for r in rows if r["exact_duplicate"] == 1]
        print(f"\nFiles that are exact duplicates of another file: {len(dups)}")
        for r in dups:
            print(f"  {r['participant']} seq{r['sequence']} {r['content']}")

    print("\nFace stacks per sequence:",
          dict(sorted(Counter(r["sequence"] for r in rows if r["content"] == "f").items())))
    print(f"\nWrote manifest_all.csv, manifest_face.csv, unparsed_filenames.txt in {out}")
    if unparsed:
        print("\nUNPARSED files (paste these to me; they contain a name token, so mask it):")
        for u in unparsed:
            print("  ", re.sub(r"^(\d+_)[^_]+", r"\1<name>", Path(u).name))


if __name__ == "__main__":
    main()