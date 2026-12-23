#!/usr/bin/env python3
"""Step 1e: build the final face manifest with explicit, documented rules.

Usage:
  py -3.12 scripts\\05_make_face_manifest.py data\\working\\inventory_v2\\inventory.csv data\\working\\manifest_v2\\manifest_all.csv data\\working\\face_manifest_v2

Writes <out>/face_manifest.csv (one row per face stack, with cohort flags) and
<out>/breath_metadata.csv (filename suffix values; metadata only, never features).
Edit the RULES block below to change a decision; everything else follows from it.
"""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------- RULES
REQUIRED_SEQS = (1, 2, 3, 4)
EXCLUDE_PARTICIPANTS = {
    "S10": "seq2 and seq3 face stacks are byte-identical; cannot both be valid",
}
FLAG_SAMPLES = {
    ("S09", 1): "face file inferred from an unparsed filename (empty content field)",
    ("S14", 2): "face file identical to S13 seq2 'h' slot (which shows a face); "
                "likely S14's own face copied into S13's slot",
}
# ----------------------------------------------------------------------


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    inv_csv, man_csv, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to write into non-empty folder: {out}")
    out.mkdir(parents=True, exist_ok=True)

    inv = {r["rel_path"]: r for r in csv.DictReader(open(inv_csv, newline=""))}
    man = list(csv.DictReader(open(man_csv, newline="")))
    man_paths = {m["rel_path"] for m in man}

    sha_groups = defaultdict(list)
    label_of = {}
    for m in man:
        label_of[m["rel_path"]] = f"{m['participant']} seq{m['sequence']} {m['content']}"
    for p, r in inv.items():
        sha_groups[r["sha256"]].append(p)

    samples = {}  # (participant, seq) -> dict
    for m in man:
        if m["content"] != "f":
            continue
        samples[(m["participant"], int(m["sequence"]))] = dict(
            participant=m["participant"], sequence=int(m["sequence"]),
            rel_path=m["rel_path"], source="parsed")

    # inferred face stacks: inventory files absent from the manifest with an empty content field
    for p in inv:
        if p in man_paths:
            continue
        mm = re.match(r"^(\d+)_[^_]+_(\d)__", Path(p).name)
        if not mm:
            print(f"WARNING: unparsed file not handled: {Path(p).name[:2]}_<name>_...")
            continue
        key = (f"S{int(mm.group(1)):02d}", int(mm.group(2)))
        if key in samples:
            print(f"WARNING: {key} already has a face stack; unparsed file ignored")
            continue
        samples[key] = dict(participant=key[0], sequence=key[1], rel_path=p,
                            source="inferred_from_unparsed_name")

    present = defaultdict(set)
    for (s, q) in samples:
        present[s].add(q)
    all_subjects = sorted({m["participant"] for m in man})

    reason = {}
    for s in all_subjects:
        if s in EXCLUDE_PARTICIPANTS:
            reason[s] = "excluded: " + EXCLUDE_PARTICIPANTS[s]
        elif not set(REQUIRED_SEQS) <= present[s]:
            miss = sorted(set(REQUIRED_SEQS) - present[s])
            reason[s] = f"incomplete: missing face sequence(s) {miss}"
    primary = [s for s in all_subjects if s not in reason]
    flagged_subjects = {s for (s, q) in FLAG_SAMPLES if s in primary}
    sensitivity = [s for s in primary if s not in flagged_subjects]

    rows = []
    for (s, q), d in sorted(samples.items()):
        r = inv[d["rel_path"]]
        partners = [label_of.get(p, "UNPARSED") for p in sha_groups[r["sha256"]] if p != d["rel_path"]]
        d.update(
            max_all=int(r["max_all"]), high_band=int(int(r["max_all"]) > 255),
            exact_duplicate_of="; ".join(partners),
            flag=FLAG_SAMPLES.get((s, q), ""),
            cohort_status=reason.get(s, "ok"),
            in_primary=int(s in primary), in_sensitivity=int(s in sensitivity),
        )
        rows.append(d)
    with open(out / "face_manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # breath-reading metadata (filename suffix; UNVERIFIED units/meaning)
    bm = {}
    for m in man:
        if m["suffix"]:
            bm[(m["participant"], int(m["sequence"]))] = m["suffix"]
    with open(out / "breath_metadata.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["participant", "sequence", "suffix_raw", "note"])
        for (s, q), v in sorted(bm.items()):
            w.writerow([s, q, v, "filename suffix; meaning/units unverified; metadata only"])

    # ---------------------------------------------------------------- report
    print(f"Face stacks: {len(rows)}   subjects in inventory: {len(all_subjects)}")
    print(f"Excluded / incomplete participants:")
    for s, why in sorted(reason.items()):
        print(f"  {s}: {why}")
    print(f"\nPrimary cohort:     {len(primary)} participants x {len(REQUIRED_SEQS)} sequences "
          f"= {len(primary) * len(REQUIRED_SEQS)} samples")
    print(f"Sensitivity cohort: {len(sensitivity)} participants "
          f"(primary minus flagged: {sorted(flagged_subjects)})")
    print("Face stacks per sequence (all subjects with that stack):",
          dict(sorted(Counter(q for (_, q) in samples).items())))
    hb = [(r["participant"], r["sequence"]) for r in rows if r["in_primary"] and r["high_band"]]
    print(f"High-band (max>255) stacks in primary cohort: {len(hb)} "
          f"from subjects {sorted({s for s, _ in hb})}")
    breath = sorted({s for (s, _) in bm})
    print(f"Subjects with a filename suffix: {breath}")
    print(f"  of which in primary cohort: {[s for s in breath if s in primary]}")
    print("\nFlagged samples:")
    for (s, q), why in FLAG_SAMPLES.items():
        print(f"  {s} seq{q}: {why}")
    print(f"\nWrote face_manifest.csv and breath_metadata.csv in {out}")


if __name__ == "__main__":
    main()