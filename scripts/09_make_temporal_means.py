#!/usr/bin/env python3
"""Step 4: cropped temporal-mean images and cohort index (protocol v1, sections 3-4).

Usage:
  py -3.12 scripts\\09_make_temporal_means.py data\\working\\original data\\working\\face_manifest_v2\\face_manifest.csv data\\working\\means_v2

Per face stack: crop rows 0-121, average all 50 frames, save float32 .npy.
Normal-band stacks are used as stored (no intensity normalisation).
High-band stacks (S11-S14, sensitivity A only) are harmonised per frame:
scene minimum -> 0, 99.89th percentile -> 247, clipped; this EMULATES the
normal-band auto-range and is approximate.
Cohorts: primary = participants with 4 face sequences, all normal band;
sens_A = all participants with 4 face sequences (after S10 exclusion);
sens_B = primary minus participants with an inferred/flagged baseline (S09).
Also runs self-tests and writes a small preview (faces: keep local).
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

CROP = 122
PCT = 99.89
TOP = 247.0
SEQS = (1, 2, 3, 4)


def load_scene(path):
    with Image.open(path) as im:
        st = np.stack([np.asarray(f, dtype=np.float64) for f in ImageSequence.Iterator(im)])
    return st[:, :CROP, :]


def harmonise(scene):
    out = np.empty_like(scene)
    for i, f in enumerate(scene):
        lo, hi = f.min(), np.percentile(f, PCT)
        out[i] = np.clip((f - lo) / max(hi - lo, 1e-9), 0, 1) * TOP
    return out


def stretch8(a):
    lo, hi = np.percentile(a, [1, 99])
    return (np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    root, man_csv, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to write into non-empty folder: {out}")
    (out / "means").mkdir(parents=True, exist_ok=True)

    man = [m for m in csv.DictReader(open(man_csv, newline="")) if m["in_primary"] == "1"]
    by_sub = {}
    for m in man:
        by_sub.setdefault(m["participant"], {})[int(m["sequence"])] = m
    full = sorted(s for s, d in by_sub.items() if all(q in d for q in SEQS))
    sens_a = full
    primary = [s for s in full if not any(int(by_sub[s][q]["high_band"]) for q in SEQS)]
    flagged = {s for s in full if any(by_sub[s][q]["flag"] for q in SEQS)}
    sens_b = [s for s in primary if s not in flagged]
    print(f"Participants with 4 face sequences (after exclusions): {len(sens_a)}")
    print(f"  primary (all normal band): {len(primary)}")
    print(f"  sensitivity A (all):       {len(sens_a)}")
    print(f"  sensitivity B (primary minus flagged {sorted(flagged)}): {len(sens_b)}")

    index, mean_std, mean_rng, harm_std, harm_rng = [], [], [], [], []
    keep_for_preview = []
    for s in sens_a:
        for q in SEQS:
            m = by_sub[s][q]
            scene = load_scene(root / m["rel_path"])
            high = int(m["high_band"])
            if high:
                scene = harmonise(scene)
            M = scene.mean(axis=0).astype(np.float32)
            assert M.shape == (CROP, 160) and np.isfinite(M).all()
            fname = f"{s}_seq{q}.npy"
            np.save(out / "means" / fname, M)
            p1, p99 = np.percentile(M, [1, 99])
            (harm_std if high else mean_std).append(M.std())
            (harm_rng if high else mean_rng).append(p99 - p1)
            index.append(dict(
                participant=s, sequence=q, file=f"means/{fname}", n_frames=scene.shape[0],
                high_band_source=high, harmonised=high,
                in_primary=int(s in primary), in_sens_A=1, in_sens_B=int(s in sens_b),
                flag=m["flag"], M_min=float(M.min()), M_max=float(M.max()),
                M_p1=float(p1), M_p99=float(p99)))
            if s in primary[:8] and q == 1:
                keep_for_preview.append((s, M))
    with open(out / "means_index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(index[0])); w.writeheader(); w.writerows(index)

    print(f"\nSaved {len(index)} mean images ({CROP}x160, float32) and means_index.csv")
    print(f"Mean-image range over all saved means: min {min(r['M_min'] for r in index):.1f}, "
          f"max {max(r['M_max'] for r in index):.1f}")
    print(f"Normal-band means: median spatial SD {np.median(mean_std):.1f}, median p99-p1 {np.median(mean_rng):.1f}")
    if harm_std:
        print(f"Harmonised S11-S14 means: median spatial SD {np.median(harm_std):.1f}, "
              f"median p99-p1 {np.median(harm_rng):.1f}   (compare with the line above)")

    # ---- self-test of the harmonisation: disguise normal stacks, recover them
    rng = np.random.default_rng(0)
    errs, cors = [], []
    pick = rng.choice(len(primary), size=min(10, len(primary)), replace=False)
    for i in pick:
        s = primary[i]
        m = by_sub[s][1]
        scene = load_scene(root / m["rel_path"])
        a = rng.uniform(0.7, 0.9)
        disguised = scene * a + 8000 + rng.normal(0, 2.5, size=(scene.shape[0], 1, 1))
        rec = harmonise(disguised).mean(axis=0)
        ref = scene.mean(axis=0)
        errs.append(float(np.median(np.abs(rec - ref))))
        cors.append(float(np.corrcoef(rec.ravel(), ref.ravel())[0, 1]))
    print(f"\nHarmonisation self-test on {len(pick)} disguised normal stacks "
          f"(affine rescale + 8000 offset):")
    print(f"  median abs error of the mean image: {np.median(errs):.2f} levels (0-247 scale); "
          f"correlation {np.median(cors):.4f}")
    print("  (tests the formula only; the real S11-S14 acquisition may differ in more than scale)")

    # ---- preview (local only)
    if keep_for_preview:
        tiles = []
        for s, M in keep_for_preview:
            img = Image.fromarray(stretch8(M)).resize((M.shape[1] * 2, M.shape[0] * 2), Image.NEAREST)
            tiles.append(img)
        cols = 4
        rows_n = (len(tiles) + cols - 1) // cols
        tw, th = tiles[0].size
        sheet = Image.new("L", (cols * tw, rows_n * th), 0)
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * tw, (i // cols) * th))
        sheet.save(out / "means_preview_seq1.png")
        print(f"\nWrote means_preview_seq1.png ({len(tiles)} primary participants, sequence 1; keep local)")


if __name__ == "__main__":
    main()