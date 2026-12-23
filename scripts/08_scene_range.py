#!/usr/bin/env python3
"""Step 2c: scene-range audit, excluding the fixed bottom strip (rows 122-127).

Usage:
  py -3.12 scripts\\08_scene_range.py data\\working\\original data\\working\\face_manifest_v2\\face_manifest.csv data\\working\\scene_range_v2

Tests two explanations for the constant maximum of 247:
  stretch    : hottest scene pixel of each frame is mapped to 247 (few pixels at max)
  saturation : values clip at 247 (many pixels piled at the top)
Also reports what the bottom strip holds in high-band stacks, and compares
baseline vs post for the scene minimum / maximum / plateau size.
Read-only on source TIFFs; refuses a non-empty output folder.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

STRIP_START = 122  # rows 122-127 are the fixed strip in normal-band stacks


def load(path):
    with Image.open(path) as im:
        return np.stack([np.asarray(f, dtype=np.float64) for f in ImageSequence.Iterator(im)])


def stats(st):
    scene, strip = st[:, :STRIP_START, :], st[:, STRIP_START:, :]
    pmin, pmax = scene.min(axis=(1, 2)), scene.max(axis=(1, 2))
    at_max = (scene == pmax[:, None, None]).sum(axis=(1, 2))
    within2 = (scene >= (pmax - 2)[:, None, None]).sum(axis=(1, 2))
    return dict(
        raw_max=st.max(),
        scene_min_med=np.median(pmin), scene_min_sd=pmin.std(),
        scene_max_med=np.median(pmax), scene_max_frac_247=float((pmax == 247).mean()),
        n_at_max_med=float(np.median(at_max)), n_within2_med=float(np.median(within2)),
        strip_mean=strip.mean(), strip_sd=strip.std(), strip_min=strip.min(), strip_max=strip.max(),
        strip_minus_scene_min=strip.mean() - np.median(pmin),
    )


def q(vals):
    v = np.array(vals, float)
    return f"median {np.median(v):9.2f}   range [{v.min():9.2f}, {v.max():9.2f}]"


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    root, man_csv, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to write into non-empty folder: {out}")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for m in csv.DictReader(open(man_csv, newline="")):
        d = stats(load(root / m["rel_path"]))
        d.update(participant=m["participant"], sequence=int(m["sequence"]),
                 in_primary=int(m["in_primary"]), high_band=int(d["raw_max"] > 255))
        rows.append(d)
    fields = ["participant", "sequence", "in_primary", "high_band"] + [
        k for k in rows[0] if k not in ("participant", "sequence", "in_primary", "high_band")]
    with open(out / "scene_range.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)

    for name, sel in (("NORMAL band", [r for r in rows if not r["high_band"]]),
                      ("HIGH band", [r for r in rows if r["high_band"]])):
        print(f"\n=== {name}: {len(sel)} stacks (scene rows 0-{STRIP_START - 1} only)")
        for k, label in (("scene_min_med", "scene min per frame (median over frames)"),
                         ("scene_min_sd", "scene min per frame (SD within stack)"),
                         ("scene_max_med", "scene max per frame (median over frames)"),
                         ("scene_max_frac_247", "fraction of frames with scene max == 247"),
                         ("n_at_max_med", "pixels AT the frame max (median)"),
                         ("n_within2_med", "pixels within 2 levels of max (median)"),
                         ("strip_mean", "rows 122-127: mean value"),
                         ("strip_sd", "rows 122-127: SD of values"),
                         ("strip_minus_scene_min", "strip mean minus scene min")):
            print(f"  {label:44s} {q([r[k] for r in sel])}")

    print("\n=== Normal band, primary cohort: medians by sequence")
    prim = [r for r in rows if r["in_primary"] and not r["high_band"]]
    print("  " + f"{'metric':20s}" + "".join(f"{'seq' + str(s):>11s}" for s in (1, 2, 3, 4)))
    for k in ("scene_min_med", "scene_max_med", "n_at_max_med", "n_within2_med"):
        print("  " + f"{k:20s}" + "".join(
            f"{np.median([r[k] for r in prim if r['sequence'] == s]):11.2f}" for s in (1, 2, 3, 4)))
    by = {(r["participant"], r["sequence"]): r for r in prim}
    subs = sorted({s for s, _ in by if all((s, t) in by for t in (1, 2, 3, 4))})
    print(f"  paired baseline vs mean of seq2-4 ({len(subs)} participants):")
    for k in ("scene_min_med", "n_within2_med"):
        d = np.array([np.mean([by[(s, t)][k] for t in (2, 3, 4)]) - by[(s, 1)][k] for s in subs])
        print(f"    {k:20s} median diff {np.median(d):9.3f}   post>base in {int((d > 0).sum())}/{len(d)}")
    print(f"\nWrote {out/'scene_range.csv'}")


if __name__ == "__main__":
    main()