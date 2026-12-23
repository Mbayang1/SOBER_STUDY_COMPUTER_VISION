#!/usr/bin/env python3
"""Step 2: pixel-value and image-quality audit of the face stacks.

Usage:
  py -3.12 scripts\\06_pixel_audit.py data\\working\\original data\\working\\face_manifest_v2\\face_manifest.csv data\\working\\pixel_audit_v2

Per stack it computes raw-value statistics, per-frame minimum/maximum behaviour
(to test auto-range stretching), and image-quality metrics on the
minimum-subtracted temporal mean (sharpness, contrast spread, noise, drift).
Then it prints: (A) high-band vs normal-band stacks, (B) auto-range evidence,
(C) metrics by sequence with paired baseline-vs-post differences in the primary
cohort. Read-only on source TIFFs; refuses a non-empty output folder.
Descriptive only: many metrics are compared, so no p-value here is a test result.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence
from scipy import ndimage as ndi

try:
    from scipy.stats import wilcoxon
except Exception:  # pragma: no cover
    wilcoxon = None

METRICS = ["M_std", "M_p99_minus_p1", "lapvar_norm", "temporal_noise",
           "drift_corr_f1_f50", "central_mean", "frac_zero_M"]


def load(path):
    with Image.open(path) as im:
        return np.stack([np.asarray(f, dtype=np.float64) for f in ImageSequence.Iterator(im)])


def stack_stats(st):
    pf_min, pf_max = st.min(axis=(1, 2)), st.max(axis=(1, 2))
    adj = st - pf_min[:, None, None]
    M = adj.mean(axis=0)
    p1, p99 = np.percentile(M, [1, 99])
    Mn = np.clip((M - p1) / max(p99 - p1, 1e-9), 0, 1)
    bright = M > M.mean()
    h, w = M.shape
    f1, f50 = adj[0].ravel(), adj[-1].ravel()
    return dict(
        raw_min=st.min(), raw_max=st.max(), raw_p50=np.percentile(st, 50),
        raw_frac_zero=float((st == 0).mean()), n_unique_levels=len(np.unique(st)),
        framemin_mean=pf_min.mean(), framemin_std=pf_min.std(),
        frac_frames_min0=float((pf_min == 0).mean()),
        frames_max_after_sub_p50=float(np.median(pf_max - pf_min)),
        frac_frames_range_ge240=float(((pf_max - pf_min) >= 240).mean()),
        M_std=M.std(), M_p99_minus_p1=p99 - p1,
        lapvar_norm=float(ndi.laplace(Mn).var()),
        temporal_noise=float(np.median(adj.std(axis=0)[bright])),
        drift_corr_f1_f50=float(np.corrcoef(f1, f50)[0, 1]),
        central_mean=float(M[int(.25 * h):int(.75 * h), int(.25 * w):int(.75 * w)].mean()),
        frac_zero_M=float((M < 0.5).mean()),
    )


def med(rows, key):
    v = [r[key] for r in rows]
    return float(np.median(v)) if v else float("nan")


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    root, man_csv, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to write into non-empty folder: {out}")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for m in csv.DictReader(open(man_csv, newline="")):
        d = stack_stats(load(root / m["rel_path"]))
        d.update(participant=m["participant"], sequence=int(m["sequence"]),
                 in_primary=int(m["in_primary"]), high_band=int(d["raw_max"] > 255))
        rows.append(d)
        if len(rows) % 20 == 0:
            print(f"  processed {len(rows)} stacks...", flush=True)
    fields = ["participant", "sequence", "in_primary", "high_band"] + [
        k for k in rows[0] if k not in ("participant", "sequence", "in_primary", "high_band")]
    with open(out / "stack_stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)

    hi = [r for r in rows if r["high_band"]]
    lo = [r for r in rows if not r["high_band"]]
    print(f"\n=== A. high band (raw max > 255): {len(hi)} stacks vs normal band: {len(lo)} stacks")
    for k in ("raw_min", "raw_max", "raw_frac_zero", "n_unique_levels", "framemin_mean",
              "framemin_std", "frac_frames_min0", "frames_max_after_sub_p50",
              "M_p99_minus_p1", "M_std", "lapvar_norm", "temporal_noise", "central_mean"):
        print(f"  {k:26s} high-band median {med(hi, k):12.3f}   normal-band median {med(lo, k):12.3f}")

    print("\n=== B. auto-range evidence (normal-band stacks)")
    print(f"  stacks where >90% of frames have minimum 0: "
          f"{sum(r['frac_frames_min0'] > .9 for r in lo)}/{len(lo)}")
    print(f"  stacks where >90% of frames span >=240 levels after min-subtraction: "
          f"{sum(r['frac_frames_range_ge240'] > .9 for r in lo)}/{len(lo)}")
    print(f"  distinct stored levels per stack, median: {med(lo, 'n_unique_levels'):.0f} "
          f"(a ~256-level 8-bit-like quantisation would be <= 256)")

    prim = [r for r in rows if r["in_primary"]]
    for label, subset in (("primary cohort, all bands", prim),
                          ("primary cohort, normal band only", [r for r in prim if not r["high_band"]])):
        print(f"\n=== C. metrics by sequence -- {label} (medians)")
        print("  " + f"{'metric':22s}" + "".join(f"{'seq' + str(q):>13s}" for q in (1, 2, 3, 4)))
        for k in METRICS:
            print("  " + f"{k:22s}" + "".join(
                f"{med([r for r in subset if r['sequence'] == q], k):13.3f}" for q in (1, 2, 3, 4)))
        subs = sorted({r["participant"] for r in subset})
        by = {(r["participant"], r["sequence"]): r for r in subset}
        full = [s for s in subs if all((s, q) in by for q in (1, 2, 3, 4))]
        print(f"  paired baseline (seq1) vs mean of seq2-4, {len(full)} participants with all four:")
        for k in METRICS:
            d = np.array([np.mean([by[(s, q)][k] for q in (2, 3, 4)]) - by[(s, 1)][k] for s in full])
            p = ""
            if wilcoxon is not None and len(d) > 5 and np.any(d != 0):
                p = f"  Wilcoxon p={wilcoxon(d).pvalue:.3f}"
            print(f"    {k:22s} median diff {np.median(d):9.4f}   post>base in {int((d > 0).sum())}/{len(d)}{p}")

    print(f"\nWrote {out/'stack_stats.csv'}")
    print("Note: p-values are descriptive (many metrics, no correction).")


if __name__ == "__main__":
    main()