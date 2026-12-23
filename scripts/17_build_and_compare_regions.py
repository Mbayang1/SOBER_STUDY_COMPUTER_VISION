#!/usr/bin/env python3
"""Step 4: evaluate non-overlapping anatomical parcellations vs old zones and k-means.

Usage:
  py -3.12 scripts\\17_build_and_compare_regions.py data\\working\\means_v2\\means_index.csv data\\working\\means_v2 data\\working\\annotation_v2\\private\\annotation_key.csv data\\working\\annotation_v2\\masks_dev data\\working\\regions_dev_eval

1. Checks pairwise overlap == 0 and minimum region sizes across all 156 means.
2. Evaluates anatomical alignment (face recall/precision, landmark IoU/recall/precision,
   spatial fragmentation via connected components) on the 36 unique dev images.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from regions_lib import otsu_mask, parcellate

SCHEMES = ("old_zones", "anat_4_classic", "anat_5", "anat_6_jaw", "kmeans_int5")


def iou_pr(pred, gt):
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    p_sum, g_sum = int(pred.sum()), int(gt.sum())
    return (
        inter / union if union else 0.0,
        inter / p_sum if p_sum else 0.0,
        inter / g_sum if g_sum else 0.0,
    )


def n_components(mask):
    _, n = ndi.label(mask)
    return int(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index_csv")
    ap.add_argument("means_root")
    ap.add_argument("key_csv")
    ap.add_argument("masks_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not a.overwrite:
        sys.exit(f"Refusing to write into non-empty folder (use --overwrite): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    means_root = Path(a.means_root)
    masks_dir = Path(a.masks_dir)

    # 1. All 156 means: overlap and minimum region size
    all_recs = list(csv.DictReader(open(a.index_csv, newline="")))
    geom_summary = {}
    print(f"=== [1] Geometry across all {len(all_recs)} mean images ===")
    for scheme in SCHEMES:
        max_ov = 0
        ov_fracs = []
        min_px = {}
        empty_samples = 0
        for r in all_recs:
            M = np.load(means_root / r["file"]).astype(np.float64)
            om = otsu_mask(M)
            regs = parcellate(M, scheme, om=om)
            cnt = sum(m.astype(int) for m in regs.values())
            ov = int((cnt > 1).sum())
            uni = int((cnt > 0).sum())
            max_ov = max(max_ov, ov)
            ov_fracs.append(ov / max(uni, 1))
            has_empty = False
            for k, m in regs.items():
                n = int(m.sum())
                min_px[k] = min(min_px.get(k, 10**9), n)
                if n < 5:
                    has_empty = True
            empty_samples += int(has_empty)
        geom_summary[scheme] = {
            "max_overlap_px": max_ov,
            "median_overlap_frac": float(np.median(ov_fracs)),
            "empty_samples": empty_samples,
            "min_pixels": min_px,
        }
        print(
            f"  {scheme:15s}: median overlap {np.median(ov_fracs)*100:5.1f}% (max {max_ov:4d}px), "
            f"empty={empty_samples}, min_px={min_px}"
        )

    # 2. Dev set alignment against manual masks (36 unique dev images)
    dev_rows = [
        r for r in csv.DictReader(open(a.key_csv, newline=""))
        if r["split"] == "dev" and int(r["is_repeat"]) == 0
    ]
    print(f"\n=== [2] Anatomical alignment on {len(dev_rows)} unique dev images ===")
    align_summary = {}
    for scheme in SCHEMES:
        face_iou, face_prec, face_rec = [], [], []
        part_metrics = {p: {"iou": [], "prec": [], "rec": []} for p in ("eyes", "nose", "mouth")}
        comp_counts = []

        scheme_keys = None
        for r in dev_rows:
            M = np.load(means_root / r["mean_file"]).astype(np.float64)
            om = otsu_mask(M)
            regs = parcellate(M, scheme, om=om)
            if scheme_keys is None:
                scheme_keys = set(regs)
            union = np.zeros(M.shape, bool)
            for m in regs.values():
                union |= m
                comp_counts.append(n_components(m))

            gt = np.load(masks_dir / f"{r['ann_id']}.npz")
            fi, fp, fr = iou_pr(union, gt["face"])
            face_iou.append(fi); face_prec.append(fp); face_rec.append(fr)

            gt_parts = {
                "eyes": gt["eye_left_img"] | gt["eye_right_img"],
                "nose": gt["nose"],
                "mouth": gt["mouth"],
            }
            for p_name, gtm in gt_parts.items():
                if p_name in regs:
                    i, pr, rc = iou_pr(regs[p_name], gtm)
                else:
                    # For intensity k-means (or schemes without mouth), pick best-IoU cluster
                    best = max((iou_pr(rm, gtm) for rm in regs.values()), key=lambda t: t[0])
                    i, pr, rc = best
                part_metrics[p_name]["iou"].append(i)
                part_metrics[p_name]["prec"].append(pr)
                part_metrics[p_name]["rec"].append(rc)

        align_summary[scheme] = {
            "union_vs_gt_face": {
                "iou_med": float(np.median(face_iou)),
                "prec_med": float(np.median(face_prec)),
                "rec_med": float(np.median(face_rec)),
            },
            "median_components_per_region": float(np.median(comp_counts)),
            "mean_components_per_region": float(np.mean(comp_counts)),
            "parts": {
                p: {
                    "iou_med": float(np.median(d["iou"])),
                    "prec_med": float(np.median(d["prec"])),
                    "rec_med": float(np.median(d["rec"])),
                    "rec_min": float(np.min(d["rec"])),
                }
                for p, d in part_metrics.items()
            },
        }
        s = align_summary[scheme]
        u = s["union_vs_gt_face"]
        print(
            f"  {scheme:15s}: union vs GT face IoU={u['iou_med']:.3f} (P={u['prec_med']:.3f}, R={u['rec_med']:.3f}) | "
            f"comps/region med={s['median_components_per_region']:.1f} (mean {s['mean_components_per_region']:.1f})"
        )
        for p in ("eyes", "nose", "mouth"):
            pm = s["parts"][p]
            tag = "" if p in scheme_keys else " [best cluster]"
            print(
                f"    {p:6s}{tag:15s}: IoU={pm['iou_med']:.3f}, Prec={pm['prec_med']:.3f}, "
                f"Rec={pm['rec_med']:.3f} (min {pm['rec_min']:.2f})"
            )

    out_json = out_dir / "region_comparison.json"
    out_json.write_text(json.dumps({"geometry": geom_summary, "dev_alignment": align_summary}, indent=2), encoding="utf-8")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
