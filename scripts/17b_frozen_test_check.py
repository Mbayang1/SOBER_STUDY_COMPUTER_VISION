
#!/usr/bin/env python3
"""One-time frozen test check for Protocol §6 (p5 Dice) and §7 (region alignment on test)."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from regions_lib import otsu_mask, parcellate

SCHEMES = ("anat_4_classic", "anat_5", "anat_6_jaw", "kmeans_int5", "old_zones")


def iou_pr(pred, gt):
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    p_sum, g_sum = int(pred.sum()), int(gt.sum())
    return (
        inter / union if union else 0.0,
        inter / p_sum if p_sum else 0.0,
        inter / g_sum if g_sum else 0.0,
    )


def summarize_otsu(csv_path, label):
    rows = [
        r for r in csv.DictReader(open(csv_path, newline=""))
        if r["method"] == "otsu_baseline"
    ]
    dice = np.array([float(r["dice"]) for r in rows])
    cov = np.array([float(r["cov_min_part"]) for r in rows])
    print(
        f"  {label:12s} (n={len(rows):2d}): "
        f"Dice median={np.median(dice):.3f}, p5={np.percentile(dice, 5):.3f}, min={dice.min():.3f} | "
        f"min-part cov mean={cov.mean():.3f}, min={cov.min():.3f}"
    )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key_csv")
    ap.add_argument("means_root")
    ap.add_argument("masks_test_dir")
    ap.add_argument("seg_dev_csv")
    ap.add_argument("seg_test_csv")
    ap.add_argument("out_json")
    a = ap.parse_args()

    out_path = Path(a.out_json)
    if out_path.exists():
        sys.exit(f"Refusing to overwrite existing frozen check output: {out_path}")

    print("=== [1] Protocol s6 Gate Check (otsu_baseline: median >= 0.90, p5 >= 0.80) ===")
    dev_rows = summarize_otsu(a.seg_dev_csv, "dev")
    test_rows = summarize_otsu(a.seg_test_csv, "test")
    all_dice = np.array([float(r["dice"]) for r in (dev_rows + test_rows)])
    all_cov = np.array([float(r["cov_min_part"]) for r in (dev_rows + test_rows)])
    print(
        f"  {'dev+test':12s} (n={len(all_dice):2d}): "
        f"Dice median={np.median(all_dice):.3f}, p5={np.percentile(all_dice, 5):.3f}, min={all_dice.min():.3f} | "
        f"min-part cov mean={all_cov.mean():.3f}, min={all_cov.min():.3f}"
    )

    key_rows = [
        r for r in csv.DictReader(open(a.key_csv, newline=""))
        if r["split"] == "test" and int(r["is_repeat"]) == 0
    ]
    means_root = Path(a.means_root)
    masks_dir = Path(a.masks_test_dir)
    n_test_parts = len({r["participant"] for r in key_rows})
    n_all_parts = len({
        r["participant"] for r in csv.DictReader(open(a.key_csv, newline=""))
        if int(r["is_repeat"]) == 0
    })

    print(f"\n=== [2] Frozen Region Alignment on held-out test ({len(key_rows)} unique images, {n_test_parts} participants) ===")
    align = {}
    for scheme in SCHEMES:
        face_iou, face_prec, face_rec = [], [], []
        part_metrics = {p: {"iou": [], "prec": [], "rec": []} for p in ("eyes", "nose", "mouth")}
        comps = []
        scheme_keys = None
        for r in key_rows:
            M = np.load(means_root / r["mean_file"]).astype(np.float64)
            om = otsu_mask(M)
            regs = parcellate(M, scheme, om=om)
            if scheme_keys is None:
                scheme_keys = set(regs)
            union = np.zeros(M.shape, bool)
            for m in regs.values():
                union |= m
                comps.append(ndi.label(m)[1])
            gt = np.load(masks_dir / f"{r['ann_id']}.npz")
            fi, fp, fr = iou_pr(union, gt["face"])
            face_iou.append(fi); face_prec.append(fp); face_rec.append(fr)
            gt_parts = {
                "eyes": gt["eye_left_img"] | gt["eye_right_img"],
                "nose": gt["nose"],
                "mouth": gt["mouth"],
            }
            for pname, gtm in gt_parts.items():
                if pname in regs:
                    i, pr, rc = iou_pr(regs[pname], gtm)
                else:
                    i, pr, rc = max((iou_pr(rm, gtm) for rm in regs.values()), key=lambda t: t[0])
                part_metrics[pname]["iou"].append(i)
                part_metrics[pname]["prec"].append(pr)
                part_metrics[pname]["rec"].append(rc)

        align[scheme] = {
            "union_vs_gt_face": {
                "iou_med": float(np.median(face_iou)),
                "prec_med": float(np.median(face_prec)),
                "rec_med": float(np.median(face_rec)),
            },
            "median_components_per_region": float(np.median(comps)),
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
        u = align[scheme]["union_vs_gt_face"]
        print(
            f"  {scheme:15s}: union vs GT face IoU={u['iou_med']:.3f} (P={u['prec_med']:.3f}, R={u['rec_med']:.3f}) | "
            f"comps med={align[scheme]['median_components_per_region']:.1f}"
        )
        for p in ("eyes", "nose", "mouth"):
            pm = align[scheme]["parts"][p]
            tag = "" if p in scheme_keys else " [best cluster]"
            print(
                f"    {p:6s}{tag:15s}: IoU={pm['iou_med']:.3f}, Prec={pm['prec_med']:.3f}, "
                f"Rec={pm['rec_med']:.3f} (min {pm['rec_min']:.2f})"
            )

    summary = {
        "n_participants_dev_plus_test": n_all_parts,
        "n_unique_dev_plus_test": int(len(all_dice)),
        "otsu_baseline": {
            "dev": {"n": len(dev_rows), "median_dice": float(np.median([float(r["dice"]) for r in dev_rows])), "p5_dice": float(np.percentile([float(r["dice"]) for r in dev_rows], 5))},
            "test": {"n": len(test_rows), "median_dice": float(np.median([float(r["dice"]) for r in test_rows])), "p5_dice": float(np.percentile([float(r["dice"]) for r in test_rows], 5))},
            "combined": {"n": int(len(all_dice)), "median_dice": float(np.median(all_dice)), "p5_dice": float(np.percentile(all_dice, 5))},
        },
        "test_alignment": align,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
