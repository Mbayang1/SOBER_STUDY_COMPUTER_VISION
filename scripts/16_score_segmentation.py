#!/usr/bin/env python3
"""Step 6b: score automatic face segmentations and intra-rater consistency.

Usage:
  py -3.12 scripts\\16_score_segmentation.py data\\working\\annotation_v2\\private\\annotation_key.csv data\\working\\means_v2 data\\working\\annotation_v2\\masks_dev data\\working\\seg_eval_dev [--split dev]

Reads annotation_key.csv internally to link ann_id -> mean .npy and match
repeat pairs, but NEVER prints participant IDs or sequences so annotation stays
blind. Evaluates:
  1. Human intra-rater ceiling on repeat pairs within the split.
  2. Candidate Otsu and intensity k-means face masks on unique images in the split
     (Dice, IoU, precision, recall, area ratio, symmetric boundary distance,
     HD95, and coverage of manual eye/nose/mouth polygons).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from sklearn.cluster import KMeans

PARTS = ("eye_left_img", "eye_right_img", "nose", "mouth")


def otsu_threshold(img8):
    p = np.bincount(img8.ravel(), minlength=256).astype(float)
    p /= p.sum()
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.nanargmax(sb))


def postprocess(m, open_size=0, close_size=3):
    if open_size > 0:
        m = ndi.binary_opening(m, structure=np.ones((open_size, open_size), bool))
    if close_size > 0:
        m = ndi.binary_closing(m, structure=np.ones((close_size, close_size), bool))
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    return ndi.binary_fill_holes(lab == (1 + int(np.argmax(sizes))))


def kmeans_mask(M, k, top_clusters=1, open_size=0):
    vals = M.ravel()[:, None]
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(vals)
    order = np.argsort(km.cluster_centers_.ravel())
    keep = set(order[-top_clusters:])
    raw = np.isin(km.labels_.reshape(M.shape), list(keep))
    return postprocess(raw, open_size=open_size, close_size=3)


def make_candidates(M):
    img8 = np.clip(np.rint(M), 0, 255).astype(np.int64)
    otsu_raw = img8 > otsu_threshold(img8)

    Ms = ndi.gaussian_filter(M, sigma=1.0)
    img8_s = np.clip(np.rint(Ms), 0, 255).astype(np.int64)
    otsu_s_raw = img8_s > otsu_threshold(img8_s)

    return {
        "otsu_baseline": postprocess(otsu_raw, open_size=0, close_size=3),
        "otsu_open3": postprocess(otsu_raw, open_size=3, close_size=3),
        "otsu_open5": postprocess(otsu_raw, open_size=5, close_size=3),
        "otsu_gauss1_open3": postprocess(otsu_s_raw, open_size=3, close_size=3),
        "kmeans_k2": kmeans_mask(M, k=2, top_clusters=1, open_size=0),
        "kmeans_k2_open3": kmeans_mask(M, k=2, top_clusters=1, open_size=3),
        "kmeans_k3_top1": kmeans_mask(M, k=3, top_clusters=1, open_size=0),
        "kmeans_k3_top2": kmeans_mask(M, k=3, top_clusters=2, open_size=0),
        "kmeans_k3_top2_open3": kmeans_mask(M, k=3, top_clusters=2, open_size=3),
    }


def boundary_metrics(a, b):
    if not a.any() or not b.any():
        return float("nan"), float("nan")
    s4 = ndi.generate_binary_structure(2, 1)
    sa = a & ~ndi.binary_erosion(a, structure=s4, border_value=0)
    sb = b & ~ndi.binary_erosion(b, structure=s4, border_value=0)
    d_ab = ndi.distance_transform_edt(~sb)[sa]
    d_ba = ndi.distance_transform_edt(~sa)[sb]
    both = np.concatenate([d_ab, d_ba])
    return float(both.mean()), float(np.percentile(both, 95))


def score_pair(pred, gt):
    inter = int((pred & gt).sum())
    p_sum, g_sum = int(pred.sum()), int(gt.sum())
    union = int((pred | gt).sum())
    dice = 2.0 * inter / (p_sum + g_sum) if (p_sum + g_sum) else 1.0
    iou = inter / union if union else 1.0
    prec = inter / p_sum if p_sum else 0.0
    rec = inter / g_sum if g_sum else 0.0
    area_ratio = p_sum / g_sum if g_sum else float("nan")
    mean_bd, hd95 = boundary_metrics(pred, gt)
    return dict(
        dice=float(dice),
        iou=float(iou),
        precision=float(prec),
        recall=float(rec),
        area_ratio=float(area_ratio),
        mean_bd=mean_bd,
        hd95=hd95,
    )


def summarize(vals):
    arr = np.array(vals, float)
    return dict(
        median=float(np.nanmedian(arr)),
        q25=float(np.nanpercentile(arr, 25)),
        q75=float(np.nanpercentile(arr, 75)),
        mean=float(np.nanmean(arr)),
        std=float(np.nanstd(arr)),
        min=float(np.nanmin(arr)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key_csv")
    ap.add_argument("means_root")
    ap.add_argument("masks_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if a.split == "test" and not a.allow_test:
        sys.exit("Refusing to score test split without --allow-test (freeze method on dev first).")

    out_dir = Path(a.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not a.overwrite:
        sys.exit(f"Refusing to write into non-empty folder (use --overwrite): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    masks_dir = Path(a.masks_dir)
    means_root = Path(a.means_root)
    landmarks = json.loads((masks_dir / "landmarks.json").read_text(encoding="utf-8"))

    rows = [r for r in csv.DictReader(open(a.key_csv, newline="")) if r["split"] == a.split]
    available = [r for r in rows if (masks_dir / f"{r['ann_id']}.npz").exists()]
    print(f"Split '{a.split}': {len(available)}/{len(rows)} masks present")

    # 1. Intra-rater repeat pairs (blinded: no participant/sequence printed)
    by_ps = {}
    for r in available:
        by_ps.setdefault((r["participant"], int(r["sequence"])), []).append(r)

    repeat_pairs = []
    for (_, _), grp in sorted(by_ps.items()):
        if len(grp) >= 2:
            orig = [g for g in grp if int(g["is_repeat"]) == 0]
            reps = [g for g in grp if int(g["is_repeat"]) == 1]
            if orig and reps:
                for rp in reps:
                    repeat_pairs.append((orig[0]["ann_id"], rp["ann_id"]))

    human_summary = {}
    print(f"\n=== [1] Human intra-rater consistency ({len(repeat_pairs)} repeat pairs in '{a.split}') ===")
    if repeat_pairs:
        face_scores = []
        part_scores = {p: {"dice": [], "iou": [], "centroid_dist": []} for p in PARTS}
        for i, (id1, id2) in enumerate(repeat_pairs, 1):
            m1 = np.load(masks_dir / f"{id1}.npz")
            m2 = np.load(masks_dir / f"{id2}.npz")
            fs = score_pair(m2["face"], m1["face"])
            face_scores.append(fs)
            for p in PARTS:
                ps = score_pair(m2[p], m1[p])
                c1 = np.array(landmarks[id1]["parts"][p]["centroid_xy"])
                c2 = np.array(landmarks[id2]["parts"][p]["centroid_xy"])
                part_scores[p]["dice"].append(ps["dice"])
                part_scores[p]["iou"].append(ps["iou"])
                part_scores[p]["centroid_dist"].append(float(np.linalg.norm(c2 - c1)))
            print(
                f"  pair {i} ({id1} vs {id2}): face Dice {fs['dice']:.3f}, IoU {fs['iou']:.3f}, "
                f"mean_bd {fs['mean_bd']:.2f}px, HD95 {fs['hd95']:.2f}px"
            )
        human_summary["n_pairs"] = len(repeat_pairs)
        human_summary["face"] = {k: summarize([s[k] for s in face_scores]) for k in face_scores[0]}
        human_summary["parts"] = {
            p: {m: summarize(vals) for m, vals in d.items()} for p, d in part_scores.items()
        }
        print(
            f"  FACE median: Dice {human_summary['face']['dice']['median']:.3f}, "
            f"IoU {human_summary['face']['iou']['median']:.3f}, "
            f"mean_bd {human_summary['face']['mean_bd']['median']:.2f}px, "
            f"HD95 {human_summary['face']['hd95']['median']:.2f}px"
        )
        for p in PARTS:
            print(
                f"  {p:14s} median: Dice {human_summary['parts'][p]['dice']['median']:.3f}, "
                f"IoU {human_summary['parts'][p]['iou']['median']:.3f}, "
                f"centroid dist {human_summary['parts'][p]['centroid_dist']['median']:.2f}px"
            )

    # 2. Automatic segmentation vs manual face masks on unique images (is_repeat == 0)
    unique_rows = [r for r in available if int(r["is_repeat"]) == 0]
    print(f"\n=== [2] Automatic face masks vs manual ground truth ({len(unique_rows)} unique images in '{a.split}') ===")

    per_method = {}
    csv_rows = []
    for r in unique_rows:
        ann_id = r["ann_id"]
        M = np.load(means_root / r["mean_file"]).astype(np.float64)
        gt_npz = np.load(masks_dir / f"{ann_id}.npz")
        gt_face = gt_npz["face"]
        cands = make_candidates(M)
        for method, pred in cands.items():
            sc = score_pair(pred, gt_face)
            sc["touches_border"] = int(pred[0].any() or pred[-1].any() or pred[:, 0].any() or pred[:, -1].any())
            for p in PARTS:
                pm = gt_npz[p]
                sc[f"cov_{p}"] = float((pred & pm).sum() / pm.sum()) if pm.any() else float("nan")
            sc["cov_min_part"] = float(min(sc[f"cov_{p}"] for p in PARTS))
            per_method.setdefault(method, []).append((ann_id, sc))
            csv_rows.append({"ann_id": ann_id, "method": method, **sc})

    method_summary = {}
    header = (
        f"  {'method':22s} {'Dice':>11s} {'IoU':>11s} {'Prec':>6s} {'Rec':>6s} "
        f"{'AreaR':>6s} {'MeanBD':>7s} {'HD95':>6s} {'PartCov':>8s} {'Border':>6s}"
    )
    print(header)
    for method, items in sorted(
        per_method.items(),
        key=lambda kv: np.median([x[1]["dice"] for x in kv[1]]),
        reverse=True,
    ):
        scs = [x[1] for x in items]
        summ = {k: summarize([s[k] for s in scs]) for k in scs[0]}
        method_summary[method] = summ
        print(
            f"  {method:22s} "
            f"{summ['dice']['median']:.3f} [{summ['dice']['min']:.2f}] "
            f"{summ['iou']['median']:.3f} [{summ['iou']['min']:.2f}] "
            f"{summ['precision']['median']:.3f}  "
            f"{summ['recall']['median']:.3f}  "
            f"{summ['area_ratio']['median']:.2f}   "
            f"{summ['mean_bd']['median']:5.2f}px "
            f"{summ['hd95']['median']:5.1f}px "
            f"{summ['cov_min_part']['median']:.3f}    "
            f"{int(sum(s['touches_border'] for s in scs)):2d}/{len(scs)}"
        )

    best_method = max(method_summary, key=lambda m: method_summary[m]["dice"]["median"])
    print(f"\n  Lowest-Dice images for top method ({best_method}):")
    worst = sorted(per_method[best_method], key=lambda x: x[1]["dice"])[:6]
    for ann_id, sc in worst:
        flags = [k for k, v in landmarks[ann_id]["flags"].items() if v]
        print(
            f"    {ann_id}: Dice {sc['dice']:.3f}, IoU {sc['iou']:.3f}, "
            f"Prec {sc['precision']:.3f}, Rec {sc['recall']:.3f}, AreaR {sc['area_ratio']:.2f}, "
            f"minPartCov {sc['cov_min_part']:.3f}, flags={flags or 'none'}"
        )

    out_csv = out_dir / "per_image_scores.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)

    out_json = out_dir / "scores.json"
    out_json.write_text(
        json.dumps(
            {
                "split": a.split,
                "n_unique": len(unique_rows),
                "human_intra_rater": human_summary,
                "methods": method_summary,
                "best_method_by_median_dice": best_method,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {out_csv} and {out_json}")


if __name__ == "__main__":
    main()
