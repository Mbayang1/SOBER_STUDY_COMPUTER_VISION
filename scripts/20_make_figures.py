#!/usr/bin/env python3
"""Step 7: generate strictly non-biometric summary figures for the write-up.

Usage:
  py -3.12 scripts\\20_make_figures.py

Reads only aggregate JSON/CSV results (never images, masks, or raw TIFFs) and
writes 4 figures to figures/.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def fig1_parcellation_schematic(out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0))
    colors = {
        "forehead": "#4C72B0",
        "eyes": "#DD8452",
        "nose": "#55A868",
        "cheeks": "#C44E52",
        "mouth": "#8172B3",
    }

    # Panel A: Legacy fixed-frame overlapping zones
    ax = axes[0]
    ax.set_xlim(0, 1); ax.set_ylim(1, 0); ax.set_aspect("equal")
    oval = patches.Ellipse((0.5, 0.5), 0.58, 0.84, facecolor="#F0F0F0", edgecolor="#444", lw=1.5)
    ax.add_patch(oval)
    old_specs = [
        ("forehead", [(0.20, 0.80, 0.03, 0.30)]),
        ("eyes", [(0.13, 0.87, 0.23, 0.45)]),
        ("nose", [(0.37, 0.63, 0.34, 0.70)]),
        ("cheeks", [(0.05, 0.43, 0.38, 0.74), (0.57, 0.95, 0.38, 0.74)]),
    ]
    for name, boxes in old_specs:
        for i, (x0, x1, y0, y1) in enumerate(boxes):
            rect = patches.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                     facecolor=colors[name], edgecolor=colors[name],
                                     alpha=0.32, lw=1.4, label=name if i == 0 else None)
            ax.add_patch(rect)
    ax.set_title("A. Legacy Fixed Zones\n(33.6% median overlap)")
    ax.set_xlabel("Image x (normalized)")
    ax.set_ylabel("Image y (normalized)")
    ax.legend(loc="lower center", ncol=2, fontsize=8, frameon=True)

    # Panel B & C: Mask-relative anat_4_classic and anat_5 on synthetic oval
    for ax, title, include_mouth in (
        (axes[1], "B. Non-Overlapping anat_4_classic\n(0% overlap, mask-relative)", False),
        (axes[2], "C. Non-Overlapping anat_5\n(0% overlap, adds mouth)", True),
    ):
        ax.set_xlim(-0.6, 0.6); ax.set_ylim(1.02, -0.02); ax.set_aspect("equal")
        # Draw synthetic mask-relative oval: |u| <= 0.46, v in [0.03, 0.90]
        yy, xx = np.mgrid[0:300, 0:300]
        u = (xx / 299.0) * 1.2 - 0.6
        v = (yy / 299.0) * 1.04 - 0.02
        oval_mask = ((u / 0.46) ** 2 + ((v - 0.465) / 0.435) ** 2) <= 1.0
        core = oval_mask & (np.abs(u) <= 0.46) & (v >= 0.03) & (v <= 0.90)

        rgba = np.ones((300, 300, 4), float)
        rgba[..., :3] = 0.96
        regs = {
            "forehead": core & (v < 0.32),
            "eyes": core & (v >= 0.32) & (v < 0.48) & (np.abs(u) >= 0.14),
            "nose": core & (v >= 0.32) & (v < 0.63) & (np.abs(u) < 0.14),
        }
        if include_mouth:
            mouth = core & (v >= 0.63) & (v < 0.90) & (np.abs(u) < 0.22)
            regs["cheeks"] = core & (v >= 0.48) & (v < 0.90) & ~regs["nose"] & ~mouth
            regs["mouth"] = mouth
        else:
            regs["cheeks"] = core & (v >= 0.48) & (v < 0.80) & (np.abs(u) >= 0.14)

        for name, m in regs.items():
            rgb = matplotlib.colors.to_rgb(colors[name])
            rgba[m, :3] = rgb
            rgba[m, 3] = 0.72
        ax.imshow(rgba, extent=[-0.6, 0.6, 1.02, -0.02], aspect="equal")
        # Outline synthetic head silhouette
        ov_patch = patches.Ellipse((0.0, 0.465), 0.92, 0.87, fill=False, edgecolor="#333", lw=1.4, ls="--")
        ax.add_patch(ov_patch)
        ax.set_title(title)
        ax.set_xlabel("u = (x - midline) / face width")
        if include_mouth:
            handles = [patches.Patch(color=colors[k], alpha=0.72, label=k) for k in ("forehead", "eyes", "nose", "cheeks", "mouth")]
            ax.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5, frameon=True)

    fig.suptitle("Facial Region Parcellation Design (Synthetic Schematic, Non-Biometric)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_parcellation_schematic.png", bbox_inches="tight")
    plt.close(fig)


def fig2_segmentation_validation(out_dir):
    scores = json.loads(Path("data/working/seg_eval_dev/scores.json").read_text())
    rows = list(csv.DictReader(open("data/working/seg_eval_dev/per_image_scores.csv", newline="")))

    methods = ["kmeans_k3_top1", "otsu_baseline", "kmeans_k2", "otsu_open3", "kmeans_k3_top2"]
    labels = ["k-means (k=3, top1)", "Otsu (frozen)", "k-means (k=2)", "Otsu + open3", "k-means (k=3, top2)"]

    dice_data = [[float(r["dice"]) for r in rows if r["method"] == m] for m in methods]
    cov_data = [[float(r["cov_min_part"]) for r in rows if r["method"] == m] for m in methods]
    human_dice = scores["human_intra_rater"]["face"]["dice"]["median"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)

    ax = axes[0]
    bp = ax.boxplot(dice_data, vert=False, patch_artist=True, widths=0.55,
                    medianprops=dict(color="#111", lw=1.8),
                    whiskerprops=dict(color="#555"), capprops=dict(color="#555"))
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("#2ca02c" if methods[i] == "otsu_baseline" else "#8da0cb")
        patch.set_alpha(0.75)
    ax.axvline(human_dice, color="#d62728", ls="--", lw=1.5, label=f"Human repeat ceiling (med {human_dice:.3f})")
    ax.set_yticks(range(1, len(labels) + 1))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Dice Similarity vs. Manual Face Mask")
    ax.set_title("A. Face Mask Agreement (dev, n=36)")
    ax.set_xlim(0.55, 1.01)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8.5, frameon=True)

    ax = axes[1]
    means = [np.mean(c) for c in cov_data]
    mins = [np.min(c) for c in cov_data]
    y = np.arange(1, len(labels) + 1)
    ax.barh(y - 0.16, means, height=0.30, color="#4C72B0", alpha=0.85, label="Mean min-part coverage")
    ax.barh(y + 0.16, mins, height=0.30, color="#DD8452", alpha=0.85, label="Worst-image min-part coverage")
    ax.axvline(1.0, color="#333", ls=":", lw=1.0)
    ax.set_xlabel("Fraction of Manual Eyes/Nose/Mouth Inside Mask")
    ax.set_title("B. Landmark Polygon Containment")
    ax.set_xlim(0.0, 1.08)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.5, frameon=True)

    fig.suptitle("Development-Set Segmentation Validation Against Manual Polygons", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_segmentation_validation.png", bbox_inches="tight")
    plt.close(fig)


def fig3_classification_vs_controls(out_dir):
    res_p = json.loads(Path("data/working/final_classification_v2/results_primary.json").read_text())
    res_a = json.loads(Path("data/working/final_classification_v2/results_sensA.json").read_text())
    res_b = json.loads(Path("data/working/final_classification_v2/results_sensB.json").read_text())

    items = [
        ("anat_4_classic_rel", "anat_4_classic (rel)"),
        ("anat_4_classic_abs", "anat_4_classic (abs)"),
        ("anat_5_abs", "anat_5 (abs)"),
        ("anat_6_jaw_abs", "anat_6_jaw (abs)"),
        ("old_zones_abs", "old_zones (abs, overlapping)"),
        ("kmeans_int5_rel", "kmeans_int5 (rel)"),
        ("CONTROL_whole_image", "CONTROL: whole_image"),
        ("CONTROL_background", "CONTROL: background"),
        ("CONTROL_corners", "CONTROL: corners"),
        ("CONTROL_sharpness", "CONTROL: sharpness"),
        ("CONTROL_mask_geometry", "CONTROL: mask_geometry"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Forest plot (LOPO + GKF5 on primary)
    ax = axes[0]
    y = np.arange(len(items))
    for i, (key, _) in enumerate(items):
        m_l = res_p["lopo"][key]
        m_5 = res_p["gkf5"][key]
        is_ctrl = key.startswith("CONTROL_")
        col_l = "#7f7f7f" if is_ctrl else ("#1b9e77" if "anat_4" in key else "#386cb0")
        if key == "kmeans_int5_rel":
            col_l = "#d95f02"
        ax.errorbar(m_l["auc"], i - 0.14,
                    xerr=[[m_l["auc"] - m_l["auc_ci"][0]], [m_l["auc_ci"][1] - m_l["auc"]]],
                    fmt="o", color=col_l, capsize=3, ms=5.5, label="LOPO AUC (95% CI)" if i == 0 else None)
        ax.plot(m_5["auc"], i + 0.16, "s", color=col_l, alpha=0.55, ms=4.8,
                label="5-fold GKF AUC" if i == 0 else None)

    best_l = res_p["lopo"]["CONTROL_whole_image"]["auc"]
    ax.axvline(0.5, color="#999", ls=":", lw=1.0)
    ax.axvline(best_l, color="#d62728", ls="--", lw=1.2, label=f"Best control LOPO ({best_l:.3f})")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in items])
    ax.invert_yaxis()
    ax.set_xlim(0.35, 0.88)
    ax.set_xlabel("Out-of-Sample ROC AUC (Participant-Grouped)")
    ax.set_title("A. Primary Cohort (N=35): Regions vs. Controls")
    ax.legend(loc="upper left", fontsize=8, frameon=True)

    # Right: Per-sequence curves + cohorts
    ax = axes[1]
    xs = [2, 3, 4]
    ax.plot(xs, res_p["per_sequence"]["anat_4_classic_rel"], "o-", color="#1b9e77", lw=2, label="primary (N=35): anat_4_classic_rel")
    ax.plot(xs, res_a["per_sequence"]["anat_4_classic_rel"], "s--", color="#2b8cbe", lw=1.6, label="sensA (N=39): anat_4_classic_rel")
    ax.plot(xs, res_b["per_sequence"]["anat_4_classic_abs"], "^-.", color="#08519c", lw=1.6, label="sensB (N=34): anat_4_classic_abs")
    ax.plot(xs, res_p["per_sequence"]["CONTROL_whole_image"], "d:", color="#d62728", lw=1.6, label="primary: CONTROL_whole_image")
    ax.plot(xs, res_p["per_sequence"]["kmeans_int5_rel"], "x:", color="#d95f02", lw=1.5, label="primary: kmeans_int5_rel")
    ax.axhline(0.5, color="#999", ls=":", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["seq 1 vs 2\n(~20 min)", "seq 1 vs 3\n(~50 min)", "seq 1 vs 4\n(~80 min)"])
    ax.set_ylim(0.40, 0.82)
    ax.set_ylabel("5-fold GroupKFold AUC")
    ax.set_title("B. Per-Sequence AUC & Sensitivity Cohorts")
    ax.legend(loc="lower right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_classification_vs_controls.png", bbox_inches="tight")
    plt.close(fig)


def fig4_region_importance(out_dir):
    ri = json.loads(Path("data/working/region_importance_v2/region_importance.json").read_text())["primary"]
    ctrl_l = ri["ctrl_whole_aucl"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))

    # Panel A: Single-region LOPO AUC (anat_5 rel)
    ax = axes[0]
    regs5 = ["eyes", "nose", "mouth", "cheeks", "forehead"]
    aucs = [ri["parcellations"]["anat_5"]["rel"]["regions"][r]["single_lopo"] for r in regs5]
    cis = [ri["parcellations"]["anat_5"]["rel"]["regions"][r]["single_delta_vs_ctrl_lopo"][1] for r in regs5]
    cols = ["#d95f02" if r in ("eyes", "nose") else "#8da0cb" for r in regs5]
    y = np.arange(len(regs5))
    ax.barh(y, aucs, color=cols, alpha=0.88, height=0.55)
    ax.axvline(ctrl_l, color="#d62728", ls="--", lw=1.3, label=f"Whole-image ctrl ({ctrl_l:.3f})")
    ax.axvline(0.5, color="#999", ls=":", lw=1.0)
    for i, a in enumerate(aucs):
        if abs(a - ctrl_l) < 0.03:
            ax.text(a - 0.008, i, f"{a:.3f}", va="center", ha="right", color="white", fontweight="bold", fontsize=8.5)
        else:
            ax.text(a + 0.008, i, f"{a:.3f}", va="center", ha="left", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(regs5); ax.invert_yaxis()
    ax.set_xlim(0.45, 0.79)
    ax.set_xlabel("Single-Region LOPO AUC")
    ax.set_title("A. Single-Region Performance\n(anat_5 rel, N=35)")
    ax.legend(loc="lower right", fontsize=8)

    # Panel B: LORO & Group Permutation Importance across anat_4_classic & anat_5
    ax = axes[1]
    regs4 = ["eyes", "nose", "cheeks", "forehead"]
    loro4 = [ri["parcellations"]["anat_4_classic"]["rel"]["regions"][r]["loro_drop_lopo"] for r in regs4]
    perm4 = [ri["parcellations"]["anat_4_classic"]["rel"]["regions"][r]["perm_drop_lopo"] for r in regs4]
    loro5 = [ri["parcellations"]["anat_5"]["rel"]["regions"][r]["loro_drop_lopo"] for r in regs4]
    y4 = np.arange(len(regs4))
    ax.barh(y4 - 0.20, perm4, height=0.20, color="#1b9e77", label="Group perm drop (anat_4)")
    ax.barh(y4 + 0.00, loro4, height=0.20, color="#386cb0", label="LORO drop (anat_4)")
    ax.barh(y4 + 0.20, loro5, height=0.20, color="#7570b3", label="LORO drop (anat_5)")
    ax.axvline(0.0, color="#333", lw=1.0)
    ax.set_yticks(y4); ax.set_yticklabels(regs4); ax.invert_yaxis()
    ax.set_xlabel("LOPO AUC Drop When Removed / Permuted")
    ax.set_title("B. Region Importance\n(LORO & Group Permutation)")
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel C: Paired baseline vs post shift (rel_p50 and rel_std)
    ax = axes[2]
    med_diffs = [ri["paired_direction_anat5"][r]["p50"]["median_diff"] for r in regs5]
    p_vals = [ri["paired_direction_anat5"][r]["p50"]["wilcoxon_p"] for r in regs5]
    bar_cols = ["#e7298a" if p < 0.01 else ("#66a61e" if p < 0.05 else "#bdbdbd") for p in p_vals]
    ax.barh(y, med_diffs, color=bar_cols, height=0.55)
    ax.axvline(0.0, color="#333", lw=1.0)
    for i, (d, p) in enumerate(zip(med_diffs, p_vals)):
        star = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        xpos = d + 0.35 if d >= 0 else d - 0.35
        ha = "left" if d >= 0 else "right"
        ax.text(xpos, i, f"{d:+.1f} ({star})", va="center", ha=ha, fontsize=8.2)
    ax.set_yticks(y); ax.set_yticklabels(regs5); ax.invert_yaxis()
    ax.set_xlim(-9.5, 10.5)
    ax.set_xlabel("Median Paired Shift (post - baseline, rel_p50)")
    ax.set_title("C. Paired Thermal Shift\n(Region - Face Median, N=35)")

    fig.suptitle("Region Importance & Direction of Post-Drinking Change", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_region_importance.png", bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)
    fig1_parcellation_schematic(out_dir)
    fig2_segmentation_validation(out_dir)
    fig3_classification_vs_controls(out_dir)
    fig4_region_importance(out_dir)
    print(f"Saved 4 non-biometric figures in {out_dir}")


if __name__ == "__main__":
    main()
