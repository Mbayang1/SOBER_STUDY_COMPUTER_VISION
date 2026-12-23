
#!/usr/bin/env python3
"""Standalone non-app live walkthrough demo for one held-out participant.

Usage:
  py -3.12 scripts\22_live_walkthrough_demo.py S01
  py -3.12 scripts\22_live_walkthrough_demo.py S05 --scheme anat_5 --seq-post 4
  py -3.12 scripts\22_live_walkthrough_demo.py S01 --privacy --no-show
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from regions_lib import otsu_mask, parcellate  # noqa: E402

ROOT = SCRIPTS_DIR.parent
MEANS_ROOT = ROOT / "data" / "working" / "means_v2"
INDEX_CSV = MEANS_ROOT / "means_index.csv"
FEATURES_CSV = ROOT / "data" / "working" / "final_classification_v2" / "all_features.csv"
DEFAULT_OUT_DIR = ROOT / "data" / "working" / "demo_walkthroughs"

S5 = ["mean", "std", "p10", "p50", "p90"]
PARC_REGIONS = {
    "anat_4_classic": ["forehead", "eyes", "nose", "cheeks"],
    "anat_5": ["forehead", "eyes", "nose", "cheeks", "mouth"],
}
KMEANS_BANDS = ["c0_coldest", "c1_cool", "c2_mid", "c3_warm", "c4_hottest"]
REG_COLORS = {
    "forehead": (0.30, 0.45, 0.69),
    "eyes": (0.87, 0.52, 0.32),
    "nose": (0.33, 0.66, 0.41),
    "cheeks": (0.77, 0.31, 0.32),
    "mouth": (0.51, 0.45, 0.70),
}


def normalize_pid(raw: str) -> str:
    s = raw.strip().upper()
    if s.isdigit():
        return f"S{int(s):02d}"
    if s.startswith("S") and s[1:].isdigit():
        return f"S{int(s[1:]):02d}"
    return s


def fit_lopo_model(feat_map, pool_parts, target_pid, cols):
    train_rows = [feat_map[(p, q)] for p in pool_parts if p != target_pid for q in (1, 2, 3, 4)]
    test_rows = [feat_map[(target_pid, q)] for q in (1, 2, 3, 4)]

    X_tr = np.array([[r[c] for c in cols] for r in train_rows], float)
    y_tr = np.array([int(r["sequence"] > 1) for r in train_rows], int)
    X_te = np.array([[r[c] for c in cols] for r in test_rows], float)

    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=0),
    )
    pipe.fit(X_tr, y_tr)
    probs = pipe.predict_proba(X_te)[:, 1]
    scores = pipe.decision_function(X_te)

    X_imp = pipe.named_steps["simpleimputer"].transform(X_te)
    X_std = pipe.named_steps["standardscaler"].transform(X_imp)
    coefs = pipe.named_steps["logisticregression"].coef_[0]
    contrib_mat = X_std * coefs[None, :]
    return probs, scores, contrib_mat


def main():
    ap = argparse.ArgumentParser(description="1-page live pipeline demo for one unseen participant.")
    ap.add_argument("participant", nargs="?", default="S01", help="Participant ID (e.g., S01)")
    ap.add_argument("--scheme", choices=("anat_4_classic", "anat_5"), default="anat_4_classic")
    ap.add_argument("--seq-post", type=int, choices=(2, 3, 4), default=4, help="Post-drinking session to display")
    ap.add_argument("--privacy", action="store_true", help="Hide biometric faces and use schematic panels")
    ap.add_argument("--no-show", action="store_true", help="Save PNG without opening window")
    ap.add_argument("--out", help="Optional custom output PNG path")
    a = ap.parse_args()

    import matplotlib
    if a.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    pid = normalize_pid(a.participant)
    idx_rows = list(csv.DictReader(open(INDEX_CSV, newline="")))
    idx_map = {(r["participant"], int(r["sequence"])): r for r in idx_rows}

    feat_map = {}
    for r in csv.DictReader(open(FEATURES_CSV, newline="")):
        parsed = {k: (r[k] if k == "participant" else (int(r[k]) if k == "sequence" else float(r[k]))) for k in r}
        feat_map[(parsed["participant"], parsed["sequence"])] = parsed

    all_parts = sorted({r["participant"] for r in idx_rows})
    if pid not in all_parts:
        sys.exit(f"Unknown participant '{pid}'. Available: {', '.join(all_parts)}")

    in_primary = int(idx_map[(pid, 1)]["in_primary"]) == 1
    cohort_label = "Primary (N=35)" if in_primary else "Sensitivity A (N=39, harmonised)"
    pool_parts = [p for p in all_parts if (int(idx_map[(p, 1)]["in_primary"]) == 1 if in_primary else True)]

    # Load baseline and chosen post temporal means
    M1 = np.load(MEANS_ROOT / idx_map[(pid, 1)]["file"]).astype(np.float64)
    Mp = np.load(MEANS_ROOT / idx_map[(pid, a.seq_post)]["file"]).astype(np.float64)
    om1, omp = otsu_mask(M1), otsu_mask(Mp)
    regs_p = parcellate(Mp, a.scheme, om=omp)

    # Strictly out-of-sample Leave-One-Subject-Out inference
    anat_cols = [f"{a.scheme}__rel_{reg}_{st}" for reg in PARC_REGIONS[a.scheme] for st in S5]
    ctrl_cols = [f"ctrl__whole_{st}" for st in S5]
    km_cols = [f"kmeans_int5__rel_{b}_{st}" for b in KMEANS_BANDS for st in S5]

    p_anat, s_anat, contrib_anat = fit_lopo_model(feat_map, pool_parts, pid, anat_cols)
    p_ctrl, s_ctrl, _ = fit_lopo_model(feat_map, pool_parts, pid, ctrl_cols)
    p_km, s_km, _ = fit_lopo_model(feat_map, pool_parts, pid, km_cols)

    # Per-region shifts and log-odds contributions for seq_post vs seq 1
    f1, fp = feat_map[(pid, 1)], feat_map[(pid, a.seq_post)]
    regions = PARC_REGIONS[a.scheme]
    reg_diffs, reg_std_diffs, reg_contribs = [], [], []
    post_idx = a.seq_post - 1  # 0-based in (seq1, seq2, seq3, seq4)
    for r in regions:
        reg_diffs.append(fp[f"{a.scheme}__rel_{r}_p50"] - f1[f"{a.scheme}__rel_{r}_p50"])
        reg_std_diffs.append(fp[f"{a.scheme}__rel_{r}_std"] - f1[f"{a.scheme}__rel_{r}_std"])
        r_idx = [j for j, c in enumerate(anat_cols) if f"_rel_{r}_" in c]
        reg_contribs.append(float(contrib_anat[post_idx, r_idx].sum()))

    # ---------------- Terminal Live Walkthrough ----------------
    print("=" * 74)
    print(f"LIVE PIPELINE DEMO — HELD-OUT PARTICIPANT {pid} ({cohort_label})")
    print("=" * 74)
    print(f"[1] Input: 4 cropped temporal means (122x160, 0-247 auto-ranged scale)")
    print(f"    Baseline (Seq 1) Otsu mask area: {om1.mean()*100:5.1f}% | "
          f"Post (Seq {a.seq_post}) area: {omp.mean()*100:5.1f}%")
    print(f"[2] Parcellation: {a.scheme} ({len(regions)} mutually exclusive regions, 0.0% overlap)")
    print(f"[3] Within-subject shift (Seq {a.seq_post} minus Seq 1) & LOPO log-odds contribution:")
    print(f"    {'Region':10s} {'rel_p50 (S1 -> S'+str(a.seq_post)+')':>20s} {'Delta p50':>10s} {'Delta std':>10s} {'LOPO Contrib':>13s}")
    for r, dp, ds, lc in zip(regions, reg_diffs, reg_std_diffs, reg_contribs):
        v1 = f1[f"{a.scheme}__rel_{r}_p50"]
        vp = fp[f"{a.scheme}__rel_{r}_p50"]
        print(f"    {r:10s} {v1:7.2f} -> {vp:7.2f}      {dp:+10.2f} {ds:+10.3f} {lc:+13.3f}")

    print(f"\n[4] Strictly Out-of-Sample Predictions (trained on {len(pool_parts)-1} OTHER subjects):")
    print(f"    {'Session':18s} {'Anatomical P(post)':>18s} {'Whole-Image Ctrl':>18s} {'Intensity k-Means':>18s}")
    for q in (1, 2, 3, 4):
        lbl = "Seq 1 (Baseline)" if q == 1 else f"Seq {q} (Post)"
        i = q - 1
        print(f"    {lbl:18s} {p_anat[i]:18.3f} {p_ctrl[i]:18.3f} {p_km[i]:18.3f}")
    rank_ok = sum(p_anat[i] > p_anat[0] for i in (1, 2, 3))
    print(f"    Within-subject ordering (Post > Baseline): {rank_ok}/3 post sessions ranked above Seq 1")
    print("=" * 74)

    # ---------------- 1-Page Visual Walkthrough ----------------
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.4))

    if a.privacy:
        # Non-biometric schematic panels
        ax = axes[0, 0]
        ax.axis("off")
        ax.set_title(f"1. Baseline Input (Seq 1)\n[Privacy Mode: Face Hidden]")
        ax.text(
            0.5, 0.5,
            f"Participant {pid} — Session 1\n"
            f"Resolution: 122 x 160 temporal mean\n"
            f"Otsu mask coverage: {om1.mean()*100:.1f}%\n"
            f"Whole-frame SD: {f1['ctrl__whole_std']:.2f}",
            ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#94a3b8"),
        )

        ax = axes[0, 1]
        ax.axis("off")
        ax.set_title(f"2. Post-Drinking Input (Seq {a.seq_post})\n[Privacy Mode: Face Hidden]")
        ax.text(
            0.5, 0.5,
            f"Participant {pid} — Session {a.seq_post}\n"
            f"Resolution: 122 x 160 temporal mean\n"
            f"Otsu mask coverage: {omp.mean()*100:.1f}%\n"
            f"Whole-frame SD: {fp['ctrl__whole_std']:.2f}",
            ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f0fdfa", edgecolor="#0f766e"),
        )

        ax = axes[0, 2]
        ax.set_xlim(-0.6, 0.6); ax.set_ylim(1.02, -0.02); ax.set_aspect("equal")
        yy, xx = np.mgrid[0:240, 0:240]
        u = (xx / 239.0) * 1.2 - 0.6
        v = (yy / 239.0) * 1.04 - 0.02
        oval = ((u / 0.46) ** 2 + ((v - 0.465) / 0.435) ** 2) <= 1.0
        core = oval & (np.abs(u) <= 0.46) & (v >= 0.03) & (v <= 0.90)
        syn = {
            "forehead": core & (v < 0.32),
            "eyes": core & (v >= 0.32) & (v < 0.48) & (np.abs(u) >= 0.14),
            "nose": core & (v >= 0.32) & (v < 0.63) & (np.abs(u) < 0.14),
        }
        if a.scheme == "anat_5":
            mouth = core & (v >= 0.63) & (v < 0.90) & (np.abs(u) < 0.22)
            syn["cheeks"] = core & (v >= 0.48) & (v < 0.90) & ~syn["nose"] & ~mouth
            syn["mouth"] = mouth
        else:
            syn["cheeks"] = core & (v >= 0.48) & (v < 0.80) & (np.abs(u) >= 0.14)
        canvas = np.full((240, 240), np.nan)
        for rname, dp in zip(regions, reg_diffs):
            canvas[syn[rname]] = dp
        im = ax.imshow(canvas, cmap="coolwarm", vmin=-15, vmax=15, extent=[-0.6, 0.6, 1.02, -0.02], aspect="equal")
        ax.add_patch(patches.Ellipse((0.0, 0.465), 0.92, 0.87, fill=False, edgecolor="#333", lw=1.2, ls="--"))
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Delta rel_p50")
        ax.set_title(f"3. Schematic Thermal Shift\n({a.scheme}, 0% overlap)")
    else:
        # Local thermal images + frozen Otsu contour + parcellation overlay
        ax = axes[0, 0]
        im1 = ax.imshow(M1, cmap="inferno", vmin=0, vmax=247)
        ax.contour(om1.astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.8)
        ax.set_title("1. Baseline (Session 1)\nThermal Mean + Frozen Otsu Mask")
        ax.axis("off")

        ax = axes[0, 1]
        imp = ax.imshow(Mp, cmap="inferno", vmin=0, vmax=247)
        ax.contour(omp.astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.8)
        plt.colorbar(imp, ax=ax, fraction=0.046, pad=0.04, label="Auto-ranged (0-247)")
        ax.set_title(f"2. Post-Drinking (Session {a.seq_post})\nThermal Mean + Frozen Otsu Mask")
        ax.axis("off")

        ax = axes[0, 2]
        overlay = np.repeat((np.clip(Mp / 247.0, 0, 1))[..., None], 3, axis=2) * 0.60
        for rname, rmask in regs_p.items():
            overlay[rmask] = 0.42 * overlay[rmask] + 0.58 * np.array(REG_COLORS[rname])
        ax.imshow(overlay)
        handles = [patches.Patch(color=REG_COLORS[r], label=r) for r in regions]
        ax.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, framealpha=0.88)
        ax.set_title(f"3. Mask-Relative Parcellation\n({a.scheme}, 0.0% overlap)")
        ax.axis("off")

    # Panel (1,0): Regional relative shift bar chart
    ax = axes[1, 0]
    y = np.arange(len(regions))
    bar_cols = ["#dc2626" if v >= 0 else "#2563eb" for v in reg_diffs]
    ax.barh(y, reg_diffs, color=bar_cols, alpha=0.85, height=0.55)
    ax.axvline(0.0, color="#334155", lw=1.0)
    pad = max(max(abs(v) for v in reg_diffs) * 0.34, 3.0)
    ax.set_xlim(min(0, min(reg_diffs)) - pad, max(0, max(reg_diffs)) + pad)
    for i, v in enumerate(reg_diffs):
        ax.text(v + (0.3 if v >= 0 else -0.3), i, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels(regions); ax.invert_yaxis()
    ax.set_xlabel(f"Delta (Region - Face Median): Seq {a.seq_post} minus Seq 1")
    ax.set_title("4. Observed Regional Thermal Shifts")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel (1,1): Out-of-sample LOPO trajectory across Seq 1..4
    ax = axes[1, 1]
    qs = [1, 2, 3, 4]
    ax.plot(qs, p_anat, "o-", color="#0f766e", lw=2.3, ms=7, label=f"{a.scheme} (Anatomical)")
    ax.plot(qs, p_ctrl, "s--", color="#dc2626", lw=1.7, ms=5.5, label="Whole-Image Control")
    ax.plot(qs, p_km, "^:", color="#d97706", lw=1.7, ms=5.5, label="Intensity-Clustering Ctrl")
    ax.axhline(0.5, color="#64748b", ls=":", lw=1.1)
    ax.set_xticks(qs)
    ax.set_xticklabels(["Seq 1\n(Baseline)", "Seq 2\n(~20m)", "Seq 3\n(~50m)", "Seq 4\n(~80m)"])
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Predicted P(Post-Drinking)")
    ax.set_title(f"5. Out-of-Sample Trajectory ({pid} Unseen)")
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel (1,2): LOPO Log-Odds Contribution by Region
    ax = axes[1, 2]
    c_cols = ["#0f766e" if v >= 0 else "#94a3b8" for v in reg_contribs]
    ax.barh(y, reg_contribs, color=c_cols, alpha=0.9, height=0.55)
    ax.axvline(0.0, color="#334155", lw=1.0)
    cpad = max(max(abs(v) for v in reg_contribs) * 0.32, 0.35)
    ax.set_xlim(min(0, min(reg_contribs)) - cpad, max(0, max(reg_contribs)) + cpad)
    for i, v in enumerate(reg_contribs):
        ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(regions); ax.invert_yaxis()
    ax.set_xlabel(f"Log-Odds Contribution at Session {a.seq_post} (>0 pushes toward Post)")
    ax.set_title("6. Why the Held-Out Model Decided")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"End-to-End Held-Out Pipeline Walkthrough — Participant {pid} [{cohort_label}] | "
        f"Post > Baseline Rank: {rank_ok}/3",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])

    out_path = Path(a.out) if a.out else (DEFAULT_OUT_DIR / f"{pid}_seq{a.seq_post}_{a.scheme}_walkthrough.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"Saved 1-page visual walkthrough: {out_path}")

    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
