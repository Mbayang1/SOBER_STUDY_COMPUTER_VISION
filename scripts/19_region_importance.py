#!/usr/bin/env python3
"""Step 6: Region importance across parcellations + exploratory S01-S09 suffix check.

Usage:
  py -3.12 scripts\\19_region_importance.py data\\working\\means_v2\\means_index.csv data\\working\\final_classification_v2\\all_features.csv data\\working\\face_manifest_v2\\breath_metadata.csv data\\working\\region_importance_v2

Computes on primary (N=35), sensA (N=39), sensB (N=34) across anat_4_classic,
anat_5, and anat_6_jaw (both rel and abs):
  1. Single-region models (GKF5, 20-repeat GKF5, LOPO, paired delta vs whole-image control).
  2. Leave-one-region-out (LORO) drop in 20-repeat GKF5 and LOPO AUC.
  3. Group permutation importance (OOF AUC drop when permuting a region's 5 features).
  4. Paired seq2-4 vs seq1 regional directionality (Wilcoxon signed-rank, rel median & std).
  5. Exploratory S01-S09 (N=9) correlation of seq2 suffix vs regional thermal shifts & LOPO score.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr, wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PARCELLATIONS = {
    "anat_4_classic": ["forehead", "eyes", "nose", "cheeks"],
    "anat_5": ["forehead", "eyes", "nose", "cheeks", "mouth"],
    "anat_6_jaw": ["forehead", "eyes", "nose", "cheeks", "mouth", "chin_jaw"],
}
S5 = ["mean", "std", "p10", "p50", "p90"]
COHORT_COL = {"primary": "in_primary", "sensA": "in_sens_A", "sensB": "in_sens_B"}


def fast_auc(y, s):
    ok = ~np.isnan(s)
    yk, sk = y[ok], s[ok]
    n1 = int((yk == 1).sum())
    n0 = len(yk) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(sk)
    return float((r[yk == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=0),
    )


def fold_ids(groups, k, seed):
    if seed is None:
        folds = np.zeros(len(groups), int)
        for i, (_, te) in enumerate(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups)):
            folds[te] = i
        return folds
    uniq = np.random.default_rng(seed).permutation(np.unique(groups))
    fm = {g: i % k for i, g in enumerate(uniq)}
    return np.array([fm[g] for g in groups])


def lopo_folds(groups):
    uniq = {g: i for i, g in enumerate(np.unique(groups))}
    return np.array([uniq[g] for g in groups])


def oof(X, y, folds):
    s = np.full(len(y), np.nan)
    for k in np.unique(folds):
        te = folds == k
        if len(np.unique(y[~te])) < 2:
            continue
        s[te] = make_model().fit(X[~te], y[~te]).decision_function(X[te])
    return s


def rep_auc(X, y, part, repeats=20):
    vals = [fast_auc(y, oof(X, y, fold_ids(part, 5, r))) for r in range(repeats)]
    return float(np.mean(vals)), float(np.std(vals))


def group_perm_importance(X, y, folds, region_col_slices, n_perm=100, seed=42):
    """Fit models per fold once, then permute each region's feature block in test folds."""
    rng = np.random.default_rng(seed)
    models = {}
    base_s = np.full(len(y), np.nan)
    for k in np.unique(folds):
        te = folds == k
        if len(np.unique(y[~te])) < 2:
            continue
        m = make_model().fit(X[~te], y[~te])
        models[k] = m
        base_s[te] = m.decision_function(X[te])
    base_auc = fast_auc(y, base_s)

    imp = {}
    for reg, cols in region_col_slices.items():
        drops = []
        for _ in range(n_perm):
            Xp = X.copy()
            for k, m in models.items():
                te_idx = np.flatnonzero(folds == k)
                perm_idx = rng.permutation(te_idx)
                Xp[np.ix_(te_idx, cols)] = X[np.ix_(perm_idx, cols)]
            ps = np.full(len(y), np.nan)
            for k, m in models.items():
                te = folds == k
                ps[te] = m.decision_function(Xp[te])
            drops.append(base_auc - fast_auc(y, ps))
        imp[reg] = {"mean_drop": float(np.mean(drops)), "std_drop": float(np.std(drops))}
    return base_auc, imp


def boot_indices(groups, n_boot=2000, seed=2026):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    return [np.concatenate([idx[g] for g in rng.choice(uniq, size=len(uniq), replace=True)]) for _ in range(n_boot)]


def ci(v):
    return [float(x) for x in np.nanpercentile(np.array(v, float), [2.5, 97.5]).round(3)]


def analyze_cohort(cohort_name, idx_rows, feat_by_ps, repeats=20, n_perm=100):
    sub_rows = [r for r in idx_rows if r[COHORT_COL[cohort_name]] == "1"]
    part = np.array([r["participant"] for r in sub_rows])
    seq = np.array([int(r["sequence"]) for r in sub_rows])
    y = (seq > 1).astype(int)
    feat_names = [k for k in next(iter(feat_by_ps.values())) if k not in ("participant", "sequence")]
    X_all = np.array([[feat_by_ps[(p, s)][fn] for fn in feat_names] for p, s in zip(part, seq)], float)
    name_to_idx = {fn: i for i, fn in enumerate(feat_names)}

    folds5 = fold_ids(part, 5, None)
    folds_l = lopo_folds(part)
    boots = boot_indices(part, 2000)

    ctrl_cols = [name_to_idx[fn] for fn in feat_names if fn.startswith("ctrl__whole_")]
    ctrl_oof5 = oof(X_all[:, ctrl_cols], y, folds5)
    ctrl_oofl = oof(X_all[:, ctrl_cols], y, folds_l)
    ctrl_auc5 = fast_auc(y, ctrl_oof5)
    ctrl_aucl = fast_auc(y, ctrl_oofl)

    out = {"cohort": cohort_name, "n_participants": int(len(np.unique(part))), "ctrl_whole_auc5": ctrl_auc5, "ctrl_whole_aucl": ctrl_aucl, "parcellations": {}}

    print(f"\n==================== COHORT: {cohort_name} (N={out['n_participants']}) ====================")
    for scheme, regions in PARCELLATIONS.items():
        out["parcellations"][scheme] = {}
        for mode in ("rel", "abs"):
            full_cols = [name_to_idx[f"{scheme}__{mode}_{reg}_{st}"] for reg in regions for st in S5]
            full_rep, full_rep_sd = rep_auc(X_all[:, full_cols], y, part, repeats)
            full_lopo = fast_auc(y, oof(X_all[:, full_cols], y, folds_l))

            reg_slices = {
                reg: [i for i, c in enumerate(full_cols) if feat_names[c].startswith(f"{scheme}__{mode}_{reg}_")]
                for reg in regions
            }
            # Group permutation importance averaged across LOPO and GKF5
            _, perm_gkf = group_perm_importance(X_all[:, full_cols], y, folds5, reg_slices, n_perm=n_perm, seed=42)
            _, perm_lopo = group_perm_importance(X_all[:, full_cols], y, folds_l, reg_slices, n_perm=n_perm, seed=43)

            reg_res = {}
            print(f"\n--- {scheme} ({mode}) | full Rep={full_rep:.3f}+/-{full_rep_sd:.3f}, LOPO={full_lopo:.3f} ---")
            print(f"  {'region':10s} {'Single5':>7s} {'SingleRep':>13s} {'SingleLOPO':>10s} {'dCtrlLOPO':>17s} | {'LORO_dRep':>9s} {'LORO_dLOPO':>10s} | {'PermDrop5':>9s} {'PermDropL':>9s}")
            for reg in regions:
                scols = [name_to_idx[f"{scheme}__{mode}_{reg}_{st}"] for st in S5]
                s_oof5 = oof(X_all[:, scols], y, folds5)
                s_oofl = oof(X_all[:, scols], y, folds_l)
                s_auc5 = fast_auc(y, s_oof5)
                s_aucl = fast_auc(y, s_oofl)
                s_rep, s_rep_sd = rep_auc(X_all[:, scols], y, part, repeats)
                dl = [fast_auc(y[i], s_oofl[i]) - fast_auc(y[i], ctrl_oofl[i]) for i in boots]
                dl_pt, dl_ci = s_aucl - ctrl_aucl, ci(dl)

                loro_cols = [name_to_idx[f"{scheme}__{mode}_{r2}_{st}"] for r2 in regions if r2 != reg for st in S5]
                l_rep, _ = rep_auc(X_all[:, loro_cols], y, part, repeats)
                l_lopo = fast_auc(y, oof(X_all[:, loro_cols], y, folds_l))
                d_rep = full_rep - l_rep
                d_lopo = full_lopo - l_lopo

                p5 = perm_gkf[reg]["mean_drop"]
                pl = perm_lopo[reg]["mean_drop"]

                reg_res[reg] = {
                    "single_gkf5": s_auc5,
                    "single_rep_mean": s_rep,
                    "single_rep_sd": s_rep_sd,
                    "single_lopo": s_aucl,
                    "single_delta_vs_ctrl_lopo": [float(dl_pt), dl_ci],
                    "loro_drop_rep": float(d_rep),
                    "loro_drop_lopo": float(d_lopo),
                    "perm_drop_gkf5": float(p5),
                    "perm_drop_lopo": float(pl),
                }
                print(
                    f"  {reg:10s} {s_auc5:7.3f} {s_rep:6.3f}+/-{s_rep_sd:.3f} {s_aucl:10.3f} "
                    f"{dl_pt:+6.3f}({dl_ci[0]:+.2f}..{dl_ci[1]:+.2f}) | "
                    f"{d_rep:+9.3f} {d_lopo:+10.3f} | {p5:+9.3f} {pl:+9.3f}"
                )
            out["parcellations"][scheme][mode] = {
                "full_rep_mean": full_rep,
                "full_rep_sd": full_rep_sd,
                "full_lopo": full_lopo,
                "regions": reg_res,
            }

    # Univariate paired directionality on primary/cohort for anat_5 rel_p50 and rel_std
    subs = sorted(set(part))
    ps_map = {(p, s): i for i, (p, s) in enumerate(zip(part, seq))}
    dir_res = {}
    print(f"\n--- Paired baseline (seq1) vs post (mean seq2-4) regional shift in {cohort_name} (anat_5) ---")
    for reg in PARCELLATIONS["anat_5"]:
        dir_res[reg] = {}
        for stat in ("p50", "mean", "std"):
            col = name_to_idx[f"anat_5__rel_{reg}_{stat}"]
            diffs = np.array([
                np.mean([X_all[ps_map[(s, q)], col] for q in (2, 3, 4)]) - X_all[ps_map[(s, 1)], col]
                for s in subs
            ])
            pval = float(wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
            dir_res[reg][stat] = {
                "median_diff": float(np.median(diffs)),
                "n_pos": int((diffs > 0).sum()),
                "n_total": len(diffs),
                "wilcoxon_p": pval,
            }
            if stat in ("p50", "std"):
                print(
                    f"  {reg:10s} rel_{stat:4s}: med_diff {np.median(diffs):+7.3f}, "
                    f"post>base {int((diffs>0).sum()):2d}/{len(diffs)}, p={pval:.4f}"
                )
    out["paired_direction_anat5"] = dir_res
    return out


def exploratory_breath_s01_s09(idx_rows, feat_by_ps, breath_csv):
    breath = {}
    for r in csv.DictReader(open(breath_csv, newline="")):
        if int(r["sequence"]) == 2 and r["participant"] != "S10":
            breath[r["participant"]] = float(int(r["suffix_raw"]))
    subs = sorted(breath)

    # Fit primary LOPO model on anat_4_classic_rel so S01..S09 scores are strictly out-of-sample
    prim = [r for r in idx_rows if r["in_primary"] == "1"]
    part = np.array([r["participant"] for r in prim])
    seq = np.array([int(r["sequence"]) for r in prim])
    y = (seq > 1).astype(int)
    feat_names = [f"anat_4_classic__rel_{reg}_{st}" for reg in PARCELLATIONS["anat_4_classic"] for st in S5]
    X = np.array([[feat_by_ps[(p, s)][fn] for fn in feat_names] for p, s in zip(part, seq)], float)
    lopo_scores = oof(X, y, lopo_folds(part))
    score_map = {(p, s): float(sc) for p, s, sc in zip(part, seq, lopo_scores)}

    vals_suffix = np.array([breath[s] for s in subs])
    metrics = {}
    print(f"\n==================== EXPLORATORY: S01-S09 seq2 filename suffix (N={len(subs)}, unverified units) ====================")
    print("  Suffixes:", {s: int(breath[s]) for s in subs})

    targets = [
        ("anat_4_classic_rel_lopo_seq2_score", [score_map[(s, 2)] for s in subs]),
        ("anat_4_classic_rel_lopo_seq2_minus_seq1", [score_map[(s, 2)] - score_map[(s, 1)] for s in subs]),
        ("whole_std_seq2_minus_seq1", [feat_by_ps[(s, 2)]["ctrl__whole_std"] - feat_by_ps[(s, 1)]["ctrl__whole_std"] for s in subs]),
    ]
    for reg in PARCELLATIONS["anat_5"]:
        targets.append((
            f"anat5_rel_{reg}_p50_seq2_minus_seq1",
            [feat_by_ps[(s, 2)][f"anat_5__rel_{reg}_p50"] - feat_by_ps[(s, 1)][f"anat_5__rel_{reg}_p50"] for s in subs],
        ))
        targets.append((
            f"anat5_rel_{reg}_std_seq2_minus_seq1",
            [feat_by_ps[(s, 2)][f"anat_5__rel_{reg}_std"] - feat_by_ps[(s, 1)][f"anat_5__rel_{reg}_std"] for s in subs],
        ))

    for name, arr in targets:
        v = np.array(arr, float)
        rho, sp_p = spearmanr(vals_suffix, v)
        pr, pe_p = pearsonr(vals_suffix, v)
        metrics[name] = {"spearman_rho": float(rho), "spearman_p": float(sp_p), "pearson_r": float(pr), "pearson_p": float(pe_p)}
        print(f"  {name:42s}: rho={rho:+.3f} (p={sp_p:.3f}), r={pr:+.3f} (p={pe_p:.3f})")

    return {"n_participants": len(subs), "participants": subs, "suffix_values": {s: int(breath[s]) for s in subs}, "correlations": metrics}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index_csv")
    ap.add_argument("features_csv")
    ap.add_argument("breath_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not a.overwrite:
        sys.exit(f"Refusing to write into non-empty folder (use --overwrite): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    idx_rows = list(csv.DictReader(open(a.index_csv, newline="")))
    feat_by_ps = {}
    for r in csv.DictReader(open(a.features_csv, newline="")):
        parsed = {k: (r[k] if k == "participant" else (int(r[k]) if k == "sequence" else float(r[k]))) for k in r}
        feat_by_ps[(parsed["participant"], parsed["sequence"])] = parsed

    results = {}
    for cohort in ("primary", "sensA", "sensB"):
        results[cohort] = analyze_cohort(cohort, idx_rows, feat_by_ps, repeats=a.repeats, n_perm=a.n_perm)

    results["exploratory_breath_s01_s09"] = exploratory_breath_s01_s09(idx_rows, feat_by_ps, a.breath_csv)

    out_json = out_dir / "region_importance.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
