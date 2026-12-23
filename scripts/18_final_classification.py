#!/usr/bin/env python3
"""Step 5: Final classification across parcellations, controls, and cohorts.

Usage:
  py -3.12 scripts\\18_final_classification.py data\\working\\means_v2\\means_index.csv data\\working\\means_v2 data\\working\\final_classification_v2

Evaluates anat_5 (primary), anat_4_classic, anat_6_jaw, kmeans_int5, old_zones,
and all baseline controls on primary (N=35), sensA (N=39), and sensB (N=34)
using:
  - 5-fold GroupKFold (pooled AUC + 95% participant bootstrap CI)
  - Leave-one-participant-out (LOPO) pooled AUC + within-participant post>base AUC
  - 20 repeated shuffled 5-fold GroupKFold runs
  - Per-sequence AUC (1v2, 1v3, 1v4)
  - Participant-level permutation test (n_perm=500)
  - Paired AUC difference (95% CI) vs. the best control
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from regions_lib import control_features, otsu_mask, parcellate, region_features

SCHEMES = ("anat_5", "anat_4_classic", "anat_6_jaw", "kmeans_int5", "old_zones")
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


def met(y, s):
    ok = ~np.isnan(s)
    if len(np.unique(y[ok])) < 2:
        return dict(bal_acc=np.nan, auc=np.nan)
    return dict(
        bal_acc=float(balanced_accuracy_score(y[ok], (s[ok] > 0).astype(int))),
        auc=float(roc_auc_score(y[ok], s[ok])),
    )


def within_part_auc(y, s, groups):
    vals = []
    for g in np.unique(groups):
        sel = groups == g
        yg, sg = y[sel], s[sel]
        if (yg == 0).sum() == 1 and (yg == 1).sum() >= 1:
            base = sg[yg == 0][0]
            post = sg[yg == 1]
            vals.append(float(np.mean((post > base) + 0.5 * (post == base))))
    return float(np.mean(vals)) if vals else float("nan")


def boot_indices(groups, n_boot, seed=2026):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    return [np.concatenate([idx[g] for g in rng.choice(uniq, size=len(uniq), replace=True)]) for _ in range(n_boot)]


def ci(v):
    arr = np.array(v, float)
    return [float(x) for x in np.nanpercentile(arr, [2.5, 97.5]).round(3)]


def perm_p(X, groups, folds, observed, n_perm, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in uniq}
    null = []
    for _ in range(n_perm):
        y = np.zeros(len(groups), int)
        for g in uniq:
            y[rows[g]] = 1
            y[rng.choice(rows[g])] = 0
        null.append(fast_auc(y, oof(X, y, folds)))
    return float((1 + np.sum(np.array(null) >= observed)) / (1 + n_perm))


def extract_all_features(recs, means_root):
    rows = []
    for r in recs:
        M = np.load(means_root / r["file"]).astype(np.float64)
        om = otsu_mask(M)
        row = {"participant": r["participant"], "sequence": int(r["sequence"])}
        for scheme in SCHEMES:
            regs = parcellate(M, scheme, om=om)
            for k, v in region_features(M, regs, om).items():
                row[f"{scheme}__{k}"] = v
        for k, v in control_features(M, om).items():
            row[f"ctrl__{k}"] = v
        rows.append(row)
    return rows


def run_cohort(cohort_name, recs, feat_rows, repeats, n_perm, n_boot):
    sel_idx = [i for i, r in enumerate(recs) if r[COHORT_COL[cohort_name]] == "1"]
    sub = [feat_rows[i] for i in sel_idx]
    names = [k for k in sub[0] if k not in ("participant", "sequence")]
    X = np.array([[r[n] for n in names] for r in sub], float)
    part = np.array([r["participant"] for r in sub])
    seq = np.array([r["sequence"] for r in sub])
    y = (seq > 1).astype(int)

    def cols(*prefixes):
        return [i for i, n in enumerate(names) if any(n.startswith(p) for p in prefixes)]

    sets = {}
    for scheme in SCHEMES:
        sets[f"{scheme}_abs"] = cols(f"{scheme}__abs_")
        sets[f"{scheme}_rel"] = cols(f"{scheme}__rel_")
    sets.update({
        "CONTROL_background": cols("ctrl__bg_"),
        "CONTROL_corners": cols("ctrl__corner_"),
        "CONTROL_whole_image": cols("ctrl__whole_"),
        "CONTROL_mask_geometry": cols("ctrl__geom_"),
        "CONTROL_sharpness": cols("ctrl__qual_"),
        "CONTROL_all_combined": cols("ctrl__"),
    })
    ctrl_names = [k for k in sets if k.startswith("CONTROL_")]
    model_names = [k for k in sets if not k.startswith("CONTROL_")]

    boots = boot_indices(part, n_boot)
    folds5 = fold_ids(part, 5, None)
    folds_lopo = lopo_folds(part)

    res = {
        "cohort": cohort_name,
        "n_participants": int(len(np.unique(part))),
        "n_samples": int(len(X)),
        "gkf5": {},
        "lopo": {},
        "repeated_cv": {},
        "per_sequence": {},
    }

    oof5_map, oofl_map = {}, {}
    print(f"\n==================== COHORT: {cohort_name} (N={res['n_participants']}, n={res['n_samples']}) ====================")
    print("[A] 5-fold GroupKFold & LOPO (pooled AUC [95% CI], LOPO within-participant AUC)")
    for name, c in sets.items():
        s5 = oof(X[:, c], y, folds5)
        sl = oof(X[:, c], y, folds_lopo)
        oof5_map[name] = s5
        oofl_map[name] = sl

        m5 = met(y, s5)
        m5["auc_ci"] = ci([fast_auc(y[i], s5[i]) for i in boots])
        res["gkf5"][name] = m5

        ml = met(y, sl)
        ml["auc_ci"] = ci([fast_auc(y[i], sl[i]) for i in boots])
        ml["within_part_auc"] = within_part_auc(y, sl, part)
        res["lopo"][name] = ml

        v_rep = [fast_auc(y, oof(X[:, c], y, fold_ids(part, 5, r))) for r in range(repeats)]
        res["repeated_cv"][name] = [float(np.mean(v_rep)), float(np.std(v_rep))]

        row_seq = []
        for k in (2, 3, 4):
            msk = np.isin(seq, [1, k])
            fk = fold_ids(part[msk], 5, None)
            yk = (seq[msk] == k).astype(int)
            row_seq.append(float(met(yk, oof(X[msk][:, c], yk, fk))["auc"]))
        res["per_sequence"][name] = row_seq

        print(
            f"  {name:24s} GKF5 {m5['auc']:.3f} ({m5['auc_ci'][0]:.2f}-{m5['auc_ci'][1]:.2f}) | "
            f"Rep {np.mean(v_rep):.3f}+/-{np.std(v_rep):.3f} | "
            f"LOPO {ml['auc']:.3f} ({ml['auc_ci'][0]:.2f}-{ml['auc_ci'][1]:.2f}) within={ml['within_part_auc']:.3f} | "
            f"1v2/3/4={row_seq[0]:.2f}/{row_seq[1]:.2f}/{row_seq[2]:.2f}"
        )

    best_ctrl5 = max(ctrl_names, key=lambda k: res["gkf5"][k]["auc"])
    best_ctrl_l = max(ctrl_names, key=lambda k: res["lopo"][k]["auc"])
    res["best_control_gkf5"] = best_ctrl5
    res["best_control_lopo"] = best_ctrl_l

    if n_perm > 0:
        print(f"\n[B] Participant-level permutation test ({n_perm} permutations, GKF5)")
        res["permutation_p"] = {}
        perm_targets = ["anat_5_abs", "anat_5_rel", "anat_4_classic_rel", "anat_6_jaw_rel", "kmeans_int5_rel", "old_zones_abs", best_ctrl5]
        for name in perm_targets:
            p = perm_p(X[:, sets[name]], part, folds5, res["gkf5"][name]["auc"], n_perm)
            res["permutation_p"][name] = p
            print(f"  {name:24s} p = {p:.4f}")

    print(f"\n[C] Paired delta AUC vs best control (GKF5: {best_ctrl5} {res['gkf5'][best_ctrl5]['auc']:.3f} | LOPO: {best_ctrl_l} {res['lopo'][best_ctrl_l]['auc']:.3f})")
    res["delta_vs_best_control_gkf5"] = {}
    res["delta_vs_best_control_lopo"] = {}
    for name in model_names:
        d5 = [fast_auc(y[i], oof5_map[name][i]) - fast_auc(y[i], oof5_map[best_ctrl5][i]) for i in boots]
        pt5 = res["gkf5"][name]["auc"] - res["gkf5"][best_ctrl5]["auc"]
        lo5, hi5 = ci(d5)
        v5 = "beats control" if lo5 > 0 else ("worse than control" if hi5 < 0 else "not distinguishable")
        res["delta_vs_best_control_gkf5"][name] = dict(delta=float(pt5), ci=[lo5, hi5], verdict=v5)

        dl = [fast_auc(y[i], oofl_map[name][i]) - fast_auc(y[i], oofl_map[best_ctrl_l][i]) for i in boots]
        ptl = res["lopo"][name]["auc"] - res["lopo"][best_ctrl_l]["auc"]
        lol, hil = ci(dl)
        vl = "beats control" if lol > 0 else ("worse than control" if hil < 0 else "not distinguishable")
        res["delta_vs_best_control_lopo"][name] = dict(delta=float(ptl), ci=[lol, hil], verdict=vl)

        print(f"  {name:24s} GKF5 {pt5:+.3f} ({lo5:+.2f}..{hi5:+.2f}) {v5:20s} | LOPO {ptl:+.3f} ({lol:+.2f}..{hil:+.2f}) {vl}")

    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index_csv")
    ap.add_argument("means_root")
    ap.add_argument("out_dir")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not a.overwrite:
        sys.exit(f"Refusing to write into non-empty folder (use --overwrite): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    recs = list(csv.DictReader(open(a.index_csv, newline="")))
    print(f"Extracting features for {len(recs)} mean images across {len(SCHEMES)} parcellations + controls...")
    feat_rows = extract_all_features(recs, Path(a.means_root))

    # Save cached feature table
    feat_names = list(feat_rows[0])
    with open(out_dir / "all_features.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=feat_names)
        w.writeheader()
        w.writerows(feat_rows)

    all_res = {}
    for cohort in ("primary", "sensA", "sensB"):
        res = run_cohort(cohort, recs, feat_rows, a.repeats, a.n_perm, a.n_boot)
        all_res[cohort] = res
        (out_dir / f"results_{cohort}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(f"\nWrote results_primary.json, results_sensA.json, results_sensB.json, and all_features.csv in {out_dir}")


if __name__ == "__main__":
    main()
