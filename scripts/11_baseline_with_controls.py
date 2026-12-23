#!/usr/bin/env python3
"""Baseline + controls on the cropped temporal means (protocol v1, sections 7-9).

Usage:
  py -3.12 scripts\\11_baseline_with_controls.py data\\working\\means_v2\\means_index.csv data\\working\\means_v2 data\\working\\baseline_controls_v2 [--cohort primary|sensA|sensB]

Pipeline (same as the first-pass baseline): Otsu on the temporal mean, 3x3 closing,
largest component, hole fill; four fixed image-relative zones; per-region
mean/std/p10/p50/p90; standardised logistic regression; participant-grouped CV.
Added: relative features (region minus face median), controls (background, corners,
whole image, mask geometry, sharpness, all controls combined), per-sequence runs,
repeated shuffled CV, participant-level permutation test and the paired AUC
difference between region features and the best control.
Segmentation is UNVALIDATED (no manual masks yet): treat results as exploratory.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ZONES = {
    "forehead": ([(0.20, 0.80)], (0.03, 0.30)),
    "eyes": ([(0.13, 0.87)], (0.23, 0.45)),
    "nose": ([(0.37, 0.63)], (0.34, 0.70)),
    "cheeks": ([(0.05, 0.43), (0.57, 0.95)], (0.38, 0.74)),
}
CORNERS = {
    "tl": ([(0.00, 0.15)], (0.00, 0.20)),
    "tr": ([(0.85, 1.00)], (0.00, 0.20)),
}
S5 = ["mean", "std", "p10", "p50", "p90"]
COHORT_COL = {"primary": "in_primary", "sensA": "in_sens_A", "sensB": "in_sens_B"}


# ------------------------------------------------------------ image features
def otsu_threshold(img8):
    p = np.bincount(img8.ravel(), minlength=256).astype(float)
    p /= p.sum()
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.nanargmax(sb))


def candidate_mask(M):
    img8 = np.clip(np.rint(M), 0, 255).astype(np.int64)
    m = img8 > otsu_threshold(img8)
    m = ndi.binary_closing(m, structure=np.ones((3, 3), bool))
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    return ndi.binary_fill_holes(lab == (1 + int(np.argmax(sizes))))


def zone_mask(shape, spec):
    h, w = shape
    xs, (y0, y1) = spec
    z = np.zeros(shape, bool)
    for x0, x1 in xs:
        z[int(round(y0 * h)):int(round(y1 * h)), int(round(x0 * w)):int(round(x1 * w))] = True
    return z


def s5(v):
    if v.size < 5:
        return [np.nan] * 5
    return [v.mean(), v.std(), *np.percentile(v, [10, 50, 90])]


def features(M):
    mask = candidate_mask(M)
    f, info = {}, {}
    face = M[mask]
    fmed, fstd = np.median(face), max(face.std(), 1e-6)
    info["area"] = float(mask.mean())
    info["touches_border"] = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    for name, spec in ZONES.items():
        v = M[mask & zone_mask(M.shape, spec)]
        vals = s5(v)
        for st, x in zip(S5, vals):
            f[f"abs_{name}_{st}"] = x
        for st, x in zip(S5, vals):
            f[f"rel_{name}_{st}"] = (x / fstd) if st == "std" else (x - fmed)
        info[f"empty_{name}"] = bool(v.size < 5)
    for st, x in zip(S5, s5(M[~mask])):
        f[f"bg_{st}"] = x
    for cn, spec in CORNERS.items():
        for st, x in zip(S5, s5(M[zone_mask(M.shape, spec)])):
            f[f"corner_{cn}_{st}"] = x
    for st, x in zip(S5, s5(M.ravel())):
        f[f"whole_{st}"] = x
    cy, cx = ndi.center_of_mass(mask)
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    f["geom_area"] = mask.mean()
    f["geom_cy"], f["geom_cx"] = cy / M.shape[0], cx / M.shape[1]
    f["geom_h"], f["geom_w"] = (rows.max() - rows.min() + 1) / M.shape[0], (cols.max() - cols.min() + 1) / M.shape[1]
    p1, p99 = np.percentile(M, [1, 99])
    Mn = np.clip((M - p1) / max(p99 - p1, 1e-9), 0, 1)
    f["qual_lapvar"] = float(ndi.laplace(Mn).var())
    return f, info


# ------------------------------------------------------------------- modelling
def make_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=0))


def fold_ids(groups, k, seed):
    if seed is None:
        folds = np.zeros(len(groups), int)
        for i, (_, te) in enumerate(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups)):
            folds[te] = i
        return folds
    uniq = np.random.default_rng(seed).permutation(np.unique(groups))
    fm = {g: i % k for i, g in enumerate(uniq)}
    return np.array([fm[g] for g in groups])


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
    return dict(bal_acc=balanced_accuracy_score(y[ok], (s[ok] > 0).astype(int)),
                auc=roc_auc_score(y[ok], s[ok]))


def boot_idx(groups, n_boot, seed=2026):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    for _ in range(n_boot):
        yield np.concatenate([idx[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])


def ci(v):
    v = np.array(v, float)
    return tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5]).round(3))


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
        null.append(met(y, oof(X, y, folds))["auc"])
    return float((1 + np.sum(np.array(null) >= observed)) / (1 + n_perm))


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index"); ap.add_argument("means_root"); ap.add_argument("out")
    ap.add_argument("--cohort", choices=list(COHORT_COL), default="primary")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Refusing to write into non-empty folder: {out}")
    out.mkdir(parents=True, exist_ok=True)

    recs = [r for r in csv.DictReader(open(a.index, newline="")) if r[COHORT_COL[a.cohort]] == "1"]
    feats, infos, part, seq = [], [], [], []
    for r in recs:
        f, info = features(np.load(Path(a.means_root) / r["file"]).astype(np.float64))
        feats.append(f); infos.append(info)
        part.append(r["participant"]); seq.append(int(r["sequence"]))
    names = list(feats[0])
    X = np.array([[f[n] for n in names] for f in feats], float)
    part, seq = np.array(part), np.array(seq)
    y = (seq > 1).astype(int)
    print(f"Cohort {a.cohort}: {len(np.unique(part))} participants, {len(X)} samples")
    areas = [i["area"] for i in infos]
    print(f"Mask area fraction: min {min(areas):.3f}, median {np.median(areas):.3f}, max {max(areas):.3f}; "
          f"touching image border: {sum(i['touches_border'] for i in infos)}/{len(infos)}; "
          f"samples with an empty zone: {sum(any(v for k, v in i.items() if k.startswith('empty_')) for i in infos)}")

    def cols(*prefixes):
        return [i for i, n in enumerate(names) if any(n.startswith(p) for p in prefixes)]

    sets = {
        "abs_all_regions (old baseline)": cols("abs_"),
        "abs_forehead": cols("abs_forehead"), "abs_eyes": cols("abs_eyes"),
        "abs_nose": cols("abs_nose"), "abs_cheeks": cols("abs_cheeks"),
        "rel_all_regions": cols("rel_"),
        "rel_forehead": cols("rel_forehead"), "rel_eyes": cols("rel_eyes"),
        "rel_nose": cols("rel_nose"), "rel_cheeks": cols("rel_cheeks"),
        "CONTROL_background": cols("bg_"), "CONTROL_corners": cols("corner_"),
        "CONTROL_whole_image": cols("whole_"), "CONTROL_mask_geometry": cols("geom_"),
        "CONTROL_sharpness": cols("qual_"),
        "CONTROL_all_combined": cols("bg_", "corner_", "whole_", "geom_", "qual_"),
    }
    ctrl_names = [k for k in sets if k.startswith("CONTROL_")]
    res = {"cohort": a.cohort, "n_participants": int(len(np.unique(part))), "n_samples": int(len(X))}

    folds0 = fold_ids(part, 5, None)
    oof_scores, res["pooled"] = {}, {}
    print("\n[A] Pooled: seq 1 vs seq 2-4, 5-fold GroupKFold (AUC with 95% participant bootstrap)")
    for name, c in sets.items():
        s = oof(X[:, c], y, folds0)
        oof_scores[name] = s
        m = met(y, s)
        boots = [met(y[i], s[i])["auc"] for i in boot_idx(part, a.n_boot)]
        m["auc_ci"] = ci(boots)
        res["pooled"][name] = m
        print(f"  {name:34s} bal_acc {m['bal_acc']:.3f}   AUC {m['auc']:.3f} ({m['auc_ci'][0]:.2f}-{m['auc_ci'][1]:.2f})")

    res["per_sequence"] = {}
    print("\n[B] Per-sequence AUC: seq 1 vs seq k")
    print("  " + f"{'':34s}" + "".join(f"{'1v' + str(k):>8s}" for k in (2, 3, 4)))
    for name, c in sets.items():
        row = []
        for k in (2, 3, 4):
            sel = np.isin(seq, [1, k])
            fk = fold_ids(part[sel], 5, None)
            row.append(met((seq[sel] == k).astype(int), oof(X[sel][:, c], (seq[sel] == k).astype(int), fk))["auc"])
        res["per_sequence"][name] = row
        print("  " + f"{name:34s}" + "".join(f"{v:8.3f}" for v in row))

    res["repeated_cv"] = {}
    print(f"\n[C] {a.repeats} shuffled grouped-CV repeats (pooled), mean +/- SD AUC")
    for name, c in sets.items():
        v = [met(y, oof(X[:, c], y, fold_ids(part, 5, r)))["auc"] for r in range(a.repeats)]
        res["repeated_cv"][name] = (float(np.mean(v)), float(np.std(v)))
        print(f"  {name:34s} {np.mean(v):.3f} +/- {np.std(v):.3f}")

    best_ctrl = max(ctrl_names, key=lambda k: res["pooled"][k]["auc"])
    res["best_control"] = best_ctrl
    if a.n_perm > 0:
        print(f"\n[D] Participant-level permutation test ({a.n_perm} permutations)")
        res["permutation_p"] = {}
        for name in ("abs_all_regions (old baseline)", "rel_all_regions", best_ctrl):
            p = perm_p(X[:, sets[name]], part, folds0, res["pooled"][name]["auc"], a.n_perm)
            res["permutation_p"][name] = p
            print(f"  {name:34s} p = {p:.3f}")

    print(f"\n[E] Paired AUC difference vs the best control ({best_ctrl}, AUC {res['pooled'][best_ctrl]['auc']:.3f})")
    print("    (a region finding counts only if the 95% interval is entirely above 0)")
    res["delta_vs_best_control"] = {}
    for name in ("abs_all_regions (old baseline)", "rel_all_regions", "abs_nose", "rel_nose",
                 "abs_forehead", "rel_forehead", "abs_eyes", "rel_eyes", "abs_cheeks", "rel_cheeks"):
        d_all = []
        for i in boot_idx(part, a.n_boot):
            if len(np.unique(y[i])) < 2:
                continue
            d_all.append(roc_auc_score(y[i], oof_scores[name][i]) - roc_auc_score(y[i], oof_scores[best_ctrl][i]))
        point = res["pooled"][name]["auc"] - res["pooled"][best_ctrl]["auc"]
        lo, hi = ci(d_all)
        verdict = "beats control" if lo > 0 else ("worse than control" if hi < 0 else "not distinguishable")
        res["delta_vs_best_control"][name] = dict(delta=point, ci=(lo, hi), verdict=verdict)
        print(f"  {name:34s} delta {point:+.3f}  ({lo:+.2f} to {hi:+.2f})  {verdict}")

    with open(out / "features.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["participant", "sequence", *names])
        for p, s, x in zip(part, seq, X):
            w.writerow([p, s, *x])
    json.dump(res, open(out / "results.json", "w"), indent=2, default=float)
    print(f"\nWrote results.json and features.csv in {out}")
    print("Segmentation is unvalidated; results are exploratory.")


if __name__ == "__main__":
    main()
