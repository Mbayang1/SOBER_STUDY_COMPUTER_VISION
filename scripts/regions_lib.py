"""Shared segmentation and facial parcellation library (frozen Otsu + Step 4 regions)."""
import numpy as np
from scipy import ndimage as ndi
from sklearn.cluster import KMeans

OLD_ZONES = {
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


def otsu_threshold(img8):
    p = np.bincount(img8.ravel(), minlength=256).astype(float)
    p /= p.sum()
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return int(np.nanargmax(sb))


def otsu_mask(M):
    """Frozen face mask: Otsu -> 3x3 closing -> largest component -> fill holes."""
    img8 = np.clip(np.rint(M), 0, 255).astype(np.int64)
    m = img8 > otsu_threshold(img8)
    m = ndi.binary_closing(m, structure=np.ones((3, 3), bool))
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    return ndi.binary_fill_holes(lab == (1 + int(np.argmax(sizes))))


def box_mask(shape, spec):
    h, w = shape
    xs, (y0, y1) = spec
    z = np.zeros(shape, bool)
    for x0, x1 in xs:
        z[int(round(y0 * h)):int(round(y1 * h)), int(round(x0 * w)):int(round(x1 * w))] = True
    return z


def mask_coords(om):
    """Mask-relative normalised coordinates (u centered at mid-face midline, v top-to-bottom)."""
    oys, _ = np.where(om)
    y_lo, y_hi = np.percentile(oys, [15, 75])
    mid = om & (np.arange(om.shape[0])[:, None] >= y_lo) & (np.arange(om.shape[0])[:, None] <= y_hi)
    _, mxs = np.where(mid)
    cx = float(np.median(mxs))
    w = float(np.percentile(mxs, 95) - np.percentile(mxs, 5))
    y0, y1 = float(np.percentile(oys, 2)), float(np.percentile(oys, 98))
    yy, xx = np.mgrid[0:om.shape[0], 0:om.shape[1]]
    return (xx - cx) / max(w, 1.0), (yy - y0) / max(y1 - y0, 1.0)


def parcellate(M, scheme, om=None):
    """Return ordered dict of region_name -> bool mask inside om."""
    if om is None:
        om = otsu_mask(M)

    if scheme == "old_zones":
        return {name: om & box_mask(M.shape, spec) for name, spec in OLD_ZONES.items()}

    u, v = mask_coords(om)

    if scheme == "anat_5":
        core = om & (np.abs(u) <= 0.46) & (v >= 0.03) & (v <= 0.90)
        nose = core & (v >= 0.32) & (v < 0.63) & (np.abs(u) < 0.14)
        mouth = core & (v >= 0.63) & (v < 0.90) & (np.abs(u) < 0.22)
        return {
            "forehead": core & (v < 0.32),
            "eyes": core & (v >= 0.32) & (v < 0.48) & (np.abs(u) >= 0.14),
            "nose": nose,
            "cheeks": core & (v >= 0.48) & (v < 0.90) & ~nose & ~mouth,
            "mouth": mouth,
        }

    if scheme == "anat_4_classic":
        core = om & (np.abs(u) <= 0.46) & (v >= 0.03) & (v <= 0.90)
        return {
            "forehead": core & (v < 0.32),
            "eyes": core & (v >= 0.32) & (v < 0.48) & (np.abs(u) >= 0.14),
            "nose": core & (v >= 0.32) & (v < 0.63) & (np.abs(u) < 0.14),
            "cheeks": core & (v >= 0.48) & (v < 0.80) & (np.abs(u) >= 0.14),
        }

    if scheme == "anat_6_jaw":
        core = om & (np.abs(u) <= 0.46) & (v >= 0.03) & (v <= 0.94)
        mouth = core & (v >= 0.63) & (v < 0.85) & (np.abs(u) < 0.22)
        return {
            "forehead": core & (v < 0.31),
            "eyes": core & (v >= 0.31) & (v < 0.47) & (np.abs(u) >= 0.15),
            "nose": core & (v >= 0.31) & (v < 0.63) & (np.abs(u) < 0.15),
            "cheeks": core & (v >= 0.47) & (v < 0.78) & (np.abs(u) >= 0.15) & ~mouth,
            "mouth": mouth,
            "chin_jaw": core & (v >= 0.78) & ~mouth,
        }

    if scheme == "kmeans_int5":
        vals = M[om][:, None]
        km = KMeans(n_clusters=5, n_init=10, random_state=0).fit(vals)
        order = np.argsort(km.cluster_centers_.ravel())
        rank_of = np.empty(5, int)
        rank_of[order] = np.arange(5)
        full = np.full(M.shape, -1, int)
        full[om] = rank_of[km.labels_]
        names = ["c0_coldest", "c1_cool", "c2_mid", "c3_warm", "c4_hottest"]
        return {name: (full == idx) for idx, name in enumerate(names)}

    raise ValueError(f"Unknown parcellation scheme: {scheme}")


def s5(v):
    if v.size < 5:
        return [np.nan] * 5
    return [float(v.mean()), float(v.std()), *[float(x) for x in np.percentile(v, [10, 50, 90])]]


def region_features(M, regs, om):
    """Extract abs_ and rel_ 5-summary features for every region in regs."""
    face = M[om]
    fmed, fstd = float(np.median(face)), max(float(face.std()), 1e-6)
    f = {}
    for name, rmask in regs.items():
        vals = s5(M[rmask])
        for st, x in zip(S5, vals):
            f[f"abs_{name}_{st}"] = x
            f[f"rel_{name}_{st}"] = (x / fstd) if st == "std" else (x - fmed)
    return f


def control_features(M, om):
    """Extract mandatory baseline controls (background, corners, whole, geometry, sharpness)."""
    f = {}
    for st, x in zip(S5, s5(M[~om])):
        f[f"bg_{st}"] = x
    for cn, spec in CORNERS.items():
        for st, x in zip(S5, s5(M[box_mask(M.shape, spec)])):
            f[f"corner_{cn}_{st}"] = x
    for st, x in zip(S5, s5(M.ravel())):
        f[f"whole_{st}"] = x
    cy, cx = ndi.center_of_mass(om)
    rows, cols = np.flatnonzero(om.any(axis=1)), np.flatnonzero(om.any(axis=0))
    f["geom_area"] = float(om.mean())
    f["geom_cy"] = float(cy / M.shape[0])
    f["geom_cx"] = float(cx / M.shape[1])
    f["geom_h"] = float((rows.max() - rows.min() + 1) / M.shape[0])
    f["geom_w"] = float((cols.max() - cols.min() + 1) / M.shape[1])
    p1, p99 = np.percentile(M, [1, 99])
    Mn = np.clip((M - p1) / max(p99 - p1, 1e-9), 0, 1)
    f["qual_lapvar"] = float(ndi.laplace(Mn).var())
    return f
