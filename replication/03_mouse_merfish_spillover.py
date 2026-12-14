"""Independent spatial cohort for the spillover pitfall: Allen Brain Cell Atlas mouse MERFISH
(Zhuang-ABCA-4: a different lab, species, animals, gene panel of 1,122 genes and segmentation).

Same test as for SEA-AD MERFISH and Xenium: for each A (>= 2,000 cells) x B (>= 500 cells) x radius,
OLS per gene of log1p(CP1k) on near (B within r) vs far (no B within 100 um), adjusting for log total
counts and section; spill_rho = Spearman(effect over genes, lfc_B - lfc_A). Spillover predicts
spill_rho > 0 that falls with radius. Neighbours are searched within the same section only.
Writes results/replication/mouse_merfish_spill.csv.
"""
import sys
from pathlib import Path
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "package" / "src"))
from adpitfalls._stats import ols_t  # noqa: E402

import yaml  # noqa: E402
_ROOT = Path(yaml.safe_load(open(Path(__file__).resolve().parents[1] / "config" / "paths.yaml", encoding="utf-8"))["data_root"])
D = _ROOT / "data" / "raw" / "abc_zhuang4"
OUT = Path(__file__).resolve().parents[1] / "results" / "replication"
RADII, FAR = (15, 30, 50), 100


def main():
    a = ad.read_h5ad(D / "raw.h5ad")
    meta = pd.read_csv(D / "cells.csv", index_col="cell_label", dtype={"cell_label": str})
    common = a.obs_names.intersection(meta.index)
    a = a[common]; o = meta.loc[common]
    X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
    tot = np.asarray(X.sum(1)).ravel()
    keep = (tot >= 20) & (o.subclass_confidence_score.to_numpy() >= 0.5)
    X, tot, o = X[keep], tot[keep], o[keep]
    xy = o[["x", "y"]].to_numpy(float) * 1000.0           # mm -> um
    sec = o.brain_section_label.astype(str).to_numpy()
    sub = o.subclass.astype(str).to_numpy()
    nn = np.median(cKDTree(xy[sec == sec[0]]).query(xy[sec == sec[0]], k=2)[0][:, 1])
    print("cells", X.shape, "sections", len(set(sec)), "median NN um", round(nn, 1), flush=True)
    L = X.multiply(1e3 / tot[:, None]).log1p().toarray().astype(np.float32)
    vc = pd.Series(sub).value_counts()
    means = pd.DataFrame(L).groupby(sub).mean()
    lfc = {t: means.loc[t].to_numpy() - (L.sum(0) - means.loc[t].to_numpy() * vc[t]) / (len(L) - vc[t])
           for t in means.index}
    As = [t for t in vc.index if vc[t] >= 2000]
    Bs = [t for t in vc.index if vc[t] >= 500]
    dist = {b: np.full(len(L), 999.0) for b in Bs}
    for s in np.unique(sec):
        m = np.where(sec == s)[0]
        for b in Bs:
            mb = m[sub[m] == b]
            if len(mb) < 2:
                continue
            d, _ = cKDTree(xy[mb]).query(xy[m], k=2, distance_upper_bound=200)
            dist[b][m] = np.where(sub[m] == b, d[:, 1], d[:, 0])
    secd = pd.get_dummies(sec, drop_first=True).to_numpy(float)
    rows = []
    for A in As:
        ia = np.where(sub == A)[0]
        for B in Bs:
            if B == A:
                continue
            diff = lfc[B] - lfc[A]
            for r in RADII:
                near = dist[B][ia] <= r; far = dist[B][ia] >= FAR
                k = near | far
                if (near & k).sum() < 50 or (far & k).sum() < 50:
                    continue
                idx = ia[k]
                C = np.column_stack([np.log(tot[idx]), secd[idx]])
                C = C[:, C.std(0) > 0]
                b, se, t, p = ols_t(L[idx], near[k].astype(float), C)
                ok = np.isfinite(b)
                rows.append({"A": A, "B": B, "r": r, "n_near": int((near & k).sum()), "n_far": int((far & k).sum()),
                             "spill_rho": stats.spearmanr(b[ok], diff[ok])[0], "n_p001": int((p < 0.001).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mouse_merfish_spill.csv", index=False)
    print(df.groupby("r").spill_rho.agg(["median", "count"]).round(3).to_string())
    print("frac pairs rho>0 at 15um:", round(float((df[df.r == 15].spill_rho > 0).mean()), 3))


if __name__ == "__main__":
    main()
