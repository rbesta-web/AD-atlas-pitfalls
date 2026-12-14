"""Spillover replication on SEA-AD Xenium (different platform, segmentation and gene panel).

Per section (one file = one or more sections; 'donor' column if present):
  * counts -> log1p(CP1k); subclass labels from Subclass_scANVI (confidence >= 0.5).
  * markers: per-subclass mean log-expression difference vs the rest.
  * for each A (>= 2,000 cells) x B (>= 500 cells) x r in (15, 30, 50) um:
      near = a B centroid within r; far = none within 100 um.
      OLS per gene: expr ~ near + log(total counts) + log(cell area) [+ donor dummies]
      spill_rho = Spearman(effect over genes, lfc_B - lfc_A).
  * same per segmentation method (boundary stain vs interior stain vs nucleus expansion).
Spillover predicts spill_rho > 0 that falls with radius, and is largest for nucleus-expansion cells.
Outputs results/replication/xenium_spill_<name>.csv.
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "package" / "src"))
from adpitfalls._stats import ols_t  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "replication"
RADII, FAR = (15, 30, 50), 100
SEG = {"boundary": "boundary", "interior": "interior", "nucleus": "nucleus expansion"}


def main():
    f = Path(sys.argv[1]); name = sys.argv[2]
    a = ad.read_h5ad(f)
    o = a.obs
    X = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
    tot = np.asarray(X.sum(1)).ravel()
    keep = (tot >= 20) & (o.Subclass_conf_scANVI.astype(float).to_numpy() >= 0.5)
    sec_col = next((c for c in ("donor_id", "Donor ID", "donor", "section", "fov_section") if c in o), None)
    sec = o[sec_col].astype(str).to_numpy() if sec_col else np.full(len(o), "s1")
    xy = np.asarray(a.obsm["spatial"])[:, :2].astype(float)
    nn = np.median(cKDTree(xy[::20]).query(xy[::20], k=2)[0][:, 1])
    if np.median(cKDTree(xy).query(xy[::50], k=2)[0][:, 1]) > 20:   # pixel units (0.2125 um / px)
        xy *= 0.2125
        print("coordinates converted from pixels to um", flush=True)
    X, tot, xy, sec, o = X[keep], tot[keep], xy[keep], sec[keep], o[keep]
    L = X.multiply(1e3 / tot[:, None]).log1p().toarray().astype(np.float32)
    sub = o.Subclass_scANVI.astype(str).to_numpy()
    seg = o.segmentation_method.astype(str).to_numpy()
    area = np.log(np.maximum(o.cell_area.astype(float).to_numpy(), 1))
    vc = pd.Series(sub).value_counts()
    means = pd.DataFrame(L).groupby(sub).mean()
    lfc = {}
    for t in means.index:
        rest = (L.sum(0) - means.loc[t].to_numpy() * vc[t]) / (len(L) - vc[t])
        lfc[t] = means.loc[t].to_numpy() - rest
    print(name, L.shape, "sections", len(set(sec)), vc.head(12).to_dict(), flush=True)
    # nearest-B distance and counts within r, per section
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
    dons = pd.get_dummies(sec, drop_first=True).to_numpy(float)
    rows = []
    for A in As:
        ia = np.where(sub == A)[0]
        for B in Bs:
            if B == A:
                continue
            diff = lfc[B] - lfc[A]
            for r in RADII:
                near = dist[B][ia] <= r
                far = dist[B][ia] >= FAR
                for lab, segmask in [("all", np.ones(len(ia), bool))] + [(k, np.char.find(seg[ia].astype(str), v) >= 0) for k, v in SEG.items()]:
                    k = (near | far) & segmask
                    if (near & k).sum() < 50 or (far & k).sum() < 50:
                        continue
                    idx = ia[k]
                    C = np.column_stack([np.log(tot[idx]), area[idx]] + ([dons[idx]] if dons.size else []))
                    b, se, t, p = ols_t(L[idx], near[k].astype(float), C)
                    ok = np.isfinite(b)
                    rho = stats.spearmanr(b[ok], diff[ok])[0]
                    rows.append({"A": A, "B": B, "r": r, "seg": lab, "n_near": int((near & k).sum()),
                                 "n_far": int((far & k).sum()), "spill_rho": rho,
                                 "n_p001": int((p < 0.001).sum())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"xenium_spill_{name}.csv", index=False)
    print(df.groupby(["seg", "r"]).spill_rho.agg(["median", "count"]).round(3).to_string())
    print("frac A-B pairs with rho>0 at 15um:", round(float((df[(df.seg == "all") & (df.r == 15)].spill_rho > 0).mean()), 3))


if __name__ == "__main__":
    main()
