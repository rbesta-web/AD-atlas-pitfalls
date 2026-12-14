"""Round-2 referee point 1: does the crossed pooled-slope test lose region-specific signal?

Per cell type (donors in MTG, DFC and MEC), true CPS, all pseudobulk genes:
  * pooled crossed slope (as in 11_method_robustness)
  * joint Wald test of all three region slopes ("any regional effect", 3 df)
  * Wald test of slope heterogeneity across regions (2 df)
Both Wald tests use the empirical cross-region covariance of the slopes (shared donors) and are
calibrated against N_PERM shared permutations of CPS (pooled over genes). Also: the pooled crossed
test with each region's own log RNA per nucleus as an extra covariate.
Writes results/snrna/region_heterogeneity.csv.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import load_config, local_results  # noqa: E402

spec = importlib.util.spec_from_file_location("mr", HERE / "11_method_robustness.py")
mr = importlib.util.module_from_spec(spec); spec.loader.exec_module(mr)
N_PERM = int(os.environ.get("HET_PERM", 50))


def wald(Ys, x, Cs):
    B, V, Rs = [], [], []
    for Y, C in zip(Ys, Cs):
        b, s2, c11, dof, R = mr.fit(Y, x, C)
        B.append(b); V.append(s2 * c11); Rs.append(R)
    B, V, Rs = np.array(B), np.array(V), np.array(Rs)
    n, k = len(x), Cs[0].shape[1] + 2
    cov = np.einsum("rng,sng->grs", Rs, Rs) / (n - k)          # G x R x R
    d = np.einsum("grr->gr", cov)
    c11 = V.T / d
    vb = cov * np.sqrt(c11[:, :, None] * c11[:, None, :])
    Bt = B.T                                                                    # G x R
    any_ = np.einsum("gr,gr->g", Bt, np.linalg.solve(vb, Bt[..., None])[..., 0])
    Cm = np.array([[1, -1, 0], [0, 1, -1]], float)
    cb = Bt @ Cm.T
    cvc = np.einsum("ar,grs,bs->gab", Cm, vb, Cm)
    het = np.einsum("ga,ga->g", cb, np.linalg.solve(cvc, cb[..., None])[..., 0])
    w = np.ones(3) / 3
    se = np.sqrt(np.maximum(np.einsum("r,grs,s->g", w, vb, w), 1e-12))
    p_pool = 2 * stats.t.sf(np.abs(Bt.mean(1) / se), n - k)
    return any_, het, p_pool


def calib(obs, null):
    null = np.sort(null)
    return (1 + len(null) - np.searchsorted(null, obs, side="left")) / (1 + len(null))


def bh(p):
    return int(multipletests(p, method="fdr_bh")[0].sum())


def main():
    paths, _ = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna" / "pb"
    loc = local_results("snrna")
    rng = np.random.default_rng(11)
    rows = []
    for f in sorted(root.glob("*.npz")):
        sub = f.stem
        z = np.load(f, allow_pickle=True); Y = z["logcpm"]
        s = pd.read_csv(root / f"{sub}_samples.csv")
        ok = (s["cps"].notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        s, Y = s[ok].reset_index(drop=True), Y[ok]
        donors = sorted(set.intersection(*[set(s[s.region == r].donor) for r in mr.REGIONS]))
        if len(donors) < 30:
            continue
        Ys, Cs, Cy = [], [], []
        for r in mr.REGIONS:
            sr = s[s.region == r].reset_index().set_index("donor").loc[donors]
            Ys.append(Y[sr["index"].to_numpy()]); C = mr.covs(sr); Cs.append(C)
            Cy.append(np.column_stack([C, np.log(sr.lib_size.to_numpy() / sr.n_nuclei.to_numpy())]))
        x = sr.cps.to_numpy(float)
        a0, h0, p0 = wald(Ys, x, Cs)
        _, _, py = wald(Ys, x, Cy)
        na, nh, npool = [], [], []
        for _ in range(N_PERM):
            a, h, pp = wald(Ys, rng.permutation(x), Cs)
            na.append(a); nh.append(h); npool.append((pp < .05).mean())
        na, nh = np.concatenate(na), np.concatenate(nh)
        row = {"subclass": sub, "n_donors": len(donors), "n_genes": Y.shape[1],
               "pooled_crossed_fdr": bh(p0), "pooled_crossed_yield_fdr": bh(py),
               "any_region_fdr_calibrated": bh(calib(a0, na)),
               "heterogeneity_fdr_calibrated": bh(calib(h0, nh)),
               "heterogeneity_fdr_nominal": bh(stats.chi2.sf(h0, 2)),
               "null_het_nominal_p05": round(float((stats.chi2.sf(nh, 2) < .05).mean()), 3),
               "null_any_nominal_p05": round(float((stats.chi2.sf(na, 3) < .05).mean()), 3),
               "null_pooled_p05": round(float(np.mean(npool)), 3)}
        rows.append(row); print(row, flush=True)
    out = pd.DataFrame(rows); out.to_csv(loc / "region_heterogeneity.csv", index=False)
    with pd.option_context("display.width", 250):
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
