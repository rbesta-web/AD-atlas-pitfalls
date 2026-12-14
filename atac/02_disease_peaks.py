"""Disease-associated chromatin accessibility per glial subclass and region.

Pseudobulk donor x region (summed over supertypes). Severely affected donors excluded; groups with
>= 20 nuclei. Peaks kept if CPM >= 5 in >= 25% of samples. log2(CPM+1).
Model per peak: acc ~ CPS + male + age + PMI + log nuclei + log counts-per-nucleus + mean TSS
  CPS = MTG continuous pseudo-progression (primary); CPS_Global as sensitivity.
  Immune sensitivity: + fraction of nuclei in disease-associated microglia supertypes.
Outputs (AD-data results/atac/de/<sub>.parquet; local results/atac/*):
  de_counts.csv, mtg_split_replication.csv, cross_region_heldout.csv
Cross-region held-out test: MTG peaks discovered in donor half A (top 500 |t|), signed score in other
regions in donor half B only; r with CPS after covariates; 20 splits; random-peak null.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config, local_results  # noqa: E402

DAM = {"Micro-PVM_3-SEAAD", "Micro-PVM_2_3-SEAAD", "Micro-PVM_4-SEAAD", "Micro-PVM_2_1-SEAAD"}
N_SPLIT, N_TOP = 20, 500


def load(sub, root, cps, gcps):
    pb = root / "pb"
    C = sp.load_npz(pb / f"{sub}_counts.npz").toarray().astype(np.float64)
    g = pd.read_csv(pb / f"{sub}_groups.csv")
    peaks = pd.read_csv(pb / f"{sub}_peaks.csv").peak.to_numpy()
    g["dam"] = g.supertype.isin(DAM) * g.n_nuclei
    g["key"] = g.donor + "|" + g.region
    codes, uniq = pd.factorize(g.key)
    ind = sp.csr_matrix((np.ones(len(g)), (codes, np.arange(len(g)))), shape=(len(uniq), len(g)))
    M = ind @ C
    w = g.n_nuclei.to_numpy()
    s = pd.DataFrame({"key": uniq})
    s[["donor", "region"]] = s.key.str.split("|", expand=True)
    s["n_nuclei"] = ind @ w
    s["dam_frac"] = (ind @ g.dam.to_numpy()) / s.n_nuclei
    s["mean_tss"] = (ind @ (g.mean_tss.to_numpy() * w)) / s.n_nuclei
    s["lib"] = M.sum(1)
    first = g.drop_duplicates("key").set_index("key")
    for c in ["Sex", "Age at Death", "PMI", "Severely Affected Donor"]:
        s[c] = first.loc[s.key, c].to_numpy()
    s["cps"] = s.donor.map(cps)
    s["gcps"] = s.donor.map(gcps)
    ok = (s.n_nuclei >= 20) & s.cps.notna() & (s["Severely Affected Donor"].astype(str) != "Y")
    s, M = s[ok].reset_index(drop=True), M[ok.to_numpy()]
    cpm = M / M.sum(1, keepdims=True) * 1e6
    keep = (cpm >= 5).mean(0) >= 0.25
    return s, np.log2(cpm[:, keep] + 1), peaks[keep]


def covs(s, dam=False):
    c = pd.DataFrame({"male": (s["Sex"] == "Male").astype(float).to_numpy(),
                      "age": pd.to_numeric(s["Age at Death"], errors="coerce").to_numpy(),
                      "pmi": pd.to_numeric(s["PMI"], errors="coerce").to_numpy(),
                      "lognuc": np.log(s.n_nuclei.to_numpy()),
                      "logdepth": np.log(s.lib.to_numpy() / s.n_nuclei.to_numpy()),
                      "tss": s.mean_tss.to_numpy()})
    if dam:
        c["dam"] = s.dam_frac.to_numpy()
    return c.fillna(c.mean()).to_numpy()


def ols_t(Y, x, C):
    X = np.column_stack([np.ones(len(x)), x, C])
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y
    R = Y - X @ B
    dof = X.shape[0] - X.shape[1]
    t = B[1] / np.sqrt((R ** 2).sum(0) / dof * XtX_inv[1, 1])
    return B[1], t, 2 * stats.t.sf(np.abs(t), dof)


def resid(y, C):
    C1 = np.column_stack([np.ones(len(C)), C])
    b, *_ = np.linalg.lstsq(C1, y, rcond=None)
    return y - C1 @ b


def score_r(Y, idx, sign, x, C):
    Z = Y[:, idx]
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    return stats.pearsonr(resid((Z * sign).mean(1), C), resid(x, C))[0]


def main():
    paths, params = load_config()
    dr = Path(paths["data_root"]) / "data"
    root = dr / "results" / "atac"
    (root / "de").mkdir(parents=True, exist_ok=True)
    loc = local_results("atac")
    rng = np.random.default_rng(params["seed"])
    cps = pd.read_csv(dr / "results" / "snrna" / "donors.csv").set_index("donor")["cps"]
    gcps = pd.read_csv(dr / "raw" / "snRNA" / "metadata" / "global_cps_multiregion.csv").set_index("donor_id")["CPS_Global"]
    subs = sys.argv[1:]
    cnt, rep, xr = [], [], []
    for sub in subs:
        s, Y, peaks = load(sub, root, cps, gcps)
        print(sub, s.shape, Y.shape, s.groupby("region").size().to_dict(), flush=True)
        de = []
        for reg in sorted(s.region.unique()):
            m = (s.region == reg).to_numpy()
            if m.sum() < 20:
                continue
            sm, Ym = s[m], Y[m]
            row = {"subclass": sub, "region": reg, "n": int(m.sum()),
                   "rho_depth_cps": stats.spearmanr(np.log(sm.lib / sm.n_nuclei), sm.cps)[0],
                   "rho_tss_cps": stats.spearmanr(sm.mean_tss, sm.cps)[0],
                   "rho_dam_cps": stats.spearmanr(sm.dam_frac, sm.cps)[0] if sub == "Immune" else np.nan}
            for lab, x, C in (("cps", sm.cps.to_numpy(), covs(sm)),
                              ("gcps", sm.gcps.to_numpy(), covs(sm)),
                              ("cps_damadj", sm.cps.to_numpy(), covs(sm, True))):
                if lab == "cps_damadj" and sub != "Immune":
                    continue
                ok = np.isfinite(x)
                b, t, p = ols_t(Ym[ok], x[ok], C[ok])
                q = multipletests(p, method="fdr_bh")[1]
                row[f"n_fdr05_{lab}"] = int((q < 0.05).sum())
                row[f"n_fdr05_up_{lab}"] = int(((q < 0.05) & (t > 0)).sum())
                if lab == "cps":
                    de.append(pd.DataFrame({"region": reg, "peak": peaks, "beta": b, "t": t, "p": p, "q": q}))
            cnt.append(row)
        pd.concat(de).to_parquet(root / "de" / f"{sub}.parquet")
        # held-out donor splits
        donors = np.array(sorted(s.donor.unique()))
        mtg = (s.region == "MTG").to_numpy()
        for k in range(N_SPLIT):
            A = set(rng.choice(donors, len(donors) // 2, replace=False))
            inA = s.donor.isin(A).to_numpy()
            mA = mtg & inA
            _, tA, pA = ols_t(Y[mA], s.cps[mA].to_numpy(), covs(s[mA]))
            mB = mtg & ~inA
            _, tB, pB = ols_t(Y[mB], s.cps[mB].to_numpy(), covs(s[mB]))
            disc = pA < 1e-3
            rep.append({"subclass": sub, "split": k, "n_disc": int(disc.sum()),
                        "rep_rate": float(((np.sign(tB) == np.sign(tA)) & (pB < 0.05))[disc].mean()) if disc.any() else np.nan,
                        "sign_agree": float((np.sign(tB) == np.sign(tA))[disc].mean()) if disc.any() else np.nan,
                        "t_corr_all": float(stats.spearmanr(tA, tB)[0])})
            idx = np.argsort(-np.abs(tA))[:N_TOP]
            sign = np.sign(tA[idx])
            for reg in s.region.unique():
                m = (s.region == reg).to_numpy() & ~inA
                if m.sum() < 12:
                    continue
                C = covs(s[m])
                ridx = rng.choice(Y.shape[1], N_TOP, replace=False)
                xr.append({"subclass": sub, "region": reg, "split": k, "n": int(m.sum()),
                           "r_program": score_r(Y[m], idx, sign, s.cps[m].to_numpy(), C),
                           "r_random": abs(score_r(Y[m], ridx, rng.choice([-1, 1], N_TOP), s.cps[m].to_numpy(), C))})
    cnt = pd.DataFrame(cnt); rep = pd.DataFrame(rep); xr = pd.DataFrame(xr)
    tag = "_".join(subs)
    cnt.to_csv(loc / f"de_counts_{tag}.csv", index=False)
    rep.to_csv(loc / f"mtg_split_replication_{tag}.csv", index=False)
    xr.to_csv(loc / f"cross_region_heldout_{tag}.csv", index=False)
    with pd.option_context("display.width", 250):
        print(cnt.round(3).to_string())
        print(rep.groupby("subclass")[["n_disc", "rep_rate", "sign_agree", "t_corr_all"]].median().round(3).to_string())
        print(xr.groupby(["subclass", "region"])[["r_program", "r_random"]].median().round(3).unstack(0).to_string())


if __name__ == "__main__":
    main()
