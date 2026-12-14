"""Refit the Allen multiregion DE model on real SEA-AD nuclei: nested vs crossed donor effect.

Allen formula (their Methods): expr ~ Region*PS + Sex + Age + APOE4 + PMI + chemistry
                                       + (1|Region) + (1|Donor within Region), cell level, GPBoost.
Then region slopes meta-analysed across regions (statsmodels combine_effects, iterated RE).

Here, per subclass (argv), on real nuclei:
  * cells: severely affected donors excluded; up to 40 nuclei per donor x region (seeded subsample)
  * genes: >= 0.005 UMIs per nucleus (their filter), 300 sampled at random (seeded)
  * expression: ln(UP10K + 1) (the file's X), Gaussian likelihood
  * PS: SEA-AD CPS_Global (per-region Local PS is not in the public metadata)
Models per gene:
  N  nested  : Region*PS fixed + (1|Region) + (1|Donor:Region)  -> region slopes -> combine_effects
  C  crossed : PS + Region*PS deviations + (1|Region) + (1|Donor:Region) + (1|Donor) -> pooled PS slope
               tested directly (correct joint inference)
Runs: true PS and N_PERM donor-level permutations of PS (null; same permutation in all regions).
Outputs results/sim/refit_<sub>.csv (+ summary json).
"""
import json
import sys
import warnings
from pathlib import Path

import anndata as ad
import gpboost as gpb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from statsmodels.stats.meta_analysis import combine_effects
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config, local_results  # noqa: E402

warnings.filterwarnings("ignore")
import os
N_CELLS, SEED = 40, 20261212
N_GENES = int(os.environ.get("REFIT_GENES", 300)); N_PERM = int(os.environ.get("REFIT_PERM", 3))
TAG = os.environ.get("REFIT_TAG", "")
PS_COL = os.environ.get("REFIT_PS", "CPS_Global")
NGENES = os.environ.get("REFIT_NGENES", "0") == "1"


def load(sub, paths):
    dr = Path(paths["data_root"]) / "data"
    fn = dr / "raw" / "snRNA" / "cells" / f"SEAAD_{sub}_HIP_MEC_LEC_ITG_MTG_FI_STG_DFC_AnG_V1C_RNAseq_final-nuclei.2026-06-22.h5ad"
    a = ad.read_h5ad(fn, backed="r")
    o = a.obs
    keep = (o["Severely Affected Donor"].astype(str) != "Y") & o["Used in analysis"].astype(bool)
    o = o[keep]
    rng = np.random.default_rng(SEED)
    idx = (o.assign(_i=np.arange(len(a.obs))[keep.to_numpy()])
             .groupby(["Donor ID", "Brain Region"], observed=True)["_i"]
             .apply(lambda s: s.sample(min(len(s), N_CELLS), random_state=int(rng.integers(1e9)))))
    rows = np.sort(idx.to_numpy())
    X = a[rows].to_memory()
    raw = X.layers["UMIs"]
    upn = np.asarray(raw.mean(0)).ravel()
    ok = np.where(upn >= 0.005)[0]
    genes = np.sort(rng.choice(ok, min(N_GENES, len(ok)), replace=False))
    Y = X.X[:, genes].toarray() if hasattr(X.X, "toarray") else np.asarray(X.X[:, genes])
    obs = X.obs.copy()
    g = pd.read_csv(dr / "raw" / "snRNA" / "metadata" / "global_cps_multiregion.csv").set_index("donor_id")
    if PS_COL == "MTG_CPS":
        s = pd.read_csv(dr / "results" / "snrna" / "pb" / "Sst_samples.csv")
        g = s[s.region == "MTG"].drop_duplicates("donor").set_index("donor").rename(columns={"cps": "MTG_CPS"})
    obs["ps"] = obs["Donor ID"].astype(str).map(g[PS_COL])
    return obs, Y, X.var_names[genes].to_numpy()


def design(obs, ps):
    regions = sorted(obs["Brain Region"].astype(str).unique())
    reg = obs["Brain Region"].astype(str).to_numpy()
    cov = pd.DataFrame({
        "female": (obs["Sex"].astype(str) == "Female").astype(float).to_numpy() if "Sex" in obs else 0.0,
        "age": pd.to_numeric(obs.get("Age at Death"), errors="coerce").to_numpy(),
        "apoe4": obs["APOE Genotype"].astype(str).str.contains("4").astype(float).to_numpy(),
        "pmi": pd.to_numeric(obs.get("PMI"), errors="coerce").to_numpy(),
        "multiome": obs["method"].astype(str).str.contains("ulti").astype(float).to_numpy()})
    if NGENES:
        cov["log_genes"] = np.log(pd.to_numeric(obs["Genes detected"], errors="coerce").to_numpy())
    cov = cov.fillna(cov.mean())
    cov = (cov - cov.min()) / (cov.max() - cov.min()).replace(0, 1)
    Rd = pd.get_dummies(pd.Series(reg), dtype=float)[regions]
    XN = pd.concat([Rd.add_prefix("R_"), (Rd.mul(ps, axis=0)).add_prefix("S_"), cov], axis=1)
    dev = Rd.iloc[:, 1:].sub(Rd.iloc[:, 0], axis=0).mul(ps, axis=0).add_prefix("D_")   # sum-to-zero deviations
    XC = pd.concat([Rd.add_prefix("R_"), pd.Series(ps, name="PS"), dev, cov], axis=1)
    donor = obs["Donor ID"].astype(str).to_numpy()
    gN = np.column_stack([reg, np.char.add(np.char.add(donor.astype(str), "_"), reg.astype(str))])
    gC = np.column_stack([gN, donor])
    return regions, XN, XC, gN, gC


def fit_gene(y, regions, XN, XC, gN, gC):
    out = {}
    try:
        m = gpb.GPModel(group_data=gN, likelihood="gaussian")
        m.fit(y=y, X=XN)
        c = m.get_coef(std_err=True)
        b = np.array([c.loc["Param.", f"S_{r}"] for r in regions])
        se = np.array([c.loc["Std. err.", f"S_{r}"] for r in regions])
        out["region_p"] = 2 * stats.norm.sf(np.abs(b / se))
        res = combine_effects(b, se ** 2, method_re="iterated")
        out["meta_p_nested"] = float(2 * stats.norm.sf(abs(res.mean_effect_re / res.sd_eff_w_re)))
    except Exception:
        out["region_p"] = np.full(len(regions), np.nan); out["meta_p_nested"] = np.nan
    try:
        m = gpb.GPModel(group_data=gC, likelihood="gaussian")
        m.fit(y=y, X=XC)
        c = m.get_coef(std_err=True)
        z = abs(c.loc["Param.", "PS"] / c.loc["Std. err.", "PS"])
        out["pooled_p_crossed"] = float(2 * stats.norm.sf(z))
        out["pooled_p_crossed_t"] = float(2 * stats.t.sf(z, max(len(np.unique(gC[:, 2])) - 7, 1)))  # df = donors - donor-level covariates - 2
        cp = m.get_cov_pars()
        out["donor_var_share"] = float(cp.iloc[0, 3] / (cp.iloc[0, 2] + cp.iloc[0, 3])) if cp.shape[1] >= 4 else np.nan
    except Exception:
        out["pooled_p_crossed"] = np.nan; out["pooled_p_crossed_t"] = np.nan; out["donor_var_share"] = np.nan
    return out


def run(obs, Y, genes, ps, label, n_jobs):
    regions, XN, XC, gN, gC = design(obs, ps)
    res = Parallel(n_jobs=n_jobs)(delayed(fit_gene)(Y[:, j], regions, XN, XC, gN, gC) for j in range(Y.shape[1]))
    P = np.array([r["region_p"] for r in res])
    Q = np.column_stack([multipletests(np.nan_to_num(P[:, k], nan=1), method="fdr_bh")[1] for k in range(P.shape[1])])
    df = pd.DataFrame({"gene": genes, "run": label,
                       "meta_p_nested": [r["meta_p_nested"] for r in res],
                       "pooled_p_crossed": [r["pooled_p_crossed"] for r in res],
                       "pooled_p_crossed_t": [r["pooled_p_crossed_t"] for r in res],
                       "donor_var_share": [r["donor_var_share"] for r in res],
                       "n_regions_fdr05": (Q < 0.05).sum(1), "n_regions": P.shape[1],
                       "n_regions_p05": (P < 0.05).sum(1)})
    return df


def main():
    paths, _ = load_config()
    loc = local_results("sim")
    sub = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    obs, Y, genes = load(sub, paths)
    ok = obs.ps.notna().to_numpy()
    obs, Y = obs[ok].reset_index(drop=True), Y[ok]
    print(sub, obs.shape, Y.shape, obs["Brain Region"].nunique(), obs["Donor ID"].nunique(), flush=True)
    donors = obs["Donor ID"].astype(str)
    dps = obs.groupby(donors, observed=True).ps.first()
    rng = np.random.default_rng(SEED)
    out = [run(obs, Y, genes, obs.ps.to_numpy(), "true", n_jobs)]
    print("true done", flush=True)
    for k in range(N_PERM):
        perm = pd.Series(rng.permutation(dps.to_numpy()), index=dps.index)
        out.append(run(obs, Y, genes, donors.map(perm).to_numpy(), f"perm{k}", n_jobs))
        print("perm", k, flush=True)
    r = pd.concat(out, ignore_index=True)
    r.to_csv(loc / f"refit_{sub}{TAG}.csv", index=False)
    summ = {}
    for lab, d in (("true", r[r.run == "true"]), ("null", r[r.run != "true"])):
        nested_sig = multipletests(d.meta_p_nested.fillna(1), method="fdr_bh")[1] < 0.05
        cross_sig = multipletests(d.pooled_p_crossed.fillna(1), method="fdr_bh")[1] < 0.05
        anysig = d.n_regions_fdr05 > 0
        summ[lab] = {"n_genes": int(len(d)),
                     "meta_nested_nominal_p05": float((d.meta_p_nested < 0.05).mean()),
                     "pooled_crossed_nominal_p05": float((d.pooled_p_crossed < 0.05).mean()),
                     "pooled_crossed_t_nominal_p05": float((d.pooled_p_crossed_t < 0.05).mean()),
                     "crossed_t_fdr05": int((multipletests(d.pooled_p_crossed_t.fillna(1), method="fdr_bh")[1] < 0.05).sum()),
                     "meta_nested_fdr05": int(nested_sig.sum()), "pooled_crossed_fdr05": int(cross_sig.sum()),
                     "genes_sig_any_region": int(anysig.sum()),
                     "frac_sig_genes_p05_in_all_regions": float((d.n_regions_p05[anysig] == d.n_regions[anysig]).mean()) if anysig.any() else None,
                     "median_donor_var_share": float(d.donor_var_share.median())}
    (loc / f"refit_{sub}{TAG}.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()

