"""Is the shared-donor inflation specific to one DE method? Pseudobulk, same-donor permutation null.

Per subclass, donors present in MTG, DFC and MEC (all with a pseudo-progression score), log CPM,
covariates sex, age, PMI, RIN, log nuclei. CPS is permuted across donors (one permutation used in
every region: donor structure kept, disease biology removed). Pooled cross-region disease tests:
  fe_meta     : inverse-variance fixed-effect meta of per-region OLS slopes (regions independent)
  re_meta     : DerSimonian-Laird random-effects meta (as used by the Allen preprint, via statsmodels)
  limma_meta  : per-region empirical-Bayes moderated t (limma-style variance shrinkage), Stouffer
  crossed     : average of region slopes with the empirical cross-region covariance (adpitfalls)
  donor_mean  : average expression over regions per donor, then a single OLS (one test per donor)
Report the fraction of genes with p < 0.05 (should be 0.05) across permutations.
Outputs results/snrna/method_robustness.csv.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats, special

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "package" / "src"))
from common import load_config, local_results  # noqa: E402

REGIONS = ["MTG", "DFC", "MEC"]
N_PERM = int(os.environ.get("MR_PERM", 20)); N_GENES = int(os.environ.get("MR_GENES", 2000)); SEED = 5
SUFFIX = os.environ.get("MR_TAG", "")


def covs(s):
    c = pd.DataFrame({"male": (s["Sex"] == "Male").astype(float).to_numpy(),
                      "age": pd.to_numeric(s["Age at Death"], errors="coerce").to_numpy(),
                      "pmi": pd.to_numeric(s["PMI"], errors="coerce").to_numpy(),
                      "rin": pd.to_numeric(s["RIN"], errors="coerce").to_numpy(),
                      "lognuc": np.log(s["n_nuclei"].to_numpy())})
    return c.fillna(c.mean()).to_numpy()


def fit(Y, x, C):
    X = np.column_stack([np.ones(len(x)), x, C])
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y
    R = Y - X @ B
    dof = X.shape[0] - X.shape[1]
    s2 = (R ** 2).sum(0) / dof
    return B[1], s2, XtX_inv[1, 1], dof, R


def ebayes(s2, d):
    """limma's squeezeVar via method of moments on log variances."""
    z = np.log(s2)
    e = z - special.digamma(d / 2) + np.log(d / 2)
    ev = np.var(e, ddof=1) - special.polygamma(1, d / 2)
    d0 = 2 * _trigamma_inv(ev) if ev > 0 else np.inf
    s02 = np.exp(np.mean(e) + special.digamma(d0 / 2) - np.log(d0 / 2)) if np.isfinite(d0) else np.exp(np.mean(e))
    post = (d0 * s02 + d * s2) / (d0 + d) if np.isfinite(d0) else np.full_like(s2, s02)
    return post, d0 + d if np.isfinite(d0) else 1e6


def _trigamma_inv(y):
    x = 0.5 + 1 / y
    for _ in range(50):
        tri = special.polygamma(1, x)
        dif = tri * (1 - tri / y) / special.polygamma(2, x)
        x = x + dif
        if np.all(np.abs(-dif / x) < 1e-8):
            break
    return x


def pooled_tests(Ys, x, Cs):
    B, V, Tm, Rs = [], [], [], []
    for Y, C in zip(Ys, Cs):
        b, s2, c11, dof, R = fit(Y, x, C)
        B.append(b); V.append(s2 * c11); Rs.append(R)
        post, dtot = ebayes(s2, dof)
        Tm.append(stats.norm.isf(stats.t.sf(b / np.sqrt(post * c11), dtot)))   # signed z of moderated t
    B, V, Tm = np.array(B), np.array(V), np.array(Tm)
    R = len(Ys)
    w = 1 / V
    fe = (w * B).sum(0) / w.sum(0); p_fe = 2 * stats.norm.sf(np.abs(fe * np.sqrt(w.sum(0))))
    Q = (w * (B - fe) ** 2).sum(0)
    c = w.sum(0) - (w ** 2).sum(0) / w.sum(0)
    tau2 = np.maximum(0, (Q - (R - 1)) / c)
    wr = 1 / (V + tau2)
    re = (wr * B).sum(0) / wr.sum(0); p_re = 2 * stats.norm.sf(np.abs(re * np.sqrt(wr.sum(0))))
    p_li = 2 * stats.norm.sf(np.abs(Tm.sum(0) / np.sqrt(R)))
    # crossed: empirical covariance of slopes from residual covariance across regions
    Rs = np.array(Rs)
    n = len(x)
    cov = np.einsum("rng,sng->rsg", Rs, Rs) / (n - Cs[0].shape[1] - 2)
    c11 = V / np.einsum("rrg->rg", cov)          # per region x11 element of (X'X)^-1
    vb = cov * np.sqrt(c11[:, None, :] * c11[None, :, :])
    wv = np.ones(R) / R
    pooled = B.mean(0)
    se = np.sqrt(np.maximum(np.einsum("r,s,rsg->g", wv, wv, vb), 1e-12))
    p_cr = 2 * stats.t.sf(np.abs(pooled / se), n - Cs[0].shape[1] - 2)
    Ym = np.mean(Ys, axis=0)
    b, s2, c11m, dof, _ = fit(Ym, x, np.mean(Cs, axis=0))
    p_dm = 2 * stats.t.sf(np.abs(b / np.sqrt(s2 * c11m)), dof)
    return {"fe_meta": p_fe, "re_meta": p_re, "limma_meta": p_li, "crossed": p_cr, "donor_mean": p_dm}


def main():
    paths, _ = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna"
    loc = local_results("snrna")
    rng = np.random.default_rng(SEED)
    rows = []
    for f in sorted((root / "pb").glob("*.npz")):
        sub = f.stem
        z = np.load(f, allow_pickle=True)
        Y = z["logcpm"]
        s = pd.read_csv(root / "pb" / f"{sub}_samples.csv")
        ok = (s["cps"].notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        s, Y = s[ok].reset_index(drop=True), Y[ok]
        donors = sorted(set.intersection(*[set(s[s.region == r].donor) for r in REGIONS]))
        if len(donors) < 30:
            continue
        gsel = np.sort(rng.choice(Y.shape[1], min(N_GENES, Y.shape[1]), replace=False))
        Ys, Cs = [], []
        for r in REGIONS:
            sr = s[s.region == r].reset_index()
            sr = sr.set_index("donor").loc[donors]
            Ys.append(Y[sr["index"].to_numpy()][:, gsel]); Cs.append(covs(sr))
        x0 = sr.cps.to_numpy(float)
        for k in range(N_PERM):
            P = pooled_tests(Ys, rng.permutation(x0), Cs)
            rows.append({"subclass": sub, "perm": k, "n_donors": len(donors),
                         **{m: float((p < 0.05).mean()) for m, p in P.items()}})
        print(sub, len(donors), pd.DataFrame(rows)[lambda d: d.subclass == sub].iloc[:, 3:].mean().round(3).to_dict(), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(loc / f"method_robustness{SUFFIX}.csv", index=False)
    print(df.iloc[:, 3:].describe().round(3).to_string())


if __name__ == "__main__":
    main()
