"""Shared-donor check for multi-region designs.

Data are donor x region pseudobulk matrices: a dict region -> DataFrame (donors x genes), with a
donor-level disease score `ps` (Series indexed by donor) and optional covariates per region.
"""
import numpy as np
import pandas as pd
from scipy import stats

from ._stats import bh, ols_t


def _aligned(expr: dict, ps: pd.Series):
    donors = sorted(set.intersection(*[set(df.index) for df in expr.values()]) & set(ps.dropna().index))
    return donors, {r: df.loc[donors].to_numpy(float) for r, df in expr.items()}, ps.loc[donors].to_numpy(float)


def crossed_pooled_test(expr: dict, ps: pd.Series):
    """Pooled disease effect across regions with donors shared: average the region-specific slopes
    and use the empirical between-region covariance of residuals (estimated per gene) for its
    variance. Returns DataFrame(gene, pooled_beta, se_naive, se_crossed, p_naive, p_crossed, rho)."""
    donors, Y, x = _aligned(expr, ps)
    regions = list(Y)
    xc = x - x.mean()
    sxx = (xc ** 2).sum()
    B, Rs = [], []
    for r in regions:
        Yr = Y[r] - Y[r].mean(0)
        b = xc @ Yr / sxx
        B.append(b); Rs.append(Yr - np.outer(xc, b))
    B = np.array(B); Rs = np.array(Rs)            # R x G, R x n x G
    n, R = len(donors), len(regions)
    cov = np.einsum("rng,sng->rsg", Rs, Rs) / (n - 2)
    var_b = cov / sxx                               # covariance of slopes across regions
    w = np.ones(R) / R
    var_naive = np.einsum("r,rrg->g", w ** 2, var_b)
    var_crossed = np.einsum("r,s,rsg->g", w, w, var_b)
    pooled = B.mean(0)
    se_n, se_c = np.sqrt(var_naive), np.sqrt(np.maximum(var_crossed, 1e-12))
    diag = np.sqrt(np.einsum("rrg->rg", cov))
    rho = (cov.sum((0, 1)) - np.einsum("rrg->g", cov)) / (R * (R - 1)) / np.maximum((diag ** 2).mean(0), 1e-12)
    genes = expr[regions[0]].columns
    return pd.DataFrame({"gene": genes, "pooled_beta": pooled, "se_naive": se_n, "se_crossed": se_c,
                         "p_naive": 2 * stats.norm.sf(np.abs(pooled / se_n)),
                         "p_crossed": 2 * stats.t.sf(np.abs(pooled / se_c), n - 2),
                         "residual_rho_across_regions": rho})


def shared_donor_check(expr: dict, ps: pd.Series, n_perm: int = 50, top_frac: float = 0.01,
                       seed: int = 0) -> dict:
    """Permutation null for cross-region sharing. The disease score is permuted across donors with
    the SAME permutation in every region, keeping donor structure while removing disease biology.
    For each region pair: correlation of per-gene t statistics and the share of region-1 top genes
    that are p<0.05 with the same sign in region 2 (expected 0.025 under independence)."""
    rng = np.random.default_rng(seed)
    donors, Y, x = _aligned(expr, ps)
    regions = list(Y)

    def pair_stats(xv):
        T, P = {}, {}
        for r in regions:
            _, _, t, p = ols_t(Y[r], xv)
            T[r], P[r] = t, p
        out = []
        for i, r1 in enumerate(regions):
            for r2 in regions[i + 1:]:
                top = np.argsort(P[r1])[: max(1, int(len(P[r1]) * top_frac))]
                share = np.mean((np.sign(T[r2][top]) == np.sign(T[r1][top])) & (P[r2][top] < 0.05))
                out.append((r1, r2, stats.spearmanr(T[r1], T[r2])[0], share))
        return out

    obs = pair_stats(x)
    null = [s for _ in range(n_perm) for s in pair_stats(rng.permutation(x))]
    nd = pd.DataFrame(null, columns=["r1", "r2", "t_corr", "shared_rate"])
    od = pd.DataFrame(obs, columns=["r1", "r2", "t_corr", "shared_rate"])
    pooled = crossed_pooled_test(expr, ps)
    return {"n_donors": len(donors), "observed": od, "null": nd,
            "null_shared_rate_median": float(nd.shared_rate.median()),
            "expected_shared_rate_if_independent": 0.025,
            "null_t_corr_median": float(nd.t_corr.median()),
            "pooled": pooled,
            "n_pooled_fdr05_naive": int((bh(pooled.p_naive.to_numpy()) < 0.05).sum()),
            "n_pooled_fdr05_crossed": int((bh(pooled.p_crossed.to_numpy()) < 0.05).sum())}
