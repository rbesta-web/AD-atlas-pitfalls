"""RNA-yield sensitivity of per-gene disease tests (pseudobulk, one region and cell type)."""
import numpy as np
import pandas as pd
from scipy import stats

from ._stats import bh, ols_t


def yield_sensitivity(expr: pd.DataFrame, ps: pd.Series, umis_per_nucleus: pd.Series,
                      covariates: pd.DataFrame = None, q_max: float = 0.05) -> dict:
    """expr: samples x genes (log CPM); ps: disease score per sample; umis_per_nucleus: per sample.

    Returns hit counts with and without log yield as a covariate, the yield-disease correlation,
    the share of genes whose variance yield explains above 10%, and a 'fragile' flag (more than half
    of the unadjusted hits are lost after adjustment)."""
    idx = expr.index
    x = ps.loc[idx].to_numpy(float)
    y = np.log(umis_per_nucleus.loc[idx].to_numpy(float))
    C = None if covariates is None else covariates.loc[idx].to_numpy(float)
    Y = expr.to_numpy(float)
    _, _, t0, p0 = ols_t(Y, x, C)
    C1 = y[:, None] if C is None else np.column_stack([C, y])
    _, _, t1, p1 = ols_t(Y, x, C1)
    q0, q1 = bh(p0), bh(p1)
    yz = (y - y.mean()) / y.std()
    Yc = Y - Y.mean(0)
    b = Yc.T @ yz / (yz @ yz)
    r2 = 1 - ((Yc - np.outer(yz, b)) ** 2).sum(0) / np.maximum((Yc ** 2).sum(0), 1e-12)
    n0, n1 = int((q0 < q_max).sum()), int((q1 < q_max).sum())
    lost = int(((q0 < q_max) & (q1 >= q_max)).sum())
    return {"n_hits_unadjusted": n0, "n_hits_adjusted": n1, "n_hits_lost": lost,
            "rho_yield_disease": float(stats.spearmanr(y, x)[0]),
            "frac_genes_yield_r2_gt_0.1": float((r2 > 0.1).mean()),
            "fragile": bool(n0 > 0 and lost / n0 > 0.5),
            "table": pd.DataFrame({"gene": expr.columns, "t_unadj": t0, "q_unadj": q0,
                                   "t_adj": t1, "q_adj": q1, "yield_r2": r2})}
