"""Small shared helpers: vectorised OLS over many genes, BH FDR."""
import numpy as np
from scipy import stats


def ols_t(Y, x, C=None):
    """Regress every column of Y (n x G) on x (n) plus covariates C (n x k).

    Returns (beta, se, t, p) for the coefficient on x, each of length G.
    """
    Y = np.asarray(Y, float)
    x = np.asarray(x, float)
    cols = [np.ones(len(x)), x]
    if C is not None:
        C = np.asarray(C, float)
        cols.append(C if C.ndim == 2 else C[:, None])
    X = np.column_stack(cols)
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y
    R = Y - X @ B
    dof = X.shape[0] - np.linalg.matrix_rank(X)
    se = np.sqrt((R ** 2).sum(0) / max(dof, 1) * XtX_inv[1, 1])
    t = B[1] / se
    return B[1], se, t, 2 * stats.t.sf(np.abs(t), max(dof, 1))


def bh(p):
    """Benjamini-Hochberg q-values; NaN p-values are treated as 1."""
    p = np.where(np.isfinite(p), p, 1.0)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out
