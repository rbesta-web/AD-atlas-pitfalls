"""Tests on simulated data with known truth."""
import numpy as np
import pandas as pd

from adpitfalls import crossed_pooled_test, shared_donor_check, spillover_audit, yield_sensitivity


def _multiregion(seed=0, n=80, g=400, s_u=0.3, beta=0.0):
    rng = np.random.default_rng(seed)
    donors = [f"d{i}" for i in range(n)]
    ps = pd.Series(rng.uniform(0, 1, n), index=donors)
    u = rng.normal(0, s_u, (n, g))
    expr = {}
    for r in ("A", "B", "C"):
        y = u + rng.normal(0, 0.2, (n, g)) + beta * ps.to_numpy()[:, None]
        expr[r] = pd.DataFrame(y, index=donors, columns=[f"g{j}" for j in range(g)])
    return expr, ps


def test_crossed_test_calibrated_under_null():
    expr, ps = _multiregion(seed=1)
    res = crossed_pooled_test(expr, ps)
    assert 0.02 < (res.p_crossed < 0.05).mean() < 0.09
    assert (res.p_naive < 0.05).mean() > 0.10          # naive meta-analysis is anti-conservative
    assert res.residual_rho_across_regions.median() > 0.5


def test_crossed_test_detects_true_effect():
    expr, ps = _multiregion(seed=2, beta=0.6)
    res = crossed_pooled_test(expr, ps)
    assert (res.p_crossed < 0.05).mean() > 0.6


def test_shared_donor_null_sharing_exceeds_independence():
    expr, ps = _multiregion(seed=3)
    out = shared_donor_check(expr, ps, n_perm=10)
    assert out["null_shared_rate_median"] > 0.1


def test_yield_flags_confounded_lists():
    rng = np.random.default_rng(4)
    n, g = 75, 1000
    ps = pd.Series(rng.uniform(0, 1, n))
    y = np.exp(-0.8 * (ps - ps.mean()) / ps.std() * 0.4 + rng.normal(0, 0.3, n)) * 2000
    lam = rng.normal(0, 0.5, g)
    Y = np.outer(np.log(y) - np.log(y).mean(), lam) + rng.normal(0, 0.3, (n, g))
    out = yield_sensitivity(pd.DataFrame(Y), ps, pd.Series(y))
    assert out["n_hits_unadjusted"] > 50
    assert out["n_hits_adjusted"] < 0.1 * out["n_hits_unadjusted"]
    assert out["fragile"]


def test_spillover_audit_flags_marker_driven_hits():
    genes = [f"g{i}" for i in range(50)]
    lfc = pd.DataFrame({"A": np.r_[np.ones(10), -np.ones(10), np.zeros(30)],
                        "B": np.r_[np.zeros(10), np.ones(10), np.zeros(30)]},
                       index=genes)
    rows = []
    for r, scale in ((15, 1.0), (30, 0.6), (50, 0.3)):
        eff = lfc["B"].to_numpy() * scale
        q = np.where(lfc["B"].to_numpy() > 0, 1e-4, 0.5)
        rows.append(pd.DataFrame({"A": "A", "B": "B", "r": r, "gene": genes, "effect": eff, "q": q}))
    out = spillover_audit(pd.concat(rows), lfc)
    assert out["frac_hits_B_markers"] == 1.0
    assert out["n_strict"] == 0
    assert out["spill_rho_by_radius"][15] > 0.5
