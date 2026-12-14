"""Stress test of the crossed-donor correction: type I error and power under harder,
more realistic variance structures than the balanced compound-symmetric base simulation.

Donor x region mean expression (the sufficient statistic of the Gaussian cell-level model):
  M[d,r] = beta * ps_d + load_r * u_d + w_d * ps_d + sv_r * v_dr + e_dr / sqrt(nc_dr),  some (d,r) missing
Scenarios vary one feature at a time from the base (D=80, R=3, 40 cells):
  base, unequal_region_noise, uneven_cells, missing_regions, donor_slopes, unstructured_corr,
  few_donors, all_hard (everything at once).
Methods for the pooled (all-region) disease effect:
  nested_meta   region-wise OLS slopes combined by iterated random-effects meta-analysis, regions
                treated as independent (the SEA-AD approach)
  crossed_lmm   GPBoost: region intercepts + common slope, random intercept per donor (crossed,
                shared across regions) and per donor:region; t test, df = donors - (R+1)
  donor_cluster OLS with region intercepts + common slope, donor-clustered (CR1) SE, t df = D-1
Truth: null (beta=0) for type I error; shared effect beta=DELTA in every region for power.
Writes results/sim/crossed_stress.csv.
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.meta_analysis import combine_effects
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "results" / "sim"
R, S_E, DELTA = 3, 1.0, 0.12
G = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--genes=")), 300))
REPS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--reps=")), 4))
JOBS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--jobs=")), 4))

BASE = dict(D=80, nc=40, s_u=0.2, sv=(0.15, 0.15, 0.15), load=(1, 1, 1), s_w=0.0, miss=0.0, uneven=False)
SCEN = {
    "base": {},
    "unequal_region_noise": dict(sv=(0.05, 0.15, 0.40)),
    "uneven_cells": dict(uneven=True),
    "missing_regions": dict(miss=0.3),
    "donor_slopes": dict(s_w=0.15),
    "unstructured_corr": dict(load=(1.0, 0.9, 0.3), sv=(0.10, 0.10, 0.30)),
    "few_donors": dict(D=30),
    "all_hard": dict(sv=(0.05, 0.15, 0.40), uneven=True, miss=0.3, s_w=0.15, load=(1.0, 0.9, 0.3), D=40),
}


def simulate(rng, p, beta):
    D = p["D"]
    ps = rng.uniform(0, 1, D)
    nc = rng.integers(5, 120, (D, R)) if p["uneven"] else np.full((D, R), p["nc"])
    u = rng.normal(0, p["s_u"], (D, G)); w = rng.normal(0, p["s_w"], (D, G)) if p["s_w"] else 0
    M = np.empty((D, R, G))
    for r in range(R):
        M[:, r] = (beta * ps[:, None] + p["load"][r] * u + w * ps[:, None]
                   + rng.normal(0, p["sv"][r], (D, G)) + rng.normal(0, S_E, (D, G)) / np.sqrt(nc[:, [r]]))
    obs = rng.random((D, R)) >= p["miss"]
    obs[obs.sum(1) == 0, 0] = True
    return ps, M, obs


def nested_meta(ps, M, obs):
    D = len(ps); b = np.empty((R, G)); v = np.empty((R, G))
    for r in range(R):
        k = obs[:, r]; x = ps[k] - ps[k].mean(); sxx = (x ** 2).sum()
        y = M[k, r] - M[k, r].mean(0)
        b[r] = x @ y / sxx
        res = y - np.outer(x, b[r])
        v[r] = (res ** 2).sum(0) / (k.sum() - 2) / sxx
    p = np.empty(G)
    for g in range(G):
        c = combine_effects(b[:, g], v[:, g], method_re="iterated")
        p[g] = 2 * stats.norm.sf(abs(c.mean_effect_re / c.sd_eff_w_re))
    return p


def long_form(ps, obs):
    d, r = np.nonzero(obs)
    X = np.zeros((len(d), R + 1)); X[np.arange(len(d)), r] = 1; X[:, R] = ps[d]
    return d, r, X


def donor_cluster(ps, M, obs):
    d, r, X = long_form(ps, obs); D = len(ps)
    Y = M[d, r]
    XtXi = np.linalg.inv(X.T @ X); B = XtXi @ X.T @ Y; E = Y - X @ B
    meat = np.zeros(G)
    for dd in range(D):
        k = d == dd
        if k.any():
            s = (X[k] @ XtXi)[:, R] @ E[k]  # contribution to the slope score
            meat += s ** 2
    n, kpar = len(d), X.shape[1]
    se = np.sqrt(meat * D / (D - 1) * (n - 1) / (n - kpar))
    return 2 * stats.t.sf(np.abs(B[R] / se), D - 1)


def crossed_lmm(ps, M, obs, genes):
    import gpboost as gpb
    d, r, X = long_form(ps, obs)
    grp = np.column_stack([d.astype(str), (d * 10 + r).astype(str)])
    out = []
    for g in genes:
        m = gpb.GPModel(group_data=grp, likelihood="gaussian")
        m.fit(y=M[d, r, g], X=X)
        c = m.get_coef(std_err=True)
        t = c.iloc[0, R] / c.iloc[1, R]
        out.append(2 * stats.t.sf(abs(t), len(ps) - (R + 1)))
    return np.array(out)


def one(scen, truth, rep):
    p = {**BASE, **SCEN[scen]}
    rng = np.random.default_rng(hash((scen, truth, rep)) % 2**32)
    ps, M, obs = simulate(rng, p, 0.0 if truth == "null" else DELTA)
    res = {"nested_meta": nested_meta(ps, M, obs), "donor_cluster": donor_cluster(ps, M, obs),
           "crossed_lmm": crossed_lmm(ps, M, obs, range(G))}
    return [{"scenario": scen, "truth": truth, "rep": rep, "method": k, "rate_p05": float((v < 0.05).mean())}
            for k, v in res.items()]


if __name__ == "__main__":
    jobs = [(s, t, k) for s in SCEN for t in ("null", "shared") for k in range(REPS)]
    rows = Parallel(n_jobs=JOBS, verbose=5)(delayed(one)(*j) for j in jobs)
    df = pd.DataFrame([x for r in rows for x in r])
    df.to_csv(OUT / "crossed_stress.csv", index=False)
    tab = df.groupby(["scenario", "truth", "method"]).rate_p05.mean().unstack(["truth", "method"]).round(3)
    with pd.option_context("display.width", 250):
        print(tab.loc[list(SCEN)])
