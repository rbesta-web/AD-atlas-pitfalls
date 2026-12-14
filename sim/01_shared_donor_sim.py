"""Simulation with known truth: what do shared donors do to multi-region DE "sharing" and to
cross-region meta-analysis?

Data-generating model (per gene g, donor d, region r, cell c), log-scale expression:
  y = b0 + beta_r * PS_d + u_d + v_dr + e_c
  u_d ~ N(0, s_u^2)   donor effect SHARED across regions (genetics, agonal state, ...)
  v_dr ~ N(0, s_v^2)  donor-within-region effect
  e   ~ N(0, s_e^2)   cell noise
PS_d donor-level (as SEA-AD; regional PS highly correlated -> use one PS).
Scenarios for beta (per gene): null (all 0); region1-only (beta = delta in r1, 0 elsewhere);
truly shared (delta in all regions).

Analyses:
  A  Allen-style: per-gene model y ~ region*PS + (1|region) + (1|donor:region), cell level.
     Gaussian + balanced design -> equivalent to OLS on donor x region means with region-specific
     slopes and a common residual (checked against GPBoost for a few genes, --check).
     "Shared" = FDR<0.05 in every region. Pooled effect = combine_effects (random-effects, iterated)
     treating regions as independent.
  B  Crossed fix: add (1|donor) shared across regions: estimate region slopes and their covariance by
     GLS on donor x region means with compound-symmetric donor covariance; pooled effect uses the
     full covariance.
  C  Donor-split: region r estimated on its own disjoint donor subset.
Reported per scenario: per-region false positive rate, rate at which genes are called "shared",
type I error of the pooled (meta-analysed) effect, and cross-region correlation of slope estimates
under the null.
Writes results/sim/shared_donor_sim.csv and .json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.meta_analysis import combine_effects
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import local_results  # noqa: E402

D, R, NC = 80, 3, 40          # donors, regions, cells per donor-region
G = 2000                      # genes per scenario
S_E = 1.0                     # cell noise sd
S_V = 0.15                    # donor-within-region sd
DELTA = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--delta=")), 0.12))                 # true PS effect size where present


def simulate(rng, beta, s_u, ps):
    """Return donor x region means (D, R, G); the exact sufficient statistic for the Gaussian
    balanced nested model. Cell noise enters as N(0, S_E^2/NC)."""
    u = rng.normal(0, s_u, (D, 1, G))
    v = rng.normal(0, S_V, (D, R, G))
    e = rng.normal(0, S_E / np.sqrt(NC), (D, R, G))
    return beta[None, :, :] * ps[:, None, None] + u + v + e


def fit_nested(M, ps):
    """Allen-style: region-specific slopes, residual var shared across regions, regions treated as
    independent (donor:region intercept absorbs u+v). Returns slopes (R,G), se (R,G)."""
    x = ps - ps.mean()
    sxx = (x ** 2).sum()
    b = np.einsum("d,drg->rg", x, M - M.mean(0)) / sxx
    res = M - M.mean(0) - x[:, None, None] * b[None]
    s2 = (res ** 2).sum((0, 1)) / (R * (D - 2))
    se = np.sqrt(s2 / sxx)[None].repeat(R, 0)
    return b, se, D - 2


def fit_crossed(M, ps):
    """Crossed donor effect: region slopes as above (OLS is unbiased), but estimate the
    between-region residual covariance (compound symmetry) and use it for joint inference."""
    x = ps - ps.mean()
    sxx = (x ** 2).sum()
    b = np.einsum("d,drg->rg", x, M - M.mean(0)) / sxx
    res = M - M.mean(0) - x[:, None, None] * b[None]
    s2 = (res ** 2).sum((0, 1)) / (R * (D - 2))
    cov = np.einsum("drg,dsg->rsg", res, res) / (D - 2)
    off = (cov.sum((0, 1)) - np.trace(cov)) / (R * (R - 1))
    rho = np.clip(off / s2, -0.49, 0.999)
    return b, np.sqrt(s2 / sxx), rho


def pooled_p_naive(b, se):
    p = np.empty(b.shape[1])
    for g in range(b.shape[1]):
        res = combine_effects(b[:, g], se[:, g] ** 2, method_re="iterated")
        p[g] = 2 * stats.norm.sf(abs(res.mean_effect_re / res.sd_eff_w_re))
    return p


def pooled_p_crossed(b, se_common, rho):
    """Fixed-effect mean of R correlated estimates with equal variance s^2 and correlation rho:
    var(mean) = s^2 (1 + (R-1) rho) / R."""
    m = b.mean(0)
    v = se_common ** 2 * (1 + (R - 1) * rho) / R
    return 2 * stats.norm.sf(np.abs(m) / np.sqrt(v))


def region_tests(b, se, dof):
    p = 2 * stats.t.sf(np.abs(b / se), dof)
    q = np.vstack([multipletests(p[r], method="fdr_bh")[1] for r in range(R)])
    return p, q


def donor_split(rng, beta, s_u, ps_all):
    """Each region measured in its own disjoint third of donors (same total cells per region is
    not possible; this is the 'independent replication' benchmark at D/R donors per region)."""
    perm = rng.permutation(D)
    groups = np.array_split(perm, R)
    out_b, out_se = [], []
    for r, idx in enumerate(groups):
        M = simulate(rng, beta, s_u, ps_all)[idx][:, [r], :]
        x = ps_all[idx] - ps_all[idx].mean()
        sxx = (x ** 2).sum()
        b = np.einsum("d,dg->g", x, M[:, 0] - M[:, 0].mean(0)) / sxx
        res = M[:, 0] - M[:, 0].mean(0) - x[:, None] * b
        se = np.sqrt((res ** 2).sum(0) / (len(idx) - 2) / sxx)
        out_b.append(b); out_se.append(se)
    return np.array(out_b), np.array(out_se), len(groups[0]) - 2


def run(rng, scenario, s_u, n_rep):
    rows = []
    for rep in range(n_rep):
        ps = rng.uniform(0, 1, D)
        beta = np.zeros((R, G))
        truth_any = np.zeros(G, bool)
        if scenario == "region1_only":
            beta[0, : G // 10] = DELTA; truth_any[: G // 10] = True
        elif scenario == "shared":
            beta[:, : G // 10] = DELTA; truth_any[: G // 10] = True
        M = simulate(rng, beta, s_u, ps)
        b, se, dof = fit_nested(M, ps)
        p, q = region_tests(b, se, dof)
        sig = q < 0.05
        null_g = ~truth_any
        shared_call = sig.all(0)
        r1_hits = sig[0]
        bc, sec, rho = fit_crossed(M, ps)
        p_meta_naive = pooled_p_naive(b[:, null_g][:, :400], se[:, null_g][:, :400])
        p_meta_cross = pooled_p_crossed(bc[:, null_g], sec[null_g], rho[null_g])
        tc = np.corrcoef((b / se)[:, null_g])
        bs, ses, dofs = donor_split(rng, beta, s_u, ps)
        ps_, qs_ = region_tests(bs, ses, dofs)
        rows.append({
            "scenario": scenario, "s_u": s_u, "rep": rep,
            "fpr_region1_nominal": float((p[0][null_g] < 0.05).mean()),
            "null_tcorr_between_regions": float((tc.sum() - R) / (R * (R - 1))),
            "n_sig_region1": int(r1_hits.sum()),
            "frac_r1_hits_called_shared_nested": float(shared_call[r1_hits].mean()) if r1_hits.any() else np.nan,
            "frac_r1_hits_sig_p05_other_regions_nested": float(((p[1:] < 0.05).all(0))[r1_hits].mean()) if r1_hits.any() else np.nan,
            "frac_r1_hits_sig_p05_other_regions_split": float(((ps_[1:] < 0.05).all(0))[qs_[0] < 0.05].mean()) if (qs_[0] < 0.05).any() else np.nan,
            "frac_r1_hits_sig_p05_other_regions_split_raw": float(((ps_[1:] < 0.05).all(0))[ps_[0] < 0.001].mean()) if (ps_[0] < 0.001).any() else np.nan,
            "frac_r1_p001_sig_p05_other_nested": float(((p[1:] < 0.05).all(0))[p[0] < 0.001].mean()) if (p[0] < 0.001).any() else np.nan,
            "meta_typeI_naive": float((p_meta_naive < 0.05).mean()),
            "meta_typeI_crossed": float((p_meta_cross < 0.05).mean()),
        })
    return rows


def check_gpboost(seed=1, n_genes=5):
    """Fit the Allen formula with GPBoost at cell level for a few genes and compare slopes and
    SEs with the fast equivalent."""
    import gpboost as gpb
    rng = np.random.default_rng(seed)
    ps = rng.uniform(0, 1, D)
    beta = np.zeros((R, n_genes))
    u = rng.normal(0, 0.3, (D, 1, n_genes)); v = rng.normal(0, S_V, (D, R, n_genes))
    out = []
    for g in range(n_genes):
        dd, rr, yy = [], [], []
        for d in range(D):
            for r in range(R):
                y = u[d, 0, g] + v[d, r, g] + rng.normal(0, S_E, NC)
                dd += [d] * NC; rr += [r] * NC; yy += list(y)
        df = pd.DataFrame({"donor": dd, "region": rr, "y": yy})
        df["ps"] = ps[df.donor]
        X = pd.get_dummies(df.region, prefix="R", dtype=float)
        for r in range(R):
            X[f"R{r}_ps"] = X[f"R_{r}"] * df.ps
        grp = np.column_stack([df.region.astype(str), (df.donor.astype(str) + "_" + df.region.astype(str))])
        m = gpb.GPModel(group_data=grp, likelihood="gaussian")
        m.fit(y=df.y.to_numpy(), X=X)
        coefs = m.get_coef(std_err=True)
        if g == 0:
            print(coefs)
        M = df.groupby(["donor", "region"]).y.mean().unstack().to_numpy()[:, :, None]
        b, se, _ = fit_nested(M, ps)
        out.append({"gene": g, "gpb_slope_r0": float(coefs.loc["Param.", "R0_ps"]),
                    "gpb_se_r0": float(coefs.loc["Std. err.", "R0_ps"]),
                    "fast_slope_r0": float(b[0, 0]), "fast_se_r0": float(se[0, 0])})
    return pd.DataFrame(out)


def main():
    loc = local_results("sim")
    if "--check" in sys.argv:
        c = check_gpboost()
        c.to_csv(loc / "gpboost_equivalence.csv", index=False)
        print(c.round(4).to_string())
        return
    rng = np.random.default_rng(20261212)
    rows = []
    for s_u in ((0.0, 0.15, 0.2, 0.3, 0.5) if DELTA == 0.12 else (0.0, 0.2, 0.3)):
        for sc in ("null", "region1_only", "shared"):
            rows += run(rng, sc, s_u, n_rep=10)
            print(sc, s_u, flush=True)
    r = pd.DataFrame(rows)
    stem = f"shared_donor_sim_d{DELTA}" if DELTA != 0.12 else "shared_donor_sim"
    r.to_csv(loc / f"{stem}.csv", index=False)
    agg = r.groupby(["scenario", "s_u"]).mean(numeric_only=True).drop(columns="rep").round(3)
    (loc / f"{stem}.json").write_text(agg.reset_index().to_json(orient="records", indent=1))
    with pd.option_context("display.width", 300, "display.max_columns", 30):
        print(agg.T.to_string())


if __name__ == "__main__":
    main()

