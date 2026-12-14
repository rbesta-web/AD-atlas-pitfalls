"""RNA-yield simulation: when does adjusting for UMIs per nucleus help, and when does it over-correct?

Pseudobulk model, n donors, G genes (log CPM scale):
  y_dg = beta_g * CPS_d + lambda_g * Yield_d + covariate noise + e_dg
  lambda_g ~ N(0, s_lambda^2): gene-specific sensitivity to yield (ambient RNA, nuclear integrity).
  10% of genes have beta_g = +/- delta (true disease genes).
Scenario "confound": Yield = rho * CPS_z + sqrt(1-rho^2) * noise   (yield is technical, correlated with
  disease by chance or sampling).
Scenario "mediator": disease lowers yield (Yield = rho * CPS_z + ...) AND disease effects act partly
  through yield: beta_g has an extra term kappa * lambda_g (part of the true disease effect looks like a
  yield effect). Adjusting removes real biology.
Reported per scenario x rho x s_lambda: FPR (null genes, p<0.05), FDR-hit counts, power (true genes,
FDR<0.05), unadjusted vs adjusted. Also the real-data rho(yield, CPS) and the fraction of gene variance
explained by yield for Pvalb, L5/6 NP, Lamp5, Vip, L6 CT in MTG, to place real cell types on the map.
Outputs results/sim/yield_sim.csv, yield_real_placement.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config, local_results  # noqa: E402

N, G, DELTA, REPS = 75, 3000, 1.0, 20


def tests(Y, x, C):
    X = np.column_stack([np.ones(len(x)), x] + ([C] if C is not None else []))
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y
    R = Y - X @ B
    dof = X.shape[0] - X.shape[1]
    t = B[1] / np.sqrt((R ** 2).sum(0) / dof * XtX_inv[1, 1])
    return 2 * stats.t.sf(np.abs(t), dof)


def one(rng, scenario, rho, s_lam, kappa=0.5):
    cps = rng.uniform(0, 1, N)
    cz = (cps - cps.mean()) / cps.std()
    yld = rho * cz + np.sqrt(1 - rho ** 2) * rng.normal(size=N)
    lam = rng.normal(0, s_lam, G)
    beta = np.zeros(G)
    true = np.zeros(G, bool); true[: G // 10] = True
    beta[true] = DELTA * rng.choice([-1, 1], true.sum())
    if scenario == "mediator":
        beta[true] = DELTA * np.sign(beta[true]) * 0.5 + kappa * 4 * lam[true]   # half the true effect runs through the yield-sensitive axis
    Y = np.outer(cps, beta) + np.outer(yld, lam) + rng.normal(0, 0.5, (N, G))
    out = {}
    for lab, C in (("unadj", None), ("adj", yld[:, None])):
        p = tests(Y, cps, C)
        q = multipletests(p, method="fdr_bh")[1]
        out[f"fpr_{lab}"] = float((p[~true] < 0.05).mean())
        out[f"false_fdr_hits_{lab}"] = int((q[~true] < 0.05).sum())
        out[f"power_{lab}"] = float((q[true] < 0.05).mean())
    return out


def real_placement(paths):
    root = Path(paths["data_root"]) / "data" / "results" / "snrna"
    rows = []
    for sub in ["Pvalb", "L56-NP", "Lamp5", "Lamp5-Lhx6", "L5-IT", "Vip", "L6-CT", "Chandelier", "L4-IT", "Sst"]:
        f = root / "pb" / f"{sub}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        s = pd.read_csv(root / "pb" / f"{sub}_samples.csv")
        m = ((s.region == "MTG") & s.cps.notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        Y = z["logcpm"][m]; sm = s[m]
        yld = np.log(sm.lib_size / sm.n_nuclei).to_numpy()
        yz = (yld - yld.mean()) / yld.std()
        Yc = Y - Y.mean(0)
        b = Yc.T @ yz / (yz @ yz)
        r2 = 1 - ((Yc - np.outer(yz, b)) ** 2).sum(0) / (Yc ** 2).sum(0)
        rows.append({"subclass": sub, "n": int(m.sum()), "rho_yield_cps": stats.spearmanr(yld, sm.cps)[0],
                     "median_r2_yield": float(np.median(r2)), "frac_genes_r2_gt_0.1": float((r2 > 0.1).mean())})
    return pd.DataFrame(rows)


def main():
    paths, _ = load_config()
    loc = local_results("sim")
    rng = np.random.default_rng(42)
    rows = []
    for scenario in ("confound", "mediator"):
        for rho in (0.0, -0.2, -0.4):
            for s_lam in (0.1, 0.3, 0.5):
                rs = [one(rng, scenario, rho, s_lam) for _ in range(REPS)]
                rows.append({"scenario": scenario, "rho": rho, "s_lambda": s_lam,
                             **pd.DataFrame(rs).mean().round(4).to_dict()})
    r = pd.DataFrame(rows)
    r.to_csv(loc / "yield_sim.csv", index=False)
    rp = real_placement(paths)
    rp.to_csv(loc / "yield_real_placement.csv", index=False)
    with pd.option_context("display.width", 250):
        print(r.to_string()); print(rp.round(3).to_string())


if __name__ == "__main__":
    main()

