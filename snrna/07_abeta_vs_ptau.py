"""Amyloid vs tau for the brain-wide program, using SEA-AD continuous global pseudo-progression
components (CPS_Global_ABeta, CPS_Global_pTau; Multiregion_2026/viewer metadata).

Per subclass x region, residualised program score (results/snrna/program_scores.csv) is correlated
with each component, and with each controlling for the other (partial Spearman). Summaries per region
and overall; sign test across subclass x region pairs for |partial_abeta| > |partial_ptau|.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config, local_results  # noqa: E402


def resid(y, z):
    Z = np.column_stack([np.ones(len(z)), z])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return y - Z @ b


def pspear(x, y, z):
    rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
    return stats.pearsonr(resid(rx, rz), resid(ry, rz))[0]


def main():
    paths, _ = load_config()
    raw = Path(paths["data_root"]) / "data" / "raw" / "snRNA" / "metadata"
    loc = local_results("snrna")
    g = pd.read_csv(raw / "global_cps_multiregion.csv").set_index("donor_id")
    sc = pd.read_csv(loc / "program_scores.csv").join(g, on="donor")
    rows = []
    for (sub, reg), d in sc.dropna(subset=["CPS_Global_ABeta", "CPS_Global_pTau"]).groupby(["subclass", "region"]):
        if len(d) < 15:
            continue
        a, t, y = d.CPS_Global_ABeta.to_numpy(), d.CPS_Global_pTau.to_numpy(), d.score.to_numpy()
        rows.append({"subclass": sub, "region": reg, "n": len(d),
                     "rho_global": stats.spearmanr(d.CPS_Global, y)[0], "rho_mtg_cps": stats.spearmanr(d.cps, y)[0],
                     "rho_abeta": stats.spearmanr(a, y)[0], "rho_ptau": stats.spearmanr(t, y)[0],
                     "partial_abeta": pspear(a, y, t), "partial_ptau": pspear(t, y, a)})
    r = pd.DataFrame(rows)
    r.to_csv(loc / "abeta_vs_ptau.csv", index=False)
    wins = (r.partial_ptau.abs() > r.partial_abeta.abs())
    summ = {"n_pairs": len(r), "frac_ptau_stronger": float(wins.mean()),
            "sign_test_p": float(stats.binomtest(int(wins.sum()), len(r)).pvalue),
            "median": r[["rho_global", "rho_mtg_cps", "rho_abeta", "rho_ptau", "partial_abeta", "partial_ptau"]].median().round(3).to_dict(),
            "abeta_ptau_corr_donors": float(stats.spearmanr(g.CPS_Global_ABeta, g.CPS_Global_pTau)[0])}
    (loc / "abeta_vs_ptau.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    with pd.option_context("display.width", 200):
        print(r.groupby("region")[["rho_global", "rho_abeta", "rho_ptau", "partial_abeta", "partial_ptau"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
