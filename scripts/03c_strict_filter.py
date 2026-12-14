"""Strict spillover filter on Stage 3 robust effects.

Spillover predicts (i) genes enriched in B relative to A go UP in near A cells and (ii) because of
per-cell normalisation, genes enriched in A relative to B go DOWN (dilution). So an effect is only
'spillover-proof' if the gene is expressed at similar levels in A and B: |lfc_B - lfc_A| < thr.
Also reports how the spillover signature (Spearman of effect vs B-A contrast) varies with radius.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from common import data_path, load_config, local_results


def main():
    paths, params = load_config()
    s3 = data_path(paths, "stage3")
    loc = local_results("stage3")
    lfc = pd.read_csv(s3 / "marker_lfc.csv", index_col=0)
    rob = pd.read_csv(loc / "robust_effects.csv")
    rob["contrast"] = [lfc.at[g, b] - lfc.at[g, a] for a, b, g in zip(rob.A, rob.B, rob.gene)]
    rob["spill_consistent"] = np.sign(rob.effect30) == np.sign(rob.contrast)
    out = {"n_robust": len(rob), "frac_spill_consistent_sign": float(rob.spill_consistent.mean())}
    for thr in [0.05, 0.1, 0.2]:
        s = rob[rob.contrast.abs() < thr]
        out[f"n_strict_abs_contrast_lt_{thr}"] = int(len(s))
        out[f"n_pairs_strict_lt_{thr}"] = int(s.groupby(["A", "B"]).ngroups)
    strict = rob[(rob.contrast.abs() < 0.1) & (rob.A != rob.B)].copy()
    strict["cps_fdr_strict"] = multipletests(strict.cps_slope_p30.fillna(1), method="fdr_bh")[1] if len(strict) else []
    strict.sort_values("fdr30").to_csv(loc / "strict_effects.csv", index=False)
    out["n_strict_excl_self_pairs"] = int(len(strict))
    out["n_strict_cps_trend_fdr10"] = int((strict.cps_fdr_strict < 0.1).sum()) if len(strict) else 0

    # spillover signature vs radius (base model)
    df = pd.concat([pd.read_parquet(f, columns=["A", "B", "r", "model", "gene", "effect"])
                    for f in s3.glob("effects_*.parquet")])
    df = df[(df.model == "base") & (df.A != df.B)]
    sig = []
    for (a, b, r), g in df.groupby(["A", "B", "r"]):
        c = (lfc[b] - lfc[a]).loc[g.gene].to_numpy()
        sig.append({"A": a, "B": b, "r": r, "rho": spearmanr(g.effect, c, nan_policy="omit")[0]})
    sig = pd.DataFrame(sig)
    sig.to_csv(loc / "spill_signature_by_radius.csv", index=False)
    out["spill_signature_median_by_r"] = sig.groupby("r").rho.median().round(3).to_dict()
    out["frac_pairs_rho_gt_0.3_by_r"] = sig.groupby("r").rho.apply(lambda x: float((x > 0.3).mean())).round(3).to_dict()
    (loc / "strict_summary.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))
    print(strict.sort_values("fdr30").head(25)[["A", "B", "gene", "effect30", "effect50", "fdr30", "contrast", "frac_same_sign30", "cps_spearman30", "cps_fdr_strict"]].to_string())
    print(strict.groupby(["A", "B"]).size().sort_values(ascending=False).head(15).to_string())


if __name__ == "__main__":
    main()
