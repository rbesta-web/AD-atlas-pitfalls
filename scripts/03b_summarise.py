"""Stage 3 summary: FDR, spillover audit, robust effects, pair heatmaps, CPS trends.

Robust effect (all must hold):
  - spillover-adjusted model ("spill"), gene is not a top marker of B,
  - BH FDR < 0.05 at both 30 and 50 um, same sign at both,
  - >= 2/3 of donors share the pooled sign at 30 um (crude replication across donors).
Spillover audit per (A, B): Spearman across genes between the base-model near effect at 15 um and
the gene's B-vs-A marker contrast (lfc_B - lfc_A). Strongly positive = effect looks like transcript
spillover from B into A.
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
    df = pd.concat([pd.read_parquet(f) for f in sorted(s3.glob("effects_*.parquet"))], ignore_index=True)
    lfc = pd.read_csv(s3 / "marker_lfc.csv", index_col=0)

    df["fdr"] = np.nan
    for m in df["model"].unique():
        i = (df["model"] == m) & df["p"].notna()
        df.loc[i, "fdr"] = multipletests(df.loc[i, "p"], method="fdr_bh")[1]

    # spillover audit
    aud = []
    b15 = df[(df.model == "base") & (df.r == 15)]
    for (a, b), g in b15.groupby(["A", "B"]):
        contrast = (lfc[b] - lfc[a]).loc[g["gene"]].to_numpy()
        rho = spearmanr(g["effect"], contrast, nan_policy="omit")[0]
        aud.append({"A": a, "B": b, "spill_signature_rho": rho,
                    "n_sig_base_15": int((g.fdr < 0.05).sum()),
                    "n_sig_base_15_markers": int(((g.fdr < 0.05) & g.is_B_marker).sum())})
    aud = pd.DataFrame(aud)

    # persistence + robustness
    sp = df[df.model == "spill"].set_index(["A", "B", "gene", "r"])
    w = sp[["effect", "fdr", "frac_donors_same_sign", "is_B_marker", "cps_slope", "cps_slope_p", "cps_spearman", "k_donors"]].unstack("r")
    ok = ((w[("fdr", 30)] < 0.05) & (w[("fdr", 50)] < 0.05) &
          (np.sign(w[("effect", 30)]) == np.sign(w[("effect", 50)])) &
          (w[("frac_donors_same_sign", 30)] >= 2 / 3) & (~w[("is_B_marker", 30)].astype(bool)))
    rob = w[ok]
    robust = pd.DataFrame({
        "effect30": rob[("effect", 30)], "effect50": rob[("effect", 50)], "fdr30": rob[("fdr", 30)],
        "fdr50": rob[("fdr", 50)], "frac_same_sign30": rob[("frac_donors_same_sign", 30)],
        "k_donors": rob[("k_donors", 30)], "cps_slope30": rob[("cps_slope", 30)],
        "cps_slope_p30": rob[("cps_slope_p", 30)], "cps_spearman30": rob[("cps_spearman", 30)]}).reset_index()
    if len(robust):
        robust["cps_fdr"] = multipletests(robust["cps_slope_p30"].fillna(1), method="fdr_bh")[1]
    robust = robust.sort_values("fdr30")
    robust.to_csv(loc / "robust_effects.csv", index=False)

    pair = robust.groupby(["A", "B"]).agg(n_genes=("gene", "size"),
                                          mean_abs_effect=("effect30", lambda x: np.abs(x).mean())).reset_index()
    pair = aud.merge(pair, on=["A", "B"], how="left").fillna({"n_genes": 0})
    pair.to_csv(loc / "pair_summary.csv", index=False)
    heat = pair.pivot(index="A", columns="B", values="n_genes")
    heat.to_csv(loc / "heatmap_n_robust_genes.csv")

    summ = {
        "n_tests_per_model": int((df.model == "base").sum()),
        "n_sig_base_fdr05": int(((df.model == "base") & (df.fdr < 0.05)).sum()),
        "n_sig_spill_fdr05": int(((df.model == "spill") & (df.fdr < 0.05)).sum()),
        "frac_base_sig_that_are_B_markers": float(df[(df.model == "base") & (df.fdr < 0.05)].is_B_marker.mean()),
        "n_robust_effects": int(len(robust)),
        "n_pairs_with_robust": int((pair.n_genes > 0).sum()),
        "n_robust_with_cps_trend_fdr10": int((robust.get("cps_fdr", pd.Series(dtype=float)) < 0.1).sum()),
        "median_spill_signature_rho": float(aud.spill_signature_rho.median()),
    }
    (loc / "stage3_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    print(pair.sort_values("n_genes", ascending=False).head(25).to_string())
    print(robust.head(30).to_string())
    if "cps_fdr" in robust:
        print(robust[robust.cps_fdr < 0.1].to_string())


if __name__ == "__main__":
    main()
