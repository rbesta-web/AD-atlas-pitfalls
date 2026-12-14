"""Check scan-3 hits (layer x CPS interaction in glia) against spillover.

1. Keep only genes that are not neuronal: mean expression in the glial subclass >= 2x the mean in
   any neuronal subclass (so neuron-to-glia spillover cannot create the signal).
2. For those (subclass, gene) pairs, recompute the interaction with a donor-level permutation test:
   statistic = variance across layers of the per-layer donor-pseudobulk CPS slope; null = CPS shuffled
   across donors (2,000 permutations). BH FDR over the tested pairs.
"""
import json

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from common import data_path, load_config, local_results

GLIA = ["Astrocyte", "Microglia-PVM", "Oligodendrocyte", "OPC", "Endothelial"]
LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]
NPERM = 2000


def slopes(pb, cps_map):
    out = []
    for L in LAYERS:
        d = pb[pb.layer == L]
        if len(d) < 10:
            out.append(np.nan); continue
        x = d.donor.map(cps_map).to_numpy()
        y = d.y.to_numpy()
        out.append(np.polyfit(x, y, 1)[0])
    return np.array(out)


def main():
    paths, params = load_config()
    loc = local_results("pivot")
    rng = np.random.default_rng(params["seed"])
    expr = np.load(data_path(paths, "stage0") / "lognorm.npy", mmap_mode="r")
    genes = pd.read_csv(data_path(paths, "stage0") / "genes.csv")["gene"].tolist()
    cells = pd.read_parquet(data_path(paths, "stage0") / "cells.parquet", columns=["donor", "subclass", "class"])
    cells["layer"] = pd.read_parquet(data_path(paths, "stage1") / "depth.parquet", columns=["layer"])["layer"].to_numpy()
    donors = pd.read_csv(data_path(paths, "stage0") / "donors.csv").set_index("donor")["cps"]
    excl = set(params["stage0"]["exclude_donors"])
    cells = cells[~cells.donor.isin(excl)]

    take = np.sort(rng.choice(cells.index.to_numpy(), 300000, replace=False))
    means = pd.DataFrame(np.asarray(expr[take]), columns=genes).groupby(cells.loc[take, "subclass"].to_numpy()).mean()
    neuronal = [s for s in means.index if s not in GLIA + ["VLMC"]]
    nmax = means.loc[neuronal].max()

    scan3 = pd.read_csv(loc / "scan3_layer_interaction.csv")
    rows = []
    donor_list = np.array(sorted(cells.donor.unique()))
    for sub in GLIA:
        keep = [g for g in genes if means.at[sub, g] >= 2 * nmax[g] and means.at[sub, g] > 0.05]
        f = cells[(cells.subclass == sub) & cells.layer.isin(LAYERS)]
        E = pd.DataFrame(np.asarray(expr[f.index.to_numpy()])[:, [genes.index(g) for g in keep]], columns=keep)
        E["donor"], E["layer"] = f.donor.to_numpy(), f.layer.to_numpy()
        n = E.groupby(["donor", "layer"]).size()
        pb = E.groupby(["donor", "layer"]).mean()[n >= 30].reset_index()
        perms = [dict(zip(donor_list, rng.permutation(donors.loc[donor_list].to_numpy()))) for _ in range(NPERM)]
        for g in keep:
            d = pb[["donor", "layer", g]].rename(columns={g: "y"})
            s = slopes(d, donors)
            stat = np.nanvar(s)
            null = np.array([np.nanvar(slopes(d, pm)) for pm in perms])
            p = (1 + (null >= stat).sum()) / (1 + NPERM)
            rows.append({"subclass": sub, "gene": g, "glia_mean": means.at[sub, g], "max_neuron_mean": nmax[g],
                         "perm_p": p, **{f"slope_{L}": v for L, v in zip(LAYERS, s)}})
    r = pd.DataFrame(rows)
    r["perm_fdr"] = multipletests(r.perm_p, method="fdr_bh")[1]
    r = r.merge(scan3[["subclass", "gene", "fdr_interaction"]], on=["subclass", "gene"], how="left")
    r.sort_values("perm_p").to_csv(loc / "glia_layer_check.csv", index=False)
    summ = {"n_glial_specific_pairs_tested": len(r), "n_perm_fdr05": int((r.perm_fdr < 0.05).sum()),
            "n_perm_fdr10": int((r.perm_fdr < 0.10).sum()),
            "scan3_hits_fdr05_total": int((scan3.fdr_interaction < 0.05).sum()),
            "scan3_hits_fdr05_that_are_glia_specific": int((r.fdr_interaction < 0.05).sum())}
    (loc / "glia_layer_check.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    with pd.option_context("display.width", 250):
        print(r.sort_values("perm_p").head(15).round(3).to_string())


if __name__ == "__main__":
    main()
