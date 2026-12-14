"""Known-biology go/no-go gate (PROTOCOL section 8).

1. Sst and supragranular IT (L2/3 IT) clocks track CPS: Spearman >= min_spearman and
   beat the CPS-shuffle null (p < 0.05).
2. Disease-associated microglia score ahead of homeostatic ones: within each donor,
   mean held-out clock score of each microglia supertype minus that of the homeostatic
   reference supertype; Wilcoxon signed-rank across donors.
   Supertype roles are an assumption (see DAM / HOMEOSTATIC below) and are reported
   for every supertype so they can be re-read.
Writes results/stage2/gate.json and results/stage2/microglia_supertypes.csv.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import data_path, load_config, local_results

HOMEOSTATIC = "Micro-PVM_2"
DAM = ["Micro-PVM_3-SEAAD"]


def main():
    paths, params = load_config()
    loc = local_results("stage2")
    acc = pd.read_csv(loc / "clock_accuracy.csv").set_index("subclass")
    cells = pd.read_parquet(data_path(paths, "stage0") / "cells.parquet", columns=["supertype", "donor"])
    gate = {"min_spearman": params["stage2"]["min_spearman"]}
    for s in ["Sst", "L2/3 IT"]:
        r = acc.loc[s]
        gate[s] = {"spearman": float(r.spearman), "p_shuffle": float(r.p_shuffle), "passes": bool(r.passes)}

    sc = pd.read_parquet(data_path(paths, "stage2") / "scores_Microglia-PVM.parquet")
    sc["supertype"] = cells["supertype"].to_numpy()[sc["row"].to_numpy()]
    m = sc.groupby(["donor", "supertype"])["score"].agg(["mean", "size"]).reset_index()
    m = m[m["size"] >= 20]
    wide = m.pivot(index="donor", columns="supertype", values="mean")
    rows = []
    for st in wide.columns:
        if st == HOMEOSTATIC:
            continue
        diff = (wide[st] - wide[HOMEOSTATIC]).dropna()
        p = float(wilcoxon(diff).pvalue) if len(diff) >= 6 else np.nan
        rows.append({"supertype": st, "n_donors": len(diff), "mean_diff_cps": float(diff.mean()),
                     "frac_donors_ahead": float((diff > 0).mean()), "wilcoxon_p": p, "is_dam": st in DAM})
    mt = pd.DataFrame(rows)
    mt.to_csv(loc / "microglia_supertypes.csv", index=False)
    dam = mt[mt["is_dam"]]
    gate["microglia"] = {"homeostatic": HOMEOSTATIC, "dam": DAM, "rows": dam.to_dict("records"),
                         "passes": bool(len(dam) and (dam["mean_diff_cps"] > 0).all() and (dam["wilcoxon_p"] < 0.05).all())}
    gate["n_clocks_passing"] = int(acc["passes"].sum())
    gate["GO"] = bool(gate["Sst"]["passes"] and gate["L2/3 IT"]["passes"] and gate["microglia"]["passes"])
    (loc / "gate.json").write_text(json.dumps(gate, indent=2, default=float))
    print(json.dumps(gate, indent=2, default=float))
    print(mt.to_string())


if __name__ == "__main__":
    main()
