"""Pivot scan: which spillover-robust signals in SEA-AD MERFISH track disease (CPS)?

Scan 1  layer-resolved composition: per donor x layer, supertype share within its subclass and
        subclass share of all cells; Spearman with CPS; BH FDR.
Scan 2  spatial clustering: per section, for each subclass / supertype X, the observed mean number of
        X neighbours within 30 um of X cells divided by the number expected from X's local density
        (mean over all cells of X neighbours within 30 um). >1 = X cells clump together. Glial
        co-clustering: microglia neighbours of astrocytes etc. Donor means vs CPS.
Scan 3  layer-dependent expression: per subclass x layer, donor pseudobulk of each gene vs CPS;
        tests whether the CPS association differs between layers (interaction, OLS on donor-layer
        pseudobulk with donor-clustered SEs).
Writes results/pivot/*.csv and a JSON summary.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from common import data_path, load_config, local_results

R = 30.0
MIN_CELLS = 30


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def corr_table(tab, cps, label):
    rows = []
    for c in tab.columns:
        s = tab[c].dropna()
        if len(s) < 15:
            continue
        rho, p = spearmanr(s.to_numpy(), cps.loc[s.index].to_numpy())
        rows.append({"feature": c, "n_donors": len(s), "rho": rho, "p": p, "scan": label})
    return pd.DataFrame(rows)


def main():
    paths, params = load_config()
    loc = local_results("pivot")
    cells = pd.read_parquet(data_path(paths, "stage0") / "cells.parquet",
                            columns=["donor", "section", "subclass", "supertype", "x", "y"])
    cells["layer"] = pd.read_parquet(data_path(paths, "stage1") / "depth.parquet", columns=["layer"])["layer"].to_numpy()
    donors = pd.read_csv(data_path(paths, "stage0") / "donors.csv").set_index("donor")
    excl = set(params["stage0"]["exclude_donors"])
    cells = cells[~cells.donor.isin(excl)].reset_index(drop=True)
    cps = donors["cps"]
    cells = cells[cells.layer.isin(["L1", "L2/3", "L4", "L5", "L6"])].reset_index(drop=True) if False else cells
    res = []

    # ---- scan 1: composition by layer
    lay = cells[cells.layer.isin(["L1", "L2/3", "L4", "L5", "L6"])]
    for L, g in lay.groupby("layer"):
        sub = pd.crosstab(g.donor, g.subclass, normalize="index")
        sub.columns = [f"{L}|subclass_share|{c}" for c in sub.columns]
        res.append(corr_table(sub, cps, "1_composition"))
        n_sub = g.groupby(["donor", "subclass"]).size()
        st = g.groupby(["donor", "subclass", "supertype"]).size()
        share = (st / n_sub.reindex(st.index.droplevel(2)).to_numpy()).reset_index(name="share")
        share = share[n_sub.reindex(pd.MultiIndex.from_frame(share[["donor", "subclass"]])).to_numpy() >= MIN_CELLS]
        tab = share.pivot_table(index="donor", columns="supertype", values="share")
        tab.columns = [f"{L}|supertype_within_subclass|{c}" for c in tab.columns]
        res.append(corr_table(tab, cps, "1_composition"))

    # ---- scan 2: clustering
    feats = {}
    groups = {"subclass": cells.subclass.to_numpy(), "supertype": cells.supertype.to_numpy()}
    pairs = [("Microglia-PVM", "Astrocyte"), ("Astrocyte", "Microglia-PVM"), ("Microglia-PVM", "Oligodendrocyte"),
             ("Microglia-PVM", "OPC"), ("Microglia-PVM", "Endothelial"), ("Astrocyte", "Endothelial")]
    for sec, idx in cells.groupby("section").indices.items():
        xy = cells[["x", "y"]].to_numpy()[idx]
        d = cells.donor.iat[idx[0]]
        for kind, lab in groups.items():
            L = lab[idx]
            for X in pd.unique(L):
                m = L == X
                if m.sum() < MIN_CELLS:
                    continue
                t = cKDTree(xy[m])
                obs = (t.query_ball_point(xy[m], R, return_length=True) - 1).mean()
                exp = t.query_ball_point(xy, R, return_length=True).mean()  # avg X neighbours of a random cell
                feats.setdefault((d, f"cluster|{kind}|{X}"), []).append((obs / max(exp, 1e-9), m.sum()))
        L = groups["subclass"][idx]
        for A, Bt in pairs:
            ma, mb = L == A, L == Bt
            if ma.sum() < MIN_CELLS or mb.sum() < MIN_CELLS:
                continue
            t = cKDTree(xy[mb])
            obs = t.query_ball_point(xy[ma], R, return_length=True).mean()
            exp = t.query_ball_point(xy, R, return_length=True).mean()
            feats.setdefault((d, f"colocal|{A}->{Bt}"), []).append((obs / max(exp, 1e-9), ma.sum()))
    rows = [{"donor": d, "feature": f, "value": np.average([v for v, _ in vals], weights=[n for _, n in vals])}
            for (d, f), vals in feats.items()]
    clus = pd.DataFrame(rows).pivot(index="donor", columns="feature", values="value")
    clus.to_csv(loc / "clustering_by_donor.csv")
    res.append(corr_table(clus, cps, "2_clustering"))

    allres = pd.concat(res, ignore_index=True)
    allres["fdr_within_scan"] = np.nan
    for s, i in allres.groupby("scan").groups.items():
        allres.loc[i, "fdr_within_scan"] = bh(allres.loc[i, "p"])
    allres.sort_values("p").to_csv(loc / "scan12_results.csv", index=False)

    # ---- scan 3: layer-dependent expression (interaction)
    expr = np.load(data_path(paths, "stage0") / "lognorm.npy", mmap_mode="r")
    genes = pd.read_csv(data_path(paths, "stage0") / "genes.csv")["gene"].tolist()
    full = pd.read_parquet(data_path(paths, "stage0") / "cells.parquet", columns=["donor", "subclass"])
    full["layer"] = pd.read_parquet(data_path(paths, "stage1") / "depth.parquet", columns=["layer"])["layer"].to_numpy()
    full = full[~full.donor.isin(excl) & full.layer.isin(["L1", "L2/3", "L4", "L5", "L6"])]
    r3 = []
    for sub in ["Astrocyte", "Microglia-PVM", "Oligodendrocyte", "OPC", "Endothelial"]:
        f = full[full.subclass == sub]
        E = pd.DataFrame(np.asarray(expr[f.index.to_numpy()]), columns=genes)
        E["donor"], E["layer"] = f.donor.to_numpy(), f.layer.to_numpy()
        n = E.groupby(["donor", "layer"]).size()
        pb = E.groupby(["donor", "layer"]).mean()[n >= MIN_CELLS].reset_index()
        pb["cps"] = pb.donor.map(cps)
        for g in genes:
            d = pb[["donor", "layer", "cps", g]].rename(columns={g: "y"})
            try:
                full_m = smf.ols("y ~ C(layer) * cps", d).fit(cov_type="cluster", cov_kwds={"groups": d.donor.astype("category").cat.codes})
                inter = [c for c in full_m.params.index if ":cps" in c]
                w = full_m.wald_test(", ".join(f"{c} = 0" for c in inter), scalar=True)
                main_p = full_m.pvalues.get("cps", np.nan)
                r3.append({"subclass": sub, "gene": g, "p_interaction": float(w.pvalue), "p_cps_L1ref": main_p,
                           "slopes": {c: round(full_m.params[c], 3) for c in ["cps"] + inter}})
            except Exception:
                continue
    r3 = pd.DataFrame(r3)
    r3["fdr_interaction"] = bh(r3.p_interaction)
    r3.sort_values("p_interaction").to_csv(loc / "scan3_layer_interaction.csv", index=False)

    summ = {s: {"n_tests": int(len(g)), "n_fdr05": int((g.fdr_within_scan < 0.05).sum()),
                "n_fdr10": int((g.fdr_within_scan < 0.10).sum())} for s, g in allres.groupby("scan")}
    summ["3_layer_interaction"] = {"n_tests": int(len(r3)), "n_fdr05": int((r3.fdr_interaction < 0.05).sum()),
                                   "n_fdr10": int((r3.fdr_interaction < 0.10).sum())}
    (loc / "pivot_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        for s, g in allres.groupby("scan"):
            print(s); print(g.sort_values("p").head(20).to_string())
        print(r3.sort_values("p_interaction").head(20).to_string())


if __name__ == "__main__":
    main()
