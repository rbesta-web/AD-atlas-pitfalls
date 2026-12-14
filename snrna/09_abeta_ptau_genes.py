"""Amyloid-specific vs tau-specific gene programs per cell type, with held-out-donor replication.

Regions MTG, DFC, MEC (~75-80 donors). Severely affected donors excluded.
Model per gene: logCPM ~ ABeta + pTau + sex + age + PMI + RIN + log nuclei + log UMI/nucleus
(ABeta, pTau = SEA-AD continuous global pseudo-progression components).
1. Full-data t for ABeta|pTau and pTau|ABeta; BH FDR per subclass x region x term.
2. Replication: 20 random donor halves. Discover in A (p < 0.001), test in B: replicated if same sign
   and p < 0.05. Null: same procedure with B donors' ABeta/pTau pairs permuted (keeps their correlation).
   Report replication rate and enrichment over null.
Outputs: results/snrna/abptau_genes.csv, abptau_replication.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config, local_results  # noqa: E402

REGIONS = ["MTG", "DFC", "MEC"]
N_SPLIT = 20
P_DISC = 1e-3


def covs(s):
    c = pd.DataFrame({"male": (s["Sex"] == "Male").astype(float).to_numpy(),
                      "age": pd.to_numeric(s["Age at Death"], errors="coerce").to_numpy(),
                      "pmi": pd.to_numeric(s["PMI"], errors="coerce").to_numpy(),
                      "rin": pd.to_numeric(s["RIN"], errors="coerce").to_numpy(),
                      "lognuc": np.log(s["n_nuclei"].to_numpy()),
                      "logumi": np.log(s["lib_size"].to_numpy() / s["n_nuclei"].to_numpy())})
    return c.fillna(c.mean()).to_numpy()


def fit(Y, ab, pt, C):
    X = np.column_stack([np.ones(len(ab)), ab, pt, C])
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y
    R = Y - X @ B
    dof = X.shape[0] - X.shape[1]
    s2 = (R ** 2).sum(0) / dof
    out = {}
    for j, name in ((1, "ab"), (2, "pt")):
        t = B[j] / np.sqrt(s2 * XtX_inv[j, j])
        out[name] = (B[j], t, 2 * stats.t.sf(np.abs(t), dof))
    return out


def main():
    paths, params = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna"
    raw = Path(paths["data_root"]) / "data" / "raw" / "snRNA" / "metadata"
    g = pd.read_csv(raw / "global_cps_multiregion.csv").set_index("donor_id")
    loc = local_results("snrna")
    rng = np.random.default_rng(params["seed"])
    gene_rows, rep_rows = [], []
    for f in sorted((root / "pb").glob("*.npz")):
        sub = f.stem
        z = np.load(f, allow_pickle=True)
        Y, genes = z["logcpm"], np.asarray(z["genes"])
        s = pd.read_csv(root / "pb" / f"{sub}_samples.csv")
        s = s.join(g, on="donor")
        ok = (s.CPS_Global_ABeta.notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        s, Y = s[ok].reset_index(drop=True), Y[ok]
        for reg in REGIONS:
            m = (s.region == reg).to_numpy()
            if m.sum() < 50:
                continue
            sm, Ym = s[m].reset_index(drop=True), Y[m]
            ab, pt, C = sm.CPS_Global_ABeta.to_numpy(), sm.CPS_Global_pTau.to_numpy(), covs(sm)
            res = fit(Ym, ab, pt, C)
            df = pd.DataFrame({"subclass": sub, "region": reg, "gene": genes, "n": int(m.sum())})
            for k, (b, t, p) in res.items():
                df[f"beta_{k}"], df[f"t_{k}"], df[f"p_{k}"] = b, t, p
                df[f"fdr_{k}"] = multipletests(p, method="fdr_bh")[1]
            gene_rows.append(df)
            n = len(sm)
            for k in range(N_SPLIT):
                A = rng.permutation(n) < n // 2
                rA = fit(Ym[A], ab[A], pt[A], C[A])
                rB = fit(Ym[~A], ab[~A], pt[~A], C[~A])
                perm = rng.permutation((~A).sum())
                rN = fit(Ym[~A], ab[~A][perm], pt[~A][perm], C[~A])
                for term in ("ab", "pt"):
                    disc = rA[term][2] < P_DISC
                    nd = int(disc.sum())
                    if nd == 0:
                        rep_rows.append({"subclass": sub, "region": reg, "split": k, "term": term, "n_disc": 0,
                                         "rep_rate": np.nan, "null_rate": np.nan})
                        continue
                    sA = np.sign(rA[term][1][disc])
                    rep = ((np.sign(rB[term][1][disc]) == sA) & (rB[term][2][disc] < 0.05)).mean()
                    nul = ((np.sign(rN[term][1][disc]) == sA) & (rN[term][2][disc] < 0.05)).mean()
                    rep_rows.append({"subclass": sub, "region": reg, "split": k, "term": term, "n_disc": nd,
                                     "rep_rate": rep, "null_rate": nul})
        print(sub, flush=True)
    genes_df = pd.concat(gene_rows, ignore_index=True)
    genes_df.to_parquet(root / "abptau_genes.parquet")
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(loc / "abptau_replication.csv", index=False)
    agg = rep.groupby(["subclass", "region", "term"]).agg(n_disc=("n_disc", "median"), rep=("rep_rate", "mean"),
                                                           null=("null_rate", "mean")).reset_index()
    agg["enrich"] = agg.rep / agg.null.replace(0, np.nan)
    agg.to_csv(loc / "abptau_replication_summary.csv", index=False)
    cnt = genes_df.groupby(["subclass", "region"]).agg(n_ab_fdr05=("fdr_ab", lambda x: int((x < 0.05).sum())),
                                                       n_pt_fdr05=("fdr_pt", lambda x: int((x < 0.05).sum()))).reset_index()
    cnt.to_csv(loc / "abptau_counts.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(cnt.pivot(index="subclass", columns="region").to_string())
        print(agg.pivot_table(index="subclass", columns=["term", "region"], values="rep").round(2).to_string())
        print(agg.pivot_table(index="subclass", columns=["term", "region"], values="null").round(3).to_string())
        print(agg.groupby("term")[["rep", "null"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
