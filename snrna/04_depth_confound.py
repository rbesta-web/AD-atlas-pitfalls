"""Does per-nucleus RNA yield explain the transcriptome-wide CPS shift?

umi_per_nucleus = pseudobulk library size / number of nuclei (per donor x region x subclass).
1. Spearman(umi_per_nucleus, CPS) per subclass x region.
2. Random 200-gene program scores: |rho| with CPS before and after regressing out
   log(umi_per_nucleus) (+ the usual covariates). Same for the MTG-defined program.
3. Re-run per-gene OLS with log(umi_per_nucleus) added; count FDR < 0.05 genes before/after.
Writes results/snrna/depth_confound.csv and depth_de_counts.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config, local_results  # noqa: E402

N_PROG = 200


def covmat(s, with_umi):
    c = pd.DataFrame({"male": (s["Sex"] == "Male").astype(float).to_numpy(),
                      "age": pd.to_numeric(s["Age at Death"], errors="coerce").to_numpy(),
                      "pmi": pd.to_numeric(s["PMI"], errors="coerce").to_numpy(),
                      "rin": pd.to_numeric(s["RIN"], errors="coerce").to_numpy(),
                      "lognuc": np.log(s["n_nuclei"].to_numpy())})
    if with_umi:
        c["logumi"] = np.log(s["lib_size"].to_numpy() / s["n_nuclei"].to_numpy())
    return c.fillna(c.mean()).to_numpy()


def resid(y, C):
    C1 = np.column_stack([np.ones(len(C)), C])
    b, *_ = np.linalg.lstsq(C1, y, rcond=None)
    return y - C1 @ b


def score(Y, idx, sign):
    Ym = Y[:, idx]
    Z = (Ym - Ym.mean(0)) / np.where(Ym.std(0) > 0, Ym.std(0), 1)
    return (Z * sign).mean(1)


def de_count(Y, x, C):
    X = np.column_stack([np.ones(len(x)), x, C])
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y
    R = Y - X @ B
    dof = X.shape[0] - X.shape[1]
    t = B[1] / np.sqrt((R ** 2).sum(0) / dof * XtX_inv[1, 1])
    p = 2 * stats.t.sf(np.abs(t), dof)
    return int((multipletests(p, method="fdr_bh")[1] < 0.05).sum()), t


def main():
    paths, params = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna"
    loc = local_results("snrna")
    rng = np.random.default_rng(params["seed"])
    rows, de_rows = [], []
    for f in sorted((root / "pb").glob("*.npz")):
        sub = f.stem
        z = np.load(f, allow_pickle=True)
        Y = z["logcpm"]
        s = pd.read_csv(root / "pb" / f"{sub}_samples.csv")
        ok = (s["cps"].notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        s, Y = s[ok].reset_index(drop=True), Y[ok]
        de_f = root / "de" / f"{sub}.parquet"
        tref = {r: g.set_index("gene")["t"] for r, g in pd.read_parquet(de_f).groupby("region")} if de_f.exists() else {}
        genes = pd.Index(z["genes"])
        for reg in sorted(s.region.unique()):
            m = (s.region == reg).to_numpy()
            if m.sum() < 15:
                continue
            sm, Ym = s[m], Y[m]
            x = sm["cps"].to_numpy()
            umi = np.log(sm["lib_size"].to_numpy() / sm["n_nuclei"].to_numpy())
            C0, C1 = covmat(sm, False), covmat(sm, True)
            rnd0, rnd1, rnd_umi = [], [], []
            for _ in range(100):
                idx = rng.choice(Ym.shape[1], N_PROG, replace=False)
                sc = score(Ym, idx, rng.choice([-1, 1], N_PROG))
                rnd0.append(abs(stats.pearsonr(resid(sc, C0), resid(x, C0))[0]))
                rnd1.append(abs(stats.pearsonr(resid(sc, C1), resid(x, C1))[0]))
                rnd_umi.append(abs(stats.spearmanr(sc, umi)[0]))
            row = {"subclass": sub, "region": reg, "n": int(m.sum()),
                   "rho_umi_cps": stats.spearmanr(umi, x)[0],
                   "random_abs_r_cps_before": np.median(rnd0), "random_abs_r_cps_after": np.median(rnd1),
                   "random_abs_rho_umi": np.median(rnd_umi)}
            ref = "DFC" if reg == "MTG" else "MTG"
            if ref in tref:
                t = tref[ref].reindex(genes).to_numpy()
                idx = np.argsort(-np.abs(np.nan_to_num(t)))[:N_PROG]
                sc = score(Ym, idx, np.sign(t[idx]))
                row["program_r_before"] = stats.pearsonr(resid(sc, C0), resid(x, C0))[0]
                row["program_r_after"] = stats.pearsonr(resid(sc, C1), resid(x, C1))[0]
            rows.append(row)
            if m.sum() >= 60:
                n0, _ = de_count(Ym, x, C0)
                n1, _ = de_count(Ym, x, C1)
                de_rows.append({"subclass": sub, "region": reg, "n_fdr05_before": n0, "n_fdr05_after_umi": n1})
        print(sub, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(loc / "depth_confound.csv", index=False)
    de = pd.DataFrame(de_rows)
    de.to_csv(loc / "depth_de_counts.csv", index=False)
    cols = ["rho_umi_cps", "random_abs_r_cps_before", "random_abs_r_cps_after", "random_abs_rho_umi",
            "program_r_before", "program_r_after"]
    with pd.option_context("display.width", 250):
        print(out.groupby("region")[cols].median().round(3).to_string())
        print(out[cols].median().round(3).to_string())
        print(de.to_string())


if __name__ == "__main__":
    main()
