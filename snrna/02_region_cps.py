"""Per subclass x region: gene associations with CPS, cross-region conservation, and program onset.

1. Per subclass x region, OLS per gene on donor-level logCPM:
     y ~ CPS + sex + age + PMI + RIN + log(n_nuclei)
   Severely affected donors are excluded (main analysis). BH FDR within subclass x region.
2. Conservation: Spearman between regions of the CPS t-statistics (over genes).
3. Program onset ("when does the disease program switch on in each region?"):
   program = top-N genes by |t| in a reference region (MTG; DFC when scoring MTG itself, so scores
   are never computed in the region that defined them). Sample score = mean over program genes of
   sign(t_ref) * z(logCPM within region). Hockey-stick fit score = a + s * max(0, CPS - b) by grid
   search over b; onset = b, with a donor bootstrap 90% interval.
Outputs: results/snrna/de/<subclass>.parquet, results/snrna/conservation.csv, results/snrna/onset.csv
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

REGION_ORDER = ["MEC", "LEC", "HIP", "ITG", "MTG", "STG", "AnG", "FI", "DFC", "V1C"]
N_PROG = 200
GRID = np.linspace(0.15, 0.9, 61)
N_BOOT = 300


def design(s):
    X = pd.DataFrame({"cps": s["cps"].to_numpy(),
                      "male": (s["Sex"] == "Male").astype(float).to_numpy(),
                      "age": pd.to_numeric(s["Age at Death"], errors="coerce").to_numpy(),
                      "pmi": pd.to_numeric(s["PMI"], errors="coerce").to_numpy(),
                      "rin": pd.to_numeric(s["RIN"], errors="coerce").to_numpy(),
                      "lognuc": np.log(s["n_nuclei"].to_numpy())})
    X = X.fillna(X.mean())
    return np.column_stack([np.ones(len(X)), X.to_numpy()])


def ols_t(X, Y):
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y
    R = Y - X @ B
    dof = X.shape[0] - X.shape[1]
    s2 = (R ** 2).sum(0) / dof
    t = B[1] / np.sqrt(s2 * XtX_inv[1, 1])
    p = 2 * stats.t.sf(np.abs(t), dof)
    return B[1], t, p


def hockey(x, y):
    best = (np.inf, np.nan, np.nan)
    for b in GRID:
        h = np.maximum(0, x - b)
        X = np.column_stack([np.ones_like(x), h])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = ((y - X @ coef) ** 2).sum()
        if rss < best[0]:
            best = (rss, b, coef[1])
    return best[1], best[2]


def main():
    paths, params = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna"
    pbdir = root / "pb"
    (root / "de").mkdir(exist_ok=True)
    loc = local_results("snrna")
    rng = np.random.default_rng(params["seed"])
    cons_rows, onset_rows, de_summary = [], [], []
    for f in sorted(pbdir.glob("*.npz")):
        sub = f.stem
        z = np.load(f, allow_pickle=True)
        Y, genes = z["logcpm"], z["genes"]
        s = pd.read_csv(pbdir / f"{sub}_samples.csv")
        ok = s["cps"].notna() & (s["Severely Affected Donor"].astype(str) != "Y")
        s, Y = s[ok].reset_index(drop=True), Y[ok.to_numpy()]
        tvals, rows = {}, []
        for reg in REGION_ORDER:
            m = (s.region == reg).to_numpy()
            if m.sum() < 15:
                continue
            X = design(s[m])
            beta, t, p = ols_t(X, Y[m])
            fdr = multipletests(p, method="fdr_bh")[1]
            tvals[reg] = t
            rows.append(pd.DataFrame({"subclass": sub, "region": reg, "gene": genes, "beta": beta, "t": t,
                                      "p": p, "fdr": fdr, "n_donors": int(m.sum())}))
            de_summary.append({"subclass": sub, "region": reg, "n_donors": int(m.sum()),
                               "n_fdr05": int((fdr < 0.05).sum()), "n_fdr05_up": int(((fdr < 0.05) & (t > 0)).sum()),
                               "n_fdr05_down": int(((fdr < 0.05) & (t < 0)).sum())})
        if not rows:
            continue
        pd.concat(rows).to_parquet(root / "de" / f"{sub}.parquet")
        regs = list(tvals)
        for i, r1 in enumerate(regs):
            for r2 in regs[i + 1:]:
                cons_rows.append({"subclass": sub, "r1": r1, "r2": r2,
                                  "rho": stats.spearmanr(tvals[r1], tvals[r2])[0]})
        # program onset
        for reg in regs:
            ref = "DFC" if reg == "MTG" else "MTG"
            if ref not in tvals:
                continue
            idx = np.argsort(-np.abs(tvals[ref]))[:N_PROG]
            sign = np.sign(tvals[ref][idx])
            m = (s.region == reg).to_numpy()
            Ym = Y[m][:, idx]
            Zm = (Ym - Ym.mean(0)) / np.where(Ym.std(0) > 0, Ym.std(0), 1)
            score = (Zm * sign).mean(1)
            x = s.loc[m, "cps"].to_numpy()
            rho, prho = stats.spearmanr(x, score)
            b, slope = hockey(x, score)
            boots = []
            for _ in range(N_BOOT):
                ii = rng.integers(0, len(x), len(x))
                boots.append(hockey(x[ii], score[ii])[0])
            onset_rows.append({"subclass": sub, "region": reg, "ref": ref, "n_donors": int(m.sum()),
                               "score_cps_rho": rho, "score_cps_p": prho, "onset_cps": b, "slope": slope,
                               "onset_lo90": np.quantile(boots, 0.05), "onset_hi90": np.quantile(boots, 0.95)})
        print(sub, "done", flush=True)
    pd.DataFrame(de_summary).to_csv(loc / "de_summary.csv", index=False)
    cons = pd.DataFrame(cons_rows)
    cons.to_csv(loc / "conservation.csv", index=False)
    onset = pd.DataFrame(onset_rows)
    onset.to_csv(loc / "onset.csv", index=False)
    # does onset order follow the anatomical (Braak) order?
    rank = {r: i for i, r in enumerate(REGION_ORDER)}
    res = {}
    for sub, g in onset[onset.score_cps_p < 0.05].groupby("subclass"):
        if len(g) >= 5:
            r, p = stats.spearmanr(g.region.map(rank), g.onset_cps)
            res[sub] = {"n_regions": len(g), "rho_onset_vs_braak_order": round(r, 3), "p": round(p, 4)}
    (loc / "onset_order.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
