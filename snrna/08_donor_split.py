"""Donor-split test of the brain-wide program (guards against donor-level selection bias).

Programs were defined by CPS association in MTG and scored in other regions of the SAME donors, so any
donor-level factor that happens to correlate with MTG CPS would carry over. Here: 20 random splits of
donors into halves A/B. Program genes = top 200 |t| for CPS in MTG using donors A only (same OLS model).
Score other regions in donors B only; report r with CPS (MTG CPS and CPS_Global). Compare to scoring
in donors A (same donors as selection). A real disease program keeps r in B.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config, local_results  # noqa: E402

N_PROG, N_SPLIT = 200, 20


def covmat(s):
    c = pd.DataFrame({"male": (s["Sex"] == "Male").astype(float).to_numpy(),
                      "age": pd.to_numeric(s["Age at Death"], errors="coerce").to_numpy(),
                      "pmi": pd.to_numeric(s["PMI"], errors="coerce").to_numpy(),
                      "rin": pd.to_numeric(s["RIN"], errors="coerce").to_numpy(),
                      "lognuc": np.log(s["n_nuclei"].to_numpy()),
                      "logumi": np.log(s["lib_size"].to_numpy() / s["n_nuclei"].to_numpy())})
    return c.fillna(c.mean()).to_numpy()


def tstat(Y, x, C):
    X = np.column_stack([np.ones(len(x)), x, C])
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y
    R = Y - X @ B
    return B[1] / np.sqrt((R ** 2).sum(0) / (X.shape[0] - X.shape[1]) * XtX_inv[1, 1])


def resid(y, C):
    C1 = np.column_stack([np.ones(len(C)), C])
    b, *_ = np.linalg.lstsq(C1, y, rcond=None)
    return y - C1 @ b


def prog_r(Ym, idx, sign, x, C):
    Z = Ym[:, idx]
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    return stats.pearsonr(resid((Z * sign).mean(1), C), resid(x, C))[0]


def main():
    paths, params = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna"
    raw = Path(paths["data_root"]) / "data" / "raw" / "snRNA" / "metadata"
    g = pd.read_csv(raw / "global_cps_multiregion.csv").set_index("donor_id")["CPS_Global"]
    loc = local_results("snrna")
    rng = np.random.default_rng(params["seed"])
    rows = []
    for f in sorted((root / "pb").glob("*.npz")):
        sub = f.stem
        z = np.load(f, allow_pickle=True)
        Y = z["logcpm"]
        s = pd.read_csv(root / "pb" / f"{sub}_samples.csv")
        ok = (s["cps"].notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        s, Y = s[ok].reset_index(drop=True), Y[ok]
        if (s.region == "MTG").sum() < 60 or s.region.nunique() < 6:
            continue
        s["gcps"] = s.donor.map(g)
        donors = np.array(sorted(s.donor.unique()))
        for k in range(N_SPLIT):
            A = set(rng.choice(donors, len(donors) // 2, replace=False))
            inA = s.donor.isin(A).to_numpy()
            mm = (s.region == "MTG").to_numpy() & inA
            t = tstat(Y[mm], s.loc[mm, "cps"].to_numpy(), covmat(s[mm]))
            idx = np.argsort(-np.abs(np.nan_to_num(t)))[:N_PROG]
            sign = np.sign(t[idx])
            for reg in s.region.unique():
                if reg == "MTG":
                    continue
                for half, hm in (("A_same", inA), ("B_heldout", ~inA)):
                    m = (s.region == reg).to_numpy() & hm
                    if m.sum() < 12:
                        continue
                    C = covmat(s[m])
                    rows.append({"subclass": sub, "region": reg, "split": k, "half": half, "n": int(m.sum()),
                                 "r_mtgcps": prog_r(Y[m], idx, sign, s.loc[m, "cps"].to_numpy(), C),
                                 "r_global": prog_r(Y[m], idx, sign, s.loc[m, "gcps"].to_numpy(), C)})
        print(sub, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(loc / "donor_split.csv", index=False)
    agg = r.groupby(["half"])[["r_mtgcps", "r_global"]].median().round(3)
    byreg = r.groupby(["region", "half"]).r_mtgcps.median().unstack().round(3)
    summ = {"overall_median": agg.to_dict(), "by_region_r_mtgcps": byreg.to_dict(),
            "frac_heldout_pairs_r_gt_0": float((r[r.half == "B_heldout"].groupby(["subclass", "region"]).r_mtgcps.median() > 0).mean()),
            "mtgcps_vs_global_donor_rho": float(stats.spearmanr(s.drop_duplicates("donor").cps, s.drop_duplicates("donor").gcps, nan_policy="omit")[0])}
    (loc / "donor_split.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
