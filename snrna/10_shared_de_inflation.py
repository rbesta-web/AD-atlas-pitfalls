"""How much does donor overlap inflate 'shared across regions' DE?

The Allen multiregion preprint reports that most disease DE genes are shared across regions. Regions
are profiled in the same donors, so donor-level noise (any idiosyncratic donor deviation that happens
to align with the disease axis) is shared too, making per-region DE results correlated even with
no true shared biology.

For each subclass and each pair of regions among MTG, DFC, MEC (~70+ donors each, mostly the same):
  observed : t(CPS) per region on all donors -> Spearman(t_r1, t_r2) and % of FDR<0.05 genes in r1
             that are also nominal p<0.05 same-sign in r2 ("shared rate")
  same-donor null : permute CPS across donors ONCE and apply the same permutation in both regions
             (preserves donor sharing, destroys true CPS biology) -> null t-correlation and shared rate
  disjoint : split donors into halves, region1 on half A, region2 on half B (no shared donors),
             true CPS -> t-correlation and shared rate (at reduced n; compared with same-donor halves
             region1 on A, region2 on A at equal n)
Outputs: results/snrna/shared_de_inflation.csv + summary json.
"""
import itertools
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
N_PERM, N_SPLIT = 50, 20


def covs(s):
    c = pd.DataFrame({"male": (s["Sex"] == "Male").astype(float).to_numpy(),
                      "age": pd.to_numeric(s["Age at Death"], errors="coerce").to_numpy(),
                      "pmi": pd.to_numeric(s["PMI"], errors="coerce").to_numpy(),
                      "rin": pd.to_numeric(s["RIN"], errors="coerce").to_numpy(),
                      "lognuc": np.log(s["n_nuclei"].to_numpy()),
                      "logumi": np.log(s["lib_size"].to_numpy() / s["n_nuclei"].to_numpy())})
    return c.fillna(c.mean()).to_numpy()


def tp(Y, x, C):
    X = np.column_stack([np.ones(len(x)), x, C])
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = XtX_inv @ X.T @ Y
    R = Y - X @ B
    dof = X.shape[0] - X.shape[1]
    t = B[1] / np.sqrt((R ** 2).sum(0) / dof * XtX_inv[1, 1])
    return t, 2 * stats.t.sf(np.abs(t), dof)


def metrics(t1, p1, t2, p2):
    q1 = multipletests(p1, method="fdr_bh")[1]
    sig = q1 < 0.05
    # nominal top-1% if nothing reaches FDR (keeps comparison defined under null)
    top = np.argsort(p1)[: max(1, len(p1) // 100)]
    sh_top = float(((np.sign(t2[top]) == np.sign(t1[top])) & (p2[top] < 0.05)).mean())
    sh_fdr = float(((np.sign(t2) == np.sign(t1)) & (p2 < 0.05))[sig].mean()) if sig.any() else np.nan
    return {"t_corr": float(stats.spearmanr(t1, t2)[0]), "n_fdr_r1": int(sig.sum()),
            "shared_rate_fdr": sh_fdr, "shared_rate_top1pct": sh_top}


def main():
    paths, params = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna"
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
        for r1, r2 in itertools.combinations(REGIONS, 2):
            d1 = s[s.region == r1].set_index("donor")
            d2 = s[s.region == r2].set_index("donor")
            common = sorted(set(d1.index) & set(d2.index))
            if len(common) < 50:
                continue
            i1 = s.index[(s.region == r1)].to_numpy()[[list(d1.index).index(d) for d in common]]
            i2 = s.index[(s.region == r2)].to_numpy()[[list(d2.index).index(d) for d in common]]
            S1, S2, Y1, Y2 = s.loc[i1], s.loc[i2], Y[i1], Y[i2]
            x = S1.cps.to_numpy()
            C1, C2 = covs(S1), covs(S2)
            base = {"subclass": sub, "pair": f"{r1}-{r2}", "n_common": len(common)}
            t1, p1 = tp(Y1, x, C1); t2, p2 = tp(Y2, x, C2)
            rows.append({**base, "kind": "observed", **metrics(t1, p1, t2, p2)})
            for k in range(N_PERM):
                xp = rng.permutation(x)
                t1, p1 = tp(Y1, xp, C1); t2, p2 = tp(Y2, xp, C2)
                rows.append({**base, "kind": "null_same_donors", "rep": k, **metrics(t1, p1, t2, p2)})
            n = len(common)
            for k in range(N_SPLIT):
                A = rng.permutation(n) < n // 2
                B = ~A
                ta, pa = tp(Y1[A], x[A], C1[A])
                tb_same, pb_same = tp(Y2[A], x[A], C2[A])
                tb_dis, pb_dis = tp(Y2[B], x[B], C2[B])
                rows.append({**base, "kind": "half_same_donors", "rep": k, **metrics(ta, pa, tb_same, pb_same)})
                rows.append({**base, "kind": "half_disjoint_donors", "rep": k, **metrics(ta, pa, tb_dis, pb_dis)})
                xp = rng.permutation(x[A])
                ta0, pa0 = tp(Y1[A], xp, C1[A]); tb0, pb0 = tp(Y2[A], xp, C2[A])
                rows.append({**base, "kind": "half_null_same_donors", "rep": k, **metrics(ta0, pa0, tb0, pb0)})
        print(sub, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(loc / "shared_de_inflation.csv", index=False)
    agg = r.groupby("kind")[["t_corr", "shared_rate_top1pct", "shared_rate_fdr", "n_fdr_r1"]].median().round(3)
    per = r.groupby(["subclass", "kind"]).t_corr.median().unstack().round(3)
    null = r[r.kind == "null_same_donors"]
    summ = {"median_by_kind": agg.to_dict(),
            "null_tcorr_95pct": float(null.t_corr.quantile(0.95)),
            "null_frac_abs_tcorr_gt_0.1": float((null.t_corr.abs() > 0.1).mean()),
            "expected_null_shared_rate": 0.025}
    (loc / "shared_de_inflation.json").write_text(json.dumps(summ, indent=2))
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(agg.to_string()); print(per.to_string()); print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
