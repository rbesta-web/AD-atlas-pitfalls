"""Referee point 1: is the cell-level refit's lack of crossed hits a power problem?

(a) Pseudobulk, true CPS, donors in MTG, DFC and MEC: FDR<0.05 hits for each pooled method
    and for MTG alone (per-region OLS), all pseudobulk-filtered genes.
(b) Refit results split by expression (mean pseudobulk log2 CPM; genes below the pseudobulk
    filter form their own bin): share p<0.05 under true score and permutation, FDR hits.
Outputs results/snrna/refit_power_pseudobulk.csv and refit_power_strata.csv.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from common import load_config, local_results  # noqa: E402

spec = importlib.util.spec_from_file_location("mr", HERE / "11_method_robustness.py")
mr = importlib.util.module_from_spec(spec); spec.loader.exec_module(mr)

TAGS = {"Sst": ["_full", "_genome", "_perm100"], "L6-CT": ["_full", "_perm100"], "Astrocyte": ["_full", "_perm100"]}


def fdr(p):
    p = np.asarray(p, float); ok = np.isfinite(p)
    out = np.zeros(len(p), bool)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[0]
    return out


def main():
    paths, _ = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna" / "pb"
    loc = local_results("snrna"); sim = HERE.parent / "results" / "sim"
    rows, strata = [], []
    for f in sorted(root.glob("*.npz")):
        sub = f.stem
        z = np.load(f, allow_pickle=True); Y = z["logcpm"]; genes = z["genes"].astype(str)
        s = pd.read_csv(root / f"{sub}_samples.csv")
        ok = (s["cps"].notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        s, Y = s[ok].reset_index(drop=True), Y[ok]
        donors = sorted(set.intersection(*[set(s[s.region == r].donor) for r in mr.REGIONS]))
        if len(donors) < 30:
            continue
        Ys, Cs = [], []
        for r in mr.REGIONS:
            sr = s[s.region == r].reset_index().set_index("donor").loc[donors]
            Ys.append(Y[sr["index"].to_numpy()]); Cs.append(mr.covs(sr))
        x = sr.cps.to_numpy(float)
        P = mr.pooled_tests(Ys, x, Cs)
        row = {"subclass": sub, "n_donors": len(donors), "n_genes": len(genes)}
        row.update({f"{m}_fdr": int(fdr(p).sum()) for m, p in P.items()})
        # MTG alone, all MTG donors
        sm = s[s.region == "MTG"].reset_index(drop=True)
        Ym = Y[(s.region == "MTG").to_numpy()]
        b, s2, c11, dof, _ = mr.fit(Ym, sm.cps.to_numpy(float), mr.covs(sm))
        pm = 2 * mr.stats.t.sf(np.abs(b / np.sqrt(s2 * c11)), dof)
        row["MTG_only_fdr"] = int(fdr(pm).sum()); row["MTG_donors"] = len(sm)
        rows.append(row); print(row, flush=True)

        if sub in TAGS:
            expr = pd.Series(Y.mean(0), index=genes)
            mtg_hit = pd.Series(fdr(pm), index=genes)
            for tag in TAGS[sub]:
                fp = sim / f"refit_{sub}{tag}.csv"
                if not fp.exists():
                    continue
                d = pd.read_csv(fp)
                d["expr"] = d.gene.map(expr)
                q = pd.qcut(d.loc[d.run == "true", "expr"].dropna(), 4, labels=False, retbins=True)[1]
                d["bin"] = np.where(d.expr.isna(), "below filter",
                                    "Q" + (np.clip(np.searchsorted(q, d.expr.fillna(-1), side="right"), 1, 4)).astype(str))
                for b_, g in d.groupby("bin"):
                    t, n = g[g.run == "true"], g[g.run != "true"]
                    strata.append({"subclass": sub, "tag": tag, "bin": b_, "n_genes": len(t),
                                   "expr_min": round(t.expr.min(), 2) if t.expr.notna().any() else None,
                                   "nested_p05_true": round((t.meta_p_nested < .05).mean(), 3),
                                   "crossed_p05_true": round((t.pooled_p_crossed_t < .05).mean(), 3),
                                   "nested_p05_null": round((n.meta_p_nested < .05).mean(), 3),
                                   "crossed_p05_null": round((n.pooled_p_crossed_t < .05).mean(), 3),
                                   "mtg_pb_hits": int(t.gene.map(mtg_hit).fillna(False).sum()),
                                   "crossed_p05_among_mtg_hits": round((t[t.gene.map(mtg_hit).fillna(False).astype(bool)].pooled_p_crossed_t < .05).mean(), 3)})
    pd.DataFrame(rows).to_csv(loc / "refit_power_pseudobulk.csv", index=False)
    st = pd.DataFrame(strata); st.to_csv(loc / "refit_power_strata.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string()); print(st.to_string())


if __name__ == "__main__":
    main()
