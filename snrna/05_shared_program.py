"""Characterise the brain-wide CPS program.

A. Program scores (MTG-defined; DFC-defined for MTG) per donor x region x subclass, residualised on
   covariates incl. log UMI per nucleus. Saved to results/snrna/program_scores.csv.
B. Amyloid vs tau: per region, donor-mean score (averaged over subclasses) vs Thal (amyloid), Braak (tau),
   CERAD (neuritic plaques), and partial Spearman of each controlling for the other.
C. Shared genes: per subclass, meta-z of CPS t across regions (Stouffer, weights sqrt(n)); genes with
   consistent sign in >= 70% of regions. Cross-subclass: genes significant (|meta z| > 4, consistent)
   in >= 1/3 of subclasses = 'brain-wide core'.
D. Robustness: leave-one-region-out and leave-one-subclass-out median program r.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config, local_results  # noqa: E402

N_PROG = 200
BRAAK = {"Braak 0": 0, "Braak I": 1, "Braak II": 2, "Braak III": 3, "Braak IV": 4, "Braak V": 5, "Braak VI": 6}
THAL = {f"Thal {i}": i for i in range(6)}
CERAD = {"Absent": 0, "Sparse": 1, "Moderate": 2, "Frequent": 3}


def covmat(s):
    c = pd.DataFrame({"male": (s["Sex"] == "Male").astype(float).to_numpy(),
                      "age": pd.to_numeric(s["Age at Death"], errors="coerce").to_numpy(),
                      "pmi": pd.to_numeric(s["PMI"], errors="coerce").to_numpy(),
                      "rin": pd.to_numeric(s["RIN"], errors="coerce").to_numpy(),
                      "lognuc": np.log(s["n_nuclei"].to_numpy()),
                      "logumi": np.log(s["lib_size"].to_numpy() / s["n_nuclei"].to_numpy())})
    return c.fillna(c.mean()).to_numpy()


def resid(y, C):
    C1 = np.column_stack([np.ones(len(C)), C])
    b, *_ = np.linalg.lstsq(C1, y, rcond=None)
    return y - C1 @ b


def partial_spearman(x, y, z):
    rx = stats.rankdata(x); ry = stats.rankdata(y); rz = stats.rankdata(z)
    return stats.pearsonr(resid(rx, rz[:, None]), resid(ry, rz[:, None]))


def main():
    paths, params = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna"
    loc = local_results("snrna")
    donors = pd.read_csv(root / "donors.csv").set_index("donor")
    score_rows, meta_rows = [], {}
    for f in sorted((root / "pb").glob("*.npz")):
        sub = f.stem
        de_f = root / "de" / f"{sub}.parquet"
        if not de_f.exists():
            continue
        de = pd.read_parquet(de_f)
        if de.region.nunique() < 6:
            continue
        z = np.load(f, allow_pickle=True)
        Y, genes = z["logcpm"], pd.Index(z["genes"])
        s = pd.read_csv(root / "pb" / f"{sub}_samples.csv")
        ok = (s["cps"].notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        s, Y = s[ok].reset_index(drop=True), Y[ok]
        tref = {r: g.set_index("gene")["t"].reindex(genes).to_numpy() for r, g in de.groupby("region")}
        for reg in s.region.unique():
            ref = "DFC" if reg == "MTG" else "MTG"
            m = (s.region == reg).to_numpy()
            if ref not in tref or m.sum() < 15:
                continue
            t = np.nan_to_num(tref[ref])
            idx = np.argsort(-np.abs(t))[:N_PROG]
            Ym = Y[m][:, idx]
            Zm = (Ym - Ym.mean(0)) / np.where(Ym.std(0) > 0, Ym.std(0), 1)
            sc = resid((Zm * np.sign(t[idx])).mean(1), covmat(s[m]))
            score_rows.append(pd.DataFrame({"subclass": sub, "region": reg, "donor": s.loc[m, "donor"].to_numpy(),
                                            "score": sc, "cps": s.loc[m, "cps"].to_numpy()}))
        # meta z across regions
        T = pd.DataFrame({r: tref[r] for r in tref}, index=genes)
        n = de.groupby("region").n_donors.first()
        w = np.sqrt(n.reindex(T.columns).to_numpy())
        Zt = T.to_numpy()
        metaz = np.nansum(Zt * w, 1) / np.sqrt(np.nansum(np.where(np.isfinite(Zt), w ** 2, 0), 1))
        consist = (np.sign(Zt) == np.sign(metaz)[:, None]).mean(1)
        meta_rows[sub] = pd.DataFrame({"metaz": metaz, "consistency": consist}, index=genes)

    sc = pd.concat(score_rows, ignore_index=True)
    sc.to_csv(loc / "program_scores.csv", index=False)

    # B. amyloid vs tau
    dm = sc.groupby(["region", "donor"]).score.mean().reset_index()
    dm = dm.join(donors[["Braak", "Thal", "CERAD score", "cps"]], on="donor")
    dm["braak"], dm["thal"], dm["cerad"] = dm.Braak.map(BRAAK), dm.Thal.map(THAL), dm["CERAD score"].map(CERAD)
    patho = []
    for reg, g in dm.dropna(subset=["braak", "thal"]).groupby("region"):
        r_t, p_t = stats.spearmanr(g.thal, g.score)
        r_b, p_b = stats.spearmanr(g.braak, g.score)
        r_c, p_c = stats.spearmanr(g.cerad, g.score)
        r_cps, p_cps = stats.spearmanr(g.cps, g.score)
        pt = partial_spearman(g.thal.to_numpy(), g.score.to_numpy(), g.braak.to_numpy())
        pb = partial_spearman(g.braak.to_numpy(), g.score.to_numpy(), g.thal.to_numpy())
        patho.append({"region": reg, "n": len(g), "rho_cps": r_cps, "rho_thal": r_t, "rho_braak": r_b, "rho_cerad": r_c,
                      "partial_thal_given_braak": pt[0], "p_thal_given_braak": pt[1],
                      "partial_braak_given_thal": pb[0], "p_braak_given_thal": pb[1]})
    patho = pd.DataFrame(patho)
    patho.to_csv(loc / "program_vs_pathology.csv", index=False)

    # C. shared genes
    allz = pd.DataFrame({s: d["metaz"] for s, d in meta_rows.items()})
    allc = pd.DataFrame({s: d["consistency"] for s, d in meta_rows.items()})
    sig = (allz.abs() > 4) & (allc >= 0.7)
    up = (sig & (allz > 0)).sum(1)
    dn = (sig & (allz < 0)).sum(1)
    nsub = allz.notna().sum(1)
    core = pd.DataFrame({"n_subclasses_up": up, "n_subclasses_down": dn, "n_subclasses_tested": nsub,
                         "median_metaz": allz.median(1)})
    core["frac_up"], core["frac_down"] = core.n_subclasses_up / core.n_subclasses_tested, core.n_subclasses_down / core.n_subclasses_tested
    core = core.sort_values("median_metaz")
    core.to_csv(loc / "shared_program_genes.csv")
    thr = 1 / 3
    core_up = core[(core.frac_up >= thr) & (core.n_subclasses_tested >= 10)].sort_values("frac_up", ascending=False)
    core_dn = core[(core.frac_down >= thr) & (core.n_subclasses_tested >= 10)].sort_values("frac_down", ascending=False)

    # D. robustness
    r = sc.groupby(["subclass", "region"]).apply(lambda g: stats.pearsonr(g.score, g.cps)[0]).rename("r").reset_index()
    loro = {reg: float(r[r.region != reg].r.median()) for reg in r.region.unique()}
    loso = {s: float(r[r.subclass != s].r.median()) for s in r.subclass.unique()}
    summ = {"median_r_all": float(r.r.median()), "frac_pairs_r_gt_0.3": float((r.r > 0.3).mean()),
            "median_r_by_region": r.groupby("region").r.median().round(3).to_dict(),
            "leave_one_region_out_range": [round(min(loro.values()), 3), round(max(loro.values()), 3)],
            "leave_one_subclass_out_range": [round(min(loso.values()), 3), round(max(loso.values()), 3)],
            "n_core_up": int(len(core_up)), "n_core_down": int(len(core_dn)),
            "core_up_top": core_up.head(40).index.tolist(), "core_down_top": core_dn.head(40).index.tolist()}
    (loc / "shared_program_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    with pd.option_context("display.width", 250):
        print(patho.round(3).to_string())


if __name__ == "__main__":
    main()
