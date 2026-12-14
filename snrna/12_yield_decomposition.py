"""Is the RNA-yield effect technical or biological?

For every donor x region sample, the yield of a cell type (log UMIs per nucleus) is split into
  technical part = mean standardised log yield of all OTHER cell types in the same sample
                   (tissue quality, dissection, library prep: shared by all cells in the sample)
  specific part  = residual of the cell type's own yield after regressing on the technical part
                   (what is left can include genuine, cell-type-specific disease biology).
Per cell type x region (>= 60 samples), disease genes (FDR < 0.05) are counted with no yield
adjustment, adjusting for own yield (as in the main analysis), and adjusting for the technical part
only. If lists survive technical-only adjustment, the collapse under own-yield adjustment may be
removing cell-type-specific biology rather than a technical artefact.
Writes results/snrna/yield_decomposition.csv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, local_results  # noqa: E402
import importlib
dc = importlib.import_module("04_depth_confound")


def main():
    paths, _ = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna"
    loc = local_results("snrna")
    files = sorted((root / "pb").glob("*.npz"))
    # sample-level yield table
    yl = []
    for f in files:
        s = pd.read_csv(root / "pb" / f"{f.stem}_samples.csv")
        yl.append(pd.DataFrame({"donor": s.donor, "region": s.region, "sub": f.stem,
                                "ly": np.log(s.lib_size / s.n_nuclei)}))
    yl = pd.concat(yl)
    yl["z"] = yl.groupby(["sub", "region"]).ly.transform(lambda v: (v - v.mean()) / v.std())
    tot = yl.groupby(["donor", "region"]).z.agg(["sum", "count"])
    GLIA = ["Astrocyte", "Oligodendrocyte", "OPC", "Immune", "Endothelial", "VLMC-Perivascular"]
    glia = yl[yl["sub"].isin(GLIA)].groupby(["donor", "region"]).z.mean()
    rows = []
    for f in files:
        sub = f.stem
        z = np.load(f, allow_pickle=True); Y = z["logcpm"]
        s = pd.read_csv(root / "pb" / f"{sub}_samples.csv")
        ok = (s["cps"].notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        s, Y = s[ok].reset_index(drop=True), Y[ok]
        own = yl[yl["sub"] == sub].set_index(["donor", "region"]).z
        t = tot.reindex(pd.MultiIndex.from_frame(s[["donor", "region"]]))
        o = own.reindex(pd.MultiIndex.from_frame(s[["donor", "region"]])).to_numpy()
        tech = ((t["sum"].to_numpy() - o) / (t["count"].to_numpy() - 1))
        gl = glia.reindex(pd.MultiIndex.from_frame(s[["donor", "region"]])).to_numpy()
        for reg in sorted(s.region.unique()):
            m = (s.region == reg).to_numpy() & np.isfinite(tech) & np.isfinite(gl)
            if m.sum() < 60:
                continue
            sm, Ym, x = s[m], Y[m], s.cps.to_numpy()[m]
            ly = np.log(sm.lib_size.to_numpy() / sm.n_nuclei.to_numpy()); te = tech[m]
            C0 = dc.covmat(sm, False)
            spec = dc.resid(ly, te[:, None])
            n0, _ = dc.de_count(Ym, x, C0)
            n_own, _ = dc.de_count(Ym, x, np.column_stack([C0, ly]))
            n_tech, _ = dc.de_count(Ym, x, np.column_stack([C0, te]))
            n_glia, _ = dc.de_count(Ym, x, np.column_stack([C0, gl[m]]))
            rows.append({"subclass": sub, "region": reg, "n": int(m.sum()),
                         "rho_glia_cps": stats.spearmanr(gl[m], x)[0], "n_fdr05_glia_only": n_glia,
                         "r2_own_yield_by_technical": stats.pearsonr(ly, te)[0] ** 2,
                         "rho_technical_cps": stats.spearmanr(te, x)[0],
                         "rho_specific_cps": stats.spearmanr(spec, x)[0],
                         "n_fdr05_none": n0, "n_fdr05_own_yield": n_own, "n_fdr05_technical_only": n_tech})
        print(sub, flush=True)
    out = pd.DataFrame(rows).sort_values("n_fdr05_none", ascending=False)
    out.to_csv(loc / "yield_decomposition.csv", index=False)
    with pd.option_context("display.width", 250):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
