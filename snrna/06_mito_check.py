"""Is the brain-wide CPS program a mitochondrial / ambient-RNA quality axis?

Per donor x region x subclass: mito fraction = sum of CPM of MT- genes / 1e6.
1. Spearman(mito fraction, CPS) per subclass x region.
2. Program r with CPS (MTG-defined, residualised as in 05) when (a) MT-, RP[SL], OR*, lncRNA-like
   (AC/AL/AP/LINC/-AS/-DT) genes are excluded from the program, and (b) additionally log mito fraction
   is a covariate.
Writes results/snrna/mito_check.csv and prints medians.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config, local_results  # noqa: E402

N_PROG = 200
JUNK = re.compile(r"^(MT-|RP[SL]\d|OR\d|MTRNR|LINC\d|A[CLP]\d{6}\.\d)|(-AS\d|-DT)$")


def covmat(s, mito=None):
    c = pd.DataFrame({"male": (s["Sex"] == "Male").astype(float).to_numpy(),
                      "age": pd.to_numeric(s["Age at Death"], errors="coerce").to_numpy(),
                      "pmi": pd.to_numeric(s["PMI"], errors="coerce").to_numpy(),
                      "rin": pd.to_numeric(s["RIN"], errors="coerce").to_numpy(),
                      "lognuc": np.log(s["n_nuclei"].to_numpy()),
                      "logumi": np.log(s["lib_size"].to_numpy() / s["n_nuclei"].to_numpy())})
    if mito is not None:
        c["logmito"] = np.log(mito + 1e-6)
    return c.fillna(c.mean()).to_numpy()


def resid(y, C):
    C1 = np.column_stack([np.ones(len(C)), C])
    b, *_ = np.linalg.lstsq(C1, y, rcond=None)
    return y - C1 @ b


def prog_r(Ym, t, idx, x, C):
    Z = Ym[:, idx]
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    sc = (Z * np.sign(t[idx])).mean(1)
    return stats.pearsonr(resid(sc, C), resid(x, C))[0]


def main():
    paths, _ = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna"
    loc = local_results("snrna")
    rows = []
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
        junk = np.array([bool(JUNK.search(g)) for g in genes])
        mt = np.array([g.startswith("MT-") for g in genes])
        s = pd.read_csv(root / "pb" / f"{sub}_samples.csv")
        ok = (s["cps"].notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        s, Y = s[ok].reset_index(drop=True), Y[ok]
        mito = (2 ** Y[:, mt] - 1).sum(1) / 1e6
        tref = {r: g.set_index("gene")["t"].reindex(genes).to_numpy() for r, g in de.groupby("region")}
        for reg in s.region.unique():
            ref = "DFC" if reg == "MTG" else "MTG"
            m = (s.region == reg).to_numpy()
            if ref not in tref or m.sum() < 15:
                continue
            t = np.nan_to_num(tref[ref])
            x = s.loc[m, "cps"].to_numpy()
            idx_all = np.argsort(-np.abs(t))[:N_PROG]
            tc = np.where(junk, 0, t)
            idx_clean = np.argsort(-np.abs(tc))[:N_PROG]
            C0, C1 = covmat(s[m]), covmat(s[m], mito[m])
            rows.append({"subclass": sub, "region": reg, "n": int(m.sum()),
                         "rho_mito_cps": stats.spearmanr(mito[m], x)[0],
                         "frac_junk_in_program": float(junk[idx_all].mean()),
                         "r_all": prog_r(Y[m], t, idx_all, x, C0),
                         "r_clean": prog_r(Y[m], tc, idx_clean, x, C0),
                         "r_clean_mitocov": prog_r(Y[m], tc, idx_clean, x, C1)})
        print(sub, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(loc / "mito_check.csv", index=False)
    cols = ["rho_mito_cps", "frac_junk_in_program", "r_all", "r_clean", "r_clean_mitocov"]
    with pd.option_context("display.width", 250):
        print(out.groupby("region")[cols].median().round(3).to_string())
        print(out[cols].median().round(3).to_string())


if __name__ == "__main__":
    main()
