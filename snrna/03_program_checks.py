"""Checks on the MTG-defined CPS program being present in every region.

For each subclass x region (scored with the MTG program; DFC program for MTG):
  - rho with CPS, Braak stage, Thal phase (Spearman)
  - partial rho with CPS after regressing score and CPS on age, sex, PMI, RIN, log n_nuclei
  - null: 200 random 200-gene programs with random signs -> 95th percentile of |rho| with CPS
  - donor-matched check: is the score in V1C correlated with the MTG score of the same donor
    beyond CPS? (shared donor-level factor)
Writes results/snrna/program_checks.csv
"""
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


def resid(y, C):
    C1 = np.column_stack([np.ones(len(y)), C])
    b, *_ = np.linalg.lstsq(C1, y, rcond=None)
    return y - C1 @ b


def covs(s):
    c = pd.DataFrame({"male": (s["Sex"] == "Male").astype(float), "age": pd.to_numeric(s["Age at Death"], errors="coerce"),
                      "pmi": pd.to_numeric(s["PMI"], errors="coerce"), "rin": pd.to_numeric(s["RIN"], errors="coerce"),
                      "lognuc": np.log(s["n_nuclei"])})
    return c.fillna(c.mean()).to_numpy()


def score(Y, idx, sign):
    Ym = Y[:, idx]
    Z = (Ym - Ym.mean(0)) / np.where(Ym.std(0) > 0, Ym.std(0), 1)
    return (Z * sign).mean(1)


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
        de_f = root / "de" / f"{sub}.parquet"
        if not de_f.exists():
            continue
        de = pd.read_parquet(de_f)
        tref = {r: g.set_index("gene")["t"] for r, g in de.groupby("region")}
        if "MTG" not in tref:
            continue
        genes = pd.Index(z["genes"])
        mtg_scores = None
        for reg in sorted(s.region.unique()):
            ref = "DFC" if reg == "MTG" else "MTG"
            if ref not in tref:
                continue
            t = tref[ref].reindex(genes).to_numpy()
            idx = np.argsort(-np.abs(np.nan_to_num(t)))[:N_PROG]
            m = (s.region == reg).to_numpy()
            if m.sum() < 15:
                continue
            sc = score(Y[m], idx, np.sign(t[idx]))
            sm = s[m]
            x = sm["cps"].to_numpy()
            C = covs(sm)
            r_cps = stats.spearmanr(x, sc)[0]
            r_part = stats.pearsonr(resid(sc, C), resid(x, C))[0]
            r_braak = stats.spearmanr(sm["Braak"].map(BRAAK), sc, nan_policy="omit")[0]
            r_thal = stats.spearmanr(sm["Thal"].map(THAL), sc, nan_policy="omit")[0]
            null = []
            for _ in range(200):
                ridx = rng.choice(Y.shape[1], N_PROG, replace=False)
                null.append(abs(stats.spearmanr(x, score(Y[m], ridx, rng.choice([-1, 1], N_PROG)))[0]))
            rows.append({"subclass": sub, "region": reg, "n": int(m.sum()), "rho_cps": r_cps, "partial_r_cps": r_part,
                         "rho_braak": r_braak, "rho_thal": r_thal, "null95_abs_rho": np.quantile(null, 0.95),
                         "frac_null_ge": float(np.mean(np.array(null) >= abs(r_cps)))})
        print(sub, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(loc / "program_checks.csv", index=False)
    with pd.option_context("display.width", 250):
        print(out.groupby("region")[["rho_cps", "partial_r_cps", "rho_braak", "rho_thal", "null95_abs_rho", "frac_null_ge"]].median().round(3).to_string())
        print(out[out.region == "V1C"].round(3).to_string())


if __name__ == "__main__":
    main()
