"""Round-3 referee point 1: power of the calibrated region tests (14_region_heterogeneity.py).

Spike-in on real pseudobulk data (Sst and astrocytes; donors in MTG, DFC, MEC): the CPS is permuted
(removing real signal), then a disease effect is added to 300 random genes in ONE region (MEC) of size
r (partial correlation scale: beta = r * sd(gene) / sd(CPS)). Calibrated joint ("any region") and
heterogeneity Wald tests (null from 30 shared permutations without spike-in) are scored at FDR 0.05.
Writes results/snrna/heterogeneity_power.csv.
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

spec = importlib.util.spec_from_file_location("het", HERE / "14_region_heterogeneity.py")
het = importlib.util.module_from_spec(spec); spec.loader.exec_module(het)
mr = het.mr


def main():
    paths, _ = load_config()
    root = Path(paths["data_root"]) / "data" / "results" / "snrna" / "pb"
    rng = np.random.default_rng(21)
    rows = []
    for sub in ["Sst", "Astrocyte"]:
        z = np.load(root / f"{sub}.npz", allow_pickle=True); Y = z["logcpm"]
        s = pd.read_csv(root / f"{sub}_samples.csv")
        ok = (s["cps"].notna() & (s["Severely Affected Donor"].astype(str) != "Y")).to_numpy()
        s, Y = s[ok].reset_index(drop=True), Y[ok]
        donors = sorted(set.intersection(*[set(s[s.region == r].donor) for r in mr.REGIONS]))
        Ys, Cs = [], []
        for r in mr.REGIONS:
            sr = s[s.region == r].reset_index().set_index("donor").loc[donors]
            Ys.append(Y[sr["index"].to_numpy()]); Cs.append(mr.covs(sr))
        x0 = sr.cps.to_numpy(float)
        na, nh = [], []
        for _ in range(30):
            a, h, _ = het.wald(Ys, rng.permutation(x0), Cs); na.append(a); nh.append(h)
        na, nh = np.concatenate(na), np.concatenate(nh)
        for r_eff in [0.2, 0.3, 0.4, 0.5]:
            for rep in range(3):
                x = rng.permutation(x0); xs = (x - x.mean()) / x.std()
                idx = rng.choice(Y.shape[1], 300, replace=False)
                Ysp = [y.copy() for y in Ys]
                sd = Ysp[2][:, idx].std(0)
                Ysp[2][:, idx] += np.outer(xs, r_eff * sd)            # MEC only
                a, h, p = het.wald(Ysp, x, Cs)
                ja = multipletests(het.calib(a, na), method="fdr_bh")[0]
                jh = multipletests(het.calib(h, nh), method="fdr_bh")[0]
                jp = multipletests(p, method="fdr_bh")[0]
                t = np.zeros(Y.shape[1], bool); t[idx] = True
                rows.append({"subclass": sub, "effect_r": r_eff, "rep": rep,
                             "power_any_region": ja[t].mean(), "power_heterogeneity": jh[t].mean(),
                             "power_pooled_crossed": jp[t].mean(),
                             "false_any_region": int(ja[~t].sum()), "false_heterogeneity": int(jh[~t].sum())})
        print(sub, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(local_results("snrna") / "heterogeneity_power.csv", index=False)
    print(df.groupby(["subclass", "effect_r"]).mean(numeric_only=True).drop(columns="rep").round(3).to_string())


if __name__ == "__main__":
    main()
