"""Why is the crossed GPBoost test slightly liberal, and does permutation calibration fix it?

For each refit CSV (true run + K permutation runs), per method (nested meta, crossed Wald-t):
  * lambda = median(z^2) / 0.4549 across null runs (genomic-control style inflation factor)
  * leave-one-permutation-out calibration: for null run k, each gene's |z| is compared with the
    pooled |z| of the other null runs -> empirical p; report the fraction < 0.05 (should be 0.05)
  * true run: empirical p against all null runs, then BH -> FDR hits
Outputs results/sim/refit_calibration.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

R = Path(__file__).resolve().parents[1] / "results" / "sim"
TAGS = sys.argv[1:] or ["_hard"]


def emp_p(z, ref):
    ref = np.sort(ref)
    return (len(ref) - np.searchsorted(ref, z, side="left") + 1) / (len(ref) + 1)


rows = []
for tag in TAGS:
    for sub in ("Sst", "L6-CT", "Astrocyte"):
        f = R / f"refit_{sub}{tag}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        for col, lab in (("meta_p_nested", "nested_meta"), ("pooled_p_crossed_t", "crossed_t")):
            if col not in d:
                continue
            d["z"] = stats.norm.isf(d[col].clip(1e-300, 1) / 2)
            null = d[d.run != "true"]
            lam = float(np.nanmedian(null.z ** 2) / 0.4549)
            fpr = []
            for k, g in null.groupby("run"):
                ref = null[null.run != k].z.dropna().to_numpy()
                fpr.append(np.mean(emp_p(g.z.dropna().to_numpy(), ref) < 0.05))
            tr = d[d.run == "true"].z.dropna().to_numpy()
            pe = emp_p(tr, null.z.dropna().to_numpy())
            rows.append({"tag": tag, "subclass": sub, "method": lab, "lambda": round(lam, 3),
                         "nominal_fpr_null": float((null[col] < 0.05).mean()),
                         "calibrated_fpr_null": float(np.mean(fpr)),
                         "true_fdr_hits_calibrated": int((multipletests(pe, method="fdr_bh")[1] < 0.05).sum()),
                         "true_nominal_calibrated": float((pe < 0.05).mean())})
out = pd.DataFrame(rows)
out.to_csv(R / "refit_calibration.csv", index=False)
print(out.to_string())
