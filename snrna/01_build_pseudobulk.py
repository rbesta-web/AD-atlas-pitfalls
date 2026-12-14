"""Build donor x region pseudobulk per subclass from the SEA-AD multiregion pseudobulk objects.

Input : AD-data/data/raw/snRNA/pseudobulk/SEAAD_<subclass>_..._pseudobulked.h5ad
        (rows = library x supertype x region, X = summed raw UMI counts, 36,601 genes)
        AD-data/data/raw/snRNA/metadata/sccoda_mtg_donor_nonneuronal.h5ad (CPS for 84 donors)
Output: AD-data/data/results/snrna/pb/<subclass>.npz  (logCPM of expressed genes, donor x region rows)
        AD-data/data/results/snrna/pb/<subclass>_samples.csv
        AD-data/data/results/snrna/donors.csv
"""
import glob
import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config  # noqa: E402

COVS = ["Sex", "Age at Death", "PMI", "RIN", "APOE Genotype", "Cognitive Status", "Braak", "Thal",
        "CERAD score", "Overall AD neuropathological Change", "LATE", "Highest Lewy Body Disease",
        "Severely Affected Donor", "Last MMSE Score", "Last CASI Score", "Years of education"]


def main():
    paths, _ = load_config()
    root = Path(paths["data_root"]) / "data"
    out = root / "results" / "snrna" / "pb"
    out.mkdir(parents=True, exist_ok=True)
    sc = ad.read_h5ad(root / "raw" / "snRNA" / "metadata" / "sccoda_mtg_donor_nonneuronal.h5ad").obs
    cps = sc["Continuous_Pseudo-progression_Score"].rename("cps")

    donor_rows = []
    for f in sorted(glob.glob(str(root / "raw" / "snRNA" / "pseudobulk" / "*_pseudobulked.*.h5ad"))):
        sub = re.search(r"SEAAD_(.+?)_HIP_", Path(f).name).group(1)
        a = ad.read_h5ad(f)
        o = a.obs
        key = o["Donor ID"].astype(str) + "|" + o["Brain Region"].astype(str)
        codes, uniq = pd.factorize(key)
        X = np.zeros((len(uniq), a.n_vars), np.float64)
        np.add.at(X, codes, np.asarray(a.X, dtype=np.float64))
        nn = np.bincount(codes, weights=o["Number of nuclei"].to_numpy(float))
        samp = pd.DataFrame({"key": uniq})
        samp[["donor", "region"]] = samp["key"].str.split("|", expand=True)
        samp["n_nuclei"] = nn
        first = o.groupby(key.to_numpy(), observed=True).first()
        for c in COVS:
            if c in first:
                samp[c] = first.loc[uniq, c].to_numpy()
        samp["cps"] = samp["donor"].map(cps)
        lib = X.sum(1)
        cpm = X / lib[:, None] * 1e6
        keep_s = (samp["n_nuclei"] >= 10).to_numpy() & (lib >= 50000)
        expressed = (cpm[keep_s] >= 10).mean(0) >= 0.25
        logcpm = np.log2(cpm[keep_s][:, expressed] + 1).astype(np.float32)
        genes = np.asarray(a.var_names)[expressed]
        samp = samp[keep_s].reset_index(drop=True)
        samp["lib_size"] = lib[keep_s]
        np.savez_compressed(out / f"{sub}.npz", logcpm=logcpm, genes=genes)
        samp.to_csv(out / f"{sub}_samples.csv", index=False)
        donor_rows.append(samp.drop(columns=["key", "n_nuclei", "lib_size", "region"]).drop_duplicates("donor"))
        print(f"{sub}: {len(samp)} donor-region samples, {expressed.sum()} genes, "
              f"regions={samp.region.value_counts().to_dict()}", flush=True)
    donors = pd.concat(donor_rows).drop_duplicates("donor").set_index("donor")
    donors.to_csv(root / "results" / "snrna" / "donors.csv")
    print("donors with CPS:", donors["cps"].notna().sum(), "of", len(donors))


if __name__ == "__main__":
    main()
