"""Pseudobulk SEA-AD multiregion snATAC (peak x cell UMI counts) by donor x region x supertype.

Reads X in row chunks with h5py (files are 1-20 GB). Output per subclass in
AD-data/data/results/atac/pb/: <sub>_counts.npz (sparse groups x peaks, int32), <sub>_groups.csv
(donor, region, supertype, n_nuclei, sum_fragments, mean_tss, mean_frip_proxy, + donor covariates),
<sub>_peaks.csv.
Usage: python atac/01_pseudobulk_atac.py Immune Astrocyte ...
"""
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import load_config  # noqa: E402

CHUNK = 4000
DONOR_COLS = ["Sex", "Age at Death", "PMI", "RIN", "Braak", "Thal", "CERAD score", "APOE Genotype",
              "Severely Affected Donor", "Cognitive Status", "LATE", "Primary Study Name"]


def build(sub, raw, out):
    fn = raw / f"SEAAD_{sub}_HIP_LEC_MTG_FI_DFC_AnG_V1C_ATACseq_final-nuclei.2026-12-08.h5ad"
    a = ad.read_h5ad(fn, backed="r")
    obs = a.obs
    peaks = pd.Series(a.var_names, name="peak")
    key = obs["Donor ID"].astype(str) + "|" + obs["Brain Region"].astype(str) + "|" + obs["Supertype"].astype(str)
    codes, uniq = pd.factorize(key)
    G, P = len(uniq), len(peaks)
    a.file.close()
    acc = np.zeros((G, P), dtype=np.int32)
    with h5py.File(fn, "r") as f:
        X = f["X"]
        indptr = X["indptr"][:]
        n = len(indptr) - 1
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            lo, hi = indptr[s], indptr[e]
            m = sp.csr_matrix((X["data"][lo:hi].astype(np.int32), X["indices"][lo:hi], indptr[s:e + 1] - lo),
                              shape=(e - s, P))
            ind = sp.csr_matrix((np.ones(e - s, dtype=np.int32), (codes[s:e], np.arange(e - s))), shape=(G, e - s))
            acc += (ind @ m).toarray()
            if (s // CHUNK) % 25 == 0:
                print(sub, e, "/", n, flush=True)
    grp = pd.DataFrame([u.split("|") for u in uniq], columns=["donor", "region", "supertype"])
    o = obs.assign(_g=codes)
    agg = o.groupby("_g").agg(n_nuclei=("Donor ID", "size"), sum_fragments=("Number of fragments", "sum"),
                              mean_tss=("ATAC_TSS_enrichment_score", "mean"),
                              mean_peaks_detected=("Number of detected peaks", "mean"),
                              mean_nucleosome_ratio=("Nucleosome ratio", "mean"))
    grp = grp.join(agg)
    dcov = obs.drop_duplicates("Donor ID").set_index("Donor ID")[DONOR_COLS]
    dcov.index = dcov.index.astype(str)
    grp = grp.join(dcov, on="donor")
    grp["counts_in_peaks"] = acc.sum(1)
    sp.save_npz(out / f"{sub}_counts.npz", sp.csr_matrix(acc))
    grp.to_csv(out / f"{sub}_groups.csv", index=False)
    peaks.to_csv(out / f"{sub}_peaks.csv", index=False)
    print(sub, "groups", G, "peaks", P, flush=True)


def main():
    paths, _ = load_config()
    raw = Path(paths["data_root"]) / "data" / "raw" / "snATAC"
    out = Path(paths["data_root"]) / "data" / "results" / "atac" / "pb"
    out.mkdir(parents=True, exist_ok=True)
    for sub in sys.argv[1:]:
        build(sub, raw, out)


if __name__ == "__main__":
    main()
