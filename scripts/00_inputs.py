"""Stage 0: load SEA-AD MTG MERFISH, deduplicate, QC, normalise, select subclasses.

Rewritten from scratch (prepare_seaad.py is not available on the home machine).

Deduplication: 234,737 cells appear twice within the same section (same Cell ID,
same coordinates): one copy has integer spot counts, the other has fractional
(rescaled) counts. We keep the integer copy. Cell IDs are not unique across
sections, so duplicates are defined within a section only.

QC: drop cells with fewer than `min_counts` spots on the 140 real genes or fewer
than `min_genes` genes detected. Blank control probes are dropped after QC.
"""
import argparse
import json

import anndata as ad
import numpy as np
import pandas as pd

from common import data_path, load_config, local_results

OBS_KEEP = {
    "Donor ID": "donor", "Section": "section", "Class": "class", "Subclass": "subclass",
    "Supertype": "supertype", "Supertype confidence": "supertype_conf",
    "Layer annotation": "layer", "Depth from pia": "depth", "Normalized depth from pia": "depth_norm",
    "Cell volume": "volume", "Cell ID": "cell_id",
}
DONOR_KEEP = {
    "Donor ID": "donor", "Continuous Pseudo-progression Score": "cps", "Overall AD neuropathological Change": "adnc",
    "Braak": "braak", "Thal": "thal", "CERAD score": "cerad", "APOE4 Status": "apoe4", "Age at Death": "age",
    "Sex": "sex", "Cognitive Status": "cognitive", "Highest Lewy Body Disease": "lewy", "LATE": "late",
}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--min-counts", type=int, default=10)
    p.add_argument("--min-genes", type=int, default=5)
    args = p.parse_args()
    paths, params = load_config()
    P0 = params["stage0"]
    out = data_path(paths, "stage0", mkdir=True)
    raw = data_path(paths, "raw_h5ad")

    a = ad.read_h5ad(raw)
    X = np.asarray(a.X)
    obs = a.obs
    log = {"n_raw": int(X.shape[0])}

    # 1. dedup: drop fractional copies of cells duplicated within a section
    is_int = np.all(np.isclose(X, np.round(X)), axis=1)
    dup = obs.duplicated(["Section", "Cell ID"], keep=False).to_numpy()
    drop = dup & ~is_int
    keep = ~drop
    log["n_dup_fractional_dropped"] = int(drop.sum())
    log["n_nonint_not_dup"] = int((~is_int & ~dup).sum())
    keep &= is_int  # any remaining fractional rows are also dropped
    log["n_after_dedup"] = int(keep.sum())
    assert not obs.loc[keep].duplicated(["Section", "Cell ID"]).any()

    genes_all = a.var_names.to_list()
    real = np.array([not g.startswith("Blank") for g in genes_all])
    counts = np.round(X[:, real]).astype(np.int16)
    blanks = X[:, ~real].sum(1)

    # 2. QC
    tot = counts.sum(1)
    ngen = (counts > 0).sum(1)
    qc = (tot >= args.min_counts) & (ngen >= args.min_genes)
    log["n_fail_qc_after_dedup"] = int((keep & ~qc).sum())
    keep &= qc
    log["n_final"] = int(keep.sum())

    idx = np.where(keep)[0]
    counts = counts[idx]
    tot = tot[idx]
    cells = obs.iloc[idx][list(OBS_KEEP)].rename(columns=OBS_KEEP).reset_index(names="obs_name")
    for c in ["donor", "section", "class", "subclass", "supertype", "layer"]:
        cells[c] = cells[c].astype(str).replace("nan", np.nan)
    xy = np.asarray(a.obsm["spatial"])[idx]
    cells["x"], cells["y"] = xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32)
    cells["total_counts"] = tot.astype(np.int32)
    cells["n_genes"] = ngen[idx].astype(np.int16)
    cells["blank_counts"] = blanks[idx].astype(np.float32)

    # 3. normalise: counts per 1,000, log1p
    lognorm = np.log1p(counts.astype(np.float32) / tot[:, None].astype(np.float32) * P0["counts_per"])

    donors = obs[list(DONOR_KEEP)].rename(columns=DONOR_KEEP).astype(str).drop_duplicates("donor")
    donors["cps"] = donors["cps"].astype(float)
    nper = cells.groupby("donor").agg(n_cells=("cell_id", "size"), n_sections=("section", "nunique"))
    donors = donors.merge(nper, left_on="donor", right_index=True).sort_values("cps")

    # 4. eligible subclasses (excluded donors not counted)
    excl = set(P0["exclude_donors"])
    sub = cells[~cells["donor"].isin(excl)].groupby("subclass").agg(
        n_cells=("cell_id", "size"), n_donors=("donor", "nunique")).sort_values("n_cells", ascending=False)
    sub["eligible"] = (sub["n_cells"] >= P0["min_cells_per_subclass"]) & (sub["n_donors"] >= P0["min_donors_per_subclass"])

    np.save(out / "counts.npy", counts)
    np.save(out / "lognorm.npy", lognorm)
    pd.DataFrame({"gene": np.array(genes_all)[real]}).to_csv(out / "genes.csv", index=False)
    cells.to_parquet(out / "cells.parquet")
    donors.to_csv(out / "donors.csv", index=False)
    sub.to_csv(out / "eligible_subclasses.csv")

    loc = local_results("stage0")
    donors.to_csv(loc / "donors.csv", index=False)
    sub.to_csv(loc / "eligible_subclasses.csv")
    log["min_counts"], log["min_genes"] = args.min_counts, args.min_genes
    log["n_eligible_subclasses"] = int(sub["eligible"].sum())
    log["layer_annotated_frac"] = float(cells["layer"].notna().mean())
    (loc / "stage0_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    print(sub.to_string())


if __name__ == "__main__":
    main()
